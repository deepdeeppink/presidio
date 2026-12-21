import base64
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from starlette.responses import Response

from guardrails.errors import AnalyzerUnavailable
from guardrails.models import Finding, SegmentAnalysis


class RejectionTest(unittest.TestCase):
    def setUp(self):
        env = dict.fromkeys(
            ("PRESIDIO_RULES_URL", "PRESIDIO_LLM_URL", "TARGET_LLM_URL", "TIKA_URL"),
            "http://localhost",
        )
        env.update(
            FILE_SIZE_LIMIT="1000", ERROR_FINDINGS_LIMIT="1", TARGET_LLM_KEY="test",
            ENTITIES_PATH=str(Path(__file__).resolve().parents[3] / "helm/presidio-config/config/entities.yaml"),
        )
        with patch.dict(os.environ, env, clear=True):
            from guardrails.app import create_app
            self.app = create_app()
        self.client = TestClient(self.app)
        self.app.state.proxy.forward = AsyncMock()
        self.body = {"messages": [{"content": "Я: Иван Лев"}]}

    def test_protocols(self):
        async def analyze(url, layer, segment):
            findings = tuple(
                Finding("EMAIL_ADDRESS", "PERSONAL_DATA", score, "test", segment.text[a:b], a, b)
                for a, b, score in [(0, 6, .5), (14, 20, .99), (7, 13, .92)]
            )
            return SegmentAnalysis(layer, segment, findings)

        self.app.state.cascade.client.analyze = analyze
        body = {"messages": [{"content": "a@a.ru b@b.ru c@c.ru"}]}
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                response = self.client.post(path, json=body)
                self.assertEqual(response.status_code, 400)
                error = response.json()["error"]
                self.assertIn('EMAIL_ADDRESS (NER), вероятность 92,00%, символы 8–13: "b@b.ru"', error["message"])
                self.assertNotIn("/messages/", error["message"])
                self.assertNotIn("c@c.ru", error["message"])
                self.assertEqual(error["findings_total"], 2)
                self.assertTrue(error["findings_truncated"])
                finding, = error["findings"]
                self.assertEqual(finding["stage"], "NER")
                self.assertEqual(finding["score"], .92)
                self.assertEqual(finding["path"], "/messages/0/content")
                self.assertEqual((finding["start"], finding["end"], finding["value"]), (7, 13, "b@b.ru"))
        self.app.state.proxy.forward.assert_not_awaited()

    def test_llm_rejection_shows_only_final_stage(self):
        async def analyze(url, layer, segment):
            score = .5 if layer == "presidio_rules" else .998869
            finding = Finding("PERSON", "PERSONAL_DATA", score, "test", "Иван Лев", 3, 11)
            return SegmentAnalysis(layer, segment, (finding,))

        self.app.state.cascade.client.analyze = analyze
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertIn('PERSON (LLM), вероятность 99,89%, символы 4–11: "Иван Лев"', error["message"])
        self.assertNotIn("/messages/", error["message"])
        self.assertNotIn("NER", error["message"])
        self.assertEqual(error["findings"][0]["stage"], "LLM")
        self.assertEqual(error["findings"][0]["score"], .998869)
        self.app.state.proxy.forward.assert_not_awaited()

    def test_analyzer_failure(self):
        self.app.state.cascade.client.analyze = AsyncMock(side_effect=AnalyzerUnavailable("offline"))
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Иван", response.json()["error"]["message"])
        self.app.state.proxy.forward.assert_not_awaited()

    def _record_checks(self, rules, llm):
        calls = {"presidio_rules": [], "presidio_llm": []}

        async def analyze(url, layer, segment):
            calls[layer].append(segment.text)
            scores = rules if layer == "presidio_rules" else llm
            score = scores.get(segment.text)
            if isinstance(score, Exception):
                raise score
            findings = () if score is None else (
                Finding("PERSON", "PERSONAL_DATA", score, "test", segment.text, 0, len(segment.text)),
            )
            return SegmentAnalysis(layer, segment, findings)

        self.app.state.cascade.client.analyze = analyze
        self.app.state.proxy.forward.return_value = Response(status_code=200)
        return calls

    def test_only_ambiguous_text_reaches_llm(self):
        question = "Когда наступит Новый год?"
        calls = self._record_checks({"Привет": .29, question: .30}, {question: .91})
        body = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "user", "content": "Привет"},
                {"role": "assistant", "tool_calls": [{"function": {"arguments": '{"day":1}'}}]},
                {"role": "tool", "content": "понедельник"},
                {"role": "user", "content": question},
            ],
            "temperature": 0.5,
        }
        request = self.client.build_request("POST", "/v1/chat/completions", json=body)
        original = request.read()
        self.assertEqual(self.client.send(request).status_code, 200)
        self.assertIn('{"day":1}', calls["presidio_rules"])
        self.assertIn("понедельник", calls["presidio_rules"])
        self.assertEqual(calls["presidio_llm"], [question])
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], original)

    def test_later_block_prevents_any_llm_calls(self):
        calls = self._record_checks({"Иван": .50, "Пётр": .92}, {})
        response = self.client.post("/v1/responses", json={"input": ["Иван", "Пётр"]})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["findings"][0]["path"], "/input/1")
        self.assertEqual(calls["presidio_llm"], [])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_duplicates_keep_paths_and_are_checked_again_on_next_request(self):
        calls = self._record_checks({"Иван": .91, "Пётр": .4}, {"Иван": .92, "Пётр": .2})
        body = {"input": ["Привет", "Иван", "Пётр", "Иван"]}
        for _ in range(2):
            response = self.client.post("/v1/responses", json=body)
            self.assertEqual(response.status_code, 400)
            error = response.json()["error"]
            self.assertEqual(error["findings_total"], 2)
            self.assertEqual(error["findings"][0]["path"], "/input/1")
            self.assertEqual(error["findings"][0]["stage"], "LLM")
        self.assertEqual(calls["presidio_rules"], ["Привет", "Иван", "Пётр"] * 2)
        self.assertEqual(calls["presidio_llm"], ["Иван", "Пётр"] * 2)
        self.app.state.proxy.forward.assert_not_awaited()

    def test_no_findings_do_not_trigger_llm_at_zero_threshold(self):
        cascade = self.app.state.cascade
        cascade.settings = replace(cascade.settings, level_down=0)
        calls = self._record_checks({}, {})
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls["presidio_llm"], [])

    def test_required_llm_failure_stops_forwarding(self):
        calls = self._record_checks({"Иван": .30}, {"Иван": AnalyzerUnavailable("offline")})
        response = self.client.post("/v1/responses", json={"input": ["Привет", "Иван"]})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(calls["presidio_llm"], ["Иван"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_file_analyzed_and_forwarded_unchanged(self):
        async def allow(url, layer, segment):
            return SegmentAnalysis(layer, segment, ())

        analyze = AsyncMock(side_effect=allow)
        self.app.state.cascade.client.analyze = analyze
        self.app.state.proxy.forward.return_value = Response(status_code=200)
        request = self.client.build_request("POST", "/v1/files", files={
            "file": ("sample.txt", b"sample content", "text/plain"),
        })
        original = request.read()
        self.assertEqual(self.client.send(request).status_code, 200)
        analyze.assert_awaited_once()
        segment = analyze.await_args.args[2]
        self.assertEqual((segment.path, segment.text), ("sample.txt", "sample content"))
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], original)

    def test_image_metadata_and_caption_checked_without_sending_binary(self):
        extractor = self.app.state.extractor
        extractor.settings = replace(extractor.settings, file_size_limit=1024 * 1024)
        extractor.tika.extract = AsyncMock()
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(1024 * 1024 - 8)).decode()
        uri = "data:image/png;base64," + png
        caption = '<attached_files><file content_type="image/png" name="screenshot.png"/></attached_files>\nОпиши'
        calls = self._record_checks({caption: .5}, {})
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": caption},
                {"type": "image_url", "image_url": {"url": uri, "detail": "low"}},
            ]}],
            "files": [{"type": "file", "content_type": "image/png", "url": uri, "name": "screenshot.png"}],
            "stream": True,
        }
        request = self.client.build_request("POST", "/v1/chat/completions", json=body)
        original = request.read()
        self.assertEqual(self.client.send(request).status_code, 200)
        self.assertIn(caption, calls["presidio_rules"])
        self.assertIn("name: screenshot.png", calls["presidio_rules"])
        self.assertEqual(calls["presidio_llm"], [caption])
        self.assertTrue(all(len(text) <= len(caption) for text in calls["presidio_rules"]))
        extractor.tika.extract.assert_not_awaited()
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], original)

    def test_media_payloads_are_excluded_but_document_text_is_checked(self):
        data = base64.b64encode(b"binary-data").decode()
        uri = "data:image/png;base64," + data
        calls = self._record_checks({}, {})
        self.app.state.extractor.tika.extract = AsyncMock()
        for path, block in (
            ("/v1/messages", {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}),
            ("/v1/chat/completions", {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}),
            ("/v1/chat/completions", {"type": "file", "file": {"file_data": uri}}),
            ("/v1/responses", {"type": "input_image", "image_url": uri}),
            ("/v1/responses", {"type": "input_file", "file_data": uri}),
        ):
            with self.subTest(path=path, block=block):
                body = {"input": [block]} if path == "/v1/responses" else {"messages": [{"content": [block]}]}
                self.assertEqual(self.client.post(path, json=body).status_code, 200)
        self.assertFalse(any(data in text for text in calls["presidio_rules"]))
        self.app.state.extractor.tika.extract.assert_not_awaited()
        text = {"type": "input_file", "file_data": "data:text/plain;base64," + data}
        self.assertEqual(self.client.post("/v1/responses", json={"input": [text]}).status_code, 200)
        self.assertIn("binary-data", calls["presidio_rules"])

    def test_media_urls_are_checked_as_text(self):
        url = "https://files.uralsibbank.ru/scan.png"
        self.app.state.extractor.tika.extract = AsyncMock()
        for block, expected in (
            ({"type": "image_url", "image_url": {"url": url}}, "url: " + url),
            ({"type": "input_image", "image_url": url}, "image_url: " + url),
            ({"type": "image", "source": {"type": "url", "url": url}}, "url: " + url),
            ({"content_type": "image/png", "data": url}, "data: " + url),
        ):
            with self.subTest(block=block):
                self._record_checks({expected: .99}, {})
                response = self.client.post("/v1/messages", json={"messages": [{"content": [block]}]})
                self.assertEqual(response.status_code, 400)
                self.assertIn(url, response.json()["error"]["message"])
        self.app.state.extractor.tika.extract.assert_not_awaited()
        self.app.state.proxy.forward.assert_not_awaited()

    def test_file_references_and_plain_tool_data_remain_text(self):
        calls = self._record_checks({}, {})
        body = {"input": [
            {"type": "input_file", "file_id": "file-1", "file_data": None},
            {"type": "function_call_output", "output": {"data": "ordinary tool output"}},
        ]}
        self.assertEqual(self.client.post("/v1/responses", json=body).status_code, 200)
        self.assertIn("file_id: file-1", calls["presidio_rules"])
        self.assertIn("data: ordinary tool output", calls["presidio_rules"])

    def test_inline_media_preserves_surrounding_text_and_original_offsets(self):
        uri = "data:image/png;base64,aW1hZ2U="
        text = f"Описание ![фото]({uri}) Иван"
        tool = json.dumps({"preview": uri, "note": "note"})
        calls = self._record_checks({") Иван": .5}, {") Иван": .99})
        body = {"messages": [{"content": text, "tool_calls": [{"function": {"arguments": tool}}]}]}
        response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 400)
        finding, = response.json()["error"]["findings"]
        self.assertEqual(text[finding["start"]:finding["end"]], ") Иван")
        self.assertEqual(finding["path"], "/messages/0/content")
        self.assertIn("Описание ![фото](", calls["presidio_rules"])
        self.assertTrue(any("note" in part for part in calls["presidio_rules"]))
        self.assertFalse(any("aW1hZ2U=" in part for part in calls["presidio_rules"]))
        self.assertEqual(calls["presidio_llm"], [") Иван"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_invalid_or_oversized_inline_media_fails_closed(self):
        calls = self._record_checks({}, {})
        for data, status in (("bad!", 422), ("", 422), (base64.b64encode(bytes(1001)).decode(), 413),
                             (base64.b64encode(bytes(2000)).decode(), 413)):
            for block in (
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                {"type": "image", "source": {"type": "base64", "data": data, "media_type": "image/png"}},
            ):
                with self.subTest(size=len(data), kind=block["type"]):
                    response = self.client.post("/v1/messages", json={"messages": [{"content": [block]}]})
                    self.assertEqual(response.status_code, status)
        self.assertEqual(calls["presidio_rules"], [])
        self.app.state.proxy.forward.assert_not_awaited()
