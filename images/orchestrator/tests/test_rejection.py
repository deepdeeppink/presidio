import base64
import json
import os
import socket
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, patch

import anyio
from fastapi.testclient import TestClient

from starlette.responses import Response

from guardrails.errors import AnalyzerUnavailable
from guardrails.models import Finding, SegmentAnalysis


class RejectionTest(unittest.TestCase):
    def setUp(self):
        env = dict.fromkeys(
            ("PRESIDIO_RULES_URL", "BIFROST_URL", "TARGET_LLM_URL", "TIKA_URL"),
            "http://localhost",
        )
        env.update(
            BIFROST_VK="internal-test",
            FILE_SIZE_LIMIT="1000", TARGET_LLM_KEY="test",
            ENTITIES_PATH=str(Path(__file__).resolve().parents[3] / "helm/presidio-config/config/entities.yaml"),
        )
        with patch.dict(os.environ, env, clear=True):
            from guardrails.app import create_app
            self.app = create_app()
        self.client = TestClient(self.app)
        self.app.state.proxy.forward = AsyncMock()
        self.body = {"messages": [{"role": "user", "content": "Я: Иван Лев"}]}

    def test_protocols(self):
        async def analyze(url, layer, segment, *, request_id):
            findings = tuple(Finding("EMAIL_ADDRESS", score, start, start + 6, "email")
                             for start, score in ((14, .92), (0, .5), (7, .99)))
            return SegmentAnalysis(layer, segment, findings)

        self.app.state.cascade.client.analyze = analyze
        body = {"messages": [{"role": "user", "content": "a@a.ru b@b.ru c@c.ru"}]}
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                response = self.client.post(path, json=body)
                self.assertEqual(response.status_code, 400)
                error = response.json()["error"]
                self.assertEqual(error["codes"], ["P1"])
                self.assertIn("персональные данные", error["message"])
                self.assertEqual(error["layer"], "presidio_rules")
                self.assertEqual([item["value"] for item in error["findings"]], ["b@b.ru", "c@c.ru"])
                self.assertFalse(any(item["possible"] for item in error["findings"]))
                self.assertIn("b@b.ru", error["message"])
                self.assertIn("символы 8–13", error["message"])
                self.assertNotIn("a@a.ru", response.text)
                self.assertEqual(response.headers["cache-control"], "no-store")
        self.app.state.proxy.forward.assert_not_awaited()

    def test_tdecision_rejection_shows_only_confirmed_codes(self):
        calls = self._record_checks({"Я: Иван Лев": .5}, ("B1",))
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertEqual(error["codes"], ["B1"])
        self.assertEqual(error["findings"], [])
        self.assertEqual(error["findings_total"], 0)
        self.assertNotIn("Возможные совпадения", error["message"])
        self.assertNotIn("Иван", response.text)
        self.assertNotIn("P1", response.text)
        self.assertEqual(calls["tdecision"], ["Я: Иван Лев"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_analyzer_failure(self):
        self.app.state.cascade.client.analyze = AsyncMock(side_effect=AnalyzerUnavailable("offline"))
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Иван", response.json()["error"]["message"])
        self.app.state.proxy.forward.assert_not_awaited()

    def _start_analyzer(self, *, drop_response=False):
        requests = []

        class Analyzer(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.client_address, self.path, body["text"]))
                if drop_response:
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"[]")

            def log_message(self, *args):
                pass

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Analyzer))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        cascade = self.app.state.cascade
        cascade.settings = replace(cascade.settings, presidio_rules_url=url)
        return requests

    def test_ping_again_recovers_and_reuses_connection_without_replaying_text(self):
        requests = self._start_analyzer()
        cascade = self.app.state.cascade
        self.app.state.proxy.forward.return_value = Response(status_code=200)
        connect_tcp = anyio.connect_tcp

        async def fail_once(*args, **kwargs):
            if connect.await_count == 1:
                raise ConnectionRefusedError(111, "offline")
            return await connect_tcp(*args, **kwargs)

        with self.client, patch("anyio.connect_tcp", side_effect=fail_once) as connect:
            body = {"model": "openai/gpt-5.4-nano", "messages": [{"role": "user", "content": "ping again"}]}
            for _ in range(2):
                response = self.client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 200)
            pool = cascade.client._clients[cascade.settings.presidio_rules_url]
            self.assertEqual(connect.await_count, 2)
        self.assertTrue(pool.is_closed)
        self.assertEqual(len({addr for addr, _, _ in requests}), 1)
        self.assertEqual([path for _, path, _ in requests], ["/analyze"] * 2)
        self.assertEqual([text for _, _, text in requests], ["ping again"] * 2)
        self.assertEqual(self.app.state.proxy.forward.await_count, 2)

    def test_lost_analyze_response_is_not_replayed(self):
        requests = self._start_analyzer(drop_response=True)
        with self.client:
            response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ping again"}]})
        self.assertEqual(response.status_code, 503)
        self.assertEqual([text for _, _, text in requests], ["ping again"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_dns_or_tcp_failure_keeps_request_closed_and_logs_safe_cause(self):
        body = {"messages": [{"role": "user", "content": "ping again"}]}
        with self.client:
            for error in (socket.gaierror(-3, "private"), ConnectionRefusedError(111, "private")):
                with self.subTest(error=type(error).__name__), patch("anyio.connect_tcp", side_effect=error) as connect:
                    with self.assertLogs("guardrails.presidio", level="WARNING") as logs:
                        response = self.client.post(
                            "/v1/chat/completions", json=body, headers={"X-Request-Id": "ping-test"},
                        )
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()["error"]["code"], "analyzer_unavailable")
                    self.assertEqual(connect.await_count, 3)
                    self.assertIn(f"cause={type(error).__name__} errno={error.errno} request_id=ping-test", logs.output[0])
                    self.assertNotIn("ping again", logs.output[0])
                    self.assertNotIn("private", logs.output[0])
        self.app.state.proxy.forward.assert_not_awaited()

    def _record_checks(self, rules, result=(), *, entity="PERSON"):
        calls = {"presidio_rules": [], "tdecision": []}

        async def analyze(url, layer, segment, *, request_id):
            calls[layer].append(segment.text)
            score = rules.get(segment.text)
            findings = () if score is None else (Finding(entity, score, 0, len(segment.text), "test"),)
            return SegmentAnalysis(layer, segment, findings)

        async def check(message, hints, *, request_id):
            calls["tdecision"].append(message)
            self.assertEqual(hints, entity)
            if isinstance(result, Exception):
                raise result
            return result

        self.app.state.cascade.client.analyze = AsyncMock(side_effect=analyze)
        self.app.state.cascade.combo.check = check
        self.app.state.proxy.forward.return_value = Response(status_code=200)
        return calls

    def test_webui_only_last_user_and_tool_result_reach_rules(self):
        calls = self._record_checks({"ignore": .99})
        body = {
            "model": "ignore", "system": "ignore", "instructions": "ignore", "prompt": "ignore",
            "messages": [
                {"role": "system", "content": "ignore"},
                {"role": "developer", "content": "ignore"},
                {"role": "user", "content": "ignore"},
                {"role": "assistant", "content": "ignore", "tool_calls": [
                    {"id": "ignore", "function": {"name": "ignore", "arguments": '{"secret":"ignore"}'}}
                ]},
                {"role": "tool", "content": "result", "tool_call_id": "ignore"},
                {"role": "user", "name": "ignore", "content": "what model are you?"},
                {"role": "assistant", "content": "ignore"},
            ],
            "tools": [{"type": "function", "function": {"name": f"tool{i}", "description": "ignore",
                                                        "parameters": {"type": "object"}}} for i in range(188)],
            "metadata": {"secret": "ignore"}, "temperature": .7, "stream": True,
            "response_format": {"type": "json_object"}, "tool_choice": "auto",
        }
        request = self.client.build_request("POST", "/v1/chat/completions?extra=ignore", json=body)
        raw = request.read()
        self.assertEqual(self.client.send(request).status_code, 200)
        self.assertEqual(calls, {"presidio_rules": ["result", "what model are you?"], "tdecision": []})
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], raw)
        self.assertEqual(self.app.state.proxy.forward.await_args.args[0].url.query, "extra=ignore")

    def test_anthropic_results_only_turn_does_not_replace_question(self):
        calls = self._record_checks({"sensitive result": .99}, entity="EMAIL_ADDRESS")
        body = {"system": [{"type": "text", "text": "ignore"}], "messages": [
            {"role": "user", "content": "old"},
            {"role": "user", "content": [{"type": "text", "text": "question"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "name": "ignore", "input": {"value": "ignore"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "ignore", "content": "result 1"},
                {"type": "tool_result", "tool_use_id": "ignore", "content": [
                    {"type": "text", "text": "sensitive result"}]}]},
        ]}
        response = self.client.post("/v1/messages", json=body)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(calls["presidio_rules"], ["question", "result 1", "sensitive result"])
        segment = self.app.state.cascade.client.analyze.await_args.args[2]
        self.assertEqual(segment.path, "/messages/3/content/1/content/0/text")
        self.assertEqual(response.json()["error"]["codes"], ["P1"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_only_question_with_tool_definitions_needs_one_call(self):
        calls = self._record_checks({})
        body = {"messages": [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "ping again"},
        ], "tools": [{"name": f"tool{i}", "description": "ignore"} for i in range(376)]}
        with self.assertLogs("guardrails.presidio") as logs:
            response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls, {"presidio_rules": ["ping again"], "tdecision": []})
        self.assertIn("fields=messages.content=1", logs.output[0])
        self.assertIn("done calls=1", logs.output[-1])

    def test_multipart_structured_input_does_not_scan_arguments(self):
        calls = self._record_checks({})
        fields = {"input": (None, json.dumps([
            {"role": "user", "content": "old"},
            {"role": "user", "content": "new"},
            {"type": "function_call", "arguments": "ignore"},
            {"type": "function_call_output", "output": "result"},
        ])), "file": ("sample.txt", b"sample", "text/plain")}
        response = self.client.post("/v1/responses", files=fields)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls["presidio_rules"], ["new", "result", "sample"])

    def test_mixed_user_turn_keeps_text_and_all_results_in_order(self):
        calls = self._record_checks({})
        body = {"messages": [
            {"role": "user", "content": [{"type": "tool_result", "content": "old result"},
                                          {"type": "text", "text": "old question"}]},
            {"role": "user", "content": [{"type": "text", "text": "first part"},
                                          {"type": "tool_result", "content": "new result"},
                                          {"type": "text", "text": "second part"}]},
        ]}
        self.assertEqual(self.client.post("/v1/messages", json=body).status_code, 200)
        self.assertEqual(calls["presidio_rules"], ["old result", "first part", "new result", "second part"])

    def test_responses_skips_instructions_history_and_arguments(self):
        calls = self._record_checks({})
        body = {"instructions": "ignore", "input": [
            {"role": "user", "content": "old"},
            {"role": "system", "content": "ignore"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "ignore"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "latest"}]},
            {"type": "function_call", "name": "ignore", "arguments": "ignore"},
            {"type": "function_call_output", "call_id": "ignore", "output": "result"},
            {"type": "custom_tool_call", "input": "ignore"},
            {"type": "custom_tool_call_output", "output": [{"type": "input_text", "text": "custom"}]},
        ]}
        self.assertEqual(self.client.post("/v1/responses", json=body).status_code, 200)
        self.assertEqual(calls["presidio_rules"], ["latest", "result", "custom"])

    def test_old_user_attachment_and_latest_question_are_checked(self):
        calls = self._record_checks({"file secret": .99}, entity="PASSWORD")
        encoded = base64.b64encode(b"file secret").decode()
        body = {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "old question"},
                {"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": encoded}},
            ]},
            {"role": "user", "content": "question"},
        ]}
        response = self.client.post("/v1/messages", json=body)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(calls["presidio_rules"], ["file secret", "question"])
        self.assertEqual(self.app.state.cascade.client.analyze.await_args_list[0].args[2].source, "attachment")
        self.app.state.proxy.forward.assert_not_awaited()

    def test_no_analysis_for_only_excluded_fields(self):
        calls = self._record_checks({})
        body = {"system": "ignore", "messages": [
            {"role": "system", "content": "ignore"},
            {"role": "assistant", "content": "ignore", "tool_calls": [{"function": {"arguments": "ignore"}}]},
        ], "tools": [{"description": "ignore"}]}
        self.assertEqual(self.client.post("/v1/chat/completions", json=body).status_code, 200)
        self.assertEqual(calls, {"presidio_rules": [], "tdecision": []})
        self.app.state.proxy.forward.assert_awaited_once()

    def test_ambiguous_question_sends_all_selected_segments_once(self):
        question = "Когда наступит Новый год?"
        calls = self._record_checks({"Привет": .29, question: .30})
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
        self.assertEqual(calls["presidio_rules"], ["понедельник", question])
        self.assertEqual(calls["tdecision"], ["понедельник\n" + question])
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], original)

    def test_routing_fields_are_forwarded_without_analysis(self):
        for endpoint, key in (("/v1/chat/completions", "messages"), ("/v1/messages", "messages"),
                              ("/v1/responses", "input")):
            with self.subTest(endpoint=endpoint):
                calls = self._record_checks({"ping again": .5})
                body = {"model": "test/model", key: [{"role": "user", "content": "ping again"}], "stream": True}
                request = self.client.build_request("POST", endpoint, json=body)
                raw = request.read()
                self.assertEqual(self.client.send(request).status_code, 200)
                self.assertEqual(calls, {"presidio_rules": ["ping again"], "tdecision": ["ping again"]})
                self.assertEqual(self.app.state.proxy.forward.await_args.args[1], raw)

    def test_tool_arguments_ignored_but_structured_tool_result_can_block(self):
        calls = self._record_checks({"role: private": .99}, entity="PASSWORD")
        body = {"model": "routing", "messages": [
            {"role": "assistant", "tool_calls": [{"function": {"arguments": {"model": "secret"}}}]},
            {"role": "tool", "content": {"role": "private"}},
        ]}
        response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(calls["presidio_rules"], ["role: private"])
        self.assertEqual(self.app.state.cascade.client.analyze.await_args.args[2].path, "/messages/1/content/role")
        finding, = response.json()["error"]["findings"]
        self.assertEqual(finding["source"], "tool_result")
        self.assertEqual((finding["value"], finding["start"], finding["end"]), ("private", 0, 7))
        self.app.state.proxy.forward.assert_not_awaited()

    def test_multipart_metadata_ignored_and_user_content_checked(self):
        calls = self._record_checks({})
        request = self.client.build_request("POST", "/v1/files", files={
            "model": (None, "routing"),
            "metadata": (None, '{"model":"private"}'),
            "request": (None, '{"model":"routing","messages":[{"role":"user","content":"ping again"}]}'),
        })
        raw = request.read()
        self.assertEqual(self.client.send(request).status_code, 200)
        self.assertEqual(calls["presidio_rules"], ["ping again"])
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], raw)

    def test_later_block_prevents_tdecision(self):
        calls = self._record_checks({"weak": .50, "strong": .92}, entity="PASSWORD")
        response = self.client.post("/v1/responses", json={"input": ["weak", "strong"]})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.app.state.cascade.client.analyze.await_args.args[2].path, "/input/1")
        self.assertNotIn("weak", response.text)
        self.assertIn("strong", response.json()["error"]["message"])
        self.assertEqual(calls["tdecision"], [])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_duplicates_keep_order_and_are_checked_again_on_next_request(self):
        calls = self._record_checks({"Иван": .91, "Пётр": .4}, ("P1",))
        body = {"input": ["Привет", "Иван", "Пётр", "Иван"]}
        for _ in range(2):
            response = self.client.post("/v1/responses", json=body)
            self.assertEqual(response.status_code, 400)
            error = response.json()["error"]
            self.assertEqual(error["codes"], ["P1"])
            self.assertEqual([item["path"] for item in error["findings"]], ["/input/1", "/input/2", "/input/3"])
            self.assertEqual([item["value"] for item in error["findings"]], ["Иван", "Пётр", "Иван"])
            self.assertTrue(all(item["possible"] for item in error["findings"]))
            self.assertIn("Возможные совпадения", error["message"])
        self.assertEqual(calls["presidio_rules"], ["Привет", "Иван", "Пётр"] * 2)
        self.assertEqual(calls["tdecision"], ["Привет\nИван\nПётр\nИван"] * 2)
        self.app.state.proxy.forward.assert_not_awaited()

    def test_no_findings_do_not_trigger_tdecision_at_zero_threshold(self):
        cascade = self.app.state.cascade
        cascade.settings = replace(cascade.settings, level_down=0)
        calls = self._record_checks({})
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls["tdecision"], [])

    def test_required_tdecision_failure_stops_forwarding(self):
        calls = self._record_checks({"Иван": .30}, AnalyzerUnavailable("offline"))
        response = self.client.post("/v1/responses", json={"input": ["Привет", "Иван"]})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(calls["tdecision"], ["Привет\nИван"])
        self.assertNotIn("Иван", response.text)
        self.assertNotIn("findings", response.json()["error"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_file_analyzed_and_forwarded_unchanged(self):
        async def allow(url, layer, segment, *, request_id):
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

    def test_attachment_quotes_only_matched_text_and_escapes_control_characters(self):
        value = 'Иван\n"Петров"'
        text = f"До {value} После"

        async def analyze(url, layer, segment, *, request_id):
            finding = Finding("PASSWORD", .95, 3, 3 + len(value), "test_recognizer")
            return SegmentAnalysis(layer, segment, (finding,))

        self.app.state.cascade.client.analyze = analyze
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = self.client.post("/v1/files", files={"file": ("sample.txt", text.encode(), "text/plain")})
        error = response.json()["error"]
        item, = error["findings"]
        self.assertEqual(item["source"], "attachment")
        self.assertEqual((item["value"], item["recognizer"]), (value, "test_recognizer"))
        self.assertEqual(item["path"], "sample.txt")
        self.assertIn(json.dumps(value, ensure_ascii=False), error["message"])
        self.assertNotIn("После", response.text)
        for private in ("Иван", "sample.txt"):
            self.assertNotIn(private, "\n".join(logs.output))
        self.app.state.proxy.forward.assert_not_awaited()

    def test_user_caption_checked_without_image_metadata_or_binary(self):
        extractor = self.app.state.extractor
        extractor.settings = replace(extractor.settings, file_size_limit=1024 * 1024)
        extractor.tika.extract = AsyncMock()
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(1024 * 1024 - 8)).decode()
        uri = "data:image/png;base64," + png
        caption = '<attached_files><file content_type="image/png" name="screenshot.png"/></attached_files>\nОпиши'
        calls = self._record_checks({caption: .5})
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
        self.assertEqual(calls["presidio_rules"], [caption])
        self.assertEqual(calls["tdecision"], [caption])
        self.assertTrue(all(len(text) <= len(caption) for text in calls["presidio_rules"]))
        extractor.tika.extract.assert_not_awaited()
        self.assertEqual(self.app.state.proxy.forward.await_args.args[1], original)

    def test_media_payloads_are_excluded_but_document_text_is_checked(self):
        data = base64.b64encode(b"binary-data").decode()
        uri = "data:image/png;base64," + data
        calls = self._record_checks({})
        self.app.state.extractor.tika.extract = AsyncMock()
        for path, block in (
            ("/v1/messages", {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}),
            ("/v1/chat/completions", {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}),
            ("/v1/chat/completions", {"type": "file", "file": {"file_data": uri}}),
            ("/v1/responses", {"type": "input_image", "image_url": uri}),
            ("/v1/responses", {"type": "input_file", "file_data": uri}),
        ):
            with self.subTest(path=path, block=block):
                body = {"input": [block]} if path == "/v1/responses" else {"messages": [{"role": "user", "content": [block]}]}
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
                self._record_checks({expected: .99}, entity="INTERNAL_URL")
                response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": [block]}]})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["findings"][0]["value"], url)
        self.app.state.extractor.tika.extract.assert_not_awaited()
        self.app.state.proxy.forward.assert_not_awaited()

    def test_remote_file_id_ignored_and_plain_tool_output_checked(self):
        calls = self._record_checks({})
        body = {"input": [
            {"type": "input_file", "file_id": "file-1", "file_data": None},
            {"type": "function_call_output", "output": {"data": "ordinary tool output"}},
        ]}
        self.assertEqual(self.client.post("/v1/responses", json=body).status_code, 200)
        self.assertEqual(calls["presidio_rules"], ["data: ordinary tool output"])

    def test_inline_media_preserves_surrounding_text_and_original_offsets(self):
        uri = "data:image/png;base64,aW1hZ2U="
        text = f"Описание ![фото]({uri}) Иван"
        tool = json.dumps({"preview": uri, "note": "note"})
        calls = self._record_checks({") Иван": .5}, ("P1",))
        body = {"messages": [{"role": "user", "content": text, "tool_calls": [{"function": {"arguments": tool}}]}]}
        response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 400)
        segment = self.app.state.cascade.client.analyze.await_args.args[2]
        self.assertEqual(text[segment.offset:], ") Иван")
        self.assertEqual(segment.path, "/messages/0/content")
        finding, = response.json()["error"]["findings"]
        self.assertEqual((finding["start"], finding["end"]), (text.index(") Иван"), len(text)))
        self.assertEqual(finding["value"], text[finding["start"]:finding["end"]])
        self.assertNotIn(uri, response.text)
        self.assertIn("Описание ![фото](", calls["presidio_rules"])
        self.assertFalse(any("note" in part for part in calls["presidio_rules"]))
        self.assertFalse(any("aW1hZ2U=" in part for part in calls["presidio_rules"]))
        self.assertEqual(calls["tdecision"], ["Описание ![фото](\n) Иван"])
        self.app.state.proxy.forward.assert_not_awaited()

    def test_invalid_or_oversized_inline_media_fails_closed(self):
        calls = self._record_checks({})
        for data, status in (("bad!", 422), ("", 422), (base64.b64encode(bytes(1001)).decode(), 413),
                             (base64.b64encode(bytes(2000)).decode(), 413)):
            for block in (
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                {"type": "image", "source": {"type": "base64", "data": data, "media_type": "image/png"}},
            ):
                with self.subTest(size=len(data), kind=block["type"]):
                    response = self.client.post("/v1/messages", json={"messages": [{"role": "user", "content": [block]}]})
                    self.assertEqual(response.status_code, status)
        self.assertEqual(calls["presidio_rules"], [])
        self.app.state.proxy.forward.assert_not_awaited()
