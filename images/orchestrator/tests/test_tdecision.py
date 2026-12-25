import asyncio
import base64
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from fastapi.testclient import TestClient

from guardrails.config import MAX_BODY_BYTES, Settings
from guardrails.errors import ConfigurationError
from guardrails.tdecision import CHUNK_OVERLAP, ComboPolicy, CRITERIA, decode, encode


CATALOG = Path(__file__).resolve().parents[3] / "helm/presidio-config/config/entities.yaml"
ENV = {
    "ENTITIES_PATH": str(CATALOG),
    "FILE_SIZE_LIMIT": "1048576",
    "PRESIDIO_RULES_URL": "http://presidio:3000",
    "TIKA_URL": "http://tika:9998",
    "TARGET_LLM_URL": "http://external/v1",
    "TARGET_LLM_KEY": "external-key",
    "BIFROST_URL": "http://internal:8080/",
    "BIFROST_VK": "internal-key",
}
ENDPOINT = "/v1/chat/completions"
BODY = {"messages": [{"role": "user", "content": "private text"}]}


def answer(choice="C12"):
    probabilities = dict.fromkeys(CRITERIA, .001)
    probabilities[choice] = .985
    return {
        "model": "T-Decision-1",
        "answers": {"rules": {
            "type": "choice", "choice": choice, "probabilities": probabilities,
            "confidence": .001, "x_label_mass": 0,
        }},
        "usage": {"input_tokens": 400, "output_tokens": 0},
    }


class ComboContractTest(unittest.TestCase):
    def test_exact_pilot_choices_and_bits(self):
        expected = [
            "No violations", "P1", "B1", "P1, B1", "T1", "P1, T1", "B1, T1", "P1, B1, T1",
            "T2", "P1, T2", "B1, T2", "P1, B1, T2", "T1, T2", "P1, T1, T2", "B1, T1, T2", "P1, B1, T1, T2",
        ]
        self.assertEqual(list(CRITERIA.items()), [(f"C{i}", value) for i, value in enumerate(expected)])
        for i, text in enumerate(expected):
            self.assertEqual(decode(answer(f"C{i}")), tuple(text.split(", ")) if i else ())

    def test_maximum_below_half_and_tie(self):
        data = answer()
        p = data["answers"]["rules"]["probabilities"]
        p.update(dict.fromkeys(CRITERIA, 1 / 16))
        self.assertEqual(decode(data), ("T1", "T2"))
        p.update(C12=.125, C0=0)
        self.assertEqual(decode(data), ("T1", "T2"))
        p["C12"] += .00009
        self.assertEqual(decode(data), ("T1", "T2"))
        p["C12"] += .00002
        with self.assertRaises(ValueError):
            decode(data)

    def test_bad_envelope_and_distributions(self):
        rule = answer()["answers"]["rules"]
        p = rule["probabilities"]
        for invalid in (
            None, [], {}, {"answers": []}, {"answers": {"other": rule, "rules": rule}},
            {"answers": {"rules": None}}, {"answers": {"rules": {}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode(invalid)
        for override in (
            {"type": "multi"}, {"choice": "C01"}, {"choice": "C16"}, {"choice": 12}, {"choice": []},
            {"choice": "C0"}, {"probabilities": []}, {"probabilities": {**p, "C16": 0}},
            {"probabilities": {k: v for k, v in p.items() if k != "C1"}},
            *({"probabilities": {**p, "C1": value}} for value in
              (False, None, "0.001", float("nan"), float("inf"), -.01, 1.01, .01)),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                decode({"answers": {"rules": {**rule, **override}}})

    def test_configuration_is_explicit_and_fail_closed(self):
        settings = Settings.from_env(ENV)
        self.assertEqual(settings.tdecision_timeout, 40)
        self.assertEqual(settings.tdecision_chunk_bytes, 7168)
        self.assertEqual(settings.error_findings_limit, 3)
        self.assertNotIn("internal-key", repr(settings))
        self.assertNotIn("external-key", repr(settings))
        for override in (
            {"BIFROST_URL": ""}, {"BIFROST_URL": "http://internal/v1/"},
            {"BIFROST_URL": "http://user:pass@gateway"}, {"BIFROST_URL": "http://internal?x=y"},
            {"BIFROST_VK": ""}, {"BIFROST_VK": "external-key"},
            {"TDECISION_TIMEOUT": "0s"},
            {"TDECISION_CHUNK_BYTES": "4095"}, {"TDECISION_CHUNK_BYTES": "262145"},
            {"TDECISION_CHUNK_BYTES": "1.5"},
            {"ERROR_FINDINGS_LIMIT": "-1"}, {"ERROR_FINDINGS_LIMIT": "4"},
            {"ERROR_FINDINGS_LIMIT": "1.5"},
        ):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                Settings.from_env({**ENV, **override})
        catalog = yaml.safe_load(CATALOG.read_bytes())
        self.assertEqual(ComboPolicy(catalog).requires_confirmation, {"PERSON"})
        catalog["entities"][0]["requires_confirmation"] = "false"
        with self.assertRaises(ConfigurationError):
            ComboPolicy(catalog)
        catalog["entities"][0].pop("requires_confirmation")
        catalog["entities"][0].pop("combo_code")
        with self.assertRaises(ConfigurationError):
            ComboPolicy(catalog)


class ComboGatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, ENV, clear=True):
            from guardrails.app import create_app
            cls.app = create_app()
        cls.client = cls.enterClassContext(TestClient(cls.app))
        cls.combo = cls.app.state.cascade.combo

    def setUp(self):
        self.rules = []
        self.decisions = []
        self.targets = []
        self.findings = {"private text": [("PASSWORD", .3)]}
        self.reply = httpx.Response(200, json=answer("C0"))

        async def route(transport, request):
            body = await request.aread()
            if request.url.host == "presidio":
                self.assertEqual(request.url.path, "/analyze")
                text = json.loads(body)["text"]
                self.rules.append(text)
                return httpx.Response(200, json=[
                    {"entity_type": entity, "start": 0, "end": len(text), "score": score}
                    for entity, score in self.findings.get(text, [])
                ])
            if request.url.host == "internal":
                self.decisions.append(request)
                if isinstance(self.reply, Exception):
                    raise self.reply
                if self.reply is None:
                    await asyncio.sleep(10)
                return self.reply
            if request.url.host == "external":
                self.targets.append(request)
                return httpx.Response(200, stream=httpx.ByteStream(b"data: ok\n\n"),
                                      headers={"Content-Type": "text/event-stream"})
            raise AssertionError("Unexpected route")

        self.enterContext(patch.object(httpx.AsyncHTTPTransport, "handle_async_request", route))

    def test_below_lower_threshold_or_no_findings_skips_bifrost(self):
        self.reply = httpx.ConnectError("unavailable")
        for findings in ([], [("PERSON", .2999)]):
            self.findings["private text"] = findings
            self.assertEqual(self.client.post(ENDPOINT, json=BODY).status_code, 200)
        with patch.object(self.app.state.cascade, "settings", replace(self.app.state.settings, level_down=0)):
            self.findings.clear()
            self.assertEqual(self.client.post(ENDPOINT, json=BODY).status_code, 200)
        self.assertEqual(len(self.targets), 3)
        self.assertEqual(self.decisions, [])

    def test_person_never_blocks_without_confirmation_even_at_full_confidence(self):
        for text, score in (("Серёга", .30), ("Сергей", .92), ("Серёга", .99), ("Сергей Иванович", 1.0)):
            with self.subTest(text=text, score=score):
                self.findings = {text: [("PERSON", score)]}
                body = json.dumps({"input": text}, ensure_ascii=False).encode()
                self.decisions.clear()
                response = self.client.post("/v1/responses", content=body, headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.targets[-1].content, body)
                request, = self.decisions
                check = json.loads(request.content)
                self.assertEqual(json.loads(check["state"]), {"message": text, "detector_hints": "PERSON"})
                self.assertIn("surname", check["questions"]["rules"]["instructions"])

    def test_surname_block_requires_model_confirmation_and_uses_original_score(self):
        self.findings = {"Петров": [("PERSON", .999)]}
        self.reply = httpx.Response(200, json=answer("C1"))
        response = self.client.post("/v1/responses", json={"input": "Петров"})
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertEqual((error["layer"], error["codes"]), ("tdecision", ["P1"]))
        finding, = error["findings"]
        self.assertEqual((finding["value"], finding["score"], finding["possible"]), ("Петров", .999, True))
        self.assertEqual(len(self.decisions), 1)
        self.assertFalse(self.targets)

    def test_person_does_not_override_or_appear_in_mandatory_bans(self):
        for entity, expected in (("EMAIL_ADDRESS", "P1"), ("PASSWORD", "T1")):
            with self.subTest(entity=entity):
                self.findings = {"Серёга": [("PERSON", 1)], "mandatory": [(entity, .92)]}
                response = self.client.post("/v1/responses", json={"input": ["Серёга", "mandatory"]})
                error = response.json()["error"]
                self.assertEqual((error["layer"], error["codes"]), ("presidio_rules", [expected]))
                self.assertEqual([item["value"] for item in error["findings"]], ["mandatory"])
                self.assertNotIn("Серёга", response.text)
        self.assertFalse(self.decisions or self.targets)

    def test_person_requires_confirmation_even_when_the_model_is_unavailable(self):
        self.findings = {"Серёга": [("PERSON", 1)]}
        self.reply = httpx.ConnectError("unavailable")
        response = self.client.post("/v1/responses", json={"input": "Серёга"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Серёга", response.text)
        self.assertEqual(len(self.decisions), 1)
        self.assertFalse(self.targets)

    def test_mandatory_bans_stop_before_c0_and_deduplicate_codes(self):
        self.findings["private text"] = [("PASSWORD", .92), ("USERNAME", .98), ("PERSON", .91)]
        first = self.client.post(ENDPOINT, json=BODY)
        self.assertEqual(first.status_code, 400)
        self.assertEqual(first.json()["error"]["codes"], ["T1"])
        item, = first.json()["error"]["findings"]
        self.assertEqual((item["code"], item["value"], item["possible"]), ("T1", "private text", False))
        self.assertEqual((item["score"], item["entity_type"]), (.98, "USERNAME"))
        self.findings["late"] = [("IP_ADDRESS", .95), ("RU_INN", 1), ("BANK_ACCOUNT", .99)]
        response = self.client.post("/v1/responses", json={"input": ["early", "private text", "late"]})
        self.assertEqual(response.json()["error"]["codes"], ["P1", "B1", "T1", "T2"])
        error = response.json()["error"]
        self.assertEqual(error["findings_total"], 2)
        self.assertEqual([item["value"] for item in error["findings"]], ["private text", "late"])
        self.assertEqual(self.decisions, [])
        self.assertEqual(self.targets, [])

    def test_limit_applies_to_the_whole_request_and_preserves_every_code(self):
        samples = ["first@example.org", "second@example.org", "10.0.0.5", "fourth-secret"]
        self.findings = {text: [(entity, .93)] for text, entity in
                         zip(samples, ("EMAIL_ADDRESS", "EMAIL_ADDRESS", "IP_ADDRESS", "PASSWORD"))}
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = self.client.post("/v1/responses", json={"input": samples})
        error = response.json()["error"]
        self.assertEqual(error["codes"], ["P1", "T1", "T2"])
        self.assertEqual(error["findings_total"], 4)
        self.assertTrue(error["findings_truncated"])
        self.assertEqual([item["value"] for item in error["findings"]], samples[:3])
        self.assertEqual(error["findings"][0]["category"], "PERSONAL_DATA")
        for value in samples:
            self.assertNotIn(value, "\n".join(logs.output))
        self.assertNotIn(samples[-1], response.text)
        self.assertFalse(self.decisions or self.targets)

    def test_possible_matches_are_limited_to_model_codes(self):
        samples = ["Иван Петров", "other-secret", "Анна Иванова"]
        self.findings = {samples[0]: [("PERSON", .45)], samples[1]: [("PASSWORD", .8)],
                         samples[2]: [("PERSON", .55)]}
        self.reply = httpx.Response(200, json=answer("C1"))
        with patch.object(self.app.state.cascade, "settings", replace(self.app.state.settings, error_findings_limit=1)):
            response = self.client.post("/v1/responses", json={"input": samples})
        error = response.json()["error"]
        self.assertEqual(error["codes"], ["P1"])
        self.assertEqual(error["findings_total"], 2)
        self.assertTrue(error["findings_truncated"])
        shown, = error["findings"]
        self.assertEqual((shown["value"], shown["possible"], shown["score"]), (samples[0], True, .45))
        self.assertIn(samples[0], error["message"])
        self.assertNotIn(samples[1], response.text)
        self.assertNotIn(samples[2], response.text)
        self.assertEqual(len(self.decisions), 1)
        self.assertFalse(self.targets)

    def test_zero_disables_excerpts_without_changing_decisions(self):
        self.reply = httpx.Response(200, json=answer("C4"))
        with patch.object(self.app.state.cascade, "settings", replace(self.app.state.settings, error_findings_limit=0)):
            for score in (.30, .92):
                self.findings["private text"] = [("PASSWORD", score)]
                response = self.client.post(ENDPOINT, json=BODY)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["codes"], ["T1"])
                self.assertEqual(response.json()["error"]["findings"], [])
                self.assertNotIn("private text", response.text)
        self.assertEqual(len(self.decisions), 1)
        self.assertFalse(self.targets)

    def test_request_shape_scope_key_isolation_and_unchanged_stream(self):
        self.findings["tool result"] = [("IP_ADDRESS", .9199), ("PASSWORD", .5)]
        body = {
            "model": "excluded", "system": "excluded", "instructions": "excluded", "stream": True,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "excluded"},
                    {"type": "document", "source": {"type": "base64", "media_type": "text/plain",
                                                   "data": base64.b64encode("файл".encode()).decode()}},
                ]},
                {"role": "developer", "content": "excluded"},
                {"role": "assistant", "content": "excluded",
                 "tool_calls": [{"function": {"arguments": "excluded"}}]},
                {"role": "tool", "content": "tool result"},
                {"role": "user", "content": "private text"},
                {"role": "tool", "content": "tool result"},
            ],
            "tools": [{"description": "excluded"}], "metadata": {"secret": "excluded"},
        }
        original = json.dumps(body, ensure_ascii=False, indent=2).encode()
        response = self.client.post(ENDPOINT + "?extra=excluded", content=original, headers={
            "Content-Type": "application/json", "x-model-provider": "spoof", "x-bf-vk": "spoof",
            "Authorization": "Bearer incoming",
        })
        self.assertEqual((response.status_code, response.content), (200, b"data: ok\n\n"))
        self.assertEqual(self.rules, ["файл", "tool result", "private text"])
        request, = self.decisions
        self.assertEqual(str(request.url), "http://internal:8080/openai_passthrough/v1/systemone")
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["x-bf-vk"], "internal-key")
        self.assertEqual(request.headers["x-model-provider"], "tdecision")
        self.assertEqual(request.headers["Content-Type"], "application/json")
        self.assertNotIn("authorization", request.headers)
        data = json.loads(request.content)
        self.assertEqual(set(data), {"state", "questions"})
        self.assertEqual(json.loads(data["state"]), {
            "message": "файл\ntool result\nprivate text\ntool result", "detector_hints": "IP,PASSWORD",
        })
        self.assertEqual(data["questions"], {"rules": {
            "type": "choice", "instructions": self.combo.policy.instructions, "criteria": CRITERIA,
        }})
        self.assertNotIn("private text", json.dumps(data["questions"]))
        target, = self.targets
        self.assertEqual(target.content, original)
        self.assertEqual(target.url.query, b"extra=excluded")
        self.assertEqual(target.headers["authorization"], "Bearer external-key")
        self.assertNotIn("x-bf-vk", target.headers)
        self.assertNotIn("x-model-provider", target.headers)

    def test_anthropic_results_only_turn_and_c12(self):
        self.reply = httpx.Response(200, json=answer())
        body = {"messages": [
            {"role": "user", "content": "private text"},
            {"role": "assistant", "content": [{"type": "tool_use", "input": {"value": "excluded"}}]},
            {"role": "user", "content": [{"type": "tool_result", "content": "result"}]},
        ]}
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = self.client.post("/v1/messages", json=body, headers={"X-Request-Id": "combo-test"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(json.loads(self.decisions[0].content)["state"])["message"], "private text\nresult")
        error = response.json()["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertEqual(error["codes"], ["T1", "T2"])
        self.assertEqual(error["layer"], "tdecision")
        finding, = error["findings"]
        self.assertEqual((finding["code"], finding["value"], finding["possible"]), ("T1", "private text", True))
        self.assertIn("Возможные совпадения", error["message"])
        for code in error["codes"]:
            self.assertIn(self.combo.policy.reasons[code], error["message"])
        log = "\n".join(logs.output)
        for expected in ("request_id=combo-test", "rules=combo-v2", "elapsed=", "status=blocked", "codes=T1,T2"):
            self.assertIn(expected, log)
        for private in ("private text", "PASSWORD"):
            self.assertNotIn(private, log)
        for private in ("internal-key", "external-key", "probabilities", "excluded"):
            self.assertNotIn(private, log + response.text)
        self.assertFalse(self.targets)

    def test_fail_closed_without_retry_or_redirect(self):
        for reply in (
            *(httpx.Response(status, json=answer("C0"), headers={"Location": "http://external/"})
              for status in (201, 302, 307, 400, 401, 403, 413, 502, 503, 504)),
            httpx.Response(200, text="private response"),
            httpx.Response(200, content=b'{"answers":{},"answers":' + json.dumps(answer("C0")["answers"]).encode() + b"}"),
            httpx.Response(200, content=b'{"answers":NaN}'),
            httpx.ConnectError("private connection"), httpx.ReadTimeout("private timeout"),
        ):
            self.reply = reply
            self.decisions.clear()
            with self.subTest(reply=reply), self.assertLogs("guardrails", level="INFO") as logs:
                response = self.client.post(ENDPOINT, json=BODY)
                self.assertEqual(response.status_code, 503)
                self.assertIn("Не удалось завершить проверку", response.json()["error"]["message"])
                self.assertNotIn("private", response.text + "\n".join(logs.output))
                self.assertEqual(len(self.decisions), 1)
                self.assertFalse(self.targets)

    def test_bifrost_502_identifies_failed_stage_without_logging_tool_content(self):
        self.reply = httpx.Response(502, text="private upstream error")
        tool_text = "данные файла" * 250
        body = {"messages": [
            {"role": "user", "content": "private text"},
            {"role": "tool", "content": tool_text},
        ]}
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = self.client.post(ENDPOINT, json=body, headers={"X-Request-Id": "file-check"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "analyzer_unavailable")
        self.assertFalse(self.targets)
        request, = self.decisions
        self.assertEqual(request.headers["X-Request-Id"], "file-check")
        log = "\n".join(logs.output)
        self.assertIn("stage=tdecision rules=combo-v2 status=502", log)
        first_part = json.loads(json.loads(request.content)["state"])["message"]
        self.assertTrue(("private text\n" + tool_text).startswith(first_part))
        self.assertIn(f"chunk=1 message_chars={len(first_part)}", log)
        self.assertIn(f"body_bytes={len(request.content)}", log)
        self.assertIn("request_id=file-check stage=tdecision", logs.output[-1])
        self.assertIn("error=analyzer_unavailable status=503", logs.output[-1])
        for secret in ("private", "данные файла", "internal-key"):
            self.assertNotIn(secret, log + response.text)

    def test_incomplete_c0_and_timeout(self):
        bad = answer("C0")
        del bad["answers"]["rules"]["probabilities"]["C1"]
        self.reply = httpx.Response(200, json=bad)
        self.assertEqual(self.client.post(ENDPOINT, json=BODY).status_code, 503)
        self.reply = None
        with patch.object(self.combo, "settings", replace(self.combo.settings, tdecision_timeout=.02)):
            self.assertEqual(self.client.post(ENDPOINT, json=BODY).status_code, 503)
        self.assertEqual(len(self.decisions), 2)
        self.assertFalse(self.targets)

    def test_size_limit_on_double_encoded_bytes_only_when_required(self):
        overhead = len(encode("", "PASSWORD", self.combo.policy.instructions))
        exact = "я" * ((MAX_BODY_BYTES - overhead) // 2) + "x" * ((MAX_BODY_BYTES - overhead) % 2)
        oversize = exact + "я"
        self.assertEqual(self.client.post("/v1/responses", json={"input": oversize}).status_code, 200)
        self.findings.update({exact: [("PASSWORD", .3)], oversize: [("PASSWORD", .3)]})
        settings = replace(self.combo.settings, tdecision_chunk_bytes=MAX_BODY_BYTES)
        with patch.object(self.combo, "settings", settings):
            self.assertEqual(self.client.post("/v1/responses", json={"input": exact}).status_code, 200)
            self.assertEqual(self.client.post("/v1/responses", json={"input": oversize}).status_code, 200)
        self.assertEqual(len(self.decisions), 3)
        self.assertEqual(len(self.decisions[0].content), MAX_BODY_BYTES)
        self.assertEqual(len(self.decisions[1].content), MAX_BODY_BYTES)
        tail = json.loads(json.loads(self.decisions[2].content)["state"])["message"]
        self.assertEqual(tail, oversize[-CHUNK_OVERLAP - 1:])
        self.assertEqual(len(self.targets), 3)

    def test_long_tool_result_is_fully_checked_before_forwarding_original(self):
        tool_text = ('раз два три "четыре" \\😀\n' * 1500)[:31817]
        body = {"messages": [*BODY["messages"], {"role": "tool", "content": tool_text}]}
        original = json.dumps(body, ensure_ascii=False, indent=2).encode()
        with self.assertLogs("guardrails.tdecision") as logs:
            response = self.client.post(ENDPOINT, content=original, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.targets), 1)
        self.assertEqual(self.targets[0].content, original)
        self.assertGreater(len(self.decisions), 1)
        self.assertEqual(len(self.decisions), len(logs.output))
        combined = ""
        for index, request in enumerate(self.decisions, 1):
            self.assertLessEqual(len(request.content), self.combo.settings.tdecision_chunk_bytes)
            state = json.loads(json.loads(request.content)["state"])
            self.assertEqual(state["detector_hints"], "PASSWORD")
            part = state["message"]
            if index > 1:
                self.assertEqual(combined[-CHUNK_OVERLAP:], part[:CHUNK_OVERLAP])
                part = part[CHUNK_OVERLAP:]
            combined += part
            self.assertIn(f"chunk={index} ", logs.output[index - 1])
        self.assertEqual(combined, "private text\n" + tool_text)
        self.assertNotIn("четыре", "\n".join(logs.output))

    def test_chunk_decisions_are_combined_and_late_errors_fail_closed(self):
        text = "a" * 14000
        self.findings[text] = [("PASSWORD", .3)]
        for last, expected in ((httpx.Response(200, json=answer("C12")), 400),
                               (httpx.Response(502, text="private"), 503)):
            replies = iter([httpx.Response(200, json=answer("C5")), httpx.Response(200, json=answer("C0")), last])

            async def post(*args, **kwargs):
                return next(replies)

            with patch.object(self.combo._client, "post", post):
                response = self.client.post("/v1/responses", json={"input": text})
            self.assertEqual(response.status_code, expected)
            self.assertFalse(self.targets)
            if expected == 400:
                self.assertEqual(response.json()["error"]["codes"], ["P1", "T1", "T2"])
            else:
                self.assertNotIn("private", response.text)

        self.reply = httpx.Response(502, text="private")
        self.assertEqual(self.client.post("/v1/responses", json={"input": text}).status_code, 503)
        self.assertEqual(len(self.decisions), 1)

    def test_chunks_share_one_deadline(self):
        text = "a" * 14000
        self.findings[text] = [("PERSON", .7)]

        async def post(*args, **kwargs):
            await asyncio.sleep(.04)
            return httpx.Response(200, json=answer("C0"))

        settings = replace(self.combo.settings, tdecision_timeout=.07)
        with patch.object(self.combo, "settings", settings), patch.object(self.combo._client, "post", post):
            response = self.client.post("/v1/responses", json={"input": text})
        self.assertEqual(response.status_code, 503)
        self.assertFalse(self.targets)

    def test_each_multipart_submission_is_checked_again(self):
        for content in [b"first", b"second"]:
            request = self.client.build_request("POST", "/v1/files", files={
                "request": (None, json.dumps(BODY)), "file": ("sample.txt", content, "text/plain"),
            })
            original = request.read()
            self.reply = httpx.Response(200, json=answer("C0"))
            self.assertEqual(self.client.send(request).status_code, 200)
            self.assertEqual(self.targets[-1].content, original)
            message = json.loads(json.loads(self.decisions[-1].content)["state"])["message"]
            self.assertEqual(message, "private text\n" + content.decode())
        self.assertEqual(len(self.decisions), 2)
