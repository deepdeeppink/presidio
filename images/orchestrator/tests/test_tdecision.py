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

from guardrails.config import Settings
from guardrails.errors import ConfigurationError
from guardrails.tdecision import ComboPolicy, CRITERIA, MAX_BODY_BYTES, decode, encode


CATALOG = Path(__file__).resolve().parents[3] / "helm/presidio-config/config/entities.yaml"
ENV = {
    "ENTITIES_PATH": str(CATALOG),
    "FILE_SIZE_LIMIT": "1048576",
    "PRESIDIO_RULES_URL": "http://presidio-rules:3000",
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
        self.assertEqual(settings.analysis_mode, "combo")
        self.assertEqual(settings.tdecision_timeout, 40)
        self.assertNotIn("internal-key", repr(settings))
        self.assertNotIn("external-key", repr(settings))
        for override in (
            {"BIFROST_URL": ""}, {"BIFROST_URL": "http://internal/v1/"},
            {"BIFROST_URL": "http://user:pass@gateway"}, {"BIFROST_URL": "http://internal?x=y"},
            {"BIFROST_VK": ""}, {"BIFROST_VK": "external-key"}, {"ANALYSIS_MODE": "auto"},
            {"TDECISION_TIMEOUT": "0s"},
        ):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                Settings.from_env({**ENV, **override})
        catalog = yaml.safe_load(CATALOG.read_bytes())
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
            if request.url.host == "presidio-rules":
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

    def test_mandatory_bans_stop_before_c0_and_deduplicate_codes(self):
        self.findings["private text"] = [("PASSWORD", .92), ("USERNAME", .98), ("PERSON", .91)]
        first = self.client.post(ENDPOINT, json=BODY)
        self.assertEqual(first.status_code, 400)
        self.assertEqual(first.json()["error"]["codes"], ["T1"])
        self.assertNotIn("private", first.text)
        self.findings["late"] = [("IP_ADDRESS", .95), ("RU_INN", 1), ("BANK_ACCOUNT", .99)]
        response = self.client.post("/v1/responses", json={"input": ["early", "private text", "late"]})
        self.assertEqual(response.json()["error"]["codes"], ["P1", "B1", "T1", "T2"])
        self.assertEqual(self.decisions, [])
        self.assertEqual(self.targets, [])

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
        self.assertNotIn("findings", error)
        for code in error["codes"]:
            self.assertIn(self.combo.policy.reasons[code], error["message"])
        log = "\n".join(logs.output)
        for expected in ("request_id=combo-test", "rules=combo-v1", "elapsed=", "status=blocked", "codes=T1,T2"):
            self.assertIn(expected, log)
        for private in ("private text", "internal-key", "external-key", "PASSWORD", "probabilities"):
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
        self.assertEqual(self.client.post("/v1/responses", json={"input": exact}).status_code, 200)
        self.assertEqual(self.client.post("/v1/responses", json={"input": oversize}).status_code, 503)
        self.assertEqual(len(self.decisions), 1)
        self.assertEqual(len(self.decisions[0].content), MAX_BODY_BYTES)
        self.assertEqual(len(self.targets), 2)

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
