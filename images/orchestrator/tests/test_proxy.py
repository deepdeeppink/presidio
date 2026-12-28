import asyncio
import gzip
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from guardrails.errors import ConfigurationError
from guardrails.models import SegmentAnalysis


class Target(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, body))
        self.server.last_headers = self.headers
        mode = self.server.mode
        if mode == "slow_headers":
            time.sleep(1)
            return
        self.send_response(self.server.status)
        if mode == "negotiate":
            encoding = self.headers.get("Accept-Encoding", "")
            self.server.encodings.append(encoding)
            data = b'{"reply": "ok"}'
            if "gzip" in encoding:
                data = gzip.compress(data, mtime=0)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if mode == "events":
            self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if mode == "slow_body":
            time.sleep(1)
        elif mode == "events":
            self.wfile.write(b"data: first\n\n")
            self.wfile.flush()
            time.sleep(.02)
            self.wfile.write(b"data: second\n\n")
        elif mode == "reply":
            self.wfile.write(b'{"reply": "ok"}')

    def log_message(self, *args):
        pass


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Target)
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.requests = []
        self.server.encodings = []
        self.server.mode = "reply"
        self.server.status = 200
        self.body = b'{ "model":"test", "messages":[{"role":"user","content":"what model are you?"}], "stream":false }'
        self.headers = {"Content-Type": "application/json", "X-Request-Id": "test-001"}
        self.path = "/v1/chat/completions"

    def client(self, deadline="10s", concurrency=2, params="{}", target_headers="{}"):
        env = dict.fromkeys(("PRESIDIO_RULES_URL", "BIFROST_URL", "TIKA_URL"), "http://localhost")
        env.update(
            BIFROST_VK="internal-test",
            TARGET_LLM_EXTRA_PARAMS=params,
            TARGET_LLM_HEADERS=target_headers,
            TARGET_LLM_URL=f"http://127.0.0.1:{self.server.server_port}/v1",
            TARGET_LLM_KEY="private-key", FILE_SIZE_LIMIT="1000",
            TARGET_LLM_READ_TIMEOUT="250ms", RESPONSE_START_TIMEOUT=deadline,
            PRESIDIO_RULES_CONCURRENCY=str(concurrency),
            ENTITIES_PATH=str(Path(__file__).resolve().parents[3] / "helm/presidio-config/config/entities.yaml"),
        )
        with patch.dict(os.environ, env, clear=True):
            from guardrails.app import create_app
            app = create_app()

        async def allow(url, layer, segment, *, request_id):
            self.assertEqual(request_id, "test-001")
            return SegmentAnalysis(layer, segment, ())

        app.state.cascade.client.analyze = allow
        return self.enterContext(TestClient(app))

    def test_target_headers_override_client_once(self):
        client = self.client(target_headers='{"User-Agent":"BankGateway/1.0","X-Client-Name":"assistant"}')
        headers = self.headers | {"user-agent": "original", "X-Other": "keep"}
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = client.post(self.path, content=self.body, headers=headers)
        self.assertEqual(response.status_code, 200)
        sent = self.server.last_headers
        self.assertEqual(sent.get_all("User-Agent"), ["BankGateway/1.0"])
        self.assertEqual(sent["X-Client-Name"], "assistant")
        self.assertEqual(sent["X-Other"], "keep")
        self.assertEqual(sent["Authorization"], "Bearer private-key")
        self.assertEqual(self.server.requests, [(self.path, self.body)])
        self.assertNotIn("BankGateway", "\n".join(logs.output))

    def test_invalid_target_headers_fail_at_startup(self):
        for headers in ("[]", "{", '{"X":1}', '{"X":"a","x":"b"}', '{"Bad Name":"a"}',
                        '{"X":"a\\r\\nb"}', '{"Authorization":"a"}', '{"Content-Length":"1"}',
                        '{"X-Session-Id":"a"}', '{"X-BF-VK":"a"}'):
            with self.subTest(headers=headers), self.assertRaises(ConfigurationError):
                self.client(target_headers=headers)

    def test_generation_defaults(self):
        params = {"tools": [{"type": "web_search", "force_search": True, "max_keyword": 2}],
                  "tool_choice": "auto", "stream": True}
        client = self.client(params=json.dumps(params))
        for path in (self.path, "/v1/messages", "/v1/responses", "/v1/completions"):
            response = client.post(path, content=self.body, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            sent = self.server.requests[-1][1]
            self.assertEqual(json.loads(sent), params | json.loads(self.body))
            self.assertTrue(sent.startswith(self.body[:-1]))

    def test_defaults_leave_client_tools_and_other_endpoints_untouched(self):
        client = self.client(params='{"tools":[{"type":"web_search"}],"tool_choice":"auto"}')
        body = self.body[:-1] + b', "tools": [], "tool_choice": "none"}'
        client.post(self.path, content=body, headers=self.headers)
        client.post("/v1/embeddings", content=self.body, headers=self.headers)
        self.assertEqual(self.server.requests, [(self.path, body), ("/v1/embeddings", self.body)])

    def test_invalid_defaults_fail_at_startup(self):
        for params in ("[]", "{", '{"messages":[]}', '{"x":1,"x":2}', '{"x":1e999}'):
            with self.subTest(params=params), self.assertRaises(ConfigurationError):
                self.client(params=params)

    def test_request_and_response_unchanged_with_stage_logs(self):
        client = self.client()
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertEqual(self.server.requests, [(self.path, self.body)])
        self.assertEqual(response.content, b'{"reply": "ok"}')
        log = "\n".join(logs.output)
        self.assertIn("request_id=test-001 stage=presidio_rules done calls=1", log)
        self.assertIn("segments=1 unique=1 workers=1 fields=messages.content=1", log)
        self.assertIn("request_id=test-001 stage=target_headers status=200", log)
        self.assertIn("request_id=test-001 stage=target_body done bytes=15", log)
        self.assertNotIn("what model", log)
        self.assertNotIn("private-key", log)

    def test_no_headers_or_stalled_first_byte_returns_json_timeout(self):
        client = self.client()
        for mode in ("slow_headers", "slow_body"):
            with self.subTest(mode=mode):
                self.server.mode = mode
                response = client.post(self.path, content=self.body, headers=self.headers)
                self.assertEqual(response.status_code, 504)
                self.assertEqual(response.json()["error"]["code"], "upstream_timeout")
        self.assertEqual(len(self.server.requests), 2)

    def test_plain_curl_receives_uncompressed_json(self):
        self.server.mode = "negotiate"
        client = self.client()
        client.headers.pop("accept-encoding", None)
        response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertNotIn("accept-encoding", response.request.headers)
        self.assertEqual(self.server.encodings, ["identity"])
        self.assertNotIn("content-encoding", response.headers)
        self.assertEqual(response.content, b'{"reply": "ok"}')
        self.assertEqual(int(response.headers["content-length"]), len(response.content))
        self.assertEqual(self.server.requests, [(self.path, self.body)])

    def test_preserve_explicit_accept_encoding_and_compressed_response(self):
        self.server.mode = "negotiate"
        client = self.client()
        for encoding in ("gzip", "identity", ""):
            with self.subTest(encoding=encoding):
                headers = {**self.headers, "Accept-Encoding": encoding}
                response = client.post(self.path, content=self.body, headers=headers)
                self.assertEqual(self.server.encodings[-1], encoding)
                self.assertEqual(response.headers.get("content-encoding"), "gzip" if encoding == "gzip" else None)
                self.assertEqual(response.content, b'{"reply": "ok"}')
                wire = gzip.compress(response.content, mtime=0) if encoding == "gzip" else response.content
                self.assertEqual(int(response.headers["content-length"]), len(wire))

    def test_empty_success_is_a_gateway_error_and_upstream_status_is_preserved(self):
        client = self.client()
        self.server.mode = "empty"
        response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "upstream_error")
        self.server.status = 504
        response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertEqual((response.status_code, response.content), (504, b""))

    def test_stream_keeps_first_and_later_chunks(self):
        self.server.mode = "events"
        body = self.body.replace(b"false", b"true")
        with self.assertLogs("guardrails.proxy") as captured:
            response = self.client().post("/v1/messages", content=body, headers=self.headers)
        self.assertIn("encoding=identity sse=True", captured.output[0])
        self.assertIn("stage=target_body first bytes=", captured.output[1])
        self.assertEqual(self.server.requests, [("/v1/messages", body)])
        self.assertEqual(response.content, b"data: first\n\ndata: second\n\n")

    def test_shared_deadline_expiring_during_analysis_blocks_forwarding(self):
        client = self.client(deadline="100ms")

        async def slow(url, layer, segment, *, request_id):
            await asyncio.sleep(.075)
            return SegmentAnalysis(layer, segment, ())

        client.app.state.cascade.client.analyze = slow
        with self.assertLogs("guardrails.presidio") as captured:
            response = client.post("/v1/responses", json={"input": ["one", "two", "three"]}, headers=self.headers)
        self.assertIn("stage=presidio_rules stopped completed=", captured.output[-1])
        self.assertIn("planned=3", captured.output[-1])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "analyzer_unavailable")
        self.assertEqual(self.server.requests, [])

    def test_analysis_failure_cancels_sibling_and_prevents_forwarding(self):
        from guardrails.errors import AnalyzerUnavailable

        client = self.client()
        started = asyncio.Event()
        stopped = []

        async def analyze(url, layer, segment, *, request_id):
            if segment.path == "/input/0":
                await started.wait()
                raise AnalyzerUnavailable("test failure")
            started.set()
            try:
                await asyncio.sleep(5)
            finally:
                stopped.append(segment.path)

        client.app.state.cascade.client.analyze = analyze
        response = client.post("/v1/responses", json={"input": ["one", "two", "three"]}, headers=self.headers)
        self.assertEqual(stopped, ["/input/1"])
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("test failure", response.text)
        self.assertIn("Не удалось завершить проверку", response.json()["error"]["message"])
        self.assertEqual(self.server.requests, [])

    def test_parallel_rules_restore_order_and_check_duplicates_once(self):
        from guardrails.models import Finding

        client = self.client()
        calls = []
        second = asyncio.Event()

        async def detect(url, layer, segment, *, request_id):
            calls.append(segment.text)
            if segment.text == "first":
                await second.wait()
            else:
                second.set()
            finding = Finding("PERSON", .5, 0, len(segment.text), "test")
            return SegmentAnalysis(layer, segment, (finding,))

        async def check(message, hints, *, request_id):
            self.assertEqual(message, "first\nsecond\nfirst")
            return ("P1",)

        client.app.state.cascade.combo.check = check
        client.app.state.cascade.client.analyze = detect
        with self.assertLogs("guardrails.presidio") as captured:
            response = client.post(self.path, json={"input": ["first", "second", "first"], "private-key": "x"},
                                   headers=self.headers)
        self.assertCountEqual(calls, ["first", "second"])
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertEqual(error["codes"], ["P1"])
        self.assertEqual([item["value"] for item in error["findings"]], ["first", "second", "first"])
        self.assertTrue(all(item["possible"] for item in error["findings"]))
        self.assertIn("segments=3 unique=2 workers=2 fields=input=3", captured.output[0])
        self.assertNotIn("private-key", "\n".join(captured.output))
        self.assertEqual(self.server.requests, [])

    def test_rules_limit_is_shared_across_requests(self):
        from guardrails.models import Segment

        cascade = self.client().app.state.cascade
        active = peak = completed = 0

        async def analyze(url, layer, segment, *, request_id):
            nonlocal active, peak, completed
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(.01)
            active -= 1
            completed += 1
            return SegmentAnalysis(layer, segment, ())

        async def concurrent_requests():
            cascade.client.analyze = analyze
            segments = tuple(Segment(str(i), "request", "/input") for i in range(8))
            return await asyncio.gather(*(cascade.analyze(segments) for _ in range(3)))

        decisions = asyncio.run(concurrent_requests())
        self.assertEqual(peak, 2)
        self.assertEqual(completed, 24)
        self.assertTrue(all(d.allowed for d in decisions))
