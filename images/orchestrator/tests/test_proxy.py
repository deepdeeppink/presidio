import asyncio
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from guardrails.models import SegmentAnalysis


class Target(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, body))
        mode = self.server.mode
        if mode == "slow_headers":
            time.sleep(1)
            return
        self.send_response(self.server.status)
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
        self.server.mode = "reply"
        self.server.status = 200
        self.body = b'{ "model":"test", "messages":[{"role":"user","content":"what model are you?"}], "stream":false }'
        self.headers = {"Content-Type": "application/json", "X-Request-Id": "test-001"}
        self.path = "/v1/chat/completions"

    def client(self, deadline="10s"):
        env = dict.fromkeys(("PRESIDIO_RULES_URL", "PRESIDIO_LLM_URL", "TIKA_URL"), "http://localhost")
        env.update(
            TARGET_LLM_URL=f"http://127.0.0.1:{self.server.server_port}/v1",
            TARGET_LLM_KEY="private-key", FILE_SIZE_LIMIT="1000",
            TARGET_LLM_READ_TIMEOUT="250ms", RESPONSE_START_TIMEOUT=deadline,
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

    def test_request_and_response_unchanged_with_stage_logs(self):
        client = self.client()
        with self.assertLogs("guardrails", level="INFO") as logs:
            response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertEqual(self.server.requests, [(self.path, self.body)])
        self.assertEqual(response.content, b'{"reply": "ok"}')
        log = "\n".join(logs.output)
        self.assertIn("request_id=test-001 stage=presidio_rules done calls=3", log)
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
        response = self.client().post("/v1/messages", content=body, headers=self.headers)
        self.assertEqual(self.server.requests, [("/v1/messages", body)])
        self.assertEqual(response.content, b"data: first\n\ndata: second\n\n")

    def test_shared_deadline_expiring_during_analysis_blocks_forwarding(self):
        client = self.client(deadline="100ms")

        async def slow(url, layer, segment, *, request_id):
            await asyncio.sleep(.075)
            return SegmentAnalysis(layer, segment, ())

        client.app.state.cascade.client.analyze = slow
        response = client.post(self.path, content=self.body, headers=self.headers)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "analyzer_unavailable")
        self.assertEqual(self.server.requests, [])
