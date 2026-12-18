import os
import unittest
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

        async def analyze(url, layer, segment):
            findings = tuple(
                Finding("PERSON", "PERSONAL_DATA", score, "test", segment.text[a:b], a, b)
                for a, b, score in [(0, 2, .5), (8, 11, .99), (3, 7, .92)]
            )
            return SegmentAnalysis(layer, segment, findings)

        self.app.state.cascade.client.analyze = analyze
        self.body = {"messages": [{"content": "Я: Иван Лев"}]}

    def test_protocols(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                response = self.client.post(path, json=self.body)
                self.assertEqual(response.status_code, 400)
                error = response.json()["error"]
                self.assertIn('/messages/0/content, символы 4–7: "Иван"', error["message"])
                self.assertNotIn("Лев", error["message"])
                self.assertEqual(error["findings_total"], 2)
                self.assertTrue(error["findings_truncated"])
                finding, = error["findings"]
                self.assertEqual((finding["start"], finding["end"], finding["value"]), (3, 7, "Иван"))
        self.app.state.proxy.forward.assert_not_awaited()

    def test_analyzer_failure(self):
        self.app.state.cascade.client.analyze = AsyncMock(side_effect=AnalyzerUnavailable("offline"))
        response = self.client.post("/v1/messages", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Иван", response.json()["error"]["message"])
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
