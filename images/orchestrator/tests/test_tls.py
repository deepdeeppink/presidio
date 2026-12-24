import asyncio
import os
import ssl
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from guardrails.config import Settings
from guardrails.errors import AnalyzerUnavailable
from guardrails.models import Segment
from guardrails.presidio import PresidioClient
from guardrails.tika import TikaClient


class TransportTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        ca = Path(directory.name) / "ca.crt"
        ca.write_bytes(b"invalid CA")
        self.enterContext(patch.dict(os.environ, {"SSL_CERT_FILE": str(ca)}))
        self.settings = Settings.from_env({
            "ANALYSIS_MODE": "langextract",
            "PRESIDIO_RULES_URL": "http://presidio-rules:3000",
            "PRESIDIO_LLM_URL": "http://presidio-llm:3000",
            "TIKA_URL": "http://tika:9998",
            "TARGET_LLM_URL": "https://target",
            "TARGET_LLM_KEY": "test",
            "FILE_SIZE_LIMIT": "1024",
            "CA_BUNDLE_PATH": str(ca),
        })

    async def test_http_clients_ignore_invalid_internal_ca(self):
        client = PresidioClient(self.settings, SimpleNamespace(names=(), allow_list=[]))
        self.addAsyncCleanup(client.aclose)
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(200, json=[])):
            result = await client.analyze(
                self.settings.presidio_rules_url, "presidio_rules", Segment("Привет", "request", "")
            )
            self.assertEqual(result.findings, ())
        with patch.object(httpx.AsyncClient, "put", return_value=httpx.Response(200, text="ok")):
            self.assertEqual(await TikaClient(self.settings).extract(b"data", "text/plain"), "ok")

    def test_https_rejects_invalid_internal_ca(self):
        with self.assertRaises(ssl.SSLError):
            self.settings.ssl_context(self.settings.target_llm_url)

    async def test_transport_error_logs_size_without_content_or_path(self):
        client = PresidioClient(self.settings, SimpleNamespace(names=(), allow_list=[]))
        self.addAsyncCleanup(client.aclose)
        segment = Segment("private", "attachment", "private.png")
        with patch.object(httpx.AsyncClient, "post", side_effect=httpx.ReadTimeout("private")) as post:
            with self.assertLogs("guardrails.presidio", level="WARNING") as logs:
                with self.assertRaises(AnalyzerUnavailable):
                    await client.analyze(self.settings.presidio_rules_url, "presidio_rules", segment)
        post.assert_awaited_once()
        self.assertIn("layer=presidio_rules source=attachment text_chars=7", logs.output[0])
        self.assertIn("error=ReadTimeout", logs.output[0])
        self.assertNotIn("private", logs.output[0])

    async def test_connection_attempts_share_the_analyze_deadline(self):
        settings = replace(self.settings, presidio_timeout=0.1)
        client = PresidioClient(settings, SimpleNamespace(names=(), allow_list=[]))
        self.addAsyncCleanup(client.aclose)
        client._client(settings.presidio_rules_url)  # Exclude CA initialization from the short deadline.
        with patch("anyio.connect_tcp", side_effect=ConnectionRefusedError(111, "offline")) as connect:
            with self.assertLogs("guardrails.presidio", level="WARNING") as logs:
                with self.assertRaises(AnalyzerUnavailable):
                    await client.analyze(settings.presidio_rules_url, "presidio_rules", Segment("ping", "request", ""))
        self.assertIn("error=TimeoutError", logs.output[0])
        self.assertLess(connect.await_count, 3)
        self.assertEqual(asyncio.current_task().cancelling(), 0)
