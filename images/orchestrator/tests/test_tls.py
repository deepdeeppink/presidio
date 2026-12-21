import os
import ssl
import tempfile
import unittest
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
        segment = Segment("private", "attachment", "private.png")
        with patch.object(httpx.AsyncClient, "post", side_effect=httpx.ReadTimeout("private")):
            with self.assertLogs("guardrails.presidio", level="WARNING") as logs:
                with self.assertRaises(AnalyzerUnavailable):
                    await client.analyze(self.settings.presidio_rules_url, "presidio_rules", segment)
        self.assertIn("layer=presidio_rules source=attachment text_chars=7", logs.output[0])
        self.assertIn("error=ReadTimeout", logs.output[0])
        self.assertNotIn("private", logs.output[0])
