import subprocess
import unittest
from pathlib import Path

import yaml


CHART = Path(__file__).resolve().parents[1] / "presidio"


def render(*overrides):
    command = ["helm", "template", "test", str(CHART)]
    for override in overrides:
        command.extend(["--set", override])
    return subprocess.run(command, capture_output=True, encoding="utf-8")


class PresidioProbesTest(unittest.TestCase):
    def containers(self, *overrides):
        rendered = render(*overrides)
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        return {
            doc["metadata"]["name"]: doc["spec"]["template"]["spec"]["containers"][0]
            for doc in yaml.safe_load_all(rendered.stdout)
            if doc and doc["kind"] == "Deployment"
        }

    def test_existing_image_can_serve_health_during_analysis(self):
        containers = self.containers("image.tag=0.2.0")
        llm = containers["presidio-llm"]
        self.assertTrue(llm["image"].endswith(":0.2.0"))
        env = {item["name"]: item.get("value") for item in llm["env"]}
        self.assertEqual(env["WORKERS"], "1")
        self.assertEqual(env["GUNICORN_CMD_ARGS"], "--worker-class=gthread --threads=4")
        self.assertNotIn("GUNICORN_CMD_ARGS", [item["name"] for item in containers["presidio-rules"]["env"]])
        for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
            self.assertEqual(llm[probe]["httpGet"], {"path": "/health", "port": "http"})
        live, ready = llm["livenessProbe"], llm["readinessProbe"]
        self.assertGreater(live["failureThreshold"], ready["failureThreshold"])
        # A first failed check can coincide with the start of an analysis.
        self.assertGreater((live["failureThreshold"] - 1) * live["periodSeconds"], 120)

    def test_overrides(self):
        llm = self.containers("presidioLlm.threads=6", "presidioLlm.livenessFailureThreshold=21")["presidio-llm"]
        args = next(item["value"] for item in llm["env"] if item["name"] == "GUNICORN_CMD_ARGS")
        self.assertIn("--threads=6", args.split())
        self.assertEqual(llm["livenessProbe"]["failureThreshold"], 21)

    def test_invalid_settings_fail_rendering(self):
        for setting in ("threads=1", "threads=2.5", "livenessFailureThreshold=0"):
            with self.subTest(setting=setting):
                result = render(f"presidioLlm.{setting}")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("presidioLlm.", result.stderr)
