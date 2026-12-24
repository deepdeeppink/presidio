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
        container = self.containers()["presidio"]
        self.assertTrue(container["image"].endswith(":0.4.0"))
        self.assertFalse(any("valueFrom" in item for item in container["env"]))
        env = {item["name"]: item.get("value") for item in container["env"]}
        self.assertEqual(env["WORKERS"], "1")
        self.assertEqual(env["GUNICORN_CMD_ARGS"], "--worker-class=gthread --threads=3")
        for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
            self.assertEqual(container[probe]["httpGet"], {"path": "/health", "port": "http"})
            self.assertGreater(container[probe]["timeoutSeconds"], 1)
        live, ready = container["livenessProbe"], container["readinessProbe"]
        self.assertGreater(live["failureThreshold"], ready["failureThreshold"])
        # A first failed check can coincide with the start of an analysis.
        self.assertGreater((live["failureThreshold"] - 1) * live["periodSeconds"],
                           float(env.get("NER_TIMEOUT", 120)))

    def test_overrides(self):
        container = self.containers(
            "presidioRules.threads=2", "presidioRules.livenessFailureThreshold=20",
        )["presidio"]
        args = next(item["value"] for item in container["env"] if item["name"] == "GUNICORN_CMD_ARGS")
        self.assertIn("--threads=2", args.split())
        self.assertEqual(container["livenessProbe"]["failureThreshold"], 20)

    def test_invalid_settings_fail_rendering(self):
        for setting in ("threads=1", "threads=2.5", "livenessFailureThreshold=0"):
            with self.subTest(setting=setting):
                result = render(f"presidioRules.{setting}")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("presidioRules.", result.stderr)
