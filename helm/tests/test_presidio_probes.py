import subprocess
import unittest
from pathlib import Path

import yaml


CHART = Path(__file__).resolve().parents[1] / "presidio"


def render(*overrides):
    command = ["helm", "template", "test", str(CHART), "--set", "analysisMode=langextract"]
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
        containers = self.containers()
        for name, threads in (("presidio-rules", 3), ("presidio-llm", 4)):
            with self.subTest(name=name):
                container = containers[name]
                self.assertTrue(container["image"].endswith(":0.2.1"))
                env = {item["name"]: item.get("value") for item in container["env"]}
                self.assertEqual(env["WORKERS"], "1")
                self.assertEqual(env["GUNICORN_CMD_ARGS"], f"--worker-class=gthread --threads={threads}")
                for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
                    self.assertEqual(container[probe]["httpGet"], {"path": "/health", "port": "http"})
                    self.assertGreater(container[probe]["timeoutSeconds"], 1)
                live, ready = container["livenessProbe"], container["readinessProbe"]
                self.assertGreater(live["failureThreshold"], ready["failureThreshold"])
                # A first failed check can coincide with the start of an analysis.
                self.assertGreater((live["failureThreshold"] - 1) * live["periodSeconds"],
                                   float(env.get("NER_TIMEOUT", 120)))

    def test_overrides(self):
        containers = self.containers(
            "presidioRules.threads=2", "presidioRules.livenessFailureThreshold=20",
            "presidioLlm.threads=6", "presidioLlm.livenessFailureThreshold=21",
        )
        for name, threads, failures in (("presidio-rules", 2, 20), ("presidio-llm", 6, 21)):
            container = containers[name]
            args = next(item["value"] for item in container["env"] if item["name"] == "GUNICORN_CMD_ARGS")
            self.assertIn(f"--threads={threads}", args.split())
            self.assertEqual(container["livenessProbe"]["failureThreshold"], failures)

    def test_invalid_settings_fail_rendering(self):
        for name in ("presidioRules", "presidioLlm"):
            for setting in ("threads=1", "threads=2.5", "livenessFailureThreshold=0"):
                with self.subTest(name=name, setting=setting):
                    result = render(f"{name}.{setting}")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"{name}.", result.stderr)
