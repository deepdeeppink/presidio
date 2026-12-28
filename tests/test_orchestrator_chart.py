import subprocess
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def render(*args):
    output = subprocess.check_output(
        ["helm", "template", "release", "helm/orchestrator", "--set", "replicaCount=2", *args],
        cwd=ROOT, stderr=subprocess.PIPE,
    )
    return {doc["kind"]: doc for doc in yaml.safe_load_all(output)}


class OrchestratorChartTest(unittest.TestCase):
    def test_isolated_instances_with_shared_presidio(self):
        releases = {"": render()}
        for suffix in ("chat", "code"):
            releases[suffix] = render("-f", f"examples/orchestrator/{suffix}.yaml")
        for suffix, resources in releases.items():
            name = "guardrails-orchestrator" + (f"-{suffix}" if suffix else "")
            self.assertEqual(set(resources), {"Deployment", "Service", "PodDisruptionBudget"})
            for kind, resource in resources.items():
                self.assertEqual(resource["metadata"]["name"], name)
                selector = resource["spec"]["selector"]
                if kind != "Service":
                    selector = selector["matchLabels"]
                for other, rendered in releases.items():
                    labels = rendered["Deployment"]["spec"]["template"]["metadata"]["labels"]
                    self.assertEqual(selector.items() <= labels.items(), suffix == other)
            pod = resources["Deployment"]["spec"]["template"]["spec"]
            env = {item["name"]: item for item in pod["containers"][0]["env"]}
            self.assertEqual(env["PRESIDIO_RULES_URL"]["value"], "http://presidio:3000")
            volumes = {v["name"]: v for v in pod["volumes"]}
            self.assertEqual(volumes["entities"]["configMap"]["name"], "guardrails-entities")
            key = env["TARGET_LLM_KEY"]["valueFrom"]["secretKeyRef"]
            self.assertEqual(key, {"name": "guardrails", "key": "target-llm-" + (suffix or "key")})
            if suffix:
                self.assertEqual(env["TARGET_LLM_URL"]["value"], f"http://{suffix}-llm:8000")

    def test_legacy_deployment_selector(self):
        deployment = render("--set", "nameOverride=custom")["Deployment"]
        self.assertEqual(deployment["spec"]["selector"]["matchLabels"], {
            "app.kubernetes.io/name": "custom", "app.kubernetes.io/component": "orchestrator",
        })

    def test_invalid_suffix_fails_instead_of_truncating(self):
        for suffix in ("bad.name", "-chat", "chat-", "x" * 40):
            with self.subTest(suffix=suffix), self.assertRaises(subprocess.CalledProcessError):
                render("--set-string", "instanceName=" + suffix)
