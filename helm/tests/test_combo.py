import subprocess
import unittest
from pathlib import Path

import yaml


HELM = Path(__file__).resolve().parents[1]


def render(chart, *overrides):
    args = ["helm", "template", "test", str(HELM / chart)]
    for item in overrides:
        args.extend(["--set", item])
    return subprocess.run(args, capture_output=True, encoding="utf-8")


class ComboChartsTest(unittest.TestCase):
    def manifests(self, chart, *overrides):
        result = render(chart, *overrides)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {(doc["kind"], doc["metadata"]["name"]): doc
                for doc in yaml.safe_load_all(result.stdout) if doc}

    def test_default_install_has_no_langextract_resources(self):
        analyzers = self.manifests("presidio", "replicaCount=2")
        self.assertEqual(set(analyzers), {("Deployment", "presidio-rules"), ("Service", "presidio-rules"),
                                          ("NetworkPolicy", "presidio-rules"), ("PodDisruptionBudget", "presidio-rules")})
        config = self.manifests("presidio-config")
        self.assertNotIn(("ConfigMap", "presidio-llm-config"), config)
        catalog = yaml.safe_load(config["ConfigMap", "guardrails-entities"]["data"]["entities.yaml"])
        self.assertEqual(catalog, yaml.safe_load((HELM / "presidio-config/config/entities.yaml").read_bytes()))
        self.assertEqual(set(catalog["combo"]["reasons"]), {"P1", "B1", "T1", "T2"})

    def test_combo_uses_dedicated_secret_key_and_bifrost_egress(self):
        manifests = self.manifests("orchestrator", "bifrost.namespace=internal", "bifrost.port=9090",
                                   "bifrost.url=http://bifrost.internal:9090", "existingSecret=gateway",
                                   "orchestrator.levelDown=0.25")
        deployment = manifests["Deployment", "guardrails-orchestrator"]
        container, = deployment["spec"]["template"]["spec"]["containers"]
        env = {item["name"]: item for item in container["env"]}
        self.assertNotIn("PRESIDIO_LLM_URL", env)
        self.assertEqual(env["LEVEL_DOWN"]["value"], "0.25")
        self.assertEqual(env["ANALYSIS_MODE"]["value"], "combo")
        self.assertEqual(env["TDECISION_TIMEOUT"]["value"], "40s")
        self.assertEqual(env["BIFROST_URL"]["value"], "http://bifrost.internal:9090")
        self.assertEqual(env["BIFROST_VK"]["valueFrom"]["secretKeyRef"], {"name": "gateway", "key": "bifrost-vk"})
        egress = manifests["NetworkPolicy", "guardrails-orchestrator"]["spec"]["egress"]
        self.assertIn({
            "to": [{"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "internal"}}}],
            "ports": [{"port": 9090, "protocol": "TCP"}],
        }, egress)
        self.assertNotIn("presidio-llm", str(manifests))

    def test_rollback_is_explicit(self):
        mode = "analysisMode=langextract"
        self.assertIn(("ConfigMap", "presidio-llm-config"), self.manifests("presidio-config", mode))
        manifests = self.manifests("orchestrator", mode)
        self.assertNotIn("BIFROST_VK", str(manifests))
        self.assertIn("PRESIDIO_LLM_URL", str(manifests))

    def test_invalid_mode_and_non_root_url_fail(self):
        for chart in ("presidio", "presidio-config", "orchestrator"):
            with self.subTest(chart=chart):
                self.assertNotEqual(render(chart, "analysisMode=other").returncode, 0)
        self.assertNotEqual(render("orchestrator", "bifrost.url=http://bifrost/v1").returncode, 0)
