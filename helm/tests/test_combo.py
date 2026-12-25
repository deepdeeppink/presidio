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

    def test_single_analyzer_and_shared_configuration(self):
        analyzers = self.manifests("presidio", "replicaCount=2")
        self.assertEqual(set(analyzers), {("Deployment", "presidio"), ("Service", "presidio"),
                                          ("PodDisruptionBudget", "presidio")})
        config = self.manifests("presidio-config")
        self.assertEqual(set(config), {("ConfigMap", "presidio-config"), ("ConfigMap", "guardrails-entities")})
        catalog = yaml.safe_load(config["ConfigMap", "guardrails-entities"]["data"]["entities.yaml"])
        self.assertEqual(catalog, yaml.safe_load((HELM / "presidio-config/config/entities.yaml").read_bytes()))
        self.assertEqual(set(catalog["combo"]["reasons"]), {"P1", "B1", "T1", "T2"})

    def test_presidio_name_matches_across_charts(self):
        analyzers = self.manifests("presidio", "replicaCount=2")
        config = self.manifests("presidio-config")
        gateway = self.manifests("orchestrator")
        pod = analyzers["Deployment", "presidio"]["spec"]["template"]
        component = {"app.kubernetes.io/component": "presidio"}
        self.assertEqual(pod["metadata"]["labels"]["app.kubernetes.io/component"], "presidio")
        self.assertEqual(pod["spec"]["containers"][0]["name"], "presidio")
        service = analyzers["Service", "presidio"]["spec"]
        self.assertLessEqual(service["selector"].items(), pod["metadata"]["labels"].items())
        self.assertEqual(analyzers["PodDisruptionBudget", "presidio"]["spec"]["selector"]["matchLabels"], component)
        volumes = {v["name"]: v for v in pod["spec"]["volumes"]}
        self.assertEqual(volumes["config"]["configMap"]["name"], "presidio-config")
        self.assertIn(("ConfigMap", "presidio-config"), config)
        deployment = gateway["Deployment", "guardrails-orchestrator"]
        container, = deployment["spec"]["template"]["spec"]["containers"]
        env = {item["name"]: item.get("value") for item in container["env"]}
        self.assertEqual(env["PRESIDIO_RULES_URL"], f"http://presidio:{service['ports'][0]['port']}")

    def test_internal_services_without_network_policies(self):
        for chart in ("orchestrator", "presidio", "presidio-config"):
            with self.subTest(chart=chart):
                manifests = self.manifests(chart)
                for (kind, _), doc in manifests.items():
                    self.assertNotIn(kind, {"NetworkPolicy", "Ingress"})
                    if kind == "Service":
                        self.assertEqual(doc["spec"]["type"], "ClusterIP")

    def test_combo_uses_dedicated_secret_key_and_bifrost_url(self):
        manifests = self.manifests("orchestrator", "bifrost.url=http://bifrost.internal:9090", "existingSecret=gateway",
                                   "orchestrator.levelDown=0.25")
        deployment = manifests["Deployment", "guardrails-orchestrator"]
        container, = deployment["spec"]["template"]["spec"]["containers"]
        env = {item["name"]: item for item in container["env"]}
        self.assertEqual(env["LEVEL_DOWN"]["value"], "0.25")
        self.assertEqual(env["TDECISION_TIMEOUT"]["value"], "40s")
        self.assertEqual(env["TDECISION_CHUNK_BYTES"]["value"], "7168")
        self.assertEqual(env["BIFROST_URL"]["value"], "http://bifrost.internal:9090")
        self.assertEqual(env["BIFROST_VK"]["valueFrom"]["secretKeyRef"], {"name": "gateway", "key": "bifrost-vk"})
        self.assertEqual(env["TARGET_LLM_KEY"]["valueFrom"]["secretKeyRef"], {"name": "gateway", "key": "target-llm-key"})
        self.assertEqual({name for name, item in env.items() if "valueFrom" in item}, {"TARGET_LLM_KEY", "BIFROST_VK"})

    def test_bifrost_requires_root_url_and_key_reference(self):
        for value in ("bifrost.url=http://bifrost/v1", "bifrost.secretKey=",
                      "bifrost.chunkBytes=4095", "bifrost.chunkBytes=262145", "bifrost.chunkBytes=1.5"):
            with self.subTest(value=value):
                self.assertNotEqual(render("orchestrator", value).returncode, 0)

    def test_excerpt_limit_is_bounded_and_can_be_disabled(self):
        for overrides, expected in (([], "3"), (["orchestrator.errorFindingsLimit=0"], "0"),
                                    (["orchestrator.errorFindingsLimit=2"], "2")):
            manifests = self.manifests("orchestrator", *overrides)
            deployment = manifests["Deployment", "guardrails-orchestrator"]
            container, = deployment["spec"]["template"]["spec"]["containers"]
            env = {item["name"]: item.get("value") for item in container["env"]}
            self.assertEqual(env["ERROR_FINDINGS_LIMIT"], expected)
        for invalid in ("-1", "4", "true", "1.5"):
            self.assertNotEqual(render("orchestrator", "orchestrator.errorFindingsLimit=" + invalid).returncode, 0)
