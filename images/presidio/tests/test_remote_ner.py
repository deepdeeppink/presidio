import io
import json
import os
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from presidio_analyzer import AnalyzerEngineProvider

from images.presidio.extensions import remote_ner_recognizer as ner


CONFIG = Path(__file__).resolve().parents[3] / "helm/presidio-config/config"


def response(entities):
    data = {"model": "test", "results": [{"entities": entities}]}
    stream = io.BytesIO(json.dumps(data).encode())
    stream.status = 200
    return stream


class RemoteNerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "ENTITIES_PATH": str(CONFIG / "entities.yaml"),
            "NER_MODE": "http",
            "NER_MODEL": "test",
            "NER_URL": "http://ner",
        }, clear=True))
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))
        self.recognizer = ner.RemoteNerRecognizer()

    def test_person_labels_preserve_ner_confidence_without_aggregate_duplicates(self):
        engine = AnalyzerEngineProvider(
            CONFIG / "analyzer.yaml", CONFIG / "nlp.yaml", CONFIG / "rules-registry.yaml"
        ).create_engine()
        for label in ("PERSON", "full_name", "ru_pii_person"):
            for text, score in (("Серёга", 1.0), ("Петров", .99), ("Иван Петров", .87)):
                with self.subTest(label=label, text=text):
                    findings = [{"text": text, "start": 0, "end": len(text), "confidence": score}]
                    self.urlopen.return_value = response({label: findings, "ru_pii": findings})
                    results = engine.analyze(text=text, language="ru", entities=["PERSON"])
                    self.assertEqual([(r.entity_type, r.score) for r in results], [("PERSON", score)])

    def test_person_rule_does_not_match_ordinary_russian_sentences(self):
        engine = AnalyzerEngineProvider(
            CONFIG / "analyzer.yaml", CONFIG / "nlp.yaml", CONFIG / "rules-registry.yaml"
        ).create_engine()
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        for text in ("Серёга", "Привет, Серёга!", "Серёга напиши отчёт", "Как собрать проект",
                     "как собрать проект", "подготовь отчёт за прошлую неделю", "челленджу"):
            with self.subTest(text=text):
                self.assertEqual(engine.analyze(text=text, language="ru", entities=["PERSON"]), [])
        for text, span in (("Иван Петров", "Иван Петров"), ("Иван Сергеевич Петров", "Иван Сергеевич Петров"),
                           ("Фамилия: Петров", "Петров"), ("фамилия = петров-сидоров", "петров-сидоров")):
            with self.subTest(text=text):
                result, = engine.analyze(text=text, language="ru", entities=["PERSON"])
                self.assertEqual((text[result.start:result.end], result.score), (span, .45))

    def test_passport_rule_ignores_only_numeric_json_timestamps(self):
        engine = AnalyzerEngineProvider(
            CONFIG / "analyzer.yaml", CONFIG / "nlp.yaml", CONFIG / "rules-registry.yaml"
        ).create_engine()
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        text = '{"updated_at":1798116432, "created_at" : 1798116428}'
        self.assertEqual(engine.analyze(text=text, language="ru", entities=["RU_PASSPORT"]), [])
        for value in ("1234567890", "1234-567890", "1234 567890"):
            with self.subTest(value=value):
                text = '{"created_at":1798116428,"passport":"' + value + '"}'
                result, = engine.analyze(text=text, language="ru", entities=["RU_PASSPORT"])
                self.assertEqual((text[result.start:result.end], result.score), (value, .70))

    def test_internal_url_matches_uralsib_in_host_only(self):
        engine = AnalyzerEngineProvider(
            CONFIG / "analyzer.yaml", CONFIG / "nlp.yaml", CONFIG / "rules-registry.yaml"
        ).create_engine()
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        for url in (
            "https://uralsib.ru",
            "http://portal.UralSib.local:8080/report?id=7#totals",
            "https://api.uralsibbank.ru/health",
            "https://my-uralsib-app.example.org",
        ):
            with self.subTest(url=url):
                text = f'Открыть "{url}"'
                result, = engine.analyze(text=text, language="ru", entities=["INTERNAL_URL"])
                self.assertEqual(text[result.start:result.end], url)
                self.assertEqual(result.score, .95)
        for text in (
            "https://portal.internal/report", "https://example.org/uralsib",
            "https://example.org?q=uralsib", "https://example.org#uralsib",
            "https://uralsib@example.org", "слово uralsib",
        ):
            with self.subTest(text=text):
                self.assertEqual(engine.analyze(text=text, language="ru", entities=["INTERNAL_URL"]), [])

    def test_windows_cover_long_input_and_keep_global_offsets_and_max_score(self):
        phone = "+7 999 123-45-67"
        # One phone crosses the first cut, one occurs in two windows, one ends at EOF.
        positions = [505, 820, 1270 - len(phone)]
        chars = list("📝" + "я" * 1269)
        for start in positions:
            chars[start:start + len(phone)] = phone
        text = "".join(chars)
        sent = []

        def detect(request, timeout):
            self.assertEqual(request.full_url, "http://ner/v1/pii")
            window = json.loads(request.data)["text"]
            sent.append(window)
            findings = []
            start = window.find(phone)
            while start >= 0:
                findings.append({
                    "text": phone, "start": start, "end": start + len(phone),
                    "confidence": .96 if len(sent) == 2 else .5,
                })
                start = window.find(phone, start + len(phone))
            return response({"ru_pii_phone": findings, "ru_pii": findings})

        self.urlopen.side_effect = detect
        results = self.recognizer.analyze(text, ["RU_PHONE_NUMBER"])
        self.assertEqual(sent, [text[:512], text[384:896], text[768:]])
        self.assertEqual([r.start for r in results], positions)
        self.assertEqual([r.score for r in results], [.96, .96, .5])
        for result in results:
            self.assertEqual(result.entity_type, "RU_PHONE_NUMBER")
            self.assertEqual(text[result.start:result.end], phone)

    def test_rules_still_analyze_the_complete_text(self):
        os.environ.update(NER_CHUNK_SIZE="16", NER_CHUNK_OVERLAP="4")
        engine = AnalyzerEngineProvider(
            CONFIG / "analyzer.yaml", CONFIG / "nlp.yaml", CONFIG / "rules-registry.yaml"
        ).create_engine()
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        text = "Телефон: +7 999 123-45-67"
        results = engine.analyze(text=text, language="ru", entities=["RU_PHONE_NUMBER"])
        self.assertEqual(self.urlopen.call_count, 2)
        self.assertEqual([text[r.start:r.end] for r in results], ["+7 999 123-45-67"])

    def test_no_extra_call_for_short_text_or_exact_window_end(self):
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        for size, calls in [(1, 1), (512, 1), (513, 2), (896, 2), (897, 3)]:
            with self.subTest(size=size):
                self.urlopen.reset_mock()
                self.assertEqual(self.recognizer.analyze("а" * size, []), [])
                self.assertEqual(self.urlopen.call_count, calls)

    def test_http_failure_in_second_window_aborts_without_retry_or_body_in_error(self):
        error = urllib.error.HTTPError("http://ner/v1/pii", 502, "private", {}, io.BytesIO(b"private"))
        self.urlopen.side_effect = [response({}), error]
        with self.assertRaisesRegex(RuntimeError, r"HTTP 502 .*offset=384, chunk_chars=512") as caught:
            self.recognizer.analyze("private" * 200, [])
        self.assertNotIn("private", str(caught.exception))
        self.assertEqual(self.urlopen.call_count, 2)

    def test_invalid_finding_is_checked_against_its_window(self):
        invalid = {"start": 0, "end": 1, "confidence": .99, "text": "а"}
        self.urlopen.side_effect = [response({}), response({"ru_pii_person": [invalid]})]
        with self.assertRaisesRegex(RuntimeError, "не совпадает.*offset=384"):
            self.recognizer.analyze("а" * 384 + "б" * 200, ["PERSON"])

    def test_timeout_budget_is_shared(self):
        self.urlopen.side_effect = lambda *args, **kwargs: response({})
        with patch.object(ner, "monotonic", side_effect=[0, 70, 121]):
            with self.assertRaisesRegex(RuntimeError, "NER_TIMEOUT.*offset=384"):
                self.recognizer.analyze("я" * 896, [])
        self.assertEqual([call.kwargs["timeout"] for call in self.urlopen.call_args_list], [120, 50])

    def test_invalid_window_configuration(self):
        for size, overlap in [(0, 1), (10, 0), (10, -1), (10, 10), (10, 11)]:
            with self.subTest(size=size, overlap=overlap):
                os.environ.update(NER_CHUNK_SIZE=str(size), NER_CHUNK_OVERLAP=str(overlap))
                with self.assertRaises(ValueError):
                    ner.RemoteNerRecognizer()
