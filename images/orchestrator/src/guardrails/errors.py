import json
from dataclasses import asdict

from .models import Decision


_SOURCE_NAMES = {"request": "сообщение", "tool_result": "результат инструмента", "attachment": "вложение"}


class GuardrailsError(Exception):
    status_code = 503
    error_type = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ConfigurationError(GuardrailsError):
    error_type = "configuration_error"


class AnalyzerUnavailable(GuardrailsError):
    status_code = 503
    error_type = "analyzer_unavailable"


class TDecisionUnavailable(AnalyzerUnavailable):
    pass


class ContentAnalysisError(GuardrailsError):
    status_code = 422
    error_type = "content_analysis_failed"


class FileSizeLimitExceeded(GuardrailsError):
    status_code = 413
    error_type = "file_size_limit_exceeded"


class UpstreamUnavailable(GuardrailsError):
    status_code = 502
    error_type = "upstream_error"

    def __init__(self, message: str = "Внешняя LLM недоступна"):
        super().__init__(message)


class UpstreamTimeout(GuardrailsError):
    status_code = 504
    error_type = "upstream_timeout"

    def __init__(self):
        super().__init__("Истекло время ожидания ответа внешней LLM")


class PolicyViolation(GuardrailsError):
    status_code = 400
    error_type = "sensitive_data_detected"

    def __init__(self, decision: Decision, reasons: dict[str, str]):
        remaining = decision.findings_total - len(decision.findings)
        self.details = {
            "codes": list(decision.codes),
            "layer": decision.final_layer,
            "findings": [asdict(item) for item in decision.findings],
            "findings_total": decision.findings_total,
            "findings_truncated": remaining > 0,
        }
        lines = ["Запрос не отправлен."]
        lines.extend(f"{code} — {reasons[code]}" for code in decision.codes)
        if decision.findings:
            if decision.final_layer == "tdecision":
                lines.append("Возможные совпадения по данным Presidio. Точное место нарушения не установлено.")
            else:
                lines.append("Совпадения, вызвавшие отказ Presidio")
        for item in decision.findings:
            source = _SOURCE_NAMES[item.source]
            if item.source == "attachment":
                source += " " + json.dumps(item.path, ensure_ascii=False)
            value = json.dumps(item.value, ensure_ascii=False)
            lines.append(
                f"• {item.code} · {item.entity_type} · {source}, символы {item.start + 1}–{item.end} — {value}"
            )
        if remaining:
            lines.append(f"Других совпадений — {remaining}.")
        lines.append("Повторите запрос после исправления.")
        super().__init__("\n".join(lines))
