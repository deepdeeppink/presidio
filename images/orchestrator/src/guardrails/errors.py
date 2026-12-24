import json

from .models import Decision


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

    def __init__(self, codes: tuple[str, ...], reasons: dict[str, str]):
        self.details = {"codes": list(codes)}
        lines = ["Запрос не отправлен."]
        lines.extend(f"{code} — {reasons[code]}" for code in codes)
        lines.append("Повторите запрос после исправления.")
        super().__init__("\n".join(lines))


class SensitiveDataDetected(GuardrailsError):
    status_code = 400
    error_type = "sensitive_data_detected"

    def __init__(self, decision: Decision, level_up: float, limit: int):
        stage = {"presidio_rules": "NER", "presidio_llm": "LLM"}[decision.final_layer]
        findings = []
        lines = ["В запросе обнаружена информация ограниченного доступа."]
        total = 0
        for analysis in decision.analyses:
            segment = analysis.segment
            blocking = [f for f in analysis.findings if f.score >= level_up]
            total += len(blocking)
            if len(findings) >= limit:
                continue
            blocking.sort(key=lambda f: (f.start, f.end))
            for finding in blocking[:limit - len(findings)]:
                start = segment.offset + finding.start
                end = segment.offset + finding.end
                findings.append(dict(
                    finding.as_dict(), source=segment.source, path=segment.path, stage=stage, start=start, end=end,
                ))
                value = json.dumps(finding.value, ensure_ascii=False)
                probability = f"{finding.score:.2%}".replace(".", ",")
                lines.append(
                    f"{finding.entity_type} ({stage}), вероятность {probability}, "
                    f"символы {start + 1}–{end}: {value}"
                )
        if total > limit:
            lines.append(f"Ещё вхождений: {total - limit}.")
        self.details = {
            "findings": findings,
            "findings_total": total,
            "findings_truncated": total > limit,
        }
        super().__init__("\n".join(lines))
