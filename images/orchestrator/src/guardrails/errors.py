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


class AuditUnavailable(GuardrailsError):
    status_code = 503
    error_type = "audit_unavailable"


class ContentAnalysisError(GuardrailsError):
    status_code = 422
    error_type = "content_analysis_failed"


class FileSizeLimitExceeded(GuardrailsError):
    status_code = 413
    error_type = "file_size_limit_exceeded"


class UpstreamUnavailable(GuardrailsError):
    status_code = 502
    error_type = "upstream_error"

    def __init__(self):
        super().__init__("Внешняя LLM недоступна")


class SensitiveDataDetected(GuardrailsError):
    status_code = 400
    error_type = "sensitive_data_detected"

    def __init__(self, decision):
        super().__init__("В запросе обнаружена информация ограниченного доступа")
        self.decision = decision
