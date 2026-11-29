from prometheus_client import Counter, Histogram


REQUESTS = Counter("guardrails_requests_total", "Количество обработанных запросов", ("outcome",))
ANALYSIS_DURATION = Histogram(
    "guardrails_analysis_duration_seconds",
    "Длительность анализа по уровням",
    ("layer",),
)
UPSTREAM_DURATION = Histogram(
    "guardrails_upstream_duration_seconds",
    "Длительность получения заголовков ответа upstream",
)
