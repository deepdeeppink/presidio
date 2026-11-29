import os
import re
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from .errors import ConfigurationError


_DURATION = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m)$")


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigurationError(f"Не задана обязательная переменная {name}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} должна быть true или false")


def _duration(env: Mapping[str, str], name: str, default: str) -> float:
    value = env.get(name, default).strip()
    match = _DURATION.fullmatch(value)
    if not match:
        raise ConfigurationError(f"{name} должна иметь формат 500ms, 30s или 5m")
    multiplier = {"ms": 0.001, "s": 1.0, "m": 60.0}[match.group(2)]
    seconds = float(match.group(1)) * multiplier
    if seconds <= 0:
        raise ConfigurationError(f"{name} должна быть положительной")
    return seconds


def _url(value: str, name: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(f"{name} должна содержать абсолютный HTTP(S) URL")
    return value.rstrip("/")


@dataclass(frozen=True)
class Settings:
    server_address: str
    entities_path: str
    level_up: float
    level_down: float
    error_findings_limit: int
    file_size_limit: int
    session_header: str
    request_id_header: str
    log_level: str
    presidio_rules_url: str
    presidio_llm_url: str
    presidio_timeout: float
    presidio_tls_verify: bool
    target_llm_url: str
    target_llm_key: str
    target_connect_timeout: float
    target_tls_verify: bool
    s3_endpoint: str
    s3_bucket: str
    s3_access_key_id: str
    s3_secret_access_key: str
    s3_region: str | None
    s3_prefix: str
    s3_use_ssl: bool
    s3_timeout: float
    tika_url: str
    tika_timeout: float
    tika_tls_verify: bool
    ca_secret_name: str
    ca_secret_key: str
    ca_bundle_path: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        try:
            level_up = float(env.get("LEVEL_UP", "0.92"))
            level_down = float(env.get("LEVEL_DOWN", "0.3"))
            error_findings_limit = int(env.get("ERROR_FINDINGS_LIMIT", "3"))
            file_size_limit = int(_required(env, "FILE_SIZE_LIMIT"))
        except ValueError as exc:
            raise ConfigurationError("Числовые настройки имеют неверный формат") from exc
        if not 0 <= level_down < level_up <= 1:
            raise ConfigurationError("Требуется 0 <= LEVEL_DOWN < LEVEL_UP <= 1")
        if not 1 <= error_findings_limit <= 100:
            raise ConfigurationError("ERROR_FINDINGS_LIMIT должен быть от 1 до 100")
        if file_size_limit <= 0:
            raise ConfigurationError("FILE_SIZE_LIMIT должен быть положительным")
        settings = cls(
            server_address=env.get("SERVER_ADDRESS", "0.0.0.0:8080"),
            entities_path=env.get("ENTITIES_PATH", "/etc/guardrails/entities.yaml"),
            level_up=level_up,
            level_down=level_down,
            error_findings_limit=error_findings_limit,
            file_size_limit=file_size_limit,
            session_header=env.get("SESSION_HEADER", "X-Session-Id"),
            request_id_header=env.get("REQUEST_ID_HEADER", "X-Request-Id"),
            log_level=env.get("LOG_LEVEL", "INFO").upper(),
            presidio_rules_url=_url(_required(env, "PRESIDIO_RULES_URL"), "PRESIDIO_RULES_URL"),
            presidio_llm_url=_url(_required(env, "PRESIDIO_LLM_URL"), "PRESIDIO_LLM_URL"),
            presidio_timeout=_duration(env, "PRESIDIO_TIMEOUT", "30s"),
            presidio_tls_verify=_bool(env, "PRESIDIO_TLS_VERIFY", True),
            target_llm_url=_url(_required(env, "TARGET_LLM_URL"), "TARGET_LLM_URL"),
            target_llm_key=_required(env, "TARGET_LLM_KEY"),
            target_connect_timeout=_duration(env, "TARGET_LLM_CONNECT_TIMEOUT", "10s"),
            target_tls_verify=_bool(env, "TARGET_LLM_TLS_VERIFY", True),
            s3_endpoint=_url(_required(env, "S3_ENDPOINT"), "S3_ENDPOINT"),
            s3_bucket=_required(env, "S3_BUCKET"),
            s3_access_key_id=_required(env, "S3_ACCESS_KEY_ID"),
            s3_secret_access_key=_required(env, "S3_SECRET_ACCESS_KEY"),
            s3_region=env.get("S3_REGION", "").strip() or None,
            s3_prefix=env.get("S3_PREFIX", "guardrails").strip("/"),
            s3_use_ssl=_bool(env, "S3_USE_SSL", True),
            s3_timeout=_duration(env, "S3_TIMEOUT", "30s"),
            tika_url=_url(_required(env, "TIKA_URL"), "TIKA_URL"),
            tika_timeout=_duration(env, "TIKA_TIMEOUT", "60s"),
            tika_tls_verify=_bool(env, "TIKA_TLS_VERIFY", True),
            ca_secret_name=env.get("CA_SECRET_NAME", "ca"),
            ca_secret_key=env.get("CA_SECRET_KEY", "ca.crt"),
            ca_bundle_path=env.get("CA_BUNDLE_PATH", "/etc/guardrails/ca/ca.crt"),
        )
        settings._validate_tls()
        return settings

    def _validate_tls(self) -> None:
        urls = [
            self.presidio_rules_url,
            self.presidio_llm_url,
            self.target_llm_url,
            self.tika_url,
        ]
        if self.s3_use_ssl:
            urls.append(self.s3_endpoint)
        if any(urlparse(url).scheme == "https" for url in urls) and not Path(self.ca_bundle_path).is_file():
            raise ConfigurationError(f"CA bundle не найден: {self.ca_bundle_path}")
        if urlparse(self.s3_endpoint).scheme == "https" and not self.s3_use_ssl:
            raise ConfigurationError("S3_USE_SSL=false несовместимо с HTTPS endpoint")

    def ssl_context(self, enabled: bool = True) -> ssl.SSLContext | bool:
        if not enabled:
            return False
        context = ssl.create_default_context()
        if Path(self.ca_bundle_path).is_file():
            context.load_verify_locations(self.ca_bundle_path)
        return context
