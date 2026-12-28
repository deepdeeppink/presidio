import json
import os
import re
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from .errors import ConfigurationError
from .net import SKIPPED_REQUEST, strict_json


_DURATION = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m)$")
MAX_BODY_BYTES = 262_144


def _target_headers(env: Mapping[str, str]) -> dict[str, str]:
    try:
        headers = strict_json(env.get("TARGET_LLM_HEADERS", "{}"))
    except (ValueError, RecursionError):
        raise ConfigurationError("Некорректный JSON в TARGET_LLM_HEADERS") from None
    if not isinstance(headers, dict):
        raise ConfigurationError("TARGET_LLM_HEADERS должен быть JSON-объектом")
    reserved = SKIPPED_REQUEST | {
        "content-type", "content-encoding", "accept-encoding", "proxy-connection",
        env.get("SESSION_HEADER", "X-Session-Id").lower(),
        env.get("REQUEST_ID_HEADER", "X-Request-Id").lower(),
    }
    result = {}
    for name, value in headers.items():
        key = name.lower()
        if (key in reserved or key in result or not re.fullmatch(r"[a-zA-Z0-9!#$%&'*+.^_`|~-]+", name)
                or not isinstance(value, str) or not re.fullmatch(r"[ -~]*", value) or value != value.strip()):
            raise ConfigurationError("Недопустимый или повторяющийся заголовок в TARGET_LLM_HEADERS")
        result[key] = value
    return result


def _target_params(env: Mapping[str, str]) -> dict:
    try:
        params = strict_json(env.get("TARGET_LLM_EXTRA_PARAMS", "{}"))
        json.dumps(params, allow_nan=False)
    except (ValueError, RecursionError):
        raise ConfigurationError("Некорректный JSON в TARGET_LLM_EXTRA_PARAMS") from None
    if not isinstance(params, dict):
        raise ConfigurationError("TARGET_LLM_EXTRA_PARAMS должен быть JSON-объектом")
    if params.keys() & {
        "messages", "input", "prompt", "system", "instructions", "content", "text", "output",
        "files", "attachments", "file", "document", "documents", "input_file",
    }:
        raise ConfigurationError("TARGET_LLM_EXTRA_PARAMS не может задавать содержимое запроса")
    return params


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
    bifrost_url: str
    bifrost_vk: str = field(repr=False)
    tdecision_timeout: float
    tdecision_chunk_bytes: int
    presidio_rules_url: str
    presidio_timeout: float
    presidio_rules_concurrency: int
    presidio_tls_verify: bool
    response_start_timeout: float
    target_llm_url: str
    target_llm_key: str = field(repr=False)
    target_connect_timeout: float
    target_read_timeout: float
    target_tls_verify: bool
    tika_url: str
    tika_timeout: float
    tika_tls_verify: bool
    ca_secret_name: str
    ca_secret_key: str
    ca_bundle_path: str
    target_llm_extra_params: dict = field(default_factory=dict, repr=False)
    target_llm_headers: dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        bifrost_url = _url(_required(env, "BIFROST_URL"), "BIFROST_URL")
        parsed = urlparse(bifrost_url)
        if (not parsed.hostname or parsed.username is not None or parsed.path or parsed.params
                or parsed.query or parsed.fragment or any(c in bifrost_url for c in "?#\\")):
            raise ConfigurationError("BIFROST_URL должен указывать на корень Bifrost без /v1")
        bifrost_vk = _required(env, "BIFROST_VK")
        if bifrost_vk == env.get("TARGET_LLM_KEY", "").strip():
            raise ConfigurationError("Для T-Decision нужен отдельный виртуальный ключ")
        try:
            level_up = float(env.get("LEVEL_UP", "0.92"))
            level_down = float(env.get("LEVEL_DOWN", "0.3"))
            error_findings_limit = int(env.get("ERROR_FINDINGS_LIMIT", "3"))
            chunk_bytes = int(env.get("TDECISION_CHUNK_BYTES", "7168"))
            file_size_limit = int(_required(env, "FILE_SIZE_LIMIT"))
            rules_concurrency = int(env.get("PRESIDIO_RULES_CONCURRENCY", "1"))
        except ValueError as exc:
            raise ConfigurationError("Числовые настройки имеют неверный формат") from exc
        if not 0 <= level_down < level_up <= 1:
            raise ConfigurationError("Требуется 0 <= LEVEL_DOWN < LEVEL_UP <= 1")
        if not 0 <= error_findings_limit <= 3:
            raise ConfigurationError("ERROR_FINDINGS_LIMIT должен быть от 0 до 3")
        if not 4096 <= chunk_bytes <= MAX_BODY_BYTES:
            raise ConfigurationError("TDECISION_CHUNK_BYTES должен быть от 4096 до 262144")
        if file_size_limit <= 0:
            raise ConfigurationError("FILE_SIZE_LIMIT должен быть положительным")
        if rules_concurrency < 1:
            raise ConfigurationError("PRESIDIO_RULES_CONCURRENCY должен быть положительным")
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
            bifrost_url=bifrost_url,
            bifrost_vk=bifrost_vk,
            tdecision_timeout=_duration(env, "TDECISION_TIMEOUT", "40s"),
            tdecision_chunk_bytes=chunk_bytes,
            presidio_timeout=_duration(env, "PRESIDIO_TIMEOUT", "30s"),
            presidio_rules_concurrency=rules_concurrency,
            presidio_tls_verify=_bool(env, "PRESIDIO_TLS_VERIFY", True),
            response_start_timeout=_duration(env, "RESPONSE_START_TIMEOUT", "140s"),
            target_llm_url=_url(_required(env, "TARGET_LLM_URL"), "TARGET_LLM_URL"),
            target_llm_extra_params=_target_params(env),
            target_llm_headers=_target_headers(env),
            target_llm_key=_required(env, "TARGET_LLM_KEY"),
            target_connect_timeout=_duration(env, "TARGET_LLM_CONNECT_TIMEOUT", "10s"),
            target_read_timeout=_duration(env, "TARGET_LLM_READ_TIMEOUT", "120s"),
            target_tls_verify=_bool(env, "TARGET_LLM_TLS_VERIFY", True),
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
            self.bifrost_url,
            self.target_llm_url,
            self.tika_url,
        ]
        if any(urlparse(url).scheme == "https" for url in urls) and not Path(self.ca_bundle_path).is_file():
            raise ConfigurationError(f"CA bundle не найден: {self.ca_bundle_path}")

    def ssl_context(self, url: str, enabled: bool = True) -> ssl.SSLContext | bool:
        if urlparse(url).scheme == "http":
            # HTTPX uses its default trust store with trust_env=False.
            return True
        if not enabled:
            return False
        context = ssl.create_default_context()
        context.load_verify_locations(self.ca_bundle_path)
        return context
