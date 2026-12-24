import json


def _unique_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Повторяющийся ключ JSON")
    return result


def _reject_constant(_value: str):
    raise ValueError("Некорректное число JSON")


def strict_json(data: bytes | str):
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def api_url(base: str, path: str) -> str:
    if base.endswith("/v1") and path.startswith("/v1/"):
        base = base[:-3]
    return base.rstrip("/") + "/" + path.lstrip("/")
