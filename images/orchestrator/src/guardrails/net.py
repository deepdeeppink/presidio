def api_url(base: str, path: str) -> str:
    if base.endswith("/v1") and path.startswith("/v1/"):
        base = base[:-3]
    return base.rstrip("/") + "/" + path.lstrip("/")
