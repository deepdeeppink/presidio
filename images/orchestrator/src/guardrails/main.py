import uvicorn

from .app import app
from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    host, separator, port = settings.server_address.rpartition(":")
    if not separator:
        host, port = settings.server_address, "8080"
    uvicorn.run(app, host=host, port=int(port), access_log=False)


if __name__ == "__main__":
    main()
