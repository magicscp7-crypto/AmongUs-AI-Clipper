from __future__ import annotations

import webbrowser
import threading
import time
import uvicorn

from src.core.config import load_settings


def main() -> None:
    settings = load_settings()
    host = settings.web.host
    port = settings.web.port
    url = f"http://{host}:{port}"
    print(f"🚀 Among Us AI 智能切片剪辑师 Web UI 正在启动: {url}")

    def _open_browser() -> None:
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open_browser, daemon=True).start()
    uvicorn.run("src.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
