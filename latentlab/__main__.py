"""桌面与本地启动入口。

用法：
  python -m latentlab              # 打开原生桌面窗口（pywebview / WebView2）
  python -m latentlab --browser    # 启动本地服务并在默认浏览器中打开
  python -m latentlab --server     # 仅启动本地 HTTP 服务（供测试或调试）
"""

from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser

import httpx
import uvicorn

from .server import create_app


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url + "/api/system/status", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:  # noqa: BLE001
            time.sleep(0.15)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Latent Lab 本地模型实验台")
    parser.add_argument("--port", type=int, default=0, help="服务端口（默认优先使用 8765）")
    parser.add_argument("--browser", action="store_true", help="在默认浏览器中打开，而不使用桌面窗口")
    parser.add_argument("--server", action="store_true", help="仅运行本地服务，不自动弹窗")
    args = parser.parse_args()

    port = args.port or _find_free_port(8765)
    url = f"http://127.0.0.1:{port}"
    app = create_app()

    if args.server:
        print(f"Latent Lab 服务已启动：{url}")
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
        return

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    _wait_ready(url)

    if not args.browser:
        try:
            import webview  # noqa: PLC0415

            webview.create_window(
                "Latent Lab · 本地模型实验台",
                url,
                width=1480,
                height=940,
                min_size=(1100, 720),
                background_color="#0d1117",
            )
            webview.start()
            server.should_exit = True
            return
        except Exception as e:  # noqa: BLE001
            print(f"桌面窗口初始化回退至浏览器（{e}）")

    print(f"已在浏览器打开 Latent Lab：{url}（按 Ctrl+C 退出）")
    webbrowser.open(url)
    try:
        while t.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.should_exit = True


if __name__ == "__main__":
    main()
