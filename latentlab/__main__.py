"""桌面与本地启动入口。

用法：
  python -m latentlab              # 打开原生桌面窗口（pywebview / WebView2）
  python -m latentlab --browser    # 启动本地服务并在默认浏览器中打开
  python -m latentlab --server     # 仅启动本地 HTTP 服务（供测试或调试）
"""

from __future__ import annotations

import argparse
import multiprocessing
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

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
            r = httpx.get(url + "/api/health", timeout=1.0, trust_env=False)
            if r.status_code == 200 and r.json().get("ok") is True:
                return True
        except Exception:  # noqa: BLE001
            time.sleep(0.15)
    return False


def dispatch_frozen_worker(argv: list[str]) -> int | None:
    """拦截冻结可执行文件或 CLI 的训练/探针子进程调用，避免误弹出主界面。"""
    worker: str | None = None
    run_dir_arg: str | None = None

    if len(argv) >= 3 and argv[1] == "-m" and argv[2] in ("latentlab.trainer", "latentlab.probe"):
        worker = argv[2]
        run_dir_arg = argv[3] if len(argv) >= 4 else None
    elif len(argv) >= 2 and argv[1] == "--worker":
        worker = argv[2] if len(argv) >= 3 else ""
        run_dir_arg = argv[3] if len(argv) >= 4 else None

    if worker is None:
        return None

    if worker not in ("trainer", "latentlab.trainer", "probe", "latentlab.probe") or not run_dir_arg:
        print("用法: LatentLab -m latentlab.trainer|latentlab.probe <run_dir>", file=sys.stderr)
        return 2

    try:
        if worker in ("trainer", "latentlab.trainer"):
            from . import trainer  # noqa: PLC0415

            return int(trainer._run_subprocess(Path(run_dir_arg)))
        from . import probe  # noqa: PLC0415

        return int(probe._run_subprocess(Path(run_dir_arg)))
    except Exception as exc:  # noqa: BLE001
        print(f"子进程执行失败: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> None:
    multiprocessing.freeze_support()
    effective_argv = sys.argv if argv is None else argv
    worker_rc = dispatch_frozen_worker(effective_argv)
    if worker_rc is not None:
        sys.exit(worker_rc)

    parser = argparse.ArgumentParser(description="Latent Lab 本地模型实验台")
    parser.add_argument("--port", type=int, default=0, help="服务端口（默认优先使用 8765）")
    parser.add_argument("--browser", action="store_true", help="在默认浏览器中打开，而不使用桌面窗口")
    parser.add_argument("--server", action="store_true", help="仅运行本地服务，不自动弹窗")
    args = parser.parse_args(effective_argv[1:])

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
    if not _wait_ready(url):
        server.should_exit = True
        t.join(timeout=5)
        raise RuntimeError(f"工作台启动超时，请检查端口 {port} 是否可用")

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
            t.join()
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
        t.join()


if __name__ == "__main__":
    main()
