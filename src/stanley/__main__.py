"""Point d'entrée : ``python -m stanley`` (fenêtre desktop) ou ``--no-window``."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.request

import uvicorn

from .config import DATA_DIR
from .self_improve import clear_pending_boot, clear_restart_request, is_restart_requested
from .server import AppRuntime, create_app


def _wait_ready(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/status", timeout=1) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stanley", description="Assistant personnel Stanley")
    parser.add_argument("--no-window", action="store_true", help="Serveur seul (sans fenêtre desktop)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    clear_restart_request()

    # Port déjà pris ? On le signale proprement.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex((args.host, args.port)) == 0:
            print(f"Le port {args.port} est déjà utilisé. Ferme l'autre instance ou choisis --port.")
            return 1

    runtime = AppRuntime()
    app = create_app(runtime)
    config = uvicorn.Config(
        app, host=args.host, port=args.port, log_level="warning", access_log=False
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="stanley-server", daemon=True)
    thread.start()

    url = f"http://{args.host}:{args.port}"
    if not _wait_ready(url):
        print("Le serveur Stanley n'a pas démarré à temps.", file=sys.stderr)
        server.should_exit = True
        thread.join(timeout=5)
        return 2
    clear_pending_boot(DATA_DIR / "self_improve")
    print(f"Stanley est prêt : {url}")

    def _watch_restart() -> None:
        while not is_restart_requested() and thread.is_alive():
            time.sleep(0.25)
        if not is_restart_requested():
            return
        server.should_exit = True
        if not args.no_window:
            try:
                import webview

                for win in list(webview.windows):
                    win.destroy()
            except Exception:
                pass

    threading.Thread(target=_watch_restart, name="stanley-restart-watch", daemon=True).start()

    try:
        if args.no_window:
            while thread.is_alive():
                time.sleep(0.3)
        else:
            import os

            # Évite l'écran noir de WebView2 sur certains pilotes graphiques.
            os.environ.setdefault(
                "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
                "--disable-gpu-compositing --disable-features=CalculateNativeWinOcclusion",
            )
            import webview

            webview.create_window(
                "Stanley",
                url,
                width=1360,
                height=860,
                min_size=(1024, 640),
                background_color="#05070d",
            )
            webview.start()
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 42 if is_restart_requested() else 0


if __name__ == "__main__":
    raise SystemExit(main())
