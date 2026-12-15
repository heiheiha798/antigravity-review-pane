from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from server import __version__
from server.engine import ACTIONS, ENGINE, ROOT_DIR, log_perf


APP_DATA_DIR = Path(
    os.environ.get(
        "ANTIGRAVITY_APP_DATA_DIR",
        str(Path.home() / ".gemini" / "antigravity"),
    )
).expanduser()

PRELOAD_JS_PATH = APP_DATA_DIR / "lib" / "node_modules" / "sidecar_sdk" / "preload.js"
SIDECAR_HTML_PATH = ROOT_DIR / "dist" / "sidecar.html"

_PRELOAD_BYTES: bytes | None = None
_HTML_CACHE: tuple[int, bytes] | None = None


def _get_preload_bytes() -> bytes:
    global _PRELOAD_BYTES
    if _PRELOAD_BYTES is None:
        _PRELOAD_BYTES = (
            PRELOAD_JS_PATH.read_bytes()
            if PRELOAD_JS_PATH.exists()
            else b"// preload.js not found\n"
        )
    return _PRELOAD_BYTES


def _get_sidecar_html_bytes() -> bytes:
    global _HTML_CACHE
    override = os.environ.get("REVIEW_PANE_SIDECAR_HTML", "").strip()
    path = Path(override).expanduser() if override else SIDECAR_HTML_PATH
    if not path.exists():
        return (
            "<!doctype html><html><body style='font-family:system-ui;padding:16px'>"
            "<h3>审阅面板前端尚未构建</h3>"
            f"<p>未找到 <code>{path}</code>，请运行 <code>cd ui && npm run build</code>。</p>"
            "</body></html>"
        ).encode("utf-8")
    try:
        mtime_ns = path.stat().st_mtime_ns
        if _HTML_CACHE is not None and _HTML_CACHE[0] == mtime_ns:
            return _HTML_CACHE[1]
        data = path.read_bytes()
        _HTML_CACHE = (mtime_ns, data)
        return data
    except OSError:
        return path.read_bytes()


def _exec_agentapi(args: list[str], project_id: str | None = None) -> dict[str, Any]:
    env = dict(os.environ)
    if project_id:
        env["ANTIGRAVITY_PROJECT_ID"] = project_id
    exe = os.environ.get("ANTIGRAVITY_AGENTAPI_EXE", "").strip()
    cmd = [exe, "agentapi", *args] if exe else ["agentapi", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=20.0)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"agentapi exited {proc.returncode}").strip()
        raise RuntimeError(err)
    out = proc.stdout.strip()
    return json.loads(out) if out else {}


def create_sidecar_server(port: int = 0, ui_token: str = "") -> ThreadingHTTPServer:
    class SidecarHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _validate_token(self, parsed_url: Any) -> bool:
            if parsed_url.path in ("/preload.js", "/healthz"):
                return True
            if not ui_token:
                return True
            provided = self.headers.get("X-Sidecar-Token") or ""
            if not provided:
                vals = parse_qs(parsed_url.query).get("token")
                if vals:
                    provided = vals[0]
            return provided == ui_token

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send_json(200, {"ok": True, "version": __version__})
                return
            if parsed.path == "/preload.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", _get_preload_bytes())
                return
            if parsed.path in ("/", "/index.html"):
                t0 = time.perf_counter()
                body = _get_sidecar_html_bytes()
                self._send_bytes(200, "text/html; charset=utf-8", body)
                log_perf("sidecar/GET_html", (time.perf_counter() - t0) * 1000, f"bytes={len(body)}")
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if not self._validate_token(parsed):
                self._send_json(401, {"error": "unauthorized"})
                return

            t0 = time.perf_counter()
            try:
                data = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if parsed.path == "/api/action":
                    name = str(data.get("name") or "")
                    arguments = data.get("arguments") or {}
                    handler = ACTIONS.get(name)
                    if handler is None:
                        self._send_json(404, {"error": f"Unknown action: {name}"})
                        return
                    result = handler(arguments)
                    body = (
                        result
                        if isinstance(result, bytes)
                        else json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    )
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    log_perf(f"api/{name}", (time.perf_counter() - t0) * 1000, f"bytes={len(body)}")
                    return

                if parsed.path == "/api/colab/keepalive/start":
                    result = ACTIONS["colab_keepalive_start"](data)
                    self._send_json(200, result)
                    log_perf("api/colab_keepalive_start", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/keepalive/stop":
                    result = ACTIONS["colab_keepalive_stop"](data)
                    self._send_json(200, result)
                    log_perf("api/colab_keepalive_stop", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/_sidecar/send-message":
                    conv_id = str(data.get("conversationId") or "")
                    message = str(data.get("message") or "")
                    title = data.get("title")
                    project_id = data.get("projectId") or None
                    cmd_args = ["send-message"]
                    if title:
                        cmd_args.extend(["--title", str(title)])
                    cmd_args.extend([conv_id, message])
                    self._send_json(200, _exec_agentapi(cmd_args, project_id=project_id))
                    return

                if parsed.path == "/_sidecar/new-conversation":
                    message = str(data.get("message") or "")
                    model = str(data.get("model") or "flash")
                    project_id = data.get("projectId") or None
                    self._send_json(
                        200,
                        _exec_agentapi(["new-conversation", "--model", model, message], project_id=project_id),
                    )
                    return

                if parsed.path == "/_sidecar/get-conversation-metadata":
                    conv_id = str(data.get("conversationId") or "")
                    self._send_json(200, _exec_agentapi(["get-conversation-metadata", conv_id]))
                    return

                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                sys.stderr.write(f"[review-pane-sidecar] POST {parsed.path} error: {exc}\n")
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), SidecarHandler)


def run_sidecar_server() -> None:
    port_str = os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT", "").strip()
    if not port_str:
        port_str = os.environ.get("REVIEW_PANE_PORT", "0")
    port = int(port_str)
    ui_token = os.environ.get("ANTIGRAVITY_SIDECAR_UI_TOKEN", "").strip()

    ENGINE.start()
    _get_preload_bytes()
    _get_sidecar_html_bytes()

    httpd = create_sidecar_server(port=port, ui_token=ui_token)
    actual_port = httpd.server_address[1]
    print(f"[sidecar] listening on 127.0.0.1:{actual_port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()
        httpd.server_close()


if __name__ == "__main__":
    run_sidecar_server()
