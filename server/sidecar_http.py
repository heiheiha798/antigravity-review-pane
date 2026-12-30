from __future__ import annotations

import hmac
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from server import __version__
from server.colab_auth import COLAB_AUTH_MANAGER, ColabAuthManager
from server.colab_info import COLAB_POLLER, invalidate_colab_cli_options_cache
from server.colab_setup import COLAB_SETUP_MANAGER, ColabSetupManager
from server.dsh_setup import DSH_SETUP_MANAGER, DshSetupManager
from server.engine import ACTIONS, ENGINE, PR_STATE_TRACKER, ROOT_DIR, log_perf
from server.fleet import (
    DEFAULT_LOG_LIMIT,
    DEFAULT_SYNC_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SEC,
    FLEET_MANAGER,
    FleetManager,
    FleetValidationError,
)
from server.local_gpu import (
    LOCAL_GPU_MANAGER,
    MAX_HTTP_ACQUIRE_WAIT_SEC,
    LocalGPUManager,
)
from server.pr_state import (
    DEFAULT_WAIT_TIMEOUT_SEC,
    MAX_WAIT_TIMEOUT_SEC,
    PRStateTracker,
    VALID_PR_STATES,
)


APP_DATA_DIR = Path(
    os.environ.get(
        "ANTIGRAVITY_APP_DATA_DIR",
        str(Path.home() / ".gemini" / "antigravity"),
    )
).expanduser()

DEFAULT_SIDECAR_URL_FILE = Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_url.txt"
DEFAULT_SIDECAR_TOKEN_FILE = Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_token.txt"
PRELOAD_JS_PATH = APP_DATA_DIR / "lib" / "node_modules" / "sidecar_sdk" / "preload.js"
SIDECAR_HTML_PATH = ROOT_DIR / "dist" / "sidecar.html"


def get_sidecar_url_file() -> Path:
    override = os.environ.get("REVIEW_PANE_SIDECAR_URL_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_SIDECAR_URL_FILE


def get_sidecar_token_file() -> Path:
    override = os.environ.get("REVIEW_PANE_SIDECAR_TOKEN_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_SIDECAR_TOKEN_FILE


def write_sidecar_url_file(url: str, path: Path | None = None) -> Path:
    target = path or get_sidecar_url_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(url.strip() + "\n")
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(target))
    return target


def write_sidecar_token_file(token: str, path: Path | None = None) -> Path:
    target = path or get_sidecar_token_file()
    clean = (token or "").strip()
    if not clean:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(clean + "\n")
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(target))
    return target


def _parse_pr_numbers_param(raw_values: list[str] | None) -> list[int] | None:
    if not raw_values:
        return None
    nums: list[int] = []
    for raw in raw_values:
        for tok in raw.split(","):
            s = tok.strip()
            if not s:
                continue
            try:
                val = int(s)
            except ValueError as exc:
                raise ValueError(f"Invalid pr number: {s!r}") from exc
            if val <= 0:
                raise ValueError(f"PR number must be positive: {val}")
            nums.append(val)
    return sorted(set(nums)) if nums else None


def _parse_target_states_param(raw_values: list[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    states: list[str] = []
    for raw in raw_values:
        for tok in raw.split(","):
            s = tok.strip().lower()
            if not s:
                continue
            if s not in VALID_PR_STATES:
                raise ValueError(
                    f"Unknown target state: {s!r}. Valid states: {', '.join(sorted(VALID_PR_STATES))}"
                )
            states.append(s)
    return states or None


def _parse_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def _parse_bool_param(val: str | None, default: bool) -> bool:
    clean = (val or "").strip().lower()
    if not clean:
        return default
    if clean in ("1", "true", "yes", "on"):
        return True
    if clean in ("0", "false", "no", "off"):
        return False
    return default


class _SidecarHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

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


def create_sidecar_server(
    port: int = 0,
    ui_token: str = "",
    pr_tracker: PRStateTracker | None = None,
    gpu_manager: LocalGPUManager | None = None,
    dsh_manager: DshSetupManager | None = None,
    colab_manager: ColabSetupManager | None = None,
    colab_auth_manager: ColabAuthManager | None = None,
    fleet_manager: FleetManager | None = None,
) -> ThreadingHTTPServer:
    tracker = pr_tracker if pr_tracker is not None else PR_STATE_TRACKER
    local_gpu = gpu_manager if gpu_manager is not None else LOCAL_GPU_MANAGER
    dsh_mgr = dsh_manager if dsh_manager is not None else DSH_SETUP_MANAGER
    colab_mgr = colab_manager if colab_manager is not None else COLAB_SETUP_MANAGER
    colab_auth_mgr = colab_auth_manager if colab_auth_manager is not None else COLAB_AUTH_MANAGER
    fleet_mgr = fleet_manager if fleet_manager is not None else FLEET_MANAGER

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
            try:
                return hmac.compare_digest(provided.encode("utf-8"), ui_token.encode("utf-8"))
            except Exception:
                return False

        def _validate_fleet_token(self) -> bool:
            """Strict constant-time X-Sidecar-Token header check for ALL /fleet/* methods."""
            if not ui_token:
                return True
            provided = self.headers.get("X-Sidecar-Token") or ""
            if not provided:
                return False
            try:
                return hmac.compare_digest(provided.encode("utf-8"), ui_token.encode("utf-8"))
            except Exception:
                return False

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
                self._send_json(200, {"ok": True, "version": __version__, "pid": os.getpid()})
                return
            if parsed.path == "/preload.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", _get_preload_bytes())
                return
            if parsed.path == "/api/prs/state":
                t0 = time.perf_counter()
                qs = parse_qs(parsed.query)
                repo = (qs.get("repo", [""])[0] or "").strip() or None
                refresh = _parse_truthy(qs.get("refresh", [""])[0])
                try:
                    pr_nums = _parse_pr_numbers_param(qs.get("pr"))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                try:
                    if refresh:
                        if repo:
                            tracker.refresh_repo(repo, pr_numbers=pr_nums, force=True)
                        else:
                            for known_repo in tracker.known_repos():
                                tracker.refresh_repo(known_repo, pr_numbers=pr_nums, force=True)
                    result = tracker.get_state(repo=repo, pr_numbers=pr_nums)
                    self._send_json(200, result)
                    log_perf("api/prs_state", (time.perf_counter() - t0) * 1000, f"count={result['count']}")
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/prs/state error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/prs/wait":
                t0 = time.perf_counter()
                qs = parse_qs(parsed.query)
                repo = (qs.get("repo", [""])[0] or "").strip() or None
                try:
                    pr_nums = _parse_pr_numbers_param(qs.get("pr"))
                    target_states = _parse_target_states_param(qs.get("target_states"))
                    since_raw = (qs.get("since_version", [""])[0] or "").strip()
                    since_version = int(since_raw) if since_raw else None
                    timeout_raw = (qs.get("timeout", [""])[0] or "").strip()
                    timeout_sec = (
                        max(0.0, min(float(timeout_raw), MAX_WAIT_TIMEOUT_SEC))
                        if timeout_raw
                        else DEFAULT_WAIT_TIMEOUT_SEC
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                only_pending_ci = _parse_bool_param(qs.get("only_pending_ci", [""])[0], default=True)
                refresh = _parse_bool_param(qs.get("refresh", [""])[0], default=False)
                try:
                    result = tracker.wait_for_transition(
                        repo=repo,
                        pr_numbers=pr_nums,
                        since_version=since_version,
                        target_states=target_states,
                        timeout_sec=timeout_sec,
                        only_pending_ci=only_pending_ci,
                        refresh=refresh,
                    )
                    self._send_json(200, result)
                    log_perf(
                        "api/prs_wait",
                        (time.perf_counter() - t0) * 1000,
                        f"changed={result['changed']} immediate={result.get('immediate', False)} v={result['version']}",
                    )
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/prs/wait error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/gpu/local/state":
                t0 = time.perf_counter()
                qs = parse_qs(parsed.query)
                force = _parse_truthy(qs.get("refresh", [""])[0]) or _parse_truthy(qs.get("force", [""])[0])
                try:
                    result = local_gpu.get_state(force=force)
                    self._send_json(200, result)
                    log_perf(
                        "api/gpu_local_state",
                        (time.perf_counter() - t0) * 1000,
                        f"held={result.get('held_count', 0)} idle={result.get('idle_count', 0)}",
                    )
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/gpu/local/state error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/dsh/status":
                qs = parse_qs(parsed.query)
                force = _parse_truthy(qs.get("refresh", [""])[0]) or _parse_truthy(qs.get("force", [""])[0])
                try:
                    result = dsh_mgr.get_state(force=force)
                    self._send_json(200, {"ok": True, "state": result})
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/dsh/status error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/colab/status":
                qs = parse_qs(parsed.query)
                force = _parse_truthy(qs.get("refresh", [""])[0]) or _parse_truthy(qs.get("force", [""])[0])
                try:
                    if force:
                        invalidate_colab_cli_options_cache()
                        colab_auth_mgr.invalidate_cache()
                    result = colab_mgr.get_state(force=force)
                    self._send_json(200, {"ok": True, "state": result})
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/colab/status error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path == "/api/colab/auth/status":
                qs = parse_qs(parsed.query)
                force = _parse_truthy(qs.get("refresh", [""])[0]) or _parse_truthy(qs.get("force", [""])[0])
                try:
                    result = colab_auth_mgr.get_state(force=force, blocking=force)
                    self._send_json(200, {"ok": True, "state": result})
                except Exception as exc:
                    sys.stderr.write(f"[review-pane-sidecar] GET /api/colab/auth/status error: {exc}\n")
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            if parsed.path.startswith("/fleet/"):
                if not self._validate_fleet_token():
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
                    return
                if parsed.path == "/fleet/nodes":
                    t0 = time.perf_counter()
                    qs = parse_qs(parsed.query)
                    refresh_ssh = _parse_truthy(qs.get("refresh", [""])[0])
                    try:
                        result = fleet_mgr.get_nodes_state(refresh_ssh=refresh_ssh)
                        self._send_json(200, result)
                        log_perf("fleet/nodes", (time.perf_counter() - t0) * 1000, f"nodes={len(result.get('nodes') or {})}")
                    except Exception as exc:
                        sys.stderr.write(f"[review-pane-sidecar] GET /fleet/nodes error: {exc}\n")
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                if parsed.path.startswith("/fleet/jobs/"):
                    job_id = unquote(parsed.path[len("/fleet/jobs/"):]).strip("/")
                    if not job_id or "/" in job_id:
                        self._send_json(400, {"ok": False, "error": "Invalid job id"})
                        return
                    qs = parse_qs(parsed.query)
                    try:
                        offset = int((qs.get("offset", ["0"])[0] or "0").strip())
                        limit = int((qs.get("limit", [str(DEFAULT_LOG_LIMIT)])[0] or str(DEFAULT_LOG_LIMIT)).strip())
                        wait_sec = float((qs.get("wait_sec", ["0"])[0] or "0").strip())
                    except ValueError as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid query parameter: {exc}"})
                        return
                    try:
                        result = fleet_mgr.get_job(job_id, offset=offset, limit=limit, wait_sec=wait_sec)
                        status_code = int(result.pop("_http_status", 200))
                        self._send_json(status_code, result)
                    except Exception as exc:
                        sys.stderr.write(f"[review-pane-sidecar] GET /fleet/jobs/{job_id} error: {exc}\n")
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            if parsed.path in ("/", "/index.html"):
                t0 = time.perf_counter()
                body = _get_sidecar_html_bytes()
                self._send_bytes(200, "text/html; charset=utf-8", body)
                log_perf("sidecar/GET_html", (time.perf_counter() - t0) * 1000, f"bytes={len(body)}")
                return
            self._send_json(404, {"error": "Not found"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/fleet/"):
                if not self._validate_fleet_token():
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
                    return
                if parsed.path.startswith("/fleet/jobs/"):
                    job_id = unquote(parsed.path[len("/fleet/jobs/"):]).strip("/")
                    if not job_id or "/" in job_id:
                        self._send_json(400, {"ok": False, "error": "Invalid job id"})
                        return
                    try:
                        result = fleet_mgr.cancel_job(job_id)
                        status_code = int(result.pop("_http_status", 200))
                        self._send_json(status_code, result)
                    except Exception as exc:
                        sys.stderr.write(f"[review-pane-sidecar] DELETE /fleet/jobs/{job_id} error: {exc}\n")
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/fleet/"):
                if not self._validate_fleet_token():
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
                    return
            elif not self._validate_token(parsed):
                self._send_json(401, {"error": "unauthorized"})
                return

            t0 = time.perf_counter()
            try:
                data = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if parsed.path == "/fleet/reload":
                    try:
                        raw_refresh = data.get("refresh", False)
                        refresh_flag = (
                            _parse_bool_param(raw_refresh, default=False)
                            if isinstance(raw_refresh, str)
                            else bool(raw_refresh)
                        )
                        result = fleet_mgr.reload_nodes(refresh_ssh=refresh_flag)
                        self._send_json(200, result)
                        log_perf("fleet/reload", (time.perf_counter() - t0) * 1000, f"nodes={len(result.get('nodes') or {})}")
                    except FleetValidationError as exc:
                        self._send_json(exc.status_code, {"ok": False, "reason": exc.reason, "error": str(exc)})
                    return

                if parsed.path == "/fleet/sync":
                    try:
                        raw_timeout = data.get("timeout_sec", DEFAULT_SYNC_TIMEOUT_SEC)
                        if raw_timeout is None or raw_timeout == "":
                            sync_timeout = DEFAULT_SYNC_TIMEOUT_SEC
                        else:
                            sync_timeout = float(raw_timeout)
                        result = fleet_mgr.sync_worktree(
                            worktree=str(data.get("worktree") or ""),
                            nodes=data.get("nodes") if isinstance(data.get("nodes"), list) else None,
                            dest=str(data.get("dest") or "").strip() or None,
                            timeout_sec=sync_timeout,
                        )
                        self._send_json(200 if result.get("ok") else 502, result)
                        log_perf("fleet/sync", (time.perf_counter() - t0) * 1000)
                    except FleetValidationError as exc:
                        self._send_json(exc.status_code, {"ok": False, "reason": exc.reason, "error": str(exc)})
                    except (TypeError, ValueError) as exc:
                        self._send_json(400, {"ok": False, "reason": "invalid_timeout", "error": f"Invalid timeout_sec: {exc}"})
                    return

                if parsed.path == "/fleet/exec":
                    try:
                        result = fleet_mgr.submit_exec(
                            node=data.get("node"),
                            nodes=data.get("nodes") if isinstance(data.get("nodes"), list) else None,
                            pool=data.get("pool"),
                            needs_gpu=data.get("needs_gpu") if "needs_gpu" in data else None,
                            cmd=data.get("cmd") if "cmd" in data else [],
                            cwd=str(data.get("cwd") or ""),
                            env=data.get("env") if isinstance(data.get("env"), dict) else None,
                            gpu_index=data.get("gpu_index"),
                            label=str(data.get("label") or ""),
                            worktree=str(data.get("worktree") or ""),
                            conversation_id=str(data.get("conversation_id") or ""),
                            owner_pid=data.get("owner_pid"),
                            allow_build_in_lease=data.get("allow_build_in_lease", False) is True,
                            timeout_sec=data.get("timeout_sec", DEFAULT_TIMEOUT_SEC),
                            queue_timeout_sec=data.get("queue_timeout_sec"),
                            wait_sec=data.get("wait_sec", 0.0),
                        )
                        status_code = int(result.pop("_http_status", 202))
                        self._send_json(status_code, result)
                        log_perf("fleet/exec", (time.perf_counter() - t0) * 1000, f"status={status_code}")
                    except FleetValidationError as exc:
                        self._send_json(exc.status_code, {"ok": False, "reason": exc.reason, "error": str(exc)})
                    return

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

                if parsed.path == "/api/colab/probe":
                    result = ACTIONS["colab_probe_telemetry"](data)
                    self._send_json(200, result)
                    log_perf("api/colab_probe_telemetry", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/gpu/local/hold":
                    raw_idx = data.get("gpu_index")
                    if raw_idx is None or raw_idx == "":
                        self._send_json(400, {"ok": False, "error": "Missing gpu_index"})
                        return
                    try:
                        gpu_index = int(raw_idx)
                    except (ValueError, TypeError):
                        self._send_json(400, {"ok": False, "error": f"Invalid gpu_index: {raw_idx!r}"})
                        return
                    raw_mib = data.get("hold_mib")
                    hold_mib: int | None = None
                    if raw_mib is not None and raw_mib != "":
                        try:
                            hold_mib = int(raw_mib)
                        except (ValueError, TypeError):
                            self._send_json(400, {"ok": False, "error": f"Invalid hold_mib: {raw_mib!r}"})
                            return
                    result = local_gpu.hold_gpu(
                        gpu_index=gpu_index,
                        hold_mib=hold_mib,
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/gpu_local_hold", (time.perf_counter() - t0) * 1000, f"gpu={gpu_index}")
                    return

                if parsed.path == "/api/gpu/local/release":
                    raw_idx = data.get("gpu_index")
                    if raw_idx is None or raw_idx == "":
                        self._send_json(400, {"ok": False, "error": "Missing gpu_index"})
                        return
                    try:
                        gpu_index = int(raw_idx)
                    except (ValueError, TypeError):
                        self._send_json(400, {"ok": False, "error": f"Invalid gpu_index: {raw_idx!r}"})
                        return
                    force_release = bool(data.get("force", False))
                    kill_processes = bool(data.get("kill_processes", False))
                    result = local_gpu.release_gpu(
                        gpu_index=gpu_index,
                        force=force_release,
                        kill_processes=kill_processes,
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/gpu_local_release", (time.perf_counter() - t0) * 1000, f"gpu={gpu_index}")
                    return

                if parsed.path == "/api/gpu/local/release_all":
                    include_leases = bool(data.get("include_leases", False))
                    kill_processes = bool(data.get("kill_processes", False))
                    result = local_gpu.release_all(
                        include_leases=include_leases,
                        kill_processes=kill_processes,
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/gpu_local_release_all", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/gpu/local/acquire":
                    raw_idx = data.get("gpu_index")
                    gpu_index_opt: int | None = None
                    if raw_idx is not None and raw_idx != "":
                        try:
                            gpu_index_opt = int(raw_idx)
                        except (ValueError, TypeError):
                            self._send_json(400, {"ok": False, "error": f"Invalid gpu_index: {raw_idx!r}"})
                            return
                    raw_pid = data.get("owner_pid")
                    owner_pid_opt: int | None = None
                    if raw_pid is not None and raw_pid != "":
                        try:
                            owner_pid_opt = int(raw_pid)
                        except (ValueError, TypeError):
                            self._send_json(400, {"ok": False, "error": f"Invalid owner_pid: {raw_pid!r}"})
                            return
                    lease_id = data.get("lease_id")
                    label = str(data.get("label") or "").strip()
                    worktree = str(data.get("worktree") or "").strip()
                    claim_idle = bool(data.get("claim_idle", False))
                    if "held_only" in data and data["held_only"] is not None:
                        held_only = bool(data["held_only"])
                    elif "allow_idle" in data and data["allow_idle"] is not None:
                        held_only = not bool(data["allow_idle"])
                    elif claim_idle:
                        held_only = False
                    else:
                        held_only = True
                    raw_rehold = data.get("rehold_on_release")
                    rehold_opt: bool | None = None if raw_rehold is None else bool(raw_rehold)
                    raw_policy = data.get("numa_policy")
                    numa_policy_opt: str | None = None
                    if raw_policy is not None and str(raw_policy).strip() != "":
                        numa_policy_opt = str(raw_policy).strip()
                    workload_class = str(data.get("workload_class") or "default").strip() or "default"
                    raw_wait = data.get("wait_sec")
                    wait_sec = 0.0
                    if raw_wait is not None and raw_wait != "":
                        try:
                            wait_sec = float(raw_wait)
                        except (ValueError, TypeError):
                            self._send_json(400, {"ok": False, "error": f"Invalid wait_sec: {raw_wait!r}"})
                            return
                        if wait_sec < 0:
                            wait_sec = 0.0
                        wait_sec = min(wait_sec, MAX_HTTP_ACQUIRE_WAIT_SEC)
                    wait_for_hold = bool(data.get("wait_for_hold", False))
                    waiter_id = data.get("waiter_id")
                    result = local_gpu.acquire_lease(
                        lease_id=str(lease_id) if lease_id is not None else None,
                        gpu_index=gpu_index_opt,
                        owner_pid=owner_pid_opt,
                        label=label,
                        worktree=worktree,
                        held_only=held_only,
                        claim_idle=claim_idle,
                        rehold_on_release=rehold_opt,
                        numa_policy=numa_policy_opt,
                        workload_class=workload_class,
                        wait_sec=wait_sec,
                        wait_for_hold=wait_for_hold,
                        waiter_id=str(waiter_id) if waiter_id is not None and str(waiter_id).strip() else None,
                        on_change=ENGINE.trigger_refresh,
                    )
                    if result.get("ok"):
                        status_code = 200
                    elif result.get("reason") in (
                        "invalid_pid",
                        "invalid_numa_policy",
                        "invalid_workload_class",
                        "invalid_wait_sec",
                    ):
                        status_code = 400
                    elif result.get("reason") == "unheld_gpu_denied":
                        status_code = 403
                    elif result.get("reason") == "unavailable":
                        status_code = 503
                    else:
                        status_code = 409
                    self._send_json(status_code, result)
                    log_perf("api/gpu_local_acquire", (time.perf_counter() - t0) * 1000, f"status={status_code}")
                    return

                if parsed.path == "/api/gpu/local/cancel_waiter":
                    waiter_id = str(data.get("waiter_id") or "").strip()
                    if not waiter_id:
                        self._send_json(400, {"ok": False, "error": "Missing waiter_id"})
                        return
                    result = local_gpu.cancel_waiter(waiter_id)
                    self._send_json(200, result)
                    log_perf("api/gpu_local_cancel_waiter", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/gpu/local/release_lease":
                    lease_id = str(data.get("lease_id") or "").strip()
                    if not lease_id:
                        self._send_json(400, {"ok": False, "error": "Missing lease_id"})
                        return
                    auto_reaped = bool(data.get("auto_reaped", False))
                    kill_processes = bool(data.get("kill_processes", False))
                    kill_escaped_gpu_apps = bool(data.get("kill_escaped_gpu_apps", False))
                    result = local_gpu.release_lease(
                        lease_id=lease_id,
                        auto_reaped=auto_reaped,
                        kill_processes=kill_processes,
                        kill_escaped_gpu_apps=kill_escaped_gpu_apps,
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/gpu_local_release_lease", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/dsh/install":
                    result = dsh_mgr.start_install(
                        force=bool(data.get("force", False)),
                        config_only=bool(data.get("config_only", False)),
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/dsh_install", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/install":
                    result = colab_mgr.start_install(
                        force=bool(data.get("force", False)),
                        on_change=ENGINE.trigger_refresh,
                    )
                    self._send_json(200, result)
                    log_perf("api/colab_install", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/auth/start":
                    result = colab_auth_mgr.start_auth(on_change=ENGINE.trigger_refresh)
                    self._send_json(200, result)
                    log_perf("api/colab_auth_start", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/auth/submit":
                    result = colab_auth_mgr.submit_code(
                        str(data.get("code") or ""),
                        on_change=ENGINE.trigger_refresh,
                    )
                    if result.get("ok") and (result.get("state") or {}).get("authenticated"):
                        COLAB_POLLER.clear_auth_error(on_change=ENGINE.trigger_refresh)
                    self._send_json(200, result)
                    log_perf("api/colab_auth_submit", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/auth/cancel":
                    result = colab_auth_mgr.cancel_auth(on_change=ENGINE.trigger_refresh)
                    self._send_json(200, result)
                    log_perf("api/colab_auth_cancel", (time.perf_counter() - t0) * 1000)
                    return

                if parsed.path == "/api/colab/auth/logout":
                    result = colab_auth_mgr.logout(on_change=ENGINE.trigger_refresh)
                    self._send_json(200, result)
                    log_perf("api/colab_auth_logout", (time.perf_counter() - t0) * 1000)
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

    return _SidecarHTTPServer(("127.0.0.1", port), SidecarHandler)


def run_sidecar_server() -> None:
    port_str = os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT", "").strip()
    if not port_str:
        port_str = os.environ.get("REVIEW_PANE_PORT", "0")
    port = int(port_str)
    ui_token = os.environ.get("ANTIGRAVITY_SIDECAR_UI_TOKEN", "").strip()

    ENGINE.start()
    LOCAL_GPU_MANAGER.set_on_state_change(ENGINE.trigger_refresh)
    FLEET_MANAGER.set_on_state_change(ENGINE.trigger_refresh)
    _get_preload_bytes()
    _get_sidecar_html_bytes()

    httpd = create_sidecar_server(port=port, ui_token=ui_token)
    actual_port = httpd.server_address[1]
    listen_url = f"http://127.0.0.1:{actual_port}"
    try:
        write_sidecar_url_file(listen_url)
    except Exception as exc:
        sys.stderr.write(f"[review-pane-sidecar] failed to write sidecar_url.txt: {exc}\n")
    try:
        write_sidecar_token_file(ui_token)
    except Exception as exc:
        sys.stderr.write(f"[review-pane-sidecar] failed to write sidecar_token.txt: {exc}\n")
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
