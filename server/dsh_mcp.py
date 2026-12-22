#!/usr/bin/env python3
"""Zero-dependency MCP stdio server wrapping DeepSeek Harness (`dsh sdk`) as a subagent runtime.

Designed to run cleanly on any Linux/macOS host using only Python 3 stdlib:
- Starts immediately with zero Node.js dependency and zero idle `dsh` subprocesses.
- Lazily resolves the installed `dsh` + compatible Node 24 runtime on first tool call.
- Reads default provider/model/reasoningEffort from env vars or `~/.dsh/cordis.patch.yml`
  (falling back to bare `deepseek-official` / `deepseek-flash`), never hardcoding private providers.
- Emits live subagent telemetry consumed by the Antigravity Review Pane sidecar UI.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.dsh_setup import (
    detect_dsh_status,
    get_dsh_home,
)


MCP_SERVER_INFO = {"name": "review-pane-dsh-deepseek", "version": "1.3.0"}
DEFAULT_TIMEOUT_MS = int(os.environ.get("DSH_TIMEOUT_MS", "300000"))
DEFAULT_RETRY_MAX_ATTEMPTS = max(0, int(os.environ.get("DSH_RETRY_MAX_ATTEMPTS", "6")))
DEFAULT_RETRY_BASE_SEC = max(0.0, float(os.environ.get("DSH_RETRY_BASE_SEC", "5.0")))
DEFAULT_RETRY_MAX_SEC = max(DEFAULT_RETRY_BASE_SEC, float(os.environ.get("DSH_RETRY_MAX_SEC", "45.0")))

_NON_RETRYABLE_STATUS_RE = re.compile(
    r"(?:^|[\s:\(\[\{=])(400|401|403|404|422)(?:$|[\s:\)\]\},;])"
)
_RETRYABLE_STATUS_RE = re.compile(
    r"(?:^|[\s:\(\[\{=])(408|429|500|502|503|504|520|522|524|529)(?:$|[\s:\)\]\},;])"
)
_NON_RETRYABLE_TOKENS = (
    "invalid_api_key",
    "incorrect api key",
    "authentication_error",
    "unauthorized",
    "permission_denied",
    "insufficient_quota",
    "insufficient_balance",
    "billing",
    "context_length_exceeded",
    "maximum context length",
    "invalid_request_error",
    "model_not_found",
    "content_policy",
    "content_filter",
)
_RETRYABLE_TOKENS = (
    "upstream_unavailable",
    "no upstream available",
    "暂无可用渠道",
    "service unavailable",
    "temporarily unavailable",
    "overloaded",
    "rate_limit",
    "rate limit",
    "too many requests",
    "bad gateway",
    "gateway timeout",
    "server_error",
    "internal_server_error",
    "econnreset",
    "etimedout",
    "econnrefused",
    "ehostunreach",
    "enotfound",
    "epipe",
    "socket hang up",
    "connection reset",
    "connection closed",
    "remote end closed",
    "broken pipe",
    "stream disconnected",
    "fetch failed",
    "network error",
    "timed out",
    "timeout",
    "try again later",
    "please retry",
)
_RETRYABLE_CODES = frozenset({"SERVER", "NETWORK", "TIMEOUT", "RATE_LIMIT", "OVERLOADED", "UNAVAILABLE"})

_MID_TURN_RESUME_PROMPT = (
    "The previous upstream model API call encountered a transient error mid-turn. "
    "Your prior conversation history, reasoning context, and tool results in this session are intact. "
    "Continue directly from where you left off and finish the task."
)


def _error_text_and_code(error: Any) -> tuple[str, str]:
    if error is None:
        return ("", "")
    if isinstance(error, dict):
        parts = []
        for k in ("message", "type", "code", "status", "detail", "error"):
            v = error.get(k)
            if v is not None:
                parts.append(str(v))
        return (" ".join(parts), str(error.get("code") or "").strip().upper())
    return (str(error), "")


def is_transient_api_error(error: Any) -> bool:
    """Return True when an upstream model/network error is transient and safe to auto-retry."""
    text, code = _error_text_and_code(error)
    if not text and not code:
        return False
    low = text.lower()
    if any(tok in low for tok in _NON_RETRYABLE_TOKENS):
        return False
    if _NON_RETRYABLE_STATUS_RE.search(low):
        return False
    if _RETRYABLE_STATUS_RE.search(low):
        return True
    if any(tok in low for tok in _RETRYABLE_TOKENS):
        return True
    if code in _RETRYABLE_CODES:
        return True
    return False


def compute_retry_delay(
    attempt: int,
    *,
    base_sec: float = DEFAULT_RETRY_BASE_SEC,
    max_sec: float = DEFAULT_RETRY_MAX_SEC,
) -> float:
    """Compute exponential backoff delay (attempt >= 1) with +/-20% jitter."""
    if base_sec <= 0.0:
        return 0.0
    raw = min(max_sec, base_sec * (2.0 ** max(0, attempt - 1)))
    jitter = random.uniform(0.8, 1.2)
    return max(0.0, min(max_sec, raw * jitter))


_SAFE_SID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def resolve_prompt_input(prompt: Any, prompt_file: Any) -> str:
    """Resolve mutually exclusive `prompt` or `prompt_file` (regular non-symlink UTF-8)."""
    has_prompt = prompt is not None
    has_file = prompt_file is not None
    if has_prompt and has_file:
        raise ValueError("Provide either 'prompt' or 'prompt_file', not both")
    if not has_prompt and not has_file:
        raise ValueError("Missing required 'prompt' or 'prompt_file'")
    if has_file:
        if not isinstance(prompt_file, str) or not prompt_file.strip():
            raise ValueError("'prompt_file' must be a non-empty absolute file path")
        raw_path = prompt_file.strip()
        p = Path(raw_path)
        if not p.is_absolute():
            raise ValueError(f"'prompt_file' must be an absolute path: {raw_path}")
        try:
            lst = p.lstat()
        except OSError as exc:
            raise ValueError(f"'prompt_file' not found or unreadable: {raw_path}") from exc
        if stat.S_ISLNK(lst.st_mode):
            raise ValueError(f"'prompt_file' must not be a symlink: {raw_path}")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError(f"'prompt_file' must be a regular file: {raw_path}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(raw_path, flags)
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode):
                    raise ValueError(f"'prompt_file' must be a regular file: {raw_path}")
                with os.fdopen(fd, "rb") as fh:
                    fd = -1
                    raw = fh.read()
            finally:
                if fd >= 0:
                    os.close(fd)
            text = raw.decode("utf-8")
        except ValueError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"Failed to read UTF-8 'prompt_file' {raw_path}: {exc}") from exc
        if not text.strip():
            raise ValueError(f"'prompt_file' is empty: {raw_path}")
        return text
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing non-empty string 'prompt'")
    return prompt


def write_telemetry_output(telemetry_dir: Path, session_id: str, text: str) -> tuple[str, str]:
    """Atomically write untruncated UTF-8 output inside `telemetry_dir` and return (path, sha256)."""
    base_dir = telemetry_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_sid = _SAFE_SID_RE.sub("_", str(session_id or "session")).strip("._-") or "session"
    safe_sid = safe_sid[:120]
    out_path = (base_dir / f"output_{safe_sid}.txt").resolve()
    if out_path.parent != base_dir:
        raise ValueError(f"Refusing to write telemetry output outside telemetry dir: {out_path}")
    raw = text.encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(raw)
        os.replace(str(tmp), str(out_path))
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return str(out_path), sha


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _log(msg: str) -> None:
    sys.stderr.write(f"[dsh-mcp] {msg}\n")
    sys.stderr.flush()


def _resolve_default_cwd() -> str:
    env_cwd = os.environ.get("DSH_DEFAULT_CWD", "").strip()
    if env_cwd:
        return str(Path(env_cwd).expanduser().resolve())
    home = Path.home()
    for name in ("code", "workspace", "projects", "src", "dev"):
        cand = home / name
        if cand.is_dir():
            return str(cand.resolve())
    return str(home.resolve())


def _resolve_telemetry_dir() -> Path:
    override = os.environ.get("DSH_TELEMETRY_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        return (Path(data_dir).expanduser() / "dsh-telemetry").resolve()
    app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
    base = Path(app_data).expanduser() if app_data else (Path.home() / ".gemini" / "antigravity")
    return (base / "plugin_data" / "review-pane" / "dsh-telemetry").resolve()


def _derive_role(role: Any, prompt: Any) -> str:
    if isinstance(role, str) and role.strip():
        return role.strip()[:80]
    if isinstance(prompt, str) and prompt.strip():
        first_line = prompt.strip().splitlines()[0].lstrip("#*` \t").strip()
        if first_line:
            return first_line[:72]
    return "DeepSeek Subagent"


def _summarize_tool_args(raw_args: Any) -> str:
    if not raw_args:
        return ""
    parsed = raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except Exception:
            return raw_args[:80]
    if isinstance(parsed, dict):
        for key in ("description", "command", "file_path", "path", "pattern", "query"):
            cand = parsed.get(key)
            if isinstance(cand, str) and cand.strip():
                return " ".join(cand.strip().split())[:80]
    return ""


def _extract_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _create_turn_collector() -> dict[str, Any]:
    return {
        "started_at_ms": int(time.time() * 1000),
        "turn": None,
        "steps": 0,
        "last_text": "",
        "active_tool": "",
        "active_tool_summary": "",
        "tool_calls": [],
        "tool_call_map": {},
        "recent_events": [],
        "subagents": [],
        "usage": {
            "inputTokens": 0,
            "outputTokens": 0,
            "cacheReadTokens": 0,
            "lastTotalTokens": 0,
        },
        "reason": None,
        "retries": 0,
        "last_retry_error": None,
    }


def _push_turn_event(turn: dict[str, Any], ev: dict[str, Any]) -> None:
    events = turn["recent_events"]
    events.append(ev)
    if len(events) > 24:
        del events[:-24]


class _PendingRequest:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Exception | None = None


class DshSdkRuntime:
    """Thread-safe persistent wrapper around a lazy-started `dsh sdk` child process."""

    def __init__(
        self,
        *,
        telemetry_dir: Path | None = None,
        dsh_home: Path | None = None,
        runtime_dir: Path | None = None,
        default_cwd: str | None = None,
        retry_max_attempts: int | None = None,
        retry_base_sec: float | None = None,
        retry_max_sec: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._start_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._pending: dict[str, _PendingRequest] = {}
        self._req_seq = 1
        self._ready = False
        self._shutting_down = False
        self._shutdown_event = threading.Event()
        self._sessions: dict[str, dict[str, Any]] = {}

        self._retry_max_attempts = (
            max(0, int(retry_max_attempts)) if retry_max_attempts is not None else DEFAULT_RETRY_MAX_ATTEMPTS
        )
        self._retry_base_sec = (
            max(0.0, float(retry_base_sec)) if retry_base_sec is not None else DEFAULT_RETRY_BASE_SEC
        )
        self._retry_max_sec = (
            max(self._retry_base_sec, float(retry_max_sec))
            if retry_max_sec is not None
            else max(self._retry_base_sec, DEFAULT_RETRY_MAX_SEC)
        )

        self._telemetry_dir = Path(telemetry_dir) if telemetry_dir is not None else _resolve_telemetry_dir()
        self._telemetry_file = self._telemetry_dir / f"dsh_subagents_{os.getpid()}.json"
        self._dsh_home = Path(dsh_home) if dsh_home is not None else None
        self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self._default_cwd = default_cwd or _resolve_default_cwd()

        self._active_provider = ""
        self._active_model = ""
        self._active_reasoning_effort = ""
        self._active_dsh_bin = ""
        self._active_patch_mtime_ns = 0

    def _resolve_model_config(self, status: dict[str, Any]) -> tuple[str, str, str]:
        provider = (
            os.environ.get("DSH_PROVIDER", "").strip()
            or str(status.get("configured_provider") or "").strip()
            or "deepseek-official"
        )
        model = (
            os.environ.get("DSH_MODEL", "").strip()
            or str(status.get("configured_model") or "").strip()
            or "deepseek-flash"
        )
        effort = (
            os.environ.get("DSH_REASONING_EFFORT", "").strip()
            or str(status.get("configured_reasoning_effort") or "").strip()
        )
        return (provider, model, effort)

    def _patch_mtime_ns(self) -> int:
        patch = get_dsh_home(self._dsh_home) / "cordis.patch.yml"
        try:
            return patch.stat().st_mtime_ns
        except OSError:
            return 0

    def _has_running_sessions_locked(self) -> bool:
        return any(s.get("status") == "running" for s in self._sessions.values())

    def ensure_started(self) -> None:
        with self._start_lock:
            with self._lock:
                proc_alive = self._ready and self._proc is not None and self._proc.poll() is None
                if proc_alive:
                    # If user edited ~/.dsh/cordis.patch.yml while idle, restart cleanly to pick up new provider/model.
                    cur_mtime = self._patch_mtime_ns()
                    if cur_mtime == self._active_patch_mtime_ns or self._has_running_sessions_locked():
                        return
                    _log("detected ~/.dsh/cordis.patch.yml update while idle; restarting dsh sdk runtime")
            if self._proc is not None and self._proc.poll() is None:
                self._stop_child()
            self._start_locked()

    def _start_locked(self) -> None:
        status = detect_dsh_status(runtime_dir=self._runtime_dir, dsh_home=self._dsh_home)
        dsh_bin = str(status.get("dsh_bin") or "").strip()
        node_bin = str(status.get("node_bin") or "").strip()
        node_ok = bool(status.get("node_ok"))
        if not dsh_bin or not node_ok:
            raise RuntimeError(
                "DeepSeek Harness (dsh) is not installed or Node.js >=24.22.3 is missing. "
                "Click '一键安装 DSH' in Review Pane (活动 -> 运行中子 Agent) or run bin/setup-dsh, "
                "then configure your provider in ~/.dsh/cordis.patch.yml and API key in ~/.dsh/.env."
            )

        provider, model, effort = self._resolve_model_config(status)
        patch_mtime = self._patch_mtime_ns()
        t0 = time.monotonic()
        _log(
            f"starting persistent runtime: {dsh_bin} sdk "
            f"({provider}/{model}{f', reasoning={effort}' if effort else ''})"
        )

        env = dict(os.environ)
        path_parts: list[str] = []
        if node_bin:
            path_parts.append(str(Path(node_bin).parent))
        path_parts.append(str(Path(dsh_bin).parent))
        local_bin = str(Path.home() / ".local" / "bin")
        if local_bin not in path_parts:
            path_parts.append(local_bin)
        existing_path = env.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = ":".join([*path_parts, existing_path])

        cwd = self._default_cwd if os.path.isdir(self._default_cwd) else str(Path.home())
        proc = subprocess.Popen(
            [dsh_bin, "sdk"],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._proc = proc
            self._ready = False
            self._active_provider = provider
            self._active_model = model
            self._active_reasoning_effort = effort
            self._active_dsh_bin = dsh_bin
            self._active_patch_mtime_ns = patch_mtime

        self._reader_thread = threading.Thread(
            target=self._stdout_loop,
            args=(proc,),
            name="dsh-sdk-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            args=(proc,),
            name="dsh-sdk-stderr",
            daemon=True,
        )
        self._reader_thread.start()
        self._stderr_thread.start()

        init_params: dict[str, Any] = {
            "cwd": cwd,
            "provider": provider,
            "model": model,
            "capabilities": {"userQuestions": True},
        }
        if effort:
            init_params["reasoningEffort"] = effort

        try:
            init_res = self.request("initialize", init_params, timeout_ms=60_000)
        except Exception:
            self._stop_child()
            raise

        with self._lock:
            self._ready = True
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        server_info = init_res.get("serverInfo") if isinstance(init_res, dict) else {}
        _log(f"dsh sdk ready in {elapsed_ms}ms ({json.dumps(server_info or {})})")

    def _stderr_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                text = line.rstrip()
                if text:
                    _log(f"[dsh-sdk stderr] {text}")
        except Exception:
            pass

    def _stdout_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._on_line(line)
        except Exception as exc:
            _log(f"dsh sdk stdout reader error: {exc}")
        finally:
            rc = proc.wait()
            _log(f"dsh sdk exited (code={rc})")
            err = RuntimeError(f"dsh sdk process exited (code={rc})")
            with self._lock:
                for waiter in list(self._pending.values()):
                    waiter.error = err
                    waiter.event.set()
                self._pending.clear()
                if self._proc is proc:
                    self._proc = None
                    self._ready = False
                    for sess in self._sessions.values():
                        sess["live"] = False
                        sess["status"] = "idle"
            self._flush_telemetry()

    def _on_line(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        try:
            msg = json.loads(text)
        except Exception:
            return
        if not isinstance(msg, dict):
            return

        if "id" in msg and "method" not in msg:
            req_id = str(msg["id"])
            with self._lock:
                waiter = self._pending.pop(req_id, None)
            if waiter is None:
                return
            if "error" in msg and msg["error"] is not None:
                err_obj = msg["error"]
                if isinstance(err_obj, dict):
                    waiter.error = RuntimeError(str(err_obj.get("message") or json.dumps(err_obj)))
                else:
                    waiter.error = RuntimeError(str(err_obj))
            else:
                waiter.result = msg.get("result")
            waiter.event.set()
            return

        if "id" in msg and "method" in msg:
            self._handle_inbound_request(msg["id"], str(msg["method"]), msg.get("params") or {})
            return

        if "method" in msg:
            self._handle_notification(str(msg["method"]), msg.get("params") or {})

    def _handle_inbound_request(self, req_id: Any, method: str, params: dict[str, Any]) -> None:
        if method == "user-question/ask":
            _log(f"auto-cancelling interactive user-question/ask on {params.get('sessionId')}")
            self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": {"cancelled": True}})
            return
        if method == "approval/request":
            _log(f"auto-allowing approval/request ({params.get('toolName')}) on {params.get('sessionId')}")
            self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": "allowed-once"}})
            return
        self._send_raw(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )

    def _get_or_create_track_locked(self, session_id: str, cwd: str | None = None) -> dict[str, Any]:
        sess = self._sessions.get(session_id)
        if sess is None:
            now_iso = _utc_now_iso()
            done_ev = threading.Event()
            done_ev.set()
            sess = {
                "session_id": session_id,
                "live": False,
                "status": "idle",
                "supervising": False,
                "turn_done_event": done_ev,
                "turn_result": None,
                "turn_exception": None,
                "cwd": cwd or self._default_cwd,
                "role": "DeepSeek Subagent",
                "prompt_preview": "",
                "turns": 0,
                "current_turn": None,
                "last_result": None,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            self._sessions[session_id] = sess
        return sess

    def _flush_telemetry(self, *, cleanup: bool = False) -> None:
        try:
            if cleanup:
                try:
                    self._telemetry_file.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            self._telemetry_dir.mkdir(parents=True, exist_ok=True)
            now_ms = int(time.time() * 1000)
            now_iso = _utc_now_iso()
            with self._lock:
                sessions_out: list[dict[str, Any]] = []
                for s in self._sessions.values():
                    t = s.get("current_turn")
                    is_running = s.get("status") == "running"
                    last_res = s.get("last_result") or {}
                    latest_text = (t.get("last_text") if t else "") or last_res.get("preview", "")
                    started_iso = (
                        datetime.fromtimestamp(t["started_at_ms"] / 1000.0, tz=timezone.utc)
                        .isoformat()
                        .replace("+00:00", "Z")
                        if t
                        else s["created_at"]
                    )
                    entry_out: dict[str, Any] = {
                        "session_id": s["session_id"],
                        "role": s.get("role") or "DeepSeek Subagent",
                        "prompt_preview": s.get("prompt_preview") or "",
                        "cwd": s.get("cwd") or self._default_cwd,
                        "status": s.get("status") or "idle",
                        "provider": self._active_provider,
                        "model": self._active_model,
                        "reasoning_effort": self._active_reasoning_effort,
                        "permission_mode": "workspace-write",
                        "turn": (t.get("turn") if t and t.get("turn") is not None else s.get("turns", 0)),
                        "steps": t.get("steps", 0) if t else 0,
                        "active_tool": (t.get("active_tool", "") if (is_running and t) else ""),
                        "active_tool_summary": (
                            t.get("active_tool_summary", "") if (is_running and t) else ""
                        ),
                        "latest_output": str(latest_text)[-600:],
                        "recent_events": list((t.get("recent_events") or [])[-16:]) if t else [],
                        "tool_calls_count": len(t.get("tool_calls") or []) if t else 0,
                        "subagents_count": len(t.get("subagents") or []) if t else 0,
                        "usage": dict(t["usage"]) if t else None,
                        "started_at": started_iso,
                        "updated_at": s.get("updated_at") or now_iso,
                        "elapsed_ms": max(0, now_ms - t["started_at_ms"]) if t else 0,
                    }
                    if last_res.get("output_path") and last_res.get("output_sha256"):
                        entry_out["output_path"] = last_res["output_path"]
                        entry_out["output_sha256"] = last_res["output_sha256"]
                    sessions_out.append(entry_out)
                payload = {
                    "pid": os.getpid(),
                    "updated_at": now_iso,
                    "provider": self._active_provider,
                    "model": self._active_model,
                    "reasoning_effort": self._active_reasoning_effort,
                    "sessions": sessions_out,
                }

            tmp = self._telemetry_file.with_name(f"{self._telemetry_file.name}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(self._telemetry_file))
        except Exception:
            # Telemetry failure must never interrupt MCP execution.
            pass

    def _handle_notification(self, method: str, params: dict[str, Any]) -> None:
        if method == "session.status":
            sid = str(params.get("sessionId") or "")
            if not sid:
                return
            new_status = str(params.get("status") or "idle")
            with self._lock:
                sess = self._get_or_create_track_locked(sid)
                # While our turn supervisor is managing automatic transient-API retries,
                # suppress premature SDK "idle" transitions so telemetry watchers stay
                # cleanly on "running" until the turn truly succeeds or exhausts retries.
                if sess.get("supervising") and new_status != "running":
                    return
                sess["status"] = new_status
                sess["updated_at"] = _utc_now_iso()
            self._flush_telemetry()
            return

        if method == "subagent.started":
            with self._lock:
                parent = self._sessions.get(str(params.get("parentSessionId") or ""))
                if parent and parent.get("current_turn"):
                    parent["current_turn"]["subagents"].append(
                        {"childSessionId": params.get("childSessionId"), "status": "running"}
                    )
            return

        if method == "subagent.finished":
            with self._lock:
                parent = self._sessions.get(str(params.get("parentSessionId") or ""))
                if parent and parent.get("current_turn"):
                    cid = params.get("childSessionId")
                    subs = parent["current_turn"]["subagents"]
                    entry = next((x for x in subs if x.get("childSessionId") == cid), None)
                    if entry is not None:
                        entry["status"] = params.get("status")
                        entry["stopReason"] = params.get("stopReason")
                    else:
                        subs.append(
                            {
                                "childSessionId": cid,
                                "status": params.get("status"),
                                "stopReason": params.get("stopReason"),
                            }
                        )
            return

        if method == "session.event":
            sid = str(params.get("sessionId") or "")
            ev = params.get("event")
            if not sid or not isinstance(ev, dict):
                return
            should_flush = False
            with self._lock:
                sess = self._sessions.get(sid)
                if not sess or not sess.get("current_turn"):
                    return
                t = sess["current_turn"]
                ev_type = ev.get("type")
                ev_data = ev.get("data") if isinstance(ev.get("data"), dict) else {}

                if ev_type == "turn/start":
                    if ev_data.get("turn") is not None:
                        t["turn"] = ev_data.get("turn")
                    t["reason"] = None
                    sess["updated_at"] = _utc_now_iso()
                    should_flush = True
                elif ev_type == "step/start":
                    t["steps"] += 1
                    t["active_tool"] = ""
                    t["active_tool_summary"] = ""
                    sess["updated_at"] = _utc_now_iso()
                    should_flush = True
                elif ev_type == "assistant/message":
                    msg_obj = ev_data.get("message") if isinstance(ev_data.get("message"), dict) else {}
                    text = _extract_text(msg_obj.get("content"))
                    if text:
                        t["last_text"] = text
                        _push_turn_event(
                            t,
                            {
                                "step": t["steps"],
                                "time": _utc_now_iso(),
                                "kind": "agent",
                                "tools": [],
                                "text": text[:600],
                            },
                        )
                    usage = ev_data.get("usage")
                    if not isinstance(usage, dict):
                        stream = ev_data.get("stream")
                        usage = stream.get("usage") if isinstance(stream, dict) else None
                    if isinstance(usage, dict):
                        t["usage"]["inputTokens"] += int(usage.get("inputTokens") or 0)
                        t["usage"]["outputTokens"] += int(usage.get("outputTokens") or 0)
                        t["usage"]["cacheReadTokens"] += int(usage.get("cacheReadTokens") or 0)
                        if usage.get("totalTokens"):
                            t["usage"]["lastTotalTokens"] = int(usage.get("totalTokens") or 0)
                    sess["updated_at"] = _utc_now_iso()
                    should_flush = True
                elif ev_type == "tool/call":
                    tool_name = str(ev_data.get("name") or "unknown")
                    tool_summary = _summarize_tool_args(ev_data.get("arguments"))
                    call_id = ev_data.get("callId")
                    entry = {"callId": call_id, "tool": tool_name, "status": "running"}
                    t["tool_calls"].append(entry)
                    if call_id:
                        t["tool_call_map"][call_id] = entry
                    t["active_tool"] = tool_name
                    t["active_tool_summary"] = tool_summary
                    _push_turn_event(
                        t,
                        {
                            "step": t["steps"],
                            "time": _utc_now_iso(),
                            "kind": "tool",
                            "tools": [tool_name],
                            "text": f"{tool_name}: {tool_summary}" if tool_summary else f"调用工具: {tool_name}",
                        },
                    )
                    sess["updated_at"] = _utc_now_iso()
                    should_flush = True
                elif ev_type == "tool/result":
                    if ev.get("surfaceOp") == "append":
                        msg_obj = ev_data.get("message") if isinstance(ev_data.get("message"), dict) else {}
                        call_id = msg_obj.get("toolCallId")
                        entry = t["tool_call_map"].get(call_id) if call_id else None
                        if entry is not None:
                            entry["status"] = "error" if msg_obj.get("isError") else "completed"
                        if not any(c.get("status") == "running" for c in t["tool_calls"]):
                            t["active_tool"] = ""
                            t["active_tool_summary"] = ""
                        sess["updated_at"] = _utc_now_iso()
                        should_flush = True
                elif ev_type == "turn/end":
                    t["reason"] = ev_data.get("reason")
                    t["active_tool"] = ""
                    t["active_tool_summary"] = ""
                    sess["updated_at"] = _utc_now_iso()
                    should_flush = True
            if should_flush:
                self._flush_telemetry()

    def _send_raw(self, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise RuntimeError("dsh sdk stdin is not writable")
            proc.stdin.write(line)
            proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any], timeout_ms: int | None = None) -> Any:
        waiter = _PendingRequest()
        with self._lock:
            req_id = f"mcp_{self._req_seq}"
            self._req_seq += 1
            self._pending[req_id] = waiter
        try:
            self._send_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        except Exception:
            with self._lock:
                self._pending.pop(req_id, None)
            raise

        timeout_sec = (float(timeout_ms) / 1000.0) if (timeout_ms and timeout_ms > 0) else None
        if not waiter.event.wait(timeout=timeout_sec):
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(f'dsh sdk request "{method}" timed out after {timeout_ms}ms')
        if waiter.error is not None:
            raise waiter.error
        return waiter.result

    def _prepare_session(self, requested_session_id: str | None, cwd: str | None) -> dict[str, Any]:
        self.ensure_started()
        is_explicit = bool(requested_session_id and requested_session_id.strip())
        session_id = requested_session_id.strip() if is_explicit else f"session-mcp-{uuid.uuid4()}"
        target_cwd = str(Path(cwd.strip()).expanduser().resolve()) if (cwd and cwd.strip()) else self._default_cwd

        with self._lock:
            sess = self._get_or_create_track_locked(session_id, target_cwd)
            is_live = bool(sess.get("live"))

        if is_explicit and not is_live:
            try:
                self.request("session/resume", {"sessionId": session_id}, timeout_ms=30_000)
                with self._lock:
                    sess["live"] = True
            except Exception as exc:
                if not any(tok in str(exc).lower() for tok in ("not found", "does not exist")):
                    _log(f"session/resume({session_id}) note: {exc}")

        if cwd and cwd.strip():
            res = self.request(
                "session/working-directory/set",
                {"sessionId": session_id, "path": target_cwd},
                timeout_ms=30_000,
            )
            with self._lock:
                sess["cwd"] = (res.get("cwd") if isinstance(res, dict) else None) or target_cwd
                sess["live"] = True

        return sess

    def _send_prompt_with_retry(self, sid: str, prompt: str, turn_collector: dict[str, Any]) -> Any:
        attempts = 0
        while True:
            try:
                return self.request(
                    "session/prompt",
                    {"sessionId": sid, "contentBlocks": [{"type": "text", "text": prompt}]},
                    timeout_ms=60_000,
                )
            except Exception as exc:
                if (
                    not is_transient_api_error(exc)
                    or attempts >= self._retry_max_attempts
                    or self._shutdown_event.is_set()
                ):
                    raise
                attempts += 1
                delay = compute_retry_delay(
                    attempts,
                    base_sec=self._retry_base_sec,
                    max_sec=self._retry_max_sec,
                )
                with self._lock:
                    turn_collector["retries"] = int(turn_collector.get("retries") or 0) + 1
                    turn_collector["last_retry_error"] = str(exc)[:300]
                    turn_collector["active_tool"] = "api_retry"
                    turn_collector["active_tool_summary"] = (
                        f"Transient prompt RPC error; retry {turn_collector['retries']}/{self._retry_max_attempts} "
                        f"in {delay:.1f}s"
                    )
                    _push_turn_event(
                        turn_collector,
                        {
                            "step": turn_collector.get("steps", 0),
                            "time": _utc_now_iso(),
                            "kind": "tool",
                            "tools": ["api_retry"],
                            "text": turn_collector["active_tool_summary"],
                        },
                    )
                self._flush_telemetry()
                _log(f"session {sid}: transient session/prompt error ({exc}); retrying in {delay:.1f}s")
                if self._shutdown_event.wait(timeout=delay):
                    raise

    def _build_turn_result_locked(self, sess: dict[str, Any], t: dict[str, Any] | None) -> dict[str, Any]:
        elapsed_ms = max(0, int(time.time() * 1000) - t["started_at_ms"]) if t else 0
        reason = t.get("reason") if t else None
        reason_kind = reason.get("kind") if isinstance(reason, dict) and reason.get("kind") else "completed"
        result: dict[str, Any] = {
            "session_id": sess["session_id"],
            "status": reason_kind,
            "cwd": sess["cwd"],
            "provider": self._active_provider,
            "model": self._active_model,
            "reasoning_effort": self._active_reasoning_effort,
            "turn": t.get("turn") if (t and t.get("turn") is not None) else sess.get("turns", 0),
            "steps": t.get("steps", 0) if t else 0,
            "elapsed_ms": elapsed_ms,
            "text": t.get("last_text", "") if t else "",
            "tool_calls": [
                {"tool": c.get("tool"), "status": c.get("status")}
                for c in (t.get("tool_calls") or [])
            ]
            if t
            else [],
            "usage": dict(t["usage"]) if t else None,
        }
        if t and t.get("subagents"):
            result["subagents"] = list(t["subagents"])
        if t and int(t.get("retries") or 0) > 0:
            result["retries"] = int(t["retries"])
        if isinstance(reason, dict) and reason.get("kind") == "error":
            result["error"] = reason.get("error")
        return result

    def _supervise_turn(
        self,
        sid: str,
        *,
        original_prompt: str,
        turn_collector: dict[str, Any],
        done_event: threading.Event,
    ) -> None:
        retries = 0
        try:
            while True:
                self.request("session/wait", {"sessionId": sid}, timeout_ms=None)
                with self._lock:
                    sess = self._sessions.get(sid)
                    reason = turn_collector.get("reason")
                    is_err = isinstance(reason, dict) and reason.get("kind") == "error"
                    err_obj = reason.get("error") if is_err else None
                    can_retry = (
                        is_err
                        and is_transient_api_error(err_obj)
                        and retries < self._retry_max_attempts
                        and not self._shutdown_event.is_set()
                        and sess is not None
                    )
                    if can_retry:
                        retries += 1
                        turn_collector["retries"] = retries
                        err_text, _ = _error_text_and_code(err_obj)
                        turn_collector["last_retry_error"] = err_text[:300]
                        has_progress = bool(
                            turn_collector.get("tool_calls")
                            or int((turn_collector.get("usage") or {}).get("inputTokens") or 0) > 0
                            or turn_collector.get("last_text")
                        )
                        resume_prompt = _MID_TURN_RESUME_PROMPT if has_progress else original_prompt
                        delay = compute_retry_delay(
                            retries,
                            base_sec=self._retry_base_sec,
                            max_sec=self._retry_max_sec,
                        )
                        turn_collector["reason"] = None
                        turn_collector["active_tool"] = "api_retry"
                        turn_collector["active_tool_summary"] = (
                            f"Transient API error; auto-retry {retries}/{self._retry_max_attempts} "
                            f"in {delay:.1f}s ({'resume' if has_progress else 'replay'})"
                        )
                        _push_turn_event(
                            turn_collector,
                            {
                                "step": turn_collector.get("steps", 0),
                                "time": _utc_now_iso(),
                                "kind": "tool",
                                "tools": ["api_retry"],
                                "text": turn_collector["active_tool_summary"],
                            },
                        )
                        sess["status"] = "running"
                        sess["updated_at"] = _utc_now_iso()

                if can_retry:
                    self._flush_telemetry()
                    _log(
                        f"session {sid}: transient upstream API error ({turn_collector['last_retry_error']}); "
                        f"auto-retrying {retries}/{self._retry_max_attempts} in {delay:.1f}s"
                    )
                    if self._shutdown_event.wait(timeout=delay):
                        with self._lock:
                            sess = self._sessions.get(sid)
                            if sess is not None and sess.get("turn_done_event") is done_event:
                                sess["turn_result"] = self._build_turn_result_locked(sess, turn_collector)
                                sess["supervising"] = False
                                sess["status"] = "idle"
                                sess["updated_at"] = _utc_now_iso()
                        self._flush_telemetry()
                        done_event.set()
                        return
                    with self._lock:
                        turn_collector["active_tool"] = ""
                        turn_collector["active_tool_summary"] = ""
                    self._flush_telemetry()
                    self._send_prompt_with_retry(sid, resume_prompt, turn_collector)
                    continue

                out_path = ""
                out_sha = ""
                with self._lock:
                    sess = self._sessions.get(sid)
                    preview_text = str(turn_collector.get("last_text") or "") if sess is not None else ""
                try:
                    out_path, out_sha = write_telemetry_output(self._telemetry_dir, sid, preview_text)
                except Exception:
                    out_path, out_sha = "", ""

                with self._lock:
                    sess = self._sessions.get(sid)
                    if sess is not None and sess.get("turn_done_event") is done_event:
                        result = self._build_turn_result_locked(sess, turn_collector)
                        sess["turn_result"] = result
                        sess["supervising"] = False
                        sess["status"] = "idle"
                        last_res: dict[str, Any] = {
                            "status": result["status"],
                            "turn": result["turn"],
                            "elapsed_ms": result["elapsed_ms"],
                            "preview": result["text"][:200],
                        }
                        if out_path and out_sha:
                            last_res["output_path"] = out_path
                            last_res["output_sha256"] = out_sha
                        sess["last_result"] = last_res
                        sess["updated_at"] = _utc_now_iso()
                self._flush_telemetry()
                done_event.set()
                return
        except Exception as exc:
            with self._lock:
                sess = self._sessions.get(sid)
                if sess is not None and sess.get("turn_done_event") is done_event:
                    sess["turn_exception"] = exc
                    sess["supervising"] = False
                    sess["status"] = "idle"
                    sess["updated_at"] = _utc_now_iso()
            self._flush_telemetry()
            done_event.set()

    def spawn_turn(
        self,
        *,
        prompt: str,
        session_id: str | None = None,
        cwd: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        sess = self._prepare_session(session_id, cwd)
        turn_collector = _create_turn_collector()
        done_event = threading.Event()
        with self._lock:
            sess["role"] = _derive_role(role or sess.get("role"), prompt)
            sess["prompt_preview"] = " ".join(str(prompt or "").strip().split())[:140]
            sess["current_turn"] = turn_collector
            sess["status"] = "running"
            sess["supervising"] = True
            sess["turn_done_event"] = done_event
            sess["turn_result"] = None
            sess["turn_exception"] = None
            sess["updated_at"] = _utc_now_iso()
            sid = sess["session_id"]
        self._flush_telemetry()

        try:
            receipt = self._send_prompt_with_retry(sid, prompt, turn_collector)
        except Exception as exc:
            with self._lock:
                sess["supervising"] = False
                sess["status"] = "idle"
                sess["turn_exception"] = exc
                sess["updated_at"] = _utc_now_iso()
            done_event.set()
            self._flush_telemetry()
            raise

        with self._lock:
            sess["live"] = True
            sess["turns"] = int(sess.get("turns") or 0) + 1
            out = {
                "session_id": sid,
                "role": sess["role"],
                "message_id": receipt.get("messageId") if isinstance(receipt, dict) else None,
                "cwd": sess["cwd"],
                "provider": self._active_provider,
                "model": self._active_model,
                "reasoning_effort": self._active_reasoning_effort,
                "status": "running",
            }
        self._flush_telemetry()

        supervisor = threading.Thread(
            target=self._supervise_turn,
            kwargs={
                "sid": sid,
                "original_prompt": prompt,
                "turn_collector": turn_collector,
                "done_event": done_event,
            },
            name=f"dsh-supervise-{sid[:16]}",
            daemon=True,
        )
        supervisor.start()
        return out

    def wait_turn(self, *, session_id: str, timeout_ms: int | None = None) -> dict[str, Any]:
        self.ensure_started()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise ValueError(f'Unknown session_id "{session_id}". Start one with dsh_run or dsh_spawn first.')
            done_event = sess.get("turn_done_event")
            has_supervisor_state = isinstance(done_event, threading.Event)

        eff_timeout = int(timeout_ms) if timeout_ms else DEFAULT_TIMEOUT_MS
        if has_supervisor_state:
            timeout_sec = (float(eff_timeout) / 1000.0) if eff_timeout > 0 else None
            if not done_event.wait(timeout=timeout_sec):
                raise TimeoutError(f'dsh sdk request "session/wait" timed out after {eff_timeout}ms')
            with self._lock:
                exc = sess.get("turn_exception")
                if exc is not None:
                    raise exc
                res = sess.get("turn_result")
                if res is not None:
                    return res

        self.request("session/wait", {"sessionId": session_id}, timeout_ms=eff_timeout)

        with self._lock:
            t = sess.get("current_turn")
            result = self._build_turn_result_locked(sess, t)
        out_path = ""
        out_sha = ""
        try:
            out_path, out_sha = write_telemetry_output(self._telemetry_dir, session_id, result["text"])
        except Exception:
            out_path, out_sha = "", ""
        with self._lock:
            sess["status"] = "idle"
            last_res: dict[str, Any] = {
                "status": result["status"],
                "turn": result["turn"],
                "elapsed_ms": result["elapsed_ms"],
                "preview": result["text"][:200],
            }
            if out_path and out_sha:
                last_res["output_path"] = out_path
                last_res["output_sha256"] = out_sha
            sess["last_result"] = last_res
            sess["updated_at"] = _utc_now_iso()

        self._flush_telemetry()
        return result

    def run_turn(
        self,
        *,
        prompt: str,
        session_id: str | None = None,
        cwd: str | None = None,
        role: str | None = None,
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        spawned = self.spawn_turn(prompt=prompt, session_id=session_id, cwd=cwd, role=role)
        return self.wait_turn(session_id=spawned["session_id"], timeout_ms=timeout_ms)

    def list_sessions(self) -> dict[str, Any]:
        status = detect_dsh_status(runtime_dir=self._runtime_dir, dsh_home=self._dsh_home)
        provider, model, effort = self._resolve_model_config(status)
        with self._lock:
            return {
                "dsh_installed": bool(status.get("installed")),
                "dsh_configured": bool(status.get("configured")),
                "dsh_version": status.get("dsh_version") or "",
                "node_version": status.get("node_version") or "",
                "runtime_ready": self._ready,
                "provider": self._active_provider or provider,
                "model": self._active_model or model,
                "reasoning_effort": self._active_reasoning_effort or effort,
                "default_cwd": self._default_cwd,
                "sessions": [
                    {
                        "session_id": s["session_id"],
                        "live": s["live"],
                        "status": s["status"],
                        "cwd": s["cwd"],
                        "turns": s["turns"],
                        "created_at": s["created_at"],
                        "updated_at": s["updated_at"],
                        "last_result": s["last_result"],
                    }
                    for s in self._sessions.values()
                ],
            }

    def _stop_child(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            self.request("shutdown", {}, timeout_ms=3000)
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
        self._shutdown_event.set()
        self._flush_telemetry(cleanup=True)
        self._stop_child()


TOOLS: list[dict[str, Any]] = [
    {
        "name": "dsh_run",
        "description": (
            "Run a DeepSeek Harness (dsh sdk) subagent turn synchronously in a persistent runtime "
            "and return its final answer, tool calls, and token usage. Uses the provider/model "
            "configured in ~/.dsh/cordis.patch.yml (or DSH_PROVIDER/DSH_MODEL env vars). "
            "Pass session_id to continue an existing session with KV cache reuse."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Task instruction or follow-up message for the DeepSeek subagent (mutually exclusive with prompt_file).",
                },
                "prompt_file": {
                    "type": "string",
                    "description": "Optional absolute path to a regular, non-symlink UTF-8 file containing the prompt (mutually exclusive with prompt).",
                },
                "role": {
                    "type": "string",
                    "description": "Optional concise 2-6 word role/title shown in Review Pane subagent monitor.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID from a previous dsh_run/dsh_spawn call to continue that conversation.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory (absolute path) for this session. The workspace-write sandbox boundary follows cwd.",
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional timeout in milliseconds (default 300000).",
                },
            },
        },
    },
    {
        "name": "dsh_spawn",
        "description": (
            "Start a DeepSeek Harness subagent turn asynchronously without waiting. Returns session_id "
            "immediately so multiple DeepSeek subagents can run in parallel; collect each result later with dsh_wait."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Task instruction or follow-up message for the DeepSeek subagent (mutually exclusive with prompt_file).",
                },
                "prompt_file": {
                    "type": "string",
                    "description": "Optional absolute path to a regular, non-symlink UTF-8 file containing the prompt (mutually exclusive with prompt).",
                },
                "role": {
                    "type": "string",
                    "description": "Optional concise 2-6 word role/title shown in Review Pane subagent monitor.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional existing session ID to continue.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory (absolute path) for this session.",
                },
            },
        },
    },
    {
        "name": "dsh_wait",
        "description": (
            "Wait for a running DeepSeek Harness subagent session (started via dsh_spawn) and all its "
            "nested subagents to finish, returning the final answer, tool calls, and token usage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session_id returned by dsh_spawn.",
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional timeout in milliseconds (default 300000).",
                },
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "dsh_sessions",
        "description": (
            "List active DeepSeek Harness subagent sessions and installation/runtime status "
            "(installed state, provider, model, working directories, turn counts)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def run_mcp_stdio(runtime: DshSdkRuntime | None = None) -> int:
    rt = runtime if runtime is not None else DshSdkRuntime()
    stdout_lock = threading.Lock()

    def write_mcp(msg: dict[str, Any]) -> None:
        line = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        with stdout_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def handle_tool_call(req_id: Any, params: dict[str, Any]) -> None:
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        try:
            if name == "dsh_run":
                prompt = resolve_prompt_input(args.get("prompt"), args.get("prompt_file"))
                payload = rt.run_turn(
                    prompt=prompt,
                    session_id=args.get("session_id"),
                    cwd=args.get("cwd"),
                    role=args.get("role"),
                    timeout_ms=args.get("timeout_ms"),
                )
            elif name == "dsh_spawn":
                prompt = resolve_prompt_input(args.get("prompt"), args.get("prompt_file"))
                payload = rt.spawn_turn(
                    prompt=prompt,
                    session_id=args.get("session_id"),
                    cwd=args.get("cwd"),
                    role=args.get("role"),
                )
            elif name == "dsh_wait":
                sid = args.get("session_id")
                if not isinstance(sid, str) or not sid.strip():
                    raise ValueError("dsh_wait requires a non-empty string 'session_id'")
                payload = rt.wait_turn(session_id=sid, timeout_ms=args.get("timeout_ms"))
            elif name == "dsh_sessions":
                payload = rt.list_sessions()
            else:
                write_mcp(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                    }
                )
                return

            is_error = isinstance(payload, dict) and payload.get("status") == "error"
            res: dict[str, Any] = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
            }
            if is_error:
                res["isError"] = True
            write_mcp({"jsonrpc": "2.0", "id": req_id, "result": res})
        except Exception as exc:
            _log(f"tool {name} error: {exc}")
            write_mcp(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
                            }
                        ],
                    },
                }
            )

    def _on_signal(_signum: int, _frame: Any) -> None:
        rt.shutdown()
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except Exception:
        pass

    try:
        for raw_line in sys.stdin:
            text = raw_line.strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except Exception as exc:
                _log(f"ignoring malformed JSON line: {exc}")
                continue
            if not isinstance(msg, dict):
                continue
            if "id" not in msg:
                continue

            req_id = msg["id"]
            method = str(msg.get("method") or "")
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

            if method == "initialize":
                proto = params.get("protocolVersion")
                protocol_version = proto if isinstance(proto, str) else "2024-11-05"
                write_mcp(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": protocol_version,
                            "capabilities": {"tools": {}},
                            "serverInfo": MCP_SERVER_INFO,
                        },
                    }
                )
            elif method == "ping":
                write_mcp({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                write_mcp({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                t = threading.Thread(
                    target=handle_tool_call,
                    args=(req_id, params),
                    name="dsh-mcp-tool",
                    daemon=True,
                )
                t.start()
            else:
                write_mcp(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
    finally:
        rt.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_mcp_stdio())
