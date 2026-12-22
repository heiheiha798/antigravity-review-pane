#!/usr/bin/env python3
"""Zero-dependency Universal CLI Agent MCP stdio server.

Drives any CLI coding agent declared in `agents.json` (plus user overrides in
`~/.config/review-pane/agents.json` or `$REVIEW_PANE_AGENTS_CONFIG`) with pure
Python 3 stdlib:
- Exposes 5 MCP tools: `agent_list_adapters`, `agent_run`, `agent_spawn`,
  `agent_wait`, `agent_sessions`.
- Supports `oneshot_cli` adapters (stdin/arg/flag prompts, flag/subprocess cwd,
  text/jsonl output) and delegates `dsh_sdk` adapters cleanly to `DshSdkRuntime`.
- Emits live telemetry (`agent_subagents_<pid>.json`) into the Review Pane
  telemetry directory with atomic writes and `atexit` cleanup.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.agent_registry import (
    AdapterSpec,
    build_oneshot_command,
    extract_permission_mode,
    extract_tools_from_argv,
    get_builtin_agents_config_path,
    get_user_agents_config_path,
    load_adapters,
    parse_jsonl_line,
    parse_jsonl_output,
    probe_adapter,
    resolve_adapter_binary,
)
from server.dsh_mcp import (
    DEFAULT_RETRY_BASE_SEC,
    DEFAULT_RETRY_MAX_ATTEMPTS,
    DEFAULT_RETRY_MAX_SEC,
    DshSdkRuntime,
    compute_retry_delay,
    is_transient_api_error,
    resolve_prompt_input,
    write_telemetry_output,
)
from server.dsh_setup import detect_dsh_status


MCP_SERVER_INFO = {"name": "review-pane-cli-agents", "version": "1.0.0"}
_STDERR_TAIL_LIMIT = 2000
_TELEMETRY_THROTTLE_SEC = 0.2


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _log(msg: str) -> None:
    sys.stderr.write(f"[agent-mcp] {msg}\n")
    sys.stderr.flush()


def _resolve_default_cwd() -> str:
    for env_key in ("AGENT_DEFAULT_CWD", "DSH_DEFAULT_CWD"):
        env_cwd = os.environ.get(env_key, "").strip()
        if env_cwd:
            return str(Path(env_cwd).expanduser().resolve())
    home = Path.home()
    for name in ("code", "workspace", "projects", "src", "dev"):
        cand = home / name
        if cand.is_dir():
            return str(cand.resolve())
    return str(home.resolve())


def _resolve_telemetry_dir() -> Path:
    for env_key in ("AGENT_TELEMETRY_DIR", "DSH_TELEMETRY_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            return Path(override).expanduser().resolve()
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        return (Path(data_dir).expanduser() / "dsh-telemetry").resolve()
    app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
    base = Path(app_data).expanduser() if app_data else (Path.home() / ".gemini" / "antigravity")
    return (base / "plugin_data" / "review-pane" / "dsh-telemetry").resolve()


def _derive_role(role: Any, prompt: Any, adapter_label: str) -> str:
    if isinstance(role, str) and role.strip():
        return role.strip()[:80]
    if isinstance(prompt, str) and prompt.strip():
        first_line = prompt.strip().splitlines()[0].lstrip("#*` \t").strip()
        if first_line:
            return first_line[:72]
    return adapter_label or "CLI Agent"


def _terminate_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=0.5)
        return
    except Exception:
        pass
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


class AgentRuntime:
    """Thread-safe universal runtime managing `oneshot_cli` sessions and delegated `dsh_sdk`."""

    def __init__(
        self,
        *,
        builtin_config_path: Path | str | None = None,
        user_config_path: Path | str | None = None,
        telemetry_dir: Path | str | None = None,
        default_cwd: str | None = None,
        dsh_runtime_dir: Path | str | None = None,
        dsh_home: Path | str | None = None,
        register_atexit: bool = False,
        retry_max_attempts: int | None = None,
        retry_base_sec: float | None = None,
        retry_max_sec: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._telemetry_lock = threading.Lock()
        self._builtin_config = Path(builtin_config_path) if builtin_config_path is not None else None
        self._user_config = Path(user_config_path) if user_config_path is not None else None
        self._telemetry_dir = (
            Path(telemetry_dir).expanduser().resolve() if telemetry_dir is not None else _resolve_telemetry_dir()
        )
        self._telemetry_file = self._telemetry_dir / f"agent_subagents_{os.getpid()}.json"
        self._default_cwd = default_cwd or _resolve_default_cwd()
        self._dsh_runtime_dir = Path(dsh_runtime_dir) if dsh_runtime_dir is not None else None
        self._dsh_home = Path(dsh_home) if dsh_home is not None else None

        self._sessions: dict[str, dict[str, Any]] = {}
        self._dsh_session_adapters: dict[str, tuple[str, str]] = {}
        self._dsh_runtime: DshSdkRuntime | None = None
        self._shutting_down = False
        self._shutdown_event = threading.Event()
        self._last_flush_mono = 0.0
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

        if register_atexit:
            atexit.register(self.shutdown)

    @property
    def telemetry_file(self) -> Path:
        return self._telemetry_file

    def _get_adapters(self) -> dict[str, AdapterSpec]:
        return load_adapters(
            builtin_path=self._builtin_config,
            user_path=self._user_config,
        )

    def _get_dsh_runtime(self) -> DshSdkRuntime:
        with self._lock:
            if self._dsh_runtime is None:
                self._dsh_runtime = DshSdkRuntime(
                    telemetry_dir=self._telemetry_dir,
                    dsh_home=self._dsh_home,
                    runtime_dir=self._dsh_runtime_dir,
                    default_cwd=self._default_cwd,
                )
            return self._dsh_runtime

    def list_adapters(self) -> dict[str, Any]:
        specs = self._get_adapters()
        b_path = get_builtin_agents_config_path(self._builtin_config)
        u_path = get_user_agents_config_path(self._user_config)
        adapters = [
            probe_adapter(
                spec,
                runtime_dir=self._dsh_runtime_dir,
                dsh_home=self._dsh_home,
            )
            for spec in specs.values()
        ]
        return {
            "builtin_config": str(b_path),
            "user_config": str(u_path),
            "user_config_exists": u_path.is_file(),
            "adapters": adapters,
        }

    def _flush_telemetry(self, *, cleanup: bool = False, force: bool = True) -> None:
        try:
            with self._telemetry_lock:
                if cleanup:
                    try:
                        self._telemetry_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return

                with self._lock:
                    if self._shutting_down:
                        return
                    now_mono = time.monotonic()
                    if not force and (now_mono - self._last_flush_mono) < _TELEMETRY_THROTTLE_SEC:
                        return
                    self._last_flush_mono = now_mono

                    now_ms = int(time.time() * 1000)
                    now_iso = _utc_now_iso()
                    sessions_out: list[dict[str, Any]] = []
                    for s in self._sessions.values():
                        if s.get("kind") != "oneshot_cli":
                            continue
                        is_running = s.get("status") == "running"
                        elapsed_ms = (
                            max(0, now_ms - int(s["started_at_ms"]))
                            if is_running
                            else int(s.get("elapsed_ms") or 0)
                        )
                        raw_usage = s.get("usage") if isinstance(s.get("usage"), dict) else {}
                        entry_out: dict[str, Any] = {
                            "session_id": s["session_id"],
                            "adapter": s["adapter"],
                            "adapter_label": s["adapter_label"],
                            "role": s["role"],
                            "prompt_preview": s["prompt_preview"],
                            "cwd": s["cwd"],
                            "status": s["status"],
                            "provider": s.get("provider") or "",
                            "model": s["model"],
                            "reasoning_effort": s.get("reasoning_effort") or "",
                            "permission_mode": s.get("permission_mode") or "",
                            "steps": int(s.get("steps") or 0),
                            "active_tool": s.get("active_tool", "") if is_running else "",
                            "active_tool_summary": s.get("active_tool_summary", "") if is_running else "",
                            "latest_output": str(s.get("latest_output") or "")[-600:],
                            "recent_events": list((s.get("recent_events") or [])[-16:]),
                            "tool_calls_count": len(s.get("tool_calls") or []),
                            "usage": {
                                "inputTokens": int(raw_usage.get("inputTokens") or 0),
                                "outputTokens": int(raw_usage.get("outputTokens") or 0),
                                "cacheReadTokens": int(raw_usage.get("cacheReadTokens") or 0),
                            },
                            "started_at": s["created_at"],
                            "updated_at": s["updated_at"],
                            "elapsed_ms": elapsed_ms,
                        }
                        if s.get("tools"):
                            entry_out["tools"] = list(s["tools"])
                        if s.get("output_path") and s.get("output_sha256"):
                            entry_out["output_path"] = s["output_path"]
                            entry_out["output_sha256"] = s["output_sha256"]
                        sessions_out.append(entry_out)

                    payload = {
                        "pid": os.getpid(),
                        "source": "cli",
                        "updated_at": now_iso,
                        "sessions": sessions_out,
                    }

                self._telemetry_dir.mkdir(parents=True, exist_ok=True)
                tmp = self._telemetry_file.with_name(f"{self._telemetry_file.name}.tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                os.replace(str(tmp), str(self._telemetry_file))
        except Exception:
            # Telemetry failure must never interrupt MCP execution.
            pass

    def spawn_session(
        self,
        *,
        adapter: str,
        prompt: str | None = None,
        prompt_file: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        cwd: str | None = None,
        role: str | None = None,
        extra_args: list[str] | None = None,
        timeout_ms: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        adapter_id = str(adapter or "").strip()
        if not adapter_id:
            raise ValueError("Missing required 'adapter'")
        resolved_prompt = resolve_prompt_input(prompt, prompt_file)

        specs = self._get_adapters()
        spec = specs.get(adapter_id)
        if spec is None:
            known = ", ".join(specs.keys())
            raise ValueError(f"Unknown adapter '{adapter_id}'. Available adapters: {known}")

        if provider is not None and not isinstance(provider, str):
            raise ValueError("'provider' must be a string")
        if model is not None and not isinstance(model, str):
            raise ValueError("'model' must be a string")
        if extra_args is not None:
            if not isinstance(extra_args, list):
                raise ValueError("'extra_args' must be a list of strings")
            extra_args = [str(a) for a in extra_args]

        eff_timeout_ms = int(timeout_ms) if (timeout_ms is not None and int(timeout_ms) > 0) else spec.timeout_ms

        if spec.kind == "dsh_sdk":
            has_overrides = bool(
                (extra_args and len(extra_args) > 0)
                or (provider and provider.strip())
                or (model and model.strip())
            )
            if has_overrides:
                return self._spawn_dsh_headless(
                    spec=spec,
                    prompt=resolved_prompt,
                    provider=provider,
                    model=model,
                    cwd=cwd,
                    role=role,
                    extra_args=extra_args or [],
                    timeout_ms=eff_timeout_ms,
                    session_id=session_id,
                )
            return self._spawn_dsh(
                spec=spec,
                prompt=resolved_prompt,
                cwd=cwd,
                role=role,
                session_id=session_id,
            )

        return self._spawn_oneshot(
            spec=spec,
            prompt=resolved_prompt,
            provider=provider,
            model=model,
            cwd=cwd,
            role=role,
            extra_args=extra_args,
            timeout_ms=eff_timeout_ms,
            session_id=session_id,
        )

    def _spawn_dsh(
        self,
        *,
        spec: AdapterSpec,
        prompt: str,
        cwd: str | None,
        role: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        rt = self._get_dsh_runtime()
        res = rt.spawn_turn(prompt=prompt, session_id=session_id, cwd=cwd, role=role)
        sid = str(res["session_id"])
        with self._lock:
            self._dsh_session_adapters[sid] = (spec.id, spec.label)
        return {
            "session_id": sid,
            "adapter": spec.id,
            "adapter_label": spec.label,
            "model": res.get("model") or spec.default_model,
            "role": res.get("role") or _derive_role(role, prompt, spec.label),
            "cwd": res.get("cwd") or self._default_cwd,
            "status": "running",
        }

    def _resolve_target_cwd(self, cwd: str | None) -> str:
        if cwd and cwd.strip():
            target_cwd = str(Path(cwd.strip()).expanduser().resolve())
            if not os.path.isdir(target_cwd):
                raise ValueError(f"Working directory does not exist: {target_cwd}")
            return target_cwd
        return self._default_cwd if os.path.isdir(self._default_cwd) else str(Path.home())

    def _spawn_dsh_headless(
        self,
        *,
        spec: AdapterSpec,
        prompt: str,
        provider: str | None,
        model: str | None,
        cwd: str | None,
        role: str | None,
        extra_args: list[str],
        timeout_ms: int,
        session_id: str | None,
    ) -> dict[str, Any]:
        status = detect_dsh_status(runtime_dir=self._dsh_runtime_dir, dsh_home=self._dsh_home)
        dsh_bin = str(status.get("dsh_bin") or "").strip()
        node_bin = str(status.get("node_bin") or "").strip()
        node_ok = bool(status.get("node_ok"))

        is_user_binary_override = bool(
            spec.source == "user" and spec.binary and spec.binary.strip() != "dsh"
        )
        if is_user_binary_override:
            resolved_override = resolve_adapter_binary(spec, runtime_dir=self._dsh_runtime_dir)
            if resolved_override:
                dsh_bin = resolved_override
        elif not dsh_bin:
            dsh_bin = resolve_adapter_binary(spec, runtime_dir=self._dsh_runtime_dir)

        if not dsh_bin or (not is_user_binary_override and not node_ok):
            raise RuntimeError(
                "DeepSeek Harness (dsh) is not installed or Node.js >=24.22.3 is missing. "
                "Click '一键安装 DSH' in Review Pane (活动 -> 运行中子 Agent) or run bin/setup-dsh."
            )

        target_cwd = self._resolve_target_cwd(cwd)
        req_provider = (provider or "").strip()
        req_model = (model or "").strip()
        eff_provider = (
            req_provider
            or os.environ.get("DSH_PROVIDER", "").strip()
            or str(status.get("configured_provider") or "").strip()
        )
        eff_model = (
            req_model
            or os.environ.get("DSH_MODEL", "").strip()
            or str(status.get("configured_model") or "").strip()
            or spec.default_model
        )
        eff_effort = (
            os.environ.get("DSH_REASONING_EFFORT", "").strip()
            or str(status.get("configured_reasoning_effort") or "").strip()
        )

        cmd: list[str] = [dsh_bin, "--profile", "headless"]
        cleanup_paths: list[Path] = []
        if req_provider or req_model:
            patch_lines = ["- id: agent-default-model", "  config:"]
            if eff_provider:
                patch_lines.append(f"    provider: {json.dumps(eff_provider)}")
            if eff_model:
                patch_lines.append(f"    model: {json.dumps(eff_model)}")
            if eff_effort:
                patch_lines.append(f"    reasoningEffort: {json.dumps(eff_effort)}")
            patch_text = "\n".join(patch_lines) + "\n"
            fd, tmp_patch = tempfile.mkstemp(prefix="dsh_model_patch_", suffix=".yml")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(patch_text)
            except Exception:
                try:
                    os.unlink(tmp_patch)
                except OSError:
                    pass
                raise
            cleanup_paths.append(Path(tmp_patch))
            cmd.extend(["--patch", tmp_patch])

        if "--json" not in extra_args:
            cmd.append("--json")
        cmd.extend(str(a) for a in extra_args)
        if not extra_args or extra_args[-1] != "-":
            cmd.append("-")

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
        for k, v in spec.env.items():
            env[k] = v

        eff_permission_mode = extract_permission_mode(cmd)
        if eff_permission_mode:
            env["DSH_PERMISSION_MODE"] = eff_permission_mode
        eff_tools = extract_tools_from_argv(cmd)

        try:
            return self._launch_oneshot_process(
                spec=spec,
                prompt=prompt,
                cmd=cmd,
                stdin_text=prompt,
                env=env,
                target_cwd=target_cwd,
                provider=eff_provider,
                model=eff_model,
                reasoning_effort=eff_effort,
                permission_mode=eff_permission_mode,
                tools=eff_tools,
                output_format="jsonl",
                role=role,
                timeout_ms=timeout_ms,
                session_id=session_id,
                cleanup_paths=cleanup_paths,
            )
        except Exception:
            for cp in cleanup_paths:
                try:
                    cp.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _spawn_oneshot(
        self,
        *,
        spec: AdapterSpec,
        prompt: str,
        provider: str | None,
        model: str | None,
        cwd: str | None,
        role: str | None,
        extra_args: list[str] | None,
        timeout_ms: int,
        session_id: str | None,
    ) -> dict[str, Any]:
        resolved_binary = resolve_adapter_binary(spec, runtime_dir=self._dsh_runtime_dir)
        if not resolved_binary:
            raise RuntimeError(
                f"Adapter '{spec.id}' ({spec.label}) executable '{spec.binary}' not found. "
                f"Install it or configure its path in ~/.config/review-pane/agents.json."
            )

        target_cwd = self._resolve_target_cwd(cwd)
        eff_provider = (provider or "").strip()
        eff_model = (model or "").strip() or spec.default_model
        cmd, stdin_text = build_oneshot_command(
            spec,
            resolved_binary=resolved_binary,
            prompt=prompt,
            model=eff_model,
            cwd=target_cwd,
            extra_args=extra_args,
        )

        env = dict(os.environ)
        local_bin = str(Path.home() / ".local" / "bin")
        cur_path = env.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
        if local_bin not in cur_path.split(":"):
            env["PATH"] = f"{local_bin}:{cur_path}"
        for k, v in spec.env.items():
            env[k] = v

        eff_permission_mode = extract_permission_mode(cmd)
        eff_tools = extract_tools_from_argv(cmd)

        return self._launch_oneshot_process(
            spec=spec,
            prompt=prompt,
            cmd=cmd,
            stdin_text=stdin_text,
            env=env,
            target_cwd=target_cwd,
            provider=eff_provider,
            model=eff_model,
            reasoning_effort="",
            permission_mode=eff_permission_mode,
            tools=eff_tools,
            output_format=spec.output_format,
            role=role,
            timeout_ms=timeout_ms,
            session_id=session_id,
            cleanup_paths=[],
        )

    def _launch_oneshot_process(
        self,
        *,
        spec: AdapterSpec,
        prompt: str,
        cmd: list[str],
        stdin_text: str | None,
        env: dict[str, str],
        target_cwd: str,
        provider: str,
        model: str,
        reasoning_effort: str,
        permission_mode: str,
        tools: list[str],
        output_format: str,
        role: str | None,
        timeout_ms: int,
        session_id: str | None,
        cleanup_paths: list[Path],
    ) -> dict[str, Any]:
        sid = (session_id or "").strip() or f"{spec.id}-{uuid.uuid4().hex[:12]}"
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None and existing.get("status") == "running":
                raise ValueError(f"Session '{sid}' is already running")

        now_ms = int(time.time() * 1000)
        now_iso = _utc_now_iso()
        derived_role = _derive_role(role, prompt, spec.label)
        prompt_preview = " ".join(prompt.strip().split())[:140]

        sess: dict[str, Any] = {
            "session_id": sid,
            "adapter": spec.id,
            "adapter_label": spec.label,
            "kind": "oneshot_cli",
            "role": derived_role,
            "prompt_preview": prompt_preview,
            "cwd": target_cwd,
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "permission_mode": permission_mode,
            "tools": list(tools),
            "output_format": output_format,
            "timeout_ms": timeout_ms,
            "status": "running",
            "exit_code": None,
            "elapsed_ms": 0,
            "text": "",
            "stderr_tail": "",
            "tool_calls": [],
            "steps": 0,
            "active_tool": "",
            "active_tool_summary": "",
            "latest_output": "",
            "recent_events": [],
            "usage": {
                "inputTokens": 0,
                "outputTokens": 0,
                "cacheReadTokens": 0,
            },
            "started_at_ms": now_ms,
            "created_at": now_iso,
            "updated_at": now_iso,
            "done_event": threading.Event(),
            "proc": None,
            "timed_out": False,
            "retries": 0,
            "_spawn_cmd": list(cmd),
            "_spawn_env": dict(env),
        }

        with self._lock:
            self._sessions[sid] = sess

        self._flush_telemetry(force=True)

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=target_cwd,
                env=env,
                stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
        except Exception as exc:
            with self._lock:
                sess["status"] = "error"
                sess["exit_code"] = -1
                sess["stderr_tail"] = str(exc)[:_STDERR_TAIL_LIMIT]
                sess["elapsed_ms"] = max(0, int(time.time() * 1000) - now_ms)
                sess["updated_at"] = _utc_now_iso()
                sess["done_event"].set()
            self._flush_telemetry(force=True)
            raise RuntimeError(f"Failed to start adapter '{spec.id}': {exc}") from exc

        with self._lock:
            sess["proc"] = proc

        worker = threading.Thread(
            target=self._run_oneshot_worker,
            args=(sess, proc, stdin_text, cleanup_paths),
            name=f"agent-worker-{sid[:16]}",
            daemon=True,
        )
        worker.start()

        out: dict[str, Any] = {
            "session_id": sid,
            "adapter": spec.id,
            "adapter_label": spec.label,
            "provider": provider,
            "model": model,
            "role": derived_role,
            "cwd": target_cwd,
            "status": "running",
        }
        if permission_mode:
            out["permission_mode"] = permission_mode
        if tools:
            out["tools"] = list(tools)
        return out

    def _run_oneshot_worker(
        self,
        sess: dict[str, Any],
        proc: subprocess.Popen[str],
        stdin_text: str | None,
        cleanup_paths: list[Path] | None = None,
    ) -> None:
        output_format = sess["output_format"]
        deadline_mono = time.monotonic() + max(0.05, float(sess["timeout_ms"]) / 1000.0)
        retries = 0
        cur_proc = proc
        final_text = ""
        raw_stderr = ""
        timed_out = False
        exit_code: int | None = None
        final_tools: list[dict[str, str]] = []
        final_events: list[dict[str, Any]] = []

        try:
            while True:
                stdout_chunks: list[str] = []
                stderr_chunks: list[str] = []

                def _feed_stdin(p: subprocess.Popen[str] = cur_proc) -> None:
                    if stdin_text is None or p.stdin is None:
                        return
                    try:
                        p.stdin.write(stdin_text)
                        p.stdin.flush()
                    except Exception:
                        pass
                    finally:
                        try:
                            p.stdin.close()
                        except Exception:
                            pass

                def _read_stdout(p: subprocess.Popen[str] = cur_proc) -> None:
                    if p.stdout is None:
                        return
                    try:
                        for line in p.stdout:
                            stdout_chunks.append(line)
                            self._on_oneshot_stdout_line(sess, line, output_format)
                    except Exception:
                        pass
                    finally:
                        try:
                            p.stdout.close()
                        except Exception:
                            pass

                def _read_stderr(p: subprocess.Popen[str] = cur_proc) -> None:
                    if p.stderr is None:
                        return
                    try:
                        for line in p.stderr:
                            stderr_chunks.append(line)
                    except Exception:
                        pass
                    finally:
                        try:
                            p.stderr.close()
                        except Exception:
                            pass

                t_stdin = threading.Thread(target=_feed_stdin, daemon=True)
                t_out = threading.Thread(target=_read_stdout, daemon=True)
                t_err = threading.Thread(target=_read_stderr, daemon=True)
                t_stdin.start()
                t_out.start()
                t_err.start()

                remaining_sec = max(0.05, deadline_mono - time.monotonic())
                timed_out = False
                exit_code = None
                try:
                    exit_code = cur_proc.wait(timeout=remaining_sec)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _terminate_process_tree(cur_proc)
                    exit_code = cur_proc.poll()

                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                t_stdin.join(timeout=0.5)

                raw_stdout = "".join(stdout_chunks)
                raw_stderr = "".join(stderr_chunks).strip()
                if len(raw_stderr) > _STDERR_TAIL_LIMIT:
                    raw_stderr = raw_stderr[-_STDERR_TAIL_LIMIT:]

                parsed_error = ""
                if output_format == "jsonl":
                    parsed = parse_jsonl_output(raw_stdout)
                    final_text = parsed["text"]
                    final_tools = parsed["tool_calls"]
                    final_events = parsed["events"]
                    parsed_error = str(parsed.get("error") or "")
                else:
                    final_text = raw_stdout.strip()
                    final_tools = []
                    final_events = []

                with self._lock:
                    if sess.get("timed_out"):
                        timed_out = True
                    seen_tools = bool(final_tools or sess.get("tool_calls"))

                # For stateless oneshot CLI runs, transparently auto-retry transient upstream API errors
                # ONLY if no tool calls have executed yet (100% idempotent) and budget remains.
                error_blob = f"{raw_stderr}\n{parsed_error}\n{final_text}"
                if (
                    not timed_out
                    and exit_code != 0
                    and not seen_tools
                    and retries < self._retry_max_attempts
                    and not self._shutdown_event.is_set()
                    and is_transient_api_error(error_blob)
                ):
                    retries += 1
                    delay = compute_retry_delay(
                        retries,
                        base_sec=self._retry_base_sec,
                        max_sec=self._retry_max_sec,
                    )
                    remaining_after = deadline_mono - time.monotonic()
                    if remaining_after > delay + 0.1:
                        now_iso = _utc_now_iso()
                        with self._lock:
                            sess["retries"] = retries
                            sess["proc"] = None
                            sess["status"] = "running"
                            sess["active_tool"] = "api_retry"
                            sess["active_tool_summary"] = (
                                f"Transient API error; auto-retry {retries}/{self._retry_max_attempts} in {delay:.1f}s"
                            )
                            sess["recent_events"].append(
                                {
                                    "step": int(sess.get("steps") or 0),
                                    "time": now_iso,
                                    "kind": "tool",
                                    "tools": ["api_retry"],
                                    "text": sess["active_tool_summary"],
                                }
                            )
                            del sess["recent_events"][:-24]
                            sess["updated_at"] = now_iso
                        self._flush_telemetry(force=True)
                        _log(
                            f"session {sess['session_id']}: transient CLI API error (rc={exit_code}); "
                            f"auto-retrying {retries}/{self._retry_max_attempts} in {delay:.1f}s"
                        )
                        if not self._shutdown_event.wait(timeout=delay):
                            try:
                                cur_proc = subprocess.Popen(
                                    sess["_spawn_cmd"],
                                    cwd=sess["cwd"],
                                    env=sess["_spawn_env"],
                                    stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True,
                                    errors="replace",
                                    bufsize=1,
                                    start_new_session=True,
                                )
                            except Exception as exc:
                                raw_stderr = f"{raw_stderr}\nRetry spawn failed: {exc}".strip()[-_STDERR_TAIL_LIMIT:]
                            else:
                                with self._lock:
                                    sess["proc"] = cur_proc
                                    sess["active_tool"] = ""
                                    sess["active_tool_summary"] = ""
                                    sess["updated_at"] = _utc_now_iso()
                                self._flush_telemetry(force=True)
                                continue
                break
        finally:
            for cp in cleanup_paths or ():
                try:
                    cp.unlink(missing_ok=True)
                except OSError:
                    pass

        out_path = ""
        out_sha = ""
        try:
            out_path, out_sha = write_telemetry_output(self._telemetry_dir, sess["session_id"], final_text)
        except Exception:
            out_path, out_sha = "", ""

        now_ms = int(time.time() * 1000)
        elapsed_ms = max(0, now_ms - int(sess["started_at_ms"]))
        now_iso = _utc_now_iso()

        with self._lock:
            if sess.get("timed_out"):
                timed_out = True
            if timed_out:
                status = "timeout"
            elif exit_code == 0:
                status = "completed"
            else:
                status = "error"

            sess["status"] = status
            sess["exit_code"] = exit_code
            sess["elapsed_ms"] = elapsed_ms
            sess["text"] = final_text
            sess["stderr_tail"] = raw_stderr
            sess["active_tool"] = ""
            sess["active_tool_summary"] = ""
            if out_path and out_sha:
                sess["output_path"] = out_path
                sess["output_sha256"] = out_sha
            if final_text:
                sess["latest_output"] = final_text[-600:]
            if final_tools:
                sess["tool_calls"] = final_tools
            if final_events:
                sess["recent_events"] = final_events[-16:]
            elif final_text:
                sess["recent_events"] = [
                    {
                        "step": max(1, int(sess.get("steps") or 1)),
                        "time": now_iso,
                        "kind": "agent",
                        "tools": [],
                        "text": final_text[:600],
                    }
                ]
            sess["updated_at"] = now_iso
            sess["proc"] = None

        self._flush_telemetry(force=True)
        sess["done_event"].set()

    def _on_oneshot_stdout_line(self, sess: dict[str, Any], line: str, output_format: str) -> None:
        now_iso = _utc_now_iso()
        force_flush = False
        with self._lock:
            if output_format == "jsonl":
                parsed = parse_jsonl_line(line)
                if parsed is None:
                    return
                ev_type = parsed["type"]
                raw_obj = parsed["raw"]
                if ev_type == "thinking":
                    return
                if ev_type == "session":
                    if isinstance(raw_obj.get("sessionId"), str) and raw_obj["sessionId"].strip():
                        sess["dsh_session_id"] = raw_obj["sessionId"].strip()
                    sess["updated_at"] = now_iso
                    return
                if ev_type == "status":
                    phase = str(raw_obj.get("phase") or "").lower()
                    if phase == "step_end" and isinstance(raw_obj.get("usage"), dict):
                        u = raw_obj["usage"]
                        sess_u = sess.setdefault(
                            "usage",
                            {"inputTokens": 0, "outputTokens": 0, "cacheReadTokens": 0},
                        )
                        sess_u["inputTokens"] += int(u.get("inputTokens") or 0)
                        sess_u["outputTokens"] += int(u.get("outputTokens") or 0)
                        sess_u["cacheReadTokens"] += int(u.get("cacheReadTokens") or 0)
                    sess["updated_at"] = now_iso
                    return
                if ev_type == "tool_result":
                    if sess.get("active_tool"):
                        sess["active_tool"] = ""
                        sess["active_tool_summary"] = ""
                        force_flush = True
                    sess["updated_at"] = now_iso
                elif ev_type == "user" and not parsed["tools"] and not parsed["texts"]:
                    if sess.get("active_tool"):
                        sess["active_tool"] = ""
                        sess["active_tool_summary"] = ""
                        force_flush = True
                for tc in parsed["tools"]:
                    sess["steps"] = int(sess.get("steps") or 0) + 1
                    sess["tool_calls"].append(tc)
                    sess["active_tool"] = tc["tool"]
                    sess["active_tool_summary"] = tc["summary"]
                    sess["recent_events"].append(
                        {
                            "step": sess["steps"],
                            "time": now_iso,
                            "kind": "tool",
                            "tools": [tc["tool"]],
                            "text": f"{tc['tool']}: {tc['summary']}" if tc["summary"] else f"调用工具: {tc['tool']}",
                        }
                    )
                    del sess["recent_events"][:-24]
                    force_flush = True
                for txt in parsed["texts"]:
                    if ev_type == "final":
                        sess["latest_output"] = txt[-600:]
                        sess["active_tool"] = ""
                        sess["active_tool_summary"] = ""
                        force_flush = True
                        continue
                    sess["steps"] = int(sess.get("steps") or 0) + 1
                    sess["active_tool"] = ""
                    sess["active_tool_summary"] = ""
                    sess["latest_output"] = txt[-600:]
                    sess["recent_events"].append(
                        {
                            "step": sess["steps"],
                            "time": now_iso,
                            "kind": "agent",
                            "tools": [],
                            "text": txt[:600],
                        }
                    )
                    del sess["recent_events"][:-24]
                sess["updated_at"] = now_iso
            else:
                stripped = line.rstrip()
                if not stripped:
                    return
                if not sess.get("latest_output"):
                    force_flush = True
                if int(sess.get("steps") or 0) == 0:
                    sess["steps"] = 1
                prev = str(sess.get("latest_output") or "")
                combined = f"{prev}\n{stripped}" if prev else stripped
                sess["latest_output"] = combined[-600:]
                sess["recent_events"] = [
                    {
                        "step": int(sess.get("steps") or 1),
                        "time": now_iso,
                        "kind": "agent",
                        "tools": [],
                        "text": sess["latest_output"],
                    }
                ]
                sess["updated_at"] = now_iso
        self._flush_telemetry(force=force_flush)

    def wait_session(self, *, session_id: str, timeout_ms: int | None = None) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("Missing required 'session_id'")

        with self._lock:
            dsh_meta = self._dsh_session_adapters.get(sid)
            sess = self._sessions.get(sid)

        if dsh_meta is not None:
            adapter_id, adapter_label = dsh_meta
            rt = self._get_dsh_runtime()
            res = rt.wait_turn(session_id=sid, timeout_ms=timeout_ms)
            status = str(res.get("status") or "completed")
            out: dict[str, Any] = {
                "session_id": str(res.get("session_id") or sid),
                "adapter": adapter_id,
                "adapter_label": adapter_label,
                "model": str(res.get("model") or ""),
                "status": status,
                "elapsed_ms": int(res.get("elapsed_ms") or 0),
                "exit_code": 1 if status == "error" else 0,
                "text": str(res.get("text") or ""),
                "stderr_tail": str(res.get("error") or ""),
            }
            if res.get("tool_calls"):
                out["tool_calls"] = res["tool_calls"]
            if res.get("usage"):
                out["usage"] = res["usage"]
            return out

        if sess is None:
            raise ValueError(f"Unknown session_id '{sid}'. Start one with agent_run or agent_spawn first.")

        wait_sec: float | None = None
        if timeout_ms is not None and int(timeout_ms) > 0:
            wait_sec = float(timeout_ms) / 1000.0

        finished = sess["done_event"].wait(timeout=wait_sec)
        if not finished:
            with self._lock:
                sess["timed_out"] = True
                proc = sess.get("proc")
            _terminate_process_tree(proc)
            sess["done_event"].wait(timeout=2.0)

        with self._lock:
            out = {
                "session_id": sess["session_id"],
                "adapter": sess["adapter"],
                "adapter_label": sess["adapter_label"],
                "model": sess["model"],
                "status": sess["status"],
                "elapsed_ms": int(sess.get("elapsed_ms") or 0),
                "exit_code": sess.get("exit_code"),
                "text": str(sess.get("text") or ""),
                "stderr_tail": str(sess.get("stderr_tail") or ""),
            }
            if sess.get("tool_calls"):
                out["tool_calls"] = list(sess["tool_calls"])
            return out

    def run_session(
        self,
        *,
        adapter: str,
        prompt: str | None = None,
        prompt_file: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        cwd: str | None = None,
        role: str | None = None,
        extra_args: list[str] | None = None,
        timeout_ms: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        spawned = self.spawn_session(
            adapter=adapter,
            prompt=prompt,
            prompt_file=prompt_file,
            provider=provider,
            model=model,
            cwd=cwd,
            role=role,
            extra_args=extra_args,
            timeout_ms=timeout_ms,
            session_id=session_id,
        )
        # For oneshot_cli, worker already enforces timeout_ms; for dsh_sdk pass timeout_ms to wait.
        with self._lock:
            is_dsh = spawned["session_id"] in self._dsh_session_adapters
        return self.wait_session(
            session_id=spawned["session_id"],
            timeout_ms=timeout_ms if is_dsh else None,
        )

    def list_sessions(self) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        sessions_list: list[dict[str, Any]] = []
        with self._lock:
            for s in self._sessions.values():
                is_running = s.get("status") == "running"
                elapsed_ms = (
                    max(0, now_ms - int(s["started_at_ms"]))
                    if is_running
                    else int(s.get("elapsed_ms") or 0)
                )
                sessions_list.append(
                    {
                        "session_id": s["session_id"],
                        "adapter": s["adapter"],
                        "adapter_label": s["adapter_label"],
                        "kind": s["kind"],
                        "role": s["role"],
                        "model": s["model"],
                        "cwd": s["cwd"],
                        "status": s["status"],
                        "elapsed_ms": elapsed_ms,
                        "exit_code": s.get("exit_code"),
                        "created_at": s["created_at"],
                        "updated_at": s["updated_at"],
                        "preview": str(s.get("text") or s.get("latest_output") or "")[:200],
                    }
                )
            dsh_rt = self._dsh_runtime
            dsh_adapters = dict(self._dsh_session_adapters)

        if dsh_rt is not None:
            dsh_info = dsh_rt.list_sessions()
            dsh_model = str(dsh_info.get("model") or "")
            for ds in dsh_info.get("sessions") or []:
                dsid = str(ds.get("session_id") or "")
                aid, alabel = dsh_adapters.get(dsid, ("dsh", "DeepSeek Harness"))
                last_res = ds.get("last_result") if isinstance(ds.get("last_result"), dict) else {}
                sessions_list.append(
                    {
                        "session_id": dsid,
                        "adapter": aid,
                        "adapter_label": alabel,
                        "kind": "dsh_sdk",
                        "role": "",
                        "model": dsh_model,
                        "cwd": ds.get("cwd") or "",
                        "status": ds.get("status") or "idle",
                        "elapsed_ms": int(last_res.get("elapsed_ms") or 0),
                        "exit_code": 0 if last_res.get("status") != "error" else 1,
                        "created_at": ds.get("created_at") or "",
                        "updated_at": ds.get("updated_at") or "",
                        "preview": str(last_res.get("preview") or ""),
                    }
                )

        sessions_list.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return {
            "default_cwd": self._default_cwd,
            "telemetry_file": str(self._telemetry_file),
            "sessions": sessions_list,
        }

    def shutdown(self) -> None:
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            procs = [s.get("proc") for s in self._sessions.values() if s.get("proc") is not None]
            dsh_rt = self._dsh_runtime
        self._shutdown_event.set()

        for proc in procs:
            _terminate_process_tree(proc)

        if dsh_rt is not None:
            try:
                dsh_rt.shutdown()
            except Exception:
                pass

        self._flush_telemetry(cleanup=True)


TOOLS: list[dict[str, Any]] = [
    {
        "name": "agent_list_adapters",
        "description": (
            "List all configured CLI agent adapters from built-in agents.json merged with "
            "user overrides (~/.config/review-pane/agents.json or $REVIEW_PANE_AGENTS_CONFIG), "
            "including installed status, resolved binary path, default model, and source."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "agent_run",
        "description": (
            "Run a configured CLI agent adapter synchronously and return its output, status, "
            "exit code, elapsed time, and stderr tail."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter": {
                    "type": "string",
                    "description": "Adapter ID from agent_list_adapters (e.g. qoderclicn, dsh, claude, codex, gemini).",
                },
                "prompt": {
                    "type": "string",
                    "description": "Task instruction or prompt for the CLI agent (mutually exclusive with prompt_file).",
                },
                "prompt_file": {
                    "type": "string",
                    "description": "Optional absolute path to a regular, non-symlink UTF-8 file containing the prompt (mutually exclusive with prompt).",
                },
                "provider": {
                    "type": "string",
                    "description": "Optional provider override (e.g. tokencake). For dsh, runs an isolated headless subprocess with a temporary model patch overlay.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model override (overrides adapter default_model). For dsh, runs an isolated headless subprocess.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory (absolute path).",
                },
                "role": {
                    "type": "string",
                    "description": "Optional concise 2-6 word role/title shown in Review Pane monitor.",
                },
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra CLI arguments passed to the adapter binary (e.g. ['--permission-mode', 'read-only', '--approval-policy', 'never']). For dsh, triggers an isolated headless subprocess.",
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional timeout in milliseconds (overrides adapter timeout_ms).",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID (reuses session for dsh sdk; tracks custom ID for oneshot_cli).",
                },
            },
            "required": ["adapter"],
        },
    },
    {
        "name": "agent_spawn",
        "description": (
            "Start a configured CLI agent adapter asynchronously in the background. Returns "
            "session_id immediately so multiple CLI agents can run in parallel; collect each "
            "result with agent_wait."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter": {
                    "type": "string",
                    "description": "Adapter ID from agent_list_adapters.",
                },
                "prompt": {
                    "type": "string",
                    "description": "Task instruction or prompt for the CLI agent (mutually exclusive with prompt_file).",
                },
                "prompt_file": {
                    "type": "string",
                    "description": "Optional absolute path to a regular, non-symlink UTF-8 file containing the prompt (mutually exclusive with prompt).",
                },
                "provider": {
                    "type": "string",
                    "description": "Optional provider override (e.g. tokencake). For dsh, runs an isolated headless subprocess.",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model override. For dsh, runs an isolated headless subprocess.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory (absolute path).",
                },
                "role": {
                    "type": "string",
                    "description": "Optional concise role/title shown in Review Pane monitor.",
                },
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra CLI arguments (e.g. ['--permission-mode', 'read-only', '--approval-policy', 'never']). For dsh, triggers an isolated headless subprocess.",
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional timeout in milliseconds.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional explicit session ID.",
                },
            },
            "required": ["adapter"],
        },
    },
    {
        "name": "agent_wait",
        "description": (
            "Wait for a spawned CLI agent session (from agent_spawn) to complete and return "
            "{session_id, adapter, adapter_label, model, status, elapsed_ms, exit_code, text, stderr_tail}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session_id returned by agent_spawn.",
                },
                "timeout_ms": {
                    "type": "number",
                    "description": "Optional wait timeout in milliseconds.",
                },
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "agent_sessions",
        "description": "List active and recent CLI agent sessions across all adapters.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def dispatch_tool_call(rt: AgentRuntime, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Execute an MCP tool call and return `(result_obj, rpc_error_obj)`."""
    args = arguments if isinstance(arguments, dict) else {}
    try:
        if name == "agent_list_adapters":
            payload = rt.list_adapters()
        elif name == "agent_run":
            payload = rt.run_session(
                adapter=str(args.get("adapter") or ""),
                prompt=args.get("prompt"),
                prompt_file=args.get("prompt_file"),
                provider=args.get("provider"),
                model=args.get("model"),
                cwd=args.get("cwd"),
                role=args.get("role"),
                extra_args=args.get("extra_args"),
                timeout_ms=args.get("timeout_ms"),
                session_id=args.get("session_id"),
            )
        elif name == "agent_spawn":
            payload = rt.spawn_session(
                adapter=str(args.get("adapter") or ""),
                prompt=args.get("prompt"),
                prompt_file=args.get("prompt_file"),
                provider=args.get("provider"),
                model=args.get("model"),
                cwd=args.get("cwd"),
                role=args.get("role"),
                extra_args=args.get("extra_args"),
                timeout_ms=args.get("timeout_ms"),
                session_id=args.get("session_id"),
            )
        elif name == "agent_wait":
            payload = rt.wait_session(
                session_id=str(args.get("session_id") or ""),
                timeout_ms=args.get("timeout_ms"),
            )
        elif name == "agent_sessions":
            payload = rt.list_sessions()
        else:
            return None, {"code": -32602, "message": f"Unknown tool: {name}"}

        is_error = isinstance(payload, dict) and payload.get("status") in ("error", "timeout")
        res: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
        }
        if is_error:
            res["isError"] = True
        return res, None
    except Exception as exc:
        _log(f"tool {name} error: {exc}")
        return {
            "isError": True,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
                }
            ],
        }, None


def handle_rpc_request(rt: AgentRuntime, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Synchronous JSON-RPC 2.0 dispatcher for unit tests and single-request usage."""
    if not isinstance(msg, dict) or "id" not in msg:
        return None
    req_id = msg["id"]
    method = str(msg.get("method") or "")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if method == "initialize":
        proto = params.get("protocolVersion")
        protocol_version = proto if isinstance(proto, str) else "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {}},
                "serverInfo": MCP_SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        res, err = dispatch_tool_call(rt, name, args)
        if err is not None:
            return {"jsonrpc": "2.0", "id": req_id, "error": err}
        return {"jsonrpc": "2.0", "id": req_id, "result": res}
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_stdio(runtime: AgentRuntime | None = None) -> int:
    rt = runtime if runtime is not None else AgentRuntime(register_atexit=True)
    stdout_lock = threading.Lock()

    def write_mcp(msg: dict[str, Any]) -> None:
        line = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        with stdout_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def _run_tool_thread(req_id: Any, params: dict[str, Any]) -> None:
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        res, err = dispatch_tool_call(rt, name, args)
        if err is not None:
            write_mcp({"jsonrpc": "2.0", "id": req_id, "error": err})
        else:
            write_mcp({"jsonrpc": "2.0", "id": req_id, "result": res})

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
            if not isinstance(msg, dict) or "id" not in msg:
                continue

            method = str(msg.get("method") or "")
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "tools/call":
                t = threading.Thread(
                    target=_run_tool_thread,
                    args=(msg["id"], params),
                    name="agent-mcp-tool",
                    daemon=True,
                )
                t.start()
            else:
                resp = handle_rpc_request(rt, msg)
                if resp is not None:
                    write_mcp(resp)
    finally:
        rt.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_mcp_stdio())
