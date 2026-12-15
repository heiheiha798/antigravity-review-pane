from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


COLAB_CONFIG_DIR = Path(
    os.environ.get("COLAB_CLI_CONFIG_DIR", str(Path.home() / ".config" / "colab-cli"))
).expanduser()

_DEFAULT_COLAB_CANDIDATES = (
    Path.home() / ".local" / "bin" / "colab",
    Path.home() / ".local" / "colab-cli-venv" / "bin" / "colab",
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MIN_INTERVAL_SECONDS = 60.0

_CLI_OPTS_LOCK = threading.Lock()
_CLI_OPTS_CACHE: tuple[str, int, dict[str, Any]] | None = None
_CLI_OPTS_WARMING = False


def resolve_colab_bin() -> str | None:
    explicit = os.environ.get("COLAB_CLI_BIN", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)
    found = shutil.which("colab")
    if found:
        return found
    for cand in _DEFAULT_COLAB_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return None


def _parse_supported_variants(help_text: str, flag: str) -> list[str]:
    """Extract `Supported: X, Y, Z.` candidates for a given CLI option from `colab new --help`."""
    clean = _ANSI_RE.sub("", help_text)
    # Strip rich box drawing chars so wrapped descriptions join cleanly.
    lines: list[str] = []
    for raw in clean.splitlines():
        s = raw.replace("│", " ").replace("╭", " ").replace("╰", " ").replace("─", " ").strip()
        if s:
            lines.append(s)

    # Locate the block starting with `flag` until the next `--` option line.
    flag_idx = -1
    for i, ln in enumerate(lines):
        if re.match(rf"^{re.escape(flag)}\b", ln):
            flag_idx = i
            break
    if flag_idx < 0:
        return []

    block_parts = [lines[flag_idx]]
    for ln in lines[flag_idx + 1 :]:
        if re.match(r"^--[a-zA-Z]", ln):
            break
        block_parts.append(ln)
    block = " ".join(block_parts)

    m = re.search(r"Supported:\s*([A-Za-z0-9_,\s-]+?)(?:\.|$)", block, re.I)
    if not m:
        return []

    out: list[str] = []
    for tok in m.group(1).split(","):
        item = tok.strip()
        if item and re.fullmatch(r"[A-Za-z0-9_-]+", item) and item not in out:
            out.append(item)
    return out


def get_colab_cli_options(
    force: bool = False,
    blocking: bool = True,
    on_ready: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Query `colab new --help` and return CLI-supported GPU/TPU/flag candidates (cached)."""
    global _CLI_OPTS_CACHE, _CLI_OPTS_WARMING
    colab_bin = resolve_colab_bin()
    if not colab_bin:
        return {
            "available": False,
            "colab_bin": "",
            "gpu_candidates": [],
            "tpu_candidates": [],
            "supports_high_mem": False,
            "error": "未找到 colab CLI（请确认已安装 google-colab-cli 并在 PATH 或 ~/.local/bin/colab 中）",
        }

    try:
        mtime_ns = Path(colab_bin).stat().st_mtime_ns
    except OSError:
        mtime_ns = 0

    with _CLI_OPTS_LOCK:
        if (
            not force
            and _CLI_OPTS_CACHE is not None
            and _CLI_OPTS_CACHE[0] == colab_bin
            and _CLI_OPTS_CACHE[1] == mtime_ns
        ):
            return dict(_CLI_OPTS_CACHE[2])
        if not blocking:
            if not _CLI_OPTS_WARMING:
                _CLI_OPTS_WARMING = True

                def _warm() -> None:
                    global _CLI_OPTS_WARMING
                    try:
                        get_colab_cli_options(force=True, blocking=True)
                    finally:
                        with _CLI_OPTS_LOCK:
                            _CLI_OPTS_WARMING = False
                        if on_ready:
                            on_ready()

                threading.Thread(target=_warm, name="review-pane-colab-opts", daemon=True).start()
            return {
                "available": True,
                "loading": True,
                "colab_bin": colab_bin,
                "gpu_candidates": [],
                "tpu_candidates": [],
                "supports_high_mem": False,
                "error": "",
            }

    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    env["COLUMNS"] = "200"
    env["TERM"] = "dumb"

    try:
        proc = subprocess.run(
            [colab_bin, "new", "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10.0,
            check=False,
        )
        help_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        gpus = _parse_supported_variants(help_out, "--gpu")
        tpus = _parse_supported_variants(help_out, "--tpu")
        supports_high_mem = "--high-mem" in help_out
        result: dict[str, Any] = {
            "available": proc.returncode == 0,
            "colab_bin": colab_bin,
            "gpu_candidates": gpus,
            "tpu_candidates": tpus,
            "supports_high_mem": supports_high_mem,
            "error": "" if proc.returncode == 0 else help_out.strip()[:300],
        }
    except Exception as exc:
        result = {
            "available": False,
            "colab_bin": colab_bin,
            "gpu_candidates": [],
            "tpu_candidates": [],
            "supports_high_mem": False,
            "error": str(exc),
        }

    with _CLI_OPTS_LOCK:
        _CLI_OPTS_CACHE = (colab_bin, mtime_ns, result)
    return dict(result)


def get_live_colab_sessions(
    *,
    blocking_cli_probe: bool = False,
    on_cli_ready: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Read authoritative active Colab sessions from ~/.config/colab-cli/sessions.json."""
    sessions_file = COLAB_CONFIG_DIR / "sessions.json"
    cli_opts = get_colab_cli_options(blocking=blocking_cli_probe, on_ready=on_cli_ready)
    if not sessions_file.exists():
        return {
            "source": str(sessions_file),
            "installed": cli_opts["available"],
            "active_sessions": [],
            "active_count": 0,
            "cli_options": cli_opts,
        }

    try:
        raw = json.loads(sessions_file.read_text(encoding="utf-8", errors="ignore") or "{}")
    except Exception as exc:
        return {
            "source": str(sessions_file),
            "installed": True,
            "error": str(exc),
            "active_sessions": [],
            "active_count": 0,
            "cli_options": cli_opts,
        }

    active: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        entries = raw.get("sessions") if "sessions" in raw else raw
        if isinstance(entries, dict):
            for name, info in entries.items():
                if not isinstance(info, dict):
                    info = {"value": info}
                accel = str(
                    info.get("accelerator")
                    or info.get("gpu")
                    or ""
                ).strip()
                if accel.upper() == "NONE":
                    accel = ""
                variant = str(info.get("variant") or "").strip()
                machine_shape = str(info.get("machine_shape") or "").strip()
                active.append(
                    {
                        "name": str(info.get("name") or name),
                        "accelerator": accel or (variant if variant and variant.upper() != "DEFAULT" else "CPU"),
                        "variant": variant,
                        "machine_shape": machine_shape,
                        "endpoint": str(info.get("endpoint") or info.get("proxy_url") or ""),
                        "url": str(info.get("url") or ""),
                        "running": str(info.get("running") or ""),
                        "created_at": str(info.get("created_at") or info.get("createdAt") or ""),
                        "status": str(info.get("status") or "active"),
                    }
                )
        elif isinstance(entries, list):
            for idx, info in enumerate(entries):
                if isinstance(info, dict):
                    accel = str(info.get("accelerator") or info.get("gpu") or "").strip()
                    if accel.upper() == "NONE":
                        accel = ""
                    active.append(
                        {
                            "name": str(info.get("name") or f"session-{idx + 1}"),
                            "accelerator": accel or "CPU",
                            "variant": str(info.get("variant") or ""),
                            "machine_shape": str(info.get("machine_shape") or ""),
                            "endpoint": str(info.get("endpoint") or ""),
                            "url": str(info.get("url") or ""),
                            "running": str(info.get("running") or ""),
                            "created_at": str(info.get("created_at") or ""),
                            "status": str(info.get("status") or "active"),
                        }
                    )

    return {
        "source": str(sessions_file),
        "installed": True,
        "active_sessions": active,
        "active_count": len(active),
        "cli_options": cli_opts,
    }


def stop_colab_session(session_name: str) -> dict[str, Any]:
    """Stop a specific active Colab session via `colab stop -s <session_name>`."""
    name = (session_name or "").strip()
    if not name:
        return {"ok": False, "error": "缺少 Colab 会话名称"}
    colab_bin = resolve_colab_bin()
    if not colab_bin:
        return {"ok": False, "error": "未找到 colab CLI"}

    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    try:
        proc = subprocess.run(
            [colab_bin, "stop", "-s", name],
            capture_output=True,
            text=True,
            env=env,
            timeout=60.0,
            check=False,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0:
            return {
                "ok": False,
                "session_name": name,
                "error": out or f"colab stop 退出码 {proc.returncode}",
            }
        return {
            "ok": True,
            "session_name": name,
            "output": out or f"已停止 Colab 实例 {name}",
        }
    except Exception as exc:
        return {"ok": False, "session_name": name, "error": str(exc)}


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


class ColabPollerManager:
    """Rate-limited (>=60s) Colab GPU polling task manager (strictly 1 assign/min)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",  # idle | running | acquired | cancelled | error
            "gpu": "",
            "session_name": "",
            "high_mem": False,
            "interval_sec": int(_MIN_INTERVAL_SECONDS),
            "attempt": 0,
            "started_at": "",
            "updated_at": "",
            "next_attempt_at": 0.0,
            "last_message": "",
            "probe_output": "",
            "logs": [],
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["logs"] = list(self._state["logs"])
            if snap["status"] == "running" and snap["next_attempt_at"] > 0:
                snap["next_in_sec"] = max(0, int(round(snap["next_attempt_at"] - time.time())))
            else:
                snap["next_in_sec"] = 0
            return snap

    def _append_log(self, msg: str, *, status: str | None = None, on_change: Callable[[], None] | None = None) -> None:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{_ts()}] {msg}"
        with self._lock:
            if status is not None:
                self._state["status"] = status
            self._state["last_message"] = msg
            self._state["updated_at"] = now_iso
            logs = self._state["logs"]
            logs.append(line)
            if len(logs) > 25:
                del logs[:-25]
        if on_change:
            on_change()

    def start(
        self,
        gpu: str,
        session_name: str = "",
        high_mem: bool = False,
        interval_sec: float = _MIN_INTERVAL_SECONDS,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        opts = get_colab_cli_options()
        if not opts["available"] or not opts["colab_bin"]:
            return {"ok": False, "error": opts.get("error") or "colab CLI 不可用"}

        gpu_clean = (gpu or "").strip()
        candidates: list[str] = opts.get("gpu_candidates") or []
        if not gpu_clean:
            return {"ok": False, "error": "请选择目标 GPU 型号"}
        if candidates and gpu_clean not in candidates:
            return {
                "ok": False,
                "error": f"不支持的 GPU 型号 {gpu_clean!r}，可选：{', '.join(candidates)}",
            }

        sess_clean = (session_name or "").strip() or f"colab-{gpu_clean.lower()}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", sess_clean):
            return {"ok": False, "error": "会话名称仅支持字母、数字、下划线、点或连字符"}

        safe_interval = max(_MIN_INTERVAL_SECONDS, float(interval_sec or _MIN_INTERVAL_SECONDS))
        use_high_mem = bool(high_mem) and bool(opts.get("supports_high_mem"))

        with self._lock:
            if self._state["status"] == "running":
                return {"ok": False, "error": "已有 Colab GPU 轮询任务正在运行中"}
            self._stop_event.clear()
            now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
            self._state = {
                "status": "running",
                "gpu": gpu_clean,
                "session_name": sess_clean,
                "high_mem": use_high_mem,
                "interval_sec": int(safe_interval),
                "attempt": 0,
                "started_at": now_iso,
                "updated_at": now_iso,
                "next_attempt_at": 0.0,
                "last_message": f"已启动轮询申请 {gpu_clean}（会话 {sess_clean}，间隔 {int(safe_interval)}s）",
                "probe_output": "",
                "logs": [f"[{_ts()}] 启动轮询申请：GPU={gpu_clean} 会话={sess_clean} 间隔={int(safe_interval)}s{' --high-mem' if use_high_mem else ''}"],
            }
            t = threading.Thread(
                target=self._run_loop,
                args=(opts["colab_bin"], gpu_clean, sess_clean, use_high_mem, safe_interval, on_change),
                name="review-pane-colab-poller",
                daemon=True,
            )
            self._thread = t
            t.start()

        if on_change:
            on_change()
        return {"ok": True, "poller": self.get_state()}

    def stop(self, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        proc_to_kill: subprocess.Popen[str] | None = None
        was_running = False
        with self._lock:
            was_running = self._state["status"] == "running"
            self._stop_event.set()
            proc_to_kill = self._proc
            if was_running:
                self._state["status"] = "cancelled"
                self._state["next_attempt_at"] = 0.0
                self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                self._state["last_message"] = "已手动停止轮询任务"
                self._state["logs"].append(f"[{_ts()}] 已手动停止轮询任务")
        if proc_to_kill is not None:
            try:
                proc_to_kill.terminate()
            except OSError:
                pass
        if on_change:
            on_change()
        return {"ok": True, "was_running": was_running, "poller": self.get_state()}

    def _run_loop(
        self,
        colab_bin: str,
        gpu: str,
        session_name: str,
        high_mem: bool,
        interval_sec: float,
        on_change: Callable[[], None] | None,
    ) -> None:
        env = dict(os.environ)
        # Strictly 1 assign POST per poll tick to avoid burst retries
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        env["NO_COLOR"] = "1"

        cmd = [colab_bin, "new", "-s", session_name, "--gpu", gpu]
        if high_mem:
            cmd.append("--high-mem")

        attempt = 0
        while not self._stop_event.is_set():
            attempt += 1
            t0 = time.monotonic()
            with self._lock:
                self._state["attempt"] = attempt
                self._state["next_attempt_at"] = 0.0
            self._append_log(f"第 {attempt} 次尝试：申请 {gpu}（会话 {session_name}）...", on_change=on_change)

            rc = -1
            stdout = ""
            stderr = ""
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                with self._lock:
                    self._proc = proc
                try:
                    stdout, stderr = proc.communicate(timeout=75.0)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    proc.kill()
                    stdout, stderr = proc.communicate()
                    rc = 124
                    stderr = (stderr or "") + "\n请求超时 (75s)"
            except Exception as exc:
                stderr = str(exc)
                rc = 1
            finally:
                with self._lock:
                    self._proc = None

            if self._stop_event.is_set():
                return

            if rc == 0:
                probe_lines: list[str] = []
                try:
                    usage = subprocess.run(
                        [colab_bin, "usage"],
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=25.0,
                        check=False,
                    )
                    if usage.stdout.strip():
                        probe_lines.append(usage.stdout.strip())
                except Exception:
                    pass
                try:
                    probe = subprocess.run(
                        [colab_bin, "exec", "-s", session_name],
                        input="!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n",
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=45.0,
                        check=False,
                    )
                    if probe.stdout.strip():
                        probe_lines.append(probe.stdout.strip())
                except Exception:
                    pass

                with self._lock:
                    self._state["probe_output"] = "\n".join(probe_lines)[:1000]
                    self._state["next_attempt_at"] = 0.0
                self._append_log(
                    f"成功申请到 {gpu} 实例（会话 {session_name}）！",
                    status="acquired",
                    on_change=on_change,
                )
                return

            lines = [ln.strip() for ln in ((stderr or "") + "\n" + (stdout or "")).splitlines() if ln.strip()]
            summary = _ANSI_RE.sub("", lines[-1])[:200] if lines else f"exit={rc}"
            elapsed = time.monotonic() - t0
            sleep_s = max(0.0, interval_sec - elapsed)
            with self._lock:
                self._state["next_attempt_at"] = time.time() + sleep_s
            self._append_log(
                f"第 {attempt} 次未分配到：{summary}（{int(round(sleep_s))}s 后重试）",
                on_change=on_change,
            )

            if sleep_s > 0 and self._stop_event.wait(timeout=sleep_s):
                return


COLAB_POLLER = ColabPollerManager()
