from __future__ import annotations

import errno
import fcntl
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


from server.colab_auth import (
    COLAB_AUTH_MANAGER,
    _PERMANENT_AUTH_ERROR_RE,
    _TRANSIENT_NETWORK_RE,
    build_colab_subprocess_env,
    classify_colab_error,
    get_colab_log_size,
    has_valid_colab_token,
    read_colab_log_tail,
)
from server.colab_setup import get_colab_runtime_dir
from server.fleet_ssh import (
    build_colab_ssh_command,
    evaluate_colab_gpu_session_guard,
    evaluate_colab_post_connect_guard,
    make_pdeathsig_preexec,
    resolve_colab_ssh_identity,
    terminate_session_group,
)

COLAB_CONFIG_DIR = Path(
    os.environ.get("COLAB_CLI_CONFIG_DIR", str(Path.home() / ".config" / "colab-cli"))
).expanduser()

DEFAULT_GPU_LOCK_DIR = "/tmp/loopserve_gpu_locks"
COLAB_BUSY_MEM_THRESHOLD_MIB = 500
COLAB_BUSY_UTIL_THRESHOLD = 5
_ACTIVE_COLAB_STATUSES = frozenset({"active", "connected", "running", "ready", "online"})

# Hardcoded SM architecture labels strictly for currently supported Google Colab GPUs
# (from `colab new --help`: T4, L4, G4, H100, A100). Unknown GPUs pass through unmodified.
COLAB_GPU_SM_MAP: dict[str, str] = {
    "T4": "sm75",
    "L4": "sm89",
    "G4": "sm120a",
    "H100": "sm90a",
    "A100": "sm80",
}


def lookup_colab_gpu_sm(gpu: str) -> str:
    """Return architecture-accelerated SM code for a supported Colab GPU, or empty string."""
    raw = (gpu or "").strip()
    if not raw:
        return ""
    upper = raw.upper()
    direct = COLAB_GPU_SM_MAP.get(upper)
    if direct:
        return direct
    for model, sm in COLAB_GPU_SM_MAP.items():
        if re.search(rf"(?<![A-Z0-9]){re.escape(model)}(?![A-Z0-9])", upper):
            return sm
    return ""


def format_colab_gpu_label(gpu: str) -> str:
    """Append '(smXX[a])' for supported Colab GPUs while leaving unknown values untouched."""
    raw = (gpu or "").strip()
    if not raw or re.search(r"\(sm\d+[a-z]?\)$", raw, re.I):
        return raw
    sm = lookup_colab_gpu_sm(raw)
    return f"{raw}({sm})" if sm else raw

_DEFAULT_COLAB_CANDIDATES = (
    Path.home() / ".local" / "bin" / "colab",
    Path.home() / ".local" / "colab-cli-venv" / "bin" / "colab",
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MIN_INTERVAL_SECONDS = 60.0
_KEEPALIVE_DEFAULT_INTERVAL_SECONDS = 240.0
_KEEPALIVE_MIN_INTERVAL_SECONDS = 60.0
_KEEPALIVE_TICK_SECONDS = 15.0
_KEEPALIVE_MAX_LOGS = 25
_COLAB_TELEMETRY_PREFIX = "__RP_COLAB_TEL__:"
_COLAB_TELEMETRY_DEFAULT_TTL_SEC = 600.0
_LOCAL_COLAB_PROC_CACHE_TTL_SEC = 1.5
_COLAB_SSH_PROBE_TIMEOUT_SEC = 20.0
_COLAB_EXEC_TRANSIENT_RETRY_DELAY_SEC = 0.25
_COLAB_KEEPALIVE_TRANSIENT_BASE_BACKOFF_SEC = 15.0
_TRANSIENT_COLAB_EXEC_RE = re.compile(
    r"connection was lost|connection closed|connection reset|broken pipe|"
    r"websocket\b.*(?:closed|error|disconnect|timeout)|"
    r"timed out|timeout|temporary failure|\beof\b|"
    r"kex_exchange_identification|"
    r"keepalive\s+(?:timeout|timed out|expired|failed|lost)",
    re.I,
)
_COLAB_MISSING_OR_404_RE = re.compile(
    r"\bnot found\b|"
    r"\bno active sessions\b|"
    r"\balready terminated\b|"
    r"(?:http/\S+\s+|\bhttp\s+|\bstatus(?:\s+code)?[:=\s]+|error[:\s]+|\bcode[:=\s]+)404\b|"
    r"\b404\s*(?:not found|client error|error)\b|"
    r"\(404\)|"
    r"\b404:\s",
    re.I,
)


def _matches_transient_colab_transport(raw_text: str) -> bool:
    return bool(_TRANSIENT_NETWORK_RE.search(raw_text) or _TRANSIENT_COLAB_EXEC_RE.search(raw_text))


def _is_transient_colab_exec_error(text: str) -> bool:
    """Return True if Colab probe/keepalive failure looks like a transient drop/timeout."""
    raw = _ANSI_RE.sub("", text or "")
    if not raw.strip():
        return False
    if _PERMANENT_AUTH_ERROR_RE.search(raw):
        return False
    return _matches_transient_colab_transport(raw)


def _run_colab_telemetry_probe_ssh(
    colab_bin: str,
    session_name: str,
    *,
    env: dict[str, str],
    config_dir: Path | None = None,
    session_state: dict[str, Any] | None = None,
    timeout_sec: float = _COLAB_SSH_PROBE_TIMEOUT_SEC,
    on_proc_start: Callable[[subprocess.Popen[str]], None] | None = None,
    on_proc_end: Callable[[subprocess.Popen[str]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[bool, str, str, str, int | None] | None:
    """Run the lightweight telemetry probe over ``ssh`` via ``colab ssh --proxy-mode``.

    Returns ``None`` if no valid Ed25519/ECDSA SSH identity is available (or the
    pre-connect GPU session guard refuses SSH so ``colab exec`` can safely detect
    404/auth without auto-creating an ``accelerator=NONE`` CPU runtime). Otherwise
    returns ``(ok, stdout_txt, stderr_txt, err_summary, returncode)``.
    """
    identity = resolve_colab_ssh_identity()
    if identity is None:
        return None
    before_state = session_state if isinstance(session_state, dict) else read_colab_session_raw_state(
        session_name,
        config_dir=config_dir,
    )
    before_accel = str(before_state.get("raw_accelerator") or before_state.get("accelerator") or "").strip()
    observed_gpu = "" if before_accel.upper() in ("", "NONE", "CPU") else before_accel
    if observed_gpu:
        pre_ok, _pre_reason, _pre_err = evaluate_colab_gpu_session_guard(
            session_name,
            session_state=before_state,
            observed_gpu_accelerator=observed_gpu,
        )
        if not pre_ok:
            # Skip SSH-first so `colab ssh --proxy-mode` cannot auto-create a CPU runtime;
            # let `colab exec` fallback detect 404/expiry cleanly.
            return None
    priv_key, pub_key = identity
    probe_env = dict(env)
    config_path: Path | None = None
    if config_dir is not None:
        cfg_p = Path(config_dir).expanduser()
        probe_env["COLAB_CLI_CONFIG_DIR"] = str(cfg_p)
        config_path = cfg_p / "sessions.json"
    cmd = build_colab_ssh_command(
        colab_bin,
        session_name,
        priv_key,
        pub_key,
        remote_command="python3 -",
        force=True,
        config_path=config_path,
        server_alive_interval_sec=15,
        server_alive_count_max=2,
        connect_timeout_sec=10,
    )
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=probe_env,
            start_new_session=True,
            preexec_fn=make_pdeathsig_preexec(os.getpid()),
        )
        _register_own_colab_pid(proc.pid)
        if on_proc_start is not None:
            on_proc_start(proc)
        if should_cancel is not None and should_cancel():
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            stdout_txt, stderr_txt = proc.communicate(
                input=_COLAB_TELEMETRY_PROBE_CODE,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            _reap_colab_exec_timeout(proc, timeout_sec=1.0)
            return (False, "", "", f"colab ssh 探测超时 ({int(timeout_sec)}s)", None)
        if observed_gpu:
            after_state = read_colab_session_raw_state(session_name, config_dir=config_dir)
            post_ok, _post_reason, post_err = evaluate_colab_post_connect_guard(
                session_name,
                before_state=before_state,
                after_state=after_state,
                observed_gpu_accelerator=observed_gpu,
            )
            if not post_ok:
                return (False, "", "", post_err, 127)
        if proc.returncode == 0 and _parse_colab_telemetry_stdout(stdout_txt or "") is not None:
            return (True, stdout_txt or "", stderr_txt or "", "", 0)
        raw_err = ((stderr_txt or "") + "\n" + (stdout_txt or "")).strip()
        summary = (
            _format_colab_cli_error(raw_err, proc.returncode)
            if proc.returncode != 0
            else "ssh probe returned no telemetry payload"
        )
        return (False, stdout_txt or "", stderr_txt or "", summary, proc.returncode)
    except Exception as exc:
        if proc is not None:
            _reap_colab_exec_timeout(proc, timeout_sec=1.0)
        return (False, "", "", str(exc)[:200] or exc.__class__.__name__, None)
    finally:
        if proc is not None:
            _unregister_own_colab_pid(proc.pid)
            if on_proc_end is not None:
                on_proc_end(proc)

# Lightweight read-only NVML/nvidia-smi telemetry snippet piggybacked onto keepalive/probe execs.
# Never creates a CUDA context or touches GPU memory; degrades cleanly on CPU-only runtimes.
_COLAB_TELEMETRY_PROBE_CODE = (
    "import json as _j, subprocess as _sp\n"
    "_o = {'keepalive': True}\n"
    "try:\n"
    "    _g = _sp.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=False)\n"
    "    if _g.returncode == 0:\n"
    "        _u, _m, _t = [], [], []\n"
    "        for _ln in _g.stdout.splitlines():\n"
    "            _p = [x.strip() for x in _ln.split(',')]\n"
    "            if len(_p) >= 3:\n"
    "                try:\n"
    "                    _u.append(int(round(float(_p[0]))))\n"
    "                except ValueError:\n"
    "                    pass\n"
    "                try:\n"
    "                    _m.append(int(round(float(_p[1]))))\n"
    "                except ValueError:\n"
    "                    pass\n"
    "                try:\n"
    "                    _t.append(int(round(float(_p[2]))))\n"
    "                except ValueError:\n"
    "                    pass\n"
    "        if _u: _o['gpu_utilization'] = max(_u)\n"
    "        if _m: _o['gpu_memory_used_mib'] = sum(_m)\n"
    "        if _t: _o['gpu_memory_total_mib'] = sum(_t)\n"
    "    _a = _sp.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=False)\n"
    "    if _a.returncode == 0:\n"
    "        _apps = []\n"
    "        for _ln in _a.stdout.splitlines():\n"
    "            _p = [x.strip() for x in _ln.split(',')]\n"
    "            if len(_p) >= 3 and _p[0].isdigit():\n"
    "                _nm = _p[1].rsplit('/', 1)[-1][:48] or 'proc'\n"
    "                try:\n"
    "                    _mb = int(round(float(_p[2])))\n"
    "                except ValueError:\n"
    "                    _mb = 0\n"
    "                _apps.append((_nm, _mb))\n"
    "        _o['active_processes'] = len(_apps)\n"
    "        if _apps:\n"
    "            _o['active_process_summary'] = ', '.join(f'{n}({m}M)' if m > 0 else n for n, m in _apps[:3])\n"
    "except Exception:\n"
    "    pass\n"
    f"print('{_COLAB_TELEMETRY_PREFIX}' + _j.dumps(_o, separators=(',', ':')))\n"
)

_COLAB_TELEMETRY_LOCK = threading.Lock()
_COLAB_TELEMETRY_CACHE: dict[str, dict[str, Any]] = {}
_PROBE_PROCS_LOCK = threading.Lock()
_PROBE_PROCS: dict[str, subprocess.Popen[str]] = {}
_OWN_COLAB_PIDS_LOCK = threading.Lock()
_OWN_COLAB_PIDS: set[int] = set()
_LOCAL_COLAB_PROC_LOCK = threading.Lock()
_LOCAL_COLAB_PROC_CACHE: tuple[float, dict[str, dict[str, Any]]] | None = None
_FLEET_CANCEL_HOOK_LOCK = threading.Lock()
_FLEET_CANCEL_HOOK: Callable[[str], None] | None = None


def register_fleet_cancel_hook(hook: Callable[[str], None] | None) -> None:
    """Register FleetManager cancellation hook invoked by `stop_colab_session()`."""
    global _FLEET_CANCEL_HOOK
    with _FLEET_CANCEL_HOOK_LOCK:
        _FLEET_CANCEL_HOOK = hook


def cancel_fleet_jobs_for_colab_session(session_name: str) -> None:
    """Best-effort cancel of active Fleet jobs targeting `session_name`."""
    target = (session_name or "").strip()
    if not target:
        return
    with _FLEET_CANCEL_HOOK_LOCK:
        hook = _FLEET_CANCEL_HOOK
    if hook is None:
        return
    try:
        hook(target)
    except Exception:
        pass


def _cancel_telemetry_probe_for_session(session_name: str) -> None:
    target = (session_name or "").strip()
    if not target:
        return
    with _PROBE_PROCS_LOCK:
        proc = _PROBE_PROCS.get(target)
    if proc is not None:
        try:
            proc.terminate()
        except OSError:
            pass


def _register_own_colab_pid(pid: int | None) -> None:
    if isinstance(pid, int) and pid > 1:
        with _OWN_COLAB_PIDS_LOCK:
            _OWN_COLAB_PIDS.add(pid)


def _unregister_own_colab_pid(pid: int | None) -> None:
    if isinstance(pid, int) and pid > 1:
        with _OWN_COLAB_PIDS_LOCK:
            _OWN_COLAB_PIDS.discard(pid)


def _reap_colab_exec_timeout(proc: subprocess.Popen[str], *, timeout_sec: float = 1.0) -> None:
    """Terminate a timed-out `colab exec` process group and bound pipe cleanup."""
    try:
        if isinstance(getattr(proc, "pid", None), int) and proc.pid > 1:
            terminate_session_group(proc, timeout_sec=timeout_sec, allow_reaped_pgid=True)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        try:
            proc.communicate(timeout=1.0)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        try:
            if proc.poll() is None:
                proc.wait(timeout=0.2)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _parse_colab_telemetry_stdout(stdout: str) -> dict[str, Any] | None:
    """Extract structured NVML/nvidia-smi telemetry emitted by `_COLAB_TELEMETRY_PROBE_CODE`."""
    if not stdout:
        return None
    clean = _ANSI_RE.sub("", stdout)
    payload: dict[str, Any] | None = None
    for line in reversed(clean.splitlines()):
        idx = line.find(_COLAB_TELEMETRY_PREFIX)
        if idx < 0:
            continue
        raw_json = line[idx + len(_COLAB_TELEMETRY_PREFIX) :].strip()
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                payload = parsed
                break
        except Exception:
            continue
    if payload is None:
        return None
    tel = _extract_gpu_telemetry(payload)
    summary = str(payload.get("active_process_summary") or "").strip()[:140]
    return {
        **tel,
        "active_process_summary": summary,
    }


def record_colab_telemetry(
    session_name: str,
    telemetry: dict[str, Any],
    *,
    probed_at: float | None = None,
    ttl_sec: float = _COLAB_TELEMETRY_DEFAULT_TTL_SEC,
    endpoint: str = "",
) -> None:
    name = (session_name or "").strip()
    if not name or not isinstance(telemetry, dict):
        return
    ts = time.time() if probed_at is None else float(probed_at)
    safe_ttl = max(60.0, float(ttl_sec))
    entry = {
        "gpu_memory_used_mib": _parse_optional_nonneg_int(telemetry.get("gpu_memory_used_mib")),
        "gpu_memory_total_mib": _parse_optional_nonneg_int(telemetry.get("gpu_memory_total_mib")),
        "gpu_utilization": _parse_optional_nonneg_int(telemetry.get("gpu_utilization")),
        "active_processes": _parse_optional_nonneg_int(telemetry.get("active_processes")),
        "active_process_summary": str(telemetry.get("active_process_summary") or "").strip()[:140],
        "endpoint": str(endpoint or "").strip(),
        "probed_at": ts,
        "expires_at": ts + safe_ttl,
    }
    with _COLAB_TELEMETRY_LOCK:
        _COLAB_TELEMETRY_CACHE[name] = entry


def get_cached_colab_telemetry(
    session_name: str,
    *,
    now: float | None = None,
    endpoint: str | None = None,
) -> dict[str, Any] | None:
    name = (session_name or "").strip()
    if not name:
        return None
    now_ts = time.time() if now is None else float(now)
    with _COLAB_TELEMETRY_LOCK:
        entry = _COLAB_TELEMETRY_CACHE.get(name)
        if not entry:
            return None
        if now_ts > float(entry.get("expires_at") or 0.0):
            _COLAB_TELEMETRY_CACHE.pop(name, None)
            return None
        if endpoint is not None:
            cached_ep = str(entry.get("endpoint") or "").strip()
            current_ep = str(endpoint).strip()
            if cached_ep != current_ep and (cached_ep or current_ep):
                _COLAB_TELEMETRY_CACHE.pop(name, None)
                return None
        return dict(entry)


def clear_colab_telemetry(session_name: str | None = None) -> None:
    with _COLAB_TELEMETRY_LOCK:
        if session_name is None:
            _COLAB_TELEMETRY_CACHE.clear()
        else:
            _COLAB_TELEMETRY_CACHE.pop((session_name or "").strip(), None)


_COLAB_ACTIVE_SUBCOMMANDS = frozenset({"ssh", "exec", "run"})


def _extract_colab_cli_session_from_argv(argv: list[str], *, single_session_fallback: str = "") -> tuple[str, str] | None:
    """Return (session_name, subcommand) if argv represents an active `colab <subcmd>` process."""
    if not argv:
        return None
    # Match either `colab ...` or `python .../colab ...`
    start_idx = -1
    for i, tok in enumerate(argv[:3]):
        base = Path(tok).name
        if base == "colab":
            start_idx = i + 1
            break
    if start_idx < 0 or start_idx >= len(argv):
        return None

    subcmd = ""
    session_name = ""
    i = start_idx
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if not subcmd:
            if tok in ("-c", "--client-oauth-config", "--config", "--auth"):
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            subcmd = tok
            i += 1
            continue
        if tok in ("-s", "--session") and i + 1 < len(argv):
            session_name = argv[i + 1].strip()
            i += 2
            continue
        if tok.startswith("--session="):
            session_name = tok.split("=", 1)[1].strip()
            i += 1
            continue
        i += 1

    if subcmd not in _COLAB_ACTIVE_SUBCOMMANDS:
        return None
    target = session_name or single_session_fallback
    if not target:
        return None
    return (target, subcmd)


def _probe_local_colab_cli_processes(
    *,
    active_session_names: set[str] | None = None,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fast read-only /proc scan for live same-UID `colab ssh/exec/run` subprocesses."""
    global _LOCAL_COLAB_PROC_CACHE
    now_mono = time.monotonic()
    with _LOCAL_COLAB_PROC_LOCK:
        if not force and _LOCAL_COLAB_PROC_CACHE is not None and (now_mono - _LOCAL_COLAB_PROC_CACHE[0]) < _LOCAL_COLAB_PROC_CACHE_TTL_SEC:
            return {k: dict(v) for k, v in _LOCAL_COLAB_PROC_CACHE[1].items()}

    single_fallback = ""
    if active_session_names and len(active_session_names) == 1:
        single_fallback = next(iter(active_session_names))

    my_uid = os.getuid()
    my_pid = os.getpid()
    with _OWN_COLAB_PIDS_LOCK:
        own_pids = set(_OWN_COLAB_PIDS)

    found: dict[str, dict[str, Any]] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            for entry in proc_root.iterdir():
                name = entry.name
                if not name.isdigit():
                    continue
                pid = int(name)
                if pid <= 1 or pid == my_pid or pid in own_pids:
                    continue
                try:
                    if entry.stat().st_uid != my_uid:
                        continue
                    stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                    rparen = stat_txt.rfind(")")
                    if rparen >= 0:
                        flds = stat_txt[rparen + 1 :].split()
                        if flds and flds[0] == "Z":
                            continue
                    raw_cmd = (entry / "cmdline").read_bytes()
                    if not raw_cmd or b"colab" not in raw_cmd:
                        continue
                    argv = [p.decode("utf-8", errors="ignore") for p in raw_cmd.split(b"\x00") if p]
                except OSError:
                    continue
                parsed = _extract_colab_cli_session_from_argv(argv, single_session_fallback=single_fallback)
                if not parsed:
                    continue
                sess_name, subcmd = parsed
                if active_session_names is not None and sess_name not in active_session_names:
                    continue
                if sess_name not in found:
                    found[sess_name] = {
                        "pid": pid,
                        "subcommand": subcmd,
                        "command": f"colab {subcmd} (PID {pid})",
                    }
        except OSError:
            pass

    with _LOCAL_COLAB_PROC_LOCK:
        _LOCAL_COLAB_PROC_CACHE = (now_mono, {k: dict(v) for k, v in found.items()})
    return found

_CLI_OPTS_LOCK = threading.Lock()
_CLI_OPTS_CACHE: tuple[str, int, dict[str, Any]] | None = None
_CLI_OPTS_WARMING = False

# Per-session lifecycle coordination so `colab stop -s <name>` never races with
# an in-flight post-assign probe or keepalive `colab exec -s <name>` (which
# would otherwise write the deleted session back into ~/.config/colab-cli/sessions.json).
_SESSION_OPS_LOCK = threading.Lock()
_SESSION_LOCKS: dict[str, threading.Lock] = {}
_STOPPING_SESSIONS: set[str] = set()
_SESSION_STOPPED_AT: dict[str, float] = {}


def _get_session_lock(name: str) -> threading.Lock:
    with _SESSION_OPS_LOCK:
        lk = _SESSION_LOCKS.get(name)
        if lk is None:
            lk = threading.Lock()
            _SESSION_LOCKS[name] = lk
        return lk


def _is_session_stopping(name: str) -> bool:
    with _SESSION_OPS_LOCK:
        return name in _STOPPING_SESSIONS


def _session_stopped_at(name: str) -> float:
    with _SESSION_OPS_LOCK:
        return float(_SESSION_STOPPED_AT.get(name, 0.0))


def _format_colab_cli_error(raw_output: str, returncode: int) -> str:
    """Extract a concise, readable error summary from colab CLI output (stripping Rich tracebacks)."""
    clean = _ANSI_RE.sub("", raw_output or "").strip()
    if not clean:
        return f"colab stop 退出码 {returncode}"
    lines: list[str] = []
    for raw in clean.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s[0] in ("╭", "│", "╰") or set(s) <= {"─", "━", " "}:
            continue
        lines.append(s)
    if lines:
        for ln in reversed(lines):
            if any(
                tok in ln
                for tok in ("Error:", "Exception:", "[colab] Error", "not found", "Not Found", "404")
            ):
                return ln[:260]
        return lines[-1][:260]
    return clean[:260]


def _is_colab_missing_or_unassign_404(raw_output: str) -> bool:
    raw = _ANSI_RE.sub("", raw_output or "")
    if not raw.strip():
        return False
    if _PERMANENT_AUTH_ERROR_RE.search(raw):
        return False
    if _matches_transient_colab_transport(raw):
        return False
    return bool(_COLAB_MISSING_OR_404_RE.search(raw))


def invalidate_colab_cli_options_cache() -> None:
    global _CLI_OPTS_CACHE
    with _CLI_OPTS_LOCK:
        _CLI_OPTS_CACHE = None


def resolve_colab_bin() -> str | None:
    explicit = os.environ.get("COLAB_CLI_BIN", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
    rdir = get_colab_runtime_dir()
    for runtime_cand in (rdir / "bin" / "colab", rdir / "venv" / "bin" / "colab"):
        if runtime_cand.is_file() and os.access(str(runtime_cand), os.X_OK):
            return str(runtime_cand)
    found = shutil.which("colab")
    if found:
        return found
    for cand in _DEFAULT_COLAB_CANDIDATES:
        if cand.is_file() and os.access(str(cand), os.X_OK):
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
            "gpu_sm_map": {},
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
                "gpu_sm_map": {},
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
            "gpu_sm_map": {g: sm for g in gpus if (sm := lookup_colab_gpu_sm(g))},
            "tpu_candidates": tpus,
            "supports_high_mem": supports_high_mem,
            "error": "" if proc.returncode == 0 else help_out.strip()[:300],
        }
    except Exception as exc:
        result = {
            "available": False,
            "colab_bin": colab_bin,
            "gpu_candidates": [],
            "gpu_sm_map": {},
            "tpu_candidates": [],
            "supports_high_mem": False,
            "error": str(exc),
        }

    with _CLI_OPTS_LOCK:
        _CLI_OPTS_CACHE = (colab_bin, mtime_ns, result)
    return dict(result)


def _parse_timestamp(value: Any) -> float:
    """Parse a timestamp (epoch, ISO string, local datetime string, list, or dict) into unix epoch seconds."""
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else 0.0
    if isinstance(value, (list, tuple)):
        for item in reversed(value):
            ts = _parse_timestamp(item)
            if ts > 0:
                return ts
        return 0.0
    if isinstance(value, dict):
        for key in ("timestamp", "at", "time", "updated_at", "finished_at", "started_at"):
            if key in value:
                ts = _parse_timestamp(value[key])
                if ts > 0:
                    return ts
        return 0.0
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return 0.0
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            try:
                num = float(s)
                return num if num > 0 else 0.0
            except ValueError:
                return 0.0
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        try:
            dt = datetime.fromisoformat(iso)
            return dt.timestamp()
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
            try:
                return datetime.strptime(s, fmt).timestamp()
            except ValueError:
                continue
    return 0.0


def _normalize_running_field(raw_running: Any) -> str:
    if not raw_running:
        return ""
    if isinstance(raw_running, (list, tuple)):
        return " ".join(str(x) for x in raw_running if x is not None).strip()
    if isinstance(raw_running, dict):
        return json.dumps(raw_running, ensure_ascii=False)
    return str(raw_running).strip()


def _parse_optional_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(round(value)) if value >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            num = float(s)
            return int(round(num)) if num >= 0 else None
        except ValueError:
            return None
    return None


def _extract_gpu_telemetry(info: dict[str, Any]) -> dict[str, int | None]:
    tel = info.get("gpu_telemetry") if isinstance(info.get("gpu_telemetry"), dict) else {}

    def _pick(*keys: str) -> Any:
        for k in keys:
            if k in info and info[k] is not None:
                return info[k]
            if k in tel and tel[k] is not None:
                return tel[k]
        return None

    mem_used = _parse_optional_nonneg_int(_pick("gpu_memory_used_mib", "memory_used_mib", "mem_used_mib"))
    mem_total = _parse_optional_nonneg_int(_pick("gpu_memory_total_mib", "memory_total_mib", "mem_total_mib"))
    gpu_util = _parse_optional_nonneg_int(_pick("gpu_utilization", "utilization_gpu", "gpu_util"))
    raw_procs = _pick("active_processes", "gpu_processes")
    if isinstance(raw_procs, (list, tuple)):
        active_procs: int | None = len(raw_procs)
    else:
        active_procs = _parse_optional_nonneg_int(raw_procs)
    return {
        "gpu_memory_used_mib": mem_used,
        "gpu_memory_total_mib": mem_total,
        "gpu_utilization": gpu_util,
        "active_processes": active_procs,
    }


def default_gpu_lock_dir(explicit: Path | str | None = None) -> Path:
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    env_dir = os.environ.get("LOOPSERVE_REMOTE_GPU_LOCK_DIR", "").strip()
    return Path(env_dir or DEFAULT_GPU_LOCK_DIR).expanduser()


def default_gpu_backends_config(explicit: Path | str | None = None) -> Path:
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    env_cfg = os.environ.get("LOOPSERVE_GPU_BACKENDS_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    return Path.home() / ".config" / "loopserve" / "gpu_backends.json"


def _safe_lock_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _load_colab_backend_session_map(config_path: Path | str | None = None) -> dict[str, str]:
    """Return mapping of ``backend_name -> colab_session_name`` from remote_gpu.py config."""
    builtin_a100_session = os.environ.get("LOOPSERVE_COLAB_SESSION", "bench-a100").strip() or "bench-a100"
    mapping: dict[str, str] = {"a100": builtin_a100_session}
    cfg_file = default_gpu_backends_config(config_path)
    if not cfg_file.is_file():
        return mapping
    try:
        data = json.loads(cfg_file.read_text(encoding="utf-8", errors="ignore") or "{}")
    except Exception:
        return mapping
    if not isinstance(data, dict):
        return mapping
    raw_backends = data.get("backends")
    if raw_backends is None:
        raw_backends = {
            k: v for k, v in data.items() if k != "default_backend" and isinstance(v, dict)
        }
    if not isinstance(raw_backends, dict):
        return mapping
    for bname, entry in raw_backends.items():
        if not isinstance(entry, dict):
            continue
        name_str = str(bname).strip()
        if not name_str:
            continue
        default_kind = "colab" if name_str == "a100" else "ssh"
        kind = str(entry.get("kind") or default_kind).strip().lower()
        if kind == "colab":
            default_sess = builtin_a100_session if name_str == "a100" else name_str
            sess = str(entry.get("session") or default_sess).strip() or default_sess
            mapping[name_str] = sess
        else:
            mapping.pop(name_str, None)
    return mapping


def _read_lock_meta(meta_path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore") or "{}")
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _probe_flock_lock(lock_dir: Path, lock_name: str) -> tuple[bool, dict[str, Any]]:
    """Non-blocking flock probe (<1ms, zero SSH) returning ``(is_busy, meta)``."""
    safe = _safe_lock_name(lock_name)
    lock_path = lock_dir / f"{safe}.lock"
    meta_path = lock_dir / f"{safe}.meta.json"
    if not lock_path.is_file():
        return False, {}
    fd: int | None = None
    try:
        try:
            fd = os.open(str(lock_path), os.O_RDWR)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                fd = os.open(str(lock_path), os.O_RDONLY)
            else:
                return False, {}
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                return True, _read_lock_meta(meta_path)
            return False, {}
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return False, {}
    except OSError:
        return False, {}
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _normalize_lock_holder(backend_name: str, meta: dict[str, Any]) -> dict[str, Any]:
    raw_cmd = meta.get("command")
    if isinstance(raw_cmd, (list, tuple)):
        cmd_str = " ".join(str(x) for x in raw_cmd if x is not None).strip()
    elif raw_cmd:
        cmd_str = str(raw_cmd).strip()
    else:
        cmd_str = ""
    raw_pid = meta.get("pid")
    pid_val: int | None = None
    if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
        pid_val = raw_pid
    elif isinstance(raw_pid, str) and raw_pid.strip().isdigit():
        pid_val = int(raw_pid.strip())
    started_at = meta.get("started_at")
    started_at_f: float | None = (
        float(started_at)
        if isinstance(started_at, (int, float)) and not isinstance(started_at, bool) and started_at > 0
        else None
    )
    started_at_iso = str(meta.get("started_at_iso") or "").strip()
    if not started_at_iso and started_at_f is not None:
        try:
            started_at_iso = datetime.fromtimestamp(started_at_f).astimezone().isoformat(timespec="seconds")
        except Exception:
            started_at_iso = ""
    return {
        "backend": str(meta.get("backend") or backend_name).strip() or backend_name,
        "pid": pid_val,
        "command": cmd_str,
        "worktree": str(meta.get("worktree") or "").strip(),
        "started_at": started_at_f,
        "started_at_iso": started_at_iso,
    }


def _probe_colab_session_lock(
    session_name: str,
    *,
    lock_dir: Path,
    backend_session_map: dict[str, str],
) -> dict[str, Any] | None:
    """Check if any live remote_gpu flock targets ``session_name``."""
    if not session_name or not lock_dir.is_dir():
        return None
    candidates: list[str] = []
    for bname, mapped_sess in backend_session_map.items():
        if mapped_sess == session_name and bname not in candidates:
            candidates.append(bname)
    if session_name not in candidates:
        candidates.append(session_name)

    for cand in candidates:
        is_busy, meta = _probe_flock_lock(lock_dir, cand)
        if is_busy:
            return _normalize_lock_holder(cand, meta)

    try:
        for meta_path in lock_dir.glob("*.meta.json"):
            meta = _read_lock_meta(meta_path)
            if str(meta.get("session") or "").strip() != session_name:
                continue
            lock_stem = meta_path.name[: -len(".meta.json")]
            if lock_stem in candidates:
                continue
            is_busy, live_meta = _probe_flock_lock(lock_dir, lock_stem)
            if is_busy:
                return _normalize_lock_holder(lock_stem, live_meta or meta)
    except OSError:
        pass
    return None


def _enrich_session_usage(
    sess: dict[str, Any],
    *,
    lock_dir: Path | None,
    backend_session_map: dict[str, str],
    cached_telemetry: dict[str, Any] | None = None,
    local_cli_activity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach live occupancy fields (usage_status, in_use, in_use_reason, busy_detail, lock_holder)."""
    enriched = dict(sess)
    name = str(enriched.get("name") or "").strip()
    raw_status = str(enriched.get("status") or "active").strip().lower() or "active"
    is_connected = raw_status in _ACTIVE_COLAB_STATUSES

    # Merge freshly probed NVML/nvidia-smi telemetry, taking precedence over stale/zero
    # placeholder fields in sessions.json so live GPU usage is never masked.
    if isinstance(cached_telemetry, dict):
        for k in (
            "gpu_memory_used_mib",
            "gpu_memory_total_mib",
            "gpu_utilization",
            "active_processes",
        ):
            if cached_telemetry.get(k) is not None:
                enriched[k] = cached_telemetry[k]
        if cached_telemetry.get("active_process_summary"):
            enriched["active_process_summary"] = str(cached_telemetry["active_process_summary"])
        elif cached_telemetry.get("active_processes") == 0:
            enriched["active_process_summary"] = ""
        if cached_telemetry.get("probed_at"):
            enriched["telemetry_probed_at"] = float(cached_telemetry["probed_at"])

    lock_holder = (
        _probe_colab_session_lock(
            name,
            lock_dir=lock_dir,
            backend_session_map=backend_session_map,
        )
        if lock_dir is not None and name
        else None
    )
    running_text = str(enriched.get("running") or "").strip()
    mem_used = enriched.get("gpu_memory_used_mib")
    mem_total = enriched.get("gpu_memory_total_mib")
    gpu_util = enriched.get("gpu_utilization")
    active_procs = enriched.get("active_processes")
    proc_summary = str(enriched.get("active_process_summary") or "").strip()

    in_use = False
    reasons: list[str] = []
    busy_detail = ""

    if lock_holder is not None:
        in_use = True
        backend = lock_holder.get("backend") or name
        pid = lock_holder.get("pid")
        reasons.append(f"remote_gpu lock ({backend}, pid {pid})" if pid else f"remote_gpu lock ({backend})")
        if lock_holder.get("command"):
            busy_detail = str(lock_holder["command"])[:140]
        elif lock_holder.get("worktree"):
            busy_detail = Path(str(lock_holder["worktree"])).name
        else:
            busy_detail = f"remote_gpu ({backend})"

    if running_text:
        in_use = True
        reasons.append(f"colab running: {running_text[:80]}")
        if not busy_detail:
            busy_detail = running_text[:140]

    if isinstance(local_cli_activity, dict) and local_cli_activity.get("pid"):
        in_use = True
        subcmd = str(local_cli_activity.get("subcommand") or "cli")
        lpid = local_cli_activity.get("pid")
        reasons.append(f"local colab {subcmd} (pid {lpid})")
        if not busy_detail:
            busy_detail = str(local_cli_activity.get("command") or f"colab {subcmd} (PID {lpid})")[:140]

    if isinstance(active_procs, int) and active_procs > 0:
        in_use = True
        reasons.append(f"GPU {active_procs} active process" + ("" if active_procs == 1 else "es"))
        if not busy_detail:
            busy_detail = proc_summary[:140] if proc_summary else f"GPU {active_procs} 个活动进程"

    if isinstance(mem_used, (int, float)) and mem_used > COLAB_BUSY_MEM_THRESHOLD_MIB:
        in_use = True
        gib = mem_used / 1024.0
        reasons.append(f"GPU {gib:.1f} GiB used")
        if not busy_detail:
            if isinstance(mem_total, (int, float)) and mem_total > 0:
                busy_detail = f"显存 {gib:.1f} / {mem_total / 1024.0:.1f} GB"
            else:
                busy_detail = f"显存 {gib:.1f} GB 使用中"

    if isinstance(gpu_util, (int, float)) and gpu_util > COLAB_BUSY_UTIL_THRESHOLD:
        in_use = True
        reasons.append(f"GPU {int(round(gpu_util))}% util")
        if not busy_detail:
            busy_detail = f"GPU 算力 {int(round(gpu_util))}%"

    if is_connected:
        usage_status = "occupied" if in_use else "idle"
    else:
        usage_status = raw_status

    effective_in_use = bool(in_use and is_connected)
    enriched["usage_status"] = usage_status
    enriched["in_use"] = effective_in_use
    enriched["in_use_reason"] = "; ".join(reasons) if effective_in_use else ""
    enriched["busy_detail"] = busy_detail if effective_in_use else ""
    enriched["lock_holder"] = lock_holder if effective_in_use else None
    return enriched


def _parse_sessions_payload(raw: Any) -> list[dict[str, Any]]:
    active: list[dict[str, Any]] = []
    if not isinstance(raw, dict):
        return active
    entries = raw.get("sessions") if "sessions" in raw else raw
    if isinstance(entries, dict):
        for name, info in entries.items():
            if not isinstance(info, dict):
                info = {"value": info}
            raw_accel = str(info.get("accelerator") or info.get("gpu") or "").strip()
            accel = "" if raw_accel.upper() == "NONE" else raw_accel
            variant = str(info.get("variant") or "").strip()
            machine_shape = str(info.get("machine_shape") or "").strip()
            last_exec_raw = info.get("last_execution")
            telemetry = _extract_gpu_telemetry(info)
            accel_label = accel or (variant if variant and variant.upper() != "DEFAULT" else "CPU")
            active.append(
                {
                    "name": str(info.get("name") or name),
                    "accelerator": accel_label,
                    "raw_accelerator": raw_accel,
                    "accelerator_sm": lookup_colab_gpu_sm(accel_label),
                    "variant": variant,
                    "machine_shape": machine_shape,
                    "endpoint": str(info.get("endpoint") or info.get("proxy_url") or ""),
                    "url": str(info.get("url") or ""),
                    "running": _normalize_running_field(info.get("running")),
                    "last_execution": last_exec_raw,
                    "last_execution_ts": _parse_timestamp(last_exec_raw),
                    "created_at": str(info.get("created_at") or info.get("createdAt") or ""),
                    "status": str(info.get("status") or "active"),
                    **telemetry,
                }
            )
    elif isinstance(entries, list):
        for idx, info in enumerate(entries):
            if isinstance(info, dict):
                raw_accel = str(info.get("accelerator") or info.get("gpu") or "").strip()
                accel = "" if raw_accel.upper() == "NONE" else raw_accel
                last_exec_raw = info.get("last_execution")
                telemetry = _extract_gpu_telemetry(info)
                accel_label = accel or "CPU"
                active.append(
                    {
                        "name": str(info.get("name") or f"session-{idx + 1}"),
                        "accelerator": accel_label,
                        "raw_accelerator": raw_accel,
                        "accelerator_sm": lookup_colab_gpu_sm(accel_label),
                        "variant": str(info.get("variant") or ""),
                        "machine_shape": str(info.get("machine_shape") or ""),
                        "endpoint": str(info.get("endpoint") or ""),
                        "url": str(info.get("url") or ""),
                        "running": _normalize_running_field(info.get("running")),
                        "last_execution": last_exec_raw,
                        "last_execution_ts": _parse_timestamp(last_exec_raw),
                        "created_at": str(info.get("created_at") or info.get("createdAt") or ""),
                        "status": str(info.get("status") or "active"),
                        **telemetry,
                    }
                )
    return active


def read_colab_session_raw_state(
    session_name: str,
    *,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Read raw session metadata from ``sessions.json`` without probes or CLI calls.

    Returns a dictionary describing file existence, whether ``session_name`` was
    found, any read/parse error, and the actual ``raw_accelerator`` / ``endpoint``
    fields so callers can fail closed when a GPU session expires or downgrades to
    ``accelerator=NONE``.
    """
    target = str(session_name or "").strip()
    sessions_file, active, exists, err = _read_sessions_file(config_dir)
    base: dict[str, Any] = {
        "source": str(sessions_file),
        "exists": bool(exists),
        "found": False,
        "error": str(err or ""),
        "name": target,
        "accelerator": "",
        "raw_accelerator": "",
        "accelerator_label": "",
        "accelerator_sm": "",
        "endpoint": "",
        "variant": "",
        "status": "",
    }
    if not target or not exists or err:
        return base
    for sess in active:
        if str(sess.get("name") or "").strip() == target:
            raw_accel = str(sess.get("raw_accelerator") or "").strip()
            accel_label = str(sess.get("accelerator") or "").strip()
            return {
                **base,
                "found": True,
                "accelerator": raw_accel or accel_label,
                "raw_accelerator": raw_accel,
                "accelerator_label": accel_label,
                "accelerator_sm": str(sess.get("accelerator_sm") or "").strip(),
                "endpoint": str(sess.get("endpoint") or "").strip(),
                "variant": str(sess.get("variant") or "").strip(),
                "status": str(sess.get("status") or "active").strip(),
            }
    return base


def _read_sessions_file(config_dir: Path | None = None) -> tuple[Path, list[dict[str, Any]], bool, str]:
    base_dir = config_dir if config_dir is not None else COLAB_CONFIG_DIR
    sessions_file = base_dir / "sessions.json"
    if not sessions_file.exists():
        return sessions_file, [], False, ""
    try:
        raw = json.loads(sessions_file.read_text(encoding="utf-8", errors="ignore") or "{}")
    except Exception as exc:
        return sessions_file, [], True, str(exc)
    return sessions_file, _parse_sessions_payload(raw), True, ""


def get_live_colab_sessions(
    *,
    blocking_cli_probe: bool = False,
    on_cli_ready: Callable[[], None] | None = None,
    config_dir: Path | None = None,
    lock_dir: Path | str | None = None,
    backends_config: Path | str | None = None,
    use_live_probes: bool | None = None,
) -> dict[str, Any]:
    """Read authoritative active Colab sessions from ~/.config/colab-cli/sessions.json
    and enrich each session with live idle/occupied status via non-blocking remote_gpu flock,
    cached NVML telemetry (from keepalive/probe), and active local `colab ssh/exec` detection."""
    cli_opts = get_colab_cli_options(blocking=blocking_cli_probe, on_ready=on_cli_ready)
    sessions_file, active, exists, err = _read_sessions_file(config_dir)
    live_probes_enabled = (config_dir is None) if use_live_probes is None else bool(use_live_probes)
    if not exists:
        if live_probes_enabled:
            clear_colab_telemetry()
        return {
            "source": str(sessions_file),
            "installed": cli_opts["available"],
            "active_sessions": [],
            "active_count": 0,
            "occupied_count": 0,
            "idle_count": 0,
            "cli_options": cli_opts,
        }
    if err:
        return {
            "source": str(sessions_file),
            "installed": True,
            "error": err,
            "active_sessions": [],
            "active_count": 0,
            "occupied_count": 0,
            "idle_count": 0,
            "cli_options": cli_opts,
        }
    resolved_lock_dir = default_gpu_lock_dir(lock_dir)
    backend_map = _load_colab_backend_session_map(backends_config)
    active_names = {str(s.get("name") or "").strip() for s in active if s.get("name")}
    local_cli_map: dict[str, dict[str, Any]] = {}
    if live_probes_enabled:
        local_cli_map = _probe_local_colab_cli_processes(active_session_names=active_names)
        with _COLAB_TELEMETRY_LOCK:
            for stale in [k for k in _COLAB_TELEMETRY_CACHE if k not in active_names]:
                _COLAB_TELEMETRY_CACHE.pop(stale, None)

    enriched = [
        _enrich_session_usage(
            s,
            lock_dir=resolved_lock_dir,
            backend_session_map=backend_map,
            cached_telemetry=(
                get_cached_colab_telemetry(
                    str(s.get("name") or ""),
                    endpoint=str(s.get("endpoint") or ""),
                )
                if live_probes_enabled
                else None
            ),
            local_cli_activity=local_cli_map.get(str(s.get("name") or "").strip()) if live_probes_enabled else None,
        )
        for s in active
    ]
    occupied_count = sum(1 for s in enriched if s.get("usage_status") == "occupied")
    idle_count = sum(1 for s in enriched if s.get("usage_status") == "idle")
    return {
        "source": str(sessions_file),
        "installed": True,
        "active_sessions": enriched,
        "active_count": len(enriched),
        "occupied_count": occupied_count,
        "idle_count": idle_count,
        "cli_options": cli_opts,
    }


def probe_colab_sessions_telemetry(
    session_name: str = "",
    *,
    config_dir: Path | None = None,
    lock_dir: Path | str | None = None,
    backends_config: Path | str | None = None,
    on_change: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Immediately probe live NVML/nvidia-smi telemetry on active Colab session(s) via `colab exec`."""
    colab_bin = resolve_colab_bin()
    if not colab_bin:
        return {"ok": False, "error": "未找到 colab CLI"}

    _, active, exists, err = _read_sessions_file(config_dir)
    if err:
        return {"ok": False, "error": err}
    if not exists or not active:
        return {"ok": True, "probed": [], "skipped": [], "errors": {}}

    target_filter = (session_name or "").strip()
    targets = [
        s for s in active if str(s.get("name") or "").strip() and (not target_filter or s.get("name") == target_filter)
    ]
    if target_filter and not targets:
        return {"ok": False, "error": f"未找到活跃 Colab 会话 {target_filter!r}"}

    resolved_lock_dir = default_gpu_lock_dir(lock_dir)
    backend_map = _load_colab_backend_session_map(backends_config)
    probed: list[str] = []
    skipped: list[str] = []
    errors: dict[str, str] = {}

    for sess in targets:
        name = str(sess.get("name") or "").strip()
        if not name:
            continue
        if _is_session_stopping(name):
            skipped.append(name)
            continue
        # Never collide with a running remote_gpu flock or direct kernel job
        lock_holder = _probe_colab_session_lock(name, lock_dir=resolved_lock_dir, backend_session_map=backend_map)
        if lock_holder is not None or str(sess.get("running") or "").strip():
            skipped.append(name)
            continue

        sess_lock = _get_session_lock(name)
        if not sess_lock.acquire(blocking=False):
            skipped.append(name)
            continue

        proc: subprocess.Popen[str] | None = None
        probe_started_mono = time.monotonic()
        try:
            if _is_session_stopping(name):
                skipped.append(name)
                continue
            cur_state = read_colab_session_raw_state(name, config_dir=config_dir)
            if not cur_state.get("found"):
                skipped.append(name)
                continue
            env = build_colab_subprocess_env(config_dir=config_dir)

            def _track_probe_start(p: subprocess.Popen[str]) -> None:
                with _PROBE_PROCS_LOCK:
                    _PROBE_PROCS[name] = p

            def _track_probe_end(p: subprocess.Popen[str]) -> None:
                with _PROBE_PROCS_LOCK:
                    if _PROBE_PROCS.get(name) is p:
                        _PROBE_PROCS.pop(name, None)

            # 1) SSH-first probe via `colab ssh --proxy-mode` to avoid Jupyter WebSocket hangs.
            ssh_res = _run_colab_telemetry_probe_ssh(
                colab_bin,
                name,
                env=env,
                config_dir=config_dir,
                session_state=cur_state,
                timeout_sec=_COLAB_SSH_PROBE_TIMEOUT_SEC,
                on_proc_start=_track_probe_start,
                on_proc_end=_track_probe_end,
                should_cancel=lambda n=name: _is_session_stopping(n),
            )
            if _is_session_stopping(name) or _session_stopped_at(name) >= probe_started_mono:
                skipped.append(name)
                continue
            if ssh_res is not None and ssh_res[0]:
                tel = _parse_colab_telemetry_stdout(ssh_res[1])
                if tel is not None:
                    record_colab_telemetry(name, tel, endpoint=str(sess.get("endpoint") or ""))
                probed.append(name)
                continue
            if ssh_res is not None and ssh_res[4] == 127 and (
                "colab_session_downgraded_to_cpu" in ssh_res[3]
                or "colab_session_missing_or_no_gpu" in ssh_res[3]
            ):
                clear_colab_telemetry(name)
                errors[name] = ssh_res[3]
                continue

            # 2) Fallback to `colab exec` when SSH identity is unavailable or SSH transport failed.
            cmd = [colab_bin]
            if config_dir is not None:
                cmd.extend(["--config", str(Path(config_dir) / "sessions.json")])
            cmd.extend(["exec", "-s", name, "--timeout", "25"])
            for exec_attempt in range(2):
                log_offset = get_colab_log_size(config_dir=config_dir)
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    start_new_session=True,
                    preexec_fn=make_pdeathsig_preexec(os.getpid()),
                )
                _register_own_colab_pid(proc.pid)
                _track_probe_start(proc)
                if _is_session_stopping(name):
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    stdout_txt, stderr_txt = proc.communicate(
                        input=_COLAB_TELEMETRY_PROBE_CODE,
                        timeout=35.0,
                    )
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    _reap_colab_exec_timeout(proc, timeout_sec=1.0)
                    # Preserve cached telemetry on transient timeout — never falsely drop session.
                    errors[name] = "colab exec 探测超时 (35s)"
                    break
                finally:
                    _unregister_own_colab_pid(proc.pid)
                    _track_probe_end(proc)
                    proc = None

                if _is_session_stopping(name) or _session_stopped_at(name) >= probe_started_mono:
                    skipped.append(name)
                    break
                if rc == 0:
                    tel = _parse_colab_telemetry_stdout(stdout_txt or "")
                    if tel is not None:
                        record_colab_telemetry(name, tel, endpoint=str(sess.get("endpoint") or ""))
                    probed.append(name)
                    break
                raw_err = ((stderr_txt or "") + "\n" + (stdout_txt or "")).strip()
                log_tail, _ = read_colab_log_tail(offset=log_offset, config_dir=config_dir)
                classified = classify_colab_error(
                    stdout_txt or "",
                    stderr_txt or "",
                    rc,
                    log_tail=log_tail,
                    has_valid_token=has_valid_colab_token(config_dir=config_dir),
                )
                if classified["kind"] == "auth":
                    COLAB_AUTH_MANAGER.mark_auth_error(classified["summary"])
                    errors[name] = classified["summary"] or f"exit={rc}"
                    break
                if not _is_transient_colab_exec_error(raw_err) and _is_colab_missing_or_unassign_404(raw_err):
                    clear_colab_telemetry(name)
                    base_msg = classified["summary"] or f"exit={rc}"
                    errors[name] = f"运行时已过期或已被释放 (404): {base_msg}"
                    break
                if exec_attempt == 0 and (
                    _is_transient_colab_exec_error(raw_err)
                    or classified["kind"] == "transient_network"
                ):
                    # Transient network/WebSocket drop: brief backoff + 1 retry.
                    time.sleep(_COLAB_EXEC_TRANSIENT_RETRY_DELAY_SEC)
                    if _is_session_stopping(name):
                        skipped.append(name)
                        break
                    continue
                errors[name] = classified["summary"] or f"exit={rc}"
                break
        except Exception as exc:
            errors[name] = str(exc)[:200] or exc.__class__.__name__
        finally:
            if proc is not None:
                _unregister_own_colab_pid(proc.pid)
                with _PROBE_PROCS_LOCK:
                    if _PROBE_PROCS.get(name) is proc:
                        _PROBE_PROCS.pop(name, None)
            sess_lock.release()

    if on_change:
        on_change()
    return {
        "ok": len(errors) == 0 or len(probed) > 0,
        "probed": probed,
        "skipped": skipped,
        "errors": errors,
    }


def stop_colab_session(session_name: str, *, config_dir: Path | None = None) -> dict[str, Any]:
    """Stop a specific active Colab session via `colab stop -s <session_name>`.

    Coordinates with in-flight post-assign probes and keepalive pings so a
    finishing `colab exec` cannot resurrect a stopped session back into
    `sessions.json`, and reconciles stale local entries via `colab sessions`
    when Google Colab returns 404 Not Found for an already-terminated backend.
    """
    name = (session_name or "").strip()
    if not name:
        return {"ok": False, "error": "缺少 Colab 会话名称"}
    colab_bin = resolve_colab_bin()
    if not colab_bin:
        return {"ok": False, "error": "未找到 colab CLI"}

    with _SESSION_OPS_LOCK:
        _STOPPING_SESSIONS.add(name)
        _SESSION_STOPPED_AT[name] = time.monotonic()

    try:
        # Cancel any in-flight `colab exec` / probe for this session before acquiring
        # the per-session lock so we do not wait on a long timeout and so no background
        # subprocess can write the deleted entry back into sessions.json after stop.
        COLAB_POLLER.cancel_probe_for_session(name)
        COLAB_KEEPALIVE.cancel_ping_for_session(name)
        _cancel_telemetry_probe_for_session(name)
        cancel_fleet_jobs_for_colab_session(name)
        clear_colab_telemetry(name)

        env = build_colab_subprocess_env(config_dir=config_dir)

        stop_cmd = [colab_bin]
        sessions_cmd = [colab_bin]
        if config_dir is not None:
            cfg_flag = ["--config", str(Path(config_dir) / "sessions.json")]
            stop_cmd.extend(cfg_flag)
            sessions_cmd.extend(cfg_flag)
        stop_cmd.extend(["stop", "-s", name])
        sessions_cmd.append("sessions")

        with _get_session_lock(name):
            log_offset = get_colab_log_size(config_dir=config_dir)
            proc = subprocess.run(
                stop_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                timeout=60.0,
                check=False,
            )
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode == 0:
                return {
                    "ok": True,
                    "session_name": name,
                    "output": out or f"已停止 Colab 实例 {name}",
                }

            # If Colab reports 404 Not Found on /unassign (e.g. backend was already
            # terminated server-side or evicted before token expiry), `colab stop`
            # exits before removing the local entry. Run `colab sessions` to sync
            # with Google's authoritative assignment list and prune stale entries.
            if _is_colab_missing_or_unassign_404(out):
                try:
                    sync_proc = subprocess.run(
                        sessions_cmd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=30.0,
                        check=False,
                    )
                    if sync_proc.returncode == 0:
                        _, active_after, _, read_err = _read_sessions_file(config_dir)
                        still_present = any(s.get("name") == name for s in active_after)
                        if not read_err and not still_present:
                            return {
                                "ok": True,
                                "session_name": name,
                                "pruned": True,
                                "output": f"Colab 实例 {name} 在远端已释放，已同步清理本地残留状态",
                            }
                except Exception:
                    pass

            log_tail, _ = read_colab_log_tail(offset=log_offset, config_dir=config_dir)
            classified = classify_colab_error(
                proc.stdout or "",
                proc.stderr or "",
                proc.returncode,
                log_tail=log_tail,
                has_valid_token=has_valid_colab_token(config_dir=config_dir),
            )
            if classified["kind"] == "auth":
                COLAB_AUTH_MANAGER.mark_auth_error(classified["summary"])
                err_kind = "auth"
                err_msg = classified["summary"]
            elif classified["kind"] == "transient_network":
                err_kind = "transient_network"
                err_msg = classified["summary"]
            elif _is_transient_colab_exec_error(out):
                err_kind = "transient_network"
                err_msg = _format_colab_cli_error(out, proc.returncode) or classified["summary"]
            else:
                err_kind = classified["kind"]
                err_msg = _format_colab_cli_error(out, proc.returncode) or classified["summary"]
            return {
                "ok": False,
                "session_name": name,
                "error_kind": err_kind,
                "error": err_msg,
            }
    except Exception as exc:
        return {"ok": False, "session_name": name, "error": str(exc)}
    finally:
        with _SESSION_OPS_LOCK:
            _STOPPING_SESSIONS.discard(name)
            _SESSION_STOPPED_AT[name] = time.monotonic()


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


class ColabPollerManager:
    """Rate-limited (>=60s) Colab GPU polling task manager (strictly 1 assign/min)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._probe_proc: subprocess.Popen[str] | None = None
        self._probe_session: str = ""
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",  # idle | running | acquired | cancelled | error
            "error_kind": "",  # "" | auth | capacity | transient_network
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

    def _append_log(
        self,
        msg: str,
        *,
        status: str | None = None,
        error_kind: str | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{_ts()}] {msg}"
        with self._lock:
            if status is not None:
                self._state["status"] = status
            if error_kind is not None:
                self._state["error_kind"] = error_kind
            self._state["last_message"] = msg
            self._state["updated_at"] = now_iso
            logs = self._state["logs"]
            logs.append(line)
            if len(logs) > 25:
                del logs[:-25]
        if on_change:
            on_change()

    def clear_auth_error(self, on_change: Callable[[], None] | None = None) -> None:
        changed = False
        with self._lock:
            if self._state.get("status") == "error" and self._state.get("error_kind") == "auth":
                self._state["status"] = "idle"
                self._state["error_kind"] = ""
                self._state["last_message"] = "Colab 授权已更新，可重新启动 GPU 轮询申请"
                self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                changed = True
        if changed and on_change:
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
            stop_event = threading.Event()
            self._stop_event = stop_event
            now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
            self._state = {
                "status": "running",
                "error_kind": "",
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
                args=(stop_event, opts["colab_bin"], gpu_clean, sess_clean, use_high_mem, safe_interval, on_change),
                name="review-pane-colab-poller",
                daemon=True,
            )
            self._thread = t
            t.start()

        if on_change:
            on_change()
        return {"ok": True, "poller": self.get_state()}

    def cancel_probe_for_session(self, session_name: str) -> None:
        """Terminate any in-flight post-assign probe targeting `session_name`."""
        target = (session_name or "").strip()
        if not target:
            return
        proc_to_kill: subprocess.Popen[str] | None = None
        with self._lock:
            if self._probe_session == target and self._probe_proc is not None:
                proc_to_kill = self._probe_proc
        if proc_to_kill is not None:
            try:
                proc_to_kill.terminate()
            except OSError:
                pass

    def stop(self, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        proc_to_kill: subprocess.Popen[str] | None = None
        probe_to_kill: subprocess.Popen[str] | None = None
        was_running = False
        with self._lock:
            was_running = self._state["status"] == "running"
            self._stop_event.set()
            proc_to_kill = self._proc
            probe_to_kill = self._probe_proc
            if was_running:
                self._state["status"] = "cancelled"
                self._state["next_attempt_at"] = 0.0
                self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                self._state["last_message"] = "已手动停止轮询任务"
                self._state["logs"].append(f"[{_ts()}] 已手动停止轮询任务")
        for p in (proc_to_kill, probe_to_kill):
            if p is not None:
                try:
                    p.terminate()
                    try:
                        p.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        try:
                            p.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                except OSError:
                    pass
        if on_change:
            on_change()
        return {"ok": True, "was_running": was_running, "poller": self.get_state()}

    def _run_loop(
        self,
        stop_event: threading.Event,
        colab_bin: str,
        gpu: str,
        session_name: str,
        high_mem: bool,
        interval_sec: float,
        on_change: Callable[[], None] | None,
    ) -> None:
        cmd = [colab_bin, "new", "-s", session_name, "--gpu", gpu]
        if high_mem:
            cmd.append("--high-mem")

        attempt = 0
        while not stop_event.is_set():
            attempt += 1
            t0 = time.monotonic()
            env = build_colab_subprocess_env()
            # Strictly 1 assign POST per poll tick to avoid burst retries
            env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
            with self._lock:
                if self._stop_event is not stop_event or stop_event.is_set():
                    return
                self._state["attempt"] = attempt
                self._state["next_attempt_at"] = 0.0
            self._append_log(f"第 {attempt} 次尝试：申请 {gpu}（会话 {session_name}）...", on_change=on_change)

            rc = -1
            stdout = ""
            stderr = ""
            log_offset = get_colab_log_size()
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                aborted_early = False
                with self._lock:
                    if self._stop_event is not stop_event or stop_event.is_set():
                        aborted_early = True
                    else:
                        self._proc = proc
                if aborted_early:
                    try:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=2.0)
                    except OSError:
                        pass
                    return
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
                    if proc is not None and self._proc is proc:
                        self._proc = None

            if stop_event.is_set():
                return
            with self._lock:
                if self._stop_event is not stop_event:
                    return

            if rc == 0:
                acquired_at = time.monotonic()
                probe_lines: list[str] = []
                cancelled_by_stop = False
                if not (
                    stop_event.is_set()
                    or _is_session_stopping(session_name)
                    or _session_stopped_at(session_name) >= acquired_at
                ):
                    try:
                        usage_proc = subprocess.Popen(
                            [colab_bin, "usage"],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env=env,
                        )
                        with self._lock:
                            self._probe_proc = usage_proc
                            self._probe_session = session_name
                        if stop_event.is_set() or _is_session_stopping(session_name):
                            try:
                                usage_proc.terminate()
                            except OSError:
                                pass
                        try:
                            usage_out, _ = usage_proc.communicate(timeout=25.0)
                        except subprocess.TimeoutExpired:
                            usage_proc.kill()
                            usage_out, _ = usage_proc.communicate()
                        finally:
                            with self._lock:
                                if self._probe_proc is usage_proc:
                                    self._probe_proc = None
                                    self._probe_session = ""
                        if usage_out and usage_out.strip():
                            probe_lines.append(usage_out.strip())
                    except Exception:
                        pass

                # Serialize the post-assign `colab exec` probe with `stop_colab_session`
                # so the probe cannot write a deleted session back into sessions.json.
                with _get_session_lock(session_name):
                    if (
                        stop_event.is_set()
                        or _is_session_stopping(session_name)
                        or _session_stopped_at(session_name) >= acquired_at
                    ):
                        cancelled_by_stop = True
                    else:
                        try:
                            probe_proc = subprocess.Popen(
                                [colab_bin, "exec", "-s", session_name],
                                stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                env=env,
                                start_new_session=True,
                                preexec_fn=make_pdeathsig_preexec(os.getpid()),
                            )
                            _register_own_colab_pid(probe_proc.pid)
                            with self._lock:
                                self._probe_proc = probe_proc
                                self._probe_session = session_name
                            if stop_event.is_set() or _is_session_stopping(session_name):
                                try:
                                    probe_proc.terminate()
                                except OSError:
                                    pass
                            try:
                                probe_out, _ = probe_proc.communicate(
                                    input="!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n",
                                    timeout=45.0,
                                )
                            except subprocess.TimeoutExpired:
                                _reap_colab_exec_timeout(probe_proc, timeout_sec=1.0)
                                probe_out = ""
                            finally:
                                _unregister_own_colab_pid(probe_proc.pid)
                                with self._lock:
                                    if self._probe_proc is probe_proc:
                                        self._probe_proc = None
                                        self._probe_session = ""
                            if (
                                probe_proc.returncode == 0
                                and probe_out
                                and probe_out.strip()
                                and not _is_session_stopping(session_name)
                            ):
                                probe_lines.append(probe_out.strip())
                        except Exception:
                            pass

                if cancelled_by_stop or _is_session_stopping(session_name) or _session_stopped_at(session_name) >= acquired_at:
                    with self._lock:
                        if self._stop_event is not stop_event or stop_event.is_set():
                            return
                        self._state["next_attempt_at"] = 0.0
                    self._append_log(
                        f"成功申请到 {gpu} 实例（会话 {session_name}），随后已手动停止",
                        status="acquired",
                        on_change=on_change,
                    )
                    return

                with self._lock:
                    if self._stop_event is not stop_event or stop_event.is_set():
                        return
                    self._state["probe_output"] = "\n".join(probe_lines)[:1000]
                    self._state["next_attempt_at"] = 0.0
                self._append_log(
                    f"成功申请到 {gpu} 实例（会话 {session_name}）！",
                    status="acquired",
                    error_kind="",
                    on_change=on_change,
                )
                return

            log_tail, _ = read_colab_log_tail(offset=log_offset)
            classified = classify_colab_error(
                stdout,
                stderr,
                rc,
                log_tail=log_tail,
                has_valid_token=has_valid_colab_token(),
            )
            if classified["kind"] == "auth":
                with self._lock:
                    if self._stop_event is not stop_event or stop_event.is_set():
                        return
                    self._state["next_attempt_at"] = 0.0
                COLAB_AUTH_MANAGER.mark_auth_error(classified["summary"], on_change=on_change)
                self._append_log(
                    f"鉴权失败（已停止轮询）：{classified['summary']}",
                    status="error",
                    error_kind="auth",
                    on_change=on_change,
                )
                return

            summary = classified["summary"] or f"exit={rc}"
            elapsed = time.monotonic() - t0
            sleep_s = max(0.0, interval_sec - elapsed)
            err_kind = "transient_network" if classified["kind"] == "transient_network" else "capacity"
            with self._lock:
                if self._stop_event is not stop_event or stop_event.is_set():
                    return
                self._state["next_attempt_at"] = time.time() + sleep_s
                self._state["error_kind"] = err_kind
            if err_kind == "transient_network":
                self._append_log(
                    f"第 {attempt} 次遇到临时网络/SSL 错误（未中断授权）：{summary}（{int(round(sleep_s))}s 后重试）",
                    on_change=on_change,
                )
            else:
                self._append_log(
                    f"第 {attempt} 次未分配到：{summary}（{int(round(sleep_s))}s 后重试）",
                    on_change=on_change,
                )

            if sleep_s > 0 and stop_event.wait(timeout=sleep_s):
                return


COLAB_POLLER = ColabPollerManager()


class ColabKeepaliveManager:
    """Automatic lightweight Colab session keepalive manager (default 240s, min 60s)."""

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        lock_dir: Path | str | None = None,
        backends_config: Path | str | None = None,
        tick_sec: float = _KEEPALIVE_TICK_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ping_proc: subprocess.Popen[str] | None = None
        self._ping_session: str = ""
        self._config_dir = config_dir
        self._lock_dir = lock_dir
        self._backends_config = backends_config
        self._tick_sec = max(0.05, float(tick_sec))
        self._on_change: Callable[[], None] | None = None
        self._retry_after: dict[str, float] = {}
        self._transient_failures: dict[str, int] = {}
        self._state: dict[str, Any] = {
            "enabled": False,
            "interval_sec": int(_KEEPALIVE_DEFAULT_INTERVAL_SECONDS),
            "updated_at": "",
            "next_check_at": 0.0,
            "sessions": {},
            "total_pings": 0,
            "last_message": "",
            "logs": [],
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            snap = {
                "enabled": bool(self._state["enabled"]),
                "interval_sec": int(self._state["interval_sec"]),
                "updated_at": str(self._state["updated_at"]),
                "next_check_at": float(self._state["next_check_at"]),
                "sessions": {k: dict(v) for k, v in self._state["sessions"].items()},
                "total_pings": int(self._state["total_pings"]),
                "last_message": str(self._state["last_message"]),
                "logs": list(self._state["logs"]),
            }
            if snap["enabled"] and snap["next_check_at"] > 0:
                snap["next_in_sec"] = max(0, int(round(snap["next_check_at"] - time.time())))
            else:
                snap["next_in_sec"] = 0
            return snap

    def _append_log_locked(self, msg: str) -> None:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{_ts()}] {msg}"
        self._state["last_message"] = msg
        self._state["updated_at"] = now_iso
        logs = self._state["logs"]
        logs.append(line)
        if len(logs) > _KEEPALIVE_MAX_LOGS:
            del logs[:-_KEEPALIVE_MAX_LOGS]

    def start(
        self,
        interval_sec: float = _KEEPALIVE_DEFAULT_INTERVAL_SECONDS,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        try:
            raw_val = _KEEPALIVE_DEFAULT_INTERVAL_SECONDS if interval_sec is None else float(interval_sec)
        except (TypeError, ValueError):
            return {"ok": False, "error": f"无效的保活间隔: {interval_sec!r}"}
        safe_interval = max(_KEEPALIVE_MIN_INTERVAL_SECONDS, raw_val)

        notify_cb: Callable[[], None] | None = None
        with self._lock:
            if on_change is not None:
                self._on_change = on_change
            notify_cb = self._on_change
            prev_interval = int(self._state["interval_sec"])
            self._state["interval_sec"] = int(safe_interval)

            already_running = (
                bool(self._state["enabled"])
                and self._thread is not None
                and self._thread.is_alive()
            )
            if already_running:
                if prev_interval != int(safe_interval):
                    self._append_log_locked(f"更新自动保活间隔为 {int(safe_interval)}s")
            else:
                stop_event = threading.Event()
                self._stop_event = stop_event
                self._state["enabled"] = True
                self._state["next_check_at"] = time.time()
                self._append_log_locked(f"已开启自动保活（间隔 {int(safe_interval)}s）")
                t = threading.Thread(
                    target=self._run_loop,
                    args=(stop_event,),
                    name="review-pane-colab-keepalive",
                    daemon=True,
                )
                self._thread = t
                t.start()

        if notify_cb:
            notify_cb()
        return {"ok": True, "keepalive": self.get_state()}

    def cancel_ping_for_session(self, session_name: str) -> None:
        """Terminate any in-flight keepalive `colab exec` targeting `session_name`."""
        target = (session_name or "").strip()
        if not target:
            return
        proc_to_kill: subprocess.Popen[str] | None = None
        with self._lock:
            if self._ping_session == target and self._ping_proc is not None:
                proc_to_kill = self._ping_proc
        if proc_to_kill is not None:
            try:
                proc_to_kill.terminate()
            except OSError:
                pass

    def stop(self, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        was_enabled = False
        notify_cb: Callable[[], None] | None = None
        proc_to_kill: subprocess.Popen[str] | None = None
        with self._lock:
            if on_change is not None:
                self._on_change = on_change
            notify_cb = self._on_change
            was_enabled = bool(self._state["enabled"])
            self._stop_event.set()
            proc_to_kill = self._ping_proc
            self._state["enabled"] = False
            self._state["next_check_at"] = 0.0
            if was_enabled:
                self._append_log_locked("已暂停自动保活")
        if proc_to_kill is not None:
            try:
                proc_to_kill.terminate()
            except OSError:
                pass
        if was_enabled and notify_cb:
            notify_cb()
        return {"ok": True, "was_enabled": was_enabled, "keepalive": self.get_state()}

    def tick_once(
        self,
        *,
        now: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run a single keepalive inspection/ping pass over active Colab sessions."""
        _, active_sessions, _, err = _read_sessions_file(self._config_dir)
        now_ts = time.time() if now is None else float(now)

        with self._lock:
            interval_sec = float(self._state["interval_sec"] or _KEEPALIVE_DEFAULT_INTERVAL_SECONDS)
            notify_cb = self._on_change

        if err:
            with self._lock:
                self._append_log_locked(f"读取 sessions.json 失败：{err[:180]}")
            if notify_cb:
                notify_cb()
            return self.get_state()

        if not active_sessions:
            changed = False
            with self._lock:
                if self._state["sessions"]:
                    self._state["sessions"].clear()
                    self._retry_after.clear()
                    self._transient_failures.clear()
                    self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                    changed = True
            if changed and notify_cb:
                notify_cb()
            return self.get_state()

        active_names = {s["name"] for s in active_sessions if s.get("name")}
        changed = False
        threshold = interval_sec * 0.8
        probe_lock_dir: Path | None = None
        backend_map: dict[str, str] = {}
        if self._lock_dir is not None:
            probe_lock_dir = default_gpu_lock_dir(self._lock_dir)
            backend_map = _load_colab_backend_session_map(self._backends_config)
        elif self._config_dir is None:
            probe_lock_dir = default_gpu_lock_dir()
            backend_map = _load_colab_backend_session_map(self._backends_config)

        for sess in active_sessions:
            if stop_event is not None and stop_event.is_set():
                break
            name = str(sess.get("name") or "").strip()
            if not name:
                continue
            enriched_sess = (
                _enrich_session_usage(sess, lock_dir=probe_lock_dir, backend_session_map=backend_map)
                if probe_lock_dir is not None
                else sess
            )

            with self._lock:
                prev = dict(self._state["sessions"].get(name) or {})
                retry_after = float(self._retry_after.get(name, 0.0))

            prev_status = str(prev.get("last_status") or "")
            prev_ping_at = float(prev.get("last_ping_at") or 0.0)
            prev_ping_iso = str(prev.get("last_ping_iso") or "")
            prev_ping_count = int(prev.get("ping_count") or 0)

            cur_endpoint = str(sess.get("endpoint") or "").strip()
            cur_raw_accel = str(sess.get("raw_accelerator") or "").strip()
            prev_endpoint = str(prev.get("endpoint") or "").strip()
            endpoint_changed = bool(prev) and (prev_endpoint != cur_endpoint) and bool(prev_endpoint or cur_endpoint)
            if endpoint_changed:
                clear_colab_telemetry(name)
                prev_status = ""
                prev_ping_at = 0.0
                prev_ping_iso = ""
                prev_ping_count = 0
                retry_after = 0.0
                with self._lock:
                    self._retry_after.pop(name, None)
                    self._transient_failures.pop(name, None)
                    self._append_log_locked(
                        f"检测到实例变更：{name}（{prev_endpoint} -> {cur_endpoint}, accelerator={cur_raw_accel or 'NONE'}），已重置保活与 GPU 遥测缓存"
                    )
                    changed = True

            # 1. Never interrupt a session with an active remote_gpu flock or kernel-running job.
            # Note: SSH/background GPU workloads detected via cached telemetry or local `colab ssh`
            # are intentionally NOT skipped so we keep both kernel liveness and NVML telemetry fresh!
            has_direct_exec_lock = bool(enriched_sess.get("running")) or (enriched_sess.get("lock_holder") is not None)
            if has_direct_exec_lock:
                with self._lock:
                    self._state["sessions"][name] = {
                        "last_ping_at": prev_ping_at,
                        "last_ping_iso": prev_ping_iso,
                        "last_checked_at": now_ts,
                        "last_status": "skipped_busy",
                        "last_error": "",
                        "ping_count": prev_ping_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                    }
                    self._retry_after.pop(name, None)
                    if prev_status != "skipped_busy":
                        self._append_log_locked(f"跳过保活（运行中）：{name}")
                        changed = True
                continue

            # 2. Skip redundant pings when recently executed or recently pinged
            last_exec_ts = float(sess.get("last_execution_ts") or 0.0)
            most_recent = max(last_exec_ts, prev_ping_at)
            if most_recent > 0 and (now_ts - most_recent) < threshold:
                with self._lock:
                    self._state["sessions"][name] = {
                        "last_ping_at": prev_ping_at,
                        "last_ping_iso": prev_ping_iso,
                        "last_checked_at": now_ts,
                        "last_status": "skipped_recent",
                        "last_error": "",
                        "ping_count": prev_ping_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                    }
                    if prev_status != "skipped_recent":
                        self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                        changed = True
                continue

            # 3. Respect error backoff when running in the background loop
            if retry_after > 0 and now_ts < retry_after:
                continue

            # 4. Perform lightweight keepalive ping (CPU-only print, never touches GPU or colab stop)
            if _is_session_stopping(name):
                continue

            colab_bin = resolve_colab_bin()
            if not colab_bin:
                err_msg = "未找到 colab CLI"
                with self._lock:
                    self._state["sessions"][name] = {
                        "last_ping_at": prev_ping_at,
                        "last_ping_iso": prev_ping_iso,
                        "last_checked_at": now_ts,
                        "last_status": "error",
                        "last_error": err_msg,
                        "ping_count": prev_ping_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                    }
                    self._retry_after[name] = now_ts + min(interval_sec, 60.0)
                    self._append_log_locked(f"保活失败：{name} — {err_msg}")
                    changed = True
                continue

            sess_lock = _get_session_lock(name)
            if not sess_lock.acquire(blocking=False):
                # Another operation (stop or post-assign probe) holds this session; skip this tick.
                continue

            def _record_keepalive_success(
                out_txt: str,
                *,
                via_ssh: bool = False,
            ) -> None:
                nonlocal changed
                ping_ts = time.time() if now is None else now_ts
                ping_iso = datetime.fromtimestamp(ping_ts).astimezone().isoformat(timespec="seconds")
                new_count = prev_ping_count + 1
                parsed_tel = _parse_colab_telemetry_stdout(out_txt)
                if parsed_tel is not None:
                    record_colab_telemetry(
                        name,
                        parsed_tel,
                        probed_at=ping_ts,
                        ttl_sec=max(2.0 * interval_sec, _COLAB_TELEMETRY_DEFAULT_TTL_SEC),
                        endpoint=str(sess.get("endpoint") or ""),
                    )
                with self._lock:
                    self._state["sessions"][name] = {
                        "last_ping_at": ping_ts,
                        "last_ping_iso": ping_iso,
                        "last_checked_at": ping_ts,
                        "last_status": "ok",
                        "last_error": "",
                        "ping_count": new_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                        "transport": "ssh" if via_ssh else "exec",
                    }
                    self._retry_after.pop(name, None)
                    self._transient_failures.pop(name, None)
                    self._state["total_pings"] = int(self._state["total_pings"]) + 1
                    tel_note = ""
                    if parsed_tel is not None:
                        u = parsed_tel.get("gpu_utilization")
                        m = parsed_tel.get("gpu_memory_used_mib")
                        if isinstance(m, int) and m > 0:
                            tel_note = f" · {m / 1024.0:.1f}GB" + (f"/{u}%" if isinstance(u, int) else "")
                    via_note = " via SSH" if via_ssh else ""
                    self._append_log_locked(f"保活成功：{name}（第 {new_count} 次{via_note}{tel_note}）")
                    changed = True

            def _record_keepalive_transient_error(err_msg: str) -> None:
                nonlocal changed
                with self._lock:
                    fails = int(self._transient_failures.get(name, 0)) + 1
                    self._transient_failures[name] = fails
                    backoff_sec = min(
                        min(interval_sec, 60.0),
                        _COLAB_KEEPALIVE_TRANSIENT_BASE_BACKOFF_SEC * (2 ** min(fails - 1, 2)),
                    )
                    self._state["sessions"][name] = {
                        "last_ping_at": prev_ping_at,
                        "last_ping_iso": prev_ping_iso,
                        "last_checked_at": now_ts,
                        "last_status": "error",
                        "last_error": err_msg,
                        "ping_count": prev_ping_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                    }
                    self._retry_after[name] = now_ts + backoff_sec
                    self._append_log_locked(f"保活临时断连：{name} — {err_msg}（{int(backoff_sec)}s 后重试）")
                    changed = True

            def _track_ping_start(p: subprocess.Popen[str]) -> None:
                with self._lock:
                    self._ping_proc = p
                    self._ping_session = name

            def _track_ping_end(p: subprocess.Popen[str]) -> None:
                with self._lock:
                    if self._ping_proc is p:
                        self._ping_proc = None
                        self._ping_session = ""

            env = build_colab_subprocess_env(config_dir=self._config_dir)
            log_offset = get_colab_log_size(config_dir=self._config_dir)
            ping_started_mono = time.monotonic()
            try:
                if _is_session_stopping(name):
                    continue
                _, live_now, _, _ = _read_sessions_file(self._config_dir)
                if not any(s.get("name") == name for s in live_now):
                    continue

                # 4a) SSH-first keepalive/telemetry ping via `colab ssh --proxy-mode`.
                cur_state = read_colab_session_raw_state(name, config_dir=self._config_dir)
                ssh_res = _run_colab_telemetry_probe_ssh(
                    colab_bin,
                    name,
                    env=env,
                    config_dir=self._config_dir,
                    session_state=cur_state,
                    timeout_sec=_COLAB_SSH_PROBE_TIMEOUT_SEC,
                    on_proc_start=_track_ping_start,
                    on_proc_end=_track_ping_end,
                    should_cancel=lambda n=name, ev=stop_event: _is_session_stopping(n) or (ev is not None and ev.is_set()),
                )
                if _is_session_stopping(name) or _session_stopped_at(name) >= ping_started_mono:
                    continue
                if ssh_res is not None and ssh_res[0]:
                    _record_keepalive_success(ssh_res[1], via_ssh=True)
                    continue
                if ssh_res is not None and ssh_res[4] == 127 and (
                    "colab_session_downgraded_to_cpu" in ssh_res[3]
                    or "colab_session_missing_or_no_gpu" in ssh_res[3]
                ):
                    clear_colab_telemetry(name)
                    with self._lock:
                        self._state["sessions"][name] = {
                            "last_ping_at": prev_ping_at,
                            "last_ping_iso": prev_ping_iso,
                            "last_checked_at": now_ts,
                            "last_status": "expired",
                            "last_error": ssh_res[3],
                            "ping_count": prev_ping_count,
                            "endpoint": cur_endpoint,
                            "raw_accelerator": cur_raw_accel,
                        }
                        self._retry_after[name] = now_ts + max(interval_sec, 300.0)
                        self._transient_failures.pop(name, None)
                        self._append_log_locked(f"保活检测到实例降级/过期：{name} — {ssh_res[3]}")
                        changed = True
                    continue

                # 4b) Fallback to `colab exec` when SSH identity is unavailable or SSH transport failed.
                proc = subprocess.Popen(
                    [colab_bin, "exec", "-s", name, "--timeout", "30"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    start_new_session=True,
                    preexec_fn=make_pdeathsig_preexec(os.getpid()),
                )
                _register_own_colab_pid(proc.pid)
                _track_ping_start(proc)
                if _is_session_stopping(name) or (stop_event is not None and stop_event.is_set()):
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    stdout_txt, stderr_txt = proc.communicate(
                        input=_COLAB_TELEMETRY_PROBE_CODE,
                        timeout=45.0,
                    )
                except subprocess.TimeoutExpired:
                    _reap_colab_exec_timeout(proc, timeout_sec=1.0)
                    raise
                finally:
                    _unregister_own_colab_pid(proc.pid)
                    _track_ping_end(proc)

                if proc.returncode == 0 and not (_is_session_stopping(name) or _session_stopped_at(name) >= ping_started_mono):
                    _record_keepalive_success(stdout_txt or "", via_ssh=False)
                elif _is_session_stopping(name) or _session_stopped_at(name) >= ping_started_mono:
                    # Cancelled cleanly because the user stopped this session.
                    continue
                else:
                    raw_err = ((stderr_txt or "") + "\n" + (stdout_txt or "")).strip()
                    log_tail, _ = read_colab_log_tail(offset=log_offset, config_dir=self._config_dir)
                    classified = classify_colab_error(
                        stdout_txt or "",
                        stderr_txt or "",
                        proc.returncode,
                        log_tail=log_tail,
                        has_valid_token=has_valid_colab_token(config_dir=self._config_dir),
                    )
                    err_msg = classified["summary"] or _format_colab_cli_error(
                        raw_err,
                        proc.returncode,
                    )
                    if classified["kind"] == "auth":
                        COLAB_AUTH_MANAGER.mark_auth_error(err_msg)
                    if classified["kind"] != "auth" and _is_transient_colab_exec_error(raw_err):
                        _record_keepalive_transient_error(err_msg)
                    elif classified["kind"] != "auth" and _is_colab_missing_or_unassign_404(raw_err):
                        clear_colab_telemetry(name)
                        exp_msg = f"运行时已过期或已被释放 (404): {err_msg}"
                        with self._lock:
                            self._state["sessions"][name] = {
                                "last_ping_at": prev_ping_at,
                                "last_ping_iso": prev_ping_iso,
                                "last_checked_at": now_ts,
                                "last_status": "expired",
                                "last_error": exp_msg,
                                "ping_count": prev_ping_count,
                                "endpoint": cur_endpoint,
                                "raw_accelerator": cur_raw_accel,
                            }
                            self._retry_after[name] = now_ts + max(interval_sec, 300.0)
                            self._transient_failures.pop(name, None)
                            self._append_log_locked(f"保活检测到实例已过期：{name} — {exp_msg}")
                            changed = True
                    elif classified["kind"] == "transient_network":
                        _record_keepalive_transient_error(err_msg)
                    else:
                        with self._lock:
                            self._state["sessions"][name] = {
                                "last_ping_at": prev_ping_at,
                                "last_ping_iso": prev_ping_iso,
                                "last_checked_at": now_ts,
                                "last_status": "error",
                                "last_error": err_msg,
                                "ping_count": prev_ping_count,
                                "endpoint": cur_endpoint,
                                "raw_accelerator": cur_raw_accel,
                            }
                            self._retry_after[name] = now_ts + min(interval_sec, 60.0)
                            self._append_log_locked(f"保活失败：{name} — {err_msg}")
                            changed = True
            except subprocess.TimeoutExpired:
                _record_keepalive_transient_error("colab exec 超时 (45s)")
            except Exception as exc:
                err_msg = str(exc)[:200] or exc.__class__.__name__
                with self._lock:
                    self._state["sessions"][name] = {
                        "last_ping_at": prev_ping_at,
                        "last_ping_iso": prev_ping_iso,
                        "last_checked_at": now_ts,
                        "last_status": "error",
                        "last_error": err_msg,
                        "ping_count": prev_ping_count,
                        "endpoint": cur_endpoint,
                        "raw_accelerator": cur_raw_accel,
                    }
                    self._retry_after[name] = now_ts + min(interval_sec, 60.0)
                    self._append_log_locked(f"保活失败：{name} — {err_msg}")
                    changed = True
            finally:
                sess_lock.release()

        # Prune telemetry for sessions that are no longer active
        with self._lock:
            stale_names = [k for k in self._state["sessions"] if k not in active_names]
            for stale in stale_names:
                del self._state["sessions"][stale]
                self._retry_after.pop(stale, None)
                self._transient_failures.pop(stale, None)
                changed = True
            if stale_names:
                self._state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")

        if changed and notify_cb:
            notify_cb()
        return self.get_state()

    def _run_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                self.tick_once(stop_event=stop_event)
            except Exception as exc:
                with self._lock:
                    self._append_log_locked(f"保活循环异常：{str(exc)[:200]}")
            if stop_event.is_set():
                return
            with self._lock:
                if self._state["enabled"] and self._stop_event is stop_event:
                    self._state["next_check_at"] = time.time() + self._tick_sec
            if stop_event.wait(timeout=self._tick_sec):
                return


COLAB_KEEPALIVE = ColabKeepaliveManager()
