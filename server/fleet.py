from __future__ import annotations

import base64
import collections
import dataclasses
import errno
import fcntl
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
import random
import selectors
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from server.colab_auth import build_colab_subprocess_env
from server.colab_info import (
    _get_session_lock,
    _is_session_stopping,
    _probe_flock_lock,
    _register_own_colab_pid,
    _safe_lock_name,
    _session_stopped_at,
    _unregister_own_colab_pid,
    default_gpu_lock_dir,
    lookup_colab_gpu_sm,
    read_colab_session_raw_state,
    register_fleet_cancel_hook,
    resolve_colab_bin,
)
from server.fleet_ssh import (
    DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
    SyncProcTracker,
    TrackedProc,
    _ALREADY_STARTED_MARKER,
    _PGID_MARKER_PREFIX,
    build_colab_ssh_options,
    build_colab_ssh_target,
    build_remote_pgid_launcher,
    build_ssh_base_argv,
    call_with_supported_kwargs,
    check_ssh_master,
    close_ssh_master,
    communicate_with_cancel,
    evaluate_colab_gpu_session_guard,
    evaluate_colab_post_connect_guard,
    make_pdeathsig_preexec,
    parse_pgid_marker,
    probe_remote_ssh_gpu_holders,
    reap_remote_pgid,
    resolve_colab_ssh_identity,
    safe_job_id,
    sync_worktree_ssh,
    terminate_session_group,
    warm_ssh_master,
)
from server.local_gpu import (
    LOCAL_GPU_MANAGER,
    LocalGPUManager,
    _make_linux_pdeathsig_preexec,
    _pid_is_alive_non_zombie,
    _terminate_process_group,
    detect_build_command_in_lease,
    format_build_outside_lease_error,
)
from server.state import ReviewStateStore


VALID_POOLS = ("cpu_build", "gpu_exec")
VALID_TRANSPORTS = ("local", "ssh", "colab")
VALID_COLAB_TRANSPORTS = ("auto", "ssh", "exec")
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "timeout", "aborted"})
ACTIVE_STATUSES = frozenset({"queued", "running", "orphaned_reaping"})
MAX_WAIT_SEC = 30.0
DEFAULT_LOG_LIMIT = 65_536
MAX_LOG_LIMIT = 1_048_576
DEFAULT_TIMEOUT_SEC = 900.0
DEFAULT_COLAB_QUEUE_TIMEOUT_SEC = 900.0
_COLAB_SSH_WARM_TIMEOUT_SEC = 25.0
_COLAB_MAX_TRANSIENT_RETRIES = 2
_COLAB_MAX_READ_TIMEOUT_RETRIES = 1
_COLAB_READ_TIMEOUT_BACKOFF_SEC = 1.0
_COLAB_RETRY_WALL_BUDGET_SEC = 25.0
_COLAB_READ_TIMEOUT_STARTUP_TIMEOUT_SEC = 15.0
_COLAB_RETRY_BACKOFF_MIN_SEC = 0.25
_COLAB_RETRY_BACKOFF_MAX_SEC = 0.75
_COLAB_ERROR_TAIL_BYTES = 8192
_COLAB_START_MARKER = "__RP_START__"
_COLAB_ALREADY_STARTED_MARKER = "__RP_ALREADY_STARTED__"
_COLAB_REMOTE_TIMEOUT_MARKER = "__RP_REMOTE_TIMEOUT__="
DEFAULT_SSH_STATUS_TTL_SEC = 15.0
DEFAULT_REMOTE_GPU_PROBE_TTL_SEC = 12.0
DEFAULT_WATCHDOG_INTERVAL_SEC = 1.0
DEFAULT_SYNC_TIMEOUT_SEC = 120.0
DEFAULT_COLAB_CHUNK_BYTES = 48_000
_COLAB_EXIT_MARKER = "__RP_EXIT__="
_COLAB_READ_TIMEOUT_SUBSTRINGS = (
    "read timed out",
    "readtimeout",
)
_COLAB_TRANSIENT_ERROR_SUBSTRINGS = (
    "connection was lost",
    "read timed out",
    "readtimeout",
    "connection reset by peer",
    "connection closed",
    "websocketconnectionclosed",
    "connection aborted",
    "remote end closed connection",
    "broken pipe",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "temporarily unavailable",
)
_DEFAULT_SYNC_EXCLUDES = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "build",
    "*.pyc",
)


class FleetValidationError(ValueError):
    """Raised on invalid /fleet/* request payloads or safety violations."""

    def __init__(self, message: str, *, status_code: int = 400, reason: str = "invalid_request") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


@dataclasses.dataclass
class FleetNodeConfig:
    node_id: str
    enabled: bool = True
    transport: str = "local"
    ssh_target: str = ""
    ssh_identity: str = ""
    colab_session: str = ""
    colab_transport: str = "auto"
    repo_root: str = ""
    worktree_root: str = ""
    python_bin: str = ""
    cuda_home: str = ""
    cuda_arch: str = ""
    gpu_index: int | None = None
    gpu_indices: list[int] = dataclasses.field(default_factory=list)
    numa_node: int | None = None
    compile_cpu_count: int | None = None
    cpu_build_limit: int = 2
    gpu_mode: str = "held"
    gpu_lease_cmd: list[str] = dataclasses.field(default_factory=list)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    forbid_flags: list[str] = dataclasses.field(default_factory=list)
    forbid_gpus: list[int] = dataclasses.field(default_factory=list)
    notes: str = ""

    def configured_gpu_indices(self) -> list[int]:
        if self.gpu_indices:
            return list(self.gpu_indices)
        if self.gpu_index is not None:
            return [int(self.gpu_index)]
        return []

    def eligible_gpu_indices(self) -> list[int]:
        return [g for g in self.configured_gpu_indices() if g not in self.forbid_gpus]

    def gpu_exec_limit(self) -> int:
        if self.transport == "local" and self.gpu_indices:
            return len(self.eligible_gpu_indices())
        return 1


def resolve_fleet_config_path(explicit: Path | str | None = None) -> Path | None:
    """Discover fleet hosts config in the approved lookup order.

    1. explicit argument (if provided)
    2. $REVIEW_PANE_FLEET_CONFIG
    3. $BRIDGEMOE_CROSS_HW_CONFIG
    4. ~/.config/bridgemoe/cross_hw_hosts.json
    5. ~/.config/review-pane/fleet_hosts.json
    """
    candidates: list[Path] = []
    if explicit is not None and str(explicit).strip():
        candidates.append(Path(explicit).expanduser())
    for env_key in ("REVIEW_PANE_FLEET_CONFIG", "BRIDGEMOE_CROSS_HW_CONFIG"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            candidates.append(Path(raw).expanduser())
    home = Path.home()
    candidates.append(home / ".config" / "bridgemoe" / "cross_hw_hosts.json")
    candidates.append(home / ".config" / "review-pane" / "fleet_hosts.json")

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_int_opt(raw: Any) -> int | None:
    if raw is None or raw == "" or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _elapsed_from_iso(iso_ts: Any, now_wall: float) -> float:
    raw = str(iso_ts or "").strip()
    if not raw:
        return 0.0
    try:
        norm = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round(max(0.0, float(now_wall) - dt.timestamp()), 2)
    except Exception:
        return 0.0


def _remote_gpu_probe_sig(probe: dict[str, Any] | None) -> tuple[Any, ...]:
    if not isinstance(probe, dict):
        return ()
    holders = probe.get("holders") if isinstance(probe.get("holders"), dict) else {}
    leases = probe.get("leases") if isinstance(probe.get("leases"), dict) else {}
    pending = probe.get("pending_reholds") if isinstance(probe.get("pending_reholds"), dict) else {}
    return (
        bool(probe.get("ok", False)),
        probe.get("exists"),
        str(probe.get("error") or ""),
        tuple(
            sorted(
                (str(k), v.get("gpu_index"), v.get("pid"), v.get("mib"), v.get("started_at"), v.get("label"))
                for k, v in holders.items()
                if isinstance(v, dict)
            )
        ),
        tuple(
            sorted(
                (str(k), v.get("gpu_index"), v.get("owner_pid"), v.get("label"), v.get("acquired_at"), v.get("workload_class"))
                for k, v in leases.items()
                if isinstance(v, dict)
            )
        ),
        tuple(
            sorted(
                (str(k), v.get("gpu_index"), v.get("owner_pid"), v.get("label"), v.get("started_at"))
                for k, v in pending.items()
                if isinstance(v, dict)
            )
        ),
    )


def _parse_node_config(node_id: str, raw: dict[str, Any]) -> FleetNodeConfig | None:
    if not isinstance(raw, dict):
        return None
    transport = str(raw.get("transport") or "local").strip().lower()
    if transport not in VALID_TRANSPORTS:
        return None
    enabled = bool(raw.get("enabled", True))
    lease_raw = raw.get("gpu_lease_cmd")
    gpu_lease_cmd = (
        [str(x) for x in lease_raw if x is not None]
        if isinstance(lease_raw, list)
        else []
    )
    raw_gpu_mode = str(raw.get("gpu_mode") or "").strip().lower()
    if raw_gpu_mode in ("held", "dedicated"):
        gpu_mode = raw_gpu_mode
    else:
        gpu_mode = "held" if gpu_lease_cmd else "dedicated"

    raw_colab_transport = str(raw.get("colab_transport") or "auto").strip().lower()
    colab_transport = raw_colab_transport if raw_colab_transport in VALID_COLAB_TRANSPORTS else "auto"

    raw_limit = _parse_int_opt(raw.get("cpu_build_limit"))
    if raw_limit is not None and raw_limit >= 1:
        cpu_build_limit = raw_limit
    elif transport == "colab" and colab_transport == "exec":
        cpu_build_limit = 1
    else:
        cpu_build_limit = 2

    raw_env = raw.get("env")
    env_map: dict[str, str] = {}
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            ks = str(k).strip()
            if ks and v is not None:
                env_map[ks] = str(v)

    forbid_flags_raw = raw.get("forbid_flags")
    forbid_flags = (
        [str(x).strip() for x in forbid_flags_raw if str(x).strip()]
        if isinstance(forbid_flags_raw, list)
        else []
    )
    if gpu_mode == "held" and "--allow-idle" not in forbid_flags:
        forbid_flags.append("--allow-idle")
    gpu_indices_raw = raw.get("gpu_indices")
    gpu_indices: list[int] = []
    if isinstance(gpu_indices_raw, list):
        for x in gpu_indices_raw:
            iv = _parse_int_opt(x)
            if iv is not None and iv >= 0 and iv not in gpu_indices:
                gpu_indices.append(iv)

    forbid_gpus_raw = raw.get("forbid_gpus")
    forbid_gpus: list[int] = []
    if isinstance(forbid_gpus_raw, list):
        for x in forbid_gpus_raw:
            iv = _parse_int_opt(x)
            if iv is not None and iv >= 0:
                forbid_gpus.append(iv)

    return FleetNodeConfig(
        node_id=str(node_id).strip(),
        enabled=enabled,
        transport=transport,
        ssh_target=str(raw.get("ssh_target") or "").strip(),
        ssh_identity=str(raw.get("ssh_identity") or "").strip(),
        colab_session=str(raw.get("colab_session") or node_id).strip(),
        colab_transport=colab_transport,
        repo_root=str(raw.get("repo_root") or "").strip(),
        worktree_root=str(raw.get("worktree_root") or "").strip(),
        python_bin=str(raw.get("python_bin") or "").strip(),
        cuda_home=str(raw.get("cuda_home") or "").strip(),
        cuda_arch=str(raw.get("cuda_arch") or "").strip(),
        gpu_index=_parse_int_opt(raw.get("gpu_index")),
        gpu_indices=gpu_indices,
        numa_node=_parse_int_opt(raw.get("numa_node")),
        compile_cpu_count=_parse_int_opt(raw.get("compile_cpu_count")),
        cpu_build_limit=cpu_build_limit,
        gpu_mode=gpu_mode,
        gpu_lease_cmd=gpu_lease_cmd,
        env=env_map,
        forbid_flags=forbid_flags,
        forbid_gpus=forbid_gpus,
        notes=str(raw.get("notes") or "").strip(),
    )


def _stat_config_signature(path: Path | None) -> tuple[str, int, int, int, int, int] | None:
    if path is None:
        return None
    try:
        resolved = str(path.resolve())
        st = path.stat()
    except OSError:
        return None
    return (
        resolved,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
        int(st.st_size),
    )


def _load_fleet_config_strict(
    explicit: Path | str | None = None,
) -> tuple[str, tuple[str, int, int, int, int, int] | None, dict[str, FleetNodeConfig]]:
    """Load and validate fleet config atomically per open fd; raises on invalid content."""
    cfg_path = resolve_fleet_config_path(explicit)
    if cfg_path is None:
        return "", None, {}
    resolved = str(cfg_path.resolve())
    with cfg_path.open("rb") as fh:
        st = os.fstat(fh.fileno())
        raw_bytes = fh.read()
    sig = (
        resolved,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
        int(st.st_size),
    )
    raw_text = raw_bytes.decode("utf-8")
    payload = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("fleet config root must be a JSON object")
    if "hosts" in payload:
        hosts_raw = payload["hosts"]
        if not isinstance(hosts_raw, dict):
            raise ValueError("fleet config 'hosts' must be a JSON object")
    elif "nodes" in payload:
        hosts_raw = payload["nodes"]
        if not isinstance(hosts_raw, dict):
            raise ValueError("fleet config 'nodes' must be a JSON object")
    else:
        hosts_raw = {}
    nodes: dict[str, FleetNodeConfig] = {}
    for nid, entry in hosts_raw.items():
        clean_id = str(nid).strip()
        if not clean_id:
            continue
        parsed = _parse_node_config(clean_id, entry)
        if parsed is not None:
            nodes[clean_id] = parsed
    return str(cfg_path), sig, nodes


def load_fleet_config(explicit: Path | str | None = None) -> tuple[str, dict[str, FleetNodeConfig]]:
    """Load fleet node registry. Returns ('', {}) gracefully when absent."""
    cfg_path = resolve_fleet_config_path(explicit)
    if cfg_path is None:
        return "", {}
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore") or "{}")
    except Exception:
        return str(cfg_path), {}
    if not isinstance(payload, dict):
        return str(cfg_path), {}
    hosts_raw = payload.get("hosts")
    if hosts_raw is None:
        hosts_raw = payload.get("nodes")
    if not isinstance(hosts_raw, dict):
        return str(cfg_path), {}
    nodes: dict[str, FleetNodeConfig] = {}
    for nid, entry in hosts_raw.items():
        clean_id = str(nid).strip()
        if not clean_id:
            continue
        parsed = _parse_node_config(clean_id, entry)
        if parsed is not None:
            nodes[clean_id] = parsed
    return str(cfg_path), nodes


def _expand_template(template: str, ctx: dict[str, str]) -> str:
    out = template
    for key, val in ctx.items():
        token = "{" + key + "}"
        if token in out:
            out = out.replace(token, val)
    return out


def _is_gpu_disallowed_on_cfg(cfg: FleetNodeConfig, gpu: int) -> bool:
    """Return True if physical GPU index is forbidden or outside allowed pool for cfg."""
    if gpu in cfg.forbid_gpus:
        return True
    if cfg.gpu_mode == "held":
        allowed = cfg.configured_gpu_indices()
        return (not allowed) or (gpu not in allowed)
    if cfg.transport == "local" and cfg.gpu_indices:
        return gpu not in cfg.gpu_indices
    return False


def _check_forbidden_flags(tokens: list[str], forbid_flags: list[str]) -> str | None:
    if not forbid_flags:
        return None
    lowered_forbid = [(flag, flag.lower()) for flag in forbid_flags]
    for tok in tokens:
        tok_name = tok.split("=", 1)[0].lower()
        for flag, flag_l in lowered_forbid:
            if tok_name == flag_l:
                return flag
            # Also catch argparse-style prefix abbreviations (e.g. --a, --al, --allow-i for --allow-idle)
            if (
                flag_l.startswith("--")
                and tok_name.startswith("--")
                and (
                    (flag_l == "--allow-idle" and len(tok_name) >= 3)
                    or len(tok_name) >= 6
                )
                and flag_l.startswith(tok_name)
            ):
                return flag
    return None


def _extract_gpu_indices_from_cmd(cmd: list[str]) -> list[int]:
    found: list[int] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok == "--gpu" and i + 1 < len(cmd):
            iv = _parse_int_opt(cmd[i + 1])
            if iv is not None:
                found.append(iv)
            i += 2
            continue
        if tok.startswith("--gpu="):
            iv = _parse_int_opt(tok.split("=", 1)[1])
            if iv is not None:
                found.append(iv)
        elif tok.startswith("CUDA_VISIBLE_DEVICES="):
            raw_val = tok.split("=", 1)[1]
            for part in raw_val.split(","):
                p = part.strip()
                if p.isdigit():
                    found.append(int(p))
        i += 1
    return found


def _extract_gpu_indices_from_env(env: dict[str, str]) -> list[int]:
    raw = str(env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not raw:
        return []
    out: list[int] = []
    for part in raw.split(","):
        p = part.strip()
        if p.isdigit():
            out.append(int(p))
    return out


def _is_transient_colab_transport_error(output_text: str) -> bool:
    lowered = (output_text or "").lower()
    if not lowered:
        return False
    return any(pat in lowered for pat in _COLAB_TRANSIENT_ERROR_SUBSTRINGS)


def _is_colab_read_timeout_error(output_text: str) -> bool:
    lowered = (output_text or "").lower()
    if not lowered:
        return False
    return any(pat in lowered for pat in _COLAB_READ_TIMEOUT_SUBSTRINGS)


def _compute_colab_remote_timeout(timeout_sec: float) -> float:
    """Return a remote monotonic self-timeout strictly shorter than local timeout_sec.

    Reserves at least 2.0s (up to 8.0s, scaling at 20%) for ``t > 4.0`` so short
    timeouts like ``10.0s`` give the remote watchdog enough headroom (``8.0s``)
    to terminate the PGID cleanly before the local deadline fires.
    """
    t = float(timeout_sec)
    if t <= 0.0:
        return 0.0
    if t > 4.0:
        headroom = max(2.0, min(8.0, t * 0.2))
        return max(1.0, t - headroom)
    if t > 1.0:
        return max(0.5, t - min(1.0, t * 0.25))
    return t * 0.5


def _compute_colab_remote_kill_grace(timeout_sec: float, remote_timeout: float) -> float:
    """Return SIGTERM->SIGKILL grace (2.0s when headroom allows, scaled down for small timeouts)."""
    headroom = max(0.0, float(timeout_sec) - float(remote_timeout))
    if headroom >= 3.0:
        return 2.0
    return max(0.05, min(2.0, headroom * 0.5))


def _build_colab_exec_python(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    job_id: str = "",
    timeout_sec: float | None = None,
    kill_grace_sec: float | None = None,
) -> str:
    payload = json.dumps(
        {
            "cmd": [str(x) for x in cmd],
            "cwd": cwd or None,
            "env": dict(env or {}),
        },
        ensure_ascii=False,
    )
    remote_timeout_val: float | None = None
    grace_val = 2.0
    if timeout_sec is not None:
        raw_t = float(timeout_sec)
        if math.isfinite(raw_t) and raw_t > 0.0:
            remote_timeout_val = _compute_colab_remote_timeout(raw_t)
            if kill_grace_sec is not None and math.isfinite(float(kill_grace_sec)) and float(kill_grace_sec) > 0.0:
                grace_val = float(kill_grace_sec)
            else:
                grace_val = _compute_colab_remote_kill_grace(raw_t, remote_timeout_val)
    elif kill_grace_sec is not None and math.isfinite(float(kill_grace_sec)) and float(kill_grace_sec) > 0.0:
        grace_val = float(kill_grace_sec)

    guard_block = ""
    pgid_file_setup_block = "    _rp_pgid_name = None\n    _rp_pgid_dfd = -1\n    _rp_pgid_owned = False\n"
    if job_id:
        safe_id = safe_job_id(job_id)
        pgid_file_setup_block = (
            "    _rp_pgid_name = None\n"
            "    _rp_pgid_dfd = -1\n"
            "    _rp_pgid_owned = False\n"
            "    try:\n"
            "        _rp_uid = os.getuid()\n"
            "        _rp_dir_flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)\n"
            "        _rp_dfd = os.open(os.path.expanduser('~'), _rp_dir_flags)\n"
            "        _rp_dir_ok = True\n"
            "        for _rp_part in ('.cache', 'review-pane', 'jobs'):\n"
            "            try:\n"
            "                os.mkdir(_rp_part, 0o700, dir_fd=_rp_dfd)\n"
            "            except FileExistsError:\n"
            "                pass\n"
            "            try:\n"
            "                _rp_ndfd = os.open(_rp_part, _rp_dir_flags, dir_fd=_rp_dfd)\n"
            "            except OSError:\n"
            "                os.close(_rp_dfd)\n"
            "                _rp_dfd = -1\n"
            "                _rp_dir_ok = False\n"
            "                break\n"
            "            os.close(_rp_dfd)\n"
            "            _rp_dfd = _rp_ndfd\n"
            "            _rp_dst = os.fstat(_rp_dfd)\n"
            "            if not stat.S_ISDIR(_rp_dst.st_mode) or _rp_dst.st_uid != _rp_uid:\n"
            "                os.close(_rp_dfd)\n"
            "                _rp_dfd = -1\n"
            "                _rp_dir_ok = False\n"
            "                break\n"
            "            if _rp_part == 'jobs' and (_rp_dst.st_mode & 0o077) != 0:\n"
            "                os.fchmod(_rp_dfd, 0o700)\n"
            "        if _rp_dir_ok and _rp_dfd >= 0:\n"
            "            _rp_pgid_dfd = _rp_dfd\n"
            f"            _rp_pgid_name = {safe_id + '.pgid'!r}\n"
            "    except OSError:\n"
            "        if _rp_pgid_dfd >= 0:\n"
            "            try:\n"
            "                os.close(_rp_pgid_dfd)\n"
            "            except OSError:\n"
            "                pass\n"
            "        _rp_pgid_dfd = -1\n"
            "        _rp_pgid_name = None\n"
        )
        guard_block = (
            "    _rp_guard_dir = os.path.join(os.path.expanduser('~'), '.cache', 'review-pane', 'exec-guards')\n"
            "    os.makedirs(os.path.dirname(_rp_guard_dir), exist_ok=True)\n"
            "    try:\n"
            "        os.mkdir(_rp_guard_dir, 0o700)\n"
            "    except FileExistsError:\n"
            "        pass\n"
            "    _rp_st = os.lstat(_rp_guard_dir)\n"
            "    if stat.S_ISLNK(_rp_st.st_mode) or not stat.S_ISDIR(_rp_st.st_mode):\n"
            "        sys.stderr.write('fleet colab exec error: guard path is not a regular directory\\n')\n"
            "        sys.stderr.flush()\n"
            "        raise SystemExit(1)\n"
            "    if _rp_st.st_uid != os.getuid():\n"
            "        sys.stderr.write('fleet colab exec error: guard directory owned by another user\\n')\n"
            "        sys.stderr.flush()\n"
            "        raise SystemExit(1)\n"
            "    if (_rp_st.st_mode & 0o077) != 0:\n"
            "        os.chmod(_rp_guard_dir, 0o700)\n"
            "    _rp_now = time.time()\n"
            "    try:\n"
            "        for _fn in os.listdir(_rp_guard_dir):\n"
            "            if not _fn.endswith('.started'):\n"
            "                continue\n"
            "            _fp = os.path.join(_rp_guard_dir, _fn)\n"
            "            try:\n"
            "                _fst = os.lstat(_fp)\n"
            "                if stat.S_ISREG(_fst.st_mode) and (_rp_now - _fst.st_mtime) > 86400:\n"
            "                    os.unlink(_fp)\n"
            "            except OSError:\n"
            "                pass\n"
            "    except OSError:\n"
            "        pass\n"
            f"    _rp_guard = os.path.join(_rp_guard_dir, {safe_id + '.started'!r})\n"
            "    try:\n"
            "        _rp_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0)\n"
            "        _gfd = os.open(_rp_guard, _rp_flags, 0o600)\n"
            "        os.close(_gfd)\n"
            "    except FileExistsError:\n"
            f"        print('{_COLAB_ALREADY_STARTED_MARKER}', flush=True)\n"
            "        raise SystemExit(1)\n"
            "    except OSError as _rp_exc:\n"
            "        sys.stderr.write(f'fleet colab exec error: guard create failed: {_rp_exc}\\n')\n"
            "        sys.stderr.flush()\n"
            "        raise SystemExit(1)\n"
        )
    return (
        "def _rp_main():\n"
        "    import codecs, json, os, selectors, signal, stat, subprocess, sys, time\n"
        + guard_block
        + pgid_file_setup_block
        + f"    _cfg = json.loads({payload!r})\n"
        f"    _remote_timeout = {remote_timeout_val!r}\n"
        f"    _kill_grace = {grace_val!r}\n"
        "    _env = dict(os.environ)\n"
        "    _env.update(_cfg.get('env') or {})\n"
        "    _cwd = _cfg.get('cwd') or None\n"
        "    _p = None\n"
        "    _got_sig = [None]\n"
        "    _prev_sigterm = None\n"
        "    _sigterm_installed = False\n"
        "    _timed_out = False\n"
        "    _timeout_elapsed = 0.0\n"
        "    _sig_rc = None\n"
        "    _p_rc = None\n"
        "    _last_nl = True\n"
        "    def _pgid_live(_pgid):\n"
        "        if _pgid is None or _pgid <= 1:\n"
        "            return False\n"
        "        try:\n"
        "            os.killpg(_pgid, 0)\n"
        "        except OSError:\n"
        "            return False\n"
        "        if not os.path.isdir('/proc'):\n"
        "            return True\n"
        "        try:\n"
        "            for _ent in os.listdir('/proc'):\n"
        "                if not _ent.isdigit():\n"
        "                    continue\n"
        "                try:\n"
        "                    with open(f'/proc/{_ent}/stat', 'r', encoding='utf-8', errors='ignore') as _sf:\n"
        "                        _line = _sf.read()\n"
        "                    _rp_idx = _line.rfind(')')\n"
        "                    if _rp_idx < 0:\n"
        "                        continue\n"
        "                    _fields = _line[_rp_idx + 2:].split()\n"
        "                    if len(_fields) >= 3 and int(_fields[2]) == _pgid and _fields[0] != 'Z':\n"
        "                        return True\n"
        "                except (OSError, ValueError):\n"
        "                    continue\n"
        "            return False\n"
        "        except OSError:\n"
        "            return True\n"
        "    def _reap_leader():\n"
        "        if _p is not None and _p.poll() is None:\n"
        "            try:\n"
        "                _p.wait(timeout=0.05)\n"
        "            except Exception:\n"
        "                pass\n"
        "    def _kill_pg(_pgid, _grace):\n"
        "        if _pgid is None or _pgid <= 1:\n"
        "            _reap_leader()\n"
        "            return\n"
        "        try:\n"
        "            if _pgid == os.getpgrp():\n"
        "                _reap_leader()\n"
        "                return\n"
        "        except OSError:\n"
        "            _reap_leader()\n"
        "            return\n"
        "        try:\n"
        "            os.killpg(_pgid, signal.SIGTERM)\n"
        "        except OSError:\n"
        "            pass\n"
        "        _g = max(0.05, float(_grace))\n"
        "        _end = time.monotonic() + _g\n"
        "        while time.monotonic() < _end:\n"
        "            if _p is not None:\n"
        "                _p.poll()\n"
        "            if not _pgid_live(_pgid):\n"
        "                _reap_leader()\n"
        "                return\n"
        "            time.sleep(min(0.05, max(0.01, _end - time.monotonic())))\n"
        "        try:\n"
        "            os.killpg(_pgid, signal.SIGKILL)\n"
        "        except OSError:\n"
        "            pass\n"
        "        _k_wait = min(0.5, max(0.05, _g * 0.6))\n"
        "        _k_end = time.monotonic() + _k_wait\n"
        "        while time.monotonic() < _k_end:\n"
        "            if _p is not None:\n"
        "                _p.poll()\n"
        "            if not _pgid_live(_pgid):\n"
        "                _reap_leader()\n"
        "                return\n"
        "            time.sleep(min(0.02, max(0.005, _k_end - time.monotonic())))\n"
        "        _reap_leader()\n"
        "    def _on_sigterm(_signum, _frame):\n"
        "        _got_sig[0] = _signum\n"
        "    try:\n"
        "        _prev_sigterm = signal.getsignal(signal.SIGTERM)\n"
        "        signal.signal(signal.SIGTERM, _on_sigterm)\n"
        "        _sigterm_installed = True\n"
        "    except (ValueError, OSError):\n"
        "        _sigterm_installed = False\n"
        f"    print('{_COLAB_START_MARKER}', flush=True)\n"
        "    _t0 = time.monotonic()\n"
        "    _deadline = (_t0 + _remote_timeout) if _remote_timeout is not None else None\n"
        "    _sel = None\n"
        "    _rc = 127\n"
        "    try:\n"
        "        try:\n"
        "            _p = subprocess.Popen(\n"
        "                _cfg['cmd'],\n"
        "                cwd=_cwd,\n"
        "                env=_env,\n"
        "                stdin=subprocess.DEVNULL,\n"
        "                stdout=subprocess.PIPE,\n"
        "                stderr=subprocess.STDOUT,\n"
        "                start_new_session=True,\n"
        "            )\n"
        "            if _rp_pgid_name and _rp_pgid_dfd >= 0:\n"
        "                try:\n"
        "                    _rp_pflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0)\n"
        "                    try:\n"
        "                        _pfd = os.open(_rp_pgid_name, _rp_pflags, 0o600, dir_fd=_rp_pgid_dfd)\n"
        "                    except FileExistsError:\n"
        "                        _rp_fst = os.stat(_rp_pgid_name, dir_fd=_rp_pgid_dfd, follow_symlinks=False)\n"
        "                        if stat.S_ISLNK(_rp_fst.st_mode) or not stat.S_ISREG(_rp_fst.st_mode) or _rp_fst.st_uid != os.getuid():\n"
        "                            _pfd = -1\n"
        "                        else:\n"
        "                            _pfd = os.open(_rp_pgid_name, os.O_TRUNC | os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0), dir_fd=_rp_pgid_dfd)\n"
        "                            _rp_ofd = os.fstat(_pfd)\n"
        "                            if not stat.S_ISREG(_rp_ofd.st_mode) or _rp_ofd.st_uid != os.getuid():\n"
        "                                os.close(_pfd)\n"
        "                                _pfd = -1\n"
        "                    if _pfd >= 0:\n"
        "                        try:\n"
        "                            os.write(_pfd, f'{_p.pid}\\n'.encode('ascii'))\n"
        "                            _rp_pgid_owned = True\n"
        "                        finally:\n"
        "                            os.close(_pfd)\n"
        "                except OSError:\n"
        "                    pass\n"
        f"            print('{_PGID_MARKER_PREFIX}' + str(_p.pid), flush=True)\n"
        "        except Exception as _exc:\n"
        "            sys.stderr.write(f'fleet colab exec error: {_exc}\\n')\n"
        "            sys.stderr.flush()\n"
        "            _rc = 127\n"
        f"            print('{_COLAB_EXIT_MARKER}' + str(_rc), flush=True)\n"
        "            return\n"
        "        _dec = codecs.getincrementaldecoder('utf-8')(errors='replace')\n"
        "        _sel = selectors.DefaultSelector()\n"
        "        _fd = _p.stdout.fileno()\n"
        "        os.set_blocking(_fd, False)\n"
        "        _sel.register(_fd, selectors.EVENT_READ)\n"
        "        _stdout_open = True\n"
        "        _post_exit_deadline = None\n"
        "        while True:\n"
        "            if _got_sig[0] is not None:\n"
        "                _sig_rc = 128 + int(_got_sig[0])\n"
        "                _kill_pg(_p.pid, _kill_grace)\n"
        "                break\n"
        "            _now_m = time.monotonic()\n"
        "            if _deadline is not None and _now_m >= _deadline:\n"
        "                _timed_out = True\n"
        "                _timeout_elapsed = max(0.0, _now_m - _t0)\n"
        "                _kill_pg(_p.pid, _kill_grace)\n"
        "                break\n"
        "            if _p_rc is None:\n"
        "                _p_rc = _p.poll()\n"
        "                if _p_rc is not None:\n"
        "                    _post_exit_deadline = time.monotonic() + 0.5\n"
        "            if not _stdout_open and _p_rc is not None:\n"
        "                break\n"
        "            if _p_rc is not None and _post_exit_deadline is not None and time.monotonic() >= _post_exit_deadline:\n"
        "                if _stdout_open:\n"
        "                    _kill_pg(_p.pid, min(_kill_grace, 0.5))\n"
        "                break\n"
        "            _wait = 0.05\n"
        "            if _deadline is not None:\n"
        "                _wait = min(_wait, max(0.005, _deadline - time.monotonic()))\n"
        "            if _post_exit_deadline is not None:\n"
        "                _wait = min(_wait, max(0.005, _post_exit_deadline - time.monotonic()))\n"
        "            if _stdout_open:\n"
        "                _evs = _sel.select(timeout=_wait)\n"
        "                for _key, _mask in _evs:\n"
        "                    try:\n"
        "                        _chunk = os.read(_fd, 65536)\n"
        "                    except BlockingIOError:\n"
        "                        continue\n"
        "                    except OSError:\n"
        "                        _chunk = b''\n"
        "                    if not _chunk:\n"
        "                        _tail = _dec.decode(b'', final=True)\n"
        "                        if _tail:\n"
        "                            sys.stdout.write(_tail)\n"
        "                            sys.stdout.flush()\n"
        "                            _last_nl = _tail.endswith('\\n')\n"
        "                        try:\n"
        "                            _sel.unregister(_fd)\n"
        "                        except KeyError:\n"
        "                            pass\n"
        "                        _stdout_open = False\n"
        "                    else:\n"
        "                        _txt = _dec.decode(_chunk, final=False)\n"
        "                        if _txt:\n"
        "                            sys.stdout.write(_txt)\n"
        "                            sys.stdout.flush()\n"
        "                            _last_nl = _txt.endswith('\\n')\n"
        "            else:\n"
        "                time.sleep(_wait)\n"
        "        if _timed_out:\n"
        "            _rc = 124\n"
        "        elif _sig_rc is not None:\n"
        "            _rc = _sig_rc\n"
        "        elif _p_rc is not None:\n"
        "            _rc = int(_p_rc)\n"
        "        else:\n"
        "            _rc = int(_p.wait(timeout=1.0))\n"
        "    except KeyboardInterrupt:\n"
        "        _sig_rc = 130\n"
        "        if _p is not None:\n"
        "            _kill_pg(_p.pid, _kill_grace)\n"
        "        _rc = 130\n"
        "    except Exception as _exc:\n"
        "        if _p is not None and _p.poll() is None:\n"
        "            _kill_pg(_p.pid, _kill_grace)\n"
        "        sys.stderr.write(f'fleet colab exec error: {_exc}\\n')\n"
        "        sys.stderr.flush()\n"
        "        _rc = 127\n"
        "    finally:\n"
        "        if _sel is not None:\n"
        "            try:\n"
        "                _sel.close()\n"
        "            except Exception:\n"
        "                pass\n"
        "        if _p is not None:\n"
        "            if _p.poll() is None and (_timed_out or _sig_rc is not None):\n"
        "                try:\n"
        "                    _p.wait(timeout=0.05)\n"
        "                except Exception:\n"
        "                    pass\n"
        "            if _p.stdout is not None:\n"
        "                try:\n"
        "                    _p.stdout.close()\n"
        "                except OSError:\n"
        "                    pass\n"
        "        if _sigterm_installed:\n"
        "            try:\n"
        "                signal.signal(signal.SIGTERM, _prev_sigterm)\n"
        "            except (ValueError, OSError):\n"
        "                pass\n"
        "        if _rp_pgid_dfd >= 0:\n"
        "            if _rp_pgid_name and _rp_pgid_owned:\n"
        "                try:\n"
        "                    _rp_ust = os.stat(_rp_pgid_name, dir_fd=_rp_pgid_dfd, follow_symlinks=False)\n"
        "                    if not stat.S_ISLNK(_rp_ust.st_mode) and stat.S_ISREG(_rp_ust.st_mode) and _rp_ust.st_uid == os.getuid():\n"
        "                        os.unlink(_rp_pgid_name, dir_fd=_rp_pgid_dfd)\n"
        "                except OSError:\n"
        "                    pass\n"
        "            try:\n"
        "                os.close(_rp_pgid_dfd)\n"
        "            except OSError:\n"
        "                pass\n"
        "    if not _last_nl:\n"
        "        sys.stdout.write('\\n')\n"
        "        sys.stdout.flush()\n"
        "    if _timed_out:\n"
        f"        print('{_COLAB_REMOTE_TIMEOUT_MARKER}' + f'{{_timeout_elapsed:.2f}}', flush=True)\n"
        f"    print('{_COLAB_EXIT_MARKER}' + str(_rc), flush=True)\n"
        "try:\n"
        "    _rp_main()\n"
        "finally:\n"
        "    del _rp_main\n"
    )


def _archive_worktree_bytes(
    local_worktree: str,
    *,
    excludes: tuple[str, ...] = _DEFAULT_SYNC_EXCLUDES,
) -> tuple[bytes, str]:
    wt = Path(local_worktree).expanduser().resolve()
    if not wt.is_dir():
        raise ValueError(f"local worktree does not exist: {local_worktree}")

    def _should_exclude(rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        for pat in excludes:
            if pat.startswith("*."):
                suffix = pat[1:]
                if parts[-1].endswith(suffix):
                    return True
            elif pat in parts:
                return True
        return False

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for root, dirs, files in os.walk(wt):
            rel_root = Path(root).relative_to(wt).as_posix()
            dirs[:] = sorted(
                d for d in dirs if not _should_exclude(f"{rel_root}/{d}" if rel_root != "." else d)
            )
            for fname in sorted(files):
                rel = f"{rel_root}/{fname}" if rel_root != "." else fname
                if _should_exclude(rel):
                    continue
                full = Path(root) / fname
                try:
                    tf.add(str(full), arcname=rel, recursive=False)
                except OSError:
                    continue
    data = buf.getvalue()
    sha256 = hashlib.sha256(data).hexdigest()
    return data, sha256


@dataclasses.dataclass
class _FleetJobRecord:
    id: str
    node: str
    pool: str
    status: str
    label: str
    cmd: list[str]
    cwd: str
    env: dict[str, str]
    worktree: str
    conversation_id: str
    gpu_index: int | None
    owner_pid: int | None
    timeout_sec: float
    colab_session: str
    log_path: str
    created_at: float
    created_mono: float = dataclasses.field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    local_pid: int | None = None
    remote_pgid: int | None = None
    lease_id: str = ""
    error: str = ""
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    updated_cond: threading.Condition = dataclasses.field(default_factory=threading.Condition)
    log_write_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    proc: subprocess.Popen[Any] | None = None
    proc_entry: TrackedProc | None = None
    cancel_reason: str = ""
    reaped: bool = False
    remote_reaped: bool = False
    remote_reap_attempted: bool = False
    remote_reap_attempted_pgid: int | None = None
    remote_reap_got_no_pgid: bool = False
    remote_reap_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    queue_timeout_sec: float | None = None
    waiting_for_lock: bool = False
    lock_wait_started_at: float | None = None
    exec_started_at: float | None = None
    effective_transport: str = ""
    ssh_target: str = ""
    ssh_extra_options: tuple[str, ...] = ()
    ssh_env: dict[str, str] | None = None
    auto_gpu: bool = False
    auto_gpu_candidates: tuple[int, ...] = ()
    queue_seq: int = 0

    def to_summary_dict(self, *, now: float | None = None, queue_pos: int = 0) -> dict[str, Any]:
        ts = time.time() if now is None else now
        ref_start = self.started_at if self.started_at is not None else self.created_at
        if self.finished_at is not None:
            elapsed = max(0.0, self.finished_at - ref_start)
        else:
            elapsed = max(0.0, ts - ref_start)
        return {
            "id": self.id,
            "node": self.node,
            "pool": self.pool,
            "status": self.status,
            "label": self.label,
            "queue_pos": queue_pos,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(elapsed, 2),
            "exit_code": self.exit_code,
            "gpu_index": self.gpu_index,
            "owner_pid": self.owner_pid,
            "local_pid": self.local_pid,
            "remote_pgid": self.remote_pgid,
            "lease_id": self.lease_id or None,
            "colab_session": self.colab_session or None,
            "worktree": self.worktree,
            "conversation_id": self.conversation_id,
            "error": self.error,
        }


class _NodeRuntime:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.cpu_running: list[str] = []
        self.cpu_queue: collections.deque[str] = collections.deque()
        self.gpu_running_by_idx: dict[int, str] = {}
        self.gpu_queue: collections.deque[str] = collections.deque()
        self.gpu_queue_seq: int = 0


class _ColabFlockGuard:
    """Cross-process fcntl.flock + .meta.json lease under default_gpu_lock_dir()."""

    def __init__(self, lock_dir: Path, session_name: str, meta: dict[str, Any]) -> None:
        self.lock_dir = lock_dir
        self.session_name = session_name
        self.meta = dict(meta)
        safe = _safe_lock_name(session_name)
        self.lock_path = lock_dir / f"{safe}.lock"
        self.meta_path = lock_dir / f"{safe}.meta.json"
        self._fd: int | None = None

    def acquire_wait(
        self,
        *,
        cancel_event: threading.Event,
        deadline: float | None = None,
        poll_sec: float = 0.1,
    ) -> bool:
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            while not cancel_event.is_set():
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                        raise
                    if deadline is not None and time.monotonic() >= deadline:
                        os.close(fd)
                        return False
                    cancel_event.wait(timeout=poll_sec)
                    continue
                self._fd = fd
                self._write_meta()
                return True
            os.close(fd)
            return False
        except Exception:
            if self._fd is None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

    def _write_meta(self) -> None:
        now = time.time()
        payload = {
            **self.meta,
            "backend": self.session_name,
            "session": self.session_name,
            "pid": os.getpid(),
            "started_at": now,
            "started_at_iso": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
        }
        tmp = self.meta_path.with_name(f".{self.meta_path.name}.{os.getpid()}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.replace(str(tmp), str(self.meta_path))

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            self.meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self._fd)
        except OSError:
            pass
        self._fd = None


class _CompositeCancelEvent:
    """Read-only combined cancel signal over a per-session event and a caller event."""

    def __init__(self, primary: threading.Event, secondary: threading.Event | None) -> None:
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return self._primary.is_set() or (self._secondary is not None and self._secondary.is_set())

    def set(self) -> None:
        self._primary.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._secondary is None:
            return self._primary.wait(timeout=timeout)
        if timeout is None:
            while not self.is_set():
                self._primary.wait(timeout=0.05)
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if self.is_set():
                return True
            rem = deadline - time.monotonic()
            if rem <= 0:
                return self.is_set()
            self._primary.wait(timeout=min(0.05, rem))


class FleetManager:
    """Zero-dependency Multi-Node Fleet Daemon inside review-pane's threaded sidecar."""

    def __init__(
        self,
        *,
        config_path: Path | str | None = None,
        store: ReviewStateStore | None = None,
        gpu_manager: LocalGPUManager | None = None,
        data_dir: Path | str | None = None,
        colab_config_dir: Path | str | None = None,
        colab_lock_dir: Path | str | None = None,
        ssh_control_dir: Path | str | None = None,
        watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
        ssh_status_ttl_sec: float = DEFAULT_SSH_STATUS_TTL_SEC,
        remote_gpu_ttl_sec: float = DEFAULT_REMOTE_GPU_PROBE_TTL_SEC,
        reap_grace_sec: float = 2.0,
        remote_reaper: Callable[..., dict[str, Any]] | None = None,
        remote_gpu_prober: Callable[..., dict[str, Any]] | None = None,
        ssh_master_checker: Callable[..., str] | None = None,
        ssh_master_warmer: Callable[..., bool] | None = None,
        ssh_syncer: Callable[..., dict[str, Any]] | None = None,
        colab_bin_resolver: Callable[[], str | None] | None = None,
        colab_env_builder: Callable[..., dict[str, str]] | None = None,
        on_change: Callable[[], None] | None = None,
        register_colab_hook: bool = True,
    ) -> None:
        self._explicit_config_path = config_path
        self._store = store
        self._gpu_manager = gpu_manager
        self._explicit_data_dir = Path(data_dir).expanduser() if data_dir is not None else None
        self._colab_config_dir = Path(colab_config_dir).expanduser() if colab_config_dir is not None else None
        self._colab_lock_dir = Path(colab_lock_dir).expanduser() if colab_lock_dir is not None else None
        self._ssh_control_dir = Path(ssh_control_dir).expanduser() if ssh_control_dir is not None else None
        self._watchdog_interval_sec = max(0.05, float(watchdog_interval_sec))
        self._ssh_status_ttl_sec = max(1.0, float(ssh_status_ttl_sec))
        self._remote_gpu_ttl_sec = max(1.0, float(remote_gpu_ttl_sec))
        self._reap_grace_sec = max(0.1, float(reap_grace_sec))
        self._remote_reaper = remote_reaper or reap_remote_pgid
        self._remote_gpu_prober = remote_gpu_prober or probe_remote_ssh_gpu_holders
        self._ssh_master_checker = ssh_master_checker or check_ssh_master
        self._ssh_master_warmer = ssh_master_warmer or warm_ssh_master
        self._ssh_syncer = ssh_syncer or sync_worktree_ssh
        self._colab_bin_resolver = colab_bin_resolver or resolve_colab_bin
        self._colab_env_builder = colab_env_builder or build_colab_subprocess_env
        self._on_change = on_change
        self._register_colab_hook = register_colab_hook

        self._lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._config_path = ""
        self._config_sig: tuple[str, int, int, int, int, int] | None = None
        self._last_failed_sig: tuple[str, int, int, int, int, int] | None = None
        self._nodes: dict[str, FleetNodeConfig] = {}
        self._node_runtimes: dict[str, _NodeRuntime] = {}
        self._jobs: dict[str, _FleetJobRecord] = {}
        self._colab_kernel_locks: dict[str, threading.Lock] = {}
        self._colab_procs: dict[str, dict[str, TrackedProc]] = {}
        self._colab_sync_cancels: dict[str, set[threading.Event]] = {}
        self._observed_colab_gpus: dict[str, str] = {}
        self._ssh_warm_locks: dict[str, threading.Lock] = {}
        self._ssh_status_cache: dict[str, tuple[float, str]] = {}
        self._ssh_probe_inflight: set[str] = set()
        self._remote_gpu_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._remote_gpu_inflight: set[str] = set()
        self._seq = 0
        self._started = False
        self._stop_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

        self._do_reload(strict=False, force=True, notify=False)

    def _effective_gpu_manager(self) -> LocalGPUManager:
        return self._gpu_manager if self._gpu_manager is not None else LOCAL_GPU_MANAGER

    def _effective_colab_lock_dir(self) -> Path:
        return default_gpu_lock_dir(self._colab_lock_dir)

    def _read_colab_session_state(self, session_name: str) -> dict[str, Any]:
        sname = str(session_name).strip()
        state = read_colab_session_raw_state(sname, config_dir=self._colab_config_dir)
        raw_accel = str(state.get("raw_accelerator") or "").strip()
        if (
            state.get("found")
            and raw_accel
            and raw_accel.upper() not in ("NONE", "CPU")
            and not _is_session_stopping(sname)
        ):
            with self._lock:
                self._observed_colab_gpus[sname] = raw_accel
        return state

    def _get_observed_colab_gpu(self, session_name: str) -> str:
        with self._lock:
            return self._observed_colab_gpus.get(str(session_name).strip(), "")

    def _check_colab_ssh_gpu_guard(
        self,
        session_name: str,
        *,
        expected_cuda_arch: str = "",
    ) -> tuple[bool, str, str, dict[str, Any]]:
        state = self._read_colab_session_state(session_name)
        obs_gpu = self._get_observed_colab_gpu(session_name)
        ok, reason, err = evaluate_colab_gpu_session_guard(
            session_name,
            expected_cuda_arch=expected_cuda_arch,
            session_state=state,
            observed_gpu_accelerator=obs_gpu,
        )
        return ok, reason, err, state

    def _log_dir(self) -> Path:
        if self._explicit_data_dir is not None:
            d = self._explicit_data_dir / "fleet_logs"
        elif self._store is not None:
            d = self._store.data_dir / "fleet_logs"
        else:
            env_dir = os.environ.get(
                "REVIEW_PANE_DATA_DIR",
                str(Path.home() / ".gemini" / "antigravity" / "plugin_data" / "review-pane"),
            )
            d = Path(env_dir).expanduser() / "fleet_logs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def set_on_state_change(self, cb: Callable[[], None] | None) -> None:
        self._on_change = cb

    def attach_store(self, store: ReviewStateStore | None) -> None:
        self._store = store

    def _notify_change(self) -> None:
        cb = self._on_change
        if cb is None:
            return
        try:
            cb()
        except Exception:
            pass

    def _current_config_sig(self) -> tuple[str, int, int, int, int, int] | None:
        cfg_path = resolve_fleet_config_path(self._explicit_config_path)
        return _stat_config_signature(cfg_path)

    def _do_reload(
        self,
        *,
        strict: bool = False,
        force: bool = True,
        notify: bool = True,
    ) -> tuple[str, dict[str, FleetNodeConfig]]:
        changed = False
        result_path = ""
        result_nodes: dict[str, FleetNodeConfig] = {}
        with self._reload_lock:
            cur_sig = self._current_config_sig()
            if not force:
                with self._lock:
                    if cur_sig == self._config_sig:
                        return self._config_path, dict(self._nodes)
                    if cur_sig is not None and cur_sig == self._last_failed_sig:
                        return self._config_path, dict(self._nodes)

            try:
                cfg_path, new_sig, nodes = _load_fleet_config_strict(self._explicit_config_path)
            except Exception as exc:
                cfg_cand = resolve_fleet_config_path(self._explicit_config_path)
                failed_sig = cur_sig if cur_sig is not None else _stat_config_signature(cfg_cand)
                with self._lock:
                    if failed_sig is not None:
                        self._last_failed_sig = failed_sig
                    last_path = self._config_path
                    last_nodes = dict(self._nodes)
                label_path = str(cfg_cand) if cfg_cand is not None else (last_path or "<unknown>")
                if strict:
                    raise FleetValidationError(
                        f"Failed to reload fleet config {label_path}: {exc}",
                        status_code=400,
                        reason="invalid_config",
                    ) from exc
                sys.stderr.write(
                    f"[review-pane-fleet] failed to reload config {label_path}: {exc}; "
                    f"keeping last-known-good config\n"
                )
                return last_path, last_nodes

            with self._lock:
                if cfg_path != self._config_path or nodes != self._nodes:
                    changed = True
                self._config_path = cfg_path
                self._config_sig = new_sig
                self._last_failed_sig = None
                self._nodes = nodes
                for nid in nodes:
                    self._node_runtimes.setdefault(nid, _NodeRuntime())
                active_ssh_targets = {
                    c.ssh_target for c in nodes.values() if c.enabled and c.transport == "ssh" and c.ssh_target
                }
                for stale_tgt in [t for t in self._remote_gpu_cache if t not in active_ssh_targets]:
                    self._remote_gpu_cache.pop(stale_tgt, None)
            result_path = cfg_path
            result_nodes = dict(nodes)
        if notify and changed:
            self._notify_change()
        return result_path, result_nodes

    def _maybe_reload_config(self) -> None:
        cur_sig = self._current_config_sig()
        with self._lock:
            if cur_sig == self._config_sig:
                return
            if cur_sig is not None and cur_sig == self._last_failed_sig:
                return
        self._do_reload(strict=False, force=False, notify=True)

    def reload_config(self, *, strict: bool = False) -> tuple[str, dict[str, FleetNodeConfig]]:
        return self._do_reload(strict=strict, force=True, notify=True)

    def reload_nodes(self, *, refresh_ssh: bool = False) -> dict[str, Any]:
        self.reload_config(strict=True)
        payload = self._build_nodes_payload(
            refresh_ssh=refresh_ssh,
            blocking_ssh=refresh_ssh,
            refresh_remote_gpu=refresh_ssh,
        )
        payload["reloaded"] = True
        return payload

    def _get_node_runtime(self, node_id: str) -> _NodeRuntime:
        with self._lock:
            rt = self._node_runtimes.get(node_id)
            if rt is None:
                rt = _NodeRuntime()
                self._node_runtimes[node_id] = rt
            return rt

    def _get_colab_kernel_lock(self, session_name: str) -> threading.Lock:
        with self._lock:
            lk = self._colab_kernel_locks.get(session_name)
            if lk is None:
                lk = threading.Lock()
                self._colab_kernel_locks[session_name] = lk
            return lk

    def _get_ssh_warm_lock(self, ssh_target: str) -> threading.Lock:
        with self._lock:
            lk = self._ssh_warm_locks.get(ssh_target)
            if lk is None:
                lk = threading.Lock()
                self._ssh_warm_locks[ssh_target] = lk
            return lk

    def _resolve_colab_ssh_spec(self, cfg: FleetNodeConfig) -> tuple[str, dict[str, Any] | None]:
        """Determine whether a Colab node uses OpenSSH ControlMaster or ``colab exec``."""
        mode = (cfg.colab_transport or "auto").strip().lower()
        if mode == "exec":
            return ("exec", None)
        colab_bin = self._colab_bin_resolver()
        identity = resolve_colab_ssh_identity(cfg.ssh_identity)
        if colab_bin and identity is not None:
            priv_key, pub_key = identity
            session = cfg.colab_session or cfg.node_id
            try:
                ssh_target = build_colab_ssh_target(session)
            except ValueError as exc:
                return ("error", {"error": str(exc)})
            extra_opts = build_colab_ssh_options(
                colab_bin,
                session,
                priv_key,
                pub_key,
                force=True,
            )
            return (
                "ssh",
                {
                    "session": session,
                    "colab_bin": colab_bin,
                    "priv_key": priv_key,
                    "pub_key": pub_key,
                    "ssh_target": ssh_target,
                    "extra_ssh_options": extra_opts,
                },
            )
        if mode == "ssh":
            if not colab_bin:
                return ("error", {"error": "colab CLI not found for colab_transport='ssh'"})
            if cfg.ssh_identity:
                msg = (
                    f"ssh_identity {cfg.ssh_identity!r} not found or unsupported "
                    f"(colab ssh --proxy-mode requires Ed25519 or ECDSA key pair)"
                )
            else:
                msg = (
                    "no Ed25519/ECDSA SSH key pair found for colab_transport='ssh' "
                    "(checked ~/.ssh/id_ed25519_colab and ~/.ssh/id_ed25519)"
                )
            return ("error", {"error": msg})
        return ("exec", None)

    def start(
        self,
        *,
        store: ReviewStateStore | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        if store is not None:
            self._store = store
        if on_change is not None:
            self._on_change = on_change
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_event.clear()

        if self._register_colab_hook:
            register_fleet_cancel_hook(self.cancel_jobs_for_colab_session)

        self._recover_orphaned_jobs()
        t = threading.Thread(target=self._watchdog_loop, name="fleet-watchdog", daemon=True)
        self._watchdog_thread = t
        t.start()

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
            self._stop_event.set()
            active_ids = [
                jid for jid, rec in self._jobs.items() if rec.status in ACTIVE_STATUSES
            ]
            t = self._watchdog_thread
            self._watchdog_thread = None

        if self._register_colab_hook:
            register_fleet_cancel_hook(None)

        for jid in active_ids:
            self.cancel_job(jid, reason="daemon shutdown")
        if t is not None:
            t.join(timeout=2.0)

    def _persist_job(self, job: _FleetJobRecord) -> None:
        if self._store is None:
            return
        self._store.upsert_fleet_job(
            {
                "id": job.id,
                "node": job.node,
                "pool": job.pool,
                "status": job.status,
                "label": job.label,
                "cmd": job.cmd,
                "cwd": job.cwd,
                "worktree": job.worktree,
                "conversation_id": job.conversation_id,
                "gpu_index": job.gpu_index,
                "owner_pid": job.owner_pid,
                "local_pid": job.local_pid,
                "remote_pgid": job.remote_pgid,
                "lease_id": job.lease_id,
                "colab_session": job.colab_session,
                "exit_code": job.exit_code,
                "error": job.error,
                "log_path": job.log_path,
                "created_at": job.created_at,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
            }
        )

    def _recover_orphaned_jobs(self) -> None:
        if self._store is None:
            return
        stale_rows = self._store.list_active_fleet_jobs()
        if not stale_rows:
            return
        now = time.time()
        with self._lock:
            nodes_copy = dict(self._nodes)

        for row in stale_rows:
            jid = str(row.get("id") or "")
            node_id = str(row.get("node") or "")
            if not jid:
                continue
            row["status"] = "orphaned_reaping"
            self._store.upsert_fleet_job(row)

            lease_id = str(row.get("lease_id") or "").strip()
            if lease_id:
                try:
                    self._effective_gpu_manager().release_lease(
                        lease_id,
                        auto_reaped=True,
                        on_change=self._on_change,
                    )
                except Exception:
                    pass

            # Safely reap orphaned local process group ONLY when argv matches /proc/<pid>/cmdline
            local_pid = _parse_int_opt(row.get("local_pid"))
            row_cmd = row.get("cmd") if isinstance(row.get("cmd"), list) else []
            node_cfg = nodes_copy.get(node_id)
            if (
                local_pid
                and local_pid > 1
                and node_cfg is not None
                and node_cfg.transport in ("local", "colab")
                and row_cmd
                and _pid_is_alive_non_zombie(local_pid)
            ):
                try:
                    raw_cmdline = Path(f"/proc/{local_pid}/cmdline").read_bytes()
                    argv_parts = [p.decode("utf-8", errors="ignore") for p in raw_cmdline.split(b"\x00") if p]
                except OSError:
                    argv_parts = []
                expected_bin = os.path.basename(str(row_cmd[0]))
                if node_cfg.transport == "colab":
                    colab_sess_expected = str(row.get("colab_session") or node_cfg.colab_session or "").strip()
                    bin0 = os.path.basename(argv_parts[0]).lower() if argv_parts else ""
                    bin1 = os.path.basename(argv_parts[1]).lower() if len(argv_parts) >= 2 else ""
                    has_colab_bin = bool(argv_parts) and (
                        "colab" in bin0 or "colab" in bin1 or bin0 == "ssh"
                    )
                    is_match = has_colab_bin and bool(colab_sess_expected) and any(
                        colab_sess_expected in part for part in argv_parts
                    )
                else:
                    is_match = bool(argv_parts) and os.path.basename(argv_parts[0]) == expected_bin
                    if is_match and len(row_cmd) >= 2:
                        is_match = len(argv_parts) >= 2 and argv_parts[1] == str(row_cmd[1])
                if is_match:
                    try:
                        os.killpg(local_pid, 15)
                        deadline_reap = time.monotonic() + 0.5
                        while time.monotonic() < deadline_reap and _pid_is_alive_non_zombie(local_pid):
                            time.sleep(0.05)
                        if _pid_is_alive_non_zombie(local_pid):
                            os.killpg(local_pid, 9)
                    except OSError:
                        pass

            # Remove stale unheld Colab .meta.json so keepalive doesn't think a dead daemon still holds it
            colab_sess = str(row.get("colab_session") or "").strip()
            if colab_sess:
                try:
                    lock_dir = self._effective_colab_lock_dir()
                    is_busy, _ = _probe_flock_lock(lock_dir, colab_sess)
                    if not is_busy:
                        (lock_dir / f"{_safe_lock_name(colab_sess)}.meta.json").unlink(missing_ok=True)
                except OSError:
                    pass

            remote_pgid = _parse_int_opt(row.get("remote_pgid"))
            if node_cfg is not None and node_cfg.transport == "ssh" and node_cfg.ssh_target:
                def _reap_bg(target: str = node_cfg.ssh_target, job_id: str = jid, pgid: int | None = remote_pgid) -> None:
                    try:
                        self._remote_reaper(
                            target,
                            job_id,
                            remote_pgid=pgid,
                            control_dir=self._ssh_control_dir,
                            grace_sec=self._reap_grace_sec,
                        )
                    except Exception:
                        pass

                threading.Thread(
                    target=_reap_bg,
                    name=f"fleet-reap-{safe_job_id(jid)[:16]}",
                    daemon=True,
                ).start()
            elif node_cfg is not None and node_cfg.transport == "colab":
                c_mode, c_spec = self._resolve_colab_ssh_spec(node_cfg)
                if c_mode == "ssh" and c_spec is not None:
                    reap_target = str(c_spec["ssh_target"])
                    reap_extra = list(c_spec["extra_ssh_options"])
                elif colab_sess:
                    try:
                        reap_target = build_colab_ssh_target(colab_sess)
                    except ValueError:
                        reap_target = ""
                    reap_extra = []
                else:
                    reap_target = ""
                    reap_extra = []
                if reap_target:
                    def _reap_colab_bg(
                        target: str = reap_target,
                        job_id: str = jid,
                        pgid: int | None = remote_pgid,
                        extra_opts: list[str] = reap_extra,
                    ) -> None:
                        try:
                            # Guarded reap: only reuse an already-alive ControlMaster socket
                            # (ControlMaster=no, ProxyCommand=/bin/false) so startup never
                            # spawns or auto-creates a Colab runtime.
                            call_with_supported_kwargs(
                                self._remote_reaper,
                                target,
                                job_id,
                                remote_pgid=pgid,
                                control_dir=self._ssh_control_dir,
                                grace_sec=self._reap_grace_sec,
                                connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                                extra_ssh_options=extra_opts,
                                env=self._colab_env_builder(),
                                allow_cold_proxy=False,
                            )
                        except Exception:
                            pass

                    threading.Thread(
                        target=_reap_colab_bg,
                        name=f"fleet-reap-{safe_job_id(jid)[:16]}",
                        daemon=True,
                    ).start()

            row["status"] = "aborted"
            row["finished_at"] = now
            row["error"] = str(row.get("error") or "") or "aborted: orphaned by daemon restart"
            self._store.upsert_fleet_job(row)

        self._store.prune_fleet_jobs(keep=500)

    def _next_job_id(self) -> str:
        with self._lock:
            self._seq += 1
            seq = self._seq
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        short = uuid.uuid4().hex[:6]
        return f"job-{stamp}-{seq:04d}-{short}"

    def _append_log(self, job: _FleetJobRecord, data: bytes) -> None:
        if not data:
            return
        with job.log_write_lock:
            try:
                with open(job.log_path, "ab") as fh:
                    fh.write(data)
            except OSError:
                pass
        with job.updated_cond:
            job.updated_cond.notify_all()

    def _set_job_status(
        self,
        job: _FleetJobRecord,
        status: str,
        *,
        error: str | None = None,
        exit_code: int | None = None,
        finished: bool = False,
        started: bool = False,
    ) -> None:
        now = time.time()
        with job.updated_cond:
            job.status = status
            if started and job.started_at is None:
                job.started_at = now
            if finished and job.finished_at is None:
                job.finished_at = now
            if error is not None:
                job.error = error
            if exit_code is not None:
                job.exit_code = exit_code
            job.updated_cond.notify_all()
        self._persist_job(job)
        self._notify_change()

    def _probe_ssh_status_async(self, ssh_target: str) -> None:
        with self._lock:
            if ssh_target in self._ssh_probe_inflight:
                return
            self._ssh_probe_inflight.add(ssh_target)

        def _worker() -> None:
            try:
                status = self._ssh_master_checker(ssh_target, control_dir=self._ssh_control_dir)
                with self._lock:
                    self._ssh_status_cache[ssh_target] = (time.monotonic(), status)
                self._notify_change()
            finally:
                with self._lock:
                    self._ssh_probe_inflight.discard(ssh_target)

        threading.Thread(target=_worker, name=f"fleet-ssh-chk-{safe_job_id(ssh_target)[:16]}", daemon=True).start()

    def _probe_remote_gpu_async(self, ssh_target: str) -> None:
        with self._lock:
            if ssh_target in self._remote_gpu_inflight:
                return
            self._remote_gpu_inflight.add(ssh_target)

        def _worker() -> None:
            changed = False
            try:
                try:
                    res = self._remote_gpu_prober(ssh_target, control_dir=self._ssh_control_dir)
                except Exception as exc:
                    res = {
                        "ok": False,
                        "exists": None,
                        "probed_at": time.time(),
                        "holders": {},
                        "leases": {},
                        "pending_reholds": {},
                        "error": str(exc),
                    }
                if not isinstance(res, dict):
                    res = {
                        "ok": False,
                        "exists": None,
                        "probed_at": time.time(),
                        "holders": {},
                        "leases": {},
                        "pending_reholds": {},
                        "error": "invalid probe result",
                    }
                new_sig = _remote_gpu_probe_sig(res)
                with self._lock:
                    still_active = any(
                        c.enabled and c.transport == "ssh" and c.ssh_target == ssh_target
                        for c in self._nodes.values()
                    )
                    if not still_active:
                        self._remote_gpu_cache.pop(ssh_target, None)
                        changed = False
                    else:
                        prev = self._remote_gpu_cache.get(ssh_target)
                        prev_sig = _remote_gpu_probe_sig(prev[1]) if prev is not None else ()
                        self._remote_gpu_cache[ssh_target] = (time.monotonic(), res)
                        changed = prev_sig != new_sig
            finally:
                with self._lock:
                    self._remote_gpu_inflight.discard(ssh_target)
            if changed:
                self._notify_change()

        threading.Thread(target=_worker, name=f"fleet-ssh-gpu-{safe_job_id(ssh_target)[:16]}", daemon=True).start()

    def _attribute_remote_gpu(
        self,
        cfg: FleetNodeConfig,
        probe: dict[str, Any] | None,
        *,
        gpu_run_by_idx: dict[int, str],
        jobs_map: dict[str, _FleetJobRecord],
        now_wall: float,
    ) -> dict[str, Any]:
        if cfg.transport != "ssh" or not cfg.ssh_target or not cfg.enabled:
            return {
                "remote_gpu_state": "n/a",
                "remote_gpu_probed_at": None,
                "remote_gpu_error": None,
                "remote_gpu_exists": None,
                "external_gpu_leases": [],
                "external_gpu_holders": [],
                "external_gpu_pending_reholds": [],
                "external_gpu_lease_count": 0,
                "external_gpu_holder_count": 0,
                "external_gpu_occupied_count": 0,
            }
        if probe is None:
            return {
                "remote_gpu_state": "unknown",
                "remote_gpu_probed_at": None,
                "remote_gpu_error": None,
                "remote_gpu_exists": None,
                "external_gpu_leases": [],
                "external_gpu_holders": [],
                "external_gpu_pending_reholds": [],
                "external_gpu_lease_count": 0,
                "external_gpu_holder_count": 0,
                "external_gpu_occupied_count": 0,
            }

        probed_at = probe.get("probed_at")
        exists = probe.get("exists")
        if not probe.get("ok"):
            return {
                "remote_gpu_state": "error",
                "remote_gpu_probed_at": probed_at,
                "remote_gpu_error": str(probe.get("error") or "probe failed"),
                "remote_gpu_exists": exists,
                "external_gpu_leases": [],
                "external_gpu_holders": [],
                "external_gpu_pending_reholds": [],
                "external_gpu_lease_count": 0,
                "external_gpu_holder_count": 0,
                "external_gpu_occupied_count": 0,
            }

        if exists is False:
            return {
                "remote_gpu_state": "unknown",
                "remote_gpu_probed_at": probed_at,
                "remote_gpu_error": None,
                "remote_gpu_exists": False,
                "external_gpu_leases": [],
                "external_gpu_holders": [],
                "external_gpu_pending_reholds": [],
                "external_gpu_lease_count": 0,
                "external_gpu_holder_count": 0,
                "external_gpu_occupied_count": 0,
            }

        configured = set(cfg.configured_gpu_indices())
        fleet_lease_ids: set[str] = set()
        fleet_remote_pgids: set[int] = set()
        for jid in gpu_run_by_idx.values():
            rec = jobs_map.get(jid)
            if rec is None:
                continue
            if rec.lease_id:
                fleet_lease_ids.add(rec.lease_id)
            if rec.remote_pgid:
                fleet_remote_pgids.add(int(rec.remote_pgid))

        ext_leases: list[dict[str, Any]] = []
        leased_gpu_indices: set[int] = set()
        raw_leases = probe.get("leases") if isinstance(probe.get("leases"), dict) else {}
        for k, entry in raw_leases.items():
            if not isinstance(entry, dict):
                continue
            lid = str(entry.get("lease_id") or k or "").strip()
            gidx = _parse_int_opt(entry.get("gpu_index"))
            if configured and (gidx is None or gidx not in configured):
                continue
            owner_pid = _parse_int_opt(entry.get("owner_pid"))
            owner_pgid = _parse_int_opt(entry.get("owner_pgid"))
            # Dedup strictly on confirmed remote ownership identity (lease_id or remote_pgid),
            # never merely on slot_idx while a Fleet SSH job may still be waiting/failing in gpu_lease_cmd.
            if lid and lid in fleet_lease_ids:
                continue
            if owner_pgid is not None and owner_pgid in fleet_remote_pgids:
                continue
            if owner_pid is not None and owner_pid in fleet_remote_pgids:
                continue
            acq_at = str(entry.get("acquired_at") or entry.get("started_at") or "")
            started_at = str(entry.get("started_at") or acq_at)
            ext_leases.append(
                {
                    "lease_id": lid,
                    "gpu_index": gidx,
                    "label": str(entry.get("label") or "").strip(),
                    "owner_pid": owner_pid,
                    "started_at": started_at,
                    "acquired_at": acq_at,
                    "elapsed_sec": _elapsed_from_iso(acq_at or started_at, now_wall),
                    "workload_class": str(entry.get("workload_class") or "default").strip() or "default",
                    "was_held": bool(entry.get("was_held", False)),
                    "rehold_on_release": bool(entry.get("rehold_on_release", False)),
                    "state": "leased",
                }
            )
            if gidx is not None:
                leased_gpu_indices.add(gidx)
        ext_leases.sort(key=lambda x: (x["gpu_index"] if x["gpu_index"] is not None else -1, x["lease_id"]))

        ext_pending: list[dict[str, Any]] = []
        pending_gpu_indices: set[int] = set()
        raw_pending = probe.get("pending_reholds") if isinstance(probe.get("pending_reholds"), dict) else {}
        for k, entry in raw_pending.items():
            if not isinstance(entry, dict):
                continue
            gidx = _parse_int_opt(entry.get("gpu_index"))
            if gidx is None:
                gidx = _parse_int_opt(k)
            if configured and (gidx is None or gidx not in configured):
                continue
            if gidx is not None and gidx in leased_gpu_indices:
                continue
            started_at = str(entry.get("started_at") or "")
            ext_pending.append(
                {
                    "gpu_index": gidx,
                    "owner_pid": _parse_int_opt(entry.get("owner_pid")),
                    "label": str(entry.get("label") or "").strip(),
                    "started_at": started_at,
                    "elapsed_sec": _elapsed_from_iso(started_at, now_wall),
                    "state": "pending_rehold",
                }
            )
            if gidx is not None:
                pending_gpu_indices.add(gidx)
        ext_pending.sort(key=lambda x: (x["gpu_index"] if x["gpu_index"] is not None else -1))

        ext_holders: list[dict[str, Any]] = []
        held_gpu_indices: set[int] = set()
        raw_holders = probe.get("holders") if isinstance(probe.get("holders"), dict) else {}
        for k, entry in raw_holders.items():
            if not isinstance(entry, dict):
                continue
            gidx = _parse_int_opt(entry.get("gpu_index"))
            if gidx is None:
                gidx = _parse_int_opt(k)
            if configured and (gidx is None or gidx not in configured):
                continue
            if gidx is not None and (
                gidx in leased_gpu_indices
                or gidx in pending_gpu_indices
            ):
                continue
            started_at = str(entry.get("started_at") or "")
            ext_holders.append(
                {
                    "gpu_index": gidx,
                    "pid": _parse_int_opt(entry.get("pid")),
                    "mib": _parse_int_opt(entry.get("mib")) or 0,
                    "numa_node": _parse_int_opt(entry.get("numa_node")),
                    "pci_bus_id": str(entry.get("pci_bus_id") or ""),
                    "started_at": started_at,
                    "elapsed_sec": _elapsed_from_iso(started_at, now_wall),
                    "label": str(entry.get("label") or "").strip(),
                    "state": "held",
                }
            )
            if gidx is not None:
                held_gpu_indices.add(gidx)
        ext_holders.sort(key=lambda x: (x["gpu_index"] if x["gpu_index"] is not None else -1))

        if ext_leases:
            state = "leased"
        elif ext_pending:
            state = "pending_rehold"
        elif ext_holders:
            state = "held"
        else:
            state = "idle"
        occupied_gpus = leased_gpu_indices | pending_gpu_indices | held_gpu_indices
        return {
            "remote_gpu_state": state,
            "remote_gpu_probed_at": probed_at,
            "remote_gpu_error": None,
            "remote_gpu_exists": exists,
            "external_gpu_leases": ext_leases,
            "external_gpu_holders": ext_holders,
            "external_gpu_pending_reholds": ext_pending,
            "external_gpu_lease_count": len(ext_leases),
            "external_gpu_holder_count": len(ext_holders),
            "external_gpu_occupied_count": len(occupied_gpus) or (len(ext_leases) + len(ext_pending) + len(ext_holders)),
        }

    def _build_nodes_payload(
        self,
        *,
        refresh_ssh: bool = False,
        blocking_ssh: bool = False,
        refresh_remote_gpu: bool = False,
    ) -> dict[str, Any]:
        now_wall = time.time()
        now_mono = time.monotonic()
        with self._lock:
            cfg_path = self._config_path
            nodes = dict(self._nodes)
            runtimes = dict(self._node_runtimes)
            jobs_map = dict(self._jobs)
            ssh_cache = dict(self._ssh_status_cache)
            remote_gpu_cache = dict(self._remote_gpu_cache)

        nodes_out: dict[str, Any] = {}
        for nid, cfg in nodes.items():
            ssh_master = "n/a"
            eff_colab_transport: str | None = None
            colab_accelerator: str | None = None
            colab_accelerator_sm: str | None = None
            colab_endpoint: str | None = None
            colab_session_status: str | None = None
            colab_mismatch = False
            colab_warning: str | None = None
            probe_target = ""
            if cfg.transport == "ssh" and cfg.ssh_target:
                probe_target = cfg.ssh_target
            elif cfg.transport == "colab":
                c_mode, c_spec = self._resolve_colab_ssh_spec(cfg)
                eff_colab_transport = c_mode
                if c_mode == "ssh" and c_spec is not None:
                    probe_target = str(c_spec["ssh_target"])
                sess_name = cfg.colab_session or cfg.node_id
                sess_state = self._read_colab_session_state(sess_name)
                obs_gpu = self._get_observed_colab_gpu(sess_name)
                guard_ok, guard_reason, guard_err = evaluate_colab_gpu_session_guard(
                    sess_name,
                    expected_cuda_arch=cfg.cuda_arch,
                    session_state=sess_state,
                    observed_gpu_accelerator=obs_gpu,
                )
                if sess_state.get("error"):
                    colab_session_status = "error"
                elif not sess_state.get("exists") or not sess_state.get("found"):
                    colab_session_status = "missing"
                else:
                    raw_acc = str(sess_state.get("raw_accelerator") or "").strip()
                    colab_accelerator = raw_acc or str(sess_state.get("accelerator_label") or "").strip() or None
                    colab_accelerator_sm = (
                        str(sess_state.get("accelerator_sm") or "").strip()
                        or (lookup_colab_gpu_sm(colab_accelerator) if colab_accelerator else "")
                        or None
                    )
                    colab_endpoint = str(sess_state.get("endpoint") or "").strip() or None
                    if not guard_ok and guard_reason == "colab_session_downgraded_to_cpu":
                        colab_session_status = "cpu_downgraded"
                    else:
                        colab_session_status = str(sess_state.get("status") or "active").strip() or "active"
                if not guard_ok:
                    colab_mismatch = True
                    colab_warning = guard_err or None
                    if probe_target:
                        cached_entry = ssh_cache.get(probe_target)
                        if cached_entry is not None and cached_entry[1] == "alive":
                            with self._lock:
                                self._ssh_status_cache[probe_target] = (time.monotonic(), "down")
                            ssh_cache[probe_target] = (time.monotonic(), "down")
                            threading.Thread(
                                target=close_ssh_master,
                                kwargs={"ssh_target": probe_target, "control_dir": self._ssh_control_dir},
                                name=f"fleet-ssh-cls-{safe_job_id(probe_target)[:16]}",
                                daemon=True,
                            ).start()
            if probe_target:
                if colab_mismatch:
                    ssh_master = "down"
                else:
                    cached = ssh_cache.get(probe_target)
                    if blocking_ssh and refresh_ssh:
                        ssh_master = self._ssh_master_checker(probe_target, control_dir=self._ssh_control_dir)
                        with self._lock:
                            self._ssh_status_cache[probe_target] = (time.monotonic(), ssh_master)
                    elif cached is not None:
                        ssh_master = cached[1]
                        if refresh_ssh and (now_mono - cached[0]) >= self._ssh_status_ttl_sec:
                            self._probe_ssh_status_async(probe_target)
                    else:
                        ssh_master = "unknown"
                        if refresh_ssh:
                            self._probe_ssh_status_async(probe_target)

            rt = runtimes.get(nid)
            if rt is not None:
                with rt.cond:
                    cpu_run = list(rt.cpu_running)
                    cpu_q = list(rt.cpu_queue)
                    gpu_run_by_idx = dict(rt.gpu_running_by_idx)
                    gpu_run = list(gpu_run_by_idx.values())
                    gpu_q = list(rt.gpu_queue)
            else:
                cpu_run, cpu_q, gpu_run_by_idx, gpu_run, gpu_q = [], [], {}, [], []

            active_job_ids = [*cpu_run, *gpu_run, *cpu_q, *gpu_q]
            active_jobs: list[dict[str, Any]] = []
            for jid in active_job_ids:
                rec = jobs_map.get(jid)
                if rec is None:
                    continue
                qpos = 0
                if rec.pool == "cpu_build" and jid in cpu_q:
                    qpos = cpu_q.index(jid) + 1
                elif rec.pool == "gpu_exec" and jid in gpu_q:
                    qpos = gpu_q.index(jid) + 1
                active_jobs.append(rec.to_summary_dict(now=now_wall, queue_pos=qpos))

            holder_job_id = gpu_run[0] if gpu_run else None
            holder_summary = None
            if holder_job_id and holder_job_id in jobs_map:
                holder_summary = jobs_map[holder_job_id].to_summary_dict(now=now_wall)
            holders_by_gpu = {
                str(gidx): jobs_map[jid].to_summary_dict(now=now_wall)
                for gidx, jid in sorted(gpu_run_by_idx.items())
                if jid in jobs_map
            }

            remote_gpu_probe: dict[str, Any] | None = None
            if cfg.enabled and cfg.transport == "ssh" and cfg.ssh_target:
                cached_rg = remote_gpu_cache.get(cfg.ssh_target)
                if cached_rg is not None:
                    remote_gpu_probe = cached_rg[1]
                    if (
                        refresh_remote_gpu
                        and (now_mono - cached_rg[0]) >= self._remote_gpu_ttl_sec
                    ):
                        self._probe_remote_gpu_async(cfg.ssh_target)
                elif refresh_remote_gpu:
                    self._probe_remote_gpu_async(cfg.ssh_target)
            remote_gpu_info = self._attribute_remote_gpu(
                cfg,
                remote_gpu_probe,
                gpu_run_by_idx=gpu_run_by_idx,
                jobs_map=jobs_map,
                now_wall=now_wall,
            )

            nodes_out[nid] = {
                "id": nid,
                "enabled": cfg.enabled,
                "transport": cfg.transport,
                "ssh_target": cfg.ssh_target or None,
                "colab_session": cfg.colab_session if cfg.transport == "colab" else None,
                "colab_transport": cfg.colab_transport if cfg.transport == "colab" else None,
                "effective_colab_transport": eff_colab_transport,
                "colab_accelerator": colab_accelerator if cfg.transport == "colab" else None,
                "colab_accelerator_sm": colab_accelerator_sm if cfg.transport == "colab" else None,
                "colab_endpoint": colab_endpoint if cfg.transport == "colab" else None,
                "colab_session_status": colab_session_status if cfg.transport == "colab" else None,
                "colab_mismatch": colab_mismatch if cfg.transport == "colab" else False,
                "colab_warning": colab_warning if cfg.transport == "colab" else None,
                "cuda_arch": cfg.cuda_arch or None,
                "gpu_index": cfg.gpu_index,
                "gpu_indices": cfg.configured_gpu_indices(),
                "numa_node": cfg.numa_node,
                "gpu_mode": cfg.gpu_mode,
                "ssh_master": ssh_master,
                "forbid_flags": list(cfg.forbid_flags),
                "forbid_gpus": list(cfg.forbid_gpus),
                **remote_gpu_info,
                "pools": {
                    "cpu_build": {
                        "running": len(cpu_run),
                        "limit": cfg.cpu_build_limit,
                        "queued": len(cpu_q),
                        "jobs": [*cpu_run, *cpu_q],
                    },
                    "gpu_exec": {
                        "running": len(gpu_run),
                        "limit": cfg.gpu_exec_limit(),
                        "queued": len(gpu_q),
                        "holder": holder_summary,
                        "holders": holders_by_gpu,
                        "jobs": [*gpu_run, *gpu_q],
                    },
                },
                "active_jobs": active_jobs,
            }

        # Keep active/queued jobs on removed nodes visible until they drain cleanly.
        for nid, rt in runtimes.items():
            if nid in nodes_out:
                continue
            with rt.cond:
                cpu_run = list(rt.cpu_running)
                cpu_q = list(rt.cpu_queue)
                gpu_run_by_idx = dict(rt.gpu_running_by_idx)
                gpu_run = list(gpu_run_by_idx.values())
                gpu_q = list(rt.gpu_queue)
            active_job_ids = [*cpu_run, *gpu_run, *cpu_q, *gpu_q]
            if not active_job_ids:
                continue
            active_jobs = []
            for jid in active_job_ids:
                rec = jobs_map.get(jid)
                if rec is None:
                    continue
                qpos = 0
                if rec.pool == "cpu_build" and jid in cpu_q:
                    qpos = cpu_q.index(jid) + 1
                elif rec.pool == "gpu_exec" and jid in gpu_q:
                    qpos = gpu_q.index(jid) + 1
                active_jobs.append(rec.to_summary_dict(now=now_wall, queue_pos=qpos))
            if not active_jobs:
                continue
            holder_job_id = gpu_run[0] if gpu_run else None
            holder_summary = (
                jobs_map[holder_job_id].to_summary_dict(now=now_wall)
                if holder_job_id and holder_job_id in jobs_map
                else None
            )
            holders_by_gpu = {
                str(gidx): jobs_map[jid].to_summary_dict(now=now_wall)
                for gidx, jid in sorted(gpu_run_by_idx.items())
                if jid in jobs_map
            }
            nodes_out[nid] = {
                "id": nid,
                "enabled": False,
                "removed": True,
                "transport": "unknown",
                "ssh_target": None,
                "colab_session": None,
                "colab_transport": None,
                "effective_colab_transport": None,
                "colab_accelerator": None,
                "colab_accelerator_sm": None,
                "colab_endpoint": None,
                "colab_session_status": None,
                "colab_mismatch": False,
                "colab_warning": None,
                "cuda_arch": None,
                "gpu_index": None,
                "gpu_indices": [],
                "numa_node": None,
                "gpu_mode": "unknown",
                "ssh_master": "n/a",
                "forbid_flags": [],
                "forbid_gpus": [],
                "remote_gpu_state": "n/a",
                "remote_gpu_probed_at": None,
                "remote_gpu_error": None,
                "remote_gpu_exists": None,
                "external_gpu_leases": [],
                "external_gpu_holders": [],
                "external_gpu_pending_reholds": [],
                "external_gpu_lease_count": 0,
                "external_gpu_holder_count": 0,
                "external_gpu_occupied_count": 0,
                "pools": {
                    "cpu_build": {
                        "running": len(cpu_run),
                        "limit": 0,
                        "queued": len(cpu_q),
                        "jobs": [*cpu_run, *cpu_q],
                    },
                    "gpu_exec": {
                        "running": len(gpu_run),
                        "limit": 0,
                        "queued": len(gpu_q),
                        "holder": holder_summary,
                        "holders": holders_by_gpu,
                        "jobs": [*gpu_run, *gpu_q],
                    },
                },
                "active_jobs": active_jobs,
            }

        return {
            "ok": True,
            "config_path": cfg_path,
            "nodes": nodes_out,
        }

    def get_nodes_state(self, *, refresh_ssh: bool = False) -> dict[str, Any]:
        self._maybe_reload_config()
        return self._build_nodes_payload(
            refresh_ssh=refresh_ssh,
            blocking_ssh=refresh_ssh,
            refresh_remote_gpu=refresh_ssh,
        )

    def get_snapshot(self) -> dict[str, Any]:
        """Fast non-blocking snapshot for UI engine polling."""
        self._maybe_reload_config()
        return self._build_nodes_payload(
            refresh_ssh=False,
            blocking_ssh=False,
            refresh_remote_gpu=self._started,
        )

    def _build_env_and_cwd(
        self,
        node_cfg: FleetNodeConfig,
        *,
        cwd: str,
        env: dict[str, str],
        worktree: str,
        gpu_index: int | None,
        label: str,
        defer_gpu_template: bool = False,
    ) -> tuple[str, dict[str, str]]:
        """Single source of truth for template expansion used by BOTH validation and enqueue."""
        effective_cwd = (
            _expand_template(
                cwd,
                {
                    "worktree": worktree or node_cfg.worktree_root or node_cfg.repo_root,
                    "repo_root": node_cfg.repo_root,
                    "cuda_home": node_cfg.cuda_home,
                    "python_bin": node_cfg.python_bin,
                },
            )
            if cwd
            else (worktree or node_cfg.worktree_root or node_cfg.repo_root)
        )
        tmpl_ctx = {
            "worktree": worktree or effective_cwd or node_cfg.repo_root,
            "repo_root": node_cfg.repo_root,
            "cuda_home": node_cfg.cuda_home,
            "python_bin": node_cfg.python_bin or "python3",
            "label": label or "job",
            "cwd": effective_cwd,
        }
        if not defer_gpu_template:
            tmpl_ctx["gpu"] = str(gpu_index if gpu_index is not None else 0)
        merged_env: dict[str, str] = {}
        for k, v in node_cfg.env.items():
            merged_env[k] = _expand_template(v, tmpl_ctx)
        for k, v in env.items():
            merged_env[k] = _expand_template(v, tmpl_ctx)
        return effective_cwd, merged_env

    def _validate_exec_request(
        self,
        node_cfg: FleetNodeConfig,
        *,
        pool: str,
        cmd: list[str],
        env: dict[str, str],
        gpu_index: int | None,
        owner_pid: int | None,
        worktree: str = "",
        cwd: str = "",
        label: str = "",
        allow_build_in_lease: bool = False,
    ) -> tuple[int | None, bool, str, dict[str, str]]:
        if not node_cfg.enabled:
            raise FleetValidationError(
                f"Node {node_cfg.node_id!r} is disabled in fleet config",
                status_code=400,
                reason="node_disabled",
            )
        if pool not in VALID_POOLS:
            raise FleetValidationError(
                f"Invalid pool: {pool!r}. Expected one of {VALID_POOLS}",
                status_code=400,
                reason="invalid_pool",
            )
        if not cmd:
            raise FleetValidationError("cmd must be a non-empty list of strings", status_code=400, reason="invalid_cmd")
        if pool == "gpu_exec" and not allow_build_in_lease:
            build_reason = detect_build_command_in_lease(cmd)
            if build_reason is not None:
                raise FleetValidationError(
                    format_build_outside_lease_error(build_reason, cmd),
                    status_code=400,
                    reason="build_in_lease_forbidden",
                )
        bad_flag = _check_forbidden_flags(cmd, node_cfg.forbid_flags)
        if bad_flag:
            raise FleetValidationError(
                f"Forbidden flag {bad_flag!r} for node {node_cfg.node_id!r}",
                status_code=400,
                reason="forbidden_flag",
            )
        if owner_pid is not None and owner_pid <= 1:
            raise FleetValidationError(
                f"Invalid owner_pid: {owner_pid}",
                status_code=400,
                reason="invalid_pid",
            )

        # Enforce forbid_gpus and held-mode pool across BOTH pools for explicit request args / cmd
        allowed_pool = node_cfg.configured_gpu_indices()
        enforce_pool = bool(
            node_cfg.gpu_mode == "held"
            or (pool == "gpu_exec" and node_cfg.transport == "local" and node_cfg.gpu_indices)
        )
        if pool == "gpu_exec" and node_cfg.gpu_mode == "held" and not allowed_pool:
            raise FleetValidationError(
                f"Node {node_cfg.node_id!r} has gpu_mode='held' but no configured gpu_index/gpu_indices",
                status_code=400,
                reason="gpu_not_allowed",
            )
        if gpu_index is not None:
            if gpu_index < 0:
                raise FleetValidationError(
                    f"Invalid gpu_index: {gpu_index}",
                    status_code=400,
                    reason="invalid_gpu",
                )
            if gpu_index in node_cfg.forbid_gpus:
                raise FleetValidationError(
                    f"GPU {gpu_index} is forbidden on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="forbidden_gpu",
                )
            if enforce_pool and (not allowed_pool or gpu_index not in allowed_pool):
                raise FleetValidationError(
                    f"GPU {gpu_index} is not in allowed gpu_indices {allowed_pool} "
                    f"on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="gpu_not_allowed",
                )
        for g in _extract_gpu_indices_from_cmd(cmd):
            if g in node_cfg.forbid_gpus:
                raise FleetValidationError(
                    f"GPU {g} in cmd is forbidden on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="forbidden_gpu",
                )
            if enforce_pool and (not allowed_pool or g not in allowed_pool):
                raise FleetValidationError(
                    f"GPU {g} in cmd is not in allowed gpu_indices {allowed_pool} "
                    f"on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="gpu_not_allowed",
                )

        effective_gpu: int | None = None
        auto_gpu = False
        if pool == "gpu_exec":
            if gpu_index is not None:
                if enforce_pool and gpu_index not in allowed_pool:
                    raise FleetValidationError(
                        f"GPU {gpu_index} is not in allowed gpu_indices {allowed_pool} "
                        f"on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="gpu_not_allowed",
                    )
                effective_gpu = gpu_index
            elif node_cfg.transport == "local" and node_cfg.gpu_indices:
                eligible = node_cfg.eligible_gpu_indices()
                if not eligible:
                    raise FleetValidationError(
                        f"All configured GPUs {node_cfg.gpu_indices} are forbidden "
                        f"on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="forbidden_gpu",
                    )
                if len(eligible) == 1:
                    effective_gpu = eligible[0]
                else:
                    effective_gpu = None
                    auto_gpu = True
            else:
                effective_gpu = node_cfg.gpu_index
                if effective_gpu is not None and effective_gpu in node_cfg.forbid_gpus:
                    raise FleetValidationError(
                        f"GPU {effective_gpu} is forbidden on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="forbidden_gpu",
                    )

        # Build the EXACT cwd and merged_env that _enqueue_job will execute with,
        # so `{gpu}`, `{worktree}`, `{cwd}`, `{label}` expansion can never diverge!
        effective_cwd, merged_env = self._build_env_and_cwd(
            node_cfg,
            cwd=cwd,
            env=env,
            worktree=worktree,
            gpu_index=effective_gpu,
            label=label,
            defer_gpu_template=auto_gpu,
        )
        env_gpu_indices = _extract_gpu_indices_from_env(env) + _extract_gpu_indices_from_env(merged_env)
        for g in env_gpu_indices:
            if g in node_cfg.forbid_gpus:
                raise FleetValidationError(
                    f"GPU {g} in CUDA_VISIBLE_DEVICES is forbidden on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="forbidden_gpu",
                )
            if enforce_pool and (not allowed_pool or g not in allowed_pool):
                raise FleetValidationError(
                    f"GPU {g} in CUDA_VISIBLE_DEVICES is not in allowed gpu_indices "
                    f"{allowed_pool} on node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="gpu_not_allowed",
                )

        if pool == "gpu_exec" and node_cfg.transport == "local" and node_cfg.gpu_indices:
            dedup_env_gpus = sorted(set(env_gpu_indices))
            if dedup_env_gpus:
                if auto_gpu:
                    if len(dedup_env_gpus) != 1:
                        raise FleetValidationError(
                            f"CUDA_VISIBLE_DEVICES {dedup_env_gpus} conflicts with single-slot "
                            f"auto allocation on node {node_cfg.node_id!r}",
                            status_code=400,
                            reason="gpu_conflict",
                        )
                    # Pin slot allocation to the explicit literal CUDA_VISIBLE_DEVICES GPU
                    # so pool exclusivity and runtime env always agree.
                    effective_gpu = dedup_env_gpus[0]
                    auto_gpu = False
                    effective_cwd, merged_env = self._build_env_and_cwd(
                        node_cfg,
                        cwd=cwd,
                        env=env,
                        worktree=worktree,
                        gpu_index=effective_gpu,
                        label=label,
                        defer_gpu_template=False,
                    )
                elif effective_gpu is not None and any(g != effective_gpu for g in dedup_env_gpus):
                    raise FleetValidationError(
                        f"CUDA_VISIBLE_DEVICES {dedup_env_gpus} conflicts with allocated "
                        f"GPU {effective_gpu} on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="gpu_conflict",
                    )
            cmd_gpu_indices = sorted(set(_extract_gpu_indices_from_cmd(cmd)))
            if cmd_gpu_indices:
                if auto_gpu:
                    if len(cmd_gpu_indices) != 1:
                        raise FleetValidationError(
                            f"GPU {cmd_gpu_indices} in cmd conflicts with single-slot "
                            f"auto allocation on node {node_cfg.node_id!r}",
                            status_code=400,
                            reason="gpu_conflict",
                        )
                    # Pin slot allocation to the single literal GPU in cmd so pool
                    # exclusivity and runtime command always agree.
                    effective_gpu = cmd_gpu_indices[0]
                    auto_gpu = False
                    effective_cwd, merged_env = self._build_env_and_cwd(
                        node_cfg,
                        cwd=cwd,
                        env=env,
                        worktree=worktree,
                        gpu_index=effective_gpu,
                        label=label,
                        defer_gpu_template=False,
                    )
                elif effective_gpu is not None and any(g != effective_gpu for g in cmd_gpu_indices):
                    raise FleetValidationError(
                        f"GPU {cmd_gpu_indices} in cmd conflicts with allocated "
                        f"GPU {effective_gpu} on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="gpu_conflict",
                    )

        # Validate expanded gpu_lease_cmd synchronously so violations return 400 (not 202 failure)
        if pool == "gpu_exec" and node_cfg.gpu_lease_cmd and node_cfg.transport != "local":
            ctx = {
                "python_bin": node_cfg.python_bin or "python3",
                "worktree": worktree or effective_cwd or node_cfg.repo_root,
                "repo_root": node_cfg.repo_root,
                "cuda_home": node_cfg.cuda_home,
                "gpu": str(effective_gpu if effective_gpu is not None else 0),
                "label": label or "job",
                "cwd": effective_cwd,
            }
            expanded_prefix = [_expand_template(tok, ctx) for tok in node_cfg.gpu_lease_cmd]
            bad_prefix_flag = _check_forbidden_flags(expanded_prefix, node_cfg.forbid_flags)
            if bad_prefix_flag:
                raise FleetValidationError(
                    f"Forbidden flag {bad_prefix_flag!r} in expanded gpu_lease_cmd for node {node_cfg.node_id!r}",
                    status_code=400,
                    reason="forbidden_flag",
                )
            for g in _extract_gpu_indices_from_cmd(expanded_prefix):
                if g in node_cfg.forbid_gpus:
                    raise FleetValidationError(
                        f"GPU {g} in expanded gpu_lease_cmd is forbidden on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="forbidden_gpu",
                    )
                if enforce_pool and (not allowed_pool or g not in allowed_pool):
                    raise FleetValidationError(
                        f"GPU {g} in expanded gpu_lease_cmd is not in allowed gpu_indices "
                        f"{allowed_pool} on node {node_cfg.node_id!r}",
                        status_code=400,
                        reason="gpu_not_allowed",
                    )
        return effective_gpu, auto_gpu, effective_cwd, merged_env

    def _resolve_pool(self, *, pool: str | None, needs_gpu: Any) -> str:
        clean_pool = str(pool or "").strip().lower()
        if needs_gpu is not None and not isinstance(needs_gpu, bool):
            raise FleetValidationError(
                f"Invalid needs_gpu: {needs_gpu!r}. Must be a boolean",
                status_code=400,
                reason="invalid_pool",
            )
        if clean_pool and needs_gpu is not None:
            expected = "gpu_exec" if needs_gpu else "cpu_build"
            if clean_pool != expected:
                raise FleetValidationError(
                    f"Conflicting pool={clean_pool!r} and needs_gpu={needs_gpu!r}",
                    status_code=400,
                    reason="invalid_pool",
                )
            return clean_pool
        if clean_pool:
            if clean_pool not in VALID_POOLS:
                raise FleetValidationError(
                    f"Invalid pool: {clean_pool!r}. Expected one of {VALID_POOLS}",
                    status_code=400,
                    reason="invalid_pool",
                )
            return clean_pool
        if needs_gpu is not None:
            return "gpu_exec" if needs_gpu else "cpu_build"
        return "cpu_build"

    def submit_exec(
        self,
        *,
        node: str | None = None,
        nodes: list[str] | None = None,
        pool: str | None = None,
        needs_gpu: bool | None = None,
        cmd: list[str] | str,
        cwd: str = "",
        env: dict[str, Any] | None = None,
        gpu_index: int | None = None,
        label: str = "",
        worktree: str = "",
        conversation_id: str = "",
        owner_pid: int | None = None,
        allow_build_in_lease: bool = False,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        queue_timeout_sec: float | None = None,
        wait_sec: float = 0.0,
    ) -> dict[str, Any]:
        target_nodes: list[str] = []
        if node and str(node).strip():
            target_nodes.append(str(node).strip())
        if nodes:
            for item in nodes:
                s = str(item or "").strip()
                if s and s not in target_nodes:
                    target_nodes.append(s)
        if not target_nodes:
            raise FleetValidationError("Missing target node", status_code=400, reason="missing_node")

        resolved_pool = self._resolve_pool(pool=pool, needs_gpu=needs_gpu)
        if isinstance(cmd, str):
            cmd_list = shlex.split(cmd) if cmd.strip() else []
        elif isinstance(cmd, list):
            cmd_list = [str(x) for x in cmd if x is not None]
        else:
            cmd_list = []

        env_map: dict[str, str] = {}
        if isinstance(env, dict):
            for k, v in env.items():
                ks = str(k).strip()
                if ks and v is not None:
                    env_map[ks] = str(v)

        owner_pid_int: int | None = None
        if owner_pid is not None and str(owner_pid).strip() != "":
            try:
                owner_pid_int = int(owner_pid)
            except (TypeError, ValueError) as exc:
                raise FleetValidationError(f"Invalid owner_pid: {owner_pid!r}") from exc

        gpu_idx_int: int | None = None
        if gpu_index is not None and str(gpu_index).strip() != "":
            try:
                gpu_idx_int = int(gpu_index)
            except (TypeError, ValueError) as exc:
                raise FleetValidationError(f"Invalid gpu_index: {gpu_index!r}") from exc

        try:
            timeout_f = float(timeout_sec)
        except (TypeError, ValueError) as exc:
            raise FleetValidationError(f"Invalid timeout_sec: {timeout_sec!r}") from exc
        if not math.isfinite(timeout_f) or timeout_f <= 0:
            raise FleetValidationError(f"timeout_sec must be a finite positive number: {timeout_sec!r}")
        timeout_f = max(1.0, timeout_f)

        queue_timeout_f: float | None = None
        if queue_timeout_sec is not None:
            try:
                queue_timeout_f = float(queue_timeout_sec)
            except (TypeError, ValueError) as exc:
                raise FleetValidationError(f"Invalid queue_timeout_sec: {queue_timeout_sec!r}") from exc
            if not math.isfinite(queue_timeout_f) or queue_timeout_f <= 0:
                raise FleetValidationError(
                    f"queue_timeout_sec must be a finite positive number: {queue_timeout_sec!r}"
                )

        try:
            wait_f = float(wait_sec)
        except (TypeError, ValueError) as exc:
            raise FleetValidationError(f"Invalid wait_sec: {wait_sec!r}") from exc
        if not math.isfinite(wait_f):
            raise FleetValidationError(f"wait_sec must be finite: {wait_sec!r}")
        wait_f = max(0.0, min(wait_f, MAX_WAIT_SEC))

        self._maybe_reload_config()

        with self._lock:
            node_cfgs: list[FleetNodeConfig] = []
            for nid in target_nodes:
                cfg = self._nodes.get(nid)
                if cfg is None:
                    raise FleetValidationError(
                        f"Unknown fleet node: {nid!r}",
                        status_code=404,
                        reason="unknown_node",
                    )
                node_cfgs.append(cfg)

        # Validate all target nodes before enqueuing any job.
        prepared: dict[str, tuple[int | None, bool, str, dict[str, str]]] = {}
        for cfg in node_cfgs:
            prepared[cfg.node_id] = self._validate_exec_request(
                cfg,
                pool=resolved_pool,
                cmd=cmd_list,
                env=env_map,
                gpu_index=gpu_idx_int,
                owner_pid=owner_pid_int,
                worktree=str(worktree or "").strip(),
                cwd=str(cwd or "").strip(),
                label=str(label or "").strip(),
                allow_build_in_lease=allow_build_in_lease is True,
            )

        records: list[tuple[_FleetJobRecord, int]] = []
        for cfg in node_cfgs:
            eff_gpu, auto_gpu, eff_cwd, merged_env = prepared[cfg.node_id]
            rec, qpos = self._enqueue_job(
                cfg,
                pool=resolved_pool,
                cmd=cmd_list,
                cwd=eff_cwd,
                env=merged_env,
                gpu_index=eff_gpu,
                auto_gpu=auto_gpu,
                auto_gpu_candidates=tuple(cfg.eligible_gpu_indices()) if auto_gpu else (),
                label=str(label or "").strip(),
                worktree=str(worktree or "").strip(),
                conversation_id=str(conversation_id or "").strip(),
                owner_pid=owner_pid_int,
                timeout_sec=timeout_f,
                queue_timeout_sec=queue_timeout_f,
                pre_expanded=True,
            )
            records.append((rec, qpos))

        if len(records) == 1:
            rec, qpos = records[0]
            if wait_f > 0:
                deadline = time.monotonic() + wait_f
                with rec.updated_cond:
                    while rec.status not in TERMINAL_STATUSES:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        rec.updated_cond.wait(timeout=rem)
            finished = rec.status in TERMINAL_STATUSES
            return {
                "ok": True,
                "job_id": rec.id,
                "node": rec.node,
                "pool": rec.pool,
                "gpu_index": rec.gpu_index,
                "status": rec.status,
                "queue_pos": 0 if rec.status != "queued" else qpos,
                "exit_code": rec.exit_code,
                "_http_status": 200 if finished else 202,
            }

        return {
            "ok": True,
            "job_id": records[0][0].id,
            "job_ids": {rec.node: rec.id for rec, _ in records},
            "jobs": [
                {
                    "job_id": rec.id,
                    "node": rec.node,
                    "pool": rec.pool,
                    "gpu_index": rec.gpu_index,
                    "status": rec.status,
                    "queue_pos": qpos,
                }
                for rec, qpos in records
            ],
            "_http_status": 202,
        }

    def _enqueue_job(
        self,
        cfg: FleetNodeConfig,
        *,
        pool: str,
        cmd: list[str],
        cwd: str,
        env: dict[str, str],
        gpu_index: int | None,
        label: str,
        worktree: str,
        conversation_id: str,
        owner_pid: int | None,
        timeout_sec: float,
        queue_timeout_sec: float | None = None,
        pre_expanded: bool = False,
        auto_gpu: bool = False,
        auto_gpu_candidates: tuple[int, ...] = (),
    ) -> tuple[_FleetJobRecord, int]:
        job_id = self._next_job_id()
        log_path = str(self._log_dir() / f"{safe_job_id(job_id)}.log")
        # Create empty log file up front so tailing immediately succeeds.
        try:
            Path(log_path).touch(exist_ok=True)
        except OSError:
            pass

        if pre_expanded:
            effective_cwd = cwd
            merged_env = dict(env)
        else:
            effective_cwd, merged_env = self._build_env_and_cwd(
                cfg,
                cwd=cwd,
                env=env,
                worktree=worktree,
                gpu_index=gpu_index,
                label=label or job_id,
                defer_gpu_template=auto_gpu,
            )

        rec = _FleetJobRecord(
            id=job_id,
            node=cfg.node_id,
            pool=pool,
            status="queued",
            label=label or job_id,
            cmd=list(cmd),
            cwd=effective_cwd,
            env=merged_env,
            worktree=worktree,
            conversation_id=conversation_id,
            gpu_index=gpu_index,
            owner_pid=owner_pid,
            timeout_sec=timeout_sec,
            queue_timeout_sec=queue_timeout_sec,
            colab_session=cfg.colab_session if cfg.transport == "colab" else "",
            log_path=log_path,
            created_at=time.time(),
            effective_transport=cfg.transport,
            ssh_target=cfg.ssh_target if cfg.transport == "ssh" else "",
            auto_gpu=auto_gpu,
            auto_gpu_candidates=tuple(auto_gpu_candidates),
        )
        with self._lock:
            self._jobs[job_id] = rec
        rt = self._get_node_runtime(cfg.node_id)
        with rt.cond:
            if pool == "cpu_build":
                rt.cpu_queue.append(job_id)
                qpos = len(rt.cpu_queue)
            else:
                rt.gpu_queue_seq += 1
                rec.queue_seq = rt.gpu_queue_seq
                rt.gpu_queue.append(job_id)
                qpos = len(rt.gpu_queue)
        self._persist_job(rec)
        self._notify_change()

        threading.Thread(
            target=self._run_job_thread,
            args=(cfg, rec),
            name=f"fleet-{safe_job_id(job_id)[:20]}",
            daemon=True,
        ).start()
        return rec, qpos

    def _preferred_local_gpu_order(self, cfg: FleetNodeConfig, candidates: list[int] | None = None) -> list[int]:
        eligible = list(candidates) if candidates is not None else cfg.eligible_gpu_indices()
        if cfg.gpu_mode != "held" or len(eligible) <= 1:
            return eligible
        gpu_mgr = self._effective_gpu_manager()
        get_state = getattr(gpu_mgr, "get_state", None)
        if not callable(get_state):
            return eligible
        try:
            state = get_state(force=False)
        except Exception:
            return eligible
        if not isinstance(state, dict) or not state.get("available", False):
            return eligible
        gpus_list = state.get("gpus")
        if not isinstance(gpus_list, list):
            gpus_list = state.get("visible_gpus") if isinstance(state.get("visible_gpus"), list) else []
        by_idx: dict[int, dict[str, Any]] = {}
        for entry in gpus_list:
            if isinstance(entry, dict):
                idx = _parse_int_opt(entry.get("index"))
                if idx is not None:
                    by_idx[idx] = entry

        def _rank(item: tuple[int, int]) -> tuple[int, int]:
            pos, g = item
            entry = by_idx.get(g)
            if entry is None:
                return (2, pos)
            if entry.get("is_held") and not entry.get("is_leased") and not entry.get("is_pending_rehold"):
                return (0, pos)
            if entry.get("is_idle"):
                return (1, pos)
            if entry.get("is_leased") or entry.get("is_pending_rehold"):
                return (3, pos)
            return (2, pos)

        return [g for _pos, g in sorted(enumerate(eligible), key=_rank)]

    def _effective_gpu_candidates(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> list[int]:
        with self._lock:
            cur_cfg = self._nodes.get(job.node)
        eff_cfg = cur_cfg if cur_cfg is not None else cfg
        base = list(job.auto_gpu_candidates) if job.auto_gpu_candidates else eff_cfg.eligible_gpu_indices()
        return [g for g in base if not _is_gpu_disallowed_on_cfg(eff_cfg, g)]

    def _try_switch_auto_gpu_slot(
        self,
        cfg: FleetNodeConfig,
        job: _FleetJobRecord,
        *,
        exclude: set[int],
    ) -> int | None:
        if not job.auto_gpu or job.gpu_index is None:
            return None
        old_gpu = int(job.gpu_index)
        candidates = self._effective_gpu_candidates(cfg, job)
        preferred = self._preferred_local_gpu_order(cfg, candidates)
        rt = self._get_node_runtime(cfg.node_id)
        with rt.cond:
            # Respect reservations held by jobs queued earlier than this job (FIFO fairness).
            reserved: set[int] = set()
            for q_id in rt.gpu_queue:
                q_rec = self._jobs.get(q_id)
                if q_rec is None or q_rec.queue_seq >= job.queue_seq:
                    continue
                if q_rec.auto_gpu:
                    reserved.update(q_rec.auto_gpu_candidates)
                elif q_rec.gpu_index is not None:
                    reserved.add(int(q_rec.gpu_index))
            for cand in preferred:
                if cand == old_gpu or cand in exclude or cand in reserved:
                    continue
                if cand in rt.gpu_running_by_idx:
                    continue
                if rt.gpu_running_by_idx.get(old_gpu) != job.id:
                    return None
                rt.gpu_running_by_idx.pop(old_gpu, None)
                rt.gpu_running_by_idx[cand] = job.id
                with job.updated_cond:
                    job.gpu_index = cand
                rt.cond.notify_all()
                return cand
        return None

    @staticmethod
    def _revalidate_job_against_live_cfg(eff_cfg: FleetNodeConfig, job: _FleetJobRecord) -> tuple[str, str] | None:
        """Revalidate job cmd/env/gpu against the live node config after reloads.

        Returns (reason, error_message) if forbidden/disallowed, or None if valid.
        """
        bad_flag = _check_forbidden_flags(job.cmd, eff_cfg.forbid_flags)
        if bad_flag:
            return (
                "forbidden_flag",
                f"Forbidden flag {bad_flag!r} in cmd for node {eff_cfg.node_id!r}",
            )
        if job.pool == "gpu_exec" and eff_cfg.gpu_mode == "held" and not eff_cfg.configured_gpu_indices():
            return (
                "gpu_not_allowed",
                f"Node {eff_cfg.node_id!r} has gpu_mode='held' with no allowed GPUs after fleet config reload",
            )
        if job.gpu_index is not None and _is_gpu_disallowed_on_cfg(eff_cfg, job.gpu_index):
            return (
                "forbidden_gpu" if job.gpu_index in eff_cfg.forbid_gpus else "gpu_not_allowed",
                f"GPU {job.gpu_index} is no longer allowed on node {eff_cfg.node_id!r} after fleet config reload",
            )
        for g in _extract_gpu_indices_from_cmd(job.cmd):
            if _is_gpu_disallowed_on_cfg(eff_cfg, g):
                return (
                    "forbidden_gpu" if g in eff_cfg.forbid_gpus else "gpu_not_allowed",
                    f"GPU {g} in cmd is no longer allowed on node {eff_cfg.node_id!r} after fleet config reload",
                )
        for g in _extract_gpu_indices_from_env(job.env):
            if _is_gpu_disallowed_on_cfg(eff_cfg, g):
                return (
                    "forbidden_gpu" if g in eff_cfg.forbid_gpus else "gpu_not_allowed",
                    f"GPU {g} in CUDA_VISIBLE_DEVICES is no longer allowed on node {eff_cfg.node_id!r} after fleet config reload",
                )
        return None

    def _acquire_pool_slot(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> bool:
        rt = self._get_node_runtime(cfg.node_id)
        gpu_slot_key = int(job.gpu_index) if job.gpu_index is not None else -1
        preferred_order: list[int] = []
        if job.pool == "gpu_exec" and job.auto_gpu:
            base_cands = self._effective_gpu_candidates(cfg, job)
            preferred_order = self._preferred_local_gpu_order(cfg, base_cands)
        deadline = time.monotonic() + max(0.0, job.timeout_sec)
        acquired_auto_gpu: int | None = None
        with rt.cond:
            while not job.cancel_event.is_set():
                if time.monotonic() >= deadline:
                    with job.updated_cond:
                        if not job.cancel_reason:
                            job.cancel_reason = f"timeout waiting in queue after {job.timeout_sec:.1f}s"
                        job.cancel_event.set()
                    break
                if job.pool == "cpu_build":
                    with self._lock:
                        cur_cfg = self._nodes.get(job.node)
                    eff_cfg = cur_cfg if cur_cfg is not None else cfg
                    bad_live = self._revalidate_job_against_live_cfg(eff_cfg, job)
                    if bad_live is not None:
                        with job.updated_cond:
                            if not job.cancel_reason:
                                job.cancel_reason = bad_live[1]
                            job.cancel_event.set()
                        break
                    if (
                        len(rt.cpu_running) < eff_cfg.cpu_build_limit
                        and rt.cpu_queue
                        and rt.cpu_queue[0] == job.id
                    ):
                        rt.cpu_queue.popleft()
                        rt.cpu_running.append(job.id)
                        return True
                elif job.auto_gpu:
                    with self._lock:
                        cur_cfg = self._nodes.get(job.node)
                    eff_cfg = cur_cfg if cur_cfg is not None else cfg
                    active_preferred = [
                        g for g in preferred_order if not _is_gpu_disallowed_on_cfg(eff_cfg, g)
                    ]
                    if not active_preferred:
                        with job.updated_cond:
                            if not job.cancel_reason:
                                job.cancel_reason = (
                                    f"no eligible GPU remaining on node {job.node!r} "
                                    f"after fleet config reload"
                                )
                            job.cancel_event.set()
                        break
                    if job.id in rt.gpu_queue:
                        free_slots = [g for g in active_preferred if g not in rt.gpu_running_by_idx]
                        if free_slots:
                            idx_in_q = list(rt.gpu_queue).index(job.id)
                            earlier_explicit_slots: set[int] = set()
                            blocked_by_earlier_auto = False
                            for earlier_id in list(rt.gpu_queue)[:idx_in_q]:
                                earlier_rec = self._jobs.get(earlier_id)
                                if earlier_rec is None:
                                    continue
                                if earlier_rec.auto_gpu:
                                    e_cands = (
                                        set(earlier_rec.auto_gpu_candidates)
                                        if earlier_rec.auto_gpu_candidates
                                        else set(active_preferred)
                                    )
                                    if any(g in e_cands for g in free_slots):
                                        blocked_by_earlier_auto = True
                                        break
                                elif earlier_rec.gpu_index is not None:
                                    earlier_explicit_slots.add(int(earlier_rec.gpu_index))
                            if not blocked_by_earlier_auto:
                                usable_slots = [g for g in free_slots if g not in earlier_explicit_slots]
                                if usable_slots:
                                    chosen = usable_slots[0]
                                    rt.gpu_queue.remove(job.id)
                                    rt.gpu_running_by_idx[chosen] = job.id
                                    with job.updated_cond:
                                        job.gpu_index = chosen
                                    acquired_auto_gpu = chosen
                                    break
                else:
                    if job.pool == "gpu_exec" and job.gpu_index is not None:
                        with self._lock:
                            cur_cfg = self._nodes.get(job.node)
                        eff_cfg = cur_cfg if cur_cfg is not None else cfg
                        if _is_gpu_disallowed_on_cfg(eff_cfg, job.gpu_index):
                            with job.updated_cond:
                                if not job.cancel_reason:
                                    job.cancel_reason = (
                                        f"GPU {job.gpu_index} is no longer allowed on node "
                                        f"{job.node!r} after fleet config reload"
                                    )
                                job.cancel_event.set()
                            break
                    if (
                        gpu_slot_key not in rt.gpu_running_by_idx
                        and rt.gpu_queue
                        and rt.gpu_queue[0] == job.id
                    ):
                        rt.gpu_queue.popleft()
                        rt.gpu_running_by_idx[gpu_slot_key] = job.id
                        return True
                    # Allow a waiter for a *different* GPU index to proceed if nobody ahead wants it.
                    if gpu_slot_key not in rt.gpu_running_by_idx and job.id in rt.gpu_queue:
                        idx_in_q = list(rt.gpu_queue).index(job.id)
                        blocked_by_earlier = False
                        for earlier_id in list(rt.gpu_queue)[:idx_in_q]:
                            earlier_rec = self._jobs.get(earlier_id)
                            if earlier_rec is None:
                                continue
                            if earlier_rec.auto_gpu:
                                if gpu_slot_key in earlier_rec.auto_gpu_candidates:
                                    blocked_by_earlier = True
                                    break
                            else:
                                earlier_slot = int(earlier_rec.gpu_index) if earlier_rec.gpu_index is not None else -1
                                if earlier_slot == gpu_slot_key:
                                    blocked_by_earlier = True
                                    break
                        if not blocked_by_earlier:
                            rt.gpu_queue.remove(job.id)
                            rt.gpu_running_by_idx[gpu_slot_key] = job.id
                            return True
                rt.cond.wait(timeout=0.1)

            if acquired_auto_gpu is None:
                # Cancelled or timed out while queued
                try:
                    if job.pool == "cpu_build":
                        rt.cpu_queue.remove(job.id)
                    else:
                        rt.gpu_queue.remove(job.id)
                except ValueError:
                    pass
                rt.cond.notify_all()
                return False
        self._persist_job(job)
        self._notify_change()
        return True

    def _release_pool_slot(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> None:
        rt = self._get_node_runtime(cfg.node_id)
        gpu_slot_key = int(job.gpu_index) if job.gpu_index is not None else -1
        with rt.cond:
            if job.pool == "cpu_build":
                if job.id in rt.cpu_running:
                    rt.cpu_running.remove(job.id)
            else:
                if rt.gpu_running_by_idx.get(gpu_slot_key) == job.id:
                    rt.gpu_running_by_idx.pop(gpu_slot_key, None)
            rt.cond.notify_all()

    def _stream_proc_output(
        self,
        job: _FleetJobRecord,
        proc: subprocess.Popen[bytes],
        *,
        strip_pgid_marker: bool = False,
        strip_exit_marker: bool = False,
        strip_already_started_marker: bool = False,
        stream_state: dict[str, Any] | None = None,
    ) -> int | None:
        parsed_exit: int | None = None
        stdout = proc.stdout
        if stdout is None:
            return None
        while True:
            line = stdout.readline()
            if not line:
                break
            text_line = line.decode("utf-8", errors="replace")
            stripped = text_line.strip()
            if strip_already_started_marker and stripped == _ALREADY_STARTED_MARKER:
                if stream_state is not None:
                    stream_state["already_started"] = True
                continue
            if strip_pgid_marker:
                pgid = parse_pgid_marker(text_line)
                if pgid is not None:
                    with job.updated_cond:
                        job.remote_pgid = pgid
                    self._persist_job(job)
                    continue
            if strip_exit_marker and stripped.startswith(_COLAB_EXIT_MARKER):
                raw_rc = stripped[len(_COLAB_EXIT_MARKER):].strip()
                if raw_rc.lstrip("-").isdigit():
                    parsed_exit = int(raw_rc)
                continue
            self._append_log(job, line)
        return parsed_exit

    @staticmethod
    def _acquire_lock_with_cancel(
        lock: threading.Lock,
        *,
        deadline: float,
        cancel_event: threading.Event | None = None,
        poll_sec: float = 0.05,
    ) -> bool:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            if lock.acquire(timeout=min(poll_sec, rem)):
                return True

    def _stream_colab_proc_with_deadline(
        self,
        job: _FleetJobRecord,
        proc: subprocess.Popen[bytes],
        *,
        tracked: TrackedProc,
        input_bytes: bytes,
        deadline: float,
        startup_deadline: float | None = None,
        exec_timeout_sec: float | None = None,
        poll_sec: float = 0.05,
        attempt_meta: dict[str, Any] | None = None,
    ) -> tuple[int | None, int]:
        """Write stdin and stream stdout from a Colab client child with hard deadline.

        Terminates the entire child process group immediately via ``tracked``
        when ``job.cancel_event`` is set, ``deadline`` expires, or
        ``startup_deadline`` expires before ``__RP_START__`` arrives.
        When ``exec_timeout_sec`` is provided, ``deadline`` is re-anchored to
        ``time.monotonic() + exec_timeout_sec`` once ``__RP_START__`` arrives
        so transport startup latency does not starve the remote watchdog.
        """
        parsed_exit: int | None = None
        tail_buf = bytearray()
        sel = selectors.DefaultSelector()
        stdin_view = memoryview(input_bytes) if input_bytes else None
        stdin_sent = 0
        line_buf = b""
        saw_start_local = False

        def _handle_line(raw_line: bytes) -> None:
            nonlocal parsed_exit, saw_start_local, deadline
            text_line = raw_line.decode("utf-8", errors="replace")
            stripped = text_line.strip()
            if stripped == _COLAB_START_MARKER:
                if not saw_start_local:
                    saw_start_local = True
                    if exec_timeout_sec is not None:
                        deadline = time.monotonic() + max(0.0, float(exec_timeout_sec))
                        with job.updated_cond:
                            job.exec_started_at = time.time()
                if attempt_meta is not None:
                    attempt_meta["saw_start"] = True
                return
            if stripped == _COLAB_ALREADY_STARTED_MARKER:
                if attempt_meta is not None:
                    attempt_meta["already_started"] = True
                return
            pgid = parse_pgid_marker(text_line)
            if pgid is not None:
                with job.updated_cond:
                    job.remote_pgid = pgid
                self._persist_job(job)
                return
            if stripped.startswith(_COLAB_REMOTE_TIMEOUT_MARKER):
                raw_el = stripped[len(_COLAB_REMOTE_TIMEOUT_MARKER):].strip()
                if attempt_meta is not None:
                    try:
                        attempt_meta["remote_timeout_elapsed"] = float(raw_el)
                    except ValueError:
                        attempt_meta["remote_timeout_elapsed"] = -1.0
                return
            if stripped.startswith(_COLAB_EXIT_MARKER):
                raw_rc = stripped[len(_COLAB_EXIT_MARKER):].strip()
                if raw_rc.lstrip("-").isdigit():
                    parsed_exit = int(raw_rc)
                return
            if attempt_meta is not None:
                tail_buf.extend(raw_line)
                if len(tail_buf) > _COLAB_ERROR_TAIL_BYTES:
                    del tail_buf[: len(tail_buf) - _COLAB_ERROR_TAIL_BYTES]
            self._append_log(job, raw_line)

        def _abort_for_timeout() -> None:
            if attempt_meta is not None:
                attempt_meta["local_timed_out"] = True
            with job.updated_cond:
                if not job.cancel_reason:
                    job.cancel_reason = (
                        f"colab_local_timeout: local colab exec deadline expired after "
                        f"{job.timeout_sec:.1f}s without remote timeout marker "
                        f"(kernel may be wedged or tunnel unreachable)"
                    )
                job.cancel_event.set()
                job.updated_cond.notify_all()
            tracked.terminate(timeout_sec=self._reap_grace_sec)
            job.reaped = True

        def _abort_for_startup_timeout() -> None:
            if attempt_meta is not None:
                attempt_meta["startup_timed_out"] = True
            tracked.terminate(timeout_sec=self._reap_grace_sec)
            job.reaped = True

        try:
            if proc.stdin is not None:
                if stdin_view is None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                else:
                    try:
                        os.set_blocking(proc.stdin.fileno(), False)
                        sel.register(proc.stdin, selectors.EVENT_WRITE, "stdin")
                    except (OSError, ValueError):
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass

            if proc.stdout is not None:
                try:
                    os.set_blocking(proc.stdout.fileno(), False)
                    sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
                except (OSError, ValueError):
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass

            while True:
                if job.cancel_event.is_set():
                    tracked.terminate(timeout_sec=self._reap_grace_sec)
                    job.reaped = True
                    break

                now_m = time.monotonic()
                rem = deadline - now_m
                if rem <= 0:
                    _abort_for_timeout()
                    break

                if not saw_start_local and startup_deadline is not None:
                    rem_startup = startup_deadline - now_m
                    if rem_startup <= 0:
                        _abort_for_startup_timeout()
                        break
                    rem = min(rem, rem_startup)

                if not sel.get_map():
                    rc = tracked.poll()
                    if rc is not None:
                        break
                    job.cancel_event.wait(timeout=min(poll_sec, max(0.005, rem)))
                    continue

                events = sel.select(timeout=min(poll_sec, max(0.005, rem)))
                for key, _mask in events:
                    tag = key.data
                    pipe = key.fileobj
                    if tag == "stdin":
                        assert stdin_view is not None
                        try:
                            n = os.write(pipe.fileno(), stdin_view[stdin_sent: stdin_sent + 65536])
                            stdin_sent += n
                        except BlockingIOError:
                            continue
                        except (BrokenPipeError, OSError, ValueError):
                            try:
                                sel.unregister(pipe)
                            except KeyError:
                                pass
                            try:
                                pipe.close()
                            except OSError:
                                pass
                            continue
                        if stdin_sent >= len(stdin_view):
                            try:
                                sel.unregister(pipe)
                            except KeyError:
                                pass
                            try:
                                pipe.close()
                            except OSError:
                                pass
                    else:
                        try:
                            chunk = os.read(pipe.fileno(), 65536)
                        except BlockingIOError:
                            continue
                        except (OSError, ValueError):
                            chunk = b""
                        if not chunk:
                            if line_buf:
                                _handle_line(line_buf)
                                line_buf = b""
                            try:
                                sel.unregister(pipe)
                            except KeyError:
                                pass
                            try:
                                pipe.close()
                            except OSError:
                                pass
                        else:
                            line_buf += chunk
                            while True:
                                nl = line_buf.find(b"\n")
                                if nl < 0:
                                    break
                                raw_line = line_buf[: nl + 1]
                                line_buf = line_buf[nl + 1:]
                                _handle_line(raw_line)
        finally:
            for key in list(sel.get_map().values()):
                try:
                    sel.unregister(key.fileobj)
                except KeyError:
                    pass
            sel.close()
            if line_buf:
                _handle_line(line_buf)

        rc = tracked.poll()
        if rc is None:
            tracked.terminate(timeout_sec=self._reap_grace_sec)
            job.reaped = True
            rc = tracked.poll()
        if attempt_meta is not None:
            attempt_meta["error_tail"] = bytes(tail_buf).decode("utf-8", errors="replace")
        return parsed_exit, int(rc if rc is not None else -1)

    def _run_job_thread(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> None:
        acquired = False
        try:
            acquired = self._acquire_pool_slot(cfg, job)
            if not acquired:
                reason = job.cancel_reason or "cancelled while queued"
                status = "timeout" if reason.startswith("timeout") else "cancelled"
                self._set_job_status(job, status, error=reason, finished=True)
                return

            if cfg.transport == "colab":
                c_mode, c_spec = self._resolve_colab_ssh_spec(cfg)
                if c_mode == "ssh" and c_spec is not None:
                    self._set_job_status(job, "running", started=True)
                    self._exec_colab_ssh(cfg, job, c_spec)
                    return
                if c_mode == "error" and c_spec is not None:
                    self._set_job_status(job, "running", started=True)
                    self._set_job_status(
                        job,
                        "failed",
                        error=str(c_spec.get("error") or "colab ssh configuration error"),
                        exit_code=127,
                        finished=True,
                    )
                    return
                with job.updated_cond:
                    job.waiting_for_lock = True
                    job.lock_wait_started_at = time.time()
            self._set_job_status(job, "running", started=True)
            if cfg.transport == "local":
                self._exec_local(cfg, job)
            elif cfg.transport == "ssh":
                self._exec_ssh(cfg, job)
            elif cfg.transport == "colab":
                self._exec_colab(cfg, job)
            else:
                self._set_job_status(
                    job,
                    "failed",
                    error=f"Unsupported transport: {cfg.transport}",
                    exit_code=127,
                    finished=True,
                )
        except Exception as exc:
            if job.status not in TERMINAL_STATUSES:
                if cfg.transport == "colab":
                    now_err = time.monotonic()
                    q_wait = max(0.0, now_err - job.created_mono)
                    self._append_log(
                        job,
                        (
                            f"[fleet] colab termination diagnostic: "
                            f"reason=unexpected_error "
                            f"queue_wait_s={q_wait:.2f} "
                            f"attempt_count=0 "
                            f"exec_elapsed_s=0.00 "
                            f"rc=1\n"
                        ).encode("utf-8"),
                    )
                self._set_job_status(
                    job,
                    "failed",
                    error=str(exc),
                    exit_code=1,
                    finished=True,
                )
        finally:
            if acquired:
                self._release_pool_slot(cfg, job)

    def _exec_local(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> None:
        lease_id = ""
        gpu_mgr = self._effective_gpu_manager()
        final_status: tuple[str, str | None, int | None] | None = None
        try:
            with self._lock:
                live_cfg = self._nodes.get(job.node)
            eff_cfg_init = live_cfg if live_cfg is not None else cfg
            if job.pool == "gpu_exec" and eff_cfg_init.gpu_mode == "held":
                deadline = time.monotonic() + job.timeout_sec
                tried_busy_gpus: set[int] = set()
                while not job.cancel_event.is_set():
                    cur_gpu = job.gpu_index
                    with self._lock:
                        live_cfg = self._nodes.get(job.node)
                    eff_cfg = live_cfg if live_cfg is not None else cfg
                    if cur_gpu is not None:
                        if _is_gpu_disallowed_on_cfg(eff_cfg, cur_gpu):
                            if job.auto_gpu:
                                tried_busy_gpus.add(int(cur_gpu))
                                swapped = self._try_switch_auto_gpu_slot(eff_cfg, job, exclude=tried_busy_gpus)
                                if swapped is not None:
                                    self._persist_job(job)
                                    self._notify_change()
                                    continue
                            final_status = (
                                "cancelled",
                                f"GPU {cur_gpu} is no longer allowed on node {job.node!r} after fleet config reload",
                                None,
                            )
                            return
                    elif eff_cfg.gpu_mode == "held" and not eff_cfg.configured_gpu_indices():
                        final_status = (
                            "cancelled",
                            f"Node {job.node!r} has gpu_mode='held' with no allowed GPUs after fleet config reload",
                            None,
                        )
                        return
                    res = gpu_mgr.acquire_lease(
                        gpu_index=cur_gpu,
                        owner_pid=os.getpid(),
                        label=job.label,
                        worktree=job.worktree,
                        held_only=True,
                        rehold_on_release=True,
                        on_change=self._on_change,
                    )
                    if res.get("ok"):
                        lease_id = str(res.get("lease_id") or "")
                        with job.updated_cond:
                            job.lease_id = lease_id
                        self._persist_job(job)
                        break
                    reason = str(res.get("reason") or "")
                    if reason not in ("busy", "no_held_gpu", "numa_busy"):
                        final_status = (
                            "failed",
                            str(res.get("error") or f"GPU lease acquire failed: {reason}"),
                            1,
                        )
                        return
                    if job.auto_gpu and cur_gpu is not None:
                        tried_busy_gpus.add(int(cur_gpu))
                        swapped = self._try_switch_auto_gpu_slot(eff_cfg, job, exclude=tried_busy_gpus)
                        if swapped is not None:
                            self._persist_job(job)
                            self._notify_change()
                            continue
                        tried_busy_gpus.clear()
                    if time.monotonic() >= deadline:
                        final_status = (
                            "timeout",
                            f"timeout waiting for local GPU lease ({reason})",
                            None,
                        )
                        return
                    job.cancel_event.wait(timeout=0.2)

                if job.cancel_event.is_set():
                    reason = job.cancel_reason or "cancelled"
                    status = "timeout" if reason.startswith("timeout") else "cancelled"
                    final_status = (status, reason, None)
                    return

            # Final live-config revalidation across BOTH cpu_build and gpu_exec (cmd/env/gpu)
            with self._lock:
                final_live_cfg = self._nodes.get(job.node)
            final_eff_cfg = final_live_cfg if final_live_cfg is not None else cfg
            bad_live = self._revalidate_job_against_live_cfg(final_eff_cfg, job)
            if bad_live is not None:
                final_status = ("cancelled", bad_live[1], None)
                return

            env = dict(os.environ)
            gpu_str = str(job.gpu_index) if job.gpu_index is not None else ""
            for k, v in job.env.items():
                if gpu_str and "{gpu}" in v:
                    env[k] = v.replace("{gpu}", gpu_str)
                else:
                    env[k] = v
            if job.pool == "gpu_exec" and job.gpu_index is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(job.gpu_index)
            cwd = job.cwd if (job.cwd and os.path.isdir(job.cwd)) else None
            preexec = _make_linux_pdeathsig_preexec(os.getpid()) if os.name == "posix" else None
            proc = subprocess.Popen(
                job.cmd,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                preexec_fn=preexec,
            )
            with job.updated_cond:
                job.proc = proc
                job.local_pid = proc.pid
            self._persist_job(job)

            if job.cancel_event.is_set():
                _terminate_process_group(proc, timeout_sec=self._reap_grace_sec)
                job.reaped = True

            self._stream_proc_output(job, proc)
            rc = proc.wait()
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            with job.updated_cond:
                job.proc = None

            if job.cancel_event.is_set():
                reason = job.cancel_reason or "cancelled"
                status = "timeout" if reason.startswith("timeout") else "cancelled"
                final_status = (status, reason, rc)
            elif rc == 0:
                final_status = ("succeeded", None, 0)
            else:
                final_status = ("failed", None, rc)
        finally:
            with job.updated_cond:
                cur_proc = job.proc
                job.proc = None
            if cur_proc is not None and cur_proc.stdout is not None:
                try:
                    cur_proc.stdout.close()
                except OSError:
                    pass
            if lease_id:
                try:
                    gpu_mgr.release_lease(lease_id, on_change=self._on_change)
                except Exception:
                    pass
            if final_status is not None:
                st, err_msg, exit_c = final_status
                self._set_job_status(job, st, error=err_msg, exit_code=exit_c, finished=True)

    def _expand_remote_cmd(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> list[str]:
        with self._lock:
            live_cfg = self._nodes.get(job.node)
        eff_cfg = live_cfg if live_cfg is not None else cfg
        bad_live = self._revalidate_job_against_live_cfg(eff_cfg, job)
        if bad_live is not None:
            raise FleetValidationError(
                bad_live[1],
                status_code=400,
                reason=bad_live[0],
            )
        if job.pool != "gpu_exec" or not eff_cfg.gpu_lease_cmd:
            return list(job.cmd)
        ctx = {
            "python_bin": eff_cfg.python_bin or "python3",
            "worktree": job.worktree or job.cwd or eff_cfg.repo_root,
            "repo_root": eff_cfg.repo_root,
            "cuda_home": eff_cfg.cuda_home,
            "gpu": str(job.gpu_index if job.gpu_index is not None else 0),
            "label": job.label or job.id,
            "cwd": job.cwd,
        }
        prefix = [_expand_template(tok, ctx) for tok in eff_cfg.gpu_lease_cmd]
        bad_flag = _check_forbidden_flags(prefix, eff_cfg.forbid_flags)
        if bad_flag:
            raise FleetValidationError(
                f"Forbidden flag {bad_flag!r} in expanded gpu_lease_cmd for node {eff_cfg.node_id!r}",
                status_code=400,
                reason="forbidden_flag",
            )
        for g in _extract_gpu_indices_from_cmd(prefix):
            if g in eff_cfg.forbid_gpus:
                raise FleetValidationError(
                    f"GPU {g} in expanded gpu_lease_cmd is forbidden on node {eff_cfg.node_id!r}",
                    status_code=400,
                    reason="forbidden_gpu",
                )
            if _is_gpu_disallowed_on_cfg(eff_cfg, g):
                raise FleetValidationError(
                    f"GPU {g} in expanded gpu_lease_cmd is not in allowed gpu_indices "
                    f"{eff_cfg.configured_gpu_indices()} on node {eff_cfg.node_id!r}",
                    status_code=400,
                    reason="gpu_not_allowed",
                )
        return [*prefix, *job.cmd]

    def _ensure_ssh_master(
        self,
        ssh_target: str,
        *,
        timeout_sec: float | None = None,
        warm_timeout_sec: float = 15.0,
        connect_timeout_sec: int | None = None,
        cancel_event: threading.Event | None = None,
        proc_tracker: SyncProcTracker | None = None,
        extra_ssh_options: list[str] | tuple[str, ...] | None = None,
        env: dict[str, str] | None = None,
        colab_session: str = "",
        stop_ref_mono: float | None = None,
        expected_cuda_arch: str = "",
    ) -> tuple[bool, str, str]:
        """Warm ControlMaster with DEVNULL stdio so piped job/sync subprocesses never become the master.

        Returns ``(ok, guard_reason, guard_error)``. For Colab GPU sessions,
        enforces fail-closed pre-connect and post-connect guards so an expired
        or downgraded ``accelerator=NONE`` runtime never silently stays alive.
        """
        if cancel_event is not None and cancel_event.is_set():
            return (False, "", "")
        if timeout_sec is not None and timeout_sec <= 0:
            return (False, "", "")
        if colab_session and (
            _is_session_stopping(colab_session)
            or (stop_ref_mono is not None and _session_stopped_at(colab_session) >= stop_ref_mono)
        ):
            return (False, "", "")
        warm_lock = self._get_ssh_warm_lock(ssh_target)
        cap_sec = min(float(warm_timeout_sec), float(timeout_sec)) if timeout_sec is not None else float(warm_timeout_sec)
        lock_deadline = time.monotonic() + max(0.05, cap_sec)
        if not self._acquire_lock_with_cancel(warm_lock, deadline=lock_deadline, cancel_event=cancel_event):
            return (False, "", "")
        try:
            if colab_session and (
                _is_session_stopping(colab_session)
                or (stop_ref_mono is not None and _session_stopped_at(colab_session) >= stop_ref_mono)
            ):
                return (False, "", "")
            before_state: dict[str, Any] | None = None
            obs_gpu = ""
            if colab_session:
                guard_ok, guard_reason, guard_err, before_state = self._check_colab_ssh_gpu_guard(
                    colab_session,
                    expected_cuda_arch=expected_cuda_arch,
                )
                obs_gpu = self._get_observed_colab_gpu(colab_session)
                if not guard_ok:
                    try:
                        close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                    except Exception:
                        pass
                    with self._lock:
                        self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                    return (False, guard_reason, guard_err)
            with self._lock:
                cached = self._ssh_status_cache.get(ssh_target)
            if cached is not None and cached[1] == "alive" and (time.monotonic() - cached[0]) < self._ssh_status_ttl_sec:
                return (True, "", "")
            rem_timeout = lock_deadline - time.monotonic()
            if rem_timeout <= 0:
                return (False, "", "")
            kwargs: dict[str, Any] = {
                "control_dir": self._ssh_control_dir,
                "timeout_sec": min(float(warm_timeout_sec), rem_timeout),
            }
            if connect_timeout_sec is not None:
                kwargs["connect_timeout_sec"] = int(connect_timeout_sec)
            if cancel_event is not None:
                kwargs["cancel_event"] = cancel_event
            if proc_tracker is not None:
                kwargs["proc_tracker"] = proc_tracker
            if extra_ssh_options:
                kwargs["extra_ssh_options"] = list(extra_ssh_options)
            if env is not None:
                kwargs["env"] = env
            if colab_session:
                def _pre_retry_guard() -> bool:
                    cur_after = self._read_colab_session_state(colab_session)
                    retry_ok, _rr, _re = evaluate_colab_post_connect_guard(
                        colab_session,
                        expected_cuda_arch=expected_cuda_arch,
                        before_state=before_state,
                        after_state=cur_after,
                        observed_gpu_accelerator=obs_gpu,
                    )
                    return retry_ok

                kwargs["pre_retry_check"] = _pre_retry_guard
            ok = bool(call_with_supported_kwargs(self._ssh_master_warmer, ssh_target, **kwargs))
            if colab_session:
                after_state = self._read_colab_session_state(colab_session)
                post_ok, post_reason, post_err = evaluate_colab_post_connect_guard(
                    colab_session,
                    expected_cuda_arch=expected_cuda_arch,
                    before_state=before_state,
                    after_state=after_state,
                    observed_gpu_accelerator=obs_gpu,
                )
                if not post_ok:
                    try:
                        close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                    except Exception:
                        pass
                    with self._lock:
                        self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                    return (False, post_reason, post_err)
            if cancel_event is not None and cancel_event.is_set():
                return (False, "", "")
            with self._lock:
                self._ssh_status_cache[ssh_target] = (time.monotonic(), "alive" if ok else "down")
            return (ok, "", "")
        except Exception:
            return (False, "", "")
        finally:
            warm_lock.release()

    def _exec_ssh(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> None:
        if not cfg.ssh_target:
            self._set_job_status(
                job,
                "failed",
                error=f"SSH node {cfg.node_id!r} missing ssh_target",
                exit_code=127,
                finished=True,
            )
            return

        with job.updated_cond:
            job.effective_transport = "ssh"
            job.ssh_target = cfg.ssh_target
        self._persist_job(job)

        full_cmd = self._expand_remote_cmd(cfg, job)
        remote_script = build_remote_pgid_launcher(
            job.id,
            full_cmd,
            cwd=job.cwd or None,
            env=job.env or None,
        )
        rc = 1
        for attempt in range(2):
            if job.cancel_event.is_set():
                break
            self._ensure_ssh_master(cfg.ssh_target)
            argv = [
                *build_ssh_base_argv(cfg.ssh_target, control_dir=self._ssh_control_dir),
                remote_script,
            ]
            preexec = _make_linux_pdeathsig_preexec(os.getpid()) if os.name == "posix" else None
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                preexec_fn=preexec,
            )
            with job.updated_cond:
                job.proc = proc
                job.local_pid = proc.pid
            self._persist_job(job)

            if job.cancel_event.is_set():
                _terminate_process_group(proc, timeout_sec=self._reap_grace_sec)
                job.reaped = True

            self._stream_proc_output(job, proc, strip_pgid_marker=True)
            rc = proc.wait()
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            with job.updated_cond:
                job.proc = None

            if rc == 255 and attempt == 0 and not job.cancel_event.is_set():
                close_ssh_master(cfg.ssh_target, control_dir=self._ssh_control_dir)
                with self._lock:
                    self._ssh_status_cache.pop(cfg.ssh_target, None)
                continue
            break

        with self._lock:
            self._ssh_status_cache[cfg.ssh_target] = (
                time.monotonic(),
                "down" if rc == 255 else "alive",
            )

        if job.cancel_event.is_set():
            if not job.remote_reaped:
                with job.updated_cond:
                    cur_pgid = job.remote_pgid
                    attempted = job.remote_reap_attempted
                    attempted_pgid = job.remote_reap_attempted_pgid
                    got_no_pgid = job.remote_reap_got_no_pgid
                if (not attempted) or got_no_pgid or (cur_pgid is not None and attempted_pgid != cur_pgid):
                    self._reap_remote_for_job(
                        job,
                        reason=job.cancel_reason or "cancelled",
                        remote_pgid=cur_pgid,
                        ssh_target_override=cfg.ssh_target,
                    )
            reason = job.cancel_reason or "cancelled"
            status = "timeout" if reason.startswith("timeout") else "cancelled"
            self._set_job_status(job, status, error=reason, exit_code=rc, finished=True)
        elif rc == 0:
            self._set_job_status(job, "succeeded", exit_code=0, finished=True)
        else:
            self._set_job_status(job, "failed", exit_code=rc, finished=True)

    def _exec_colab_ssh(
        self,
        cfg: FleetNodeConfig,
        job: _FleetJobRecord,
        spec: dict[str, Any],
    ) -> None:
        """Execute a Colab job over multiplexed OpenSSH ``ControlMaster`` + ``setsid -w``.

        Bypasses Jupyter's single kernel completely so ``cpu_build`` jobs do not
        need the kernel mutex and never wedge Jupyter, while ``gpu_exec`` jobs
        still hold ``default_gpu_lock_dir()`` ``fcntl.flock`` + ``.meta.json`` for
        ``ColabKeepaliveManager`` coordination.
        """
        session = str(spec["session"])
        ssh_target = str(spec["ssh_target"])
        extra_opts = list(spec["extra_ssh_options"])
        colab_env = self._colab_env_builder()

        with job.updated_cond:
            job.effective_transport = "colab_ssh"
            job.ssh_target = ssh_target
            job.ssh_extra_options = tuple(extra_opts)
            job.ssh_env = colab_env

        flock_guard: _ColabFlockGuard | None = None
        effective_queue_timeout = (
            job.queue_timeout_sec
            if job.queue_timeout_sec is not None
            else max(job.timeout_sec, DEFAULT_COLAB_QUEUE_TIMEOUT_SEC)
        )
        queue_deadline = time.monotonic() + max(0.0, effective_queue_timeout)
        final_status: tuple[str, str | None, int | None] | None = None
        try:
            if job.pool == "gpu_exec":
                with job.updated_cond:
                    job.waiting_for_lock = True
                    job.lock_wait_started_at = time.time()
                flock_guard = _ColabFlockGuard(
                    self._effective_colab_lock_dir(),
                    session,
                    {
                        "command": " ".join(job.cmd)[:240],
                        "label": job.label,
                        "worktree": job.worktree,
                        "job_id": job.id,
                    },
                )
                ok = flock_guard.acquire_wait(
                    cancel_event=job.cancel_event,
                    deadline=queue_deadline,
                )
                if not ok:
                    reason = (
                        job.cancel_reason
                        or f"timeout waiting for Colab GPU flock after {effective_queue_timeout:.1f}s"
                    )
                    status = (
                        "timeout"
                        if (not job.cancel_event.is_set() or reason.startswith("timeout"))
                        else "cancelled"
                    )
                    final_status = (status, reason, None)
                    return

            exec_start_mono = time.monotonic()
            exec_deadline = exec_start_mono + job.timeout_sec
            with job.updated_cond:
                job.waiting_for_lock = False
                job.exec_started_at = time.time()

            full_cmd = self._expand_remote_cmd(cfg, job)
            remote_script = build_remote_pgid_launcher(
                job.id,
                full_cmd,
                cwd=job.cwd or None,
                env=job.env or None,
                started_guard=True,
            )

            def _cleanup_attempt(p: subprocess.Popen[bytes] | None, pe: TrackedProc | None) -> None:
                if p is not None:
                    if pe is not None:
                        try:
                            pe.cleanup_if_alive(timeout_sec=self._reap_grace_sec)
                            job.reaped = True
                        except Exception:
                            pass
                        with pe.lock:
                            pe.unregistered = True
                    else:
                        try:
                            terminate_session_group(
                                p,
                                timeout_sec=self._reap_grace_sec,
                                allow_reaped_pgid=True,
                            )
                            job.reaped = True
                        except Exception:
                            pass
                    _unregister_own_colab_pid(p.pid)
                    if p.stdout is not None:
                        try:
                            p.stdout.close()
                        except OSError:
                            pass
                    with self._lock:
                        sess_map = self._colab_procs.get(session)
                        if sess_map is not None:
                            sess_map.pop(job.id, None)
                            if not sess_map:
                                self._colab_procs.pop(session, None)
                with job.updated_cond:
                    job.proc = None
                    job.proc_entry = None

            rc = 1
            ran_any_attempt = False
            saw_already_started = False
            for attempt in range(2):
                if job.cancel_event.is_set():
                    break
                if _is_session_stopping(session) or _session_stopped_at(session) >= job.created_mono:
                    reason = job.cancel_reason or f"Colab session {session} is stopping or stopped"
                    final_status = ("cancelled", reason, None)
                    return
                rem_exec = exec_deadline - time.monotonic()
                if rem_exec <= 0:
                    final_status = ("timeout", f"timeout after {job.timeout_sec:.1f}s", None)
                    return
                warm_ok, guard_reason, guard_err = self._ensure_ssh_master(
                    ssh_target,
                    timeout_sec=min(_COLAB_SSH_WARM_TIMEOUT_SEC, rem_exec),
                    warm_timeout_sec=_COLAB_SSH_WARM_TIMEOUT_SEC,
                    connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                    cancel_event=job.cancel_event,
                    extra_ssh_options=extra_opts,
                    env=colab_env,
                    colab_session=session,
                    stop_ref_mono=job.created_mono,
                    expected_cuda_arch=cfg.cuda_arch,
                )
                if guard_reason:
                    final_status = ("failed", guard_err, 127)
                    return
                if job.cancel_event.is_set():
                    break
                expects_gpu_now = bool(cfg.cuda_arch.strip() or self._get_observed_colab_gpu(session))
                if not warm_ok and expects_gpu_now:
                    final_status = (
                        "failed",
                        f"colab_ssh_warm_failed: failed to establish SSH ControlMaster for Colab GPU session "
                        f"{session!r}; refusing to invoke ProxyCommand directly.",
                        127,
                    )
                    return

                sess_lock = _get_session_lock(session)
                if not self._acquire_lock_with_cancel(
                    sess_lock,
                    deadline=exec_deadline,
                    cancel_event=job.cancel_event,
                ):
                    if job.cancel_event.is_set():
                        reason = job.cancel_reason or "cancelled"
                        status = "timeout" if reason.startswith("timeout") else "cancelled"
                        final_status = (status, reason, None)
                    else:
                        final_status = ("timeout", f"timeout waiting for Colab session lock ({session})", None)
                    return

                proc: subprocess.Popen[bytes] | None = None
                proc_entry: TrackedProc | None = None
                stream_state: dict[str, Any] = {"already_started": False}
                try:
                    try:
                        stopped_at = _session_stopped_at(session)
                        if _is_session_stopping(session) or stopped_at >= job.created_mono or job.cancel_event.is_set():
                            reason = job.cancel_reason or f"Colab session {session} is stopping or stopped"
                            final_status = ("cancelled", reason, None)
                            return
                        pre_ok, _pre_reason, pre_err, pre_exec_state = self._check_colab_ssh_gpu_guard(
                            session,
                            expected_cuda_arch=cfg.cuda_arch,
                        )
                        pre_exec_obs_gpu = self._get_observed_colab_gpu(session)
                        if not pre_ok:
                            try:
                                close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                            except Exception:
                                pass
                            with self._lock:
                                self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                            final_status = ("failed", pre_err, 127)
                            return
                        argv = [
                            *build_ssh_base_argv(
                                ssh_target,
                                control_dir=self._ssh_control_dir,
                                connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                                extra_ssh_options=extra_opts,
                            ),
                            remote_script,
                        ]
                        preexec = make_pdeathsig_preexec(os.getpid())
                        proc = subprocess.Popen(
                            argv,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            env=colab_env,
                            start_new_session=True,
                            preexec_fn=preexec,
                        )
                        ran_any_attempt = True
                        proc_entry = TrackedProc(proc)
                        _register_own_colab_pid(proc.pid)
                        with job.updated_cond:
                            job.proc = proc
                            job.proc_entry = proc_entry
                            job.local_pid = proc.pid
                        with self._lock:
                            self._colab_procs.setdefault(session, {})[job.id] = proc_entry
                    finally:
                        sess_lock.release()
                    self._persist_job(job)

                    if job.cancel_event.is_set():
                        proc_entry.terminate(timeout_sec=self._reap_grace_sec)
                        job.reaped = True

                    self._stream_proc_output(
                        job,
                        proc,
                        strip_pgid_marker=True,
                        strip_already_started_marker=True,
                        stream_state=stream_state,
                    )
                    rc = proc.wait()
                except Exception:
                    # Best-effort guarded remote reap if local streaming raised after spawn
                    if job.remote_pgid is not None or proc is not None:
                        self._reap_remote_for_job(
                            job,
                            reason="streaming error",
                            remote_pgid=job.remote_pgid,
                            timeout_sec=5.0,
                        )
                    raise
                finally:
                    _cleanup_attempt(proc, proc_entry)

                # Detect silent CPU downgrade / disappearance if OpenSSH re-invoked ProxyCommand
                # during the job subprocess itself (including when already_started triggered);
                # reap any started remote PGID while the master is still alive, then tear down.
                post_exec_state = self._read_colab_session_state(session)
                post_ok, post_reason, post_err = evaluate_colab_post_connect_guard(
                    session,
                    expected_cuda_arch=cfg.cuda_arch,
                    before_state=pre_exec_state,
                    after_state=post_exec_state,
                    observed_gpu_accelerator=pre_exec_obs_gpu,
                )
                if not post_ok:
                    if ran_any_attempt and (
                        job.remote_pgid is not None
                        or rc == 255
                        or bool(stream_state.get("already_started"))
                    ):
                        self._reap_remote_for_job(
                            job,
                            reason=post_reason,
                            remote_pgid=job.remote_pgid,
                            timeout_sec=5.0,
                        )
                    try:
                        close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                    except Exception:
                        pass
                    with self._lock:
                        self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                    final_status = ("failed", post_err, 127)
                    return

                if stream_state.get("already_started"):
                    saw_already_started = True
                    break

                # Retry once on pre-start SSH disconnect (rc=255) by tearing down the dead master socket.
                # Never blindly re-execute if remote_pgid was already emitted or remote .started exists.
                if (
                    rc == 255
                    and attempt == 0
                    and job.remote_pgid is None
                    and not job.cancel_event.is_set()
                    and not _is_session_stopping(session)
                    and _session_stopped_at(session) < job.created_mono
                ):
                    close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                    with self._lock:
                        self._ssh_status_cache.pop(ssh_target, None)
                    continue
                break

            # If SSH dropped after the remote command started (known remote_pgid or
            # atomic .started guard triggered on retry), best-effort guarded reap so
            # the orphaned remote process does not run indefinitely.
            if ran_any_attempt and (saw_already_started or rc == 255) and not job.cancel_event.is_set():
                self._reap_remote_for_job(
                    job,
                    reason="ssh disconnect after remote start",
                    remote_pgid=job.remote_pgid,
                    timeout_sec=5.0,
                )
            elif ran_any_attempt and job.cancel_event.is_set() and not job.remote_reaped:
                # Close the race where cancel_job ran before job.proc was assigned or
                # returned NO_PGID before the remote .pgid file / __RP_PGID__ marker appeared.
                with job.updated_cond:
                    cur_pgid = job.remote_pgid
                    attempted = job.remote_reap_attempted
                    attempted_pgid = job.remote_reap_attempted_pgid
                    got_no_pgid = job.remote_reap_got_no_pgid
                if (not attempted) or got_no_pgid or (cur_pgid is not None and attempted_pgid != cur_pgid):
                    self._reap_remote_for_job(
                        job,
                        reason=job.cancel_reason or "cancelled",
                        remote_pgid=cur_pgid,
                    )

            if ran_any_attempt and not job.cancel_event.is_set():
                if rc == 255 and job.remote_pgid is None and not saw_already_started:
                    with self._lock:
                        self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                elif rc != 255:
                    with self._lock:
                        self._ssh_status_cache[ssh_target] = (time.monotonic(), "alive")

            if job.cancel_event.is_set():
                reason = job.cancel_reason or "cancelled"
                status = "timeout" if reason.startswith("timeout") else "cancelled"
                final_status = (status, reason, rc)
            elif saw_already_started:
                final_status = (
                    "failed",
                    "Colab SSH dropped after remote payload had already started; skipped retry to avoid double execution",
                    rc if rc != 0 else 1,
                )
            elif rc == 0:
                final_status = ("succeeded", None, 0)
            else:
                final_status = ("failed", None, rc)
        finally:
            with job.updated_cond:
                job.waiting_for_lock = False
            if flock_guard is not None:
                flock_guard.release()
            if final_status is not None:
                st, err_msg, exit_c = final_status
                self._set_job_status(job, st, error=err_msg, exit_code=exit_c, finished=True)

    def _exec_colab(self, cfg: FleetNodeConfig, job: _FleetJobRecord) -> None:
        session = cfg.colab_session or cfg.node_id
        with job.updated_cond:
            job.effective_transport = "colab_exec"
            job.colab_session = session
        colab_bin = self._colab_bin_resolver()
        if not colab_bin:
            with job.updated_cond:
                job.waiting_for_lock = False
            q_wait = max(0.0, time.monotonic() - job.created_mono)
            self._append_log(
                job,
                (
                    f"[fleet] colab termination diagnostic: "
                    f"reason=colab_cli_not_found "
                    f"queue_wait_s={q_wait:.2f} "
                    f"attempt_count=0 "
                    f"exec_elapsed_s=0.00 "
                    f"rc=127\n"
                ).encode("utf-8"),
            )
            self._set_job_status(
                job,
                "failed",
                error="colab CLI not found",
                exit_code=127,
                finished=True,
            )
            return

        flock_guard: _ColabFlockGuard | None = None
        kernel_lock = self._get_colab_kernel_lock(session)
        kernel_acquired = False
        effective_queue_timeout = (
            job.queue_timeout_sec
            if job.queue_timeout_sec is not None
            else max(job.timeout_sec, DEFAULT_COLAB_QUEUE_TIMEOUT_SEC)
        )
        queue_deadline = time.monotonic() + max(0.0, effective_queue_timeout)
        final_status: tuple[str, str | None, int | None] | None = None
        termination_reason = "unknown"
        attempt_count = 0
        exec_start_mono: float | None = None
        queue_wait_s = 0.0
        with job.updated_cond:
            job.waiting_for_lock = True
            job.lock_wait_started_at = time.time()
        try:
            # 1. For gpu_exec, hold cross-process flock + .meta.json under default_gpu_lock_dir()
            #    so ColabKeepaliveManager skips this session in <1ms without deadlocking stop_colab_session().
            #    Wait time is bounded by queue_deadline, NOT job.timeout_sec.
            if job.pool == "gpu_exec":
                flock_guard = _ColabFlockGuard(
                    self._effective_colab_lock_dir(),
                    session,
                    {
                        "command": " ".join(job.cmd)[:240],
                        "label": job.label,
                        "worktree": job.worktree,
                        "job_id": job.id,
                    },
                )
                ok = flock_guard.acquire_wait(
                    cancel_event=job.cancel_event,
                    deadline=queue_deadline,
                )
                if not ok:
                    reason = (
                        job.cancel_reason
                        or f"timeout waiting for Colab GPU flock after {effective_queue_timeout:.1f}s"
                    )
                    status = "timeout" if (not job.cancel_event.is_set() or reason.startswith("timeout")) else "cancelled"
                    termination_reason = "colab_queue_timeout" if status == "timeout" else "cancelled"
                    final_status = (status, reason, None)
                    return

            # 2. Serialize all `colab exec` invocations per session via the Jupyter kernel mutex.
            #    Queue/mutex wait is bounded by queue_deadline; exec_deadline starts only AFTER acquisition.
            while not job.cancel_event.is_set():
                rem = queue_deadline - time.monotonic()
                if rem <= 0:
                    termination_reason = "colab_queue_timeout"
                    final_status = (
                        "timeout",
                        f"timeout waiting for Colab kernel mutex ({session}) after {effective_queue_timeout:.1f}s",
                        None,
                    )
                    return
                if kernel_lock.acquire(timeout=min(0.1, rem)):
                    kernel_acquired = True
                    break
            if not kernel_acquired:
                reason = job.cancel_reason or "cancelled"
                status = "timeout" if reason.startswith("timeout") else "cancelled"
                termination_reason = "colab_queue_timeout" if status == "timeout" else "cancelled"
                final_status = (status, reason, None)
                return

            exec_start_mono = time.monotonic()
            queue_wait_s = max(0.0, exec_start_mono - job.created_mono)
            exec_deadline = exec_start_mono + job.timeout_sec
            with job.updated_cond:
                job.waiting_for_lock = False
                job.exec_started_at = time.time()

            colab_env = self._colab_env_builder()

            def _cleanup_attempt(p: subprocess.Popen[bytes] | None, pe: TrackedProc | None) -> None:
                if p is not None:
                    if pe is not None:
                        try:
                            pe.cleanup_if_alive(timeout_sec=self._reap_grace_sec)
                            job.reaped = True
                        except Exception:
                            pass
                        with pe.lock:
                            pe.unregistered = True
                    else:
                        try:
                            terminate_session_group(
                                p,
                                timeout_sec=self._reap_grace_sec,
                                allow_reaped_pgid=True,
                            )
                            job.reaped = True
                        except Exception:
                            pass
                    _unregister_own_colab_pid(p.pid)
                    for pipe in (p.stdin, p.stdout):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                    with self._lock:
                        sess_map = self._colab_procs.get(session)
                        if sess_map is not None:
                            sess_map.pop(job.id, None)
                            if not sess_map:
                                self._colab_procs.pop(session, None)
                with job.updated_cond:
                    job.proc = None
                    job.proc_entry = None

            rc = -1
            already_started_err: str | None = None
            remote_timeout_err: str | None = None
            tunnel_unresponsive_err: str | None = None
            retry_budget_deadline: float | None = None
            saw_read_timeout = False
            for attempt in range(_COLAB_MAX_TRANSIENT_RETRIES + 1):
                rem_exec = exec_deadline - time.monotonic()
                if rem_exec <= 0:
                    termination_reason = "colab_local_timeout"
                    final_status = (
                        "timeout",
                        (
                            f"colab_local_timeout: local colab exec deadline expired after "
                            f"{job.timeout_sec:.1f}s without remote timeout marker "
                            f"(kernel may be wedged or tunnel unreachable)"
                        ),
                        None,
                    )
                    return

                guard_ok, guard_reason, guard_err, pre_exec_state = self._check_colab_ssh_gpu_guard(
                    session,
                    expected_cuda_arch=cfg.cuda_arch,
                )
                pre_exec_obs_gpu = self._get_observed_colab_gpu(session)
                if not guard_ok:
                    termination_reason = guard_reason
                    final_status = ("failed", guard_err, 127)
                    return

                remote_timeout_for_attempt = _compute_colab_remote_timeout(rem_exec)
                py_code = _build_colab_exec_python(
                    job.cmd,
                    cwd=job.cwd or None,
                    env=job.env or None,
                    job_id=job.id,
                    timeout_sec=rem_exec,
                )
                py_bytes = py_code.encode("utf-8")

                timeout_arg = str(max(10, int(math.ceil(rem_exec)) + (4 if rem_exec >= 5.0 else 0)))
                argv = [colab_bin, "exec", "-s", session, "--timeout", timeout_arg]

                # 3. Acquire _get_session_lock(session) with bounded cancel-aware polling
                #    ONLY to check stopping/stopped state & spawn proc.
                sess_lock = _get_session_lock(session)
                if not self._acquire_lock_with_cancel(
                    sess_lock,
                    deadline=exec_deadline,
                    cancel_event=job.cancel_event,
                ):
                    if job.cancel_event.is_set():
                        reason = job.cancel_reason or "cancelled"
                        status = "timeout" if reason.startswith("timeout") else "cancelled"
                        termination_reason = "colab_local_timeout" if status == "timeout" else "cancelled"
                        final_status = (status, reason, None)
                    else:
                        termination_reason = "colab_local_timeout"
                        final_status = ("timeout", f"timeout waiting for Colab session lock ({session})", None)
                    return

                proc: subprocess.Popen[bytes] | None = None
                proc_entry: TrackedProc | None = None
                try:
                    try:
                        stopped_at = _session_stopped_at(session)
                        if _is_session_stopping(session) or stopped_at >= job.created_mono or job.cancel_event.is_set():
                            reason = job.cancel_reason or f"Colab session {session} is stopping or stopped"
                            termination_reason = "cancelled"
                            final_status = ("cancelled", reason, None)
                            return
                        if time.monotonic() >= exec_deadline:
                            termination_reason = "colab_local_timeout"
                            final_status = (
                                "timeout",
                                f"colab_local_timeout: timeout after {job.timeout_sec:.1f}s",
                                None,
                            )
                            return
                        pre_ok, pre_reason, pre_err, pre_exec_state = self._check_colab_ssh_gpu_guard(
                            session,
                            expected_cuda_arch=cfg.cuda_arch,
                        )
                        pre_exec_obs_gpu = self._get_observed_colab_gpu(session)
                        if not pre_ok:
                            termination_reason = pre_reason
                            final_status = ("failed", pre_err, 127)
                            return
                        preexec = make_pdeathsig_preexec(os.getpid())
                        proc = subprocess.Popen(
                            argv,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            env=colab_env,
                            start_new_session=True,
                            preexec_fn=preexec,
                        )
                        attempt_count += 1
                        proc_entry = TrackedProc(proc)
                        _register_own_colab_pid(proc.pid)
                        with job.updated_cond:
                            job.proc = proc
                            job.proc_entry = proc_entry
                            job.local_pid = proc.pid
                        with self._lock:
                            self._colab_procs.setdefault(session, {})[job.id] = proc_entry
                    finally:
                        sess_lock.release()
                    self._persist_job(job)

                    # Apply startup_deadline only while __RP_START__ has not arrived so healthy
                    # recovered retries still receive the full job exec_deadline / remote_timeout.
                    # If the kernel/tunnel drops silently after remote start, the remote watchdog
                    # still bounds orphan lifetime to remote_timeout_for_attempt (and the error
                    # message reports this explicitly).
                    startup_deadline: float | None = None
                    if retry_budget_deadline is not None:
                        s_cap = retry_budget_deadline
                        if saw_read_timeout:
                            s_cap = min(s_cap, time.monotonic() + _COLAB_READ_TIMEOUT_STARTUP_TIMEOUT_SEC)
                        startup_deadline = min(exec_deadline, s_cap)

                    attempt_meta: dict[str, Any] = {
                        "saw_start": False,
                        "already_started": False,
                        "remote_timeout_elapsed": None,
                        "startup_timed_out": False,
                        "local_timed_out": False,
                        "error_tail": "",
                    }
                    parsed_exit, cli_rc = self._stream_colab_proc_with_deadline(
                        job,
                        proc,
                        tracked=proc_entry,
                        input_bytes=py_bytes,
                        deadline=exec_deadline,
                        startup_deadline=startup_deadline,
                        exec_timeout_sec=rem_exec,
                        attempt_meta=attempt_meta,
                    )
                finally:
                    _cleanup_attempt(proc, proc_entry)

                if (
                    (attempt_meta.get("local_timed_out") or job.cancel_event.is_set())
                    and attempt_meta.get("remote_timeout_elapsed") is None
                    and (job.remote_pgid is not None or attempt_meta.get("saw_start") or job.remote_reap_got_no_pgid)
                    and not job.remote_reaped
                ):
                    with job.updated_cond:
                        cur_pgid = job.remote_pgid
                        attempted = job.remote_reap_attempted
                        attempted_pgid = job.remote_reap_attempted_pgid
                        got_no_pgid = job.remote_reap_got_no_pgid
                    if (not attempted) or got_no_pgid or (cur_pgid is not None and attempted_pgid != cur_pgid):
                        self._reap_remote_for_job(
                            job,
                            reason=job.cancel_reason or "colab_local_timeout",
                            remote_pgid=cur_pgid,
                        )

                post_exec_state = self._read_colab_session_state(session)
                post_ok, post_reason, post_err = evaluate_colab_post_connect_guard(
                    session,
                    expected_cuda_arch=cfg.cuda_arch,
                    before_state=pre_exec_state,
                    after_state=post_exec_state,
                    observed_gpu_accelerator=pre_exec_obs_gpu,
                )
                if not post_ok:
                    termination_reason = post_reason
                    final_status = ("failed", post_err, 127)
                    return

                if attempt_meta.get("remote_timeout_elapsed") is not None:
                    rc = parsed_exit if parsed_exit is not None else 124
                    r_elapsed = float(attempt_meta["remote_timeout_elapsed"])
                    termination_reason = "colab_remote_timeout"
                    remote_timeout_err = (
                        f"colab_remote_timeout: remote child exceeded {remote_timeout_for_attempt:.1f}s "
                        f"(elapsed={r_elapsed:.2f}s) and PGID was reaped cleanly on Colab (kernel freed)"
                    )
                    break

                if attempt_meta.get("already_started"):
                    rc = parsed_exit if parsed_exit is not None else (cli_rc if cli_rc != 0 else 1)
                    termination_reason = "colab_already_started"
                    already_started_err = (
                        "Colab transport dropped after remote payload had already started; "
                        "skipped retry to avoid double execution"
                    )
                    break

                err_tail = str(attempt_meta.get("error_tail") or "")
                is_startup_timeout = bool(attempt_meta.get("startup_timed_out"))
                is_read_timeout = _is_colab_read_timeout_error(err_tail)
                is_transient = is_read_timeout or is_startup_timeout or _is_transient_colab_transport_error(err_tail)
                if is_read_timeout:
                    saw_read_timeout = True

                rc = parsed_exit if parsed_exit is not None else cli_rc
                if (
                    parsed_exit is None
                    and (cli_rc != 0 or is_startup_timeout)
                    and not attempt_meta.get("saw_start")
                    and not job.cancel_event.is_set()
                    and not attempt_meta.get("local_timed_out")
                    and is_transient
                ):
                    now_after = time.monotonic()
                    if retry_budget_deadline is None:
                        retry_budget_deadline = min(exec_deadline, now_after + _COLAB_RETRY_WALL_BUDGET_SEC)
                    max_retries = (
                        min(_COLAB_MAX_TRANSIENT_RETRIES, _COLAB_MAX_READ_TIMEOUT_RETRIES)
                        if saw_read_timeout
                        else _COLAB_MAX_TRANSIENT_RETRIES
                    )
                    rem_after = min(exec_deadline, retry_budget_deadline) - now_after
                    if not is_startup_timeout and attempt < max_retries and rem_after > 0.2:
                        if saw_read_timeout:
                            delay = min(rem_after - 0.1, _COLAB_READ_TIMEOUT_BACKOFF_SEC)
                            self._append_log(
                                job,
                                (
                                    f"[fleet] colab_tunnel_unresponsive (ReadTimeout) before payload start; "
                                    f"retrying ({attempt + 2}/{max_retries + 1}) in {delay:.2f}s "
                                    f"(startup_timeout={_COLAB_READ_TIMEOUT_STARTUP_TIMEOUT_SEC:.1f}s, "
                                    f"budget_rem={rem_after:.1f}s)...\n"
                                ).encode("utf-8"),
                            )
                        else:
                            delay = min(
                                rem_after - 0.1,
                                random.uniform(_COLAB_RETRY_BACKOFF_MIN_SEC, _COLAB_RETRY_BACKOFF_MAX_SEC)
                                * (attempt + 1),
                            )
                            self._append_log(
                                job,
                                (
                                    f"[fleet] transient Colab transport error before payload start; "
                                    f"retrying ({attempt + 2}/{max_retries + 1}) "
                                    f"in {delay:.2f}s (budget_rem={rem_after:.1f}s)...\n"
                                ).encode("utf-8"),
                            )
                        if job.cancel_event.wait(timeout=max(0.0, delay)):
                            break
                        continue
                    exec_el = max(0.0, now_after - exec_start_mono)
                    if saw_read_timeout or is_startup_timeout:
                        termination_reason = "colab_tunnel_unresponsive"
                        if is_startup_timeout:
                            cap_label = (
                                f"{_COLAB_READ_TIMEOUT_STARTUP_TIMEOUT_SEC:.1f}s"
                                if saw_read_timeout
                                else f"{_COLAB_RETRY_WALL_BUDGET_SEC:.1f}s retry budget"
                            )
                            detail = (
                                f"startup timeout after {cap_label}; "
                                f"remote watchdog bounds any silently started child to {remote_timeout_for_attempt:.1f}s"
                            )
                        else:
                            detail = "ReadTimeout"
                        tunnel_unresponsive_err = (
                            f"colab_tunnel_unresponsive: Colab kernel/tunnel unreachable "
                            f"({detail} before payload start after {attempt_count} attempts in {exec_el:.2f}s); "
                            f"check session health or restart kernel"
                        )
                    else:
                        termination_reason = "colab_transport_error"
                        tunnel_unresponsive_err = (
                            f"colab_transport_error: transient Colab transport error before payload start "
                            f"exhausted after {attempt_count} attempts in {exec_el:.2f}s"
                        )
                    break
                break

            if remote_timeout_err is not None:
                final_status = ("timeout", remote_timeout_err, rc)
            elif job.cancel_event.is_set():
                reason = job.cancel_reason or "cancelled"
                if reason.startswith("colab_local_timeout"):
                    termination_reason = "colab_local_timeout"
                    status = "timeout"
                elif reason.startswith("timeout"):
                    termination_reason = "colab_local_timeout"
                    status = "timeout"
                else:
                    termination_reason = "cancelled"
                    status = "cancelled"
                final_status = (status, reason, rc)
            elif already_started_err is not None:
                final_status = ("failed", already_started_err, rc)
            elif tunnel_unresponsive_err is not None:
                final_status = ("failed", tunnel_unresponsive_err, rc)
            elif rc == 0:
                termination_reason = "succeeded"
                final_status = ("succeeded", None, 0)
            else:
                termination_reason = f"exit_code_{rc}"
                final_status = ("failed", None, rc)
        finally:
            with job.updated_cond:
                job.waiting_for_lock = False
            if kernel_acquired:
                kernel_lock.release()
            if flock_guard is not None:
                flock_guard.release()
            if final_status is not None:
                st, err_msg, exit_c = final_status
                if st != "succeeded":
                    now_end = time.monotonic()
                    if exec_start_mono is not None:
                        exec_elapsed_s = max(0.0, now_end - exec_start_mono)
                    else:
                        queue_wait_s = max(0.0, now_end - job.created_mono)
                        exec_elapsed_s = 0.0
                    self._append_log(
                        job,
                        (
                            f"[fleet] colab termination diagnostic: "
                            f"reason={termination_reason} "
                            f"queue_wait_s={queue_wait_s:.2f} "
                            f"attempt_count={attempt_count} "
                            f"exec_elapsed_s={exec_elapsed_s:.2f} "
                            f"rc={exit_c}\n"
                        ).encode("utf-8"),
                    )
                self._set_job_status(job, st, error=err_msg, exit_code=exit_c, finished=True)

    def _reap_remote_for_job(
        self,
        rec: _FleetJobRecord,
        *,
        reason: str = "",
        remote_pgid: int | None = None,
        ssh_target_override: str = "",
        timeout_sec: float | None = None,
        log_failure: bool = True,
    ) -> dict[str, Any] | None:
        """Send SIGTERM -> grace -> SIGKILL to the job's remote PGID over a control command.

        For ``colab_ssh`` and ``colab_exec`` transports, always sets
        ``allow_cold_proxy=False`` so timeout/cancel/stop can never auto-create a
        stopped Colab runtime via ``colab ssh --proxy-mode --force``.

        Note: On exec-only Colab sessions with no OpenSSH ``ControlMaster`` socket,
        Jupyter's single kernel cannot be preempted by a second ``colab exec`` call;
        reap logs the skip explicitly and the remote self-timeout watchdog baked into
        ``_build_colab_exec_python`` bounds orphan child lifetime.
        """
        with rec.updated_cond:
            eff_transport = rec.effective_transport
            colab_session = rec.colab_session
            pgid = remote_pgid if remote_pgid is not None else rec.remote_pgid
            ssh_target = ssh_target_override or rec.ssh_target
            extra_opts = list(rec.ssh_extra_options)
            ssh_env = rec.ssh_env

        if ssh_target_override:
            mode = "ssh"
            target = ssh_target_override
        elif eff_transport == "ssh" and ssh_target:
            mode = "ssh"
            target = ssh_target
        elif eff_transport == "colab_ssh" and ssh_target:
            mode = "colab_ssh"
            target = ssh_target
        elif eff_transport in ("colab_exec", "colab") and colab_session:
            try:
                target = build_colab_ssh_target(colab_session)
            except ValueError:
                return None
            mode = "colab_exec"
        else:
            return None

        is_stopping = _is_session_stopping(colab_session) or (
            bool(colab_session) and f"colab session {colab_session} stopping" in reason
        )
        eff_timeout = float(timeout_sec) if timeout_sec is not None else (5.0 if is_stopping else 15.0)

        with rec.remote_reap_lock:
            with rec.updated_cond:
                if rec.remote_reaped:
                    return {"ok": True, "reaped": True, "skipped": True}
                rec.remote_reap_attempted = True
                rec.remote_reap_attempted_pgid = pgid
            try:
                if mode == "ssh":
                    res = self._remote_reaper(
                        target,
                        rec.id,
                        remote_pgid=pgid,
                        control_dir=self._ssh_control_dir,
                        grace_sec=self._reap_grace_sec,
                    )
                else:
                    res = call_with_supported_kwargs(
                        self._remote_reaper,
                        target,
                        rec.id,
                        remote_pgid=pgid,
                        control_dir=self._ssh_control_dir,
                        grace_sec=self._reap_grace_sec,
                        timeout_sec=eff_timeout,
                        connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                        extra_ssh_options=extra_opts,
                        env=ssh_env,
                        allow_cold_proxy=False,
                    )
            except Exception as exc:
                res = {"ok": False, "returncode": -1, "output": "", "error": str(exc), "reaped": False}

            ok = bool(res.get("ok"))
            out_txt = str(res.get("output") or "")
            is_no_pgid = ok and pgid is None and "NO_PGID" in out_txt
            with rec.updated_cond:
                rec.remote_reap_got_no_pgid = is_no_pgid
                if ok and not is_no_pgid:
                    rec.remote_reaped = True
            if log_failure and not ok:
                err_txt = str(res.get("error") or out_txt or "unknown error").strip()
                rc_val = res.get("returncode")
                suffix = (
                    " (remote self-timeout watchdog bounds exec-only child lifetime)"
                    if mode == "colab_exec" and "ssh master not alive" in err_txt
                    else ""
                )
                self._append_log(
                    rec,
                    (
                        f"[fleet] remote PGID reap failed "
                        f"(transport={mode} target={target} pgid={pgid} rc={rc_val} err={err_txt}){suffix}\n"
                    ).encode("utf-8"),
                )
            return res

    def cancel_job(self, job_id: str, *, reason: str = "cancelled by client") -> dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            cfg = self._nodes.get(rec.node) if rec is not None else None
        if rec is None:
            stored = self._store.get_fleet_job(job_id) if self._store is not None else None
            if stored is None:
                return {"ok": False, "error": f"Job {job_id!r} not found", "_http_status": 404}
            return {
                "ok": True,
                "job_id": job_id,
                "status": stored.get("status"),
                "reaped": True,
                "remote_reaped": False,
            }

        with rec.updated_cond:
            if rec.status in TERMINAL_STATUSES:
                return {
                    "ok": True,
                    "job_id": job_id,
                    "status": rec.status,
                    "reaped": True,
                    "remote_reaped": bool(rec.remote_reaped),
                }
            if not rec.cancel_reason:
                rec.cancel_reason = reason
            rec.cancel_event.set()
            proc = rec.proc
            proc_entry = rec.proc_entry
            remote_pgid = rec.remote_pgid
            rec.updated_cond.notify_all()

        reaped_remote = False
        eff_ssh_target = (
            rec.ssh_target
            if (rec.effective_transport == "ssh" and rec.ssh_target)
            else (
                cfg.ssh_target
                if (not rec.effective_transport and cfg is not None and cfg.transport == "ssh" and cfg.ssh_target)
                else ""
            )
        )
        if eff_ssh_target:
            self._reap_remote_for_job(
                rec,
                reason=reason,
                remote_pgid=remote_pgid,
                ssh_target_override=eff_ssh_target,
            )
            with rec.updated_cond:
                reaped_remote = bool(rec.remote_reaped)
        elif rec.effective_transport in ("colab_ssh", "colab_exec", "colab") and (
            proc is not None or proc_entry is not None or remote_pgid is not None
        ):
            # Skip reaping when nothing was spawned locally or remotely (e.g. cancelled in queue/lock wait).
            self._reap_remote_for_job(
                rec,
                reason=reason,
                remote_pgid=remote_pgid,
            )
            with rec.updated_cond:
                reaped_remote = bool(rec.remote_reaped)

        reaped_local = False
        if proc_entry is not None:
            try:
                proc_entry.terminate(timeout_sec=self._reap_grace_sec)
                reaped_local = True
            except Exception:
                pass
            rec.reaped = True
        elif proc is not None:
            try:
                _terminate_process_group(proc, timeout_sec=self._reap_grace_sec)
                reaped_local = True
            except Exception:
                pass
            rec.reaped = True

        # Wait briefly for worker thread to finish state transition & lease release.
        deadline = time.monotonic() + max(1.0, self._reap_grace_sec + 1.0)
        with rec.updated_cond:
            while rec.status not in TERMINAL_STATUSES:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                rec.updated_cond.wait(timeout=rem)

        return {
            "ok": True,
            "job_id": job_id,
            "status": rec.status,
            "reaped": bool(reaped_local or reaped_remote or rec.reaped or rec.status in TERMINAL_STATUSES),
            "remote_reaped": bool(reaped_remote or rec.remote_reaped),
        }

    def cancel_jobs_for_colab_session(self, session_name: str) -> None:
        """Hook called by stop_colab_session() BEFORE acquiring _get_session_lock."""
        target = (session_name or "").strip()
        if not target:
            return
        with self._lock:
            self._observed_colab_gpus.pop(target, None)
            job_ids = [
                jid
                for jid, rec in self._jobs.items()
                if rec.colab_session == target and rec.status in ACTIVE_STATUSES
            ]
            recs = [self._jobs[jid] for jid in job_ids if jid in self._jobs]
            proc_entries = list((self._colab_procs.get(target) or {}).values())
            sync_cancels = list(self._colab_sync_cancels.get(target) or ())

        for ev in sync_cancels:
            ev.set()
        for rec in recs:
            with rec.updated_cond:
                if not rec.cancel_reason:
                    rec.cancel_reason = f"colab session {target} stopping"
                rec.cancel_event.set()
                rec.updated_cond.notify_all()
        for entry in proc_entries:
            try:
                entry.terminate(timeout_sec=0.5)
            except Exception:
                pass
        for jid in job_ids:
            self.cancel_job(jid, reason=f"colab session {target} stopping")

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._watchdog_interval_sec):
            self.run_watchdog_tick(async_cancel=True)

    def run_watchdog_tick(self, *, async_cancel: bool = False) -> list[str]:
        """Inspect active jobs for dead owner_pid or timeout; returns cancelled job IDs."""
        now = time.time()
        with self._lock:
            active = [rec for rec in self._jobs.values() if rec.status in ACTIVE_STATUSES]

        def _dispatch_cancel(target_rec: _FleetJobRecord, reason: str) -> None:
            if not async_cancel:
                self.cancel_job(target_rec.id, reason=reason)
                return
            with target_rec.updated_cond:
                if target_rec.status in TERMINAL_STATUSES:
                    return
                if not target_rec.cancel_reason:
                    target_rec.cancel_reason = reason
                target_rec.cancel_event.set()
                target_rec.updated_cond.notify_all()
            threading.Thread(
                target=self.cancel_job,
                kwargs={"job_id": target_rec.id, "reason": reason},
                name=f"fleet-cancel-{safe_job_id(target_rec.id)[:16]}",
                daemon=True,
            ).start()

        cancelled: list[str] = []
        for rec in active:
            if rec.cancel_event.is_set():
                continue
            if rec.owner_pid is not None and not _pid_is_alive_non_zombie(rec.owner_pid):
                cancelled.append(rec.id)
                _dispatch_cancel(rec, f"owner_pid {rec.owner_pid} exited")
                continue
            with rec.updated_cond:
                status = rec.status
                started_at = rec.started_at
                created_at = rec.created_at
                waiting_for_lock = rec.waiting_for_lock
                lock_wait_started_at = rec.lock_wait_started_at
                exec_started_at = rec.exec_started_at
                timeout_sec = rec.timeout_sec
                queue_timeout_sec = rec.queue_timeout_sec
            if status == "running" and started_at is not None:
                if waiting_for_lock:
                    q_timeout = (
                        queue_timeout_sec
                        if queue_timeout_sec is not None
                        else max(timeout_sec, DEFAULT_COLAB_QUEUE_TIMEOUT_SEC)
                    )
                    lock_ref = lock_wait_started_at if lock_wait_started_at is not None else started_at
                    if (now - lock_ref) >= q_timeout:
                        cancelled.append(rec.id)
                        _dispatch_cancel(rec, f"timeout waiting for lock after {q_timeout:.1f}s")
                else:
                    run_ref = exec_started_at if exec_started_at is not None else started_at
                    if (now - run_ref) >= timeout_sec:
                        cancelled.append(rec.id)
                        _dispatch_cancel(rec, f"timeout after {timeout_sec:.1f}s")
            elif status == "queued" and (now - created_at) >= timeout_sec:
                cancelled.append(rec.id)
                _dispatch_cancel(rec, f"timeout waiting in queue after {rec.timeout_sec:.1f}s")
        return cancelled

    @staticmethod
    def _incomplete_utf8_tail_len(raw: bytes) -> int:
        """Return length (1..3) of a valid incomplete trailing UTF-8 sequence, else 0."""
        if not raw or raw[-1] < 0x80:
            return 0
        for k in range(1, min(3, len(raw)) + 1):
            try:
                raw[-k:].decode("utf-8", errors="strict")
                return 0
            except UnicodeDecodeError as exc:
                if exc.start == 0 and exc.end == k and exc.reason == "unexpected end of data":
                    return k
        return 0

    def _read_log_chunk(self, log_path: str, *, offset: int, limit: int) -> tuple[str, int, int]:
        if not log_path:
            return "", 0, 0
        try:
            file_size = os.path.getsize(log_path)
        except OSError:
            return "", offset, 0
        safe_offset = max(0, min(int(offset), file_size))
        safe_limit = max(1, min(int(limit), MAX_LOG_LIMIT))
        try:
            with open(log_path, "rb") as fh:
                fh.seek(safe_offset)
                raw = fh.read(safe_limit)
        except OSError:
            return "", safe_offset, file_size
        if raw and (safe_offset + len(raw)) < file_size:
            tail_len = self._incomplete_utf8_tail_len(raw)
            if 0 < tail_len < len(raw):
                raw = raw[:-tail_len]
        return raw.decode("utf-8", errors="replace"), safe_offset + len(raw), file_size

    def get_job(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = DEFAULT_LOG_LIMIT,
        wait_sec: float = 0.0,
    ) -> dict[str, Any]:
        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(int(limit), MAX_LOG_LIMIT))
        safe_wait = max(0.0, min(float(wait_sec), MAX_WAIT_SEC))

        with self._lock:
            rec = self._jobs.get(job_id)

        if rec is None:
            stored = self._store.get_fleet_job(job_id) if self._store is not None else None
            if stored is None:
                return {"ok": False, "error": f"Job {job_id!r} not found", "_http_status": 404}
            chunk, next_off, fsize = self._read_log_chunk(
                str(stored.get("log_path") or ""),
                offset=safe_offset,
                limit=safe_limit,
            )
            status = str(stored.get("status") or "")
            stored["log_chunk"] = chunk
            stored["next_offset"] = next_off
            stored["eof"] = status in TERMINAL_STATUSES and next_off >= fsize
            stored["queue_pos"] = 0
            return {"ok": True, "job": stored}

        if safe_wait > 0:
            deadline = time.monotonic() + safe_wait
            with rec.updated_cond:
                while rec.status not in TERMINAL_STATUSES:
                    try:
                        cur_size = os.path.getsize(rec.log_path)
                    except OSError:
                        cur_size = 0
                    if cur_size > safe_offset:
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    rec.updated_cond.wait(timeout=rem)

        chunk, next_off, fsize = self._read_log_chunk(
            rec.log_path,
            offset=safe_offset,
            limit=safe_limit,
        )
        rt = self._get_node_runtime(rec.node)
        qpos = 0
        with rt.cond:
            if rec.pool == "cpu_build" and rec.id in rt.cpu_queue:
                qpos = list(rt.cpu_queue).index(rec.id) + 1
            elif rec.pool == "gpu_exec" and rec.id in rt.gpu_queue:
                qpos = list(rt.gpu_queue).index(rec.id) + 1

        summary = rec.to_summary_dict(queue_pos=qpos)
        summary["log_chunk"] = chunk
        summary["next_offset"] = next_off
        summary["eof"] = rec.status in TERMINAL_STATUSES and next_off >= fsize
        return {"ok": True, "job": summary}

    def _sync_single_node(
        self,
        cfg: FleetNodeConfig,
        worktree: str,
        *,
        dest: str | None = None,
        timeout_sec: float = DEFAULT_SYNC_TIMEOUT_SEC,
        cancel_event: threading.Event | None = None,
        proc_tracker: SyncProcTracker | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        wt = Path(worktree).expanduser().resolve()
        if not wt.is_dir():
            return {
                "ok": False,
                "error": f"worktree does not exist: {worktree}",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        if not cfg.enabled:
            return {
                "ok": False,
                "error": f"node {cfg.node_id!r} is disabled",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        if cfg.transport == "local":
            return {
                "ok": True,
                "method": "local_noop",
                "dest": str(wt),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        if cfg.transport == "ssh":
            remote_dest = dest or (f"{cfg.worktree_root.rstrip('/')}/{wt.name}" if cfg.worktree_root else "")
            if not remote_dest:
                return {
                    "ok": False,
                    "error": f"node {cfg.node_id!r} missing worktree_root/dest",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            sync_deadline = t0 + max(0.0, float(timeout_sec))
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "ok": False,
                    "error": "sync cancelled after deadline",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            rem_warm = sync_deadline - time.monotonic()
            if rem_warm <= 0:
                return {
                    "ok": False,
                    "error": f"sync timed out after {timeout_sec:.1f}s",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            self._ensure_ssh_master(
                cfg.ssh_target,
                timeout_sec=min(15.0, rem_warm),
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
            )
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "ok": False,
                    "error": "sync cancelled after deadline",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            rem_sync = sync_deadline - time.monotonic()
            if rem_sync <= 0:
                return {
                    "ok": False,
                    "error": f"sync timed out after {timeout_sec:.1f}s",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            return call_with_supported_kwargs(
                self._ssh_syncer,
                cfg.ssh_target,
                str(wt),
                remote_dest,
                control_dir=self._ssh_control_dir,
                timeout_sec=rem_sync,
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
                reap_grace_sec=min(1.0, self._reap_grace_sec),
            )
        if cfg.transport == "colab":
            remote_dest = dest or (f"{cfg.worktree_root.rstrip('/')}/{wt.name}" if cfg.worktree_root else f"/content/{wt.name}")
            c_mode, c_spec = self._resolve_colab_ssh_spec(cfg)
            if c_mode == "ssh" and c_spec is not None:
                session = str(c_spec["session"])
                ssh_target = str(c_spec["ssh_target"])
                extra_opts = list(c_spec["extra_ssh_options"])
                colab_env = self._colab_env_builder()
                sync_deadline = t0 + max(0.0, float(timeout_sec))
                if (
                    (cancel_event is not None and cancel_event.is_set())
                    or _is_session_stopping(session)
                    or _session_stopped_at(session) >= t0
                ):
                    return {
                        "ok": False,
                        "method": "colab_ssh",
                        "error": f"Colab session {session} is stopping, stopped, or cancelled",
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    }
                session_cancel = threading.Event()
                combined_cancel: Any = _CompositeCancelEvent(session_cancel, cancel_event)
                with self._lock:
                    self._colab_sync_cancels.setdefault(session, set()).add(session_cancel)
                try:
                    rem_warm = sync_deadline - time.monotonic()
                    if rem_warm <= 0:
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "error": f"sync timed out after {timeout_sec:.1f}s",
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    warm_ok, guard_reason, guard_err = self._ensure_ssh_master(
                        ssh_target,
                        timeout_sec=min(_COLAB_SSH_WARM_TIMEOUT_SEC, rem_warm),
                        warm_timeout_sec=_COLAB_SSH_WARM_TIMEOUT_SEC,
                        connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                        cancel_event=combined_cancel,
                        proc_tracker=proc_tracker,
                        extra_ssh_options=extra_opts,
                        env=colab_env,
                        colab_session=session,
                        stop_ref_mono=t0,
                        expected_cuda_arch=cfg.cuda_arch,
                    )
                    if guard_reason:
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "reason": guard_reason,
                            "error": guard_err,
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    if not warm_ok and (cfg.cuda_arch.strip() or self._get_observed_colab_gpu(session)) and not combined_cancel.is_set():
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "reason": "colab_ssh_warm_failed",
                            "error": (
                                f"colab_ssh_warm_failed: failed to establish SSH ControlMaster for Colab GPU session "
                                f"{session!r}; refusing to invoke ProxyCommand directly."
                            ),
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    if (
                        combined_cancel.is_set()
                        or _is_session_stopping(session)
                        or _session_stopped_at(session) >= t0
                    ):
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "error": f"Colab session {session} is stopping, stopped, or cancelled",
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    rem_sync = sync_deadline - time.monotonic()
                    if rem_sync <= 0:
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "error": f"sync timed out after {timeout_sec:.1f}s",
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    pre_ok, pre_reason, pre_err, pre_sync_state = self._check_colab_ssh_gpu_guard(
                        session,
                        expected_cuda_arch=cfg.cuda_arch,
                    )
                    pre_sync_obs_gpu = self._get_observed_colab_gpu(session)
                    if not pre_ok:
                        try:
                            close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                        except Exception:
                            pass
                        with self._lock:
                            self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "reason": pre_reason,
                            "error": pre_err,
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    sync_result = call_with_supported_kwargs(
                        self._ssh_syncer,
                        ssh_target,
                        str(wt),
                        remote_dest,
                        control_dir=self._ssh_control_dir,
                        timeout_sec=rem_sync,
                        connect_timeout_sec=DEFAULT_COLAB_CONNECT_TIMEOUT_SEC,
                        cancel_event=combined_cancel,
                        proc_tracker=proc_tracker,
                        reap_grace_sec=min(1.0, self._reap_grace_sec),
                        extra_ssh_options=extra_opts,
                        env=colab_env,
                    )
                    post_sync_state = self._read_colab_session_state(session)
                    post_ok, post_reason, post_err = evaluate_colab_post_connect_guard(
                        session,
                        expected_cuda_arch=cfg.cuda_arch,
                        before_state=pre_sync_state,
                        after_state=post_sync_state,
                        observed_gpu_accelerator=pre_sync_obs_gpu,
                    )
                    if not post_ok:
                        try:
                            close_ssh_master(ssh_target, control_dir=self._ssh_control_dir)
                        except Exception:
                            pass
                        with self._lock:
                            self._ssh_status_cache[ssh_target] = (time.monotonic(), "down")
                        return {
                            "ok": False,
                            "method": "colab_ssh",
                            "reason": post_reason,
                            "error": post_err,
                            "elapsed_ms": int((time.monotonic() - t0) * 1000),
                        }
                    return sync_result
                finally:
                    with self._lock:
                        ev_set = self._colab_sync_cancels.get(session)
                        if ev_set is not None:
                            ev_set.discard(session_cancel)
                            if not ev_set:
                                self._colab_sync_cancels.pop(session, None)
            if c_mode == "error" and c_spec is not None:
                return {
                    "ok": False,
                    "method": "colab_ssh",
                    "error": str(c_spec.get("error") or "colab ssh configuration error"),
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            return self._sync_colab_node(
                cfg,
                str(wt),
                remote_dest,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
            )
        return {
            "ok": False,
            "error": f"unsupported transport: {cfg.transport}",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    def _sync_colab_node(
        self,
        cfg: FleetNodeConfig,
        local_worktree: str,
        remote_dest: str,
        *,
        timeout_sec: float = DEFAULT_SYNC_TIMEOUT_SEC,
        cancel_event: threading.Event | None = None,
        proc_tracker: SyncProcTracker | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        sync_deadline = t0 + max(0.0, float(timeout_sec))
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False,
                "method": "colab_tar",
                "error": "colab sync cancelled after deadline",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        if time.monotonic() >= sync_deadline:
            return {
                "ok": False,
                "method": "colab_tar",
                "error": f"colab sync timed out after {timeout_sec:.1f}s",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        colab_bin = self._colab_bin_resolver()
        if not colab_bin:
            return {
                "ok": False,
                "method": "colab_tar",
                "error": "colab CLI not found",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        data, sha256 = _archive_worktree_bytes(local_worktree)
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False,
                "method": "colab_tar",
                "error": "colab sync cancelled after deadline",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        if time.monotonic() >= sync_deadline:
            return {
                "ok": False,
                "method": "colab_tar",
                "error": f"colab sync timed out after {timeout_sec:.1f}s",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        b64 = base64.b64encode(data).decode("ascii")
        chunks = [b64[i: i + DEFAULT_COLAB_CHUNK_BYTES] for i in range(0, len(b64), DEFAULT_COLAB_CHUNK_BYTES)] or [""]
        session = cfg.colab_session or cfg.node_id
        kernel_lock = self._get_colab_kernel_lock(session)
        lock_deadline = min(sync_deadline, t0 + 60.0)
        kernel_acquired = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "ok": False,
                    "method": "colab_tar",
                    "error": "colab sync cancelled after deadline",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            rem_lock = lock_deadline - time.monotonic()
            if rem_lock <= 0:
                return {
                    "ok": False,
                    "method": "colab_tar",
                    "error": f"timeout waiting for Colab kernel mutex ({session})",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            if kernel_lock.acquire(timeout=min(0.05, rem_lock)):
                kernel_acquired = True
                break
        try:
            sync_started_mono = time.monotonic()
            env = self._colab_env_builder()
            tmp_b64 = f"/tmp/.rp_sync_{safe_job_id(Path(remote_dest).name)}.tar.gz.b64"
            preexec = make_pdeathsig_preexec(os.getpid())
            reap_grace = min(1.0, self._reap_grace_sec)

            def _run_colab_snippet(snippet: str) -> tuple[bool, int, str, str]:
                if cancel_event is not None and cancel_event.is_set():
                    return False, -1, "", "colab sync cancelled after deadline"
                snippet_timeout = min(60.0, sync_deadline - time.monotonic())
                if snippet_timeout <= 0:
                    return False, -1, "", f"colab sync timed out after {timeout_sec:.1f}s"
                tracked = None
                sess_lock = _get_session_lock(session)
                if not self._acquire_lock_with_cancel(
                    sess_lock,
                    deadline=min(sync_deadline, time.monotonic() + snippet_timeout),
                    cancel_event=cancel_event,
                ):
                    msg = (
                        "colab sync cancelled after deadline"
                        if (cancel_event is not None and cancel_event.is_set())
                        else f"timeout waiting for Colab session lock ({session})"
                    )
                    return False, -1, "", msg
                try:
                    snippet_timeout = min(60.0, sync_deadline - time.monotonic())
                    if snippet_timeout <= 0:
                        return False, -1, "", f"colab sync timed out after {timeout_sec:.1f}s"
                    if (
                        (cancel_event is not None and cancel_event.is_set())
                        or _is_session_stopping(session)
                        or _session_stopped_at(session) >= sync_started_mono
                    ):
                        return False, -1, "", f"Colab session {session} is stopping, stopped, or cancelled"
                    guard_ok, guard_reason, guard_err, pre_snip_state = self._check_colab_ssh_gpu_guard(
                        session,
                        expected_cuda_arch=cfg.cuda_arch,
                    )
                    pre_snip_obs_gpu = self._get_observed_colab_gpu(session)
                    if not guard_ok:
                        snip_guard["reason"] = guard_reason
                        return False, 127, "", guard_err
                    timeout_arg = str(max(1, min(60, int(math.ceil(snippet_timeout)))))
                    proc = subprocess.Popen(
                        [colab_bin, "exec", "-s", session, "--timeout", timeout_arg],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        start_new_session=True,
                        preexec_fn=preexec,
                    )
                    _register_own_colab_pid(proc.pid)
                    if proc_tracker is not None:
                        tracked = proc_tracker.register(proc)
                    else:
                        tracked = TrackedProc(proc)
                finally:
                    sess_lock.release()
                try:
                    completed, rc, out_b, err_b, stop_reason = communicate_with_cancel(
                        proc,
                        input_bytes=snippet.encode("utf-8"),
                        timeout_sec=snippet_timeout,
                        cancel_event=cancel_event,
                        reap_grace_sec=reap_grace,
                        tracked=tracked,
                    )
                    out = out_b.decode("utf-8", errors="replace")
                    err = err_b.decode("utf-8", errors="replace")
                    post_snip_state = self._read_colab_session_state(session)
                    post_ok, post_reason, post_err = evaluate_colab_post_connect_guard(
                        session,
                        expected_cuda_arch=cfg.cuda_arch,
                        before_state=pre_snip_state,
                        after_state=post_snip_state,
                        observed_gpu_accelerator=pre_snip_obs_gpu,
                    )
                    if not post_ok:
                        snip_guard["reason"] = post_reason
                        return False, 127, out, post_err
                    if not completed:
                        msg = (
                            "colab sync cancelled after deadline"
                            if stop_reason == "cancelled"
                            else f"colab sync timed out after {snippet_timeout:.1f}s"
                        )
                        return False, -1, out, msg
                    return True, int(rc), out, err
                finally:
                    tracked.cleanup_if_alive(timeout_sec=reap_grace)
                    if proc_tracker is not None:
                        proc_tracker.unregister(proc)
                    else:
                        with tracked.lock:
                            tracked.unregistered = True
                    _unregister_own_colab_pid(proc.pid)
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass

            snip_guard: dict[str, str] = {"reason": ""}
            for idx, chunk in enumerate(chunks):
                if cancel_event is not None and cancel_event.is_set():
                    return {
                        "ok": False,
                        "method": "colab_tar",
                        "error": "colab sync cancelled after deadline",
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    }
                mode = "w" if idx == 0 else "a"
                py = (
                    f"open({tmp_b64!r}, {mode!r}).write({chunk!r})\n"
                    f"print('CHUNK_OK={idx}')\n"
                )
                ran, rc, out, err = _run_colab_snippet(py)
                if not ran or rc != 0 or f"CHUNK_OK={idx}" not in out:
                    res: dict[str, Any] = {
                        "ok": False,
                        "method": "colab_tar",
                        "error": ((err or out) or f"chunk {idx} failed").strip()[:400],
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    }
                    if snip_guard["reason"]:
                        res["reason"] = snip_guard["reason"]
                    return res

            extract_py = (
                "import base64, hashlib, io, os, tarfile\n"
                f"with open({tmp_b64!r}, 'r') as f: raw = base64.b64decode(f.read())\n"
                f"os.remove({tmp_b64!r})\n"
                f"digest = hashlib.sha256(raw).hexdigest()\n"
                f"assert digest == {sha256!r}, f'sha256 mismatch: {{digest}}'\n"
                f"dest = {remote_dest!r}\n"
                "os.makedirs(dest, exist_ok=True)\n"
                "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:\n"
                "    tf.extractall(dest)\n"
                "print('SYNC_OK')\n"
            )
            ran, rc, out, err = _run_colab_snippet(extract_py)
            ok = ran and rc == 0 and "SYNC_OK" in out
            extract_res: dict[str, Any] = {
                "ok": ok,
                "method": "colab_tar",
                "dest": remote_dest,
                "bytes": len(data),
                "chunks": len(chunks),
                "error": "" if ok else ((err or out) or "extract failed").strip()[:400],
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
            if not ok and snip_guard["reason"]:
                extract_res["reason"] = snip_guard["reason"]
            return extract_res
        finally:
            if kernel_acquired:
                kernel_lock.release()

    def sync_worktree(
        self,
        *,
        worktree: str,
        nodes: list[str] | None = None,
        dest: str | None = None,
        timeout_sec: float = DEFAULT_SYNC_TIMEOUT_SEC,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        try:
            timeout_f = float(timeout_sec)
        except (TypeError, ValueError) as exc:
            raise FleetValidationError(f"Invalid timeout_sec: {timeout_sec!r}", status_code=400, reason="invalid_timeout") from exc
        if not math.isfinite(timeout_f) or timeout_f <= 0:
            raise FleetValidationError(f"timeout_sec must be a finite positive number: {timeout_sec!r}", status_code=400, reason="invalid_timeout")
        clean_wt = str(worktree or "").strip()
        if not clean_wt:
            raise FleetValidationError("Missing worktree path", status_code=400, reason="missing_worktree")
        if not Path(clean_wt).expanduser().is_dir():
            raise FleetValidationError(
                f"worktree does not exist: {clean_wt}",
                status_code=400,
                reason="invalid_worktree",
            )
        self._maybe_reload_config()
        with self._lock:
            all_nodes = dict(self._nodes)
        targets = [str(n).strip() for n in (nodes or []) if str(n).strip()]
        if not targets:
            targets = [nid for nid, cfg in all_nodes.items() if cfg.enabled]
        for nid in targets:
            if nid not in all_nodes:
                raise FleetValidationError(
                    f"Unknown fleet node: {nid!r}",
                    status_code=404,
                    reason="unknown_node",
                )

        results: dict[str, dict[str, Any]] = {}
        res_lock = threading.Lock()
        internal_cancel = threading.Event()
        proc_tracker = SyncProcTracker()
        threads: list[threading.Thread] = []

        def _worker(cfg: FleetNodeConfig) -> None:
            try:
                res = self._sync_single_node(
                    cfg,
                    clean_wt,
                    dest=dest,
                    timeout_sec=timeout_f,
                    cancel_event=internal_cancel,
                    proc_tracker=proc_tracker,
                )
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            with res_lock:
                results[cfg.node_id] = res

        for nid in targets:
            t = threading.Thread(target=_worker, args=(all_nodes[nid],), daemon=True)
            threads.append(t)
            t.start()

        join_grace = min(10.0, max(0.5, timeout_f * 0.25))
        deadline = time.monotonic() + timeout_f + join_grace
        cancelled_by_caller = False
        while any(t.is_alive() for t in threads):
            if cancel_event is not None and cancel_event.is_set():
                cancelled_by_caller = True
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            wait_slice = min(0.05, rem)
            for t in threads:
                if t.is_alive():
                    t.join(timeout=wait_slice)
                    break

        if any(t.is_alive() for t in threads) or cancelled_by_caller:
            internal_cancel.set()
            proc_tracker.terminate_all(timeout_sec=min(1.0, self._reap_grace_sec))
            reap_deadline = time.monotonic() + max(1.0, self._reap_grace_sec + 1.0)
            for t in threads:
                if t.is_alive():
                    t.join(timeout=max(0.0, reap_deadline - time.monotonic()))
        else:
            internal_cancel.set()

        fallback_err = (
            "sync cancelled"
            if cancelled_by_caller
            else f"sync timed out after {timeout_f:.1f}s"
        )
        with res_lock:
            results_snapshot = {
                nid: (dict(results[nid]) if nid in results else {"ok": False, "error": fallback_err})
                for nid in targets
            }
            all_ok = all(bool(results_snapshot[nid].get("ok")) for nid in targets)
        return {
            "ok": all_ok,
            "worktree": clean_wt,
            "results": results_snapshot,
        }


FLEET_MANAGER = FleetManager()
