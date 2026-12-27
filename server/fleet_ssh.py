from __future__ import annotations

import inspect
import json
import os
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable


_PR_SET_PDEATHSIG = 1
_LIBC_PRCTL_LOCK = threading.Lock()
_LIBC_PRCTL: Any = None


def _get_linux_prctl() -> Any:
    """Thread-safely resolve libc prctl in the parent process (never dlopen after fork)."""
    global _LIBC_PRCTL
    fn = _LIBC_PRCTL
    if fn is not None:
        return fn
    if not sys.platform.startswith("linux"):
        return None
    with _LIBC_PRCTL_LOCK:
        if _LIBC_PRCTL is not None:
            return _LIBC_PRCTL
        import ctypes

        for lib_name in (None, "libc.so.6", "libc.musl-x86_64.so.1"):
            try:
                libc = ctypes.CDLL(lib_name)
                prctl_fn = getattr(libc, "prctl", None)
                if prctl_fn is None:
                    continue
                prctl_fn.argtypes = [
                    ctypes.c_int,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                ]
                prctl_fn.restype = ctypes.c_int
                _LIBC_PRCTL = prctl_fn
                return _LIBC_PRCTL
            except OSError:
                continue
        return None


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_PGID_MARKER_PREFIX = "__RP_PGID__="
_ALREADY_STARTED_MARKER = "__RP_ALREADY_STARTED__"
_DEFAULT_CONTROL_PERSIST_SEC = 600
_DEFAULT_SERVER_ALIVE_INTERVAL_SEC = 15
_DEFAULT_SERVER_ALIVE_COUNT_MAX = 3
_DEFAULT_CONNECT_TIMEOUT_SEC = 10
DEFAULT_COLAB_CONNECT_TIMEOUT_SEC = 20
DEFAULT_REMOTE_HOLDERS_PATH = "~/.gemini/antigravity/plugin_data/review-pane/local_gpu_holders.json"
DEFAULT_REMOTE_GPU_PROBE_TIMEOUT_SEC = 5.0
DEFAULT_REMOTE_GPU_CONNECT_TIMEOUT_SEC = 4
_DEFAULT_SYNC_EXCLUDES = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "build",
    "*.pyc",
)
_COLAB_ALLOWED_KEY_PREFIXES = ("ssh-ed25519", "ecdsa-sha2-")
_SINGLE_VALUE_SSH_OPTIONS = frozenset(
    {
        "serveraliveinterval",
        "serveralivecountmax",
        "tcpkeepalive",
        "connecttimeout",
        "batchmode",
        "controlmaster",
        "controlpersist",
        "controlpath",
        "identitiesonly",
        "stricthostkeychecking",
        "userknownhostsfile",
        "loglevel",
        "proxycommand",
    }
)


def _merge_ssh_options_dedup(
    base_opts: list[str] | tuple[str, ...],
    extra_opts: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Merge SSH CLI option lists while deduplicating single-valued ``-o Key=Value`` flags.

    Preserves the first occurrence of each single-valued option key (case-insensitive),
    matching OpenSSH's own first-match-wins semantics.
    """
    merged: list[str] = []
    seen_keys: set[str] = set()
    sources: list[list[str] | tuple[str, ...]] = [base_opts]
    if extra_opts:
        sources.append(extra_opts)
    for src in sources:
        tokens = [str(x) for x in src]
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "-o" and i + 1 < len(tokens):
                opt = tokens[i + 1]
                key = (
                    opt.split("=", 1)[0].strip().lower()
                    if "=" in opt
                    else (opt.split(None, 1)[0].strip().lower() if opt.strip() else "")
                )
                if key in _SINGLE_VALUE_SSH_OPTIONS:
                    if key in seen_keys:
                        i += 2
                        continue
                    seen_keys.add(key)
                merged.extend([tok, opt])
                i += 2
                continue
            if tok.startswith("-o") and len(tok) > 2:
                opt = tok[2:]
                key = (
                    opt.split("=", 1)[0].strip().lower()
                    if "=" in opt
                    else (opt.split(None, 1)[0].strip().lower() if opt.strip() else "")
                )
                if key in _SINGLE_VALUE_SSH_OPTIONS:
                    if key in seen_keys:
                        i += 1
                        continue
                    seen_keys.add(key)
                merged.append(tok)
                i += 1
                continue
            merged.append(tok)
            i += 1
    return merged


def build_colab_ssh_target(session: str) -> str:
    """Return synthetic OpenSSH target for a Colab session (e.g. ``root@my-session``)."""
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", str(session or "").strip()).strip("-.")
    if not clean:
        raise ValueError("Colab session name must not be empty")
    return f"root@{clean}"


def _read_public_key_type(pub_path: Path) -> str:
    try:
        text = pub_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        return parts[0] if parts else ""
    return ""


def _validate_colab_keypair(priv_path: Path, pub_path: Path) -> tuple[str, str] | None:
    if not priv_path.is_file() or not pub_path.is_file():
        return None
    key_type = _read_public_key_type(pub_path)
    if key_type == _COLAB_ALLOWED_KEY_PREFIXES[0] or key_type.startswith(_COLAB_ALLOWED_KEY_PREFIXES[1]):
        return (str(priv_path), str(pub_path))
    return None


def resolve_colab_ssh_identity(
    explicit: str = "",
    *,
    home_dir: Path | None = None,
) -> tuple[str, str] | None:
    """Resolve an Ed25519/ECDSA ``(private_key, public_key)`` pair for ``colab ssh --proxy-mode``.

    When ``explicit`` is provided, never silently substitutes another key if the
    configured path is missing or uses an unsupported key type (such as RSA).
    Otherwise probes ``~/.ssh/id_ed25519_colab`` and ``~/.ssh/id_ed25519``.
    """
    raw = str(explicit or "").strip()
    if raw:
        p = Path(raw).expanduser()
        if p.name.endswith(".pub"):
            pub_path = p
            priv_path = p.with_name(p.name[: -len(".pub")])
        else:
            priv_path = p
            pub_path = Path(f"{p}.pub")
        return _validate_colab_keypair(priv_path, pub_path)

    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    ssh_dir = home / ".ssh"
    for name in ("id_ed25519_colab", "id_ed25519"):
        pair = _validate_colab_keypair(ssh_dir / name, ssh_dir / f"{name}.pub")
        if pair is not None:
            return pair
    return None


def build_colab_ssh_proxy_command(
    colab_bin: str,
    session: str,
    pub_key: str,
    *,
    force: bool = True,
    config_path: str | Path | None = None,
) -> str:
    """Return shell-quoted OpenSSH ProxyCommand invoking ``colab ssh --proxy-mode``."""
    parts = [str(colab_bin)]
    if config_path is not None and str(config_path).strip():
        parts.extend(["--config", str(config_path)])
    parts.extend(["ssh", "--proxy-mode"])
    if force:
        parts.append("--force")
    parts.extend(["-s", str(session), "-i", str(pub_key)])
    cmd = shlex.join(parts)
    # Escape '%' so OpenSSH ProxyCommand token expansion never mangles paths or names.
    return cmd.replace("%", "%%")


def build_colab_ssh_options(
    colab_bin: str,
    session: str,
    priv_key: str,
    pub_key: str,
    *,
    force: bool = True,
    config_path: str | Path | None = None,
    server_alive_interval_sec: int = _DEFAULT_SERVER_ALIVE_INTERVAL_SEC,
    server_alive_count_max: int = _DEFAULT_SERVER_ALIVE_COUNT_MAX,
    connect_timeout_sec: int = 15,
) -> list[str]:
    """Return OpenSSH flags for multiplexing a Colab runtime via ``--proxy-mode``."""
    proxy_cmd = build_colab_ssh_proxy_command(
        colab_bin,
        session,
        pub_key,
        force=force,
        config_path=config_path,
    )
    return [
        "-i", str(priv_key),
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", f"ServerAliveInterval={int(server_alive_interval_sec)}",
        "-o", f"ServerAliveCountMax={int(server_alive_count_max)}",
        "-o", "TCPKeepAlive=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
        "-o", f"ProxyCommand={proxy_cmd}",
    ]


def build_colab_ssh_command(
    colab_bin: str,
    session: str,
    priv_key: str,
    pub_key: str,
    *,
    remote_command: str | None = None,
    force: bool = True,
    config_path: str | Path | None = None,
    server_alive_interval_sec: int = 15,
    server_alive_count_max: int = 2,
    connect_timeout_sec: int = 10,
    ssh_bin: str | None = None,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Build a standalone hardened OpenSSH argv for ``colab ssh --proxy-mode`` probes."""
    exe = ssh_bin or resolve_ssh_bin()
    target = build_colab_ssh_target(session)
    base_opts = [
        "-o", "BatchMode=yes",
        "-o", "ControlMaster=no",
        "-o", f"ServerAliveInterval={int(server_alive_interval_sec)}",
        "-o", f"ServerAliveCountMax={int(server_alive_count_max)}",
        "-o", "TCPKeepAlive=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
    ]
    colab_opts = build_colab_ssh_options(
        colab_bin,
        session,
        priv_key,
        pub_key,
        force=force,
        config_path=config_path,
        server_alive_interval_sec=server_alive_interval_sec,
        server_alive_count_max=server_alive_count_max,
        connect_timeout_sec=connect_timeout_sec,
    )
    # Place caller extra_ssh_options first so explicit overrides win under OpenSSH first-match-wins.
    merged = _merge_ssh_options_dedup([*(extra_ssh_options or ()), *base_opts], colab_opts)
    argv = [exe, *merged, target]
    if remote_command:
        argv.append(remote_command)
    return argv


def _extract_raw_colab_accelerator(session_state: dict[str, Any] | None) -> str:
    if not isinstance(session_state, dict):
        return ""
    if "raw_accelerator" in session_state:
        return str(session_state.get("raw_accelerator") or "").strip()
    return str(session_state.get("accelerator") or "").strip()


def evaluate_colab_gpu_session_guard(
    session: str,
    *,
    expected_cuda_arch: str = "",
    session_state: dict[str, Any] | None = None,
    observed_gpu_accelerator: str = "",
) -> tuple[bool, str, str]:
    """Fail-closed check before invoking ``colab ssh --proxy-mode`` on a GPU node.

    Because ``colab ssh --proxy-mode -s <session>`` silently auto-creates a new
    ``variant=DEFAULT&accelerator=NONE`` CPU-only runtime when a session is
    missing or expired, refuse to launch when a GPU is expected (``cuda_arch``
    configured or a non-CPU accelerator was previously observed) and the session
    is unreadable, missing, or reports ``accelerator=NONE``/``CPU``/empty.
    """
    expected_arch = str(expected_cuda_arch or "").strip()
    obs_gpu = str(observed_gpu_accelerator or "").strip()
    if obs_gpu.upper() in ("NONE", "CPU"):
        obs_gpu = ""
    if not expected_arch and not obs_gpu:
        return (True, "", "")

    expect_desc = (
        f"cuda_arch={expected_arch}"
        if expected_arch
        else f"previously observed accelerator={obs_gpu}"
    )
    if session_state is None:
        return (
            False,
            "colab_session_unavailable",
            f"colab_session_unavailable: cannot inspect sessions.json for Colab GPU session "
            f"{session!r} ({expect_desc}); refusing to invoke 'colab ssh --proxy-mode' "
            f"(would risk auto-creating an accelerator=NONE CPU runtime).",
        )
    read_err = str(session_state.get("error") or "").strip()
    if read_err:
        return (
            False,
            "colab_session_unavailable",
            f"colab_session_unavailable: failed to parse sessions.json for Colab GPU session "
            f"{session!r} ({expect_desc}): {read_err}; refusing to invoke 'colab ssh --proxy-mode'.",
        )
    if not session_state.get("exists") or not session_state.get("found"):
        return (
            False,
            "colab_session_missing_or_no_gpu",
            f"colab_session_missing_or_no_gpu: Colab session {session!r} is missing from "
            f"sessions.json (expected GPU: {expect_desc}); refusing to invoke "
            f"'colab ssh --proxy-mode' (which auto-creates an accelerator=NONE CPU runtime). "
            f"Provision a GPU runtime explicitly first.",
        )
    raw_accel = _extract_raw_colab_accelerator(session_state)
    accel_upper = raw_accel.upper()
    if not accel_upper or accel_upper in ("NONE", "CPU"):
        ep = str(session_state.get("endpoint") or "").strip() or "unknown"
        return (
            False,
            "colab_session_downgraded_to_cpu",
            f"colab_session_downgraded_to_cpu: Colab session {session!r} has "
            f"accelerator={raw_accel or 'NONE'} (endpoint={ep}) while node expects GPU "
            f"({expect_desc}); refusing to launch SSH ControlMaster. "
            f"Stop the CPU runtime and provision a GPU runtime explicitly.",
        )
    return (True, "", "")


def evaluate_colab_post_connect_guard(
    session: str,
    *,
    expected_cuda_arch: str = "",
    before_state: dict[str, Any] | None = None,
    after_state: dict[str, Any] | None = None,
    observed_gpu_accelerator: str = "",
) -> tuple[bool, str, str]:
    """Detect silent CPU downgrade or disappearance immediately after SSH proxy startup."""
    before_accel = _extract_raw_colab_accelerator(before_state)
    before_gpu = "" if before_accel.upper() in ("NONE", "CPU") else before_accel
    eff_obs_gpu = str(observed_gpu_accelerator or "").strip() or before_gpu
    ok, reason, err = evaluate_colab_gpu_session_guard(
        session,
        expected_cuda_arch=expected_cuda_arch,
        session_state=after_state,
        observed_gpu_accelerator=eff_obs_gpu,
    )
    if ok:
        return (True, "", "")
    if isinstance(before_state, dict) and before_state.get("found"):
        b_ep = str(before_state.get("endpoint") or "").strip() or "unknown"
        b_acc = before_accel or "NONE"
        a_ep = (
            str(after_state.get("endpoint") or "").strip() or "missing"
            if isinstance(after_state, dict) and after_state.get("found")
            else "missing"
        )
        a_acc = (
            (_extract_raw_colab_accelerator(after_state) or "NONE")
            if isinstance(after_state, dict) and after_state.get("found")
            else "missing"
        )
        if b_ep != a_ep or b_acc != a_acc:
            err = (
                f"{err} (changed during SSH connect: endpoint {b_ep} -> {a_ep}, "
                f"accelerator {b_acc} -> {a_acc})"
            )
    return (False, reason, err)


def safe_job_id(job_id: str) -> str:
    clean = _SAFE_ID_RE.sub("_", str(job_id or "").strip()).strip("._")
    return clean or "job"


def control_socket_dir(explicit: Path | str | None = None) -> Path:
    """Return per-UID private OpenSSH ControlPath directory (mode 0700).

    Short path ``/tmp/rp-ssh-<uid>`` keeps ``%C`` socket names well under the
    Linux 108-byte ``sun_path`` limit.
    """
    uid = os.getuid()
    if explicit is not None and str(explicit).strip():
        d = Path(explicit).expanduser()
    else:
        env_dir = os.environ.get("REVIEW_PANE_SSH_CONTROL_DIR", "").strip()
        d = Path(env_dir).expanduser() if env_dir else Path(f"/tmp/rp-ssh-{uid}")

    if d.is_symlink():
        raise PermissionError(f"SSH control directory must not be a symlink: {d}")
    d.mkdir(parents=True, exist_ok=True)
    st = os.lstat(str(d))
    if st.st_uid != uid:
        raise PermissionError(
            f"SSH control directory {d} owned by uid {st.st_uid}, expected {uid}"
        )
    if (st.st_mode & 0o777) != 0o700:
        os.chmod(str(d), 0o700)
    return d


def resolve_ssh_bin() -> str:
    return shutil.which("ssh") or "/usr/bin/ssh"


def resolve_rsync_bin() -> str | None:
    return shutil.which("rsync")


def build_ssh_options(
    *,
    control_dir: Path | str | None = None,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    control_persist_sec: int = _DEFAULT_CONTROL_PERSIST_SEC,
    server_alive_interval_sec: int = _DEFAULT_SERVER_ALIVE_INTERVAL_SEC,
    server_alive_count_max: int = _DEFAULT_SERVER_ALIVE_COUNT_MAX,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    ctrl_dir = control_dir_path = control_socket_dir(control_dir)
    ctrl_path = f"{control_dir_path}/%C"
    _ = ctrl_dir
    opts = [
        "-o", "ControlMaster=auto",
        "-o", f"ControlPersist={int(control_persist_sec)}",
        "-o", f"ControlPath={ctrl_path}",
        "-o", f"ServerAliveInterval={int(server_alive_interval_sec)}",
        "-o", f"ServerAliveCountMax={int(server_alive_count_max)}",
        "-o", "TCPKeepAlive=yes",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
    ]
    return _merge_ssh_options_dedup(opts, extra_ssh_options)


def build_ssh_base_argv(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    control_persist_sec: int = _DEFAULT_CONTROL_PERSIST_SEC,
    server_alive_interval_sec: int = _DEFAULT_SERVER_ALIVE_INTERVAL_SEC,
    server_alive_count_max: int = _DEFAULT_SERVER_ALIVE_COUNT_MAX,
    ssh_bin: str | None = None,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    target = str(ssh_target or "").strip()
    if not target:
        raise ValueError("ssh_target must not be empty")
    exe = ssh_bin or resolve_ssh_bin()
    opts = build_ssh_options(
        control_dir=control_dir,
        connect_timeout_sec=connect_timeout_sec,
        control_persist_sec=control_persist_sec,
        server_alive_interval_sec=server_alive_interval_sec,
        server_alive_count_max=server_alive_count_max,
        extra_ssh_options=extra_ssh_options,
    )
    return [exe, *opts, target]


def build_ssh_control_argv(
    ssh_target: str,
    control_op: str,
    *,
    control_dir: Path | str | None = None,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    ssh_bin: str | None = None,
) -> list[str]:
    target = str(ssh_target or "").strip()
    if not target:
        raise ValueError("ssh_target must not be empty")
    exe = ssh_bin or resolve_ssh_bin()
    ctrl_dir = control_socket_dir(control_dir)
    return [
        exe,
        "-O", control_op,
        "-o", f"ControlPath={ctrl_dir}/%C",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
        target,
    ]


def check_ssh_master(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 5.0,
) -> str:
    """Return 'alive', 'down', or 'error' for the multiplexed ControlMaster socket."""
    try:
        argv = build_ssh_control_argv(ssh_target, "check", control_dir=control_dir)
    except Exception:
        return "error"
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return "alive" if proc.returncode == 0 else "down"
    except subprocess.TimeoutExpired:
        return "stale"
    except OSError:
        return "error"


_REMOTE_HOLDERS_PROBE_PY = r"""
import json, os, sys, time

def _read_proc_stat(pid):
    try:
        raw = open(f"/proc/{pid}/stat", "rb").read()
    except FileNotFoundError:
        return None
    except OSError:
        return False
    rp = raw.rfind(b")")
    if rp < 0:
        return False
    fields = raw[rp + 2:].split()
    if len(fields) < 3:
        return False
    try:
        return fields[0], int(fields[2])
    except ValueError:
        return fields[0], None

def _alive(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    st = _read_proc_stat(pid)
    if st is None:
        return False
    if st is not False:
        return st[0] != b"Z"
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

def _proc_pgid(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return None
    st = _read_proc_stat(pid)
    if st is None or st is False:
        return None
    return st[1]

def _cmdline_matches(pid, *, require_hold_worker=False):
    try:
        raw = open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        return False
    argv = [p.decode("utf-8", errors="ignore") for p in raw.split(b"\x00") if p]
    if not argv:
        return False
    joined = " ".join(argv)
    if require_hold_worker:
        return ("server.local_gpu" in joined or "local_gpu.py" in joined) and "--hold-worker" in argv
    return True

def _int_opt(v):
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None

def _float_opt(v):
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        val = float(v)
    except (TypeError, ValueError):
        return None
    return val if (val == val) else None

path = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else os.path.expanduser("~/.gemini/antigravity/plugin_data/review-pane/local_gpu_holders.json")
now = time.time()
if not os.path.exists(path):
    print(json.dumps({"ok": True, "exists": False, "probed_at": now, "holders": {}, "leases": {}, "pending_reholds": {}}))
    raise SystemExit(0)
try:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:
    print(json.dumps({"ok": False, "exists": True, "probed_at": now, "error": f"malformed holders json: {exc}", "holders": {}, "leases": {}, "pending_reholds": {}}))
    raise SystemExit(0)
if not isinstance(data, dict):
    print(json.dumps({"ok": False, "exists": True, "probed_at": now, "error": "holders json root is not an object", "holders": {}, "leases": {}, "pending_reholds": {}}))
    raise SystemExit(0)

raw_holders = data.get("holders") if isinstance(data.get("holders"), dict) else {}
raw_leases = data.get("leases") if isinstance(data.get("leases"), dict) else {}
raw_pending = data.get("pending_reholds") if isinstance(data.get("pending_reholds"), dict) else {}

holders = {}
for k, v in raw_holders.items():
    if not isinstance(v, dict):
        continue
    pid = _int_opt(v.get("pid"))
    if pid is None or not _alive(pid) or not _cmdline_matches(pid, require_hold_worker=True):
        continue
    idx = _int_opt(v.get("gpu_index"))
    if idx is None:
        idx = _int_opt(k)
    if idx is None or idx < 0:
        continue
    holders[str(idx)] = {
        "gpu_index": idx,
        "pid": pid,
        "mib": _int_opt(v.get("mib")) or 0,
        "numa_node": _int_opt(v.get("numa_node")),
        "pci_bus_id": str(v.get("pci_bus_id") or ""),
        "started_at": str(v.get("started_at") or ""),
        "label": str(v.get("label") or "").strip(),
    }

leases = {}
for k, v in raw_leases.items():
    if not isinstance(v, dict):
        continue
    lid = str(v.get("lease_id") or k or "").strip()
    if not lid:
        continue
    owner_pid = _int_opt(v.get("owner_pid"))
    sentinel_pid = _int_opt(v.get("handoff_sentinel_pid"))
    owner_pgid = None
    if owner_pid is not None:
        if not _alive(owner_pid):
            continue
        owner_pgid = _proc_pgid(owner_pid)
        pid_verified = True
    elif sentinel_pid is not None:
        if not _alive(sentinel_pid) or not _cmdline_matches(sentinel_pid, require_hold_worker=True):
            continue
        owner_pgid = _proc_pgid(sentinel_pid)
        pid_verified = True
    else:
        pid_verified = False
    idx = _int_opt(v.get("gpu_index"))
    if idx is None or idx < 0:
        continue
    leases[lid] = {
        "lease_id": lid,
        "gpu_index": idx,
        "owner_pid": owner_pid,
        "owner_pgid": owner_pgid,
        "pid_verified": pid_verified,
        "label": str(v.get("label") or "").strip(),
        "acquired_at": str(v.get("acquired_at") or v.get("leased_at") or ""),
        "started_at": str(v.get("started_at") or v.get("acquired_at") or v.get("leased_at") or ""),
        "workload_class": str(v.get("workload_class") or "default").strip() or "default",
        "was_held": bool(v.get("was_held", False)),
        "rehold_on_release": bool(v.get("rehold_on_release", False)),
    }

pending = {}
for k, v in raw_pending.items():
    if not isinstance(v, dict):
        continue
    deadline_epoch = _float_opt(v.get("deadline_epoch"))
    if deadline_epoch is None or deadline_epoch <= now:
        continue
    idx = _int_opt(v.get("gpu_index"))
    if idx is None:
        idx = _int_opt(k)
    if idx is None or idx < 0:
        continue
    pending[str(idx)] = {
        "gpu_index": idx,
        "owner_pid": _int_opt(v.get("owner_pid")),
        "label": str(v.get("label") or "").strip(),
        "started_at": str(v.get("started_at") or v.get("created_at") or ""),
        "deadline_epoch": deadline_epoch,
    }

print(json.dumps({
    "ok": True,
    "exists": True,
    "probed_at": now,
    "holders": holders,
    "leases": leases,
    "pending_reholds": pending,
}))
""".strip()


def probe_remote_ssh_gpu_holders(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    holders_path: str = DEFAULT_REMOTE_HOLDERS_PATH,
    timeout_sec: float = DEFAULT_REMOTE_GPU_PROBE_TIMEOUT_SEC,
    connect_timeout_sec: int = DEFAULT_REMOTE_GPU_CONNECT_TIMEOUT_SEC,
    ssh_bin: str | None = None,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Probe remote ``local_gpu_holders.json`` and verify PID liveness in one fast SSH call.

    Never raises; returns ``{"ok": bool, "exists": bool | None, "probed_at": float,
    "holders": dict, "leases": dict, "pending_reholds": dict, "error": str}``.
    """
    now = time.time()
    empty: dict[str, Any] = {
        "ok": False,
        "exists": None,
        "probed_at": now,
        "holders": {},
        "leases": {},
        "pending_reholds": {},
        "error": "",
    }
    try:
        base_argv = build_ssh_base_argv(
            ssh_target,
            control_dir=control_dir,
            connect_timeout_sec=connect_timeout_sec,
            ssh_bin=ssh_bin,
            extra_ssh_options=extra_ssh_options,
        )
    except Exception as exc:
        empty["error"] = f"invalid ssh target: {exc}"
        return empty

    remote_cmd = (
        f"python3 -c {shlex.quote(_REMOTE_HOLDERS_PROBE_PY)} {shlex.quote(str(holders_path))}"
    )
    try:
        proc = subprocess.run(
            [*base_argv, remote_cmd],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=max(0.5, float(timeout_sec)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        empty["error"] = f"ssh gpu probe timed out after {float(timeout_sec):.1f}s"
        return empty
    except OSError as exc:
        empty["error"] = f"ssh gpu probe exec error: {exc}"
        return empty

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1][:200] if err_tail else f"ssh exited {proc.returncode}"
        empty["error"] = msg
        return empty

    out_text = (proc.stdout or "").strip()
    if not out_text:
        empty["error"] = "empty ssh gpu probe output"
        return empty

    try:
        parsed = json.loads(out_text.splitlines()[-1])
    except Exception as exc:
        empty["error"] = f"malformed probe output: {exc}"
        return empty

    if not isinstance(parsed, dict):
        empty["error"] = "probe output is not a JSON object"
        return empty

    raw_probed_at = parsed.get("probed_at")
    try:
        probed_at = float(raw_probed_at) if raw_probed_at not in (None, "") else now
    except (TypeError, ValueError):
        probed_at = now
    return {
        "ok": bool(parsed.get("ok", False)),
        "exists": parsed.get("exists"),
        "probed_at": probed_at,
        "holders": parsed.get("holders") if isinstance(parsed.get("holders"), dict) else {},
        "leases": parsed.get("leases") if isinstance(parsed.get("leases"), dict) else {},
        "pending_reholds": (
            parsed.get("pending_reholds") if isinstance(parsed.get("pending_reholds"), dict) else {}
        ),
        "error": str(parsed.get("error") or ""),
    }


def close_ssh_master(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 5.0,
    cancel_event: threading.Event | None = None,
    proc_tracker: SyncProcTracker | None = None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return False
    if timeout_sec <= 0:
        return False
    try:
        argv = build_ssh_control_argv(ssh_target, "exit", control_dir=control_dir)
    except Exception:
        return False
    try:
        completed, rc, _out, _err, _reason = _run_cancellable_cmd(
            argv,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
            proc_tracker=proc_tracker,
            devnull_stdio=True,
            reap_grace_sec=min(1.0, max(0.2, timeout_sec)),
        )
        return completed and rc == 0
    except OSError:
        return False


def make_pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
    """Return a Linux PR_SET_PDEATHSIG preexec_fn without calling os.setsid().

    Pair this with ``start_new_session=True`` so Python creates the new session
    and the preexec hook does not fail with EPERM from a duplicate setsid().
    Resolves ``libc.prctl`` in the parent process before ``fork()`` so the
    post-fork hook never calls ``dlopen()`` in a multithreaded process.
    """
    if not sys.platform.startswith("linux"):
        return None
    prctl_fn = _get_linux_prctl()

    def _preexec() -> None:
        if prctl_fn is not None:
            try:
                prctl_fn(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            except OSError:
                pass
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGKILL)

    return _preexec


def _read_proc_stat_fields(pid: int) -> tuple[bytes, int] | None:
    """Return ``(state_byte, pgrp)`` for ``/proc/<pid>/stat`` on Linux, or None."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    rparen = raw.rfind(b")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2:].split()
    if len(fields) < 3:
        return None
    try:
        return fields[0], int(fields[2])
    except ValueError:
        return None


def _pgid_has_non_zombie_proc(
    pgid: int,
    known_pids: set[int] | None = None,
) -> bool | None:
    """On Linux, return True if any non-zombie /proc/<pid> belongs to ``pgid``.

    When ``known_pids`` is provided, checks cached member PIDs first (O(k)
    stat reads) and only falls back to a full ``/proc`` scan if none remain
    active. Returns None when ``/proc`` is unavailable so callers fall back
    to ``killpg(0)``.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    if known_pids:
        stale: list[int] = []
        found = False
        for pid in list(known_pids):
            st = _read_proc_stat_fields(pid)
            if st is None or st[1] != pgid or st[0] in (b"Z", b"X", b"x"):
                stale.append(pid)
            else:
                found = True
        for pid in stale:
            known_pids.discard(pid)
        if found:
            return True
    try:
        entries = list(os.scandir(proc_root))
    except OSError:
        return None
    live_members: set[int] = set()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        st = _read_proc_stat_fields(pid)
        if st is None or st[1] != pgid or st[0] in (b"Z", b"X", b"x"):
            continue
        live_members.add(pid)
    if known_pids is not None:
        known_pids.update(live_members)
    return bool(live_members)


def _pgid_is_alive(pgid: int, known_pids: set[int] | None = None) -> bool:
    if pgid <= 1 or not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        if known_pids is not None:
            known_pids.clear()
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    non_zombie = _pgid_has_non_zombie_proc(pgid, known_pids=known_pids)
    return True if non_zombie is None else non_zombie


def _send_group_signal(proc: subprocess.Popen[Any], sig: int) -> None:
    sent = False
    if hasattr(os, "killpg") and proc.pid > 1:
        try:
            os.killpg(proc.pid, sig)
            sent = True
        except ProcessLookupError:
            sent = False
        except OSError:
            sent = False
    if not sent and proc.poll() is None:
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except OSError:
            pass


def terminate_session_group(
    proc: subprocess.Popen[Any],
    *,
    timeout_sec: float = 1.0,
    allow_reaped_pgid: bool = False,
    known_pids: set[int] | None = None,
) -> int:
    """Terminate a child spawned with ``start_new_session=True`` AND its entire PGID.

    Checks ``_pgid_is_alive(pgid)`` (ignoring zombies on Linux) after the direct
    child exits so grandchildren that ignore or trap SIGTERM are escalated to
    SIGKILL instead of leaking the process group. Note that when the direct
    child is already reaped (``allow_reaped_pgid=True``), checking cached
    ``known_pids`` shrinks the probe-to-signal window, though POSIX cannot
    guarantee zero theoretical reuse race once the last group member exits.
    """
    pgid = proc.pid
    was_alive = proc.poll() is None
    if not was_alive and not (allow_reaped_pgid and _pgid_is_alive(pgid, known_pids=known_pids)):
        return int(proc.returncode if proc.returncode is not None else 0)

    _send_group_signal(proc, signal.SIGTERM)
    term_deadline = time.monotonic() + max(0.05, float(timeout_sec))
    while True:
        rc = proc.poll()
        pgid_alive = _pgid_is_alive(pgid, known_pids=known_pids)
        if rc is not None and not pgid_alive:
            return int(rc)
        if time.monotonic() >= term_deadline:
            break
        time.sleep(0.02)

    if proc.poll() is None or _pgid_is_alive(pgid, known_pids=known_pids):
        _send_group_signal(proc, signal.SIGKILL)
        kill_deadline = time.monotonic() + min(1.0, max(0.2, float(timeout_sec)))
        while True:
            rc = proc.poll()
            pgid_alive = _pgid_is_alive(pgid, known_pids=known_pids)
            if rc is not None and not pgid_alive:
                return int(rc)
            if time.monotonic() >= kill_deadline:
                break
            time.sleep(0.02)

    rc = proc.poll()
    return int(rc if rc is not None else 137)


def call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn`` passing only the keyword arguments its signature accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return fn(*args, **filtered)


class TrackedProc:
    """Per-Popen handle serializing ``poll()`` and PGID termination.

    Prevents PID-reuse ``killpg`` races when a cancel thread and a worker
    thread race on the same child subprocess.
    """

    def __init__(self, proc: subprocess.Popen[Any]) -> None:
        self.proc = proc
        self.lock = threading.Lock()
        self.unregistered = False
        self._group_live_after_exit = False
        self._ever_seen_empty = False
        self._known_pids: set[int] = {proc.pid} if proc.pid > 1 else set()

    def _group_alive_locked(self) -> bool:
        """Probe whether direct child or any non-zombie PGID member is still alive.

        Only marks ``_ever_seen_empty = True`` after an actual PGID probe
        confirms no non-zombie members remain.
        """
        if self.unregistered or self._ever_seen_empty:
            return False
        rc = self.proc.poll()
        if rc is None:
            self._group_live_after_exit = True
            return True
        if _pgid_is_alive(self.proc.pid, known_pids=self._known_pids):
            self._group_live_after_exit = True
            return True
        self._ever_seen_empty = True
        return False

    def poll(self) -> int | None:
        with self.lock:
            if self.proc.returncode is not None:
                return self.proc.returncode
            rc = self.proc.poll()
            if rc is not None and not self._ever_seen_empty:
                if _pgid_is_alive(self.proc.pid, known_pids=self._known_pids):
                    self._group_live_after_exit = True
                else:
                    self._ever_seen_empty = True
            return rc

    def cleanup_if_alive(self, *, timeout_sec: float = 1.0) -> int | None:
        """Terminate direct child or leftover live PGID members if still active."""
        with self.lock:
            if not self._group_alive_locked():
                return self.proc.returncode
            res = terminate_session_group(
                self.proc,
                timeout_sec=timeout_sec,
                allow_reaped_pgid=self._group_live_after_exit,
                known_pids=self._known_pids,
            )
            if not _pgid_is_alive(self.proc.pid, known_pids=self._known_pids):
                self._ever_seen_empty = True
            return res

    def terminate(self, *, timeout_sec: float = 1.0) -> int | None:
        return self.cleanup_if_alive(timeout_sec=timeout_sec)

    def send_sigterm_locked(self) -> bool:
        with self.lock:
            if not self._group_alive_locked():
                return False
            _send_group_signal(self.proc, signal.SIGTERM)
            return True

    def is_alive_locked(self) -> bool:
        with self.lock:
            return self._group_alive_locked()

    def send_sigkill_locked(self) -> bool:
        with self.lock:
            if not self._group_alive_locked():
                return False
            _send_group_signal(self.proc, signal.SIGKILL)
            return True


class SyncProcTracker:
    """Thread-safe registry of live sync child subprocesses keyed by object identity.

    Uses ``id(proc)`` (and identity verification on unregister) so PID reuse
    between concurrent workers can never overwrite or drop a live entry, and
    implements two-phase batched ``terminate_all()`` so N hung nodes share one
    bounded SIGTERM/SIGKILL grace window instead of blocking N * grace.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[int, TrackedProc] = {}

    def register(self, proc: subprocess.Popen[Any]) -> TrackedProc:
        entry = TrackedProc(proc)
        with self._lock:
            self._entries[id(proc)] = entry
        return entry

    def unregister(self, proc: subprocess.Popen[Any]) -> None:
        key = id(proc)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.proc is proc:
                self._entries.pop(key, None)
            else:
                entry = None
        if entry is not None:
            with entry.lock:
                entry.unregistered = True

    def terminate_all(self, *, timeout_sec: float = 1.0) -> int:
        with self._lock:
            snapshot = list(self._entries.values())
        if not snapshot:
            return 0

        signalled: list[TrackedProc] = []
        for entry in snapshot:
            try:
                if entry.send_sigterm_locked():
                    signalled.append(entry)
            except Exception:
                pass
        if not signalled:
            return 0

        term_deadline = time.monotonic() + max(0.05, float(timeout_sec))
        remaining = signalled
        while remaining:
            still_alive = [e for e in remaining if e.is_alive_locked()]
            if not still_alive or time.monotonic() >= term_deadline:
                remaining = still_alive
                break
            time.sleep(0.02)

        if remaining:
            for entry in remaining:
                try:
                    entry.send_sigkill_locked()
                except Exception:
                    pass
            kill_deadline = time.monotonic() + min(1.0, max(0.2, float(timeout_sec)))
            while time.monotonic() < kill_deadline:
                if not any(e.is_alive_locked() for e in remaining):
                    break
                time.sleep(0.02)
        return len(signalled)


def _poll_proc(proc: subprocess.Popen[Any], tracked: TrackedProc | None) -> int | None:
    return tracked.poll() if tracked is not None else proc.poll()


def _terminate_proc(
    proc: subprocess.Popen[Any],
    tracked: TrackedProc | None,
    *,
    timeout_sec: float,
) -> int:
    if tracked is not None:
        rc = tracked.terminate(timeout_sec=timeout_sec)
        if rc is not None:
            return int(rc)
    return int(terminate_session_group(proc, timeout_sec=timeout_sec))


def _close_pipe_quietly(pipe: Any) -> None:
    if pipe is None:
        return
    try:
        pipe.close()
    except OSError:
        pass


def communicate_with_cancel(
    proc: subprocess.Popen[bytes],
    *,
    input_bytes: bytes | None = None,
    timeout_sec: float,
    cancel_event: threading.Event | None = None,
    reap_grace_sec: float = 1.0,
    poll_sec: float = 0.05,
    tracked: TrackedProc | None = None,
) -> tuple[bool, int, bytes, bytes, str]:
    """Communicate with a binary-mode POSIX Popen child with cancel + hard deadline.

    Uses non-blocking ``selectors`` pipe multiplexing (POSIX/Linux). Always
    terminates the child process group on cancellation or deadline expiry.
    Returns ``(completed, returncode, stdout_bytes, stderr_bytes, stop_reason)``
    where ``stop_reason`` is ``""``, ``"cancelled"``, or ``"timeout"``.
    """
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    sel = selectors.DefaultSelector()
    stdin_view = memoryview(input_bytes) if input_bytes else None
    stdin_sent = 0

    try:
        if proc.stdin is not None:
            if stdin_view is None:
                _close_pipe_quietly(proc.stdin)
            else:
                try:
                    os.set_blocking(proc.stdin.fileno(), False)
                    sel.register(proc.stdin, selectors.EVENT_WRITE, "stdin")
                except (OSError, ValueError):
                    _close_pipe_quietly(proc.stdin)

        for pipe, tag in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
            if pipe is not None:
                try:
                    os.set_blocking(pipe.fileno(), False)
                    sel.register(pipe, selectors.EVENT_READ, tag)
                except (OSError, ValueError):
                    _close_pipe_quietly(pipe)

        while True:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_proc(proc, tracked, timeout_sec=reap_grace_sec)
                return False, -1, b"".join(out_chunks), b"".join(err_chunks), "cancelled"

            rem = deadline - time.monotonic()
            if rem <= 0:
                _terminate_proc(proc, tracked, timeout_sec=reap_grace_sec)
                return False, -1, b"".join(out_chunks), b"".join(err_chunks), "timeout"

            if not sel.get_map():
                rc = _poll_proc(proc, tracked)
                if rc is not None:
                    return True, int(rc), b"".join(out_chunks), b"".join(err_chunks), ""
                wait_slice = min(poll_sec, max(0.005, rem))
                if cancel_event is not None:
                    cancel_event.wait(timeout=wait_slice)
                else:
                    time.sleep(wait_slice)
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
                        _close_pipe_quietly(pipe)
                        continue
                    if stdin_sent >= len(stdin_view):
                        try:
                            sel.unregister(pipe)
                        except KeyError:
                            pass
                        _close_pipe_quietly(pipe)
                else:
                    try:
                        chunk = os.read(pipe.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    except (OSError, ValueError):
                        chunk = b""
                    if not chunk:
                        try:
                            sel.unregister(pipe)
                        except KeyError:
                            pass
                        _close_pipe_quietly(pipe)
                    elif tag == "stdout":
                        out_chunks.append(chunk)
                    else:
                        err_chunks.append(chunk)
    finally:
        for key in list(sel.get_map().values()):
            try:
                sel.unregister(key.fileobj)
            except KeyError:
                pass
        sel.close()
        _close_pipe_quietly(proc.stdin)
        _close_pipe_quietly(proc.stdout)
        _close_pipe_quietly(proc.stderr)


def _run_cancellable_cmd(
    argv: list[str],
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None = None,
    proc_tracker: SyncProcTracker | None = None,
    devnull_stdio: bool = False,
    reap_grace_sec: float = 1.0,
    env: dict[str, str] | None = None,
    cleanup_pgid_on_success: bool = True,
) -> tuple[bool, int, str, str, str]:
    """Spawn a command in its own session and wait with cancel + hard timeout."""
    if cancel_event is not None and cancel_event.is_set():
        return False, -1, "", "", "cancelled"
    if timeout_sec <= 0:
        return False, -1, "", "", "timeout"
    preexec = make_pdeathsig_preexec(os.getpid())
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if devnull_stdio else subprocess.PIPE,
        stderr=subprocess.DEVNULL if devnull_stdio else subprocess.PIPE,
        env=env,
        start_new_session=True,
        preexec_fn=preexec,
    )
    tracked = proc_tracker.register(proc) if proc_tracker is not None else TrackedProc(proc)
    succeeded = False
    try:
        completed, rc, out_b, err_b, reason = communicate_with_cancel(
            proc,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
            reap_grace_sec=reap_grace_sec,
            tracked=tracked,
        )
        succeeded = bool(completed and rc == 0 and (cancel_event is None or not cancel_event.is_set()))
        return (
            completed,
            rc,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
            reason,
        )
    finally:
        if cleanup_pgid_on_success or not succeeded:
            tracked.cleanup_if_alive(timeout_sec=reap_grace_sec)
        if proc_tracker is not None:
            proc_tracker.unregister(proc)
        else:
            with tracked.lock:
                tracked.unregistered = True


def warm_ssh_master(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 15.0,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    cancel_event: threading.Event | None = None,
    proc_tracker: SyncProcTracker | None = None,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
    env: dict[str, str] | None = None,
    pre_retry_check: Callable[[], bool] | None = None,
) -> bool:
    """Establish the OpenSSH ControlMaster socket with DEVNULL stdio so it never hangs pipes.

    If the first attempt fails (e.g. stale ControlMaster socket or dropped proxy),
    cleanly closes any dead socket and retries once within the remaining timeout
    (unless ``pre_retry_check`` returns False). On success, leaves the daemonized
    ControlMaster process group alive.
    """
    if cancel_event is not None and cancel_event.is_set():
        return False
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    argv = [
        *build_ssh_base_argv(
            ssh_target,
            control_dir=control_dir,
            connect_timeout_sec=connect_timeout_sec,
            extra_ssh_options=extra_ssh_options,
        ),
        "true",
    ]
    try:
        for attempt in range(2):
            if cancel_event is not None and cancel_event.is_set():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            completed, rc, _out, _err, _reason = _run_cancellable_cmd(
                argv,
                timeout_sec=rem,
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
                devnull_stdio=True,
                reap_grace_sec=1.0,
                env=env,
                cleanup_pgid_on_success=False,
            )
            if completed and rc == 0 and (cancel_event is None or not cancel_event.is_set()):
                return True
            if attempt == 0 and rc == 255 and (cancel_event is None or not cancel_event.is_set()):
                if pre_retry_check is not None and not pre_retry_check():
                    return False
                rem_after = deadline - time.monotonic()
                if rem_after > 0.5:
                    close_ssh_master(
                        ssh_target,
                        control_dir=control_dir,
                        timeout_sec=min(3.0, rem_after),
                        cancel_event=cancel_event,
                        proc_tracker=proc_tracker,
                    )
                    continue
            return False
        return False
    except OSError:
        return False


def remote_pgid_file_expr(job_id: str, pgid_file: str | None = None) -> str:
    if pgid_file:
        return shlex.quote(pgid_file)
    sid = safe_job_id(job_id)
    return f'"$HOME/.cache/review-pane/jobs/{sid}.pgid"'


def parse_pgid_marker(line: str) -> int | None:
    stripped = line.strip()
    if not stripped.startswith(_PGID_MARKER_PREFIX):
        return None
    raw = stripped[len(_PGID_MARKER_PREFIX):].strip()
    if raw.isdigit():
        val = int(raw)
        if val > 1:
            return val
    return None


def build_remote_pgid_launcher(
    job_id: str,
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    pgid_file: str | None = None,
    started_guard: bool = False,
) -> str:
    """Build a POSIX shell command that runs `cmd` in its own session/PGID.

    Writes the remote PGID to `~/.cache/review-pane/jobs/<job_id>.pgid`, emits
    `__RP_PGID__=<pgid>` on stdout for immediate capture, forwards TERM/INT to
    the child process group, and removes the `.pgid` file on exit. When
    ``started_guard=True``, atomically creates a ``.started`` file with
    ``set -C`` before launching so a retry after a dropped SSH stream never
    double-executes the command.
    """
    if not cmd:
        raise ValueError("cmd must not be empty")
    pgid_expr = remote_pgid_file_expr(job_id, pgid_file=pgid_file)
    sid = safe_job_id(job_id)
    inner_lines = [
        f"PGID_FILE={pgid_expr}",
        'mkdir -p "$(dirname "$PGID_FILE")"',
    ]
    if started_guard:
        guard_expr = f'"$(dirname "$PGID_FILE")/{sid}.started"'
        inner_lines.extend([
            f"STARTED_FILE={guard_expr}",
            'find "$(dirname "$STARTED_FILE")" -maxdepth 1 -name \'*.started\' -mtime +1 -delete 2>/dev/null || true',
            f'(set -C; printf \'%s\\n\' "$$" > "$STARTED_FILE") 2>/dev/null || {{ printf \'{_ALREADY_STARTED_MARKER}\\n\'; exit 1; }}',
        ])
    inner_lines.extend([
        'printf \'%s\\n\' "$$" > "$PGID_FILE"',
        f"printf '{_PGID_MARKER_PREFIX}%s\\n' \"$$\"",
        'cleanup() { rm -f "$PGID_FILE"; }',
        "trap cleanup EXIT",
    ])
    if cwd:
        inner_lines.append(f"cd {shlex.quote(cwd)} || exit 1")
    exec_parts: list[str] = []
    if env:
        exec_parts.append("env")
        for k, v in env.items():
            key = str(k).strip()
            if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            exec_parts.append(f"{key}={v}")
    exec_parts.extend(str(x) for x in cmd)
    quoted_exec = " ".join(shlex.quote(p) for p in exec_parts)
    inner_lines.extend([
        f"{quoted_exec} &",
        "CHILD_PID=$!",
        "trap 'kill -TERM \"$CHILD_PID\" 2>/dev/null || true; wait \"$CHILD_PID\" 2>/dev/null; exit $?' TERM INT",
        'wait "$CHILD_PID"',
        "RC=$?",
        'exit "$RC"',
    ])
    inner_script = "\n".join(inner_lines)
    quoted_inner = shlex.quote(inner_script)
    return (
        "if command -v setsid >/dev/null 2>&1 && setsid -w true >/dev/null 2>&1; then "
        f"exec setsid -w sh -c {quoted_inner}; "
        "else "
        f"exec sh -c {quoted_inner}; "
        "fi"
    )


def build_remote_reap_cmd(
    job_id: str,
    remote_pgid: int | None = None,
    *,
    grace_sec: float = 2.0,
    pgid_file: str | None = None,
) -> str:
    pgid_expr = remote_pgid_file_expr(job_id, pgid_file=pgid_file)
    known = int(remote_pgid) if isinstance(remote_pgid, int) and remote_pgid > 1 else 0
    steps = max(1, int(round(max(0.2, grace_sec) / 0.2)))
    return (
        f"PGID_FILE={pgid_expr}; "
        f"PGID={known}; "
        'if [ "$PGID" -le 1 ] && [ -f "$PGID_FILE" ]; then '
        'PGID=$(cat "$PGID_FILE" 2>/dev/null | tr -cd "0-9"); '
        "fi; "
        'if [ -n "$PGID" ] && [ "$PGID" -gt 1 ] 2>/dev/null; then '
        'if kill -0 "-$PGID" 2>/dev/null || kill -0 "$PGID" 2>/dev/null; then '
        'kill -TERM "-$PGID" 2>/dev/null || kill -TERM "$PGID" 2>/dev/null || true; '
        f"i=0; while [ $i -lt {steps} ]; do "
        '(kill -0 "-$PGID" 2>/dev/null || kill -0 "$PGID" 2>/dev/null) || break; '
        "sleep 0.2; i=$((i + 1)); done; "
        'if kill -0 "-$PGID" 2>/dev/null || kill -0 "$PGID" 2>/dev/null; then '
        'kill -KILL "-$PGID" 2>/dev/null || kill -KILL "$PGID" 2>/dev/null || true; '
        "fi; "
        "echo REAPED=$PGID; "
        "else echo ALREADY_EXITED=$PGID; fi; "
        "else echo NO_PGID; fi; "
        'rm -f "$PGID_FILE"'
    )


def reap_remote_pgid(
    ssh_target: str,
    job_id: str,
    remote_pgid: int | None = None,
    *,
    control_dir: Path | str | None = None,
    grace_sec: float = 2.0,
    timeout_sec: float = 15.0,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
    env: dict[str, str] | None = None,
    allow_cold_proxy: bool = True,
) -> dict[str, Any]:
    """Terminate a remote process group over multiplexed SSH and remove its pgid file.

    When ``allow_cold_proxy=False``, refuses to open a new connection or invoke
    ``ProxyCommand`` (uses ``ControlMaster=no`` + ``ProxyCommand=/bin/false``)
    and never closes/retries on ``rc == 255``. This guarantees stop/cancel and
    orphan recovery can never auto-create a stopped Colab runtime.
    """
    reap_script = build_remote_reap_cmd(job_id, remote_pgid=remote_pgid, grace_sec=grace_sec)
    last_err = ""
    attempts = 2 if allow_cold_proxy else 1
    for attempt in range(attempts):
        if not allow_cold_proxy:
            if check_ssh_master(
                ssh_target,
                control_dir=control_dir,
                timeout_sec=min(5.0, max(0.5, float(timeout_sec))),
            ) != "alive":
                return {
                    "ok": False,
                    "returncode": -1,
                    "output": "",
                    "error": "ssh master not alive (cold proxy disabled)",
                    "reaped": False,
                }
            ctrl_dir = control_socket_dir(control_dir)
            argv = [
                resolve_ssh_bin(),
                "-o", "ControlMaster=no",
                "-o", f"ControlPath={ctrl_dir}/%C",
                "-o", "ProxyCommand=/bin/false",
                "-o", "BatchMode=yes",
                "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
                ssh_target,
                reap_script,
            ]
        else:
            argv = [
                *build_ssh_base_argv(
                    ssh_target,
                    control_dir=control_dir,
                    connect_timeout_sec=connect_timeout_sec,
                    extra_ssh_options=extra_ssh_options,
                ),
                reap_script,
            ]
        try:
            proc = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_sec,
                check=False,
            )
            if allow_cold_proxy and proc.returncode == 255 and attempt == 0:
                close_ssh_master(ssh_target, control_dir=control_dir)
                continue
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": out,
                "error": err,
                "reaped": "REAPED=" in out,
            }
        except subprocess.TimeoutExpired:
            last_err = f"reap timed out after {timeout_sec}s"
        except OSError as exc:
            last_err = str(exc)
            break
    return {"ok": False, "returncode": -1, "output": "", "error": last_err, "reaped": False}


def _validate_sync_paths(local_worktree: str, remote_dest: str) -> tuple[Path, str]:
    wt = Path(local_worktree).expanduser().resolve()
    if not wt.is_dir():
        raise ValueError(f"local worktree does not exist: {local_worktree}")
    dest = str(remote_dest or "").strip()
    if (
        not dest
        or dest in ("/", ".", "..")
        or not dest.startswith("/")
        or "\x00" in dest
        or "\n" in dest
        or "\r" in dest
        or ".." in dest.split("/")
    ):
        raise ValueError(f"invalid remote destination path: {remote_dest!r}")
    return wt, dest


def sync_worktree_ssh(
    ssh_target: str,
    local_worktree: str,
    remote_dest: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 120.0,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    excludes: tuple[str, ...] = _DEFAULT_SYNC_EXCLUDES,
    cancel_event: threading.Event | None = None,
    proc_tracker: SyncProcTracker | None = None,
    reap_grace_sec: float = 1.0,
    extra_ssh_options: list[str] | tuple[str, ...] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Sync a local worktree to a remote SSH path over ControlMaster.

    Uses ``rsync -az --delete`` when available, falling back to streaming
    ``tar czf -`` over the multiplexed SSH connection. All child subprocesses
    run in their own session (``start_new_session=True``) and their process
    groups are terminated promptly when ``cancel_event`` is set or the deadline
    expires.
    """
    t0 = time.monotonic()
    deadline = t0 + max(0.0, float(timeout_sec))
    wt, dest = _validate_sync_paths(local_worktree, remote_dest)

    def _cancelled_result(method: str) -> dict[str, Any]:
        return {
            "ok": False,
            "method": method,
            "error": "sync cancelled after deadline",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    def _timeout_result(method: str) -> dict[str, Any]:
        return {
            "ok": False,
            "method": method,
            "error": f"sync timed out after {timeout_sec:.1f}s",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result("cancelled")

    mkdir_cmd = f"mkdir -p {shlex.quote(dest)}"
    mkdir_argv = [
        *build_ssh_base_argv(
            ssh_target,
            control_dir=control_dir,
            connect_timeout_sec=connect_timeout_sec,
            extra_ssh_options=extra_ssh_options,
        ),
        mkdir_cmd,
    ]
    mkdir_timeout = min(30.0, max(0.0, deadline - time.monotonic()))
    completed, prep_rc, prep_out, prep_err, stop_reason = _run_cancellable_cmd(
        mkdir_argv,
        timeout_sec=mkdir_timeout,
        cancel_event=cancel_event,
        proc_tracker=proc_tracker,
        reap_grace_sec=reap_grace_sec,
        env=env,
    )
    if not completed:
        return _cancelled_result("mkdir") if stop_reason == "cancelled" else _timeout_result("mkdir")

    if prep_rc != 0:
        if prep_rc == 255:
            if cancel_event is not None and cancel_event.is_set():
                return _cancelled_result("mkdir")
            close_ssh_master(
                ssh_target,
                control_dir=control_dir,
                timeout_sec=min(5.0, max(0.0, deadline - time.monotonic())),
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
            )
            if cancel_event is not None and cancel_event.is_set():
                return _cancelled_result("mkdir")
            rem_warm = deadline - time.monotonic()
            if rem_warm <= 0:
                return _timeout_result("mkdir")
            warm_ssh_master(
                ssh_target,
                control_dir=control_dir,
                timeout_sec=min(max(15.0, float(connect_timeout_sec) + 5.0), rem_warm),
                connect_timeout_sec=connect_timeout_sec,
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
                extra_ssh_options=extra_ssh_options,
                env=env,
            )
            mkdir_timeout = min(30.0, max(0.0, deadline - time.monotonic()))
            completed, prep_rc, prep_out, prep_err, stop_reason = _run_cancellable_cmd(
                mkdir_argv,
                timeout_sec=mkdir_timeout,
                cancel_event=cancel_event,
                proc_tracker=proc_tracker,
                reap_grace_sec=reap_grace_sec,
                env=env,
            )
            if not completed:
                return _cancelled_result("mkdir") if stop_reason == "cancelled" else _timeout_result("mkdir")
        if prep_rc != 0:
            return {
                "ok": False,
                "method": "mkdir",
                "error": (prep_err or prep_out or f"ssh mkdir failed ({prep_rc})").strip(),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }

    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result("cancelled")
    rem = deadline - time.monotonic()
    if rem <= 0:
        return _timeout_result("timeout")

    rsync_bin = resolve_rsync_bin()
    if rsync_bin:
        ssh_e = shlex.join([
            resolve_ssh_bin(),
            *build_ssh_options(
                control_dir=control_dir,
                connect_timeout_sec=connect_timeout_sec,
                extra_ssh_options=extra_ssh_options,
            ),
        ])
        # `-s` (--secluded-args / --protect-args) sends remote paths over the rsync
        # protocol directly so the remote shell never interprets metacharacters.
        cmd = [rsync_bin, "-azs", "--delete", "-e", ssh_e]
        for pat in excludes:
            cmd.extend(["--exclude", pat])
        cmd.extend([f"{wt}/", f"{ssh_target}:{dest}/"])
        completed, rc, out, err, stop_reason = _run_cancellable_cmd(
            cmd,
            timeout_sec=rem,
            cancel_event=cancel_event,
            proc_tracker=proc_tracker,
            reap_grace_sec=reap_grace_sec,
            env=env,
        )
        if not completed:
            return _cancelled_result("rsync") if stop_reason == "cancelled" else _timeout_result("rsync")
        return {
            "ok": rc == 0,
            "method": "rsync",
            "dest": dest,
            "error": "" if rc == 0 else (err or out).strip()[:500],
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    tar_cmd = ["tar", "czf", "-"]
    for pat in excludes:
        tar_cmd.extend(["--exclude", pat])
    tar_cmd.extend(["-C", str(wt), "."])
    ssh_untar_argv = [
        *build_ssh_base_argv(
            ssh_target,
            control_dir=control_dir,
            connect_timeout_sec=connect_timeout_sec,
            extra_ssh_options=extra_ssh_options,
        ),
        f"tar xzf - -C {shlex.quote(dest)}",
    ]
    preexec = make_pdeathsig_preexec(os.getpid())
    tar_proc = subprocess.Popen(
        tar_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=preexec,
    )
    tar_tracked = proc_tracker.register(tar_proc) if proc_tracker is not None else TrackedProc(tar_proc)
    tar_err_chunks: list[bytes] = []

    def _drain_tar_stderr() -> None:
        if tar_proc.stderr is None:
            return
        try:
            while True:
                chunk = tar_proc.stderr.read(4096)
                if not chunk:
                    break
                if len(tar_err_chunks) < 16:
                    tar_err_chunks.append(chunk)
        except OSError:
            pass
        finally:
            _close_pipe_quietly(tar_proc.stderr)

    err_thread = threading.Thread(target=_drain_tar_stderr, daemon=True)
    err_thread.start()
    ssh_proc: subprocess.Popen[bytes] | None = None
    ssh_tracked: TrackedProc | None = None
    tar_rc = -1
    tar_stop_reason = ""
    try:
        ssh_proc = subprocess.Popen(
            ssh_untar_argv,
            stdin=tar_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
            preexec_fn=preexec,
        )
        ssh_tracked = proc_tracker.register(ssh_proc) if proc_tracker is not None else TrackedProc(ssh_proc)
        # Close parent copy of pipe write end so tar receives SIGPIPE if ssh dies.
        _close_pipe_quietly(tar_proc.stdout)

        ssh_completed, ssh_rc, _ssh_out_b, ssh_err_b, stop_reason = communicate_with_cancel(
            ssh_proc,
            timeout_sec=max(0.0, deadline - time.monotonic()),
            cancel_event=cancel_event,
            reap_grace_sec=reap_grace_sec,
            tracked=ssh_tracked,
        )
        if not ssh_completed:
            _terminate_proc(tar_proc, tar_tracked, timeout_sec=reap_grace_sec)
            err_thread.join(timeout=1.0)
            return _cancelled_result("tar_ssh") if stop_reason == "cancelled" else _timeout_result("tar_ssh")

        rem_tar = deadline - time.monotonic()
        if rem_tar <= 0:
            tar_stop_reason = "timeout"
            _terminate_proc(tar_proc, tar_tracked, timeout_sec=reap_grace_sec)
        else:
            tar_wait_deadline = time.monotonic() + min(rem_tar, 10.0)
            while True:
                polled = _poll_proc(tar_proc, tar_tracked)
                if polled is not None:
                    tar_rc = int(polled)
                    break
                if cancel_event is not None and cancel_event.is_set():
                    tar_stop_reason = "cancelled"
                    tar_rc = _terminate_proc(tar_proc, tar_tracked, timeout_sec=reap_grace_sec)
                    break
                if time.monotonic() >= tar_wait_deadline:
                    tar_stop_reason = "timeout"
                    tar_rc = _terminate_proc(tar_proc, tar_tracked, timeout_sec=reap_grace_sec)
                    break
                wait_slice = min(0.05, max(0.005, tar_wait_deadline - time.monotonic()))
                if cancel_event is not None:
                    cancel_event.wait(timeout=wait_slice)
                else:
                    time.sleep(wait_slice)
        err_thread.join(timeout=2.0)
    except Exception:
        if ssh_proc is not None:
            _terminate_proc(ssh_proc, ssh_tracked, timeout_sec=reap_grace_sec)
        _terminate_proc(tar_proc, tar_tracked, timeout_sec=reap_grace_sec)
        _close_pipe_quietly(tar_proc.stdout)
        _close_pipe_quietly(tar_proc.stderr)
        err_thread.join(timeout=1.0)
        raise
    finally:
        if ssh_proc is not None and ssh_tracked is not None:
            ssh_tracked.cleanup_if_alive(timeout_sec=reap_grace_sec)
            if proc_tracker is not None:
                proc_tracker.unregister(ssh_proc)
            else:
                with ssh_tracked.lock:
                    ssh_tracked.unregistered = True
        tar_tracked.cleanup_if_alive(timeout_sec=reap_grace_sec)
        if proc_tracker is not None:
            proc_tracker.unregister(tar_proc)
        else:
            with tar_tracked.lock:
                tar_tracked.unregistered = True
        _close_pipe_quietly(tar_proc.stdout)
        _close_pipe_quietly(tar_proc.stderr)

    ssh_stderr = ssh_err_b.decode("utf-8", errors="replace")
    tar_stderr = b"".join(tar_err_chunks).decode("utf-8", errors="replace")
    if tar_stop_reason == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
        return _cancelled_result("tar_ssh")
    if tar_stop_reason == "timeout":
        return _timeout_result("tar_ssh")
    ok = (tar_rc == 0) and (ssh_rc == 0)
    err = "" if ok else (ssh_stderr + "\n" + tar_stderr).strip()[:500]
    return {
        "ok": ok,
        "method": "tar_ssh",
        "dest": dest,
        "error": err,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
