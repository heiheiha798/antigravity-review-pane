from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_PGID_MARKER_PREFIX = "__RP_PGID__="
_DEFAULT_CONTROL_PERSIST_SEC = 600
_DEFAULT_SERVER_ALIVE_INTERVAL_SEC = 15
_DEFAULT_SERVER_ALIVE_COUNT_MAX = 3
_DEFAULT_CONNECT_TIMEOUT_SEC = 10
_DEFAULT_SYNC_EXCLUDES = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "build",
    "*.pyc",
)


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
) -> list[str]:
    ctrl_dir = control_dir_path = control_socket_dir(control_dir)
    ctrl_path = f"{control_dir_path}/%C"
    _ = ctrl_dir
    return [
        "-o", "ControlMaster=auto",
        "-o", f"ControlPersist={int(control_persist_sec)}",
        "-o", f"ControlPath={ctrl_path}",
        "-o", f"ServerAliveInterval={int(server_alive_interval_sec)}",
        "-o", f"ServerAliveCountMax={int(server_alive_count_max)}",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={int(connect_timeout_sec)}",
    ]


def build_ssh_base_argv(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    connect_timeout_sec: int = _DEFAULT_CONNECT_TIMEOUT_SEC,
    control_persist_sec: int = _DEFAULT_CONTROL_PERSIST_SEC,
    server_alive_interval_sec: int = _DEFAULT_SERVER_ALIVE_INTERVAL_SEC,
    server_alive_count_max: int = _DEFAULT_SERVER_ALIVE_COUNT_MAX,
    ssh_bin: str | None = None,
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


def close_ssh_master(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 5.0,
) -> bool:
    try:
        argv = build_ssh_control_argv(ssh_target, "exit", control_dir=control_dir)
    except Exception:
        return False
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def warm_ssh_master(
    ssh_target: str,
    *,
    control_dir: Path | str | None = None,
    timeout_sec: float = 15.0,
) -> bool:
    """Establish the OpenSSH ControlMaster socket with DEVNULL stdio so it never hangs pipes."""
    argv = [*build_ssh_base_argv(ssh_target, control_dir=control_dir), "true"]
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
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
) -> str:
    """Build a POSIX shell command that runs `cmd` in its own session/PGID.

    Writes the remote PGID to `~/.cache/review-pane/jobs/<job_id>.pgid`, emits
    `__RP_PGID__=<pgid>` on stdout for immediate capture, forwards TERM/INT to
    the child process group, and removes the `.pgid` file on exit.
    """
    if not cmd:
        raise ValueError("cmd must not be empty")
    pgid_expr = remote_pgid_file_expr(job_id, pgid_file=pgid_file)
    inner_lines = [
        f"PGID_FILE={pgid_expr}",
        'mkdir -p "$(dirname "$PGID_FILE")"',
        'printf \'%s\\n\' "$$" > "$PGID_FILE"',
        f"printf '{_PGID_MARKER_PREFIX}%s\\n' \"$$\"",
        'cleanup() { rm -f "$PGID_FILE"; }',
        "trap cleanup EXIT",
    ]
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
    inner_script = "; ".join(inner_lines)
    quoted_inner = shlex.quote(inner_script)
    return (
        "if command -v setsid >/dev/null 2>&1; then "
        f"exec setsid sh -c {quoted_inner}; "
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
) -> dict[str, Any]:
    """Terminate a remote process group over multiplexed SSH and remove its pgid file."""
    reap_script = build_remote_reap_cmd(job_id, remote_pgid=remote_pgid, grace_sec=grace_sec)
    last_err = ""
    for attempt in range(2):
        argv = [*build_ssh_base_argv(ssh_target, control_dir=control_dir), reap_script]
        try:
            proc = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 255 and attempt == 0:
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
    excludes: tuple[str, ...] = _DEFAULT_SYNC_EXCLUDES,
) -> dict[str, Any]:
    """Sync a local worktree to a remote SSH path over ControlMaster.

    Uses ``rsync -az --delete`` when available, falling back to streaming
    ``tar czf -`` over the multiplexed SSH connection.
    """
    t0 = time.monotonic()
    wt, dest = _validate_sync_paths(local_worktree, remote_dest)
    mkdir_cmd = f"mkdir -p {shlex.quote(dest)}"
    mkdir_argv = [*build_ssh_base_argv(ssh_target, control_dir=control_dir), mkdir_cmd]
    prep = subprocess.run(
        mkdir_argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=min(30.0, timeout_sec),
        check=False,
    )
    if prep.returncode != 0:
        if prep.returncode == 255:
            close_ssh_master(ssh_target, control_dir=control_dir)
            warm_ssh_master(ssh_target, control_dir=control_dir)
            prep = subprocess.run(
                mkdir_argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=min(30.0, timeout_sec),
                check=False,
            )
        if prep.returncode != 0:
            return {
                "ok": False,
                "method": "mkdir",
                "error": (prep.stderr or prep.stdout or f"ssh mkdir failed ({prep.returncode})").strip(),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }

    rsync_bin = resolve_rsync_bin()
    if rsync_bin:
        ssh_e = shlex.join([
            resolve_ssh_bin(),
            *build_ssh_options(control_dir=control_dir),
        ])
        # `-s` (--secluded-args / --protect-args) sends remote paths over the rsync
        # protocol directly so the remote shell never interprets metacharacters.
        cmd = [rsync_bin, "-azs", "--delete", "-e", ssh_e]
        for pat in excludes:
            cmd.extend(["--exclude", pat])
        cmd.extend([f"{wt}/", f"{ssh_target}:{dest}/"])
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "method": "rsync",
            "dest": dest,
            "error": "" if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[:500],
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }

    tar_cmd = ["tar", "czf", "-"]
    for pat in excludes:
        tar_cmd.extend(["--exclude", pat])
    tar_cmd.extend(["-C", str(wt), "."])
    ssh_untar_argv = [
        *build_ssh_base_argv(ssh_target, control_dir=control_dir),
        f"tar xzf - -C {shlex.quote(dest)}",
    ]
    tar_proc = subprocess.Popen(
        tar_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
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
            try:
                tar_proc.stderr.close()
            except OSError:
                pass

    err_thread = threading.Thread(target=_drain_tar_stderr, daemon=True)
    err_thread.start()
    try:
        ssh_proc = subprocess.run(
            ssh_untar_argv,
            stdin=tar_proc.stdout,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if tar_proc.stdout is not None:
            try:
                tar_proc.stdout.close()
            except OSError:
                pass
        tar_rc = tar_proc.wait(timeout=10.0)
        err_thread.join(timeout=2.0)
    except Exception:
        tar_proc.kill()
        try:
            tar_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        if tar_proc.stdout is not None:
            try:
                tar_proc.stdout.close()
            except OSError:
                pass
        if tar_proc.stderr is not None:
            try:
                tar_proc.stderr.close()
            except OSError:
                pass
        err_thread.join(timeout=1.0)
        raise

    tar_stderr = b"".join(tar_err_chunks).decode("utf-8", errors="replace")
    ok = (tar_rc == 0) and (ssh_proc.returncode == 0)
    err = "" if ok else ((ssh_proc.stderr or "") + "\n" + tar_stderr).strip()[:500]
    return {
        "ok": ok,
        "method": "tar_ssh",
        "dest": dest,
        "error": err,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
