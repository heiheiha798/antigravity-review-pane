from __future__ import annotations

import argparse
import csv
import ctypes
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_HOLD_MIB = 49152  # 48 GiB
IDLE_MEM_THRESHOLD_MIB = 500
DEFAULT_MAX_HOLD_CARDS: int | None = None
DEFAULT_CACHE_TTL_SEC = 3.0
DEFAULT_SPAWN_TIMEOUT_SEC = 8.0
DEFAULT_TERMINATE_TIMEOUT_SEC = 3.0
DEFAULT_WATCHDOG_INTERVAL_SEC = 2.0
DEFAULT_DRAIN_TIMEOUT_SEC = 3.0
DEFAULT_DRAIN_POLL_SEC = 0.25
DEFAULT_INLINE_REHOLD_WAIT_SEC = 2.0
DEFAULT_REHOLD_WAIT_TIMEOUT_SEC = 120.0
DEFAULT_PENDING_REHOLD_POLL_SEC = 0.5
PR_SET_PDEATHSIG = 1

DEFAULT_REGISTRY_PATH = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "local_gpu_holders.json"
)
DEFAULT_SIDECAR_URL_FILE = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_url.txt"
)
DEFAULT_SIDECAR_TOKEN_FILE = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_token.txt"
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CUDART_CANDIDATES: tuple[str, ...] = (
    "/usr/local/cuda/lib64/libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so.13",
    "/usr/local/cuda/lib64/libcudart.so.12",
    "libcudart.so",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        s = str(val or "").strip()
        if not s or s.startswith("["):
            return default
        return int(float(s))
    except (ValueError, TypeError):
        return default


def _env_max_hold_cards() -> int | None:
    raw = os.environ.get("REVIEW_PANE_MAX_LOCAL_GPU_HOLDS", "").strip()
    if raw:
        val = _safe_int(raw, 0)
        if val > 0:
            return val
    return DEFAULT_MAX_HOLD_CARDS


def _env_registry_path() -> Path:
    raw = os.environ.get("REVIEW_PANE_LOCAL_GPU_REGISTRY", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_REGISTRY_PATH


def _resolve_python_bin() -> str:
    if os.access("/usr/bin/python3", os.X_OK):
        return "/usr/bin/python3"
    return sys.executable or "python3"


def _pid_is_alive_non_zombie(pid: int) -> bool:
    """Return True if PID exists and is not a zombie/dead process."""
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists, owned by another user; still check /proc/<pid>/stat if readable.
        pass
    except OSError:
        return False

    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                rest = stat_text[rparen + 2 :].split()
                if rest and rest[0] in ("Z", "X"):
                    return False
        except OSError:
            return False

    return True


def _pid_uid(pid: int) -> int | None:
    """Return the real Linux UID for PID from /proc/<pid>/status, or None if unavailable."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("Uid:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
            return None
    return None


def _gpu_has_other_user_apps(
    gpu_apps: list[dict[str, Any]],
    our_uid: int,
    *,
    pid_uid_fn: Callable[[int], int | None] | None = None,
) -> bool:
    """Return True if any compute app on this GPU has a known UID different from our_uid."""
    lookup = _pid_uid if pid_uid_fn is None else pid_uid_fn
    for app in gpu_apps:
        pid = app.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            continue
        uid = lookup(pid)
        if uid is not None and uid != our_uid:
            return True
    return False


def _gpu_apps_all_same_uid(
    gpu_apps: list[dict[str, Any]],
    our_uid: int,
    *,
    pid_uid_fn: Callable[[int], int | None] | None = None,
) -> bool:
    """Return True if gpu_apps is empty or every compute app belongs to our_uid."""
    lookup = _pid_uid if pid_uid_fn is None else pid_uid_fn
    for app in gpu_apps:
        pid = app.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            return False
        uid = lookup(pid)
        if uid != our_uid:
            return False
    return True


def is_holder_pid_alive(pid: int) -> bool:
    """Verify PID is alive, not a zombie, and belongs to our local_gpu hold-worker."""
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False

    if not _pid_is_alive_non_zombie(pid):
        return False

    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if cmdline_path.exists():
        try:
            raw = cmdline_path.read_bytes()
            tokens = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]
            joined = " ".join(tokens)
            return ("server.local_gpu" in joined) and ("--hold-worker" in tokens)
        except OSError:
            return False

    return True


def parse_nvidia_smi_gpus_csv(text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits`."""
    gpus: list[dict[str, Any]] = []
    if not text or not text.strip():
        return gpus
    reader = csv.reader(io.StringIO(text.strip()))
    for row in reader:
        if len(row) < 7:
            continue
        idx = _safe_int(row[0], -1)
        if idx < 0:
            continue
        gpu_uuid = row[1].strip()
        name = row[2].strip()
        mem_used = max(0, _safe_int(row[3], 0))
        mem_free = max(0, _safe_int(row[4], 0))
        mem_total = max(0, _safe_int(row[5], 0))
        util_gpu = max(0, min(100, _safe_int(row[6], 0)))
        gpus.append(
            {
                "index": idx,
                "uuid": gpu_uuid,
                "name": name,
                "memory_used_mib": mem_used,
                "memory_free_mib": mem_free,
                "memory_total_mib": mem_total,
                "utilization_gpu": util_gpu,
            }
        )
    gpus.sort(key=lambda g: g["index"])
    return gpus


def parse_nvidia_smi_apps_csv(text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits`."""
    apps: list[dict[str, Any]] = []
    if not text or not text.strip():
        return apps
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        head = line.split(",", 2)
        if len(head) < 3:
            continue
        gpu_uuid = head[0].strip()
        pid = _safe_int(head[1].strip(), -1)
        if not gpu_uuid or pid <= 0:
            continue
        tail = head[2].rsplit(",", 1)
        if len(tail) < 2:
            continue
        proc_name = tail[0].strip()
        used_mem = max(0, _safe_int(tail[1].strip(), 0))
        apps.append(
            {
                "gpu_uuid": gpu_uuid,
                "pid": pid,
                "process_name": proc_name,
                "used_memory_mib": used_mem,
            }
        )
    return apps


def query_nvidia_smi_raw(timeout_sec: float = 2.5) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Run nvidia-smi GPU and compute-apps queries safely with short timeouts."""
    gpu_cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    apps_cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        gpu_proc = subprocess.run(
            gpu_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError:
        return False, [], [], "nvidia-smi not found"
    except subprocess.TimeoutExpired:
        return False, [], [], "nvidia-smi timed out"
    except OSError as exc:
        return False, [], [], f"nvidia-smi error: {exc}"

    if gpu_proc.returncode != 0:
        err = (gpu_proc.stderr or gpu_proc.stdout or f"nvidia-smi exited {gpu_proc.returncode}").strip()
        return False, [], [], err

    gpus = parse_nvidia_smi_gpus_csv(gpu_proc.stdout)

    apps: list[dict[str, Any]] = []
    try:
        apps_proc = subprocess.run(
            apps_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if apps_proc.returncode == 0:
            apps = parse_nvidia_smi_apps_csv(apps_proc.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    return True, gpus, apps, ""


class LocalGPUManager:
    """Elastic local GPU idle-pool holder with hard cap enforcement and lease yield/re-hold API."""

    def __init__(
        self,
        *,
        max_hold_cards: int | None = None,
        default_hold_mib: int = DEFAULT_HOLD_MIB,
        idle_mem_threshold_mib: int = IDLE_MEM_THRESHOLD_MIB,
        cache_ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
        registry_path: str | Path | None = None,
        spawn_timeout_sec: float = DEFAULT_SPAWN_TIMEOUT_SEC,
        terminate_timeout_sec: float = DEFAULT_TERMINATE_TIMEOUT_SEC,
        watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
        drain_timeout_sec: float = DEFAULT_DRAIN_TIMEOUT_SEC,
        drain_poll_sec: float = DEFAULT_DRAIN_POLL_SEC,
        inline_rehold_wait_sec: float = DEFAULT_INLINE_REHOLD_WAIT_SEC,
        rehold_wait_timeout_sec: float = DEFAULT_REHOLD_WAIT_TIMEOUT_SEC,
        pending_rehold_poll_sec: float = DEFAULT_PENDING_REHOLD_POLL_SEC,
        enable_watchdog: bool = True,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        raw_max = max_hold_cards if max_hold_cards is not None else _env_max_hold_cards()
        self.max_hold_cards: int | None = max(1, int(raw_max)) if raw_max is not None else None
        self.default_hold_mib = max(256, int(default_hold_mib))
        self.idle_mem_threshold_mib = max(0, int(idle_mem_threshold_mib))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        self._registry_path = Path(registry_path).expanduser() if registry_path else _env_registry_path()
        self.spawn_timeout_sec = max(0.5, float(spawn_timeout_sec))
        self.terminate_timeout_sec = max(0.2, float(terminate_timeout_sec))
        self.watchdog_interval_sec = max(0.01, float(watchdog_interval_sec))
        self.drain_timeout_sec = max(0.0, float(drain_timeout_sec))
        self.drain_poll_sec = max(0.01, float(drain_poll_sec))
        self.inline_rehold_wait_sec = max(0.0, float(inline_rehold_wait_sec))
        self.rehold_wait_timeout_sec = max(0.0, float(rehold_wait_timeout_sec))
        self.pending_rehold_poll_sec = max(0.01, float(pending_rehold_poll_sec))
        self._enable_watchdog = bool(enable_watchdog)
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._holders: dict[str, dict[str, Any]] = {}
        # Backward-compatible alias for holders map
        self._entries: dict[str, dict[str, Any]] = self._holders
        self._leases: dict[str, dict[str, Any]] = {}
        self._pending_reholds: dict[str, dict[str, Any]] = {}
        self._procs: dict[int, subprocess.Popen[Any]] = {}
        self._cached_raw: tuple[float, bool, list[dict[str, Any]], list[dict[str, Any]], str] | None = None

        self._watchdog_wake = threading.Event()
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

        self._load_registry()

    def set_on_state_change(self, callback: Callable[[], None] | None) -> None:
        self._on_state_change = callback

    def _get_our_uid(self) -> int:
        return os.getuid()

    def _get_pid_uid(self, pid: int) -> int | None:
        return _pid_uid(pid)

    def _normalize_lease_record(self, lid: str, raw_entry: dict[str, Any], default_idx: int = -1) -> dict[str, Any] | None:
        idx = _safe_int(raw_entry.get("gpu_index", default_idx), -1)
        if idx < 0:
            return None
        was_held = bool(raw_entry.get("was_held", True))
        raw_rehold = raw_entry.get("rehold_on_release")
        rehold_on_release = bool(was_held) if raw_rehold is None else (bool(raw_rehold) and was_held)
        raw_owner_pid = raw_entry.get("owner_pid")
        owner_pid = int(raw_owner_pid) if isinstance(raw_owner_pid, int) and raw_owner_pid > 1 else None
        raw_mib = raw_entry.get("hold_mib", raw_entry.get("mib"))
        hold_mib = max(64, _safe_int(raw_mib, self.default_hold_mib)) if was_held else 0
        acquired_at = str(raw_entry.get("acquired_at") or raw_entry.get("leased_at") or _utc_now_iso())
        return {
            "lease_id": lid,
            "gpu_index": idx,
            "uuid": str(raw_entry.get("uuid") or ""),
            "was_held": was_held,
            "hold_mib": hold_mib,
            "rehold_on_release": rehold_on_release,
            "owner_pid": owner_pid,
            "label": str(raw_entry.get("label") or "").strip(),
            "worktree": str(raw_entry.get("worktree") or "").strip(),
            "acquired_at": acquired_at,
            "started_at": str(raw_entry.get("started_at") or acquired_at),
        }

    def _load_registry(self) -> None:
        with self._lock:
            self._holders.clear()
            self._leases.clear()
            self._pending_reholds.clear()
            if not self._registry_path.exists():
                return
            try:
                raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(raw, dict):
                return

            loaded_holders: dict[str, dict[str, Any]] = {}
            loaded_leases: dict[str, dict[str, Any]] = {}
            loaded_pending: dict[str, dict[str, Any]] = {}
            changed = False

            is_new_format = (
                ("holders" in raw and isinstance(raw.get("holders"), dict))
                or ("leases" in raw and isinstance(raw.get("leases"), dict))
                or ("pending_reholds" in raw and isinstance(raw.get("pending_reholds"), dict))
            )

            if is_new_format:
                raw_holders = raw.get("holders") if isinstance(raw.get("holders"), dict) else {}
                raw_leases = raw.get("leases") if isinstance(raw.get("leases"), dict) else {}
                raw_pending = (
                    raw.get("pending_reholds") if isinstance(raw.get("pending_reholds"), dict) else {}
                )

                for k, v in raw_holders.items():
                    if not isinstance(v, dict):
                        changed = True
                        continue
                    idx = _safe_int(k, -1)
                    if idx < 0:
                        changed = True
                        continue
                    pid = v.get("pid")
                    pid_int = int(pid) if isinstance(pid, int) and pid > 0 else None
                    if pid_int is not None and self._is_holder_alive(pid_int):
                        loaded_holders[str(idx)] = {
                            "gpu_index": idx,
                            "pid": pid_int,
                            "uuid": str(v.get("uuid") or ""),
                            "mib": max(64, _safe_int(v.get("mib"), self.default_hold_mib)),
                            "started_at": str(v.get("started_at") or _utc_now_iso()),
                        }
                    else:
                        changed = True

                leased_indices: set[int] = set()
                for k, v in raw_leases.items():
                    if not isinstance(v, dict):
                        changed = True
                        continue
                    lid = str(v.get("lease_id") or k or "").strip()
                    if not lid:
                        changed = True
                        continue
                    norm = self._normalize_lease_record(lid, v)
                    if norm is None:
                        changed = True
                        continue
                    loaded_leases[lid] = norm
                    leased_indices.add(int(norm["gpu_index"]))

                now_epoch = time.time()
                now_mono = time.monotonic()
                for k, v in raw_pending.items():
                    if not isinstance(v, dict):
                        changed = True
                        continue
                    idx = _safe_int(v.get("gpu_index", k), -1)
                    if idx < 0 or str(idx) in loaded_holders or idx in leased_indices:
                        changed = True
                        continue
                    try:
                        deadline_epoch = float(v.get("deadline_epoch", 0.0))
                    except (ValueError, TypeError):
                        deadline_epoch = 0.0
                    remaining = deadline_epoch - now_epoch
                    if remaining <= 0:
                        changed = True
                        continue
                    loaded_pending[str(idx)] = {
                        "gpu_index": idx,
                        "uuid": str(v.get("uuid") or ""),
                        "hold_mib": max(64, _safe_int(v.get("hold_mib"), self.default_hold_mib)),
                        "lease_id": str(v.get("lease_id") or ""),
                        "label": str(v.get("label") or ""),
                        "created_at": str(v.get("created_at") or _utc_now_iso()),
                        "deadline_at": str(
                            v.get("deadline_at")
                            or datetime.fromtimestamp(deadline_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        ),
                        "deadline_epoch": deadline_epoch,
                        "deadline_monotonic": now_mono + remaining,
                        "reason": str(v.get("reason") or "draining_same_uid"),
                    }
            else:
                # Backward-compatible flat registry format: {"0": {...}, ...}
                changed = True
                for k, v in raw.items():
                    if not isinstance(v, dict):
                        continue
                    idx = _safe_int(k, -1)
                    if idx < 0:
                        continue
                    leased_to = str(v.get("leased_to") or "").strip()
                    pid = v.get("pid")
                    pid_int = int(pid) if isinstance(pid, int) and pid > 0 else None
                    if leased_to:
                        norm = self._normalize_lease_record(leased_to, v, default_idx=idx)
                        if norm is not None:
                            loaded_leases[leased_to] = norm
                    elif pid_int is not None and self._is_holder_alive(pid_int):
                        loaded_holders[str(idx)] = {
                            "gpu_index": idx,
                            "pid": pid_int,
                            "uuid": str(v.get("uuid") or ""),
                            "mib": max(64, _safe_int(v.get("mib"), self.default_hold_mib)),
                            "started_at": str(v.get("started_at") or _utc_now_iso()),
                        }

            self._holders.update(loaded_holders)
            self._leases.update(loaded_leases)
            self._pending_reholds.update(loaded_pending)
            if changed:
                self._save_registry()
            if self._leases or self._pending_reholds:
                self._ensure_watchdog_locked()

    def _save_registry(self) -> None:
        try:
            self._registry_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._registry_path.with_name(f".{self._registry_path.name}.{os.getpid()}.tmp")
            pending_to_save: dict[str, dict[str, Any]] = {}
            for k, v in self._pending_reholds.items():
                pending_to_save[k] = {
                    "gpu_index": int(v["gpu_index"]),
                    "uuid": str(v.get("uuid") or ""),
                    "hold_mib": max(64, _safe_int(v.get("hold_mib"), self.default_hold_mib)),
                    "lease_id": str(v.get("lease_id") or ""),
                    "label": str(v.get("label") or ""),
                    "created_at": str(v.get("created_at") or _utc_now_iso()),
                    "deadline_at": str(v.get("deadline_at") or ""),
                    "deadline_epoch": float(v.get("deadline_epoch", 0.0)),
                    "reason": str(v.get("reason") or "draining_same_uid"),
                }
            payload_obj = {
                "holders": self._holders,
                "leases": self._leases,
                "pending_reholds": pending_to_save,
            }
            payload = json.dumps(payload_obj, ensure_ascii=False, indent=2, sort_keys=True)
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload + "\n")
            except Exception:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            os.chmod(str(tmp), 0o600)
            os.replace(str(tmp), str(self._registry_path))
        except OSError:
            pass

    def _is_holder_alive(self, pid: int) -> bool:
        proc = self._procs.get(pid)
        if proc is not None:
            if proc.poll() is not None:
                self._procs.pop(pid, None)
                return False
        return is_holder_pid_alive(pid)

    def _is_owner_pid_alive(self, pid: int) -> bool:
        return _pid_is_alive_non_zombie(pid)

    def _prune_dead_holders_locked(self) -> bool:
        dead_keys: list[str] = []
        for k, entry in self._holders.items():
            pid = entry.get("pid")
            if not isinstance(pid, int) or not self._is_holder_alive(pid):
                dead_keys.append(k)
        if dead_keys:
            for k in dead_keys:
                entry = self._holders.pop(k, None)
                if entry and isinstance(entry.get("pid"), int):
                    self._procs.pop(entry["pid"], None)
            self._save_registry()
            return True
        return False

    def _ensure_watchdog_locked(self) -> None:
        if (
            not self._enable_watchdog
            or self._watchdog_stop.is_set()
            or (not self._leases and not self._pending_reholds)
        ):
            return
        if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="local-gpu-lease-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()
        self._watchdog_wake.set()

    def stop_watchdog(self, timeout: float = 2.0) -> None:
        self._watchdog_stop.set()
        self._watchdog_wake.set()
        t = self._watchdog_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        with self._lock:
            if self._watchdog_thread is t:
                self._watchdog_thread = None

    def _wait_for_gpu_drain(self, gpu_index: int, gpu_uuid: str) -> None:
        deadline = time.monotonic() + self.drain_timeout_sec
        our_uid = self._get_our_uid()
        while not self._watchdog_stop.is_set():
            ok, raw_gpus, raw_apps, _err = self._get_raw_smi(force=True)
            if not ok:
                return
            target = next((g for g in raw_gpus if g["index"] == gpu_index), None)
            if target is None:
                return
            uuid_key = target.get("uuid") or gpu_uuid
            gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
            if len(gpu_apps) == 0 and target["memory_used_mib"] <= self.idle_mem_threshold_mib:
                return
            if _gpu_has_other_user_apps(gpu_apps, our_uid, pid_uid_fn=self._get_pid_uid):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._watchdog_stop.wait(timeout=min(self.drain_poll_sec, remaining))

    def _process_pending_rehold_locked(
        self,
        gpu_key: str,
        ok: bool,
        raw_gpus: list[dict[str, Any]],
        raw_apps: list[dict[str, Any]],
        err: str,
    ) -> bool:
        entry = self._pending_reholds.get(gpu_key)
        if entry is None:
            return False

        idx = int(entry["gpu_index"])
        gpu_uuid = str(entry.get("uuid") or "")
        hold_mib = max(64, _safe_int(entry.get("hold_mib"), self.default_hold_mib))
        deadline_mono = float(entry.get("deadline_monotonic", 0.0))

        # If GPU was manually held or re-leased in the meantime, drop pending entry
        if str(idx) in self._holders or self._find_lease_by_gpu_locked(idx)[0] is not None:
            self._pending_reholds.pop(gpu_key, None)
            self._save_registry()
            return True

        now_mono = time.monotonic()
        if not ok:
            if now_mono >= deadline_mono:
                self._pending_reholds.pop(gpu_key, None)
                self._save_registry()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold timed out for GPU {idx} (nvidia-smi unavailable: {err}); giving up\n"
                )
                return True
            return False

        target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
        if target_gpu is None:
            self._pending_reholds.pop(gpu_key, None)
            self._save_registry()
            sys.stderr.write(
                f"[local-gpu] pending_rehold aborted for GPU {idx}: GPU not found\n"
            )
            return True

        uuid_key = target_gpu.get("uuid") or gpu_uuid
        gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
        our_uid = self._get_our_uid()

        # 1. GPU is completely clean -> immediately re-hold!
        if len(gpu_apps) == 0 and target_gpu["memory_used_mib"] <= self.idle_mem_threshold_mib:
            self._pending_reholds.pop(gpu_key, None)
            if (
                self.max_hold_cards is not None
                and self._active_managed_count_locked() >= self.max_hold_cards
            ):
                self._save_registry()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold skipped for GPU {idx}: at max hold limit ({self.max_hold_cards})\n"
                )
                return True
            hold_res = self.hold_gpu(idx, hold_mib=hold_mib)
            if hold_res.get("ok"):
                sys.stderr.write(
                    f"[local-gpu] pending_rehold succeeded for GPU {idx} "
                    f"(pid={hold_res.get('pid')}, mib={hold_res.get('mib')})\n"
                )
            else:
                self._save_registry()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold failed to hold GPU {idx}: {hold_res.get('error')}\n"
                )
            return True

        # 2. Another user's process appeared -> fail closed immediately (never fight another tenant!)
        if _gpu_has_other_user_apps(gpu_apps, our_uid, pid_uid_fn=self._get_pid_uid):
            self._pending_reholds.pop(gpu_key, None)
            self._save_registry()
            self.invalidate_cache()
            sys.stderr.write(
                f"[local-gpu] pending_rehold aborted for GPU {idx}: another user's process detected "
                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} app(s)); failing closed\n"
            )
            return True

        # 3. Deadline exceeded -> abandon cleanly
        if now_mono >= deadline_mono:
            self._pending_reholds.pop(gpu_key, None)
            self._save_registry()
            self.invalidate_cache()
            sys.stderr.write(
                f"[local-gpu] pending_rehold timed out for GPU {idx} "
                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} app(s)); giving up\n"
            )
            return True

        # 4. Only same-UID processes / draining memory remain -> keep waiting
        return False

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.is_set():
            with self._lock:
                if not self._leases and not self._pending_reholds:
                    if self._watchdog_thread is threading.current_thread():
                        self._watchdog_thread = None
                    return
                leases_to_check = [
                    (
                        lid,
                        int(lease["gpu_index"]),
                        str(lease.get("uuid") or ""),
                        lease.get("owner_pid"),
                    )
                    for lid, lease in self._leases.items()
                    if isinstance(lease.get("owner_pid"), int) and lease["owner_pid"] > 1
                ]

            for lid, gpu_idx, gpu_uuid, owner_pid in leases_to_check:
                if self._watchdog_stop.is_set():
                    return
                if not self._is_owner_pid_alive(owner_pid):
                    self._wait_for_gpu_drain(gpu_idx, gpu_uuid)
                    with self._lock:
                        still_present = lid in self._leases
                    if still_present:
                        try:
                            res = self.release_lease(
                                lid,
                                auto_reaped=True,
                                on_change=self._on_state_change,
                            )
                            sys.stderr.write(
                                f"[local-gpu] watchdog reaped dead PID {owner_pid} "
                                f"(lease={lid}, gpu={gpu_idx}, reheld={res.get('reheld')}, "
                                f"pending_rehold={res.get('pending_rehold')})\n"
                            )
                        except Exception as exc:
                            sys.stderr.write(
                                f"[local-gpu] watchdog reap error for lease {lid}: {exc}\n"
                            )

            with self._lock:
                pending_keys = list(self._pending_reholds.keys())

            if pending_keys and not self._watchdog_stop.is_set():
                ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
                any_changed = False
                for gpu_key in pending_keys:
                    if self._watchdog_stop.is_set():
                        return
                    try:
                        with self._lock:
                            if self._process_pending_rehold_locked(gpu_key, ok, raw_gpus, raw_apps, err):
                                any_changed = True
                    except Exception as exc:
                        sys.stderr.write(
                            f"[local-gpu] pending_rehold poll error for GPU {gpu_key}: {exc}\n"
                        )
                if any_changed and self._on_state_change:
                    try:
                        self._on_state_change()
                    except Exception:
                        pass

            with self._lock:
                if not self._leases and not self._pending_reholds:
                    if self._watchdog_thread is threading.current_thread():
                        self._watchdog_thread = None
                    return
                has_pending = bool(self._pending_reholds)
                has_watched_pid = any(
                    isinstance(lease.get("owner_pid"), int) and lease["owner_pid"] > 1
                    for lease in self._leases.values()
                )
                self._watchdog_wake.clear()

            if has_pending and has_watched_pid:
                self._watchdog_wake.wait(
                    timeout=min(self.pending_rehold_poll_sec, self.watchdog_interval_sec)
                )
            elif has_pending:
                self._watchdog_wake.wait(timeout=self.pending_rehold_poll_sec)
            elif has_watched_pid:
                self._watchdog_wake.wait(timeout=self.watchdog_interval_sec)
            else:
                self._watchdog_wake.wait()

    def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        return query_nvidia_smi_raw()

    def _get_raw_smi(self, force: bool = False) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        now = time.monotonic()
        cached = self._cached_raw
        if not force and cached is not None and (now - cached[0]) < self.cache_ttl_sec:
            return cached[1], cached[2], cached[3], cached[4]
        ok, gpus, apps, err = self._query_nvidia_smi()
        self._cached_raw = (time.monotonic(), ok, gpus, apps, err)
        return ok, gpus, apps, err

    def invalidate_cache(self) -> None:
        self._cached_raw = None

    def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        ready_fd, ready_path_str = tempfile.mkstemp(
            prefix=f"gpu_hold_{gpu_index}_",
            suffix=".ready",
            dir=str(self._registry_path.parent),
        )
        os.close(ready_fd)
        ready_path = Path(ready_path_str)
        try:
            ready_path.unlink(missing_ok=True)
        except OSError:
            pass

        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env["PYTHONNOUSERSITE"] = "1"
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{ROOT_DIR}:{existing_pp}" if existing_pp else str(ROOT_DIR)

        cmd = [
            _resolve_python_bin(),
            "-S",
            "-B",
            "-m",
            "server.local_gpu",
            "--hold-worker",
            "--gpu",
            str(gpu_index),
            "--mib",
            str(hold_mib),
            "--ready-file",
            str(ready_path),
        ]

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.spawn_timeout_sec
        try:
            while time.monotonic() < deadline:
                if ready_path.exists():
                    try:
                        content = ready_path.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        content = ""
                    if content.startswith("READY "):
                        parts = content.split()
                        pid = _safe_int(parts[1], proc.pid) if len(parts) >= 2 else proc.pid
                        actual_mib = _safe_int(parts[2], hold_mib) if len(parts) >= 3 else hold_mib
                        self._procs[pid] = proc
                        return pid, actual_mib
                    if content.startswith("ERROR "):
                        err_msg = content[6:].strip() or "GPU holder failed"
                        self._terminate_proc(proc)
                        raise RuntimeError(err_msg)

                rc = proc.poll()
                if rc is not None:
                    err_msg = ""
                    if ready_path.exists():
                        try:
                            err_msg = ready_path.read_text(encoding="utf-8", errors="replace").strip()
                        except OSError:
                            pass
                    if err_msg.startswith("ERROR "):
                        err_msg = err_msg[6:].strip()
                    raise RuntimeError(err_msg or f"GPU holder exited with code {rc}")

                time.sleep(0.05)

            self._terminate_proc(proc)
            raise RuntimeError(f"Timed out waiting for GPU {gpu_index} holder to initialize CUDA")
        finally:
            try:
                ready_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _terminate_proc(self, proc: subprocess.Popen[Any]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=self.terminate_timeout_sec)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass

    def _terminate_holder(self, pid: int) -> None:
        proc = self._procs.pop(pid, None)
        if proc is not None:
            self._terminate_proc(proc)
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            return

        deadline = time.monotonic() + self.terminate_timeout_sec
        while time.monotonic() < deadline:
            if not self._is_holder_alive(pid):
                return
            time.sleep(0.05)

        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            return

        kill_deadline = time.monotonic() + 1.0
        while time.monotonic() < kill_deadline:
            if not self._is_holder_alive(pid):
                return
            time.sleep(0.05)

    def _find_lease_by_gpu_locked(self, gpu_index: int) -> tuple[str | None, dict[str, Any] | None]:
        for lid, lease in self._leases.items():
            if int(lease.get("gpu_index", -1)) == gpu_index:
                return lid, lease
        return None, None

    def _active_managed_count_locked(self) -> int:
        held = sum(
            1
            for e in self._holders.values()
            if isinstance(e.get("pid"), int) and e["pid"] > 0
        )
        return held + len(self._leases) + len(self._pending_reholds)

    @staticmethod
    def _public_pending_rehold(entry: dict[str, Any], *, now_mono: float) -> dict[str, Any]:
        remaining_sec = max(0, int(round(float(entry.get("deadline_monotonic", 0.0)) - now_mono)))
        return {
            "gpu_index": int(entry["gpu_index"]),
            "uuid": str(entry.get("uuid") or ""),
            "hold_mib": int(entry.get("hold_mib", DEFAULT_HOLD_MIB)),
            "lease_id": str(entry.get("lease_id") or ""),
            "label": str(entry.get("label") or ""),
            "created_at": str(entry.get("created_at") or ""),
            "deadline_at": str(entry.get("deadline_at") or ""),
            "remaining_sec": remaining_sec,
            "reason": str(entry.get("reason") or "draining_same_uid"),
        }

    def _build_state_from_raw(
        self,
        ok: bool,
        raw_gpus: list[dict[str, Any]],
        raw_apps: list[dict[str, Any]],
        error: str,
    ) -> dict[str, Any]:
        with self._lock:
            self._prune_dead_holders_locked()
            holders_snapshot = {k: dict(v) for k, v in self._holders.items()}
            leases_snapshot = {k: dict(v) for k, v in self._leases.items()}
            pending_snapshot = {k: dict(v) for k, v in self._pending_reholds.items()}

        now_mono = time.monotonic()
        pending_public_list = [
            self._public_pending_rehold(p, now_mono=now_mono)
            for p in sorted(pending_snapshot.values(), key=lambda x: int(x["gpu_index"]))
        ]

        if not ok:
            held_cnt = sum(1 for e in holders_snapshot.values() if e.get("pid"))
            leased_cnt = len(leases_snapshot)
            pending_cnt = len(pending_snapshot)
            managed_cnt = held_cnt + leased_cnt + pending_cnt
            return {
                "ok": False,
                "available": False,
                "error": error or "nvidia-smi unavailable",
                "updated_at": _utc_now_iso(),
                "max_hold_cards": self.max_hold_cards,
                "default_hold_mib": self.default_hold_mib,
                "total_gpus": 0,
                "held_count": held_cnt,
                "leased_count": leased_cnt,
                "pending_rehold_count": pending_cnt,
                "managed_count": managed_cnt,
                "idle_count": 0,
                "hidden_busy_count": 0,
                "can_hold_more": True if self.max_hold_cards is None else managed_cnt < self.max_hold_cards,
                "visible_gpus": [],
                "gpus": [],
                "leases": list(leases_snapshot.values()),
                "pending_reholds": pending_public_list,
            }

        apps_by_uuid: dict[str, list[dict[str, Any]]] = {}
        for app in raw_apps:
            apps_by_uuid.setdefault(app["gpu_uuid"], []).append(app)

        lease_by_idx: dict[int, dict[str, Any]] = {}
        for lease in leases_snapshot.values():
            lease_by_idx[int(lease["gpu_index"])] = lease

        classified: list[dict[str, Any]] = []
        held_count = 0
        leased_count = 0
        pending_rehold_count = 0
        idle_count = 0
        hidden_busy_count = 0

        for gpu in raw_gpus:
            idx = gpu["index"]
            holder_entry = holders_snapshot.get(str(idx))
            if holder_entry and holder_entry.get("uuid") and gpu.get("uuid") and holder_entry["uuid"] != gpu["uuid"]:
                holder_entry = None

            lease_entry = lease_by_idx.get(idx)
            if lease_entry and lease_entry.get("uuid") and gpu.get("uuid") and lease_entry["uuid"] != gpu["uuid"]:
                lease_entry = None

            pending_entry = pending_snapshot.get(str(idx))
            if pending_entry and pending_entry.get("uuid") and gpu.get("uuid") and pending_entry["uuid"] != gpu["uuid"]:
                pending_entry = None

            gpu_apps = apps_by_uuid.get(gpu["uuid"], [])
            holder_pid = holder_entry.get("pid") if (holder_entry and lease_entry is None) else None
            external_apps = [a for a in gpu_apps if holder_pid is None or a["pid"] != holder_pid]

            is_leased = lease_entry is not None
            is_held = bool(holder_entry and not is_leased and holder_pid is not None)
            is_pending_rehold = bool(pending_entry is not None and not is_held and not is_leased)
            is_idle = (
                not is_held
                and not is_leased
                and not is_pending_rehold
                and len(external_apps) == 0
                and gpu["memory_used_mib"] <= self.idle_mem_threshold_mib
            )
            is_other_busy = not is_held and not is_leased and not is_pending_rehold and not is_idle

            if is_held:
                status = "held"
                held_count += 1
            elif is_leased:
                status = "leased"
                leased_count += 1
            elif is_pending_rehold:
                status = "pending_rehold"
                pending_rehold_count += 1
            elif is_idle:
                status = "idle"
                idle_count += 1
            else:
                status = "other_busy"
                hidden_busy_count += 1

            holder_info = None
            lease_info = None
            pending_rehold_info = None
            if is_held and holder_entry is not None:
                holder_info = {
                    "pid": holder_entry.get("pid"),
                    "mib": holder_entry.get("mib", self.default_hold_mib),
                    "started_at": holder_entry.get("started_at"),
                    "leased_to": None,
                    "leased_at": None,
                    "rehold_on_release": True,
                }
            elif is_leased and lease_entry is not None:
                lease_info = dict(lease_entry)
                holder_info = {
                    "pid": None,
                    "mib": lease_entry.get("hold_mib", 0),
                    "hold_mib": lease_entry.get("hold_mib", 0),
                    "started_at": lease_entry.get("started_at"),
                    "leased_to": lease_entry.get("lease_id"),
                    "lease_id": lease_entry.get("lease_id"),
                    "leased_at": lease_entry.get("acquired_at"),
                    "acquired_at": lease_entry.get("acquired_at"),
                    "was_held": bool(lease_entry.get("was_held", False)),
                    "rehold_on_release": bool(lease_entry.get("rehold_on_release", False)),
                    "owner_pid": lease_entry.get("owner_pid"),
                    "label": lease_entry.get("label") or "",
                    "worktree": lease_entry.get("worktree") or "",
                }
            elif is_pending_rehold and pending_entry is not None:
                pending_rehold_info = self._public_pending_rehold(pending_entry, now_mono=now_mono)

            classified.append(
                {
                    **gpu,
                    "status": status,
                    "is_held": is_held,
                    "is_leased": is_leased,
                    "is_pending_rehold": is_pending_rehold,
                    "is_idle": is_idle,
                    "is_other_busy": is_other_busy,
                    "external_app_count": len(external_apps),
                    "holder": holder_info,
                    "lease": lease_info,
                    "pending_rehold": pending_rehold_info,
                }
            )

        status_order = {"held": 0, "leased": 1, "pending_rehold": 2, "idle": 3}
        visible_gpus = sorted(
            [g for g in classified if g["is_held"] or g["is_leased"] or g["is_pending_rehold"] or g["is_idle"]],
            key=lambda g: (status_order.get(g["status"], 9), g["index"]),
        )
        managed_count = held_count + leased_count + pending_rehold_count

        return {
            "ok": True,
            "available": True,
            "error": "",
            "updated_at": _utc_now_iso(),
            "max_hold_cards": self.max_hold_cards,
            "default_hold_mib": self.default_hold_mib,
            "total_gpus": len(classified),
            "held_count": held_count,
            "leased_count": leased_count,
            "pending_rehold_count": pending_rehold_count,
            "managed_count": managed_count,
            "idle_count": idle_count,
            "hidden_busy_count": hidden_busy_count,
            "can_hold_more": True if self.max_hold_cards is None else managed_count < self.max_hold_cards,
            "visible_gpus": visible_gpus,
            "gpus": classified,
            "leases": list(leases_snapshot.values()),
            "pending_reholds": pending_public_list,
        }

    def get_state(self, force: bool = False) -> dict[str, Any]:
        ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=force)
        return self._build_state_from_raw(ok, raw_gpus, raw_apps, err)

    def hold_gpu(
        self,
        gpu_index: int,
        hold_mib: int | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        idx = int(gpu_index)
        with self._lock:
            self._prune_dead_holders_locked()
            existing_lid, existing_lease = self._find_lease_by_gpu_locked(idx)
            if existing_lease is not None:
                return {
                    "ok": False,
                    "error": f"GPU {idx} is currently leased ({existing_lid})",
                    "state": self.get_state(force=True),
                }
            existing = self._holders.get(str(idx))
            if existing is not None:
                return {
                    "ok": False,
                    "error": f"GPU {idx} is already held (PID {existing.get('pid')})",
                    "state": self.get_state(force=True),
                }

            managed_other = self._active_managed_count_locked() - (1 if str(idx) in self._pending_reholds else 0)
            if self.max_hold_cards is not None and managed_other >= self.max_hold_cards:
                return {
                    "ok": False,
                    "error": f"已达本地 GPU 占用上限（最多 {self.max_hold_cards} 张）",
                    "state": self.get_state(force=True),
                }

            # Live nvidia-smi verification right before holding
            ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
            if not ok:
                return {
                    "ok": False,
                    "error": err or "nvidia-smi unavailable",
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }

            target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
            if target_gpu is None:
                return {
                    "ok": False,
                    "error": f"GPU {idx} not found",
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }

            gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == target_gpu["uuid"]]
            if len(gpu_apps) > 0 or target_gpu["memory_used_mib"] > self.idle_mem_threshold_mib:
                return {
                    "ok": False,
                    "error": (
                        f"GPU {idx} is not idle "
                        f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                    ),
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }

            requested = int(hold_mib) if hold_mib is not None else self.default_hold_mib
            free_mib = target_gpu["memory_free_mib"]
            max_safe = int(free_mib * 0.85) if free_mib > 0 else requested
            alloc_mib = max(64, min(requested, max_safe))

            try:
                pid, actual_mib = self._spawn_holder(idx, alloc_mib)
            except Exception as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "state": self.get_state(force=True),
                }

            self._pending_reholds.pop(str(idx), None)
            self._holders[str(idx)] = {
                "gpu_index": idx,
                "pid": pid,
                "uuid": target_gpu["uuid"],
                "mib": actual_mib,
                "started_at": _utc_now_iso(),
            }
            self._save_registry()
            self.invalidate_cache()
            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "pid": pid,
            "mib": actual_mib,
            "state": state,
        }

    def release_gpu(
        self,
        gpu_index: int,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        idx = int(gpu_index)
        cancelled_pending = False
        with self._lock:
            self._prune_dead_holders_locked()
            entry = self._holders.pop(str(idx), None)
            pid = None
            if entry is None:
                pending_entry = self._pending_reholds.pop(str(idx), None)
                if pending_entry is not None:
                    cancelled_pending = True
                    if not self._leases and not self._pending_reholds:
                        self._watchdog_wake.set()
                else:
                    lid, lease = self._find_lease_by_gpu_locked(idx)
                    if lid is None or lease is None:
                        return {
                            "ok": False,
                            "error": f"GPU {idx} is not held",
                            "state": self.get_state(force=True),
                        }
                    self._leases.pop(lid, None)
                    if not self._leases and not self._pending_reholds:
                        self._watchdog_wake.set()
            else:
                pid = entry.get("pid")
                if isinstance(pid, int) and pid > 0:
                    self._terminate_holder(pid)
            self._save_registry()
            self.invalidate_cache()
            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "released_pid": pid,
            "cancelled_pending_rehold": cancelled_pending,
            "state": state,
        }

    def release_all(
        self,
        *,
        include_leases: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._prune_dead_holders_locked()
            keys_to_release = list(self._holders.keys())
            released: list[int] = []
            pids: list[int] = []
            for k in keys_to_release:
                entry = self._holders.pop(k, None)
                if entry is None:
                    continue
                released.append(int(entry.get("gpu_index", _safe_int(k, 0))))
                pid = entry.get("pid")
                if isinstance(pid, int) and pid > 0:
                    pids.append(pid)

            if self._pending_reholds:
                for p in self._pending_reholds.values():
                    released.append(int(p["gpu_index"]))
                self._pending_reholds.clear()
                if not self._leases:
                    self._watchdog_wake.set()

            if include_leases and self._leases:
                for lease in self._leases.values():
                    released.append(int(lease["gpu_index"]))
                self._leases.clear()
                self._watchdog_wake.set()

            # Signal all holders first, then reap/wait
            for pid in pids:
                proc = self._procs.get(pid)
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                else:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            for pid in pids:
                self._terminate_holder(pid)

            self._save_registry()
            self.invalidate_cache()
            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "released": sorted(set(released)),
            "state": state,
        }

    def acquire_lease(
        self,
        *,
        lease_id: str | None = None,
        gpu_index: int | None = None,
        owner_pid: int | None = None,
        label: str = "",
        worktree: str = "",
        held_only: bool = True,
        rehold_on_release: bool | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        lid = (lease_id or "").strip() or f"lease-{uuid.uuid4().hex[:8]}"
        clean_label = str(label or "").strip()
        clean_worktree = str(worktree or "").strip()
        owner_pid_int: int | None = None
        if owner_pid is not None:
            owner_pid_int = int(owner_pid)
            if owner_pid_int <= 1:
                return {
                    "ok": False,
                    "reason": "invalid_pid",
                    "error": f"Invalid owner_pid: {owner_pid_int}",
                    "state": self.get_state(force=True),
                }

        with self._lock:
            self._prune_dead_holders_locked()
            if lid in self._leases:
                return {
                    "ok": False,
                    "reason": "lease_exists",
                    "error": f"Lease {lid!r} is already active on GPU {self._leases[lid]['gpu_index']}",
                    "state": self.get_state(force=True),
                }

            ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
            if not ok:
                return {
                    "ok": False,
                    "reason": "unavailable",
                    "error": err or "nvidia-smi unavailable",
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }

            state_before = self._build_state_from_raw(ok, raw_gpus, raw_apps, err)
            gpus_by_idx = {g["index"]: g for g in state_before["gpus"]}

            chosen_idx: int | None = None
            was_held = False

            if gpu_index is not None:
                idx = int(gpu_index)
                g = gpus_by_idx.get(idx)
                if g is None:
                    return {
                        "ok": False,
                        "reason": "gpu_not_found",
                        "error": f"GPU {idx} not found",
                        "state": state_before,
                    }
                if g["is_held"]:
                    chosen_idx = idx
                    was_held = True
                elif g["is_idle"]:
                    if held_only:
                        return {
                            "ok": False,
                            "reason": "no_held_gpu",
                            "error": f"No self-held local GPU available (GPU {idx} is unheld idle)",
                            "state": state_before,
                        }
                    chosen_idx = idx
                    was_held = False
                else:
                    return {
                        "ok": False,
                        "reason": "busy",
                        "error": f"GPU {idx} is not available for lease (status={g['status']})",
                        "state": state_before,
                    }
            else:
                held_gpus = [g for g in state_before["gpus"] if g["is_held"]]
                idle_gpus = [g for g in state_before["gpus"] if g["is_idle"]]
                if held_gpus:
                    chosen_idx = held_gpus[0]["index"]
                    was_held = True
                elif not held_only and idle_gpus:
                    chosen_idx = idle_gpus[0]["index"]
                    was_held = False
                else:
                    if held_only:
                        has_leased_held = any(bool(l.get("was_held")) for l in self._leases.values())
                        has_pending_rehold = bool(self._pending_reholds)
                        if has_leased_held or has_pending_rehold:
                            return {
                                "ok": False,
                                "reason": "busy",
                                "error": (
                                    "All self-held local GPUs are currently leased or pending re-hold"
                                    if has_pending_rehold
                                    else "All self-held local GPUs are currently leased"
                                ),
                                "state": state_before,
                            }
                        return {
                            "ok": False,
                            "reason": "no_held_gpu",
                            "error": "No self-held local GPU available",
                            "state": state_before,
                        }
                    return {
                        "ok": False,
                        "reason": "busy",
                        "error": "No held or idle local GPU available for lease",
                        "state": state_before,
                    }

            # Invariant: never re-hold a GPU that was not previously self-held
            effective_rehold = (
                bool(was_held)
                if rehold_on_release is None
                else (bool(rehold_on_release) and bool(was_held))
            )

            chosen_gpu = gpus_by_idx[chosen_idx]
            prev_entry = self._holders.get(str(chosen_idx))
            hold_mib = 0
            started_at = _utc_now_iso()
            if was_held and prev_entry is not None:
                hold_mib = max(64, _safe_int(prev_entry.get("mib"), self.default_hold_mib))
                started_at = str(prev_entry.get("started_at") or started_at)
                prev_pid = prev_entry.get("pid")
                if isinstance(prev_pid, int) and prev_pid > 0:
                    self._terminate_holder(prev_pid)
                    if self._is_holder_alive(prev_pid):
                        return {
                            "ok": False,
                            "reason": "busy",
                            "error": f"Failed to terminate holder PID {prev_pid} on GPU {chosen_idx}",
                            "state": self.get_state(force=True),
                        }
                self._holders.pop(str(chosen_idx), None)

            acquired_at = _utc_now_iso()
            self._leases[lid] = {
                "lease_id": lid,
                "gpu_index": chosen_idx,
                "uuid": chosen_gpu["uuid"],
                "was_held": was_held,
                "hold_mib": hold_mib,
                "rehold_on_release": effective_rehold,
                "owner_pid": owner_pid_int,
                "label": clean_label,
                "worktree": clean_worktree,
                "acquired_at": acquired_at,
                "started_at": started_at,
            }
            self._save_registry()
            self.invalidate_cache()
            self._ensure_watchdog_locked()
            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": chosen_idx,
            "lease_id": lid,
            "was_held": was_held,
            "yielded_holder": was_held,
            "hold_mib": hold_mib,
            "rehold_on_release": effective_rehold,
            "owner_pid": owner_pid_int,
            "label": clean_label,
            "worktree": clean_worktree,
            "acquired_at": acquired_at,
            "state": state,
        }

    def release_lease(
        self,
        lease_id: str,
        *,
        auto_reaped: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        lid = (lease_id or "").strip()
        if not lid:
            return {"ok": False, "error": "Missing lease_id", "state": self.get_state(force=True)}

        with self._lock:
            self._prune_dead_holders_locked()
            entry = self._leases.get(lid)
            if entry is None:
                return {
                    "ok": False,
                    "error": f"Lease {lid!r} not found",
                    "state": self.get_state(force=True),
                }

            idx = int(entry["gpu_index"])
            gpu_uuid = str(entry.get("uuid") or "")
            was_held = bool(entry.get("was_held", False))
            rehold = bool(entry.get("rehold_on_release", False)) and was_held
            hold_mib = max(64, _safe_int(entry.get("hold_mib"), self.default_hold_mib))
            label = str(entry.get("label") or "")
            self._leases.pop(lid, None)
            self._save_registry()
            self.invalidate_cache()
            if not self._leases and not self._pending_reholds:
                self._watchdog_wake.set()

        reheld = False
        pending_rehold = False
        rehold_error = ""

        if rehold:
            our_uid = self._get_our_uid()
            # When watchdog auto-reaps, _wait_for_gpu_drain has already waited; do at most one
            # quick retry for unknown-UID transient exits, and hand off same-UID drains immediately.
            inline_wait = (
                min(self.drain_poll_sec, self.inline_rehold_wait_sec)
                if auto_reaped
                else self.inline_rehold_wait_sec
            )
            inline_deadline = time.monotonic() + inline_wait

            while True:
                with self._lock:
                    if str(idx) in self._holders or self._find_lease_by_gpu_locked(idx)[0] is not None:
                        break
                    if (
                        self.max_hold_cards is not None
                        and self._active_managed_count_locked() >= self.max_hold_cards
                    ):
                        rehold_error = f"At max hold limit ({self.max_hold_cards})"
                        break

                    ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
                    if not ok:
                        rehold_error = err or "nvidia-smi unavailable"
                        sys.stderr.write(
                            f"[local-gpu] release_lease({lid}): cannot verify GPU {idx} ({rehold_error}); skipping re-hold\n"
                        )
                        break

                    target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
                    if target_gpu is None:
                        rehold_error = f"GPU {idx} not found"
                        sys.stderr.write(
                            f"[local-gpu] release_lease({lid}): GPU {idx} missing; skipping re-hold\n"
                        )
                        break

                    uuid_key = target_gpu.get("uuid") or gpu_uuid
                    gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]

                    # Clean -> immediately re-hold!
                    if len(gpu_apps) == 0 and target_gpu["memory_used_mib"] <= self.idle_mem_threshold_mib:
                        hold_res = self.hold_gpu(idx, hold_mib=hold_mib)
                        reheld = bool(hold_res.get("ok"))
                        if not reheld:
                            rehold_error = str(hold_res.get("error") or "")
                            sys.stderr.write(
                                f"[local-gpu] release_lease({lid}): re-hold GPU {idx} failed: {rehold_error}\n"
                            )
                        break

                    # Another user on GPU -> fail closed immediately (never fight another tenant!)
                    if _gpu_has_other_user_apps(gpu_apps, our_uid, pid_uid_fn=self._get_pid_uid):
                        rehold_error = (
                            f"GPU {idx} is not idle "
                            f"(occupied by another user: used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                        )
                        sys.stderr.write(
                            f"[local-gpu] release_lease({lid}): {rehold_error}; failing closed\n"
                        )
                        break

                    all_same_uid = _gpu_apps_all_same_uid(
                        gpu_apps, our_uid, pid_uid_fn=self._get_pid_uid
                    )
                    remaining = inline_deadline - time.monotonic()

                    # Hand off immediately on auto_reaped same-UID drains, or once inline wait expires.
                    should_finalize = (
                        (auto_reaped and all_same_uid)
                        or remaining <= 0
                        or self._watchdog_stop.is_set()
                    )
                    if should_finalize:
                        if (
                            all_same_uid
                            and self._enable_watchdog
                            and not self._watchdog_stop.is_set()
                            and self.rehold_wait_timeout_sec > 0
                        ):
                            now_epoch = time.time()
                            now_mono = time.monotonic()
                            deadline_epoch = now_epoch + self.rehold_wait_timeout_sec
                            reason = "draining_same_uid" if len(gpu_apps) > 0 else "draining_memory"
                            self._pending_reholds[str(idx)] = {
                                "gpu_index": idx,
                                "uuid": uuid_key,
                                "hold_mib": hold_mib,
                                "lease_id": lid,
                                "label": label,
                                "created_at": _utc_now_iso(),
                                "deadline_at": datetime.fromtimestamp(
                                    deadline_epoch, tz=timezone.utc
                                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "deadline_epoch": deadline_epoch,
                                "deadline_monotonic": now_mono + self.rehold_wait_timeout_sec,
                                "reason": reason,
                            }
                            self._save_registry()
                            self.invalidate_cache()
                            self._ensure_watchdog_locked()
                            pending_rehold = True
                            sys.stderr.write(
                                f"[local-gpu] release_lease({lid}): GPU {idx} still draining "
                                f"({reason}, used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} app(s)); "
                                f"queued pending_rehold (timeout={self.rehold_wait_timeout_sec:.0f}s)\n"
                            )
                        else:
                            rehold_error = (
                                f"GPU {idx} is not idle "
                                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                            )
                            sys.stderr.write(
                                f"[local-gpu] release_lease({lid}): {rehold_error}; skipping re-hold\n"
                            )
                        break

                self._watchdog_stop.wait(timeout=min(self.drain_poll_sec, remaining))

        state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "lease_id": lid,
            "was_held": was_held,
            "auto_reaped": bool(auto_reaped),
            "reheld": reheld,
            "pending_rehold": pending_rehold,
            "rehold_error": rehold_error,
            "state": state,
        }


LOCAL_GPU_MANAGER: LocalGPUManager = (
    None if __name__ == "__main__" else LocalGPUManager()  # type: ignore[assignment]
)


def query_local_gpus(force: bool = False) -> dict[str, Any]:
    mgr = LOCAL_GPU_MANAGER if LOCAL_GPU_MANAGER is not None else LocalGPUManager(enable_watchdog=False)
    return mgr.get_state(force=force)


# --- Zero-dep CUDA placeholder worker (--hold-worker) ---
def _load_cudart() -> ctypes.CDLL:
    last_err: Exception | None = None
    for candidate in CUDART_CANDIDATES:
        try:
            return ctypes.CDLL(candidate)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Unable to load libcudart from {CUDART_CANDIDATES}: {last_err}")


def _write_ready_file(ready_file: str | None, line: str) -> None:
    if not ready_file:
        return
    p = Path(ready_file)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(line + "\n", encoding="utf-8")
    os.replace(str(tmp), str(p))


def _run_hold_worker(gpu_index: int, hold_mib: int, ready_file: str | None) -> int:
    stopping = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        cudart = _load_cudart()
        cudart.cudaSetDevice.argtypes = [ctypes.c_int]
        cudart.cudaSetDevice.restype = ctypes.c_int
        cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cudart.cudaMalloc.restype = ctypes.c_int
        cudart.cudaFree.argtypes = [ctypes.c_void_p]
        cudart.cudaFree.restype = ctypes.c_int
        cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        cudart.cudaMemGetInfo.restype = ctypes.c_int

        rc = cudart.cudaSetDevice(0)
        if rc != 0:
            raise RuntimeError(f"cudaSetDevice(0) failed with error code {rc} (gpu={gpu_index})")

        requested_bytes = max(64, int(hold_mib)) * 1024 * 1024
        free_bytes = ctypes.c_size_t(0)
        total_bytes = ctypes.c_size_t(0)
        if cudart.cudaMemGetInfo(ctypes.byref(free_bytes), ctypes.byref(total_bytes)) == 0 and free_bytes.value > 0:
            max_safe = int(free_bytes.value * 0.85)
            alloc_bytes = min(requested_bytes, max_safe)
            alloc_bytes = max(64 * 1024 * 1024, (alloc_bytes // (1024 * 1024)) * (1024 * 1024))
        else:
            alloc_bytes = requested_bytes

        ptr = ctypes.c_void_p(0)
        rc = cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(alloc_bytes))
        if rc != 0 or not ptr.value:
            raise RuntimeError(
                f"cudaMalloc({alloc_bytes // (1024 * 1024)} MiB) failed with error code {rc} (gpu={gpu_index})"
            )

        actual_mib = alloc_bytes // (1024 * 1024)
        ready_line = f"READY {os.getpid()} {actual_mib}"
        _write_ready_file(ready_file, ready_line)
        try:
            print(ready_line, flush=True)
        except OSError:
            pass

        try:
            while not stopping:
                try:
                    signal.pause()
                except Exception:
                    time.sleep(0.5)
        finally:
            if ptr.value:
                cudart.cudaFree(ptr)
        return 0
    except Exception as exc:
        err_line = f"ERROR {exc}"
        try:
            _write_ready_file(ready_file, err_line)
        except Exception:
            pass
        try:
            sys.stderr.write(err_line + "\n")
            sys.stderr.flush()
        except OSError:
            pass
        return 1


def _resolve_sidecar_url(override: str | None = None) -> str:
    if override and override.strip():
        return override.strip().rstrip("/")
    env_url = os.environ.get("REVIEW_PANE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    url_file_env = os.environ.get("REVIEW_PANE_SIDECAR_URL_FILE", "").strip()
    url_file = Path(url_file_env).expanduser() if url_file_env else DEFAULT_SIDECAR_URL_FILE
    if url_file.exists():
        try:
            text = url_file.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text.rstrip("/")
        except OSError:
            pass
    return ""


def _resolve_sidecar_token(override: str | None = None) -> str:
    if override is not None and override.strip():
        return override.strip()
    env_tok = os.environ.get("REVIEW_PANE_SIDECAR_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file_env = os.environ.get("REVIEW_PANE_SIDECAR_TOKEN_FILE", "").strip()
    tok_file = Path(tok_file_env).expanduser() if tok_file_env else DEFAULT_SIDECAR_TOKEN_FILE
    if tok_file.exists():
        try:
            return tok_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
    return ""


def _sidecar_post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    token: str = "",
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url.rstrip('/')}{path}"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Sidecar-Token"] = token
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw else {"ok": False, "error": str(exc)}
        except Exception:
            body = {"ok": False, "error": str(exc)}
        finally:
            exc.close()
        return int(exc.code), body


def _terminate_process_group(child: subprocess.Popen[Any], timeout_sec: float = DEFAULT_TERMINATE_TIMEOUT_SEC) -> int:
    if child.poll() is not None:
        return int(child.returncode)
    pgid = child.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            child.terminate()
        except OSError:
            pass
    try:
        return int(child.wait(timeout=timeout_sec))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            try:
                child.kill()
            except OSError:
                pass
        try:
            return int(child.wait(timeout=2.0))
        except subprocess.TimeoutExpired:
            return 137


def _make_linux_pdeathsig_preexec(parent_pid: int) -> Callable[[], None]:
    """Return a preexec_fn that starts a new session and kills the child via SIGKILL if parent dies."""

    def _preexec() -> None:
        os.setsid()
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.prctl.argtypes = [
                ctypes.c_int,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            libc.prctl.restype = ctypes.c_int
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        except OSError:
            pass
        # Close race where parent died between fork() and prctl()
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGKILL)

    return _preexec


def _run_with_lease(args: argparse.Namespace, cmd: list[str]) -> int:
    if not cmd:
        sys.stderr.write("[local-gpu] --run requires a command after '--'\n")
        return 2

    base_url = _resolve_sidecar_url(args.url)
    if not base_url:
        sys.stderr.write("[local-gpu] sidecar URL not found (set REVIEW_PANE_URL or sidecar_url.txt)\n")
        return 2
    token = _resolve_sidecar_token(args.token)

    label = (args.label or "").strip() or " ".join(cmd[:4])
    acquire_payload: dict[str, Any] = {
        "owner_pid": os.getpid(),
        "held_only": not bool(args.allow_idle),
        "label": label,
        "worktree": os.getcwd(),
    }
    if args.gpu is not None:
        acquire_payload["gpu_index"] = int(args.gpu)
    if args.lease_id:
        acquire_payload["lease_id"] = str(args.lease_id)
    if args.no_rehold:
        acquire_payload["rehold_on_release"] = False

    try:
        status, acq = _sidecar_post_json(
            base_url,
            "/api/gpu/local/acquire",
            acquire_payload,
            token=token,
            timeout=20.0,
        )
    except Exception as exc:
        sys.stderr.write(f"[local-gpu] failed to contact sidecar at {base_url}: {exc}\n")
        return 2

    if status != 200 or not acq.get("ok"):
        err = acq.get("error") or f"HTTP {status}"
        reason = acq.get("reason") or ""
        suffix = f" (reason={reason})" if reason else ""
        sys.stderr.write(f"[local-gpu] failed to acquire local GPU lease: {err}{suffix}\n")
        return 2 if status == 409 else 1

    gpu_index = acq["gpu_index"]
    lease_id = acq["lease_id"]

    child_env = dict(os.environ)
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    child: subprocess.Popen[Any] | None = None
    received_sig: list[int] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        if not received_sig:
            received_sig.append(signum)
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except OSError:
                    pass

    old_sigint = signal.signal(signal.SIGINT, _on_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    exit_code = 1
    try:
        popen_kwargs: dict[str, Any] = {"env": child_env}
        if sys.platform.startswith("linux"):
            popen_kwargs["preexec_fn"] = _make_linux_pdeathsig_preexec(os.getpid())
        else:
            popen_kwargs["start_new_session"] = True
        child = subprocess.Popen(cmd, **popen_kwargs)
        while True:
            if received_sig:
                rc = _terminate_process_group(child, timeout_sec=DEFAULT_TERMINATE_TIMEOUT_SEC)
                exit_code = (128 + received_sig[0]) if rc == 0 else (128 - rc if rc < 0 else rc)
                break
            try:
                rc = child.wait(timeout=0.1)
                exit_code = (128 - rc) if rc < 0 else int(rc)
                break
            except subprocess.TimeoutExpired:
                continue
    except OSError as exc:
        sys.stderr.write(f"[local-gpu] failed to launch command {cmd[0]!r}: {exc}\n")
        exit_code = 127
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        if child is not None and child.poll() is None:
            _terminate_process_group(child, timeout_sec=DEFAULT_TERMINATE_TIMEOUT_SEC)
        try:
            _sidecar_post_json(
                base_url,
                "/api/gpu/local/release_lease",
                {"lease_id": lease_id},
                token=token,
                timeout=20.0,
            )
        except Exception as exc:
            sys.stderr.write(f"[local-gpu] warning: failed to release lease {lease_id}: {exc}\n")

    return exit_code


def _main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cmd_after_sep: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        parse_argv = raw_argv[:sep_idx]
        cmd_after_sep = raw_argv[sep_idx + 1 :]
    else:
        parse_argv = raw_argv

    parser = argparse.ArgumentParser(description="Local GPU elastic placeholder worker and lease runner")
    parser.add_argument("--hold-worker", action="store_true", help="Run as CUDA VRAM placeholder worker")
    parser.add_argument("--run", action="store_true", help="Acquire a local GPU lease, run command, then release/re-hold")
    parser.add_argument("--gpu", type=int, default=None, help="Physical GPU index")
    parser.add_argument("--mib", type=int, default=DEFAULT_HOLD_MIB, help="MiB of VRAM to reserve (--hold-worker)")
    parser.add_argument("--ready-file", type=str, default=None, help="File path to write READY/ERROR line (--hold-worker)")
    parser.add_argument("--label", type=str, default="", help="Human-readable label for the lease (--run)")
    parser.add_argument("--lease-id", type=str, default=None, help="Optional explicit lease ID (--run)")
    parser.add_argument("--allow-idle", action="store_true", help="Allow borrowing unheld idle GPU (--run)")
    parser.add_argument("--no-rehold", action="store_true", help="Do not re-hold GPU on release (--run)")
    parser.add_argument("--url", type=str, default=None, help="Override sidecar URL (--run)")
    parser.add_argument("--token", type=str, default=None, help="Override sidecar auth token (--run)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute under --run")
    args = parser.parse_args(parse_argv)

    if args.hold_worker:
        return _run_hold_worker(0 if args.gpu is None else args.gpu, args.mib, args.ready_file)
    if args.run:
        cmd = cmd_after_sep if cmd_after_sep else list(args.command or [])
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        return _run_with_lease(args, cmd)
    print(json.dumps(query_local_gpus(force=True), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
