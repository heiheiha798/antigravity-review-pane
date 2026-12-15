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

DEFAULT_REGISTRY_PATH = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "local_gpu_holders.json"
)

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

    # Check zombie state via /proc/<pid>/stat on Linux
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                rest = stat_text[rparen + 2 :].split()
                if rest and rest[0] == "Z":
                    return False
        except OSError:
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
    ) -> None:
        raw_max = max_hold_cards if max_hold_cards is not None else _env_max_hold_cards()
        self.max_hold_cards: int | None = max(1, int(raw_max)) if raw_max is not None else None
        self.default_hold_mib = max(256, int(default_hold_mib))
        self.idle_mem_threshold_mib = max(0, int(idle_mem_threshold_mib))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        self._registry_path = Path(registry_path).expanduser() if registry_path else _env_registry_path()
        self.spawn_timeout_sec = max(0.5, float(spawn_timeout_sec))
        self.terminate_timeout_sec = max(0.2, float(terminate_timeout_sec))

        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._procs: dict[int, subprocess.Popen[Any]] = {}
        self._cached_raw: tuple[float, bool, list[dict[str, Any]], list[dict[str, Any]], str] | None = None

        self._load_registry()

    def _load_registry(self) -> None:
        with self._lock:
            if not self._registry_path.exists():
                self._entries = {}
                return
            try:
                raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
            except Exception:
                self._entries = {}
                return
            if not isinstance(raw, dict):
                self._entries = {}
                return

            loaded: dict[str, dict[str, Any]] = {}
            changed = False
            for k, v in raw.items():
                if not isinstance(v, dict):
                    changed = True
                    continue
                idx = _safe_int(k, -1)
                if idx < 0:
                    changed = True
                    continue
                leased_to = v.get("leased_to") or None
                pid = v.get("pid")
                pid_int = int(pid) if isinstance(pid, int) and pid > 0 else None
                if leased_to:
                    loaded[str(idx)] = {
                        "gpu_index": idx,
                        "pid": None,
                        "uuid": str(v.get("uuid") or ""),
                        "mib": max(64, _safe_int(v.get("mib"), self.default_hold_mib)),
                        "started_at": str(v.get("started_at") or _utc_now_iso()),
                        "leased_to": str(leased_to),
                        "leased_at": str(v.get("leased_at") or _utc_now_iso()),
                        "rehold_on_release": bool(v.get("rehold_on_release", True)),
                    }
                elif pid_int is not None and self._is_holder_alive(pid_int):
                    loaded[str(idx)] = {
                        "gpu_index": idx,
                        "pid": pid_int,
                        "uuid": str(v.get("uuid") or ""),
                        "mib": max(64, _safe_int(v.get("mib"), self.default_hold_mib)),
                        "started_at": str(v.get("started_at") or _utc_now_iso()),
                        "leased_to": None,
                        "leased_at": None,
                        "rehold_on_release": True,
                    }
                else:
                    changed = True
            self._entries = loaded
            if changed:
                self._save_registry()

    def _save_registry(self) -> None:
        try:
            self._registry_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._registry_path.with_name(f".{self._registry_path.name}.{os.getpid()}.tmp")
            payload = json.dumps(self._entries, ensure_ascii=False, indent=2, sort_keys=True)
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

    def _prune_dead_holders_locked(self) -> bool:
        dead_keys: list[str] = []
        for k, entry in self._entries.items():
            if entry.get("leased_to"):
                continue
            pid = entry.get("pid")
            if not isinstance(pid, int) or not self._is_holder_alive(pid):
                dead_keys.append(k)
        if dead_keys:
            for k in dead_keys:
                entry = self._entries.pop(k, None)
                if entry and isinstance(entry.get("pid"), int):
                    self._procs.pop(entry["pid"], None)
            self._save_registry()
            return True
        return False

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

    def _active_managed_count_locked(self) -> int:
        return sum(
            1
            for e in self._entries.values()
            if e.get("leased_to") or (isinstance(e.get("pid"), int) and e["pid"] > 0)
        )

    def _build_state_from_raw(
        self,
        ok: bool,
        raw_gpus: list[dict[str, Any]],
        raw_apps: list[dict[str, Any]],
        error: str,
    ) -> dict[str, Any]:
        with self._lock:
            self._prune_dead_holders_locked()
            entries_snapshot = {k: dict(v) for k, v in self._entries.items()}

        if not ok:
            held_cnt = sum(1 for e in entries_snapshot.values() if not e.get("leased_to") and e.get("pid"))
            leased_cnt = sum(1 for e in entries_snapshot.values() if e.get("leased_to"))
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
                "managed_count": held_cnt + leased_cnt,
                "idle_count": 0,
                "hidden_busy_count": 0,
                "can_hold_more": True if self.max_hold_cards is None else (held_cnt + leased_cnt) < self.max_hold_cards,
                "visible_gpus": [],
                "gpus": [],
            }

        apps_by_uuid: dict[str, list[dict[str, Any]]] = {}
        for app in raw_apps:
            apps_by_uuid.setdefault(app["gpu_uuid"], []).append(app)

        classified: list[dict[str, Any]] = []
        held_count = 0
        leased_count = 0
        idle_count = 0
        hidden_busy_count = 0

        for gpu in raw_gpus:
            idx = gpu["index"]
            entry = entries_snapshot.get(str(idx))
            # Guard against UUID mismatch if hardware indices ever changed
            if entry and entry.get("uuid") and gpu.get("uuid") and entry["uuid"] != gpu["uuid"]:
                entry = None

            gpu_apps = apps_by_uuid.get(gpu["uuid"], [])
            holder_pid = entry.get("pid") if (entry and not entry.get("leased_to")) else None
            external_apps = [a for a in gpu_apps if holder_pid is None or a["pid"] != holder_pid]

            is_leased = bool(entry and entry.get("leased_to"))
            is_held = bool(entry and not is_leased and holder_pid is not None)
            is_idle = (
                not is_held
                and not is_leased
                and len(external_apps) == 0
                and gpu["memory_used_mib"] <= self.idle_mem_threshold_mib
            )
            is_other_busy = not is_held and not is_leased and not is_idle

            if is_held:
                status = "held"
                held_count += 1
            elif is_leased:
                status = "leased"
                leased_count += 1
            elif is_idle:
                status = "idle"
                idle_count += 1
            else:
                status = "other_busy"
                hidden_busy_count += 1

            holder_info = None
            if entry and (is_held or is_leased):
                holder_info = {
                    "pid": entry.get("pid"),
                    "mib": entry.get("mib", self.default_hold_mib),
                    "started_at": entry.get("started_at"),
                    "leased_to": entry.get("leased_to"),
                    "leased_at": entry.get("leased_at"),
                    "rehold_on_release": bool(entry.get("rehold_on_release", True)),
                }

            classified.append(
                {
                    **gpu,
                    "status": status,
                    "is_held": is_held,
                    "is_leased": is_leased,
                    "is_idle": is_idle,
                    "is_other_busy": is_other_busy,
                    "external_app_count": len(external_apps),
                    "holder": holder_info,
                }
            )

        status_order = {"held": 0, "leased": 1, "idle": 2}
        visible_gpus = sorted(
            [g for g in classified if g["is_held"] or g["is_leased"] or g["is_idle"]],
            key=lambda g: (status_order.get(g["status"], 9), g["index"]),
        )
        managed_count = held_count + leased_count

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
            "managed_count": managed_count,
            "idle_count": idle_count,
            "hidden_busy_count": hidden_busy_count,
            "can_hold_more": True if self.max_hold_cards is None else managed_count < self.max_hold_cards,
            "visible_gpus": visible_gpus,
            "gpus": classified,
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
            existing = self._entries.get(str(idx))
            if existing is not None:
                if existing.get("leased_to"):
                    return {
                        "ok": False,
                        "error": f"GPU {idx} is currently leased ({existing['leased_to']})",
                        "state": self.get_state(force=True),
                    }
                return {
                    "ok": False,
                    "error": f"GPU {idx} is already held (PID {existing.get('pid')})",
                    "state": self.get_state(force=True),
                }

            if self.max_hold_cards is not None and self._active_managed_count_locked() >= self.max_hold_cards:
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

            self._entries[str(idx)] = {
                "gpu_index": idx,
                "pid": pid,
                "uuid": target_gpu["uuid"],
                "mib": actual_mib,
                "started_at": _utc_now_iso(),
                "leased_to": None,
                "leased_at": None,
                "rehold_on_release": True,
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
        with self._lock:
            self._prune_dead_holders_locked()
            entry = self._entries.pop(str(idx), None)
            if entry is None:
                return {
                    "ok": False,
                    "error": f"GPU {idx} is not held",
                    "state": self.get_state(force=True),
                }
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
            keys_to_release = [
                k
                for k, e in self._entries.items()
                if include_leases or not e.get("leased_to")
            ]
            released: list[int] = []
            pids: list[int] = []
            for k in keys_to_release:
                entry = self._entries.pop(k, None)
                if entry is None:
                    continue
                released.append(int(entry.get("gpu_index", _safe_int(k, 0))))
                pid = entry.get("pid")
                if isinstance(pid, int) and pid > 0:
                    pids.append(pid)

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
            "released": sorted(released),
            "state": state,
        }

    def acquire_lease(
        self,
        lease_id: str | None = None,
        gpu_index: int | None = None,
        rehold_on_release: bool = True,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        lid = (lease_id or "").strip() or f"lease-{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._prune_dead_holders_locked()
            for e in self._entries.values():
                if e.get("leased_to") == lid:
                    return {
                        "ok": False,
                        "error": f"Lease {lid!r} is already active on GPU {e.get('gpu_index')}",
                        "state": self.get_state(force=True),
                    }

            ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
            if not ok:
                return {
                    "ok": False,
                    "error": err or "nvidia-smi unavailable",
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }

            state_before = self._build_state_from_raw(ok, raw_gpus, raw_apps, err)
            gpus_by_idx = {g["index"]: g for g in state_before["gpus"]}

            chosen_idx: int | None = None
            yielded_holder = False

            if gpu_index is not None:
                idx = int(gpu_index)
                g = gpus_by_idx.get(idx)
                if g is None:
                    return {"ok": False, "error": f"GPU {idx} not found", "state": state_before}
                if g["is_held"]:
                    chosen_idx = idx
                    yielded_holder = True
                elif g["is_idle"]:
                    chosen_idx = idx
                    yielded_holder = False
                else:
                    return {
                        "ok": False,
                        "error": f"GPU {idx} is not available for lease (status={g['status']})",
                        "state": state_before,
                    }
            else:
                # Prefer yielding one of our currently held GPUs; fallback to an idle GPU
                held_gpus = [g for g in state_before["gpus"] if g["is_held"]]
                idle_gpus = [g for g in state_before["gpus"] if g["is_idle"]]
                if held_gpus:
                    chosen_idx = held_gpus[0]["index"]
                    yielded_holder = True
                elif idle_gpus:
                    chosen_idx = idle_gpus[0]["index"]
                    yielded_holder = False
                else:
                    return {
                        "ok": False,
                        "error": "No held or idle local GPU available for lease",
                        "state": state_before,
                    }

            chosen_gpu = gpus_by_idx[chosen_idx]
            prev_entry = self._entries.get(str(chosen_idx))
            prev_mib = self.default_hold_mib
            started_at = _utc_now_iso()
            if prev_entry is not None:
                prev_mib = max(64, _safe_int(prev_entry.get("mib"), self.default_hold_mib))
                started_at = str(prev_entry.get("started_at") or started_at)
                prev_pid = prev_entry.get("pid")
                if isinstance(prev_pid, int) and prev_pid > 0:
                    self._terminate_holder(prev_pid)

            self._entries[str(chosen_idx)] = {
                "gpu_index": chosen_idx,
                "pid": None,
                "uuid": chosen_gpu["uuid"],
                "mib": prev_mib,
                "started_at": started_at,
                "leased_to": lid,
                "leased_at": _utc_now_iso(),
                "rehold_on_release": bool(rehold_on_release),
            }
            self._save_registry()
            self.invalidate_cache()
            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": chosen_idx,
            "lease_id": lid,
            "yielded_holder": yielded_holder,
            "rehold_on_release": bool(rehold_on_release),
            "state": state,
        }

    def release_lease(
        self,
        lease_id: str,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        lid = (lease_id or "").strip()
        if not lid:
            return {"ok": False, "error": "Missing lease_id", "state": self.get_state(force=True)}

        with self._lock:
            self._prune_dead_holders_locked()
            found_key: str | None = None
            entry: dict[str, Any] | None = None
            for k, v in self._entries.items():
                if v.get("leased_to") == lid:
                    found_key = k
                    entry = v
                    break

            if found_key is None or entry is None:
                return {
                    "ok": False,
                    "error": f"Lease {lid!r} not found",
                    "state": self.get_state(force=True),
                }

            idx = int(entry.get("gpu_index", _safe_int(found_key, 0)))
            rehold = bool(entry.get("rehold_on_release", True))
            hold_mib = max(64, _safe_int(entry.get("mib"), self.default_hold_mib))
            self._entries.pop(found_key, None)
            self._save_registry()
            self.invalidate_cache()

            reheld = False
            rehold_error = ""
            if rehold:
                if self.max_hold_cards is None or self._active_managed_count_locked() < self.max_hold_cards:
                    hold_res = self.hold_gpu(idx, hold_mib=hold_mib)
                    reheld = bool(hold_res.get("ok"))
                    if not reheld:
                        rehold_error = str(hold_res.get("error") or "")
                else:
                    rehold_error = f"At max hold limit ({self.max_hold_cards})"

            state = self.get_state(force=True)

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "lease_id": lid,
            "reheld": reheld,
            "rehold_error": rehold_error,
            "state": state,
        }


LOCAL_GPU_MANAGER = LocalGPUManager()


def query_local_gpus(force: bool = False) -> dict[str, Any]:
    return LOCAL_GPU_MANAGER.get_state(force=force)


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


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local GPU elastic placeholder worker")
    parser.add_argument("--hold-worker", action="store_true", help="Run as CUDA VRAM placeholder worker")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index (for logging)")
    parser.add_argument("--mib", type=int, default=DEFAULT_HOLD_MIB, help="MiB of VRAM to reserve")
    parser.add_argument("--ready-file", type=str, default=None, help="File path to write READY/ERROR line")
    args = parser.parse_args(argv)
    if args.hold_worker:
        return _run_hold_worker(args.gpu, args.mib, args.ready_file)
    print(json.dumps(query_local_gpus(force=True), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
