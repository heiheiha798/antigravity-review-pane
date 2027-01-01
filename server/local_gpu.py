from __future__ import annotations

import argparse
import csv
import ctypes
import io
import json
import os
import platform
import re
import select
import shlex
import shutil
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
from typing import Any, Callable, Sequence


ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_HOLD_MIB = 49152  # 48 GiB
IDLE_MEM_THRESHOLD_MIB = 500
HOLD_ALLOW_EXISTING_VRAM_MIB = 1024  # Strictly < 1024 MiB (< 1 GiB) background/display VRAM allowed for hold
HOLD_MAX_UTIL_PCT = 10  # Max GPU utilization (%) allowed when treating sub-1GiB VRAM as idle system overhead
DEFAULT_MAX_HOLD_CARDS: int | None = None
DEFAULT_CACHE_TTL_SEC = 3.0
DEFAULT_SPAWN_TIMEOUT_SEC = 8.0
DEFAULT_TERMINATE_TIMEOUT_SEC = 3.0
DEFAULT_WATCHDOG_INTERVAL_SEC = 0.5
DEFAULT_IDLE_LEASE_WARN_SEC = 30.0
DEFAULT_IDLE_LEASE_MEM_MIB = 512
DEFAULT_IDLE_LEASE_POLL_SEC = 2.0
DEFAULT_DRAIN_TIMEOUT_SEC = 3.0
DEFAULT_DRAIN_POLL_SEC = 0.03
DEFAULT_INLINE_REHOLD_WAIT_SEC = 2.0
DEFAULT_REHOLD_WAIT_TIMEOUT_SEC = 120.0
DEFAULT_PENDING_REHOLD_POLL_SEC = 0.15
DEFAULT_WAITER_RESERVATION_SEC = 20.0
DEFAULT_HANDOFF_SENTINEL_MIB = 4096
DEFAULT_HANDOFF_POLL_SEC = 0.05
DEFAULT_HOLDER_CMD_TIMEOUT_SEC = 5.0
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

NVML_CANDIDATES: tuple[str, ...] = (
    "libnvidia-ml.so.1",
    "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
)

_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE = 1 << 63


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlProcessInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlPciInfo(ctypes.Structure):
    # Matches nvmlPciInfo_t from nvml.h (NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE=16,
    # NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE=32).
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


VALID_NUMA_POLICIES: tuple[str, ...] = ("one-per-numa", "spread", "any")
VALID_WORKLOAD_CLASSES: tuple[str, ...] = ("default", "benchmark", "verify")
MAX_HTTP_ACQUIRE_WAIT_SEC = 25.0
ENV_ALLOW_UNHELD_GPU_WHEN_HELD = "REVIEW_PANE_ALLOW_UNHELD_GPU_WHEN_HELD"
ENV_IDLE_LEASE_WARN_SEC = "REVIEW_PANE_IDLE_LEASE_WARN_SEC"
ENV_IDLE_LEASE_MEM_MIB = "REVIEW_PANE_IDLE_LEASE_MEM_MIB"
ENV_HANDOFF_SENTINEL_MIB = "REVIEW_PANE_HANDOFF_SENTINEL_MIB"
ENV_HOLD_MAX_EXISTING_MIB = "REVIEW_PANE_HOLD_MAX_EXISTING_MIB"


def _env_hold_max_existing_mib() -> int:
    raw = os.environ.get(ENV_HOLD_MAX_EXISTING_MIB, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return HOLD_ALLOW_EXISTING_VRAM_MIB


def _env_handoff_sentinel_mib() -> int:
    raw = os.environ.get(ENV_HANDOFF_SENTINEL_MIB, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return DEFAULT_HANDOFF_SENTINEL_MIB

_BUILD_EXECUTABLES = frozenset(
    {"cmake", "ninja", "make", "gmake", "nvcc", "cc", "gcc", "g++", "clang", "clang++", "rustc", "cargo", "bazel"}
)
_GIT_MUTATING_SUBCMDS = frozenset({"checkout", "switch", "rebase", "merge", "cherry-pick"})
_SHELL_EXECUTABLES = frozenset({"sh", "bash", "zsh", "dash", "ksh"})


def _env_idle_lease_warn_sec() -> float:
    raw = os.environ.get(ENV_IDLE_LEASE_WARN_SEC, "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= 0.0:
                return val
        except ValueError:
            pass
    return DEFAULT_IDLE_LEASE_WARN_SEC


def _env_idle_lease_mem_mib() -> int:
    raw = os.environ.get(ENV_IDLE_LEASE_MEM_MIB, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return DEFAULT_IDLE_LEASE_MEM_MIB


def _is_env_assignment(token: str) -> bool:
    if len(token) < 3 or "=" not in token:
        return False
    name = token.split("=", 1)[0]
    if not name or not (name[0].isalpha() or name[0] == "_"):
        return False
    return all(ch.isalnum() or ch == "_" for ch in name)


def _strip_shell_comments(script: str) -> str:
    """Strip unquoted # comments line-by-line before splitting shell separators."""
    out_lines: list[str] = []
    for line in script.splitlines():
        quote: str | None = None
        i = 0
        n = len(line)
        cut = n
        while i < n:
            ch = line[i]
            if quote is not None:
                if ch == "\\" and quote == '"' and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("'", '"'):
                quote = ch
                i += 1
                continue
            if ch == "#" and (i == 0 or line[i - 1].isspace() or line[i - 1] in ";|&("):
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _split_shell_segments(script: str) -> list[str]:
    """Split a shell command string on unquoted separators (; && || | & newline)."""
    script = _strip_shell_comments(script)
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(script)
    while i < n:
        ch = script[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(script[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(script[i + 1])
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in (";", "\n"):
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf.clear()
            i += 1
            continue
        if ch == "&":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf.clear()
            i += 2 if (i + 1 < n and script[i + 1] == "&") else 1
            continue
        if ch == "|":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf.clear()
            i += 2 if (i + 1 < n and script[i + 1] == "|") else 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


_SIMPLE_WRAPPERS = frozenset({"nohup", "setsid", "command", "exec"})
_SHELL_KEYWORDS = frozenset({"if", "then", "elif", "else", "do", "while", "until", "!"})
_SHELL_VALUE_FLAGS = frozenset({"-o", "+o", "-O", "+O", "--rcfile", "--init-file"})
_WRAPPER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-C", "-D", "--chdir", "-R", "--chroot", "-T", "-h", "--host", "-p", "--prompt", "-U", "--other-user"}),
    "time": frozenset({"-f", "--format", "-o", "--output"}),
    "taskset": frozenset({"-c", "--cpu-list"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "chrt": frozenset({"-p"}),
    "numactl": frozenset(
        {
            "--cpunodebind",
            "--membind",
            "--physcpubind",
            "--interleave",
            "--preferred",
            "-N",
            "-m",
            "-C",
            "-i",
            "-p",
        }
    ),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset({"-n", "-c"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
}


def _consume_wrapper_options(toks: list[str], exe: str) -> list[str] | None:
    """Drop one wrapper executable and its options in place.

    Returns an injected token list (e.g., from ``env -S``) if present, or an empty
    list marker when the command is lookup-only (e.g., ``command -v``).
    """
    toks.pop(0)
    value_flags = _WRAPPER_VALUE_FLAGS.get(exe, frozenset())
    allow_env = exe == "env"
    saw_cpu_list = False
    while toks:
        cur = toks[0]
        if cur == "--":
            toks.pop(0)
            break
        if exe == "command" and cur in ("-v", "-V"):
            return []
        if exe == "env" and cur == "-S" and len(toks) >= 2:
            raw_split = toks[1]
            del toks[:2]
            try:
                return [*shlex.split(raw_split), *toks]
            except ValueError:
                return [*raw_split.split(), *toks]
        if cur in value_flags and len(toks) >= 2:
            if exe == "taskset":
                saw_cpu_list = True
            del toks[:2]
            continue
        if exe == "taskset" and (cur.startswith("-c") or cur.startswith("--cpu-list=")):
            saw_cpu_list = True
            toks.pop(0)
            continue
        if cur.startswith("-") or (allow_env and _is_env_assignment(cur)):
            toks.pop(0)
            continue
        break
    if (
        exe == "taskset"
        and not saw_cpu_list
        and len(toks) > 1
        and all(c in "0123456789abcdefABCDEFxX,-" for c in toks[0])
    ):
        toks.pop(0)
    elif exe == "timeout" and toks:
        toks.pop(0)
    elif exe == "chrt" and len(toks) > 1 and toks[0].isascii() and toks[0].isdecimal():
        toks.pop(0)
    return None


def _skip_wrapper_prefix(tokens: Sequence[str]) -> list[str]:
    """Strip common transparent wrappers (env, numactl, taskset, nice, timeout, KEY=VAL)."""
    toks = [t for t in tokens if t]
    while toks:
        while toks and (
            _is_env_assignment(toks[0]) or toks[0] in ("(", "{") or toks[0] in _SHELL_KEYWORDS
        ):
            toks.pop(0)
        while toks and toks[0].startswith("(") and len(toks[0]) > 1:
            toks[0] = toks[0][1:]
        if not toks or toks[0].startswith("#"):
            return []
        exe = os.path.basename(toks[0])
        if exe in _SIMPLE_WRAPPERS or exe in _WRAPPER_VALUE_FLAGS:
            injected = _consume_wrapper_options(toks, exe)
            if injected is not None:
                toks = injected
                if not toks:
                    return []
            continue
        break
    return [t.rstrip(")") if t.endswith(")") and "(" not in t else t for t in toks]


def _detect_pip_install(args: Sequence[str]) -> str | None:
    i = 0
    while i < len(args):
        cur = args[i]
        if cur == "--":
            i += 1
            break
        if cur in ("--python", "--proxy", "--retries", "--timeout", "--exists-action", "--trusted-host", "--cert", "--client-cert", "--cache-dir", "--log") and i + 1 < len(args):
            i += 2
            continue
        if cur.startswith("-"):
            i += 1
            continue
        return "pip install" if cur == "install" else None
    return None


def _detect_python_build(toks: Sequence[str]) -> str | None:
    i = 1
    while i < len(toks):
        cur = toks[i]
        if cur == "--":
            i += 1
            break
        if cur == "-c" or cur.startswith("-c"):
            return None
        if cur == "-m" or (cur.startswith("-m") and len(cur) > 2):
            if cur == "-m":
                if i + 1 >= len(toks):
                    return None
                mod = toks[i + 1]
                rest = toks[i + 2 :]
            else:
                mod = cur[2:]
                rest = toks[i + 1 :]
            if mod == "build":
                return "python -m build"
            if mod == "pip":
                return _detect_pip_install(rest)
            return None
        if cur in ("-W", "-X", "--check-hash-based-pycs"):
            i += 2
            continue
        if cur.startswith("-"):
            i += 1
            continue
        break
    if i < len(toks) and os.path.basename(toks[i]) == "build.py":
        return "build.py"
    return None


def _detect_git_mutating(args: Sequence[str]) -> str | None:
    i = 0
    while i < len(args):
        cur = args[i]
        if cur == "--":
            i += 1
            break
        if cur in ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env") and i + 1 < len(args):
            i += 2
            continue
        if cur.startswith("-"):
            i += 1
            continue
        return f"git {cur}" if cur in _GIT_MUTATING_SUBCMDS else None
    return None


def detect_build_command_in_lease(command: Sequence[str]) -> str | None:
    """Return a concise reason string if ``command`` invokes a build/compile/checkout step."""
    toks = _skip_wrapper_prefix(command)
    if not toks:
        return None
    exe = os.path.basename(toks[0])
    if exe in _BUILD_EXECUTABLES:
        return exe
    if exe == "build.py":
        return "build.py"
    if exe.startswith("python"):
        return _detect_python_build(toks)
    if exe == "pip" or exe.startswith("pip3"):
        return _detect_pip_install(toks[1:])
    if exe == "uv" and len(toks) >= 2:
        if toks[1] == "pip":
            return _detect_pip_install(toks[2:])
        if toks[1] == "run":
            k = 2
            while k < len(toks):
                if toks[k] == "--":
                    k += 1
                    break
                if toks[k] in ("--with", "--python", "--directory", "--project", "--group", "--extra") and k + 1 < len(toks):
                    k += 2
                    continue
                if toks[k].startswith("-"):
                    k += 1
                    continue
                break
            return detect_build_command_in_lease(toks[k:])
    if exe == "git":
        return _detect_git_mutating(toks[1:])
    if exe in _SHELL_EXECUTABLES:
        i = 1
        while i < len(toks):
            cur = toks[i]
            if cur == "--":
                break
            if cur in _SHELL_VALUE_FLAGS:
                i += 2
                continue
            is_c_flag = cur == "-c" or (
                cur.startswith("-") and not cur.startswith("--") and "c" in cur[1:]
            )
            if is_c_flag and i + 1 < len(toks):
                for seg in _split_shell_segments(toks[i + 1]):
                    try:
                        seg_tokens = shlex.split(seg, comments=True)
                    except ValueError:
                        seg_tokens = seg.split("#", 1)[0].split()
                    hit = detect_build_command_in_lease(seg_tokens)
                    if hit is not None:
                        return hit
                return None
            if not cur.startswith(("-", "+")):
                break
            i += 1
    return None


def format_build_outside_lease_error(reason: str, command: Sequence[str]) -> str:
    snippet = " ".join(command[:6])
    if len(snippet) > 120:
        snippet = snippet[:117] + "..."
    return (
        f"Build-Outside-Lease guard rejected command ({reason}): {snippet!r}. "
        "Compile/checkout FIRST without holding a GPU lease, then acquire "
        "--run / gpu_exec ONLY around the GPU execution step. "
        "Pass --allow-build-in-lease (or allow_build_in_lease=True) only if "
        "compilation genuinely requires a GPU lease."
    )


def _allow_unheld_gpu_when_held() -> bool:
    """Operator-only escape hatch allowing unheld idle GPU leases while GPUs are held."""
    return os.environ.get(ENV_ALLOW_UNHELD_GPU_WHEN_HELD, "").strip() == "1"

PCI_SYSFS_ROOT = Path("/sys/bus/pci/devices")
_NUMA_NODE_CACHE: dict[str, int | None] = {}
_PCI_BUS_ID_RE = re.compile(r"^(?:([0-9a-fA-F]+):)?([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])$")


def normalize_pci_bus_id(pci_bus_id: Any) -> str:
    """Normalize PCI bus IDs (e.g. 00000000:01:00.0) to sysfs's 0000:01:00.0 form."""
    raw = str(pci_bus_id or "").strip().lower()
    if not raw:
        return ""
    match = _PCI_BUS_ID_RE.match(raw)
    if not match:
        return raw
    domain_s, bus_s, dev_s, fn_s = match.groups()
    domain = int(domain_s, 16) if domain_s else 0
    bus = int(bus_s, 16)
    dev = int(dev_s, 16)
    fn = int(fn_s)
    return f"{domain & 0xffff:04x}:{bus:02x}:{dev:02x}.{fn}"


def _parse_numa_node_value(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if val is None:
        return None
    try:
        node = int(str(val).strip())
    except (TypeError, ValueError):
        return None
    return node if node >= 0 else None


def clear_numa_cache() -> None:
    _NUMA_NODE_CACHE.clear()


def resolve_numa_node(
    pci_bus_id: Any,
    *,
    gpu_uuid: str = "",
    sysfs_root: str | Path | None = None,
    cache: dict[str, int | None] | None = None,
) -> int | None:
    """Resolve Linux NUMA node for a GPU PCI address via sysfs, cached by UUID/PCI."""
    norm = normalize_pci_bus_id(pci_bus_id)
    uuid_s = str(gpu_uuid or "").strip()
    cache_map = _NUMA_NODE_CACHE if cache is None else cache
    uuid_key = f"uuid:{uuid_s}" if uuid_s else ""
    pci_key = f"pci:{norm}" if norm else ""
    if uuid_key and uuid_key in cache_map:
        return cache_map[uuid_key]
    if pci_key and pci_key in cache_map:
        return cache_map[pci_key]

    result: int | None = None
    if norm:
        root = Path(sysfs_root) if sysfs_root is not None else PCI_SYSFS_ROOT
        raw_lower = str(pci_bus_id or "").strip().lower()
        candidates = [norm]
        if raw_lower and raw_lower not in candidates:
            candidates.append(raw_lower)
        for cand in candidates:
            try:
                text = (root / cand / "numa_node").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            result = _parse_numa_node_value(text)
            break

    if uuid_key:
        cache_map[uuid_key] = result
    if pci_key:
        cache_map[pci_key] = result
    return result


def _attach_gpu_topology(
    gpus: list[dict[str, Any]],
    *,
    sysfs_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Ensure every GPU dict carries normalized pci_bus_id and numa_node."""
    for gpu in gpus:
        norm = normalize_pci_bus_id(gpu.get("pci_bus_id") or "")
        if norm:
            gpu["pci_bus_id"] = norm
        else:
            gpu["pci_bus_id"] = ""
        raw_node = gpu.get("numa_node")
        if isinstance(raw_node, int) and not isinstance(raw_node, bool):
            gpu["numa_node"] = raw_node if raw_node >= 0 else None
            continue
        if isinstance(raw_node, str):
            parsed = _parse_numa_node_value(raw_node)
            if parsed is not None:
                gpu["numa_node"] = parsed
                continue
        if norm:
            gpu["numa_node"] = resolve_numa_node(
                norm,
                gpu_uuid=str(gpu.get("uuid") or ""),
                sysfs_root=sysfs_root,
            )
        else:
            gpu["numa_node"] = None
    return gpus


def _pid_process_name(pid: int) -> str:
    if not isinstance(pid, int) or pid <= 0:
        return ""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        tokens = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]
        if tokens:
            return tokens[0]
    except OSError:
        pass
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


class _NVMLQueryClient:
    """Pure-stdlib ctypes NVML reader avoiding nvidia-smi subprocess forks and timeouts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._initialized = False
        self._disabled = False
        self._get_procs_fn: Any = None
        self._get_mem_v2_fn: Any = None
        self._get_pci_fn: Any = None

    def _ensure_init_locked(self) -> bool:
        if self._initialized and self._lib is not None:
            return True
        if self._disabled:
            return False
        lib: ctypes.CDLL | None = None
        for candidate in NVML_CANDIDATES:
            try:
                lib = ctypes.CDLL(candidate)
                break
            except OSError:
                continue
        if lib is None:
            self._disabled = True
            return False
        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit")
            init_fn.restype = ctypes.c_int
            if init_fn() != 0:
                return False

            lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetUUID.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            lib.nvmlDeviceGetUUID.restype = ctypes.c_int
            lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            lib.nvmlDeviceGetName.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            get_mem_v2 = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
            if get_mem_v2 is not None:
                get_mem_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
                get_mem_v2.restype = ctypes.c_int
            self._get_mem_v2_fn = get_mem_v2
            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
            get_pci = (
                getattr(lib, "nvmlDeviceGetPciInfo_v3", None)
                or getattr(lib, "nvmlDeviceGetPciInfo_v2", None)
                or getattr(lib, "nvmlDeviceGetPciInfo", None)
            )
            if get_pci is not None:
                get_pci.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)]
                get_pci.restype = ctypes.c_int
            self._get_pci_fn = get_pci

            get_procs = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None) or getattr(
                lib, "nvmlDeviceGetComputeRunningProcesses_v2", None
            )
            if get_procs is None:
                self._disabled = True
                return False
            get_procs.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(_NvmlProcessInfo),
            ]
            get_procs.restype = ctypes.c_int
            self._get_procs_fn = get_procs
            self._lib = lib
            self._initialized = True
            return True
        except Exception:
            self._disabled = True
            return False

    def query(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        with self._lock:
            if not self._ensure_init_locked() or self._lib is None:
                return False, [], [], "NVML unavailable"
            lib = self._lib
            try:
                count = ctypes.c_uint(0)
                rc = lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
                if rc != 0:
                    return False, [], [], f"nvmlDeviceGetCount_v2 failed ({rc})"
                gpus: list[dict[str, Any]] = []
                apps: list[dict[str, Any]] = []
                uuid_buf = ctypes.create_string_buffer(96)
                name_buf = ctypes.create_string_buffer(96)
                for idx in range(int(count.value)):
                    handle = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle)) != 0:
                        continue
                    gpu_uuid = ""
                    if lib.nvmlDeviceGetUUID(handle, uuid_buf, 96) == 0:
                        gpu_uuid = uuid_buf.value.decode("utf-8", errors="replace").strip()
                    gpu_name = ""
                    if lib.nvmlDeviceGetName(handle, name_buf, 96) == 0:
                        gpu_name = name_buf.value.decode("utf-8", errors="replace").strip()
                    pci_bus_id = ""
                    if self._get_pci_fn is not None:
                        pci_info = _NvmlPciInfo()
                        if self._get_pci_fn(handle, ctypes.byref(pci_info)) == 0:
                            pci_bus_id = pci_info.busId.decode("utf-8", errors="replace").strip()
                            if not pci_bus_id:
                                pci_bus_id = pci_info.busIdLegacy.decode("utf-8", errors="replace").strip()
                    pci_bus_id = normalize_pci_bus_id(pci_bus_id)
                    numa_node = resolve_numa_node(pci_bus_id, gpu_uuid=gpu_uuid) if pci_bus_id else None
                    mem_total = mem_used = mem_free = 0
                    mem_ok = False
                    if self._get_mem_v2_fn is not None:
                        mem2 = _NvmlMemoryV2()
                        mem2.version = _NVML_MEMORY_V2_VERSION
                        if self._get_mem_v2_fn(handle, ctypes.byref(mem2)) == 0:
                            mem_total = max(0, int(mem2.total // (1024 * 1024)))
                            mem_used = max(0, int(mem2.used // (1024 * 1024)))
                            mem_free = max(0, int(mem2.free // (1024 * 1024)))
                            mem_ok = True
                    if not mem_ok:
                        mem = _NvmlMemory()
                        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0:
                            mem_total = max(0, int(mem.total // (1024 * 1024)))
                            mem_used = max(0, int(mem.used // (1024 * 1024)))
                            mem_free = max(0, int(mem.free // (1024 * 1024)))
                    util = _NvmlUtilization()
                    util_gpu = 0
                    if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0:
                        util_gpu = max(0, min(100, int(util.gpu)))
                    gpus.append(
                        {
                            "index": idx,
                            "uuid": gpu_uuid,
                            "name": gpu_name,
                            "pci_bus_id": pci_bus_id,
                            "numa_node": numa_node,
                            "memory_used_mib": mem_used,
                            "memory_free_mib": mem_free,
                            "memory_total_mib": mem_total,
                            "utilization_gpu": util_gpu,
                        }
                    )
                    if self._get_procs_fn is None:
                        return False, [], [], "NVML compute process API unavailable"
                    if gpu_uuid:
                        cap = 32
                        procs_ok = False
                        last_prc = -1
                        for _ in range(3):
                            p_cnt = ctypes.c_uint(cap)
                            procs = (_NvmlProcessInfo * cap)()
                            prc = self._get_procs_fn(handle, ctypes.byref(p_cnt), procs)
                            last_prc = int(prc)
                            if prc == 0:
                                for j in range(int(p_cnt.value)):
                                    pid = int(procs[j].pid)
                                    if pid <= 0:
                                        continue
                                    raw_mem = int(procs[j].usedGpuMemory)
                                    used_mib = (
                                        0
                                        if raw_mem >= _NVML_VALUE_NOT_AVAILABLE
                                        else max(0, raw_mem // (1024 * 1024))
                                    )
                                    apps.append(
                                        {
                                            "gpu_uuid": gpu_uuid,
                                            "pid": pid,
                                            "process_name": _pid_process_name(pid),
                                            "used_memory_mib": used_mib,
                                        }
                                    )
                                procs_ok = True
                                break
                            if prc == _NVML_ERROR_INSUFFICIENT_SIZE and int(p_cnt.value) > cap:
                                cap = int(p_cnt.value) + 8
                                continue
                            break
                        if not procs_ok:
                            return False, [], [], f"NVML compute process query failed on GPU {idx} (rc={last_prc})"
                gpus.sort(key=lambda g: g["index"])
                return True, gpus, apps, ""
            except Exception as exc:
                return False, [], [], f"NVML query error: {exc}"


_NVML_CLIENT = _NVMLQueryClient()


def _query_nvidia_smi_pci_bus_ids(timeout_sec: float = 2.5) -> dict[int, str]:
    """Fallback query for PCI bus IDs: nvidia-smi --query-gpu=index,pci.bus_id."""
    cmd = ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return {}
    if proc.returncode != 0:
        return {}
    out: dict[int, str] = {}
    for row in csv.reader(io.StringIO(proc.stdout.strip())):
        if len(row) < 2:
            continue
        idx = _safe_int(row[0], -1)
        if idx < 0:
            continue
        pci = normalize_pci_bus_id(row[1])
        if pci:
            out[idx] = pci
    return out


def query_nvml_raw() -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Query GPU memory, utilization, and compute apps directly via libnvidia-ml."""
    ok, gpus, apps, err = _NVML_CLIENT.query()
    if ok and gpus and any(not gpu.get("pci_bus_id") for gpu in gpus):
        fallback_pci = _query_nvidia_smi_pci_bus_ids()
        for gpu in gpus:
            if not gpu.get("pci_bus_id"):
                pci = fallback_pci.get(int(gpu.get("index", -1)), "")
                gpu["pci_bus_id"] = pci
                gpu["numa_node"] = resolve_numa_node(
                    pci, gpu_uuid=str(gpu.get("uuid") or "")
                ) if pci else None
    return ok, gpus, apps, err


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    try:
        s = str(val).strip()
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
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir).expanduser() / "local_gpu_holders.json"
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


def _read_pid_ppid_state(pid: int) -> tuple[int, str] | None:
    """Return (ppid, state_char) from /proc/<pid>/stat, or None if unavailable."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen < 0:
            return None
        fields = stat_text[rparen + 1 :].split()
        if len(fields) < 2:
            return None
        return int(fields[1]), fields[0]
    except (OSError, ValueError):
        return None


def _ancestor_pids(pid: int) -> set[int]:
    """Return PID and all of its Linux ancestors up to PID 1 (protected from self-kill)."""
    ancestors: set[int] = {0, 1}
    cur = pid
    for _ in range(64):
        if not isinstance(cur, int) or cur <= 1 or cur in ancestors:
            break
        ancestors.add(cur)
        info = _read_pid_ppid_state(cur)
        if info is None:
            break
        cur = info[0]
    return ancestors


def _collect_owned_descendants(
    root_pids: list[int],
    *,
    our_uid: int,
    protected: set[int],
    pid_uid_fn: Callable[[int], int | None],
) -> list[int]:
    """Return valid same-UID root PIDs followed by all of their live same-UID descendants."""
    valid_roots: list[int] = []
    seen: set[int] = set()
    for rp in root_pids:
        if not isinstance(rp, int) or rp <= 1 or rp in protected or rp in seen:
            continue
        if pid_uid_fn(rp) != our_uid:
            continue
        seen.add(rp)
        valid_roots.append(rp)
    if not valid_roots:
        return []

    children_by_ppid: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            cpid = int(name)
            if cpid <= 1 or cpid in protected:
                continue
            info = _read_pid_ppid_state(cpid)
            if info is None:
                continue
            ppid, st = info
            if st == "Z":
                continue
            children_by_ppid.setdefault(ppid, []).append(cpid)
    except OSError:
        return valid_roots

    ordered: list[int] = list(valid_roots)
    queue: list[int] = list(valid_roots)
    while queue:
        cur = queue.pop(0)
        for child in children_by_ppid.get(cur, ()):
            if child in seen or child in protected:
                continue
            if pid_uid_fn(child) != our_uid:
                continue
            seen.add(child)
            ordered.append(child)
            queue.append(child)
    return ordered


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


_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_PYTHON_BOOL_FLAGS = frozenset("BEIOPRSbdhiqstuvx")
_HOLD_WORKER_BOOL_FLAGS = frozenset({"--hold-worker", "--control-stdin", "--standby"})
_HOLD_WORKER_VALUE_FLAGS = frozenset({"--mib", "--ready-file"})
_LINUX_PIDFD_OPEN_SYSCALLS: dict[str, int] = {
    "x86_64": 434,
    "aarch64": 434,
    "arm64": 434,
    "riscv64": 434,
}


def _read_pid_starttime(pid: int) -> int | None:
    """Return kernel process starttime (field 22 of /proc/<pid>/stat), or None if unavailable."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen < 0:
            return None
        fields = stat_text[rparen + 1 :].split()
        if len(fields) < 20:
            return None
        return int(fields[19])
    except (OSError, ValueError):
        return None


def _open_pidfd(pid: int) -> int | None:
    """Open a Linux pidfd pinned to this exact process instance, or return None if unavailable."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return None
    if hasattr(os, "pidfd_open"):
        try:
            return int(os.pidfd_open(pid, 0))
        except OSError:
            return None
    if sys.platform.startswith("linux"):
        sysno = _LINUX_PIDFD_OPEN_SYSCALLS.get(platform.machine().lower())
        if sysno is not None:
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                fd = int(libc.syscall(sysno, ctypes.c_int(pid), ctypes.c_uint(0)))
                return fd if fd >= 0 else None
            except OSError:
                return None
    return None


def _pidfd_target_pid(pidfd: int) -> int | None:
    """Return the PID referenced by pidfd from /proc/self/fdinfo/<fd>, or None if unavailable."""
    try:
        text = Path(f"/proc/self/fdinfo/{pidfd}").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("Pid:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
            return None
    return None


def _is_pidfd_alive(pidfd: int) -> bool:
    """Return True if the process referenced by pidfd has not exited yet."""
    try:
        readable, _, _ = select.select([pidfd], [], [], 0.0)
        return not bool(readable)
    except (OSError, ValueError):
        return False


def _send_signal_pidfd(pidfd: int, sig: int) -> bool:
    """Send signal strictly to the process pinned by pidfd (no PID-reuse race)."""
    if not hasattr(signal, "pidfd_send_signal"):
        return False
    try:
        signal.pidfd_send_signal(pidfd, sig)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return False


def _read_pid_cmdline_tokens(pid: int) -> list[str] | None:
    """Return argv tokens from /proc/<pid>/cmdline, or None if unavailable."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]


def _is_hold_worker_cmdline_for_gpu(tokens: list[str] | None, gpu_index: int) -> bool:
    """Return True iff argv strictly invokes `python -m server.local_gpu --hold-worker --gpu <gpu_index>`."""
    if not tokens or len(tokens) < 5:
        return False
    exe_name = Path(tokens[0]).name
    if not _PYTHON_BIN_RE.match(exe_name):
        return False

    # Walk Python interpreter options strictly before any script name, -c, or --.
    mod_idx = -1
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--", "-") or not tok.startswith("-"):
            return False
        if tok == "-c" or tok.startswith("-c"):
            return False
        if tok == "-m":
            if i + 1 >= len(tokens) or tokens[i + 1] != "server.local_gpu":
                return False
            mod_idx = i + 1
            break
        if tok in ("-W", "-X", "--check-hash-based-pycs"):
            i += 2
            continue
        if tok.startswith(("-W", "-X", "--check-hash-based-pycs=")):
            i += 1
            continue
        if tok.startswith("--"):
            return False
        flags = tok[1:]
        if not flags:
            return False
        if flags.endswith("m") and all(ch in _PYTHON_BOOL_FLAGS for ch in flags[:-1]):
            if i + 1 >= len(tokens) or tokens[i + 1] != "server.local_gpu":
                return False
            mod_idx = i + 1
            break
        if all(ch in _PYTHON_BOOL_FLAGS for ch in flags):
            i += 1
            continue
        return False

    if mod_idx < 0:
        return False

    # Parse ONLY known hold-worker flags so option values / --run / unknown flags cannot spoof matches.
    args = tokens[mod_idx + 1 :]
    has_hold_worker = False
    gpu_values: list[int] = []
    j = 0
    while j < len(args):
        tok = args[j]
        if tok in _HOLD_WORKER_BOOL_FLAGS:
            if tok == "--hold-worker":
                has_hold_worker = True
            j += 1
            continue
        if tok == "--gpu":
            if j + 1 >= len(args):
                return False
            val_str = args[j + 1].strip()
            if not val_str.isdigit():
                return False
            gpu_values.append(int(val_str))
            j += 2
            continue
        if tok.startswith("--gpu="):
            val_str = tok.split("=", 1)[1].strip()
            if not val_str.isdigit():
                return False
            gpu_values.append(int(val_str))
            j += 1
            continue
        if tok in _HOLD_WORKER_VALUE_FLAGS:
            if j + 1 >= len(args):
                return False
            j += 2
            continue
        if any(tok.startswith(f"{flag}=") for flag in _HOLD_WORKER_VALUE_FLAGS):
            j += 1
            continue
        return False

    if not has_hold_worker or not gpu_values:
        return False
    return all(v == int(gpu_index) for v in gpu_values)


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


def _non_self_apps_mem_mib(apps: Sequence[dict[str, Any]]) -> int:
    """Return total reported GPU memory (MiB) across the provided compute apps."""
    return sum(max(0, _safe_int(a.get("used_memory_mib"), 0)) for a in apps)


def _normalize_baseline_system_apps(raw: Any) -> list[dict[str, Any]]:
    """Normalize persisted baseline sub-1GiB system/display daemon entries.

    Only entries with a valid integer kernel starttime are kept so baseline
    matching always fails closed against PID reuse.
    """
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        pid = item.get("pid")
        st = item.get("starttime")
        if (
            not isinstance(pid, int)
            or isinstance(pid, bool)
            or pid <= 1
            or pid in seen
            or not isinstance(st, int)
            or isinstance(st, bool)
            or st < 0
        ):
            continue
        seen.add(pid)
        out.append({"pid": pid, "starttime": st})
    return out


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
        pci_bus_id = normalize_pci_bus_id(row[7]) if len(row) >= 8 else ""
        gpus.append(
            {
                "index": idx,
                "uuid": gpu_uuid,
                "name": name,
                "pci_bus_id": pci_bus_id,
                "numa_node": None,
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
        "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu,pci.bus_id",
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

    gpus = _attach_gpu_topology(parse_nvidia_smi_gpus_csv(gpu_proc.stdout))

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
        hold_max_existing_mib: int | None = None,
        hold_max_util_pct: int = HOLD_MAX_UTIL_PCT,
        cache_ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
        registry_path: str | Path | None = None,
        state_path: str | Path | None = None,
        data_dir: str | Path | None = None,
        spawn_timeout_sec: float = DEFAULT_SPAWN_TIMEOUT_SEC,
        terminate_timeout_sec: float = DEFAULT_TERMINATE_TIMEOUT_SEC,
        watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
        drain_timeout_sec: float = DEFAULT_DRAIN_TIMEOUT_SEC,
        drain_poll_sec: float = DEFAULT_DRAIN_POLL_SEC,
        inline_rehold_wait_sec: float = DEFAULT_INLINE_REHOLD_WAIT_SEC,
        rehold_wait_timeout_sec: float = DEFAULT_REHOLD_WAIT_TIMEOUT_SEC,
        pending_rehold_poll_sec: float = DEFAULT_PENDING_REHOLD_POLL_SEC,
        waiter_reservation_sec: float = DEFAULT_WAITER_RESERVATION_SEC,
        handoff_sentinel_mib: int | None = None,
        handoff_poll_sec: float = DEFAULT_HANDOFF_POLL_SEC,
        idle_lease_warn_sec: float | None = None,
        idle_lease_mem_mib: int | None = None,
        idle_lease_poll_sec: float = DEFAULT_IDLE_LEASE_POLL_SEC,
        enable_warm_standby: bool | None = None,
        enable_watchdog: bool = True,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        raw_max = max_hold_cards if max_hold_cards is not None else _env_max_hold_cards()
        self.max_hold_cards: int | None = max(1, int(raw_max)) if raw_max is not None else None
        self.default_hold_mib = max(256, int(default_hold_mib))
        self.idle_mem_threshold_mib = max(0, int(idle_mem_threshold_mib))
        self.hold_max_existing_mib = max(
            0,
            _env_hold_max_existing_mib()
            if hold_max_existing_mib is None
            else int(hold_max_existing_mib),
        )
        self.hold_max_util_pct = max(0, min(100, int(hold_max_util_pct)))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        if registry_path and state_path:
            reg_p = Path(registry_path).expanduser().resolve()
            st_p = Path(state_path).expanduser().resolve()
            if reg_p != st_p:
                raise ValueError(
                    f"Conflicting registry_path ({registry_path}) and state_path ({state_path})"
                )
            self._registry_path = Path(registry_path).expanduser()
        elif registry_path:
            self._registry_path = Path(registry_path).expanduser()
        elif state_path:
            self._registry_path = Path(state_path).expanduser()
        elif data_dir:
            self._registry_path = Path(data_dir).expanduser() / "local_gpu_holders.json"
        else:
            self._registry_path = _env_registry_path()
        self._ready_dir = self._registry_path.parent
        self.spawn_timeout_sec = max(0.5, float(spawn_timeout_sec))
        self.terminate_timeout_sec = max(0.2, float(terminate_timeout_sec))
        self.watchdog_interval_sec = max(0.01, float(watchdog_interval_sec))
        self.drain_timeout_sec = max(0.0, float(drain_timeout_sec))
        self.drain_poll_sec = max(0.01, float(drain_poll_sec))
        self.inline_rehold_wait_sec = max(0.0, float(inline_rehold_wait_sec))
        self.rehold_wait_timeout_sec = max(0.0, float(rehold_wait_timeout_sec))
        self.pending_rehold_poll_sec = max(0.01, float(pending_rehold_poll_sec))
        self.waiter_reservation_sec = max(0.0, float(waiter_reservation_sec))
        self.handoff_sentinel_mib = max(
            0,
            _env_handoff_sentinel_mib()
            if handoff_sentinel_mib is None
            else int(handoff_sentinel_mib),
        )
        self.handoff_poll_sec = max(0.01, float(handoff_poll_sec))
        self.idle_lease_warn_sec = max(
            0.0,
            _env_idle_lease_warn_sec() if idle_lease_warn_sec is None else float(idle_lease_warn_sec),
        )
        self.idle_lease_mem_mib = max(
            0,
            _env_idle_lease_mem_mib() if idle_lease_mem_mib is None else int(idle_lease_mem_mib),
        )
        self.idle_lease_poll_sec = max(0.01, float(idle_lease_poll_sec))
        self._enable_warm_standby = (
            (type(self)._spawn_holder is LocalGPUManager._spawn_holder)
            if enable_warm_standby is None
            else bool(enable_warm_standby)
        )
        self._enable_watchdog = bool(enable_watchdog)
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._holders: dict[str, dict[str, Any]] = {}
        # Backward-compatible alias for holders map
        self._entries: dict[str, dict[str, Any]] = self._holders
        self._leases: dict[str, dict[str, Any]] = {}
        self._pending_reholds: dict[str, dict[str, Any]] = {}
        self._reholding_gpus: dict[int, int] = {}
        self._waiters: dict[str, dict[str, Any]] = {}
        self._waiter_reservations: dict[str, dict[str, Any]] = {}
        self._waiter_enqueued_history: dict[str, tuple[float, float, int, float]] = {}
        self._waiter_seq = 0
        self._availability_gen = 0
        self._procs: dict[int, subprocess.Popen[Any]] = {}
        self._standby_procs: dict[int, subprocess.Popen[Any]] = {}
        self._cached_raw: tuple[float, bool, list[dict[str, Any]], list[dict[str, Any]], str] | None = None
        self._lease_idle_since: dict[str, float] = {}
        self._rearm_backoff_until: dict[str, float] = {}
        self._last_idle_check_mono: float = 0.0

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

    def _get_pid_ppid_state(self, pid: int) -> tuple[int, str] | None:
        return _read_pid_ppid_state(pid)

    def _get_pid_cmdline_tokens(self, pid: int) -> list[str] | None:
        return _read_pid_cmdline_tokens(pid)

    def _get_pid_starttime(self, pid: int) -> int | None:
        return _read_pid_starttime(pid)

    def _open_pidfd(self, pid: int) -> int | None:
        return _open_pidfd(pid)

    def _get_pidfd_target_pid(self, pidfd: int) -> int | None:
        return _pidfd_target_pid(pidfd)

    def _is_pidfd_alive(self, pidfd: int) -> bool:
        return _is_pidfd_alive(pidfd)

    def _send_signal_pidfd(self, pidfd: int, sig: int) -> bool:
        return _send_signal_pidfd(pidfd, sig)

    def _close_pidfd(self, pidfd: int) -> None:
        try:
            os.close(pidfd)
        except OSError:
            pass

    def _is_orphaned_hold_worker_pid(
        self,
        pid: int,
        gpu_index: int,
        *,
        our_uid: int | None = None,
        protected_pids: set[int] | None = None,
    ) -> bool:
        """Return True only if PID is a live same-user PPID=1 hold-worker for gpu_index and not tracked."""
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
            return False
        if protected_pids is not None and pid in protected_pids:
            return False
        uid_target = self._get_our_uid() if our_uid is None else our_uid
        start_before = self._get_pid_starttime(pid)
        if start_before is None:
            return False
        if self._get_pid_uid(pid) != uid_target:
            return False
        stat_info = self._get_pid_ppid_state(pid)
        if stat_info is None:
            return False
        ppid, state_ch = stat_info
        if ppid != 1 or state_ch in ("Z", "X"):
            return False
        tokens = self._get_pid_cmdline_tokens(pid)
        if not _is_hold_worker_cmdline_for_gpu(tokens, gpu_index):
            return False
        # Confirm process starttime did not change across separate /proc reads (no PID reuse).
        return self._get_pid_starttime(pid) == start_before

    def _detect_orphan_hold_pids(
        self,
        gpu_index: int,
        gpu_apps: list[dict[str, Any]],
        *,
        gpu: dict[str, Any] | None = None,
        our_uid: int | None = None,
        protected_pids: set[int] | None = None,
    ) -> list[int]:
        """Return sorted orphan hold-worker PIDs when all non-orphan apps are strictly < hold_max_existing_mib idle system VRAM."""
        if not gpu_apps:
            return []
        uid_target = self._get_our_uid() if our_uid is None else our_uid
        protected = _ancestor_pids(os.getpid()) | set(protected_pids or ())
        orphan_pids: list[int] = []
        orphan_mem_mib = 0
        non_orphan_apps: list[dict[str, Any]] = []
        seen: set[int] = set()
        for app in gpu_apps:
            pid = app.get("pid")
            if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
                non_orphan_apps.append(app)
                continue
            if self._is_orphaned_hold_worker_pid(
                pid,
                gpu_index,
                our_uid=uid_target,
                protected_pids=protected,
            ):
                orphan_mem_mib += max(0, _safe_int(app.get("used_memory_mib"), 0))
                if pid not in seen:
                    seen.add(pid)
                    orphan_pids.append(pid)
            else:
                non_orphan_apps.append(app)
        if not orphan_pids:
            return []
        if non_orphan_apps:
            if self.hold_max_existing_mib <= 0:
                return []
            if _non_self_apps_mem_mib(non_orphan_apps) >= self.hold_max_existing_mib:
                return []
            if gpu is not None:
                if max(0, _safe_int(gpu.get("utilization_gpu"), 0)) > self.hold_max_util_pct:
                    return []
                rem_mem = max(0, _safe_int(gpu.get("memory_used_mib"), 0) - orphan_mem_mib)
                if rem_mem >= self.hold_max_existing_mib:
                    return []
        orphan_pids.sort()
        return orphan_pids

    def _reclaim_orphan_hold_pids(
        self,
        gpu_index: int,
        orphan_pids: list[int],
        *,
        our_uid: int,
        protected_pids: set[int],
        term_wait_sec: float = 2.0,
        kill_wait_sec: float = 1.0,
    ) -> tuple[bool, list[int], str]:
        """Safely terminate verified same-user PPID=1 orphaned hold-worker PIDs via pidfd (SIGTERM -> 2s -> SIGKILL)."""
        pinned: list[tuple[int, int, int]] = []  # (pid, pidfd, starttime)
        signaled: list[int] = []
        try:
            # Pin every target via pidfd and verify identity before sending any signal.
            for pid in orphan_pids:
                pidfd = self._open_pidfd(pid)
                if pidfd is None:
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to signal PID {pid} on GPU {gpu_index}: pidfd unavailable",
                    )
                fd_pid = self._get_pidfd_target_pid(pidfd)
                if fd_pid is not None and fd_pid != pid:
                    self._close_pidfd(pidfd)
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to signal PID {pid} on GPU {gpu_index}: pidfd target mismatch ({fd_pid})",
                    )
                start_ts = self._get_pid_starttime(pid)
                if start_ts is None or not self._is_orphaned_hold_worker_pid(
                    pid, gpu_index, our_uid=our_uid, protected_pids=protected_pids
                ):
                    self._close_pidfd(pidfd)
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to signal PID {pid} on GPU {gpu_index}: orphan verification failed",
                    )
                if self._get_pid_starttime(pid) != start_ts or not self._is_pidfd_alive(pidfd):
                    self._close_pidfd(pidfd)
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to signal PID {pid} on GPU {gpu_index}: process identity changed during verification",
                    )
                pinned.append((pid, pidfd, start_ts))

            for pid, pidfd, start_ts in pinned:
                if self._get_pid_starttime(pid) != start_ts or not self._is_orphaned_hold_worker_pid(
                    pid, gpu_index, our_uid=our_uid, protected_pids=protected_pids
                ):
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to signal PID {pid} on GPU {gpu_index}: orphan verification failed",
                    )
                if self._send_signal_pidfd(pidfd, signal.SIGTERM):
                    signaled.append(pid)

            if signaled and term_wait_sec > 0:
                deadline = time.monotonic() + term_wait_sec
                while time.monotonic() < deadline:
                    if not any(self._is_pidfd_alive(pfd) for _, pfd, _ in pinned):
                        break
                    time.sleep(0.05)

            survivors = [(pid, pidfd, start_ts) for pid, pidfd, start_ts in pinned if self._is_pidfd_alive(pidfd)]
            killed_hard: list[tuple[int, int]] = []
            for pid, pidfd, start_ts in survivors:
                if self._get_pid_starttime(pid) != start_ts or not self._is_orphaned_hold_worker_pid(
                    pid, gpu_index, our_uid=our_uid, protected_pids=protected_pids
                ):
                    return (
                        False,
                        sorted(set(signaled)),
                        f"Refused to SIGKILL PID {pid} on GPU {gpu_index}: orphan verification failed",
                    )
                if self._send_signal_pidfd(pidfd, signal.SIGKILL):
                    killed_hard.append((pid, pidfd))

            if killed_hard and kill_wait_sec > 0:
                deadline = time.monotonic() + kill_wait_sec
                while time.monotonic() < deadline:
                    if not any(self._is_pidfd_alive(pfd) for _, pfd in killed_hard):
                        break
                    time.sleep(0.05)

            still_alive = [pid for pid, pidfd, _ in pinned if self._is_pidfd_alive(pidfd)]
            if still_alive:
                return (
                    False,
                    sorted(set(signaled)),
                    f"Failed to terminate orphaned hold-worker PID(s) {still_alive} on GPU {gpu_index}",
                )
            return True, sorted(set(signaled)), ""
        finally:
            for _, pidfd, _ in pinned:
                self._close_pidfd(pidfd)

    def _normalize_lease_record(self, lid: str, raw_entry: dict[str, Any], default_idx: int = -1) -> dict[str, Any] | None:
        idx = _safe_int(raw_entry.get("gpu_index", default_idx), -1)
        if idx < 0:
            return None
        was_held = bool(raw_entry.get("was_held", True))
        claim_idle = bool(raw_entry.get("claim_idle", False))
        can_rehold = was_held or claim_idle
        raw_rehold = raw_entry.get("rehold_on_release")
        rehold_on_release = bool(can_rehold) if raw_rehold is None else (bool(raw_rehold) and can_rehold)
        raw_owner_pid = raw_entry.get("owner_pid")
        owner_pid = int(raw_owner_pid) if isinstance(raw_owner_pid, int) and raw_owner_pid > 1 else None
        raw_sentinel_pid = raw_entry.get("handoff_sentinel_pid")
        sentinel_pid = (
            int(raw_sentinel_pid)
            if isinstance(raw_sentinel_pid, int) and raw_sentinel_pid > 1
            else None
        )
        raw_mib = raw_entry.get("hold_mib", raw_entry.get("mib"))
        hold_mib = max(64, _safe_int(raw_mib, 0) or self.default_hold_mib) if can_rehold else 0
        acquired_at = str(raw_entry.get("acquired_at") or raw_entry.get("leased_at") or _utc_now_iso())
        raw_workload = str(raw_entry.get("workload_class") or "default").strip() or "default"
        if raw_workload not in VALID_WORKLOAD_CLASSES:
            raw_workload = "default"
        raw_policy = str(raw_entry.get("numa_policy") or "").strip()
        if raw_policy not in VALID_NUMA_POLICIES:
            raw_policy = ""
        return {
            "lease_id": lid,
            "gpu_index": idx,
            "uuid": str(raw_entry.get("uuid") or ""),
            "was_held": was_held,
            "claim_idle": claim_idle,
            "hold_mib": hold_mib,
            "rehold_on_release": rehold_on_release,
            "owner_pid": owner_pid,
            "handoff_sentinel_pid": sentinel_pid,
            "handoff_sentinel_mib": max(0, _safe_int(raw_entry.get("handoff_sentinel_mib"), 0)),
            "label": str(raw_entry.get("label") or "").strip(),
            "worktree": str(raw_entry.get("worktree") or "").strip(),
            "acquired_at": acquired_at,
            "started_at": str(raw_entry.get("started_at") or acquired_at),
            "workload_class": raw_workload,
            "numa_policy": raw_policy,
            "pci_bus_id": normalize_pci_bus_id(raw_entry.get("pci_bus_id") or ""),
            "numa_node": _parse_numa_node_value(raw_entry.get("numa_node")),
            "draining": bool(raw_entry.get("draining", False)),
            "baseline_system_apps": _normalize_baseline_system_apps(
                raw_entry.get("baseline_system_apps")
            ),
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
                            "pci_bus_id": normalize_pci_bus_id(v.get("pci_bus_id") or ""),
                            "numa_node": _parse_numa_node_value(v.get("numa_node")),
                            "mib": max(64, _safe_int(v.get("mib"), 0) or self.default_hold_mib),
                            "started_at": str(v.get("started_at") or _utc_now_iso()),
                            "baseline_system_apps": _normalize_baseline_system_apps(
                                v.get("baseline_system_apps")
                            ),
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
                    spid = norm.get("handoff_sentinel_pid")
                    if isinstance(spid, int) and not self._is_holder_alive(spid):
                        norm["handoff_sentinel_pid"] = None
                        norm["handoff_sentinel_mib"] = 0
                        changed = True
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
                    raw_p_owner = v.get("owner_pid")
                    p_owner = (
                        int(raw_p_owner)
                        if isinstance(raw_p_owner, int) and not isinstance(raw_p_owner, bool) and raw_p_owner > 1
                        else None
                    )
                    loaded_pending[str(idx)] = {
                        "gpu_index": idx,
                        "uuid": str(v.get("uuid") or ""),
                        "hold_mib": max(64, _safe_int(v.get("hold_mib"), 0) or self.default_hold_mib),
                        "lease_id": str(v.get("lease_id") or ""),
                        "owner_pid": p_owner,
                        "label": str(v.get("label") or ""),
                        "created_at": str(v.get("created_at") or _utc_now_iso()),
                        "deadline_at": str(
                            v.get("deadline_at")
                            or datetime.fromtimestamp(deadline_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        ),
                        "deadline_epoch": deadline_epoch,
                        "deadline_monotonic": now_mono + remaining,
                        "reason": str(v.get("reason") or "draining_same_uid"),
                        "baseline_system_apps": _normalize_baseline_system_apps(
                            v.get("baseline_system_apps")
                        ),
                        "pci_bus_id": normalize_pci_bus_id(v.get("pci_bus_id") or ""),
                        "numa_node": _parse_numa_node_value(v.get("numa_node")),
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
                            spid = norm.get("handoff_sentinel_pid")
                            if isinstance(spid, int) and not self._is_holder_alive(spid):
                                norm["handoff_sentinel_pid"] = None
                                norm["handoff_sentinel_mib"] = 0
                            loaded_leases[leased_to] = norm
                    elif pid_int is not None and self._is_holder_alive(pid_int):
                        loaded_holders[str(idx)] = {
                            "gpu_index": idx,
                            "pid": pid_int,
                            "uuid": str(v.get("uuid") or ""),
                            "pci_bus_id": normalize_pci_bus_id(v.get("pci_bus_id") or ""),
                            "numa_node": _parse_numa_node_value(v.get("numa_node")),
                            "mib": max(64, _safe_int(v.get("mib"), 0) or self.default_hold_mib),
                            "started_at": str(v.get("started_at") or _utc_now_iso()),
                            "baseline_system_apps": _normalize_baseline_system_apps(
                                v.get("baseline_system_apps")
                            ),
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
                raw_p_owner = v.get("owner_pid")
                p_owner = (
                    int(raw_p_owner)
                    if isinstance(raw_p_owner, int) and not isinstance(raw_p_owner, bool) and raw_p_owner > 1
                    else None
                )
                pending_to_save[k] = {
                    "gpu_index": int(v["gpu_index"]),
                    "uuid": str(v.get("uuid") or ""),
                    "hold_mib": max(64, _safe_int(v.get("hold_mib"), 0) or self.default_hold_mib),
                    "lease_id": str(v.get("lease_id") or ""),
                    "owner_pid": p_owner,
                    "label": str(v.get("label") or ""),
                    "created_at": str(v.get("created_at") or _utc_now_iso()),
                    "deadline_at": str(v.get("deadline_at") or ""),
                    "deadline_epoch": float(v.get("deadline_epoch", 0.0)),
                    "reason": str(v.get("reason") or "draining_same_uid"),
                    "baseline_system_apps": _normalize_baseline_system_apps(
                        v.get("baseline_system_apps")
                    ),
                    "pci_bus_id": normalize_pci_bus_id(v.get("pci_bus_id") or ""),
                    "numa_node": _parse_numa_node_value(v.get("numa_node")),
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
                self._close_proc_pipes(proc)
                return False
        return is_holder_pid_alive(pid)

    def _is_owner_pid_alive(self, pid: int) -> bool:
        return _pid_is_alive_non_zombie(pid)

    def _prune_dead_holders_locked(self, *, notify: bool = True) -> bool:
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
            if notify:
                self._notify_availability_locked()
            return True
        return False

    def _ensure_watchdog_locked(self) -> None:
        if (
            not self._enable_watchdog
            or self._watchdog_stop.is_set()
            or (not self._leases and not self._pending_reholds and not self._waiter_reservations)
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
            self._terminate_all_standby_holders_locked()

    def _is_gpu_idle_for_hold(
        self,
        gpu: dict[str, Any],
        external_apps: Sequence[dict[str, Any]],
        *,
        non_ignored_used_mib: int | None = None,
    ) -> tuple[bool, bool]:
        """Return (holdable, is_sub1g_system_vram).

        - Strictly clean idle: no external apps, effective VRAM <= idle_mem_threshold_mib,
          and GPU utilization <= hold_max_util_pct.
        - Sub-threshold system/display VRAM idle: effective VRAM strictly <
          hold_max_existing_mib (default 1024 MiB), sum of external compute app memory
          strictly < hold_max_existing_mib, and GPU utilization <= hold_max_util_pct.
        """
        used_mib = (
            max(0, int(non_ignored_used_mib))
            if non_ignored_used_mib is not None
            else max(0, _safe_int(gpu.get("memory_used_mib"), 0))
        )
        util_gpu = max(0, _safe_int(gpu.get("utilization_gpu"), 0))
        if util_gpu > self.hold_max_util_pct:
            return False, False
        if len(external_apps) == 0 and used_mib <= self.idle_mem_threshold_mib:
            return True, False
        if self.hold_max_existing_mib > 0:
            apps_mem_mib = _non_self_apps_mem_mib(external_apps)
            if used_mib < self.hold_max_existing_mib and apps_mem_mib < self.hold_max_existing_mib:
                return True, True
        return False, False

    def _capture_baseline_system_apps(
        self,
        gpu_apps: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Record tolerated sub-threshold system/display daemon PIDs + kernel starttime at hold time.

        Apps whose kernel starttime cannot be read are skipped (fail closed against PID reuse).
        """
        if self.hold_max_existing_mib <= 0 or not gpu_apps:
            return []
        out: list[dict[str, Any]] = []
        seen: set[int] = set()
        for app in gpu_apps:
            pid = app.get("pid")
            if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or pid in seen:
                continue
            if max(0, _safe_int(app.get("used_memory_mib"), 0)) >= self.hold_max_existing_mib:
                continue
            st = self._get_pid_starttime(pid)
            if not isinstance(st, int) or isinstance(st, bool) or st < 0:
                continue
            seen.add(pid)
            out.append({"pid": pid, "starttime": st})
        return out

    def _filter_non_baseline_apps(
        self,
        gpu_apps: Sequence[dict[str, Any]],
        baseline_system_apps: Sequence[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Exclude only verified pre-existing sub-threshold baseline system apps (exact PID+starttime)."""
        if not baseline_system_apps or self.hold_max_existing_mib <= 0:
            return list(gpu_apps)
        baseline_by_pid = {
            int(b["pid"]): b["starttime"]
            for b in baseline_system_apps
            if isinstance(b, dict)
            and isinstance(b.get("pid"), int)
            and not isinstance(b.get("pid"), bool)
            and isinstance(b.get("starttime"), int)
            and not isinstance(b.get("starttime"), bool)
            and b["starttime"] >= 0
        }
        if not baseline_by_pid:
            return list(gpu_apps)
        non_baseline: list[dict[str, Any]] = []
        for app in gpu_apps:
            pid = app.get("pid")
            used = max(0, _safe_int(app.get("used_memory_mib"), 0))
            if (
                isinstance(pid, int)
                and not isinstance(pid, bool)
                and pid in baseline_by_pid
                and used < self.hold_max_existing_mib
            ):
                cur_st = self._get_pid_starttime(pid)
                if (
                    isinstance(cur_st, int)
                    and not isinstance(cur_st, bool)
                    and cur_st == baseline_by_pid[pid]
                ):
                    continue
            non_baseline.append(app)
        return non_baseline

    def _compute_safe_hold_mib(
        self,
        target_gpu: dict[str, Any],
        requested_mib: int,
    ) -> int:
        """Size a hold allocation from currently free VRAM with a 15% safety margin.

        Returns 0 when VRAM capacity is known and free VRAM is too small to safely
        allocate the 64 MiB hold-worker floor without risking OOM of existing daemons.
        """
        return self._compute_safe_rehold_mib(target_gpu, requested_mib, already_held_mib=0)

    def _compute_safe_rehold_mib(
        self,
        target_gpu: dict[str, Any],
        requested_mib: int,
        *,
        already_held_mib: int = 0,
    ) -> int:
        """Size a hold/re-hold allocation from free VRAM (plus already-held sentinel VRAM) with 15% margin.

        Returns 0 when VRAM capacity is known and safe headroom is below the 64 MiB floor.
        """
        total_mib = max(0, _safe_int(target_gpu.get("memory_total_mib"), 0))
        used_mib = max(0, _safe_int(target_gpu.get("memory_used_mib"), 0))
        reported_free_mib = max(0, _safe_int(target_gpu.get("memory_free_mib"), 0))
        held_mib = max(0, int(already_held_mib))
        has_capacity_info = total_mib > 0 or reported_free_mib > 0
        if total_mib > 0:
            non_held_used = max(0, used_mib - held_mib)
            computed_avail = max(0, total_mib - non_held_used)
            if reported_free_mib > 0:
                avail_mib = min(reported_free_mib + held_mib, computed_avail)
            else:
                avail_mib = computed_avail
        else:
            avail_mib = reported_free_mib + held_mib if reported_free_mib > 0 else 0
        if has_capacity_info:
            max_safe = int(avail_mib * 0.85)
            if avail_mib <= 0 or max_safe < 64:
                return 0
            return max(64, min(requested_mib, max_safe))
        return max(64, requested_mib)

    def _rehold_gpu_locked(
        self,
        idx: int,
        target_gpu: dict[str, Any],
        uuid_key: str,
        hold_mib: int,
        baseline_system_apps: Sequence[dict[str, Any]],
        *,
        fallback_pci_bus_id: str = "",
        fallback_numa_node: Any = None,
    ) -> tuple[bool, int, str]:
        """Reclaim an already-held GPU using safe free VRAM without initial-hold idle gates.

        Must be called with ``self._lock`` held. Preserves original baseline_system_apps
        and never absorbs intruder PIDs into baseline.
        """
        alloc_mib = self._compute_safe_hold_mib(target_gpu, hold_mib)
        if alloc_mib <= 0:
            return (
                False,
                0,
                f"Insufficient free VRAM on GPU {idx} to re-hold safely "
                f"(free {target_gpu.get('memory_free_mib', 0)} MiB)",
            )
        try:
            pid, actual_mib = self._spawn_or_promote_holder(idx, alloc_mib)
        except Exception as exc:
            return False, 0, str(exc)
        self._pending_reholds.pop(str(idx), None)
        self._holders[str(idx)] = {
            "gpu_index": idx,
            "pid": pid,
            "uuid": uuid_key,
            "pci_bus_id": normalize_pci_bus_id(
                target_gpu.get("pci_bus_id") or fallback_pci_bus_id or ""
            ),
            "numa_node": (
                _parse_numa_node_value(target_gpu.get("numa_node"))
                if target_gpu.get("numa_node") is not None
                else _parse_numa_node_value(fallback_numa_node)
            ),
            "mib": actual_mib,
            "started_at": _utc_now_iso(),
            "baseline_system_apps": list(baseline_system_apps),
        }
        self._save_registry()
        self.invalidate_cache()
        return True, actual_mib, ""

    def _wait_for_gpu_drain(
        self,
        gpu_index: int,
        gpu_uuid: str,
        *,
        ignore_pid: int | None = None,
        baseline_system_apps: Sequence[dict[str, Any]] | None = None,
    ) -> None:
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
            all_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
            ignored_mib = 0
            if isinstance(ignore_pid, int) and ignore_pid > 0:
                gpu_apps = []
                for a in all_apps:
                    if int(a.get("pid", 0)) == ignore_pid:
                        ignored_mib += int(a.get("used_memory_mib", 0))
                    else:
                        gpu_apps.append(a)
            else:
                gpu_apps = all_apps
            non_sentinel_mib = max(0, int(target["memory_used_mib"]) - ignored_mib)
            uid_check_apps = self._filter_non_baseline_apps(gpu_apps, baseline_system_apps)
            if _gpu_has_other_user_apps(uid_check_apps, our_uid, pid_uid_fn=self._get_pid_uid):
                return
            # Ignore NVML 1-second rolling utilization decay when all non-baseline apps have exited.
            if len(uid_check_apps) == 0 and (
                non_sentinel_mib <= self.idle_mem_threshold_mib
                or (self.hold_max_existing_mib > 0 and non_sentinel_mib < self.hold_max_existing_mib)
            ):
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
        *,
        sweep_out: list[tuple[int, str, set[int]]] | None = None,
    ) -> bool:
        entry = self._pending_reholds.get(gpu_key)
        if entry is None:
            return False

        idx = int(entry["gpu_index"])
        gpu_uuid = str(entry.get("uuid") or "")
        hold_mib = max(64, _safe_int(entry.get("hold_mib"), 0) or self.default_hold_mib)
        deadline_mono = float(entry.get("deadline_monotonic", 0.0))

        # If GPU was manually held or re-leased in the meantime, drop pending entry
        if str(idx) in self._holders or self._find_lease_by_gpu_locked(idx)[0] is not None:
            self._pending_reholds.pop(gpu_key, None)
            self._save_registry()
            self._notify_availability_locked()
            return True

        now_mono = time.monotonic()
        if not ok:
            if now_mono >= deadline_mono:
                self._pending_reholds.pop(gpu_key, None)
                self._terminate_standby_holder_locked(idx)
                self._save_registry()
                self._notify_availability_locked()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold timed out for GPU {idx} (nvidia-smi unavailable: {err}); giving up\n"
                )
                return True
            return False

        target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
        if target_gpu is None:
            self._pending_reholds.pop(gpu_key, None)
            self._terminate_standby_holder_locked(idx)
            self._save_registry()
            self._notify_availability_locked()
            sys.stderr.write(
                f"[local-gpu] pending_rehold aborted for GPU {idx}: GPU not found\n"
            )
            return True

        uuid_key = target_gpu.get("uuid") or gpu_uuid
        gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
        our_uid = self._get_our_uid()
        baseline_apps = _normalize_baseline_system_apps(entry.get("baseline_system_apps"))
        uid_check_apps = self._filter_non_baseline_apps(gpu_apps, baseline_apps)
        used_mib = max(0, _safe_int(target_gpu.get("memory_used_mib"), 0))
        alloc_mib = self._compute_safe_hold_mib(target_gpu, hold_mib)
        all_same_uid = _gpu_apps_all_same_uid(uid_check_apps, our_uid, pid_uid_fn=self._get_pid_uid)

        # Anti-intrusion re-hold: reclaim immediately once either
        # (a) all non-baseline apps have exited (ignoring NVML 1s trailing utilization_gpu decay)
        #     and memory has drained or full hold_mib fits safely, OR
        # (b) a foreign/unknown-UID intruder appeared and safe free VRAM (>= 64 MiB) is available
        #     so we immediately lock down remaining VRAM instead of surrendering our held GPU.
        clean_ready = len(uid_check_apps) == 0 and (
            used_mib <= self.idle_mem_threshold_mib
            or (self.hold_max_existing_mib > 0 and used_mib < self.hold_max_existing_mib)
            or alloc_mib >= hold_mib
        )
        intruder_reclaim_ready = len(uid_check_apps) > 0 and not all_same_uid and alloc_mib > 0

        if clean_ready or intruder_reclaim_ready:
            # Exclude this GPU's own pending_rehold entry when checking max_hold_cards cap.
            if (
                self.max_hold_cards is not None
                and (self._active_managed_count_locked() - 1) >= self.max_hold_cards
            ):
                self._pending_reholds.pop(gpu_key, None)
                self._terminate_standby_holder_locked(idx)
                self._save_registry()
                self._notify_availability_locked()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold skipped for GPU {idx}: at max hold limit ({self.max_hold_cards})\n"
                )
                return True
            if alloc_mib > 0:
                rehold_ok, actual_mib, rehold_err = self._rehold_gpu_locked(
                    idx,
                    target_gpu,
                    uuid_key,
                    hold_mib,
                    baseline_apps,
                    fallback_pci_bus_id=str(entry.get("pci_bus_id") or ""),
                    fallback_numa_node=entry.get("numa_node"),
                )
                if rehold_ok:
                    if intruder_reclaim_ready:
                        sys.stderr.write(
                            f"[local-gpu] pending_rehold reclaimed GPU {idx} with {actual_mib} MiB "
                            f"despite intruder ({len(uid_check_apps)} non-baseline app(s), "
                            f"used {used_mib} MiB)\n"
                        )
                    else:
                        sys.stderr.write(
                            f"[local-gpu] pending_rehold succeeded for GPU {idx} "
                            f"(pid={self._holders[str(idx)].get('pid')}, mib={actual_mib})\n"
                        )
                    self._notify_availability_locked()
                    return True
                # Transient allocation race before deadline -> keep waiting to retry!
                if now_mono < deadline_mono:
                    sys.stderr.write(
                        f"[local-gpu] pending_rehold retry for GPU {idx}: {rehold_err}\n"
                    )
                    return False
                self._pending_reholds.pop(gpu_key, None)
                self._terminate_standby_holder_locked(idx)
                self._save_registry()
                self._notify_availability_locked()
                sys.stderr.write(
                    f"[local-gpu] pending_rehold failed to hold GPU {idx}: {rehold_err}\n"
                )
                return True

        # Deadline exceeded -> last-resort same-UID sweep (never signals other users),
        # or partial elastic reclaim if safe free VRAM is available, before giving up.
        if now_mono >= deadline_mono:
            if (
                len(uid_check_apps) > 0
                and sweep_out is not None
                and not entry.get("last_resort_swept")
                and all_same_uid
            ):
                entry["last_resort_swept"] = True
                entry["deadline_monotonic"] = now_mono + 5.0
                sweep_exclude = self._get_managed_holder_pids_locked() | {
                    int(a["pid"])
                    for a in baseline_apps
                    if isinstance(a.get("pid"), int) and int(a["pid"]) > 1
                }
                owner_p = entry.get("owner_pid")
                if isinstance(owner_p, int) and owner_p > 1:
                    sweep_exclude.add(owner_p)
                sweep_out.append((idx, uuid_key, sweep_exclude))
                sys.stderr.write(
                    f"[local-gpu] pending_rehold deadline reached for GPU {idx} with "
                    f"{len(uid_check_apps)} same-UID app(s); triggering last-resort sweep\n"
                )
                return False

            if (
                len(uid_check_apps) == 0
                and alloc_mib > 0
                and (
                    self.max_hold_cards is None
                    or (self._active_managed_count_locked() - 1) < self.max_hold_cards
                )
            ):
                rehold_ok, actual_mib, _rehold_err = self._rehold_gpu_locked(
                    idx,
                    target_gpu,
                    uuid_key,
                    hold_mib,
                    baseline_apps,
                    fallback_pci_bus_id=str(entry.get("pci_bus_id") or ""),
                    fallback_numa_node=entry.get("numa_node"),
                )
                if rehold_ok:
                    sys.stderr.write(
                        f"[local-gpu] pending_rehold elastic fallback held GPU {idx} "
                        f"with {actual_mib} MiB at deadline (used {used_mib} MiB)\n"
                    )
                    self._notify_availability_locked()
                    return True

            self._pending_reholds.pop(gpu_key, None)
            self._terminate_standby_holder_locked(idx)
            self._save_registry()
            self.invalidate_cache()
            self._notify_availability_locked()
            sys.stderr.write(
                f"[local-gpu] pending_rehold timed out for GPU {idx} "
                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} app(s)); giving up\n"
            )
            return True

        # Still waiting (same-UID draining, memory draining, or intruder temporarily filling 100% VRAM)
        return False

    def _evaluate_idle_leases(
        self,
        raw_gpus: list[dict[str, Any]],
        *,
        raw_apps: list[dict[str, Any]] | None = None,
        now_mono: float | None = None,
    ) -> list[dict[str, Any]]:
        """Non-destructive idle-GPU lease check; emits structured warnings without killing."""
        check_now = time.monotonic() if now_mono is None else float(now_mono)
        gpu_by_idx = {int(g.get("index", -1)): g for g in raw_gpus}
        emitted: list[dict[str, Any]] = []
        changed = False
        with self._lock:
            active_ids = set(self._leases.keys())
            for stale_lid in list(self._lease_idle_since.keys()):
                if stale_lid not in active_ids:
                    self._lease_idle_since.pop(stale_lid, None)
            if self.idle_lease_warn_sec <= 0.0:
                return []
            for lid, lease in self._leases.items():
                gpu_idx = int(lease.get("gpu_index", -1))
                gpu = gpu_by_idx.get(gpu_idx)
                if gpu is None:
                    continue
                lease_uuid = str(lease.get("uuid") or "")
                gpu_uuid = str(gpu.get("uuid") or "")
                if lease_uuid and gpu_uuid and lease_uuid != gpu_uuid:
                    continue
                mem_used = _safe_int(gpu.get("memory_used_mib"), 0)
                util_gpu = _safe_int(gpu.get("utilization_gpu"), 0)
                effective_mem_used = mem_used
                sentinel_pid = lease.get("handoff_sentinel_pid")
                sentinel_mib = _safe_int(lease.get("handoff_sentinel_mib"), 0)
                if (
                    isinstance(sentinel_pid, int)
                    and sentinel_pid > 1
                    and sentinel_mib > 0
                ):
                    if raw_apps is not None:
                        uuid_key = gpu_uuid or lease_uuid
                        matched_sent = sum(
                            _safe_int(a.get("used_memory_mib"), 0)
                            for a in raw_apps
                            if a.get("gpu_uuid") == uuid_key and int(a.get("pid", 0)) == sentinel_pid
                        )
                        deduct_mib = matched_sent if matched_sent > 0 else sentinel_mib
                    else:
                        deduct_mib = sentinel_mib
                    if util_gpu == 0:
                        effective_mem_used = max(0, mem_used - deduct_mib)
                is_idle = effective_mem_used < self.idle_lease_mem_mib and util_gpu == 0
                if is_idle:
                    idle_since = self._lease_idle_since.setdefault(lid, check_now)
                    idle_sec = max(0.0, check_now - idle_since)
                    if idle_sec > self.idle_lease_warn_sec:
                        prev = lease.get("idle_lease_warning")
                        already_active = isinstance(prev, dict) and bool(prev.get("active"))
                        warned_at = (
                            str(prev.get("warned_at") or "")
                            if already_active
                            else ""
                        ) or _utc_now_iso()
                        warning = {
                            "active": True,
                            "gpu_index": gpu_idx,
                            "lease_id": lid,
                            "memory_used_mib": effective_mem_used,
                            "total_memory_used_mib": mem_used,
                            "sentinel_mib": sentinel_mib if isinstance(sentinel_pid, int) and sentinel_pid > 1 else 0,
                            "utilization_gpu": util_gpu,
                            "idle_sec": round(idle_sec, 1),
                            "threshold_sec": self.idle_lease_warn_sec,
                            "mem_threshold_mib": self.idle_lease_mem_mib,
                            "warned_at": warned_at,
                            "message": (
                                f"GPU {gpu_idx} held by lease {lid} has been idle "
                                f"({effective_mem_used} MiB < {self.idle_lease_mem_mib} MiB, 0% util) "
                                f"for {idle_sec:.1f}s > {self.idle_lease_warn_sec:.1f}s. "
                                "Possible Build-Outside-Lease violation (compilation inside lease)."
                            ),
                        }
                        lease["idle_lease_warning"] = warning
                        if not already_active:
                            emitted.append(dict(warning))
                            changed = True
                else:
                    self._lease_idle_since.pop(lid, None)
                    if lease.pop("idle_lease_warning", None) is not None:
                        changed = True

        for warning in emitted:
            sys.stderr.write(
                f"[local-gpu] IDLE_LEASE_WARNING {json.dumps(warning, ensure_ascii=False)}\n"
            )
            sys.stderr.flush()
        if changed and self._on_state_change:
            try:
                self._on_state_change()
            except Exception:
                pass
        return emitted

    def _rearm_idle_lease_sentinels(
        self,
        raw_gpus: list[dict[str, Any]],
        raw_apps: list[dict[str, Any]],
        candidates: list[tuple[str, int, str, int]],
    ) -> None:
        """Re-arm warm-standby anti-poach sentinel during 0-app gaps inside an active lease (#35)."""
        if self.handoff_sentinel_mib <= 0 or not candidates:
            return
        gpu_by_idx = {int(g.get("index", -1)): g for g in raw_gpus}
        now_mono = time.monotonic()
        for lid, gpu_idx, gpu_uuid, hold_mib in candidates:
            if self._watchdog_stop.is_set():
                return
            if self._rearm_backoff_until.get(lid, 0.0) > now_mono:
                continue
            target_gpu = gpu_by_idx.get(gpu_idx)
            if target_gpu is None:
                continue
            uuid_key = str(target_gpu.get("uuid") or "") or gpu_uuid
            gpu_apps_for_uuid = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
            with self._lock:
                lease_baseline_snap = self._leases.get(lid)
                baseline_for_rearm = (
                    _normalize_baseline_system_apps(lease_baseline_snap.get("baseline_system_apps"))
                    if isinstance(lease_baseline_snap, dict)
                    else []
                )
            non_baseline_rearm = self._filter_non_baseline_apps(
                gpu_apps_for_uuid, baseline_for_rearm
            )
            if non_baseline_rearm:
                continue
            # Ignore NVML 1-second rolling utilization_gpu decay during 0-app inter-subprocess gaps
            # so our anti-poach sentinel re-arms within ~50ms instead of leaving a ~1s 0-VRAM window.
            used_rearm_mib = max(0, _safe_int(target_gpu.get("memory_used_mib"), 0))
            vram_idle_for_rearm = used_rearm_mib <= self.idle_mem_threshold_mib or (
                self.hold_max_existing_mib > 0 and used_rearm_mib < self.hold_max_existing_mib
            )
            if not vram_idle_for_rearm:
                continue
            sentinel_target = max(64, min(self.handoff_sentinel_mib, max(64, hold_mib)))
            safe_sentinel_mib = self._compute_safe_hold_mib(target_gpu, sentinel_target)
            if safe_sentinel_mib <= 0:
                continue
            with self._lock:
                lease_ref = self._leases.get(lid)
                if (
                    lease_ref is None
                    or not bool(lease_ref.get("rehold_on_release", False))
                    or isinstance(lease_ref.get("handoff_sentinel_pid"), int)
                ):
                    continue
                proc = self._standby_procs.pop(gpu_idx, None)
                if proc is None or proc.poll() is not None:
                    self._ensure_standby_holder_locked(gpu_idx)
                    continue
                ok_h, actual_mib, h_err = self._send_proc_command(
                    proc,
                    f"HOLD {safe_sentinel_mib}",
                    timeout_sec=min(self.spawn_timeout_sec, 2.0),
                )
                if ok_h and actual_mib > 0 and proc.poll() is None:
                    self._procs[proc.pid] = proc
                    self._rearm_backoff_until.pop(lid, None)
                    lease_ref["handoff_sentinel_pid"] = proc.pid
                    lease_ref["handoff_sentinel_mib"] = actual_mib
                    self._save_registry()
                    self.invalidate_cache()
                    sys.stderr.write(
                        f"[local-gpu] re-armed anti-poach sentinel PID {proc.pid} "
                        f"({actual_mib} MiB) on GPU {gpu_idx} during inter-subprocess gap "
                        f"(lease={lid})\n"
                    )
                    sys.stderr.flush()
                else:
                    self._rearm_backoff_until[lid] = time.monotonic() + 1.0
                    sys.stderr.write(
                        f"[local-gpu] failed to re-arm sentinel on GPU {gpu_idx} "
                        f"(lease={lid}): {h_err}; backing off 1.0s\n"
                    )
                    self._terminate_proc(proc)
                    self._ensure_standby_holder_locked(gpu_idx)

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.is_set():
            with self._lock:
                self._prune_dead_waiters_locked(notify=True)
                if not self._leases and not self._pending_reholds and not self._waiter_reservations:
                    self._lease_idle_since.clear()
                    if self._watchdog_thread is threading.current_thread():
                        self._watchdog_thread = None
                    return
                sentinel_leases = [
                    (
                        lid,
                        int(lease["gpu_index"]),
                        str(lease.get("uuid") or ""),
                        int(lease["handoff_sentinel_pid"]),
                        bool(lease.get("rehold_on_release", False)),
                    )
                    for lid, lease in self._leases.items()
                    if isinstance(lease.get("handoff_sentinel_pid"), int)
                    and lease["handoff_sentinel_pid"] > 1
                ]
                rearm_leases = (
                    [
                        (
                            lid,
                            int(lease["gpu_index"]),
                            str(lease.get("uuid") or ""),
                            _safe_int(lease.get("hold_mib"), 0) or self.default_hold_mib,
                        )
                        for lid, lease in self._leases.items()
                        if bool(lease.get("rehold_on_release", False))
                        and not isinstance(lease.get("handoff_sentinel_pid"), int)
                        and (
                            self._enable_warm_standby
                            or int(lease["gpu_index"]) in self._standby_procs
                        )
                    ]
                    if self.handoff_sentinel_mib > 0
                    else []
                )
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
                has_any_leases = bool(self._leases)

            sampled_gpus_for_idle: list[dict[str, Any]] | None = None
            sampled_apps_for_idle: list[dict[str, Any]] | None = None
            if (sentinel_leases or rearm_leases) and not self._watchdog_stop.is_set():
                ok_s, raw_gpus_s, raw_apps_s, _err_s = self._get_raw_smi(force=True)
                if ok_s:
                    sampled_gpus_for_idle = raw_gpus_s
                    sampled_apps_for_idle = raw_apps_s
                our_uid = self._get_our_uid()
                for lid, gpu_idx, gpu_uuid, sentinel_pid, want_rehold in sentinel_leases:
                    if self._watchdog_stop.is_set():
                        return
                    if not self._is_holder_alive(sentinel_pid):
                        with self._lock:
                            lease_ref = self._leases.get(lid)
                            if lease_ref and lease_ref.get("handoff_sentinel_pid") == sentinel_pid:
                                lease_ref["handoff_sentinel_pid"] = None
                                lease_ref["handoff_sentinel_mib"] = 0
                                self._save_registry()
                        continue
                    if not ok_s:
                        continue
                    target_gpu = next((g for g in raw_gpus_s if g["index"] == gpu_idx), None)
                    uuid_key = (target_gpu.get("uuid") if target_gpu else "") or gpu_uuid
                    other_apps = [
                        a
                        for a in raw_apps_s
                        if a["gpu_uuid"] == uuid_key and int(a.get("pid", 0)) != sentinel_pid
                    ]
                    if other_apps:
                        with self._lock:
                            lease_ref_bl = self._leases.get(lid)
                            baseline_for_sentinel = (
                                _normalize_baseline_system_apps(
                                    lease_ref_bl.get("baseline_system_apps")
                                )
                                if isinstance(lease_ref_bl, dict)
                                else []
                            )
                        non_baseline_other = self._filter_non_baseline_apps(
                            other_apps, baseline_for_sentinel
                        )
                        if non_baseline_other:
                            # Anti-poach sentinel yields ONLY when every non-baseline app is
                            # confirmed to belong to our UID (fail-closed against foreign poachers,
                            # foreign+same-UID coexistence, and unreadable/unknown UIDs).
                            all_same_uid_yield = _gpu_apps_all_same_uid(
                                non_baseline_other, our_uid, pid_uid_fn=self._get_pid_uid
                            )
                            if all_same_uid_yield:
                                with self._lock:
                                    lease_ref = self._leases.get(lid)
                                    if lease_ref and lease_ref.get("handoff_sentinel_pid") == sentinel_pid:
                                        self._terminate_holder(sentinel_pid)
                                        lease_ref["handoff_sentinel_pid"] = None
                                        lease_ref["handoff_sentinel_mib"] = 0
                                        self._save_registry()
                                        self.invalidate_cache()
                                        if want_rehold:
                                            self._ensure_standby_holder_locked(gpu_idx)
                                        sys.stderr.write(
                                            f"[local-gpu] handoff sentinel PID {sentinel_pid} yielded GPU {gpu_idx} "
                                            f"to active process(es) {[a['pid'] for a in non_baseline_other]}\n"
                                        )

            for lid, gpu_idx, gpu_uuid, owner_pid in leases_to_check:
                if self._watchdog_stop.is_set():
                    return
                if not self._is_owner_pid_alive(owner_pid):
                    with self._lock:
                        lease_snap = self._leases.get(lid)
                        ignore_spid = (
                            lease_snap.get("handoff_sentinel_pid")
                            if isinstance(lease_snap, dict)
                            else None
                        )
                        baseline_snap = (
                            _normalize_baseline_system_apps(lease_snap.get("baseline_system_apps"))
                            if isinstance(lease_snap, dict)
                            else []
                        )
                    self._wait_for_gpu_drain(
                        gpu_idx,
                        gpu_uuid,
                        ignore_pid=ignore_spid,
                        baseline_system_apps=baseline_snap,
                    )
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

            if rearm_leases and sampled_gpus_for_idle is not None and not self._watchdog_stop.is_set():
                try:
                    self._rearm_idle_lease_sentinels(
                        sampled_gpus_for_idle,
                        sampled_apps_for_idle or [],
                        rearm_leases,
                    )
                except Exception as exc:
                    sys.stderr.write(f"[local-gpu] sentinel re-arm error: {exc}\n")

            now_idle_mono = time.monotonic()
            if (
                has_any_leases
                and self.idle_lease_warn_sec > 0.0
                and not self._watchdog_stop.is_set()
                and (
                    sampled_gpus_for_idle is not None
                    or (now_idle_mono - self._last_idle_check_mono) >= self.idle_lease_poll_sec
                )
            ):
                if sampled_gpus_for_idle is None:
                    ok_i, raw_gpus_i, raw_apps_i, _err_i = self._get_raw_smi(force=True)
                    if ok_i:
                        sampled_gpus_for_idle = raw_gpus_i
                        sampled_apps_for_idle = raw_apps_i
                self._last_idle_check_mono = now_idle_mono
                if sampled_gpus_for_idle is not None:
                    try:
                        self._evaluate_idle_leases(
                            sampled_gpus_for_idle,
                            raw_apps=sampled_apps_for_idle,
                            now_mono=now_idle_mono,
                        )
                    except Exception as exc:
                        sys.stderr.write(f"[local-gpu] idle-lease watchdog error: {exc}\n")

            with self._lock:
                pending_keys = list(self._pending_reholds.keys())

            if pending_keys and not self._watchdog_stop.is_set():
                ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
                any_changed = False
                pending_sweeps: list[tuple[int, str, set[int]]] = []
                for gpu_key in pending_keys:
                    if self._watchdog_stop.is_set():
                        return
                    try:
                        with self._lock:
                            if self._process_pending_rehold_locked(
                                gpu_key, ok, raw_gpus, raw_apps, err, sweep_out=pending_sweeps
                            ):
                                any_changed = True
                    except Exception as exc:
                        sys.stderr.write(
                            f"[local-gpu] pending_rehold poll error for GPU {gpu_key}: {exc}\n"
                        )
                for s_idx, s_uuid, s_exclude in pending_sweeps:
                    if self._watchdog_stop.is_set():
                        return
                    try:
                        killed = self._kill_owned_gpu_processes(
                            gpu_index=s_idx,
                            gpu_uuid=s_uuid,
                            owner_pids=[],
                            exclude_pids=s_exclude,
                        )
                        if killed:
                            self.invalidate_cache()
                    except Exception as exc:
                        sys.stderr.write(
                            f"[local-gpu] pending_rehold last-resort sweep error for GPU {s_idx}: {exc}\n"
                        )
                if any_changed and self._on_state_change:
                    try:
                        self._on_state_change()
                    except Exception:
                        pass

            with self._lock:
                if not self._leases and not self._pending_reholds and not self._waiter_reservations:
                    if self._watchdog_thread is threading.current_thread():
                        self._watchdog_thread = None
                    return
                has_pending = bool(self._pending_reholds)
                has_reservations = bool(self._waiter_reservations)
                res_delay = (
                    self._next_reservation_expiry_delay_locked(now_mono=time.monotonic())
                    if has_reservations
                    else None
                )
                has_sentinel = any(
                    isinstance(lease.get("handoff_sentinel_pid"), int)
                    and lease["handoff_sentinel_pid"] > 1
                    for lease in self._leases.values()
                )
                has_rearm_watch = self.handoff_sentinel_mib > 0 and any(
                    bool(lease.get("rehold_on_release", False))
                    and not isinstance(lease.get("handoff_sentinel_pid"), int)
                    and (
                        self._enable_warm_standby
                        or int(lease["gpu_index"]) in self._standby_procs
                    )
                    for lease in self._leases.values()
                )
                has_watched_pid = any(
                    isinstance(lease.get("owner_pid"), int) and lease["owner_pid"] > 1
                    for lease in self._leases.values()
                )
                has_idle_watch = bool(self._leases) and self.idle_lease_warn_sec > 0.0
                self._watchdog_wake.clear()

            waits: list[float] = []
            if has_sentinel or has_rearm_watch:
                waits.append(self.handoff_poll_sec)
            if has_pending:
                waits.append(self.pending_rehold_poll_sec)
            if has_reservations:
                wait_res = self.watchdog_interval_sec
                if res_delay is not None:
                    wait_res = min(wait_res, max(0.01, res_delay))
                waits.append(wait_res)
            if has_watched_pid:
                waits.append(self.watchdog_interval_sec)
            if has_idle_watch:
                waits.append(self.idle_lease_poll_sec)
            if waits:
                self._watchdog_wake.wait(timeout=min(waits))
            else:
                self._watchdog_wake.wait()

    def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        ok, gpus, apps, err = query_nvml_raw()
        if ok:
            return ok, gpus, apps, err
        return query_nvidia_smi_raw()

    def _get_raw_smi(self, force: bool = False) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        now = time.monotonic()
        cached = self._cached_raw
        if not force and cached is not None and (now - cached[0]) < self.cache_ttl_sec:
            return cached[1], cached[2], cached[3], cached[4]
        ok, gpus, apps, err = self._query_nvidia_smi()
        if ok:
            _attach_gpu_topology(gpus)
        self._cached_raw = (time.monotonic(), ok, gpus, apps, err)
        return ok, gpus, apps, err

    def invalidate_cache(self) -> None:
        self._cached_raw = None

    def _spawn_holder_process(
        self,
        gpu_index: int,
        hold_mib: int,
        *,
        control_stdin: bool = True,
        standby: bool = False,
    ) -> tuple[int, int, subprocess.Popen[Any]]:
        self._ready_dir.mkdir(parents=True, exist_ok=True)
        ready_fd, ready_path_str = tempfile.mkstemp(
            prefix=f"gpu_hold_{gpu_index}_",
            suffix=".ready",
            dir=str(self._ready_dir),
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
        if control_stdin:
            cmd.append("--control-stdin")
        if standby:
            cmd.append("--standby")

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE if control_stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE if control_stdin else subprocess.DEVNULL,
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
                        actual_mib = _safe_int(parts[2], 0 if standby else hold_mib) if len(parts) >= 3 else (0 if standby else hold_mib)
                        return pid, actual_mib, proc
                    if content.startswith("ERROR "):
                        err_msg = content[6:].strip() or "GPU holder failed"
                        self._terminate_proc(proc)
                        raise RuntimeError(err_msg)

                rc = proc.poll()
                if rc is not None:
                    self._close_proc_pipes(proc)
                    err_msg = ""
                    if ready_path.exists():
                        try:
                            err_msg = ready_path.read_text(encoding="utf-8", errors="replace").strip()
                        except OSError:
                            pass
                    if err_msg.startswith("ERROR "):
                        err_msg = err_msg[6:].strip()
                    raise RuntimeError(err_msg or f"GPU holder exited with code {rc}")

                time.sleep(0.02)

            self._terminate_proc(proc)
            raise RuntimeError(f"Timed out waiting for GPU {gpu_index} holder to initialize CUDA")
        finally:
            try:
                ready_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
        pid, actual_mib, proc = self._spawn_holder_process(
            gpu_index, hold_mib, control_stdin=True, standby=False
        )
        self._procs[pid] = proc
        return pid, actual_mib

    def _is_holder_controllable(self, pid: int) -> bool:
        proc = self._procs.get(pid)
        return (
            proc is not None
            and proc.poll() is None
            and proc.stdin is not None
            and proc.stdout is not None
        )

    def _send_proc_command(
        self,
        proc: subprocess.Popen[Any],
        command: str,
        *,
        timeout_sec: float = DEFAULT_HOLDER_CMD_TIMEOUT_SEC,
    ) -> tuple[bool, int, str]:
        if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            return False, 0, "holder control pipe unavailable"
        try:
            proc.stdin.write((command.strip() + "\n").encode("utf-8"))
            proc.stdin.flush()
        except OSError as exc:
            return False, 0, f"holder stdin write failed: {exc}"
        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, 0, f"timed out waiting for holder reply to {command!r}"
            try:
                readable, _, _ = select.select([proc.stdout], [], [], min(0.1, remaining))
            except (OSError, ValueError) as exc:
                return False, 0, f"holder stdout select failed: {exc}"
            if readable:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    return False, 0, "holder closed stdout unexpectedly"
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("OK"):
                    parts = line.split()
                    mib = _safe_int(parts[1], 0) if len(parts) >= 2 else 0
                    return True, mib, ""
                if line.startswith("ERR"):
                    return False, 0, line[3:].strip() or "holder command error"
                return False, 0, f"unexpected holder reply: {line!r}"
            if proc.poll() is not None:
                return False, 0, f"holder exited ({proc.returncode}) during {command!r}"

    def _send_holder_command(
        self,
        pid: int,
        command: str,
        *,
        timeout_sec: float = DEFAULT_HOLDER_CMD_TIMEOUT_SEC,
    ) -> tuple[bool, int, str]:
        proc = self._procs.get(pid)
        if proc is None:
            return False, 0, f"holder PID {pid} is not controllable"
        return self._send_proc_command(proc, command, timeout_sec=timeout_sec)

    def _ensure_standby_holder_locked(self, gpu_index: int) -> None:
        if not self._enable_warm_standby or self._watchdog_stop.is_set():
            return
        existing = self._standby_procs.get(gpu_index)
        if existing is not None and existing.poll() is None:
            return
        self._standby_procs.pop(gpu_index, None)
        try:
            _pid, _mib, proc = self._spawn_holder_process(
                gpu_index, 0, control_stdin=True, standby=True
            )
            self._standby_procs[gpu_index] = proc
        except Exception:
            pass

    def _terminate_standby_holder_locked(self, gpu_index: int) -> None:
        proc = self._standby_procs.pop(gpu_index, None)
        if proc is not None:
            self._terminate_proc(proc)

    def _terminate_all_standby_holders_locked(self) -> None:
        keys = list(self._standby_procs.keys())
        for idx in keys:
            self._terminate_standby_holder_locked(idx)

    def _spawn_or_promote_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
        proc = self._standby_procs.pop(gpu_index, None)
        if proc is not None:
            if proc.poll() is None:
                ok, actual_mib, _err = self._send_proc_command(
                    proc, f"HOLD {int(hold_mib)}", timeout_sec=self.spawn_timeout_sec
                )
                if ok and actual_mib > 0 and proc.poll() is None:
                    self._procs[proc.pid] = proc
                    return proc.pid, actual_mib
            self._terminate_proc(proc)
        return self._spawn_holder(gpu_index, hold_mib)

    @staticmethod
    def _close_proc_pipes(proc: subprocess.Popen[Any]) -> None:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def _terminate_proc(self, proc: subprocess.Popen[Any]) -> None:
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(b"QUIT\n")
                        proc.stdin.flush()
                        proc.wait(timeout=min(0.6, self.terminate_timeout_sec))
                    except (OSError, subprocess.TimeoutExpired):
                        pass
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
        finally:
            self._close_proc_pipes(proc)

    def _terminate_holder(self, pid: int) -> None:
        proc = self._procs.pop(pid, None)
        if proc is not None:
            self._terminate_proc(proc)
            return
        # Never signal an arbitrary/reused PID after restart unless verified as our hold-worker.
        if not self._is_holder_alive(pid):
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

        if not self._is_holder_alive(pid):
            return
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

    def _get_managed_holder_pids_locked(self) -> set[int]:
        pids: set[int] = set()
        for entry in self._holders.values():
            p = entry.get("pid")
            if isinstance(p, int) and p > 1:
                pids.add(p)
        for proc in self._standby_procs.values():
            p = getattr(proc, "pid", None)
            if isinstance(p, int) and p > 1:
                pids.add(p)
        for lease in self._leases.values():
            p = lease.get("handoff_sentinel_pid")
            if isinstance(p, int) and p > 1:
                pids.add(p)
        for p in self._procs.keys():
            if isinstance(p, int) and p > 1:
                pids.add(p)
        return pids

    def _signal_pid(self, pid: int, sig: int) -> bool:
        try:
            os.kill(pid, sig)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return False

    def _collect_gpu_owned_app_pids(
        self,
        gpu_index: int,
        gpu_uuid: str = "",
        *,
        exclude_pids: set[int] | None = None,
    ) -> list[int]:
        excluded = exclude_pids or set()
        our_uid = self._get_our_uid()
        ok, raw_gpus, raw_apps, _err = self._get_raw_smi(force=True)
        if not ok:
            return []
        uuid_key = gpu_uuid
        if not uuid_key:
            target = next((g for g in raw_gpus if int(g.get("index", -1)) == gpu_index), None)
            uuid_key = str(target.get("uuid") or "") if target else ""
        if not uuid_key:
            return []
        out: list[int] = []
        seen: set[int] = set()
        for app in raw_apps:
            if app.get("gpu_uuid") != uuid_key:
                continue
            pid = _safe_int(app.get("pid"), 0)
            if pid <= 1 or pid in excluded or pid in seen:
                continue
            if self._get_pid_uid(pid) != our_uid:
                continue
            seen.add(pid)
            out.append(pid)
        return out

    def _kill_owned_gpu_processes(
        self,
        *,
        gpu_index: int,
        gpu_uuid: str = "",
        owner_pids: list[int] | None = None,
        exclude_pids: set[int] | None = None,
        term_wait_sec: float = 1.5,
        kill_wait_sec: float = 0.5,
    ) -> list[int]:
        """Safely terminate (SIGTERM -> SIGKILL) same-UID job/app processes on a released GPU.

        Never signals PIDs belonging to other users, PID <= 1, the sidecar or any of its
        ancestors, or hold/sentinel/standby workers belonging to other GPUs.
        """
        our_uid = self._get_our_uid()
        base_protected = _ancestor_pids(os.getpid()) | set(exclude_pids or ())

        def _current_protected() -> set[int]:
            with self._lock:
                live_managed = self._get_managed_holder_pids_locked()
            return base_protected | live_managed

        initial_protected = _current_protected()
        roots = [
            int(p)
            for p in (owner_pids or [])
            if isinstance(p, int) and p > 1 and p not in initial_protected and self._get_pid_uid(p) == our_uid
        ]

        def _gather_targets() -> list[int]:
            protected = _current_protected()
            ordered: list[int] = []
            seen: set[int] = set()
            for p in _collect_owned_descendants(
                roots, our_uid=our_uid, protected=protected, pid_uid_fn=self._get_pid_uid
            ):
                if p not in seen and p not in protected:
                    seen.add(p)
                    ordered.append(p)
            app_pids = self._collect_gpu_owned_app_pids(gpu_index, gpu_uuid, exclude_pids=protected)
            if app_pids:
                for p in _collect_owned_descendants(
                    app_pids, our_uid=our_uid, protected=protected, pid_uid_fn=self._get_pid_uid
                ):
                    if p not in seen and p not in protected:
                        seen.add(p)
                        ordered.append(p)
            return ordered

        targets = _gather_targets()
        if not targets:
            return []

        signaled: set[int] = set()
        protected_now = _current_protected()
        for pid in targets:
            if pid in protected_now or self._get_pid_uid(pid) != our_uid:
                continue
            if not self._is_owner_pid_alive(pid):
                continue
            if self._signal_pid(pid, signal.SIGTERM):
                signaled.add(pid)

        if signaled and term_wait_sec > 0:
            deadline = time.monotonic() + term_wait_sec
            while time.monotonic() < deadline:
                if not any(self._is_owner_pid_alive(p) for p in signaled):
                    break
                time.sleep(0.05)

        # Re-scan once to catch survivors and any children spawned during SIGTERM, then SIGKILL.
        late_targets = _gather_targets()
        protected_now = _current_protected()
        survivors: list[int] = []
        seen_surv: set[int] = set()
        for pid in [*targets, *late_targets]:
            if pid in seen_surv or pid in protected_now:
                continue
            seen_surv.add(pid)
            if self._get_pid_uid(pid) != our_uid:
                continue
            if self._is_owner_pid_alive(pid):
                survivors.append(pid)

        killed_hard: set[int] = set()
        for pid in survivors:
            if self._signal_pid(pid, signal.SIGKILL):
                signaled.add(pid)
                killed_hard.add(pid)

        if killed_hard and kill_wait_sec > 0:
            deadline = time.monotonic() + kill_wait_sec
            while time.monotonic() < deadline:
                if not any(self._is_owner_pid_alive(p) for p in killed_hard):
                    break
                time.sleep(0.05)

        return sorted(signaled)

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

    def _strict_held_gpu_indices_locked(self) -> list[int]:
        """Return sorted GPU indices with active holders, was_held leases, or pending reholds."""
        indices: set[int] = set()
        for k, entry in self._holders.items():
            pid = entry.get("pid")
            if isinstance(pid, int) and pid > 0:
                idx = _safe_int(entry.get("gpu_index"), _safe_int(k, -1))
                if idx >= 0:
                    indices.add(idx)
        for lease in self._leases.values():
            if bool(lease.get("was_held")):
                idx = _safe_int(lease.get("gpu_index"), -1)
                if idx >= 0:
                    indices.add(idx)
        for k, entry in self._pending_reholds.items():
            idx = _safe_int(entry.get("gpu_index"), _safe_int(k, -1))
            if idx >= 0:
                indices.add(idx)
        return sorted(indices)

    def _managed_held_gpu_indices_locked(self) -> list[int]:
        """Return sorted GPU indices currently belonging to the self-held pool."""
        indices: set[int] = set(self._strict_held_gpu_indices_locked())
        for lease in self._leases.values():
            if bool(lease.get("claim_idle")):
                idx = _safe_int(lease.get("gpu_index"), -1)
                if idx >= 0:
                    indices.add(idx)
        return sorted(indices)

    def _find_unheld_numa_conflict_locked(
        self,
        target_idx: int,
        target_gpu: dict[str, Any],
        gpus_by_idx: dict[int, dict[str, Any]],
    ) -> tuple[int, int, str] | None:
        """Return (numa_node, conflict_gpu, role) if target_idx shares a NUMA node
        with any other currently held, actively leased, or pending-rehold GPU.
        """
        target_numa = _parse_numa_node_value(target_gpu.get("numa_node"))
        if target_numa is None:
            pci = normalize_pci_bus_id(target_gpu.get("pci_bus_id") or "")
            if pci:
                target_numa = resolve_numa_node(pci, gpu_uuid=str(target_gpu.get("uuid") or ""))
        if target_numa is None:
            return None

        roles_by_gpu: dict[int, set[str]] = {}
        numa_by_gpu: dict[int, int] = {}

        def _record(
            other_idx: int,
            role: str,
            raw_numa: Any = None,
            raw_pci: Any = "",
            raw_uuid: str = "",
        ) -> None:
            if other_idx < 0 or other_idx == target_idx:
                return
            nn = _parse_numa_node_value(raw_numa)
            if nn is None:
                g_other = gpus_by_idx.get(other_idx)
                if g_other is not None:
                    nn = _parse_numa_node_value(g_other.get("numa_node"))
                    if nn is None and not raw_pci:
                        raw_pci = g_other.get("pci_bus_id") or ""
                        raw_uuid = raw_uuid or str(g_other.get("uuid") or "")
            if nn is None:
                pci = normalize_pci_bus_id(raw_pci)
                if pci:
                    nn = resolve_numa_node(pci, gpu_uuid=raw_uuid)
            if nn is None:
                return
            numa_by_gpu[other_idx] = nn
            roles_by_gpu.setdefault(other_idx, set()).add(role)

        for k, entry in self._holders.items():
            pid = entry.get("pid")
            if isinstance(pid, int) and pid > 0:
                _record(
                    _safe_int(entry.get("gpu_index"), _safe_int(k, -1)),
                    "held",
                    raw_numa=entry.get("numa_node"),
                    raw_pci=entry.get("pci_bus_id") or "",
                    raw_uuid=str(entry.get("uuid") or ""),
                )
        for lease in self._leases.values():
            _record(
                _safe_int(lease.get("gpu_index"), -1),
                "leased",
                raw_numa=lease.get("numa_node"),
                raw_pci=lease.get("pci_bus_id") or "",
                raw_uuid=str(lease.get("uuid") or ""),
            )
        for k, entry in self._pending_reholds.items():
            _record(
                _safe_int(entry.get("gpu_index"), _safe_int(k, -1)),
                "pending-rehold",
                raw_numa=entry.get("numa_node"),
                raw_pci=entry.get("pci_bus_id") or "",
                raw_uuid=str(entry.get("uuid") or ""),
            )
        for g_other in gpus_by_idx.values():
            o_idx = _safe_int(g_other.get("index"), -1)
            if o_idx == target_idx:
                continue
            if g_other.get("is_held"):
                _record(
                    o_idx,
                    "held",
                    raw_numa=g_other.get("numa_node"),
                    raw_pci=g_other.get("pci_bus_id") or "",
                    raw_uuid=str(g_other.get("uuid") or ""),
                )
            if g_other.get("is_leased"):
                _record(
                    o_idx,
                    "leased",
                    raw_numa=g_other.get("numa_node"),
                    raw_pci=g_other.get("pci_bus_id") or "",
                    raw_uuid=str(g_other.get("uuid") or ""),
                )
            if g_other.get("is_pending_rehold"):
                _record(
                    o_idx,
                    "pending-rehold",
                    raw_numa=g_other.get("numa_node"),
                    raw_pci=g_other.get("pci_bus_id") or "",
                    raw_uuid=str(g_other.get("uuid") or ""),
                )

        for other_idx in sorted(roles_by_gpu):
            if numa_by_gpu.get(other_idx) == target_numa:
                roles = roles_by_gpu[other_idx]
                if "held" in roles and "leased" in roles:
                    role_str = "held/leased"
                elif "held" in roles:
                    role_str = "held"
                elif "leased" in roles:
                    role_str = "leased"
                else:
                    role_str = "pending-rehold"
                return target_numa, other_idx, role_str
        return None

    @staticmethod
    def _format_unheld_denied_error(held_pool: list[int], requested_gpu: int | None = None) -> str:
        held_str = ", ".join(str(i) for i in held_pool)
        wait_examples = " or ".join(f"--gpu {i} --wait" for i in held_pool[:3])
        target_desc = (
            f"unheld idle GPU {requested_gpu}"
            if requested_gpu is not None
            else "an unheld idle GPU"
        )
        return (
            f"Refused {target_desc}: host has active held GPUs [{held_str}]. "
            f"Drop --allow-idle and target one of the held GPUs with --wait "
            f"(e.g. {wait_examples}). "
            f"Operator-only override: {ENV_ALLOW_UNHELD_GPU_WHEN_HELD}=1."
        )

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

    def _notify_availability_locked(self) -> None:
        """Wake all long-poll waiters immediately after pool availability changes."""
        self._availability_gen += 1
        self._cond.notify_all()

    @staticmethod
    def _waiter_queue_key(entry: dict[str, Any]) -> tuple[float, int]:
        return (float(entry.get("enqueued_monotonic", 0.0)), int(entry.get("seq", 0)))

    @staticmethod
    def _waiter_matches_gpu(entry: dict[str, Any], gpu_idx: int) -> bool:
        target = entry.get("gpu_index")
        return target is None or int(target) == int(gpu_idx)

    def _is_waiter_alive_locked(self, entry: dict[str, Any], *, now_mono: float) -> bool:
        expires_mono = entry.get("expires_monotonic")
        if expires_mono is not None and now_mono >= float(expires_mono):
            return False
        owner_pid = entry.get("owner_pid")
        if isinstance(owner_pid, int) and owner_pid > 1:
            if not self._is_owner_pid_alive(owner_pid):
                return False
        return True

    def _prune_dead_waiters_locked(
        self,
        *,
        now_mono: float | None = None,
        notify: bool = True,
    ) -> bool:
        cur_mono = time.monotonic() if now_mono is None else float(now_mono)
        pruned_any = False
        dead_active: list[str] = []
        for wid, entry in self._waiters.items():
            owner_pid = entry.get("owner_pid")
            if isinstance(owner_pid, int) and owner_pid > 1 and not self._is_owner_pid_alive(owner_pid):
                dead_active.append(wid)
        for wid in dead_active:
            self._waiters.pop(wid, None)
            self._waiter_reservations.pop(wid, None)
            self._waiter_enqueued_history.pop(wid, None)
            pruned_any = True

        dead_res: list[tuple[str, bool]] = []
        for wid, entry in self._waiter_reservations.items():
            owner_pid = entry.get("owner_pid")
            pid_dead = isinstance(owner_pid, int) and owner_pid > 1 and not self._is_owner_pid_alive(owner_pid)
            expired = cur_mono >= float(entry.get("expires_monotonic", 0.0))
            if pid_dead or expired:
                dead_res.append((wid, pid_dead))
        for wid, pid_dead in dead_res:
            self._waiter_reservations.pop(wid, None)
            if pid_dead:
                # Keep history on plain grace expiry so a slow-but-alive client retains
                # its original timestamp on next poll, while dead PIDs are forgotten.
                self._waiter_enqueued_history.pop(wid, None)
            pruned_any = True

        # Bound _waiter_enqueued_history so abandoned/expired/PID-less waiter_ids cannot
        # leak memory indefinitely or jump ahead if reused much later.
        history_ttl = max(60.0, 3.0 * self.waiter_reservation_sec)
        stale_hist = [
            wid
            for wid, hist in self._waiter_enqueued_history.items()
            if wid not in self._waiters
            and wid not in self._waiter_reservations
            and (cur_mono - float(hist[3])) >= history_ttl
        ]
        for wid in stale_hist:
            self._waiter_enqueued_history.pop(wid, None)

        if pruned_any and notify:
            self._notify_availability_locked()
        return pruned_any

    def _next_reservation_expiry_delay_locked(self, *, now_mono: float) -> float | None:
        if not self._waiter_reservations:
            return None
        earliest = min(float(e.get("expires_monotonic", now_mono)) for e in self._waiter_reservations.values())
        return max(0.0, earliest - now_mono)

    def _find_older_waiter_for_gpu_locked(
        self,
        gpu_idx: int,
        *,
        exclude_waiter_id: str | None = None,
        my_key: tuple[float, int] | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any] | None:
        cur_mono = time.monotonic() if now_mono is None else float(now_mono)
        oldest: dict[str, Any] | None = None
        oldest_key: tuple[float, int] | None = None
        for pool in (self._waiters.values(), self._waiter_reservations.values()):
            for entry in pool:
                ewid = str(entry.get("waiter_id") or "")
                if exclude_waiter_id and ewid == exclude_waiter_id:
                    continue
                if not self._waiter_matches_gpu(entry, gpu_idx):
                    continue
                if not self._is_waiter_alive_locked(entry, now_mono=cur_mono):
                    continue
                ekey = self._waiter_queue_key(entry)
                if my_key is not None and ekey >= my_key:
                    continue
                if oldest_key is None or ekey < oldest_key:
                    oldest = entry
                    oldest_key = ekey
        return oldest

    def _has_older_matching_waiter_locked(
        self,
        *,
        gpu_index: int | None,
        exclude_waiter_id: str | None = None,
        my_key: tuple[float, int] | None = None,
    ) -> dict[str, Any] | None:
        cur_mono = time.monotonic()
        oldest: dict[str, Any] | None = None
        oldest_key: tuple[float, int] | None = None
        for pool in (self._waiters.values(), self._waiter_reservations.values()):
            for entry in pool:
                ewid = str(entry.get("waiter_id") or "")
                if exclude_waiter_id and ewid == exclude_waiter_id:
                    continue
                if gpu_index is not None and not self._waiter_matches_gpu(entry, gpu_index):
                    continue
                if not self._is_waiter_alive_locked(entry, now_mono=cur_mono):
                    continue
                ekey = self._waiter_queue_key(entry)
                if my_key is not None and ekey >= my_key:
                    continue
                if oldest_key is None or ekey < oldest_key:
                    oldest = entry
                    oldest_key = ekey
        return oldest

    def _sorted_waiters_locked(self) -> list[dict[str, Any]]:
        return sorted(
            self._waiters.values(),
            key=self._waiter_queue_key,
        )

    @staticmethod
    def _public_waiter(entry: dict[str, Any], *, now_mono: float) -> dict[str, Any]:
        enqueued = float(entry.get("enqueued_monotonic", now_mono))
        public = {
            "waiter_id": str(entry.get("waiter_id") or ""),
            "label": str(entry.get("label") or ""),
            "workload_class": str(entry.get("workload_class") or "default"),
            "numa_policy": str(entry.get("numa_policy") or ""),
            "owner_pid": entry.get("owner_pid"),
            "waiting_sec": round(max(0.0, now_mono - enqueued), 3),
            "enqueued_at": str(entry.get("enqueued_at") or ""),
        }
        if entry.get("gpu_index") is not None:
            public["gpu_index"] = int(entry["gpu_index"])
        waiting_reason = str(entry.get("waiting_reason") or "").strip()
        if waiting_reason:
            public["waiting_reason"] = waiting_reason
        waiting_detail = str(entry.get("waiting_detail") or "").strip()
        if waiting_detail:
            public["waiting_detail"] = waiting_detail
        return public

    def _register_waiter_locked(
        self,
        waiter_id: str,
        *,
        gpu_index: int | None,
        owner_pid: int | None,
        label: str,
        worktree: str,
        workload_class: str,
        numa_policy: str,
        last_attempt_gen: int,
        timeout_sec: float,
        waiting_reason: str = "",
        waiting_detail: str = "",
    ) -> dict[str, Any]:
        now_mono = time.monotonic()
        now_epoch = time.time()
        existing = self._waiters.get(waiter_id)
        if existing is not None:
            # A retry with the same waiter_id supersedes a stale long-poll waiter while
            # preserving its original FIFO enqueued_at position (stored in history).
            self._waiters.pop(waiter_id, None)
        self._waiter_reservations.pop(waiter_id, None)
        history = self._waiter_enqueued_history.get(waiter_id)
        if history is not None:
            enqueued_mono, enqueued_epoch, orig_seq, _last_seen = history
            self._waiter_enqueued_history[waiter_id] = (enqueued_mono, enqueued_epoch, orig_seq, now_mono)
        else:
            self._waiter_seq += 1
            enqueued_mono, enqueued_epoch, orig_seq = now_mono, now_epoch, self._waiter_seq
            self._waiter_enqueued_history[waiter_id] = (enqueued_mono, enqueued_epoch, orig_seq, now_mono)
        entry = {
            "waiter_id": waiter_id,
            "label": label,
            "workload_class": workload_class,
            "numa_policy": numa_policy,
            "owner_pid": owner_pid,
            "gpu_index": gpu_index,
            "worktree": worktree,
            "timeout_sec": float(timeout_sec),
            "enqueued_at": datetime.fromtimestamp(enqueued_epoch, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "enqueued_micros": enqueued_mono,
            "enqueued_monotonic": enqueued_mono,
            "seq": orig_seq,
            "last_attempt_gen": int(last_attempt_gen),
            "waiting_reason": str(waiting_reason or "").strip(),
            "waiting_detail": str(waiting_detail or "").strip()[:180],
        }
        self._waiters[waiter_id] = entry
        return entry

    def _remove_waiter_locked(self, waiter_id: str, *, keep_history: bool) -> bool:
        existed = self._waiters.pop(waiter_id, None) is not None
        if not keep_history:
            self._waiter_reservations.pop(waiter_id, None)
            self._waiter_enqueued_history.pop(waiter_id, None)
        return existed

    def _reserve_waiter_slot_locked(self, entry: dict[str, Any], *, now_mono: float) -> None:
        """Move a timed-out alive waiter into a bounded head-of-line reservation window."""
        if self.waiter_reservation_sec <= 0.0:
            return
        reason = str(entry.get("waiting_reason") or "").strip()
        if reason not in ("busy", "numa_busy", "no_held_gpu"):
            return
        owner_pid = entry.get("owner_pid")
        if isinstance(owner_pid, int) and owner_pid > 1 and not self._is_owner_pid_alive(owner_pid):
            return
        wid = str(entry.get("waiter_id") or "")
        if not wid:
            return
        res_entry = dict(entry)
        res_entry["last_heartbeat_monotonic"] = now_mono
        res_entry["expires_monotonic"] = now_mono + self.waiter_reservation_sec
        self._waiter_reservations[wid] = res_entry
        self._ensure_watchdog_locked()

    def _is_waiter_next_locked(self, waiter_id: str, gen: int) -> bool:
        self._prune_dead_waiters_locked(notify=False)
        for entry in self._sorted_waiters_locked():
            if int(entry.get("last_attempt_gen", -1)) != gen:
                return str(entry.get("waiter_id") or "") == waiter_id
        return False

    def cancel_waiter(self, waiter_id: str) -> dict[str, Any]:
        wid = str(waiter_id or "").strip()
        if not wid:
            return {"ok": False, "error": "Missing waiter_id", "state": self.get_state(force=True)}
        with self._lock:
            existed = self._remove_waiter_locked(wid, keep_history=False)
            res_existed = self._waiter_reservations.pop(wid, None) is not None
            if existed or res_existed:
                self._notify_availability_locked()
            else:
                self._cond.notify_all()
            state = self.get_state(force=True)
        return {"ok": True, "waiter_id": wid, "removed": (existed or res_existed), "state": state}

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
            waiters_snapshot = [dict(w) for w in self._sorted_waiters_locked()]
            managed_pids = self._get_managed_holder_pids_locked()

        our_uid = self._get_our_uid()
        now_mono = time.monotonic()
        waiters_public = [self._public_waiter(w, now_mono=now_mono) for w in waiters_snapshot]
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
                "hold_max_existing_mib": self.hold_max_existing_mib,
                "hold_max_util_pct": self.hold_max_util_pct,
                "allow_unheld_when_held": _allow_unheld_gpu_when_held(),
                "total_gpus": 0,
                "held_count": held_cnt,
                "leased_count": leased_cnt,
                "pending_rehold_count": pending_cnt,
                "orphaned_hold_count": 0,
                "managed_count": managed_cnt,
                "idle_count": 0,
                "holdable_low_vram_count": 0,
                "hidden_busy_count": 0,
                "can_hold_more": True if self.max_hold_cards is None else managed_cnt < self.max_hold_cards,
                "visible_gpus": [],
                "gpus": [],
                "leases": list(leases_snapshot.values()),
                "pending_reholds": pending_public_list,
                "waiters": waiters_public,
                "waiter_count": len(waiters_public),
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
        orphaned_hold_count = 0
        idle_count = 0
        holdable_low_vram_count = 0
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
            sentinel_pid = (
                lease_entry.get("handoff_sentinel_pid")
                if (lease_entry is not None and isinstance(lease_entry.get("handoff_sentinel_pid"), int))
                else None
            )
            ignored_pids = {p for p in (holder_pid, sentinel_pid) if isinstance(p, int) and p > 0}
            external_apps = [a for a in gpu_apps if a["pid"] not in ignored_pids]

            is_leased = lease_entry is not None
            is_held = bool(holder_entry and not is_leased and holder_pid is not None)
            is_pending_rehold = bool(pending_entry is not None and not is_held and not is_leased)
            gpu_util = max(0, _safe_int(gpu.get("utilization_gpu"), 0))
            is_idle = (
                not is_held
                and not is_leased
                and not is_pending_rehold
                and len(external_apps) == 0
                and gpu["memory_used_mib"] <= self.idle_mem_threshold_mib
                and gpu_util <= self.hold_max_util_pct
            )
            orphan_hold_pids: list[int] = []
            if (
                not is_held
                and not is_leased
                and not is_pending_rehold
                and not is_idle
                and external_apps
            ):
                orphan_hold_pids = self._detect_orphan_hold_pids(
                    idx,
                    external_apps,
                    gpu=gpu,
                    our_uid=our_uid,
                    protected_pids=managed_pids,
                )
            is_orphaned_hold = bool(orphan_hold_pids)
            is_holdable_low_vram = False
            if (
                not is_held
                and not is_leased
                and not is_pending_rehold
                and not is_idle
                and not is_orphaned_hold
            ):
                _can_hold_low, _is_sub1g = self._is_gpu_idle_for_hold(gpu, external_apps)
                is_holdable_low_vram = bool(_can_hold_low and _is_sub1g)
            is_holdable = bool(is_idle or is_holdable_low_vram)
            is_other_busy = (
                not is_held
                and not is_leased
                and not is_pending_rehold
                and not is_holdable
                and not is_orphaned_hold
            )

            if is_held:
                status = "held"
                held_count += 1
            elif is_leased:
                status = "leased"
                leased_count += 1
            elif is_pending_rehold:
                status = "pending_rehold"
                pending_rehold_count += 1
            elif is_orphaned_hold:
                status = "orphaned_hold"
                orphaned_hold_count += 1
            elif is_idle:
                status = "idle"
                idle_count += 1
            elif is_holdable_low_vram:
                status = "holdable_low_vram"
                holdable_low_vram_count += 1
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
                    "workload_class": lease_entry.get("workload_class") or "default",
                    "draining": bool(lease_entry.get("draining", False)),
                    "idle_lease_warning": lease_entry.get("idle_lease_warning"),
                    "numa_node": lease_entry.get("numa_node"),
                    "pci_bus_id": lease_entry.get("pci_bus_id") or "",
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
                    "is_orphaned_hold": is_orphaned_hold,
                    "orphan_hold_pids": orphan_hold_pids,
                    "is_idle": is_idle,
                    "is_holdable": is_holdable,
                    "is_holdable_low_vram": is_holdable_low_vram,
                    "is_other_busy": is_other_busy,
                    "external_app_count": len(external_apps),
                    "holder": holder_info,
                    "lease": lease_info,
                    "pending_rehold": pending_rehold_info,
                }
            )

        status_order = {
            "held": 0,
            "leased": 1,
            "pending_rehold": 2,
            "orphaned_hold": 3,
            "idle": 4,
            "holdable_low_vram": 5,
        }
        visible_gpus = sorted(
            [
                g
                for g in classified
                if g["is_held"]
                or g["is_leased"]
                or g["is_pending_rehold"]
                or g["is_orphaned_hold"]
                or g["is_idle"]
                or g["is_holdable_low_vram"]
            ],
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
            "hold_max_existing_mib": self.hold_max_existing_mib,
            "hold_max_util_pct": self.hold_max_util_pct,
            "allow_unheld_when_held": _allow_unheld_gpu_when_held(),
            "total_gpus": len(classified),
            "held_count": held_count,
            "leased_count": leased_count,
            "pending_rehold_count": pending_rehold_count,
            "orphaned_hold_count": orphaned_hold_count,
            "managed_count": managed_count,
            "idle_count": idle_count,
            "holdable_low_vram_count": holdable_low_vram_count,
            "hidden_busy_count": hidden_busy_count,
            "can_hold_more": True if self.max_hold_cards is None else managed_count < self.max_hold_cards,
            "visible_gpus": visible_gpus,
            "gpus": classified,
            "leases": list(leases_snapshot.values()),
            "pending_reholds": pending_public_list,
            "waiters": waiters_public,
            "waiter_count": len(waiters_public),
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
            reclaimed_orphan_pids: list[int] = []
            our_uid = self._get_our_uid()
            protected_pids = _ancestor_pids(os.getpid()) | self._get_managed_holder_pids_locked()
            orphan_pids = (
                self._detect_orphan_hold_pids(
                    idx,
                    gpu_apps,
                    gpu=target_gpu,
                    our_uid=our_uid,
                    protected_pids=protected_pids,
                )
                if gpu_apps
                else []
            )
            can_hold, is_sub1g_hold = (
                (False, False)
                if orphan_pids
                else self._is_gpu_idle_for_hold(target_gpu, gpu_apps)
            )
            if not can_hold:
                if not orphan_pids:
                    return {
                        "ok": False,
                        "error": (
                            f"GPU {idx} is not idle "
                            f"(used {target_gpu['memory_used_mib']} MiB, "
                            f"{target_gpu.get('utilization_gpu', 0)}% util, "
                            f"{len(gpu_apps)} active process(es))"
                        ),
                        "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                    }
                orphan_pid_set = set(orphan_pids)
                baseline_before_reclaim = self._capture_baseline_system_apps(
                    [a for a in gpu_apps if a.get("pid") not in orphan_pid_set]
                )
                reclaim_ok, reclaimed_orphan_pids, reclaim_err = self._reclaim_orphan_hold_pids(
                    idx,
                    orphan_pids,
                    our_uid=our_uid,
                    protected_pids=protected_pids,
                )
                if not reclaim_ok:
                    return {
                        "ok": False,
                        "error": reclaim_err,
                        "reclaimed_orphan_pids": reclaimed_orphan_pids,
                        "state": self.get_state(force=True),
                    }
                # Wait briefly for the CUDA driver to release the reclaimed orphan's VRAM.
                reclaim_deadline = time.monotonic() + max(0.2, self.drain_timeout_sec)
                while True:
                    ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
                    if not ok:
                        return {
                            "ok": False,
                            "error": err or "nvidia-smi unavailable after orphan reclaim",
                            "reclaimed_orphan_pids": reclaimed_orphan_pids,
                            "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                        }
                    target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
                    if target_gpu is None:
                        return {
                            "ok": False,
                            "error": f"GPU {idx} not found after orphan reclaim",
                            "reclaimed_orphan_pids": reclaimed_orphan_pids,
                            "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                        }
                    gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == target_gpu["uuid"]]
                    remaining_orphans = (
                        self._detect_orphan_hold_pids(
                            idx,
                            gpu_apps,
                            gpu=target_gpu,
                            our_uid=our_uid,
                            protected_pids=protected_pids,
                        )
                        if gpu_apps
                        else []
                    )
                    can_hold_after, is_sub1g_after = (
                        (False, False)
                        if remaining_orphans
                        else self._is_gpu_idle_for_hold(target_gpu, gpu_apps)
                    )
                    if can_hold_after:
                        is_sub1g_hold = is_sub1g_after
                        break
                    non_orphan_apps = [a for a in gpu_apps if a.get("pid") not in orphan_pid_set]
                    non_orphan_non_baseline = self._filter_non_baseline_apps(
                        non_orphan_apps, baseline_before_reclaim
                    )
                    if non_orphan_non_baseline and not remaining_orphans:
                        return {
                            "ok": False,
                            "error": (
                                f"GPU {idx} is not idle after reclaiming orphan hold-worker "
                                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                            ),
                            "reclaimed_orphan_pids": reclaimed_orphan_pids,
                            "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                        }
                    remaining = reclaim_deadline - time.monotonic()
                    if remaining <= 0:
                        return {
                            "ok": False,
                            "error": (
                                f"GPU {idx} did not return to idle after reclaiming orphan hold-worker "
                                f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                            ),
                            "reclaimed_orphan_pids": reclaimed_orphan_pids,
                            "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                        }
                    time.sleep(min(self.drain_poll_sec, remaining))

            requested = int(hold_mib) if hold_mib is not None else self.default_hold_mib
            alloc_mib = self._compute_safe_hold_mib(target_gpu, requested)
            if alloc_mib <= 0:
                err_low: dict[str, Any] = {
                    "ok": False,
                    "error": (
                        f"Insufficient free VRAM on GPU {idx} to hold safely "
                        f"(free {target_gpu.get('memory_free_mib', 0)} MiB, "
                        f"used {target_gpu.get('memory_used_mib', 0)} MiB, "
                        f"total {target_gpu.get('memory_total_mib', 0)} MiB)"
                    ),
                    "state": self._build_state_from_raw(ok, raw_gpus, raw_apps, err),
                }
                if reclaimed_orphan_pids:
                    err_low["reclaimed_orphan_pids"] = reclaimed_orphan_pids
                return err_low

            baseline_system_apps = (
                self._capture_baseline_system_apps(gpu_apps) if is_sub1g_hold else []
            )

            try:
                pid, actual_mib = self._spawn_or_promote_holder(idx, alloc_mib)
            except Exception as exc:
                err_res: dict[str, Any] = {
                    "ok": False,
                    "error": str(exc),
                    "state": self.get_state(force=True),
                }
                if reclaimed_orphan_pids:
                    err_res["reclaimed_orphan_pids"] = reclaimed_orphan_pids
                return err_res

            self._pending_reholds.pop(str(idx), None)
            self._holders[str(idx)] = {
                "gpu_index": idx,
                "pid": pid,
                "uuid": target_gpu["uuid"],
                "pci_bus_id": normalize_pci_bus_id(target_gpu.get("pci_bus_id") or ""),
                "numa_node": _parse_numa_node_value(target_gpu.get("numa_node")),
                "mib": actual_mib,
                "started_at": _utc_now_iso(),
                "baseline_system_apps": baseline_system_apps,
            }
            self._save_registry()
            self.invalidate_cache()
            state = self.get_state(force=True)
            self._notify_availability_locked()

        if on_change:
            on_change()
        ok_res: dict[str, Any] = {
            "ok": True,
            "gpu_index": idx,
            "pid": pid,
            "mib": actual_mib,
            "sub1g_system_vram": bool(is_sub1g_hold),
            "state": state,
        }
        if reclaimed_orphan_pids:
            ok_res["reclaimed_orphan_pids"] = reclaimed_orphan_pids
        return ok_res

    def release_gpu(
        self,
        gpu_index: int,
        force: bool = False,
        kill_processes: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        idx = int(gpu_index)
        cancelled_pending = False
        draining_result: dict[str, Any] | None = None
        kill_uuid = ""
        kill_owner_pids: list[int] = []
        exclude_pids: set[int] = set()
        had_managed_entry = False
        pid: int | None = None
        effective_force = bool(force or kill_processes)

        with self._lock:
            self._prune_dead_holders_locked()
            lid_lease, lease = self._find_lease_by_gpu_locked(idx)
            if lease is not None and lid_lease is not None and not effective_force:
                # Graceful drain: keep the lease active for NUMA/UI tracking until the
                # running job exits, but stop any re-hold or sentinel VRAM placeholder.
                lease["rehold_on_release"] = False
                lease["draining"] = True
                sentinel_pid = lease.get("handoff_sentinel_pid")
                if isinstance(sentinel_pid, int) and sentinel_pid > 1:
                    self._terminate_holder(sentinel_pid)
                    lease["handoff_sentinel_pid"] = None
                    lease["handoff_sentinel_mib"] = 0
                self._terminate_standby_holder_locked(idx)
                stale_entry = self._holders.pop(str(idx), None)
                if stale_entry is not None:
                    stale_pid = stale_entry.get("pid")
                    if isinstance(stale_pid, int) and stale_pid > 0:
                        self._terminate_holder(stale_pid)
                self._save_registry()
                self.invalidate_cache()
                state = self.get_state(force=True)
                self._notify_availability_locked()
                draining_result = {
                    "ok": True,
                    "gpu_index": idx,
                    "draining": True,
                    "lease_id": lid_lease,
                    "killed_pids": [],
                    "state": state,
                }
            else:
                entry = self._holders.pop(str(idx), None)
                if entry is not None:
                    had_managed_entry = True
                    kill_uuid = str(entry.get("uuid") or "")
                    pid = entry.get("pid")
                    if isinstance(pid, int) and pid > 0:
                        self._terminate_holder(pid)
                if lease is not None and lid_lease is not None:
                    had_managed_entry = True
                    kill_uuid = kill_uuid or str(lease.get("uuid") or "")
                    owner_pid = lease.get("owner_pid")
                    if isinstance(owner_pid, int) and owner_pid > 1:
                        kill_owner_pids.append(owner_pid)
                    self._leases.pop(lid_lease, None)
                    sentinel_pid = lease.get("handoff_sentinel_pid")
                    if isinstance(sentinel_pid, int) and sentinel_pid > 0:
                        self._terminate_holder(sentinel_pid)
                pending_entry = self._pending_reholds.pop(str(idx), None)
                if pending_entry is not None:
                    had_managed_entry = True
                    cancelled_pending = True
                    kill_uuid = kill_uuid or str(pending_entry.get("uuid") or "")
                    p_owner = pending_entry.get("owner_pid")
                    if isinstance(p_owner, int) and p_owner > 1:
                        kill_owner_pids.append(p_owner)

                if had_managed_entry:
                    self._terminate_standby_holder_locked(idx)
                    if not self._leases and not self._pending_reholds:
                        self._watchdog_wake.set()
                    self._save_registry()
                    self.invalidate_cache()
                elif not kill_processes:
                    return {
                        "ok": False,
                        "error": f"GPU {idx} is not held",
                        "state": self.get_state(force=True),
                    }
                exclude_pids = self._get_managed_holder_pids_locked()

        if draining_result is not None:
            if on_change:
                on_change()
            return draining_result

        killed_pids: list[int] = []
        if kill_processes:
            killed_pids = self._kill_owned_gpu_processes(
                gpu_index=idx,
                gpu_uuid=kill_uuid,
                owner_pids=kill_owner_pids,
                exclude_pids=exclude_pids,
            )
            if not had_managed_entry and not killed_pids:
                return {
                    "ok": False,
                    "error": f"GPU {idx} is not held",
                    "killed_pids": [],
                    "state": self.get_state(force=True),
                }

        with self._lock:
            self.invalidate_cache()
            state = self.get_state(force=True)
            self._notify_availability_locked()

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "released_pid": pid,
            "killed_pids": killed_pids,
            "cancelled_pending_rehold": cancelled_pending,
            "draining": False,
            "state": state,
        }

    def release_all(
        self,
        *,
        include_leases: bool = False,
        kill_processes: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        kill_targets: list[tuple[int, str, list[int]]] = []
        exclude_pids: set[int] = set()
        with self._lock:
            self._prune_dead_holders_locked()
            keys_to_release = list(self._holders.keys())
            released: list[int] = []
            pids: list[int] = []
            for k in keys_to_release:
                entry = self._holders.pop(k, None)
                if entry is None:
                    continue
                gidx = int(entry.get("gpu_index", _safe_int(k, 0)))
                released.append(gidx)
                kill_targets.append((gidx, str(entry.get("uuid") or ""), []))
                pid = entry.get("pid")
                if isinstance(pid, int) and pid > 0:
                    pids.append(pid)

            if self._pending_reholds:
                for p in self._pending_reholds.values():
                    gidx = int(p["gpu_index"])
                    released.append(gidx)
                    p_owner = p.get("owner_pid")
                    kill_targets.append(
                        (
                            gidx,
                            str(p.get("uuid") or ""),
                            [p_owner] if isinstance(p_owner, int) and p_owner > 1 else [],
                        )
                    )
                self._pending_reholds.clear()
                if not self._leases:
                    self._watchdog_wake.set()

            if include_leases and self._leases:
                for lease in self._leases.values():
                    gidx = int(lease["gpu_index"])
                    released.append(gidx)
                    l_owner = lease.get("owner_pid")
                    kill_targets.append(
                        (
                            gidx,
                            str(lease.get("uuid") or ""),
                            [l_owner] if isinstance(l_owner, int) and l_owner > 1 else [],
                        )
                    )
                    sentinel_pid = lease.get("handoff_sentinel_pid")
                    if isinstance(sentinel_pid, int) and sentinel_pid > 0:
                        pids.append(sentinel_pid)
                self._leases.clear()
                self._watchdog_wake.set()
            self._terminate_all_standby_holders_locked()

            # Signal verified holders first, then reap/wait via guarded _terminate_holder
            for pid in pids:
                proc = self._procs.get(pid)
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                elif self._is_holder_alive(pid):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            for pid in pids:
                self._terminate_holder(pid)

            self._save_registry()
            self.invalidate_cache()
            exclude_pids = self._get_managed_holder_pids_locked()

        killed_pids: set[int] = set()
        if kill_processes and kill_targets:
            for gidx, guuid, gowners in kill_targets:
                killed_pids.update(
                    self._kill_owned_gpu_processes(
                        gpu_index=gidx,
                        gpu_uuid=guuid,
                        owner_pids=gowners,
                        exclude_pids=exclude_pids,
                    )
                )

        with self._lock:
            self.invalidate_cache()
            state = self.get_state(force=True)
            self._notify_availability_locked()

        if on_change:
            on_change()
        return {
            "ok": True,
            "released": sorted(set(released)),
            "killed_pids": sorted(killed_pids),
            "state": state,
        }

    @staticmethod
    def _is_waitable_failure(
        result: dict[str, Any],
        *,
        gpu_index: int | None = None,
        wait_for_hold: bool = False,
    ) -> bool:
        if result.get("ok"):
            return False
        reason = str(result.get("reason") or "")
        if reason in ("busy", "numa_busy"):
            return True
        if reason == "no_held_gpu":
            if wait_for_hold:
                return True
            if gpu_index is not None or bool(result.get("unheld_idle")) or bool(result.get("unheld")):
                return False
            return True
        return False

    def acquire_lease(
        self,
        *,
        lease_id: str | None = None,
        gpu_index: int | None = None,
        owner_pid: int | None = None,
        label: str = "",
        worktree: str = "",
        held_only: bool = True,
        claim_idle: bool = False,
        rehold_on_release: bool | None = None,
        numa_policy: str | None = None,
        workload_class: str = "default",
        wait_sec: float = 0.0,
        wait_for_hold: bool = False,
        waiter_id: str | None = None,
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

        if numa_policy is None or str(numa_policy).strip() == "":
            effective_policy = "any" if gpu_index is not None else "one-per-numa"
        else:
            effective_policy = str(numa_policy).strip()
        if effective_policy not in VALID_NUMA_POLICIES:
            return {
                "ok": False,
                "reason": "invalid_numa_policy",
                "error": (
                    f"Invalid numa_policy: {numa_policy!r}. "
                    f"Valid policies: {', '.join(VALID_NUMA_POLICIES)}"
                ),
                "state": self.get_state(force=True),
            }

        clean_workload = str(workload_class or "default").strip() or "default"
        if clean_workload not in VALID_WORKLOAD_CLASSES:
            return {
                "ok": False,
                "reason": "invalid_workload_class",
                "error": (
                    f"Invalid workload_class: {workload_class!r}. "
                    f"Valid classes: {', '.join(VALID_WORKLOAD_CLASSES)}"
                ),
                "state": self.get_state(force=True),
            }

        try:
            wait_sec_f = float(wait_sec) if wait_sec is not None else 0.0
        except (TypeError, ValueError):
            return {
                "ok": False,
                "reason": "invalid_wait_sec",
                "error": f"Invalid wait_sec: {wait_sec!r}",
                "state": self.get_state(force=True),
            }
        if wait_sec_f < 0:
            wait_sec_f = 0.0
        wait_sec_f = min(wait_sec_f, MAX_HTTP_ACQUIRE_WAIT_SEC)
        wait_enabled = wait_sec_f > 0.0
        wid = (waiter_id or "").strip() or f"waiter-{uuid.uuid4().hex[:8]}"

        did_change = False
        result: dict[str, Any] = {}
        with self._cond:
            self._prune_dead_waiters_locked(notify=False)
            call_deadline = time.monotonic() + wait_sec_f if wait_enabled else 0.0
            entry: dict[str, Any] | None = None
            waiter_registered = False
            need_attempt = True
            existing_history = self._waiter_enqueued_history.get(wid)
            my_initial_key = (
                (existing_history[0], existing_history[2]) if existing_history is not None else None
            )
            has_older_waiter = self._has_older_matching_waiter_locked(
                gpu_index=gpu_index,
                exclude_waiter_id=wid,
                my_key=my_initial_key,
            )
            if wait_enabled and has_older_waiter is not None:
                # Preserve strict FIFO with existing waiters/reservations: enqueue while
                # keeping original history key if re-polling, and let earlier waiters go first.
                entry = self._register_waiter_locked(
                    wid,
                    gpu_index=gpu_index,
                    owner_pid=owner_pid_int,
                    label=clean_label,
                    worktree=clean_worktree,
                    workload_class=clean_workload,
                    numa_policy=effective_policy,
                    last_attempt_gen=self._availability_gen - 1,
                    timeout_sec=wait_sec_f,
                    waiting_reason="busy",
                )
                waiter_registered = True
                need_attempt = False
                self._cond.notify_all()

            while True:
                if need_attempt:
                    cur_gen = self._availability_gen
                    if entry is not None:
                        entry["last_attempt_gen"] = cur_gen
                    caller_key = (
                        self._waiter_queue_key(entry)
                        if entry is not None
                        else my_initial_key
                    )
                    result = self._acquire_lease_locked(
                        lid=lid,
                        gpu_index=gpu_index,
                        owner_pid_int=owner_pid_int,
                        clean_label=clean_label,
                        clean_worktree=clean_worktree,
                        held_only=held_only,
                        claim_idle=claim_idle,
                        rehold_on_release=rehold_on_release,
                        numa_policy=effective_policy,
                        workload_class=clean_workload,
                        caller_waiter_id=wid,
                        caller_queue_key=caller_key,
                    )
                    if result.get("ok"):
                        if waiter_registered:
                            self._remove_waiter_locked(wid, keep_history=False)
                        else:
                            self._waiter_reservations.pop(wid, None)
                            self._waiter_enqueued_history.pop(wid, None)
                        self._notify_availability_locked()
                        did_change = True
                        break
                    if not wait_enabled:
                        break
                    if not self._is_waitable_failure(
                        result,
                        gpu_index=gpu_index,
                        wait_for_hold=bool(wait_for_hold),
                    ):
                        if waiter_registered:
                            self._remove_waiter_locked(wid, keep_history=False)
                            self._notify_availability_locked()
                        else:
                            had_res = self._waiter_reservations.pop(wid, None) is not None
                            self._waiter_enqueued_history.pop(wid, None)
                            if had_res:
                                self._notify_availability_locked()
                        break
                    wait_reason = str(result.get("reason") or "").strip()
                    wait_detail = str(result.get("error") or "").strip()[:180]
                    if not waiter_registered:
                        waiter_registered = True
                        entry = self._register_waiter_locked(
                            wid,
                            gpu_index=gpu_index,
                            owner_pid=owner_pid_int,
                            label=clean_label,
                            worktree=clean_worktree,
                            workload_class=clean_workload,
                            numa_policy=effective_policy,
                            last_attempt_gen=cur_gen,
                            timeout_sec=wait_sec_f,
                            waiting_reason=wait_reason,
                            waiting_detail=wait_detail,
                        )
                    else:
                        assert entry is not None
                        entry["last_attempt_gen"] = cur_gen
                        entry["waiting_reason"] = wait_reason
                        entry["waiting_detail"] = wait_detail
                    # Let the next un-attempted waiter for this availability generation try.
                    self._cond.notify_all()

                assert entry is not None
                timed_out = False
                cancelled = False
                while True:
                    now_mono = time.monotonic()
                    self._prune_dead_waiters_locked(now_mono=now_mono, notify=True)
                    if self._waiters.get(wid) is not entry:
                        cancelled = True
                        break
                    now_gen = self._availability_gen
                    if now_gen != int(entry.get("last_attempt_gen", -1)) and self._is_waiter_next_locked(
                        wid, now_gen
                    ):
                        entry["last_attempt_gen"] = now_gen
                        need_attempt = True
                        break
                    remaining = call_deadline - now_mono
                    if remaining <= 0:
                        timed_out = True
                        break
                    wait_slice = remaining
                    res_delay = self._next_reservation_expiry_delay_locked(now_mono=now_mono)
                    if res_delay is not None:
                        wait_slice = min(wait_slice, max(0.01, res_delay))
                    self._cond.wait(timeout=wait_slice)
                if cancelled:
                    result = {
                        "ok": False,
                        "reason": "cancelled",
                        "error": f"Waiter {wid!r} was cancelled or removed",
                        "waiter_id": wid,
                        "state": self.get_state(force=True),
                    }
                    break
                if timed_out:
                    now_mono = time.monotonic()
                    self._reserve_waiter_slot_locked(entry, now_mono=now_mono)
                    self._remove_waiter_locked(wid, keep_history=True)
                    self._cond.notify_all()
                    result = {
                        "ok": False,
                        "reason": "timeout",
                        "error": f"Timed out waiting for a local GPU lease after {wait_sec_f:.1f}s",
                        "waiter_id": wid,
                        "waited_sec": wait_sec_f,
                        "waiters": [
                            self._public_waiter(w, now_mono=now_mono)
                            for w in self._sorted_waiters_locked()
                        ],
                        "waiter_count": len(self._waiters),
                        "state": self.get_state(force=True),
                    }
                    break

        if did_change and on_change:
            on_change()
        return result

    def _acquire_lease_locked(
        self,
        *,
        lid: str,
        gpu_index: int | None,
        owner_pid_int: int | None,
        clean_label: str,
        clean_worktree: str,
        held_only: bool,
        claim_idle: bool,
        rehold_on_release: bool | None,
        numa_policy: str,
        workload_class: str,
        caller_waiter_id: str | None = None,
        caller_queue_key: tuple[float, int] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._prune_dead_holders_locked()
            self._prune_dead_waiters_locked(notify=False)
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

            # Active lease NUMA occupancy (including draining leases, which remain active
            # until their running workload exits).
            active_by_domain: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for lease in self._leases.values():
                lease_idx = int(lease.get("gpu_index", -1))
                nn = _parse_numa_node_value(lease.get("numa_node"))
                if nn is None:
                    g_lease = gpus_by_idx.get(lease_idx)
                    if g_lease is not None:
                        nn = _parse_numa_node_value(g_lease.get("numa_node"))
                domain = ("numa", nn) if nn is not None else ("gpu", lease_idx)
                active_by_domain.setdefault(domain, []).append(lease)

            def _gpu_domain(gpu: dict[str, Any]) -> tuple[str, int]:
                nn = _parse_numa_node_value(gpu.get("numa_node"))
                if nn is not None:
                    return ("numa", nn)
                return ("gpu", int(gpu["index"]))

            def _policy_eval(gpu: dict[str, Any]) -> tuple[bool, bool]:
                """Return (allowed, domain_is_free) for this GPU under numa_policy."""
                domain = _gpu_domain(gpu)
                active = active_by_domain.get(domain, [])
                if not active:
                    return True, True
                if numa_policy == "any":
                    return True, False
                if numa_policy == "one-per-numa":
                    return False, False
                # spread: sharing allowed only if no active lease on that NUMA is benchmark
                has_benchmark = any(
                    str(lease.get("workload_class") or "default") == "benchmark"
                    for lease in active
                )
                return (not has_benchmark), False

            chosen_idx: int | None = None
            was_held = False
            strict_held_set = set(self._strict_held_gpu_indices_locked())
            held_pool = self._managed_held_gpu_indices_locked()
            allow_unheld_when_held = _allow_unheld_gpu_when_held()
            # Keep held_pool in sync if mock/state reports held GPUs not yet tracked in _holders
            held_pool_set = set(held_pool)
            for gg in state_before["gpus"]:
                if gg.get("is_held") or gg.get("is_pending_rehold"):
                    gi = int(gg["index"])
                    held_pool_set.add(gi)
                    strict_held_set.add(gi)
            strict_held_pool = sorted(strict_held_set)
            held_pool = sorted(held_pool_set)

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
                    was_held = True
                elif g["is_idle"]:
                    if held_only:
                        if self._reholding_gpus.get(idx, 0) > 0:
                            return {
                                "ok": False,
                                "reason": "busy",
                                "error": f"GPU {idx} is re-holding after lease release",
                                "state": state_before,
                            }
                        return {
                            "ok": False,
                            "reason": "no_held_gpu",
                            "gpu_index": idx,
                            "unheld": True,
                            "unheld_idle": True,
                            "error": (
                                f"GPU {idx} is currently unheld idle (no active holder, lease, or pending_rehold). "
                                f"Refusing to wait indefinitely; hold GPU {idx} first, pass --wait-for-hold "
                                f"to wait for it to be held, or drop --gpu to wait for any held GPU."
                            ),
                            "state": state_before,
                        }
                    would_rehold = bool(claim_idle) and (
                        True if rehold_on_release is None else bool(rehold_on_release)
                    )
                    # Real held pool (holders / was_held leases / pending_reholds) always takes
                    # precedence over max_hold_cards so unheld requests return 403 unheld_gpu_denied.
                    if strict_held_pool and idx not in strict_held_set and not allow_unheld_when_held:
                        return {
                            "ok": False,
                            "reason": "unheld_gpu_denied",
                            "error": self._format_unheld_denied_error(strict_held_pool, idx),
                            "held_gpus": strict_held_pool,
                            "state": state_before,
                        }
                    if (
                        would_rehold
                        and self.max_hold_cards is not None
                        and self._active_managed_count_locked() >= self.max_hold_cards
                    ):
                        return {
                            "ok": False,
                            "reason": "max_hold_cards",
                            "error": f"At max hold limit ({self.max_hold_cards}); cannot acquire idle GPU {idx}",
                            "state": state_before,
                        }
                    if held_pool and idx not in held_pool_set and not allow_unheld_when_held:
                        return {
                            "ok": False,
                            "reason": "unheld_gpu_denied",
                            "error": self._format_unheld_denied_error(held_pool, idx),
                            "held_gpus": held_pool,
                            "state": state_before,
                        }
                    numa_conflict = self._find_unheld_numa_conflict_locked(idx, g, gpus_by_idx)
                    if numa_conflict is not None:
                        conflict_numa, conflict_gpu, conflict_role = numa_conflict
                        return {
                            "ok": False,
                            "reason": "numa_conflict",
                            "error": (
                                f"Refused unheld GPU {idx}: gpu {idx} shares NUMA {conflict_numa} "
                                f"with {conflict_role} gpu {conflict_gpu}"
                            ),
                            "numa_node": conflict_numa,
                            "conflict_gpu": conflict_gpu,
                            "state": state_before,
                        }
                    was_held = False
                else:
                    if held_only and g["status"] not in ("leased", "pending_rehold"):
                        return {
                            "ok": False,
                            "reason": "no_held_gpu",
                            "gpu_index": idx,
                            "unheld": True,
                            "unheld_idle": False,
                            "error": (
                                f"GPU {idx} is no longer held (status={g['status']}; "
                                f"no active holder, lease, or pending_rehold). "
                                f"Refusing to wait indefinitely; hold GPU {idx} first, pass --wait-for-hold "
                                f"to wait for it to be held, or drop --gpu to wait for any held GPU."
                            ),
                            "state": state_before,
                        }
                    return {
                        "ok": False,
                        "reason": "busy",
                        "error": f"GPU {idx} is not available for lease (status={g['status']})",
                        "state": state_before,
                    }
                allowed, _domain_free = _policy_eval(g)
                if not allowed:
                    return {
                        "ok": False,
                        "reason": "numa_busy",
                        "error": (
                            f"GPU {idx} is blocked by NUMA policy {numa_policy!r}: "
                            f"its NUMA domain already has an active lease"
                        ),
                        "state": state_before,
                    }
                older = self._find_older_waiter_for_gpu_locked(
                    idx,
                    exclude_waiter_id=caller_waiter_id,
                    my_key=caller_queue_key,
                )
                if older is not None:
                    older_wid = str(older.get("waiter_id") or "")
                    older_label = str(older.get("label") or "")
                    return {
                        "ok": False,
                        "reason": "busy",
                        "error": (
                            f"GPU {idx} is reserved for older queued waiter "
                            f"{older_wid!r} (label={older_label!r})"
                        ),
                        "reserved_for_waiter": older_wid,
                        "state": state_before,
                    }
                chosen_idx = idx
            else:
                held_gpus = [g for g in state_before["gpus"] if g["is_held"]]
                idle_blocked_by_held = bool(held_pool and not allow_unheld_when_held)
                idle_gpus = (
                    [g for g in state_before["gpus"] if g["is_idle"]]
                    if (not held_only and not idle_blocked_by_held)
                    else []
                )
                if numa_policy == "spread":
                    tiers: list[tuple[list[dict[str, Any]], bool | None]] = [
                        (held_gpus, True),
                        (held_gpus, False),
                        (idle_gpus, True),
                        (idle_gpus, False),
                    ]
                else:
                    tiers = [(held_gpus, None), (idle_gpus, None)]
                chosen_gpu: dict[str, Any] | None = None
                first_unheld_numa_conflict: tuple[int, int, int, str] | None = None
                first_reserved_waiter: tuple[int, str, str] | None = None
                for group, free_req in tiers:
                    for gg in group:
                        if not gg["is_held"]:
                            nc = self._find_unheld_numa_conflict_locked(
                                int(gg["index"]), gg, gpus_by_idx
                            )
                            if nc is not None:
                                if first_unheld_numa_conflict is None:
                                    first_unheld_numa_conflict = (int(gg["index"]), nc[0], nc[1], nc[2])
                                continue
                        allowed, free_domain = _policy_eval(gg)
                        if not allowed:
                            continue
                        if free_req is True and not free_domain:
                            continue
                        if free_req is False and free_domain:
                            continue
                        older = self._find_older_waiter_for_gpu_locked(
                            int(gg["index"]),
                            exclude_waiter_id=caller_waiter_id,
                            my_key=caller_queue_key,
                        )
                        if older is not None:
                            if first_reserved_waiter is None:
                                first_reserved_waiter = (
                                    int(gg["index"]),
                                    str(older.get("waiter_id") or ""),
                                    str(older.get("label") or ""),
                                )
                            continue
                        chosen_gpu = gg
                        break
                    if chosen_gpu is not None:
                        break

                if chosen_gpu is not None:
                    chosen_idx = int(chosen_gpu["index"])
                    was_held = bool(chosen_gpu["is_held"])
                else:
                    if not held_only and idle_blocked_by_held:
                        if strict_held_pool:
                            return {
                                "ok": False,
                                "reason": "unheld_gpu_denied",
                                "error": self._format_unheld_denied_error(strict_held_pool, None),
                                "held_gpus": strict_held_pool,
                                "state": state_before,
                            }
                        would_rehold = bool(claim_idle) and (
                            True if rehold_on_release is None else bool(rehold_on_release)
                        )
                        if (
                            would_rehold
                            and self.max_hold_cards is not None
                            and self._active_managed_count_locked() >= self.max_hold_cards
                        ):
                            return {
                                "ok": False,
                                "reason": "max_hold_cards",
                                "error": f"At max hold limit ({self.max_hold_cards}); cannot acquire an idle GPU",
                                "state": state_before,
                            }
                        return {
                            "ok": False,
                            "reason": "unheld_gpu_denied",
                            "error": self._format_unheld_denied_error(held_pool, None),
                            "held_gpus": held_pool,
                            "state": state_before,
                        }
                    if first_unheld_numa_conflict is not None and not held_gpus:
                        c_idx, c_numa, c_other, c_role = first_unheld_numa_conflict
                        return {
                            "ok": False,
                            "reason": "numa_conflict",
                            "error": (
                                f"Refused unheld GPU {c_idx}: gpu {c_idx} shares NUMA {c_numa} "
                                f"with {c_role} gpu {c_other}"
                            ),
                            "numa_node": c_numa,
                            "conflict_gpu": c_other,
                            "state": state_before,
                        }
                    if first_reserved_waiter is not None:
                        r_idx, r_wid, r_label = first_reserved_waiter
                        return {
                            "ok": False,
                            "reason": "busy",
                            "error": (
                                f"GPU {r_idx} is reserved for older queued waiter "
                                f"{r_wid!r} (label={r_label!r})"
                            ),
                            "reserved_for_waiter": r_wid,
                            "state": state_before,
                        }
                    if (held_gpus or idle_gpus) and numa_policy != "any":
                        return {
                            "ok": False,
                            "reason": "numa_busy",
                            "error": (
                                f"No local GPU satisfies NUMA policy {numa_policy!r} "
                                f"(active NUMA/benchmark occupancy)"
                            ),
                            "state": state_before,
                        }
                    if held_only:
                        has_leased_held = any(bool(l.get("was_held")) for l in self._leases.values())
                        has_pending_rehold = bool(self._pending_reholds) or bool(self._reholding_gpus)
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

            # Invariant: only re-hold GPUs that were previously self-held, unless
            # the caller explicitly opts into claiming an idle GPU via claim_idle=True.
            can_rehold = bool(was_held) or (bool(claim_idle) and not bool(held_only))
            effective_rehold = (
                can_rehold
                if rehold_on_release is None
                else (bool(rehold_on_release) and can_rehold)
            )
            if (
                not was_held
                and effective_rehold
                and self.max_hold_cards is not None
                and self._active_managed_count_locked() >= self.max_hold_cards
            ):
                return {
                    "ok": False,
                    "reason": "max_hold_cards",
                    "error": f"At max hold limit ({self.max_hold_cards}); cannot acquire idle GPU {chosen_idx}",
                    "state": state_before,
                }

            assert chosen_idx is not None
            chosen_gpu = gpus_by_idx[chosen_idx]
            prev_entry = self._holders.get(str(chosen_idx))
            hold_mib = self.default_hold_mib if (not was_held and effective_rehold) else 0
            started_at = _utc_now_iso()
            handoff_sentinel_pid: int | None = None
            handoff_sentinel_mib = 0
            baseline_system_apps: list[dict[str, Any]] = []
            if was_held and prev_entry is not None:
                hold_mib = max(64, _safe_int(prev_entry.get("mib"), 0) or self.default_hold_mib)
                started_at = str(prev_entry.get("started_at") or started_at)
                baseline_system_apps = _normalize_baseline_system_apps(
                    prev_entry.get("baseline_system_apps")
                )
                prev_pid = prev_entry.get("pid")
                if isinstance(prev_pid, int) and prev_pid > 0:
                    shrunk = False
                    if (
                        self.handoff_sentinel_mib > 0
                        and self._is_holder_controllable(prev_pid)
                    ):
                        sentinel_target = max(64, min(self.handoff_sentinel_mib, hold_mib))
                        ok_sh, actual_sh, sh_err = self._send_holder_command(
                            prev_pid, f"SHRINK {sentinel_target}"
                        )
                        if ok_sh and actual_sh > 0 and self._is_holder_alive(prev_pid):
                            handoff_sentinel_pid = prev_pid
                            handoff_sentinel_mib = actual_sh
                            shrunk = True
                        else:
                            sys.stderr.write(
                                f"[local-gpu] acquire_lease({lid}): sentinel SHRINK failed for GPU {chosen_idx} "
                                f"({sh_err}); falling back to holder terminate\n"
                            )
                    if not shrunk:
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
            chosen_numa = _parse_numa_node_value(chosen_gpu.get("numa_node"))
            chosen_pci = normalize_pci_bus_id(chosen_gpu.get("pci_bus_id") or "")
            self._leases[lid] = {
                "lease_id": lid,
                "gpu_index": chosen_idx,
                "uuid": chosen_gpu["uuid"],
                "was_held": was_held,
                "claim_idle": bool(claim_idle and not was_held and effective_rehold),
                "hold_mib": hold_mib,
                "rehold_on_release": effective_rehold,
                "owner_pid": owner_pid_int,
                "handoff_sentinel_pid": handoff_sentinel_pid,
                "handoff_sentinel_mib": handoff_sentinel_mib,
                "label": clean_label,
                "worktree": clean_worktree,
                "acquired_at": acquired_at,
                "started_at": started_at,
                "workload_class": workload_class,
                "numa_policy": numa_policy,
                "pci_bus_id": chosen_pci,
                "numa_node": chosen_numa,
                "draining": False,
                "baseline_system_apps": baseline_system_apps,
            }
            if effective_rehold and handoff_sentinel_pid is None:
                self._ensure_standby_holder_locked(chosen_idx)
            self._save_registry()
            self.invalidate_cache()
            self._ensure_watchdog_locked()
            state = self.get_state(force=True)

        return {
            "ok": True,
            "gpu_index": chosen_idx,
            "lease_id": lid,
            "was_held": was_held,
            "claim_idle": bool(claim_idle and not was_held and effective_rehold),
            "yielded_holder": was_held,
            "handoff_sentinel_pid": handoff_sentinel_pid,
            "handoff_sentinel_mib": handoff_sentinel_mib,
            "hold_mib": hold_mib,
            "rehold_on_release": effective_rehold,
            "owner_pid": owner_pid_int,
            "label": clean_label,
            "worktree": clean_worktree,
            "acquired_at": acquired_at,
            "workload_class": workload_class,
            "numa_policy": numa_policy,
            "pci_bus_id": chosen_pci,
            "numa_node": chosen_numa,
            "state": state,
        }

    def release_lease(
        self,
        lease_id: str,
        *,
        auto_reaped: bool = False,
        kill_processes: bool = False,
        kill_escaped_gpu_apps: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        lid = (lease_id or "").strip()
        if not lid:
            return {"ok": False, "error": "Missing lease_id", "state": self.get_state(force=True)}

        with self._lock:
            pruned_dead_holder = self._prune_dead_holders_locked(notify=False)
            entry = self._leases.get(lid)
            if entry is None:
                if pruned_dead_holder:
                    self._notify_availability_locked()
                return {
                    "ok": False,
                    "error": f"Lease {lid!r} not found",
                    "state": self.get_state(force=True),
                }

            idx = int(entry["gpu_index"])
            gpu_uuid = str(entry.get("uuid") or "")
            was_held = bool(entry.get("was_held", False))
            claim_idle = bool(entry.get("claim_idle", False))
            rehold = bool(entry.get("rehold_on_release", False)) and (was_held or claim_idle)
            hold_mib = max(64, _safe_int(entry.get("hold_mib"), 0) or self.default_hold_mib)
            label = str(entry.get("label") or "")
            owner_pid_raw = entry.get("owner_pid")
            owner_pid = (
                int(owner_pid_raw)
                if isinstance(owner_pid_raw, int) and owner_pid_raw > 1
                else None
            )
            sentinel_pid_raw = entry.get("handoff_sentinel_pid")
            sentinel_pid = (
                int(sentinel_pid_raw)
                if isinstance(sentinel_pid_raw, int) and sentinel_pid_raw > 1
                else None
            )
            baseline_system_apps = _normalize_baseline_system_apps(
                entry.get("baseline_system_apps")
            )
            self._leases.pop(lid, None)
            if rehold:
                self._reholding_gpus[idx] = self._reholding_gpus.get(idx, 0) + 1
            self._save_registry()
            self.invalidate_cache()
            if not self._leases and not self._pending_reholds:
                self._watchdog_wake.set()
            exclude_pids = self._get_managed_holder_pids_locked()
            if sentinel_pid is not None:
                exclude_pids.add(sentinel_pid)
            for b_app in baseline_system_apps:
                b_pid = b_app.get("pid")
                if isinstance(b_pid, int) and b_pid > 1:
                    exclude_pids.add(b_pid)

        killed_pids: list[int] = []
        reheld = False
        pending_rehold = False
        rehold_error = ""
        try:
            if kill_processes and not auto_reaped:
                killed_pids = self._kill_owned_gpu_processes(
                    gpu_index=idx,
                    gpu_uuid=gpu_uuid,
                    owner_pids=[owner_pid] if owner_pid is not None else [],
                    exclude_pids=exclude_pids,
                )
            elif kill_escaped_gpu_apps or auto_reaped:
                # Sweep same-UID compute apps still lingering on this exclusive leased GPU
                # (e.g. compute-sanitizer / TreeLauncherSubreaper children that escaped child PGID)
                # without signaling owner_pid itself or any managed holder/baseline daemon.
                esc_exclude = set(exclude_pids)
                if owner_pid is not None and not auto_reaped:
                    esc_exclude.add(owner_pid)
                killed_pids = self._kill_owned_gpu_processes(
                    gpu_index=idx,
                    gpu_uuid=gpu_uuid,
                    owner_pids=[],
                    exclude_pids=esc_exclude,
                )

            # Zero-gap anti-intrusion fast path: if the leased job finished while our handoff
            # sentinel is still alive, NEVER kill our own sentinel due to NVML util lag, a
            # foreign intruder, or post-restart loss of stdin control — expand monotonically
            # when controllable, or retain the live sentinel as our active holder (0-MiB drop = 0ms).
            if sentinel_pid is not None:
                with self._lock:
                    if (
                        rehold
                        and self._is_holder_alive(sentinel_pid)
                        and str(idx) not in self._holders
                        and self._find_lease_by_gpu_locked(idx)[0] is None
                    ):
                        our_uid_s = self._get_our_uid()
                        ok_q, raw_gpus_q, raw_apps_q, _err_q = self._get_raw_smi(force=True)
                        target_q = next((g for g in raw_gpus_q if g["index"] == idx), None) if ok_q else None
                        uuid_q = (target_q.get("uuid") if target_q else "") or gpu_uuid
                        other_apps_q = (
                            [a for a in raw_apps_q if a["gpu_uuid"] == uuid_q and int(a.get("pid", 0)) != sentinel_pid]
                            if ok_q
                            else []
                        )
                        sentinel_used_mib = (
                            sum(
                                int(a.get("used_memory_mib", 0))
                                for a in raw_apps_q
                                if a["gpu_uuid"] == uuid_q and int(a.get("pid", 0)) == sentinel_pid
                            )
                            if ok_q
                            else 0
                        )
                        if sentinel_used_mib <= 0:
                            sentinel_used_mib = max(64, _safe_int(entry.get("handoff_sentinel_mib"), 0))
                        non_baseline_other_q = (
                            self._filter_non_baseline_apps(other_apps_q, baseline_system_apps)
                            if ok_q
                            else []
                        )
                        only_same_uid_draining_q = bool(non_baseline_other_q) and _gpu_apps_all_same_uid(
                            non_baseline_other_q, our_uid_s, pid_uid_fn=self._get_pid_uid
                        )
                        if only_same_uid_draining_q:
                            # Exclusively our own same-UID apps are still draining: drop sentinel so
                            # standard drain/pending_rehold can reclaim the full hold_mib cleanly.
                            self._terminate_holder(sentinel_pid)
                        else:
                            held_final_mib = sentinel_used_mib
                            if self._is_holder_controllable(sentinel_pid):
                                target_exp_mib = (
                                    self._compute_safe_rehold_mib(
                                        target_q, hold_mib, already_held_mib=sentinel_used_mib
                                    )
                                    if (ok_q and target_q is not None)
                                    else sentinel_used_mib
                                )
                                if target_exp_mib > sentinel_used_mib:
                                    ok_exp, actual_exp, exp_err = self._send_holder_command(
                                        sentinel_pid, f"EXPAND {target_exp_mib}"
                                    )
                                    if ok_exp and actual_exp > 0 and self._is_holder_alive(sentinel_pid):
                                        held_final_mib = actual_exp
                                    else:
                                        sys.stderr.write(
                                            f"[local-gpu] release_lease({lid}): sentinel EXPAND to {target_exp_mib} MiB "
                                            f"failed for GPU {idx} ({exp_err}); retaining live sentinel if alive\n"
                                        )
                            if self._is_holder_alive(sentinel_pid):
                                self._pending_reholds.pop(str(idx), None)
                                self._holders[str(idx)] = {
                                    "gpu_index": idx,
                                    "pid": sentinel_pid,
                                    "uuid": uuid_q,
                                    "pci_bus_id": normalize_pci_bus_id(
                                        (target_q.get("pci_bus_id") if target_q else "")
                                        or entry.get("pci_bus_id")
                                        or ""
                                    ),
                                    "numa_node": (
                                        _parse_numa_node_value(target_q.get("numa_node"))
                                        if (target_q and target_q.get("numa_node") is not None)
                                        else _parse_numa_node_value(entry.get("numa_node"))
                                    ),
                                    "mib": held_final_mib,
                                    "started_at": _utc_now_iso(),
                                    "baseline_system_apps": list(baseline_system_apps),
                                }
                                self._terminate_standby_holder_locked(idx)
                                self._save_registry()
                                self.invalidate_cache()
                                reheld = True
                            else:
                                self._terminate_holder(sentinel_pid)
                    else:
                        self._terminate_holder(sentinel_pid)

            if not rehold:
                with self._lock:
                    self._terminate_standby_holder_locked(idx)

            def _queue_pending_rehold_locked(uuid_val: str, reason_val: str, detail_msg: str) -> None:
                nonlocal pending_rehold
                now_epoch = time.time()
                now_mono = time.monotonic()
                deadline_epoch = now_epoch + self.rehold_wait_timeout_sec
                self._pending_reholds[str(idx)] = {
                    "gpu_index": idx,
                    "uuid": uuid_val,
                    "hold_mib": hold_mib,
                    "lease_id": lid,
                    "owner_pid": owner_pid,
                    "label": label,
                    "created_at": _utc_now_iso(),
                    "deadline_at": datetime.fromtimestamp(
                        deadline_epoch, tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "deadline_epoch": deadline_epoch,
                    "deadline_monotonic": now_mono + self.rehold_wait_timeout_sec,
                    "reason": reason_val,
                    "baseline_system_apps": baseline_system_apps,
                    "pci_bus_id": normalize_pci_bus_id(entry.get("pci_bus_id") or ""),
                    "numa_node": _parse_numa_node_value(entry.get("numa_node")),
                }
                self._save_registry()
                self.invalidate_cache()
                self._ensure_watchdog_locked()
                pending_rehold = True
                sys.stderr.write(
                    f"[local-gpu] release_lease({lid}): GPU {idx} {detail_msg}; "
                    f"queued pending_rehold (reason={reason_val}, timeout={self.rehold_wait_timeout_sec:.0f}s)\n"
                )

            if rehold and not reheld:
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
                            self._terminate_standby_holder_locked(idx)
                            break

                        ok, raw_gpus, raw_apps, err = self._get_raw_smi(force=True)
                        if not ok:
                            rehold_error = err or "nvidia-smi unavailable"
                            if (
                                self._enable_watchdog
                                and not self._watchdog_stop.is_set()
                                and self.rehold_wait_timeout_sec > 0
                            ):
                                _queue_pending_rehold_locked(
                                    gpu_uuid,
                                    "smi_unavailable",
                                    f"transient GPU query failure ({rehold_error})",
                                )
                            else:
                                sys.stderr.write(
                                    f"[local-gpu] release_lease({lid}): cannot verify GPU {idx} ({rehold_error}); skipping re-hold\n"
                                )
                            break

                        target_gpu = next((g for g in raw_gpus if g["index"] == idx), None)
                        if target_gpu is None:
                            rehold_error = f"GPU {idx} not found"
                            self._terminate_standby_holder_locked(idx)
                            sys.stderr.write(
                                f"[local-gpu] release_lease({lid}): GPU {idx} missing; skipping re-hold\n"
                            )
                            break

                        uuid_key = target_gpu.get("uuid") or gpu_uuid
                        gpu_apps = [a for a in raw_apps if a["gpu_uuid"] == uuid_key]
                        uid_check_apps = self._filter_non_baseline_apps(
                            gpu_apps, baseline_system_apps
                        )
                        used_mib = max(0, _safe_int(target_gpu.get("memory_used_mib"), 0))
                        alloc_mib = self._compute_safe_hold_mib(target_gpu, hold_mib)
                        all_same_uid = _gpu_apps_all_same_uid(
                            uid_check_apps, our_uid, pid_uid_fn=self._get_pid_uid
                        )

                        # 1. Clean exit (no non-baseline apps): re-hold IMMEDIATELY without waiting
                        #    for NVML's 1-second rolling utilization_gpu counter to decay!
                        if len(uid_check_apps) == 0 and (
                            used_mib <= self.idle_mem_threshold_mib
                            or (self.hold_max_existing_mib > 0 and used_mib < self.hold_max_existing_mib)
                            or alloc_mib >= hold_mib
                        ):
                            if alloc_mib <= 0:
                                self._terminate_standby_holder_locked(idx)
                                rehold_error = (
                                    f"Insufficient free VRAM on GPU {idx} to re-hold safely "
                                    f"(free {target_gpu.get('memory_free_mib', 0)} MiB)"
                                )
                                sys.stderr.write(
                                    f"[local-gpu] release_lease({lid}): {rehold_error}; skipping re-hold\n"
                                )
                                break
                            rehold_ok, _actual_mib, err_msg = self._rehold_gpu_locked(
                                idx,
                                target_gpu,
                                uuid_key,
                                hold_mib,
                                baseline_system_apps,
                                fallback_pci_bus_id=str(entry.get("pci_bus_id") or ""),
                                fallback_numa_node=entry.get("numa_node"),
                            )
                            if rehold_ok:
                                reheld = True
                            else:
                                rehold_error = err_msg
                                sys.stderr.write(
                                    f"[local-gpu] release_lease({lid}): re-hold GPU {idx} failed: {rehold_error}\n"
                                )
                            break

                        # 2. Anti-intrusion: foreign / unknown-UID intruder on OUR held GPU ->
                        #    NEVER surrender! Immediately reclaim available safe free VRAM (>= 64 MiB),
                        #    or queue pending_rehold(intruder_occupied) if card is temporarily full.
                        if len(uid_check_apps) > 0 and not all_same_uid:
                            if alloc_mib > 0:
                                rehold_ok, actual_mib, err_msg = self._rehold_gpu_locked(
                                    idx,
                                    target_gpu,
                                    uuid_key,
                                    hold_mib,
                                    baseline_system_apps,
                                    fallback_pci_bus_id=str(entry.get("pci_bus_id") or ""),
                                    fallback_numa_node=entry.get("numa_node"),
                                )
                                if rehold_ok:
                                    reheld = True
                                    sys.stderr.write(
                                        f"[local-gpu] release_lease({lid}): intruder detected on held GPU {idx} "
                                        f"(used {used_mib} MiB, {len(uid_check_apps)} non-baseline app(s)); "
                                        f"immediately re-held {actual_mib} MiB\n"
                                    )
                                    break
                                rehold_error = err_msg
                            if (
                                self._enable_watchdog
                                and not self._watchdog_stop.is_set()
                                and self.rehold_wait_timeout_sec > 0
                            ):
                                _queue_pending_rehold_locked(
                                    uuid_key,
                                    "intruder_occupied",
                                    f"occupied by intruder with insufficient free VRAM "
                                    f"(used {used_mib} MiB, free {target_gpu.get('memory_free_mib', 0)} MiB)",
                                )
                            else:
                                self._terminate_standby_holder_locked(idx)
                                if not rehold_error:
                                    rehold_error = (
                                        f"Insufficient free VRAM on GPU {idx} to re-hold safely "
                                        f"(used {used_mib} MiB, free {target_gpu.get('memory_free_mib', 0)} MiB)"
                                    )
                                sys.stderr.write(
                                    f"[local-gpu] release_lease({lid}): {rehold_error}; skipping re-hold\n"
                                )
                            break

                        remaining = inline_deadline - time.monotonic()

                        # 3. Same-UID apps or residual memory still draining -> wait briefly, then
                        #    elastic-reclaim (if 0 apps and safe free VRAM > 0) or queue pending_rehold.
                        should_finalize = (
                            (auto_reaped and all_same_uid)
                            or remaining <= 0
                            or self._watchdog_stop.is_set()
                        )
                        if should_finalize:
                            if len(uid_check_apps) == 0 and alloc_mib > 0:
                                rehold_ok, actual_mib, err_msg = self._rehold_gpu_locked(
                                    idx,
                                    target_gpu,
                                    uuid_key,
                                    hold_mib,
                                    baseline_system_apps,
                                    fallback_pci_bus_id=str(entry.get("pci_bus_id") or ""),
                                    fallback_numa_node=entry.get("numa_node"),
                                )
                                if rehold_ok:
                                    reheld = True
                                    sys.stderr.write(
                                        f"[local-gpu] release_lease({lid}): GPU {idx} residual VRAM ({used_mib} MiB) "
                                        f"with 0 apps; immediately elastic re-held {actual_mib} MiB\n"
                                    )
                                    break
                                rehold_error = err_msg
                            if (
                                all_same_uid
                                and self._enable_watchdog
                                and not self._watchdog_stop.is_set()
                                and self.rehold_wait_timeout_sec > 0
                            ):
                                reason = "draining_same_uid" if len(uid_check_apps) > 0 else "draining_memory"
                                _queue_pending_rehold_locked(
                                    uuid_key,
                                    reason,
                                    f"still draining (used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} app(s))",
                                )
                            else:
                                self._terminate_standby_holder_locked(idx)
                                rehold_error = (
                                    f"GPU {idx} is not idle "
                                    f"(used {target_gpu['memory_used_mib']} MiB, {len(gpu_apps)} active process(es))"
                                )
                                sys.stderr.write(
                                    f"[local-gpu] release_lease({lid}): {rehold_error}; skipping re-hold\n"
                                )
                            break

                    self._watchdog_stop.wait(timeout=min(self.drain_poll_sec, remaining))
        finally:
            if rehold:
                with self._lock:
                    cnt = self._reholding_gpus.get(idx, 0)
                    if cnt <= 1:
                        self._reholding_gpus.pop(idx, None)
                    else:
                        self._reholding_gpus[idx] = cnt - 1

        state = self.get_state(force=True)
        with self._lock:
            self._notify_availability_locked()

        if on_change:
            on_change()
        return {
            "ok": True,
            "gpu_index": idx,
            "lease_id": lid,
            "was_held": was_held,
            "auto_reaped": bool(auto_reaped),
            "killed_pids": killed_pids,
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


def _run_hold_worker(
    gpu_index: int,
    hold_mib: int,
    ready_file: str | None,
    *,
    control_stdin: bool = False,
    standby: bool = False,
) -> int:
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

        device_initialized = False
        # Track active device allocations as [(ptr, size_bytes), ...] so both SHRINK and
        # EXPAND preserve VRAM monotonically without ever dropping to 0 MiB.
        allocs: list[tuple[ctypes.c_void_p, int]] = []

        def _total_held_bytes() -> int:
            return sum(sz for _, sz in allocs)

        def _ensure_device() -> None:
            nonlocal device_initialized
            if device_initialized:
                return
            rc = cudart.cudaSetDevice(0)
            if rc != 0:
                raise RuntimeError(f"cudaSetDevice(0) failed with error code {rc} (gpu={gpu_index})")
            device_initialized = True

        def _free_all() -> None:
            while allocs:
                p, _sz = allocs.pop()
                if p.value:
                    cudart.cudaFree(p)

        def _safe_target_bytes(target_mib: int) -> int:
            requested_bytes = max(64, int(target_mib)) * 1024 * 1024
            free_bytes = ctypes.c_size_t(0)
            total_bytes = ctypes.c_size_t(0)
            held = _total_held_bytes()
            if cudart.cudaMemGetInfo(ctypes.byref(free_bytes), ctypes.byref(total_bytes)) == 0:
                avail = free_bytes.value + held
                if avail > 0:
                    max_safe = int(avail * 0.85)
                    alloc_b = min(requested_bytes, max_safe)
                    return max(64 * 1024 * 1024, (alloc_b // (1024 * 1024)) * (1024 * 1024))
            return requested_bytes

        def _resize_vram(target_mib: int, *, mode: str = "hold") -> int:
            _ensure_device()
            held = _total_held_bytes()
            target_bytes = _safe_target_bytes(target_mib)

            if mode == "shrink" and allocs:
                # Keep an existing chunk if its size already matches target_bytes, or allocate
                # the new smaller sentinel BEFORE freeing old chunks so VRAM never drops to 0.
                # If allocation fails, preserve existing hold intact and report ERR.
                if len(allocs) > 1 and allocs[0][1] <= target_bytes and allocs[0][1] >= 64 * 1024 * 1024:
                    keep = allocs[0]
                    surplus = allocs[1:]
                    allocs[:] = [keep]
                    for p, _sz in surplus:
                        if p.value:
                            cudart.cudaFree(p)
                    return _total_held_bytes() // (1024 * 1024)
                new_ptr = ctypes.c_void_p(0)
                rc_new = cudart.cudaMalloc(ctypes.byref(new_ptr), ctypes.c_size_t(target_bytes))
                if rc_new != 0 or not new_ptr.value:
                    raise RuntimeError(
                        f"overlap shrink cudaMalloc({target_bytes // (1024 * 1024)} MiB) failed with code {rc_new} (gpu={gpu_index})"
                    )
                old_allocs = list(allocs)
                allocs[:] = [(new_ptr, target_bytes)]
                for p, _sz in old_allocs:
                    if p.value:
                        cudart.cudaFree(p)
                return _total_held_bytes() // (1024 * 1024)

            if mode == "expand" and allocs:
                if target_bytes <= held:
                    return held // (1024 * 1024)
                # Monotonic zero-gap EXPAND: allocate only the delta while keeping the sentinel alive!
                delta_bytes = ((target_bytes - held) // (1024 * 1024)) * (1024 * 1024)
                if delta_bytes < 64 * 1024 * 1024:
                    return held // (1024 * 1024)
                delta_ptr = ctypes.c_void_p(0)
                rc_delta = cudart.cudaMalloc(ctypes.byref(delta_ptr), ctypes.c_size_t(delta_bytes))
                if rc_delta != 0 or not delta_ptr.value:
                    raise RuntimeError(
                        f"overlap expand cudaMalloc({delta_bytes // (1024 * 1024)} MiB) failed with code {rc_delta} (gpu={gpu_index})"
                    )
                allocs.append((delta_ptr, delta_bytes))
                return _total_held_bytes() // (1024 * 1024)

            # Fresh HOLD from 0 VRAM (or full realloc when no prior allocation exists)
            new_ptr = ctypes.c_void_p(0)
            rc_alloc = cudart.cudaMalloc(ctypes.byref(new_ptr), ctypes.c_size_t(target_bytes))
            if rc_alloc != 0 or not new_ptr.value:
                raise RuntimeError(
                    f"cudaMalloc({target_bytes // (1024 * 1024)} MiB) failed with error code {rc_alloc} (gpu={gpu_index})"
                )
            old_allocs = list(allocs)
            allocs[:] = [(new_ptr, target_bytes)]
            for p, _sz in old_allocs:
                if p.value:
                    cudart.cudaFree(p)
            return _total_held_bytes() // (1024 * 1024)

        actual_mib = 0
        if not standby:
            actual_mib = _resize_vram(hold_mib, mode="hold")

        ready_line = f"READY {os.getpid()} {actual_mib}"
        _write_ready_file(ready_file, ready_line)
        if not control_stdin:
            try:
                print(ready_line, flush=True)
            except OSError:
                pass

        try:
            if control_stdin:
                stdin_open = True
                while not stopping:
                    if stdin_open:
                        try:
                            readable, _, _ = select.select([sys.stdin], [], [], 0.5)
                        except (OSError, ValueError):
                            stdin_open = False
                            readable = []
                        if not readable:
                            continue
                        line = sys.stdin.readline()
                        if not line:
                            stdin_open = False
                            # Standby workers have no VRAM hold -> exit cleanly if sidecar closed stdin.
                            # Active holders keep holding VRAM across sidecar restarts!
                            if not allocs:
                                break
                            continue
                        parts = line.strip().split()
                        if not parts:
                            continue
                        verb = parts[0].upper()
                        try:
                            if verb == "QUIT":
                                try:
                                    sys.stdout.write("OK 0\n")
                                    sys.stdout.flush()
                                except OSError:
                                    pass
                                break
                            if verb == "SHRINK":
                                target = _safe_int(parts[1], DEFAULT_HANDOFF_SENTINEL_MIB) if len(parts) >= 2 else DEFAULT_HANDOFF_SENTINEL_MIB
                                new_mib = _resize_vram(target, mode="shrink")
                                sys.stdout.write(f"OK {new_mib}\n")
                                sys.stdout.flush()
                            elif verb == "EXPAND":
                                target = _safe_int(parts[1], hold_mib or DEFAULT_HOLD_MIB) if len(parts) >= 2 else (hold_mib or DEFAULT_HOLD_MIB)
                                new_mib = _resize_vram(target, mode="expand")
                                sys.stdout.write(f"OK {new_mib}\n")
                                sys.stdout.flush()
                            elif verb == "HOLD":
                                target = _safe_int(parts[1], hold_mib or DEFAULT_HOLD_MIB) if len(parts) >= 2 else (hold_mib or DEFAULT_HOLD_MIB)
                                new_mib = _resize_vram(target, mode="hold")
                                sys.stdout.write(f"OK {new_mib}\n")
                                sys.stdout.flush()
                            else:
                                sys.stdout.write(f"ERR unknown command {verb}\n")
                                sys.stdout.flush()
                        except Exception as cmd_exc:
                            try:
                                sys.stdout.write(f"ERR {cmd_exc}\n")
                                sys.stdout.flush()
                            except OSError:
                                pass
                    else:
                        try:
                            signal.pause()
                        except Exception:
                            time.sleep(0.5)
            else:
                while not stopping:
                    try:
                        signal.pause()
                    except Exception:
                        time.sleep(0.5)
        finally:
            _free_all()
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


def _sidecar_get_json(
    base_url: str,
    path: str,
    *,
    token: str | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    headers: dict[str, str] = {}
    if token:
        headers["X-Sidecar-Token"] = token
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        headers=headers,
        method="GET",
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


def _check_allow_idle_state_precheck(
    state: dict[str, Any],
    gpu_index: int | None,
    *,
    numa_policy: str = "one-per-numa",
) -> tuple[str, str] | None:
    """Fail-closed CLI pre-check against sidecar state for --allow-idle/--claim-idle.

    Protects even when talking to an older running sidecar before restart.
    Reads operator override strictly from server-reported state['allow_unheld_when_held']
    (defaults to False for older sidecars so CLI env cannot bypass them).
    Returns (reason, error_message) to refuse, or None if pre-check passes.
    """
    if not isinstance(state, dict) or not state.get("ok"):
        return None
    server_override = state.get("allow_unheld_when_held")
    allow_unheld_when_held = server_override if isinstance(server_override, bool) else False
    gpus = state.get("gpus") if isinstance(state.get("gpus"), list) else []
    gpus_by_idx: dict[int, dict[str, Any]] = {}
    held_set: set[int] = set()
    occupied_roles: dict[int, set[str]] = {}
    numa_by_gpu: dict[int, int] = {}
    leased_numas: set[int] = set()
    benchmark_numas: set[int] = set()

    for g in gpus:
        if not isinstance(g, dict):
            continue
        idx = _safe_int(g.get("index"), -1)
        if idx < 0:
            continue
        gpus_by_idx[idx] = g
        nn = _parse_numa_node_value(g.get("numa_node"))
        if nn is not None:
            numa_by_gpu[idx] = nn
        if g.get("is_held"):
            held_set.add(idx)
            occupied_roles.setdefault(idx, set()).add("held")
        if g.get("is_pending_rehold"):
            held_set.add(idx)
            occupied_roles.setdefault(idx, set()).add("pending-rehold")
        if g.get("is_leased"):
            occupied_roles.setdefault(idx, set()).add("leased")
            if nn is not None:
                leased_numas.add(nn)
            lease_info = g.get("lease")
            if isinstance(lease_info, dict):
                if lease_info.get("was_held") or lease_info.get("claim_idle"):
                    held_set.add(idx)
                if nn is not None and str(lease_info.get("workload_class") or "") == "benchmark":
                    benchmark_numas.add(nn)

    leases = state.get("leases") if isinstance(state.get("leases"), list) else []
    for lease in leases:
        if not isinstance(lease, dict):
            continue
        idx = _safe_int(lease.get("gpu_index"), -1)
        if idx < 0:
            continue
        occupied_roles.setdefault(idx, set()).add("leased")
        nn = _parse_numa_node_value(lease.get("numa_node"))
        if nn is None and idx in numa_by_gpu:
            nn = numa_by_gpu[idx]
        if nn is not None:
            numa_by_gpu.setdefault(idx, nn)
            leased_numas.add(nn)
            if str(lease.get("workload_class") or "") == "benchmark":
                benchmark_numas.add(nn)
        if lease.get("was_held") or lease.get("claim_idle"):
            held_set.add(idx)

    pending = state.get("pending_reholds") if isinstance(state.get("pending_reholds"), list) else []
    for pr in pending:
        if not isinstance(pr, dict):
            continue
        idx = _safe_int(pr.get("gpu_index"), -1)
        if idx < 0:
            continue
        held_set.add(idx)
        occupied_roles.setdefault(idx, set()).add("pending-rehold")

    def _held_gpu_acquirable(idx: int) -> bool:
        g_entry = gpus_by_idx.get(idx)
        if not g_entry or not g_entry.get("is_held"):
            return False
        if numa_policy == "any":
            return True
        nn = _parse_numa_node_value(g_entry.get("numa_node"))
        if nn is None:
            return True
        if numa_policy == "one-per-numa":
            return nn not in leased_numas
        if numa_policy == "spread":
            return nn not in benchmark_numas
        return True

    held_list = sorted(held_set)
    if held_list and not allow_unheld_when_held:
        if gpu_index is not None:
            if gpu_index not in held_set:
                return (
                    "unheld_gpu_denied",
                    LocalGPUManager._format_unheld_denied_error(held_list, gpu_index),
                )
        else:
            has_acquirable_held = any(_held_gpu_acquirable(i) for i in held_list)
            if not has_acquirable_held:
                return (
                    "unheld_gpu_denied",
                    LocalGPUManager._format_unheld_denied_error(held_list, None),
                )

    if gpu_index is None and not held_list:
        idle_candidates = [g for g in gpus_by_idx.values() if g.get("is_idle")]
        if idle_candidates:
            first_conflict: tuple[str, str] | None = None
            has_conflict_free_idle = False
            for cand in idle_candidates:
                c_idx = _safe_int(cand.get("index"), -1)
                c_numa = _parse_numa_node_value(cand.get("numa_node"))
                if c_numa is None:
                    pci = normalize_pci_bus_id(cand.get("pci_bus_id") or "")
                    if pci:
                        c_numa = resolve_numa_node(pci, gpu_uuid=str(cand.get("uuid") or ""))
                conflict = None
                if c_numa is not None:
                    for other_idx in sorted(occupied_roles):
                        if other_idx == c_idx:
                            continue
                        if numa_by_gpu.get(other_idx) == c_numa:
                            roles = occupied_roles[other_idx]
                            if "held" in roles and "leased" in roles:
                                role_str = "held/leased"
                            elif "held" in roles:
                                role_str = "held"
                            elif "leased" in roles:
                                role_str = "leased"
                            else:
                                role_str = "pending-rehold"
                            conflict = (
                                "numa_conflict",
                                f"Refused unheld GPU {c_idx}: gpu {c_idx} shares "
                                f"NUMA {c_numa} with {role_str} gpu {other_idx}",
                            )
                            break
                if conflict is None:
                    has_conflict_free_idle = True
                    break
                if first_conflict is None:
                    first_conflict = conflict
            if not has_conflict_free_idle and first_conflict is not None:
                return first_conflict

    if gpu_index is not None and gpu_index not in held_set:
        g = gpus_by_idx.get(gpu_index)
        if g is not None and not g.get("is_held"):
            target_numa = _parse_numa_node_value(g.get("numa_node"))
            if target_numa is None:
                pci = normalize_pci_bus_id(g.get("pci_bus_id") or "")
                if pci:
                    target_numa = resolve_numa_node(pci, gpu_uuid=str(g.get("uuid") or ""))
            if target_numa is not None:
                for other_idx in sorted(occupied_roles):
                    if other_idx == gpu_index:
                        continue
                    if numa_by_gpu.get(other_idx) == target_numa:
                        roles = occupied_roles[other_idx]
                        if "held" in roles and "leased" in roles:
                            role_str = "held/leased"
                        elif "held" in roles:
                            role_str = "held"
                        elif "leased" in roles:
                            role_str = "leased"
                        else:
                            role_str = "pending-rehold"
                        return (
                            "numa_conflict",
                            f"Refused unheld GPU {gpu_index}: gpu {gpu_index} shares "
                            f"NUMA {target_numa} with {role_str} gpu {other_idx}",
                        )
    return None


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


class _RunInterrupted(Exception):
    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by signal {signum}")
        self.signum = int(signum)


def _build_run_child_launch(
    cmd: list[str],
    *,
    gpu_index: int,
    lease_id: str,
    workload_class: str = "default",
    numa_node: int | None = None,
    numa_bind: bool | None = None,
    numactl_bin: str | None = None,
    sentinel_pid: int | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Construct the child environment and command for --run (including optional numactl wrap).

    Note: ``AGY_GPU_SENTINEL_PID`` is an initial launch-time hint; dynamically re-armed
    sentinels during inter-subprocess gaps are tracked live in ``local_gpu_holders.json``
    and verifiable via own-UID ``server.local_gpu --hold-worker --gpu <idx>`` argv.
    """
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["LOCAL_GPU_INDEX"] = str(gpu_index)
    env["LOCAL_GPU_LEASE_ID"] = str(lease_id)
    env["LOCAL_GPU_WORKLOAD_CLASS"] = str(workload_class or "default")
    if isinstance(sentinel_pid, int) and not isinstance(sentinel_pid, bool) and sentinel_pid > 0:
        env["AGY_GPU_SENTINEL_PID"] = str(sentinel_pid)
    else:
        env.pop("AGY_GPU_SENTINEL_PID", None)
    node = _parse_numa_node_value(numa_node)
    if node is not None:
        env["LOCAL_GPU_NUMA_NODE"] = str(node)
    else:
        env.pop("LOCAL_GPU_NUMA_NODE", None)

    if numactl_bin is None:
        numactl_bin = shutil.which("numactl") or ""
    if numa_bind is None:
        want_bind = bool(numactl_bin) and node is not None
    else:
        want_bind = bool(numa_bind)
    launch_cmd = list(cmd)
    if want_bind and numactl_bin and node is not None:
        launch_cmd = [
            numactl_bin,
            f"--cpunodebind={node}",
            f"--membind={node}",
            "--",
            *cmd,
        ]
    return env, launch_cmd


def _run_with_lease(args: argparse.Namespace, cmd: list[str]) -> int:
    if not cmd:
        sys.stderr.write("[local-gpu] --run requires a command after '--'\n")
        return 2
    if not bool(getattr(args, "allow_build_in_lease", False)):
        build_reason = detect_build_command_in_lease(cmd)
        if build_reason is not None:
            sys.stderr.write(
                f"[local-gpu] ERROR: {format_build_outside_lease_error(build_reason, cmd)}\n"
            )
            return 2

    wait_enabled = bool(getattr(args, "wait", False))
    wait_for_hold = bool(getattr(args, "wait_for_hold", False))
    try:
        raw_wait_timeout = float(getattr(args, "wait_timeout", 0.0) or 0.0)
    except (TypeError, ValueError):
        raw_wait_timeout = 0.0
    wait_timeout_sec = max(0.0, raw_wait_timeout)
    wait_deadline = (
        time.monotonic() + wait_timeout_sec
        if (wait_enabled and wait_timeout_sec > 0.0)
        else None
    )
    waiter_id = f"cli-{os.getpid()}-{uuid.uuid4().hex[:8]}" if wait_enabled else None

    base_url = _resolve_sidecar_url(args.url)
    token = _resolve_sidecar_token(args.token)
    if not base_url and not wait_enabled:
        sys.stderr.write("[local-gpu] sidecar URL not found (set REVIEW_PANE_URL or sidecar_url.txt)\n")
        return 2

    label = (args.label or "").strip() or " ".join(cmd[:4])
    allow_idle_flag = bool(getattr(args, "allow_idle", False))
    claim_idle = bool(getattr(args, "claim_idle", False))
    numa_policy_arg = getattr(args, "numa_policy", None)
    if not numa_policy_arg:
        numa_policy = "any" if getattr(args, "gpu", None) is not None else "one-per-numa"
    else:
        numa_policy = str(numa_policy_arg).strip()
    workload_class_arg = str(getattr(args, "workload_class", None) or "default").strip() or "default"
    acquire_payload: dict[str, Any] = {
        "owner_pid": os.getpid(),
        "held_only": not (allow_idle_flag or claim_idle),
        "claim_idle": claim_idle,
        "label": label,
        "worktree": os.getcwd(),
        "numa_policy": numa_policy,
        "workload_class": workload_class_arg,
    }
    if getattr(args, "gpu", None) is not None:
        acquire_payload["gpu_index"] = int(args.gpu)
    if getattr(args, "lease_id", None):
        acquire_payload["lease_id"] = str(args.lease_id)
    if getattr(args, "no_rehold", False):
        acquire_payload["rehold_on_release"] = False
    if wait_for_hold:
        acquire_payload["wait_for_hold"] = True

    child: subprocess.Popen[Any] | None = None
    received_sig: list[int] = []
    acquiring = True

    def _on_signal(signum: int, _frame: Any) -> None:
        if acquiring:
            if not received_sig:
                received_sig.append(signum)
            raise _RunInterrupted(signum)
        if not received_sig:
            received_sig.append(signum)
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass

    def _deadline_remaining() -> float | None:
        if wait_deadline is None:
            return None
        return max(0.0, wait_deadline - time.monotonic())

    def _sleep_bounded(seconds: float) -> bool:
        """Sleep up to seconds (bounded by wait deadline); return False if deadline exhausted."""
        rem = _deadline_remaining()
        if rem is not None and rem <= 0.0:
            return False
        dur = seconds if rem is None else min(seconds, rem)
        if dur > 0:
            time.sleep(dur)
        return True

    old_sigint = signal.signal(signal.SIGINT, _on_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    try:
        acq: dict[str, Any] = {}
        status = 0
        try:
            while True:
                rem = _deadline_remaining()
                if rem is not None and rem <= 0.0:
                    sys.stderr.write(
                        "[local-gpu] timed out waiting for a local GPU lease "
                        f"({wait_timeout_sec:.1f}s)\n"
                    )
                    return 2
                if not base_url:
                    fresh_url = _resolve_sidecar_url(args.url)
                    if fresh_url:
                        base_url = fresh_url
                        token = _resolve_sidecar_token(args.token)
                        continue
                    if not wait_enabled:
                        sys.stderr.write(
                            "[local-gpu] sidecar URL not found (set REVIEW_PANE_URL or sidecar_url.txt)\n"
                        )
                        return 2
                    if not _sleep_bounded(0.5):
                        sys.stderr.write(
                            "[local-gpu] timed out waiting for sidecar URL "
                            f"({wait_timeout_sec:.1f}s)\n"
                        )
                        return 2
                    continue

                call_payload = dict(acquire_payload)
                if wait_enabled:
                    call_payload["waiter_id"] = waiter_id
                    if rem is None:
                        call_wait = MAX_HTTP_ACQUIRE_WAIT_SEC
                    else:
                        call_wait = min(MAX_HTTP_ACQUIRE_WAIT_SEC, rem)
                    if call_wait <= 0.0:
                        sys.stderr.write(
                            "[local-gpu] timed out waiting for a local GPU lease "
                            f"({wait_timeout_sec:.1f}s)\n"
                        )
                        return 2
                    call_payload["wait_sec"] = call_wait
                    http_timeout = call_wait + 5.0
                else:
                    http_timeout = 20.0

                # Fail-closed CLI pre-check on every attempt (after base_url is resolved)
                # so even an older live sidecar (prior to restart) cannot grant unheld or
                # same-NUMA GPUs.
                if allow_idle_flag or claim_idle:
                    try:
                        st_code, st_body = _sidecar_get_json(
                            base_url, "/api/gpu/local/state", token=token, timeout=5.0
                        )
                    except _RunInterrupted:
                        raise
                    except Exception as exc:
                        if not wait_enabled:
                            sys.stderr.write(
                                f"[local-gpu] failed to verify sidecar GPU state at {base_url}: {exc} "
                                "(reason=state_check_failed)\n"
                            )
                            return 2
                        if not _sleep_bounded(0.5):
                            sys.stderr.write(
                                "[local-gpu] timed out verifying sidecar GPU state "
                                f"({wait_timeout_sec:.1f}s): {exc}\n"
                            )
                            return 2
                        fresh_url = _resolve_sidecar_url(args.url)
                        if fresh_url:
                            base_url = fresh_url
                            token = _resolve_sidecar_token(args.token)
                        continue
                    if st_code != 200 or not isinstance(st_body, dict) or not st_body.get("ok"):
                        sys.stderr.write(
                            f"[local-gpu] refused --allow-idle/--claim-idle: unable to verify "
                            f"held-GPU state from sidecar (HTTP {st_code}) (reason=state_check_failed)\n"
                        )
                        return 2
                    pre_err = _check_allow_idle_state_precheck(
                        st_body,
                        int(args.gpu) if getattr(args, "gpu", None) is not None else None,
                        numa_policy=numa_policy,
                    )
                    if pre_err is not None:
                        reason, msg = pre_err
                        sys.stderr.write(
                            f"[local-gpu] failed to acquire local GPU lease: {msg} (reason={reason})\n"
                        )
                        return 2

                try:
                    status, acq = _sidecar_post_json(
                        base_url,
                        "/api/gpu/local/acquire",
                        call_payload,
                        token=token,
                        timeout=http_timeout,
                    )
                except _RunInterrupted:
                    raise
                except Exception as exc:
                    if not wait_enabled:
                        sys.stderr.write(
                            f"[local-gpu] failed to contact sidecar at {base_url}: {exc}\n"
                        )
                        return 2
                    fresh_url = _resolve_sidecar_url(args.url)
                    fresh_token = _resolve_sidecar_token(args.token)
                    if fresh_url and (fresh_url != base_url or fresh_token != token):
                        base_url, token = fresh_url, fresh_token
                        continue
                    # Sidecar may have restarted onto a new port; wait and re-resolve.
                    if not _sleep_bounded(0.5):
                        sys.stderr.write(
                            "[local-gpu] timed out waiting for sidecar availability "
                            f"({wait_timeout_sec:.1f}s): {exc}\n"
                        )
                        return 2
                    fresh_url = _resolve_sidecar_url(args.url)
                    if fresh_url:
                        base_url = fresh_url
                        token = _resolve_sidecar_token(args.token)
                    continue

                if status == 200 and acq.get("ok"):
                    acquiring = False
                    break
                if status == 503 and wait_enabled:
                    if not _sleep_bounded(0.5):
                        err = acq.get("error") or f"HTTP {status}"
                        sys.stderr.write(
                            f"[local-gpu] timed out waiting for local GPU lease: {err}\n"
                        )
                        return 2
                    continue
                if status == 409 and wait_enabled:
                    reason = str(acq.get("reason") or "")
                    explicit_gpu = getattr(args, "gpu", None) is not None
                    unheld_explicit = (
                        reason == "no_held_gpu"
                        and not wait_for_hold
                        and (explicit_gpu or bool(acq.get("unheld_idle")) or bool(acq.get("unheld")))
                    )
                    if reason in ("busy", "no_held_gpu", "numa_busy", "timeout") and not unheld_explicit:
                        rem = _deadline_remaining()
                        if rem is not None and rem <= 0.0:
                            err = acq.get("error") or f"HTTP {status}"
                            sys.stderr.write(
                                f"[local-gpu] timed out waiting for local GPU lease: {err}\n"
                            )
                            return 2
                        continue
                break

            if status != 200 or not acq.get("ok"):
                err = acq.get("error") or f"HTTP {status}"
                reason = acq.get("reason") or ""
                suffix = f" (reason={reason})" if reason else ""
                sys.stderr.write(f"[local-gpu] failed to acquire local GPU lease: {err}{suffix}\n")
                return 2 if status in (403, 409) else 1
        except _RunInterrupted as exc:
            if wait_enabled and waiter_id and base_url:
                try:
                    _sidecar_post_json(
                        base_url,
                        "/api/gpu/local/cancel_waiter",
                        {"waiter_id": waiter_id},
                        token=token,
                        timeout=2.0,
                    )
                except Exception:
                    pass
            return 128 + exc.signum

        lease_id = str(acq["lease_id"])
        exit_code = 1
        try:
            gpu_index = int(acq["gpu_index"])
            numa_node = _parse_numa_node_value(acq.get("numa_node"))
            if numa_node is None and isinstance(acq.get("state"), dict):
                for g in acq["state"].get("gpus") or []:
                    if int(g.get("index", -1)) == gpu_index:
                        numa_node = _parse_numa_node_value(g.get("numa_node"))
                        break
            workload_class = str(acq.get("workload_class") or workload_class_arg or "default")
            numa_bind_opt = getattr(args, "numa_bind", None)
            if numa_bind_opt is True and (
                numa_node is None or not (shutil.which("numactl") or "")
            ):
                sys.stderr.write(
                    "[local-gpu] warning: --numa-bind requested but numactl or NUMA node is unavailable; "
                    "running without numactl\n"
                )
            raw_sentinel = acq.get("handoff_sentinel_pid")
            sentinel_pid_opt = (
                int(raw_sentinel)
                if isinstance(raw_sentinel, int) and not isinstance(raw_sentinel, bool) and raw_sentinel > 0
                else None
            )
            child_env, launch_cmd = _build_run_child_launch(
                cmd,
                gpu_index=gpu_index,
                lease_id=lease_id,
                workload_class=workload_class,
                numa_node=numa_node,
                numa_bind=numa_bind_opt,
                sentinel_pid=sentinel_pid_opt,
            )

            if received_sig:
                exit_code = 128 + received_sig[0]
            else:
                try:
                    popen_kwargs: dict[str, Any] = {"env": child_env}
                    if sys.platform.startswith("linux"):
                        popen_kwargs["preexec_fn"] = _make_linux_pdeathsig_preexec(os.getpid())
                    else:
                        popen_kwargs["start_new_session"] = True
                    child = subprocess.Popen(launch_cmd, **popen_kwargs)
                    while True:
                        if received_sig:
                            _terminate_process_group(child, timeout_sec=DEFAULT_TERMINATE_TIMEOUT_SEC)
                            exit_code = 128 + received_sig[0]
                            break
                        try:
                            rc = child.wait(timeout=0.02)
                            if received_sig:
                                exit_code = 128 + received_sig[0]
                            else:
                                exit_code = (128 - rc) if rc < 0 else int(rc)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                except OSError as exc:
                    sys.stderr.write(f"[local-gpu] failed to launch command {cmd[0]!r}: {exc}\n")
                    exit_code = 127
                finally:
                    if child is not None and child.poll() is None:
                        _terminate_process_group(child, timeout_sec=DEFAULT_TERMINATE_TIMEOUT_SEC)
        finally:
            if child is not None and child.poll() is None:
                _terminate_process_group(child, timeout_sec=DEFAULT_TERMINATE_TIMEOUT_SEC)
            release_status = 0
            release_body: dict[str, Any] = {}
            release_exc: Exception | None = None
            try:
                release_status, release_body = _sidecar_post_json(
                    base_url,
                    "/api/gpu/local/release_lease",
                    {"lease_id": lease_id, "kill_escaped_gpu_apps": True},
                    token=token,
                    timeout=20.0,
                )
            except Exception as exc:
                release_exc = exc
            release_ok = (
                release_exc is None
                and release_status == 200
                and isinstance(release_body, dict)
                and bool(release_body.get("ok"))
            )
            if not release_ok:
                if release_exc is not None:
                    first_err = str(release_exc)
                else:
                    err_val = (
                        release_body.get("error")
                        if isinstance(release_body, dict)
                        else release_body
                    )
                    first_err = f"HTTP {release_status}: {err_val or 'release failed'}"
                retryable = (
                    release_exc is not None
                    or release_status in (401, 403)
                    or release_status >= 500
                )
                retry_ok = False
                retry_err = ""
                retry_url = ""
                if retryable:
                    fresh_url = _resolve_sidecar_url(args.url)
                    fresh_token = _resolve_sidecar_token(args.token)
                    retry_url = fresh_url or ""
                    if fresh_url:
                        try:
                            r_status, r_body = _sidecar_post_json(
                                fresh_url,
                                "/api/gpu/local/release_lease",
                                {"lease_id": lease_id, "kill_escaped_gpu_apps": True},
                                token=fresh_token,
                                timeout=15.0,
                            )
                            if (
                                r_status == 200
                                and isinstance(r_body, dict)
                                and bool(r_body.get("ok"))
                            ):
                                retry_ok = True
                            else:
                                r_err_val = (
                                    r_body.get("error") if isinstance(r_body, dict) else r_body
                                )
                                retry_err = f"HTTP {r_status}: {r_err_val or 'release failed'}"
                        except Exception as exc2:
                            retry_err = str(exc2)
                    else:
                        retry_err = "no sidecar URL"
                if not retry_ok:
                    if retryable:
                        sys.stderr.write(
                            f"[local-gpu] warning: failed to release lease {lease_id} "
                            f"(old={base_url}: {first_err}; fresh={retry_url}: {retry_err})\n"
                        )
                    else:
                        sys.stderr.write(
                            f"[local-gpu] warning: failed to release lease {lease_id}: {first_err}\n"
                        )

        return exit_code
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)


def _main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cmd_after_sep: list[str] = []
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        parse_argv = raw_argv[:sep_idx]
        cmd_after_sep = raw_argv[sep_idx + 1 :]
    else:
        parse_argv = raw_argv

    parser = argparse.ArgumentParser(
        description="Local GPU elastic placeholder worker and lease runner",
        allow_abbrev=False,
    )
    parser.add_argument("--hold-worker", action="store_true", help="Run as CUDA VRAM placeholder worker")
    parser.add_argument("--control-stdin", action="store_true", help="Accept SHRINK/EXPAND/HOLD/QUIT commands on stdin (--hold-worker)")
    parser.add_argument("--standby", action="store_true", help="Start in 0-VRAM pre-warmed standby mode until HOLD (--hold-worker)")
    parser.add_argument("--run", action="store_true", help="Acquire a local GPU lease, run command, then release/re-hold")
    parser.add_argument("--gpu", type=int, default=None, help="Physical GPU index")
    parser.add_argument("--mib", type=int, default=DEFAULT_HOLD_MIB, help="MiB of VRAM to reserve (--hold-worker)")
    parser.add_argument("--ready-file", type=str, default=None, help="File path to write READY/ERROR line (--hold-worker)")
    parser.add_argument("--label", type=str, default="", help="Human-readable label for the lease (--run)")
    parser.add_argument("--lease-id", type=str, default=None, help="Optional explicit lease ID (--run)")
    parser.add_argument("--allow-idle", action="store_true", help="Allow borrowing unheld idle GPU (--run)")
    parser.add_argument("--claim-idle", action="store_true", help="Allow borrowing unheld idle GPU AND claim/re-hold it on release (--run)")
    parser.add_argument("--no-rehold", action="store_true", help="Do not re-hold GPU on release (--run)")
    parser.add_argument(
        "--allow-build-in-lease",
        action="store_true",
        help="Escape hatch: bypass the Build-Outside-Lease guard for build/compile/checkout commands (--run)",
    )
    parser.add_argument(
        "--numa-policy",
        choices=VALID_NUMA_POLICIES,
        default=None,
        help="NUMA scheduling policy (default: one-per-numa without --gpu, any with explicit --gpu) (--run)",
    )
    parser.add_argument(
        "--workload-class",
        choices=VALID_WORKLOAD_CLASSES,
        default="default",
        help="Workload class recorded on the lease (--run)",
    )
    parser.add_argument(
        "--numa-bind",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Wrap child with numactl --cpunodebind/--membind when numactl + NUMA node are available (--run)",
    )
    parser.add_argument("--wait", action="store_true", help="Wait in FIFO queue until a local GPU lease is available (--run)")
    parser.add_argument(
        "--wait-for-hold",
        action="store_true",
        help="With --wait --gpu <id>, keep waiting even when the requested GPU is unheld idle (--run)",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=0.0,
        help="Maximum seconds to wait with --wait (0.0 = wait indefinitely) (--run)",
    )
    parser.add_argument("--url", type=str, default=None, help="Override sidecar URL (--run)")
    parser.add_argument("--token", type=str, default=None, help="Override sidecar auth token (--run)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute under --run")
    args = parser.parse_args(parse_argv)

    if args.hold_worker:
        return _run_hold_worker(
            0 if args.gpu is None else args.gpu,
            args.mib,
            args.ready_file,
            control_stdin=bool(args.control_stdin),
            standby=bool(args.standby),
        )
    if args.run:
        cmd = cmd_after_sep if cmd_after_sep else list(args.command or [])
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        return _run_with_lease(args, cmd)
    print(json.dumps(query_local_gpus(force=True), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
