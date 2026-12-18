"""OS-level process-tree inspector for live Antigravity `run_command` tasks (Linux /proc).

Instead of guessing task liveness via regex matching over command output text in
`transcript.jsonl`, Antigravity's `language_server` injects structured JSON metadata
(`ANTIGRAVITY_SOURCE_METADATA` + `ANTIGRAVITY_CONVERSATION_ID`) into every live
`run_command` process environment. Inspecting live non-zombie descendants of
`language_server` under `/proc` gives exact, kernel-verified ground truth in ~1-3 ms.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.transcript import _classify_command


_BOOT_TIME_CACHE: float | None = None
_BOOT_TIME_LOCK = threading.Lock()
_CLK_TCK: int = 100
try:
    _CLK_TCK = int(os.sysconf("SC_CLK_TCK"))
except Exception:
    _CLK_TCK = 100


def _get_boot_time_epoch(proc_root: Path = Path("/proc")) -> float:
    global _BOOT_TIME_CACHE
    if proc_root == Path("/proc"):
        with _BOOT_TIME_LOCK:
            if _BOOT_TIME_CACHE is not None:
                return _BOOT_TIME_CACHE
    btime = 0.0
    try:
        for line in (proc_root / "stat").read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("btime "):
                btime = float(line.split()[1])
                break
    except Exception:
        btime = 0.0
    if proc_root == Path("/proc") and btime > 0:
        with _BOOT_TIME_LOCK:
            _BOOT_TIME_CACHE = btime
    return btime


def _ticks_to_iso(start_ticks: int, boot_time: float) -> str:
    if boot_time <= 0 or start_ticks <= 0 or _CLK_TCK <= 0:
        return ""
    try:
        ts = boot_time + (float(start_ticks) / float(_CLK_TCK))
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return ""


def _parse_proc_stat(stat_text: str) -> tuple[str, str, int, int] | None:
    """Parse `/proc/<pid>/stat` into `(comm, state, ppid, start_ticks)`."""
    lp = stat_text.find("(")
    rp = stat_text.rfind(")")
    if lp < 0 or rp <= lp:
        return None
    comm = stat_text[lp + 1 : rp]
    fields = stat_text[rp + 2 :].split()
    if len(fields) < 20:
        return None
    state = fields[0]
    try:
        ppid = int(fields[1])
        start_ticks = int(fields[19])
    except ValueError:
        return None
    return comm, state, ppid, start_ticks


def _is_language_server_comm(comm: str) -> bool:
    # Linux truncates /proc/<pid>/comm to 15 chars (`language_server` is 15 chars).
    return comm == "language_server" or comm.startswith("language_serve")


def _extract_env_fields(raw_env: bytes) -> tuple[str, str]:
    conv_id = ""
    meta_raw = ""
    for item in raw_env.split(b"\x00"):
        if item.startswith(b"ANTIGRAVITY_CONVERSATION_ID="):
            conv_id = item[len(b"ANTIGRAVITY_CONVERSATION_ID=") :].decode("utf-8", errors="ignore").strip()
        elif item.startswith(b"ANTIGRAVITY_SOURCE_METADATA="):
            meta_raw = item[len(b"ANTIGRAVITY_SOURCE_METADATA=") :].decode("utf-8", errors="ignore").strip()
    return conv_id, meta_raw


def probe_live_run_command_tasks_by_conversation(
    *,
    proc_root: Path = Path("/proc"),
    uid: int | None = None,
) -> tuple[bool, dict[str, list[dict[str, Any]]]]:
    """Return `(authoritative, {conversation_id: [task, ...]})` for all live `run_command` tasks."""
    if not proc_root.is_dir():
        return False, {}

    target_uid = os.getuid() if uid is None else uid

    # Pass 1: fast stat scan over same-UID processes to construct the process tree.
    procs: dict[int, tuple[str, str, int, int]] = {}
    children_by_ppid: dict[int, list[int]] = {}
    ls_pids: list[int] = []

    try:
        with os.scandir(proc_root) as it:
            entries = list(it)
    except OSError:
        return False, {}

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if uid is None:
                if entry.stat().st_uid != target_uid:
                    continue
            stat_text = (proc_root / entry.name / "stat").read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        parsed = _parse_proc_stat(stat_text)
        if parsed is None:
            continue
        comm, state, ppid, start_ticks = parsed
        if state == "Z":
            continue
        procs[pid] = (comm, state, ppid, start_ticks)
        children_by_ppid.setdefault(ppid, []).append(pid)
        if _is_language_server_comm(comm):
            ls_pids.append(pid)

    if not ls_pids:
        return False, {}

    # Collect live descendants strictly owned by Antigravity `language_server` processes.
    # Orphaned daemons reparented to PID 1 are excluded automatically.
    descendant_pids: list[int] = []
    queue = list(ls_pids)
    visited = set(ls_pids)
    while queue:
        parent = queue.pop()
        for child in children_by_ppid.get(parent, ()):
            if child not in visited:
                visited.add(child)
                descendant_pids.append(child)
                queue.append(child)

    boot_time = _get_boot_time_epoch(proc_root)
    grouped: dict[tuple[str, int, str], tuple[int, int, str, dict[str, Any]]] = {}

    # Pass 2: read structured ANTIGRAVITY_SOURCE_METADATA only for LS descendants.
    for pid in descendant_pids:
        try:
            raw_env = (proc_root / str(pid) / "environ").read_bytes()
        except OSError:
            continue
        if b"ANTIGRAVITY_SOURCE_METADATA=" not in raw_env:
            continue
        env_cid, meta_raw = _extract_env_fields(raw_env)
        if not meta_raw:
            continue
        try:
            meta = json.loads(meta_raw)
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        tool = meta.get("tool")
        if not isinstance(tool, dict):
            continue
        tc = tool.get("toolCall")
        if not isinstance(tc, dict) or tc.get("name") != "run_command":
            continue

        cid = str(tool.get("conversationId") or meta.get("conversationId") or env_cid or "").strip()
        if not cid:
            continue

        raw_step = tool.get("stepIndex")
        step_index = int(raw_step) if isinstance(raw_step, int) else -1
        tool_call_id = str(tc.get("id") or "").strip()

        args: dict[str, Any] = {}
        raw_args = tc.get("argumentsJson")
        if isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
                if isinstance(parsed_args, dict):
                    args = parsed_args
            except Exception:
                args = {}

        cmd = str(args.get("CommandLine") or "")
        summary = str(args.get("toolSummary") or "").strip() or (
            cmd.splitlines()[0][:80] if cmd else f"Command (PID {pid})"
        )
        is_daemon = bool(args.get("IsDaemon", False))
        _, _, _, start_ticks = procs[pid]
        started_iso = _ticks_to_iso(start_ticks, boot_time)
        task_id = f"task-{step_index}" if step_index >= 0 else ""

        key = (cid, step_index, tool_call_id)
        existing = grouped.get(key)
        # Keep the earliest-started (root shell) PID for a task's process subtree.
        if existing is not None and (start_ticks, pid) >= (existing[0], existing[1]):
            continue

        task_dict: dict[str, Any] = {
            "id": f"proc-{step_index}-{tool_call_id or pid}",
            "step_index": step_index,
            "created_at": started_iso,
            "updated_at": started_iso,
            "summary": summary[:120],
            "command": cmd[:600],
            "category": _classify_command(cmd, summary),
            "is_daemon": is_daemon,
            "status": "running",
            "exit_code": None,
            "task_id": task_id,
            "pid": pid,
            "liveness_source": "proc",
        }
        grouped[key] = (start_ticks, pid, cid, task_dict)

    by_cid: dict[str, list[dict[str, Any]]] = {}
    for _, _, cid, task_dict in grouped.values():
        by_cid.setdefault(cid, []).append(task_dict)
    for tasks in by_cid.values():
        tasks.sort(key=lambda t: (t["step_index"], t.get("pid", 0)), reverse=True)
    return True, by_cid


def probe_live_run_command_tasks(
    session_id: str | None = None,
    *,
    proc_root: Path = Path("/proc"),
    uid: int | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Return `(authoritative, tasks)` of live `run_command` processes for `session_id`."""
    authoritative, by_cid = probe_live_run_command_tasks_by_conversation(
        proc_root=proc_root,
        uid=uid,
    )
    if not authoritative:
        return False, []
    target_sid = (session_id or "").strip()
    if target_sid:
        return True, list(by_cid.get(target_sid, []))
    all_tasks: list[dict[str, Any]] = []
    for tasks in by_cid.values():
        all_tasks.extend(tasks)
    all_tasks.sort(key=lambda t: (t["step_index"], t.get("pid", 0)), reverse=True)
    return True, all_tasks


_FP_CACHE_LOCK = threading.Lock()
_FP_CACHE: dict[str, tuple[float, tuple[tuple[str, str, int, int], ...]]] = {}


def proc_tasks_fingerprint(session_id: str | None = None, *, ttl_sec: float = 0.4) -> tuple[tuple[str, str, int, int], ...]:
    """Short-TTL fingerprint of live `/proc` tasks across conversations for instant refresh."""
    cache_key = (session_id or "").strip()
    now = time.monotonic()
    with _FP_CACHE_LOCK:
        cached = _FP_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < ttl_sec:
            return cached[1]
    supported, by_cid = probe_live_run_command_tasks_by_conversation()
    if not supported:
        fp: tuple[tuple[str, str, int, int], ...] = ()
    else:
        rows: list[tuple[str, str, int, int]] = []
        for cid, tasks in sorted(by_cid.items()):
            for t in tasks:
                rows.append((cid, str(t.get("task_id") or t.get("id")), int(t.get("step_index") or -1), int(t.get("pid") or 0)))
        fp = tuple(rows)
    with _FP_CACHE_LOCK:
        if len(_FP_CACHE) > 32:
            _FP_CACHE.clear()
        _FP_CACHE[cache_key] = (now, fp)
    return fp
