from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _unquote(val: Any) -> str:
    if not isinstance(val, str):
        return str(val) if val is not None else ""
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return str(json.loads(s))
        except Exception:
            return s[1:-1]
    return s


def _parse_json_arg(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    s = val.strip()
    try:
        return json.loads(s)
    except Exception:
        return s


_TEST_RE = re.compile(
    r"\b(pytest|unittest|merge_gate|cargo\s+test|npm\s+test|vitest|jest|go\s+test|ctest)\b|tests?/test_",
    re.I,
)
_COLAB_RE = re.compile(
    r"(^|\s|/|\"|')colab(\s+(status|start|stop|exec|push|pull|logs|ls|kill|run|new)|_|[-.]|[^\w]*a100|[^\w]*t4|[^\w]*l4)|remote_colab|colab\.research\.google",
    re.I,
)
_CI_RE = re.compile(r"\bgh\s+(pr|run|issue|workflow|checks|api)\b", re.I)
_GIT_RE = re.compile(r"(^|&&|\|\||;|\n)\s*git\s+", re.I)
_EXIT_CODE_RE = re.compile(r"Command exited with code\s+(-?\d+)")
_EXIT_CODE_HEADER_RE = re.compile(r"^Command exited with code\s+(-?\d+)", re.M)
_BG_TASK_HEADER_RE = re.compile(
    r"^Tool is running as a background task with task id:\s*(?:[^\s/]+/)?(task-\d+)",
    re.I | re.M,
)
_SENDER_TASK_RE = re.compile(r"sender=[^\s/]+/(task-\d+)")
_TASK_ID_SIMPLE_RE = re.compile(r"(task-\d+)")
_ABS_PATH_RE = re.compile(r"(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){1,8})")
_RAW_PATH_BYTES_RE = re.compile(rb'"Path"\s*:\s*"\\?"([^"\\]+)')
_RAW_STEP_BYTES_RE = re.compile(rb'"step_index"\s*:\s*(\d+)')
_RAW_TS_BYTES_RE = re.compile(rb'"created_at"\s*:\s*"([^"]+)"')
_REPO_ROOT_CACHE: dict[str, str] = {}

_PLANNER_INTERESTING_BYTES = (
    b'"run_command"',
    b'"manage_task"',
    b'"update_focus"',
    b'"update_steps"',
)


def _find_git_root_fast(path_str: str) -> str:
    """Resolve enclosing git repository root for an absolute path with memoization."""
    cached = _REPO_ROOT_CACHE.get(path_str)
    if cached is not None:
        return cached

    cur = path_str.rstrip("/")
    found = ""
    checked: list[str] = []
    for _ in range(6):
        if not cur or cur == "/":
            break
        if cur in _REPO_ROOT_CACHE:
            found = _REPO_ROOT_CACHE[cur]
            break
        checked.append(cur)
        if os.path.isdir(cur) and os.path.exists(os.path.join(cur, ".git")):
            found = cur
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    if len(_REPO_ROOT_CACHE) > 2048:
        _REPO_ROOT_CACHE.clear()
    _REPO_ROOT_CACHE[path_str] = found
    for c in checked:
        _REPO_ROOT_CACHE[c] = found
    return found


def _classify_command(cmd: str, summary: str) -> str:
    combined = f"{summary}\n{cmd}"
    if _COLAB_RE.search(combined):
        return "colab"
    if _TEST_RE.search(combined):
        return "test"
    if _CI_RE.search(combined):
        return "ci"
    if _GIT_RE.search(cmd):
        return "git"
    return "cmd"


@dataclass
class SessionTranscriptState:
    session_id: str
    path: Path
    tail_bytes: int = 6_000_000
    byte_offset: int = 0
    mtime_ns: int = 0
    file_size: int = 0
    latest_step: int = -1
    latest_timestamp: str = ""
    focus: str = ""
    focus_time: str = ""
    steps: list[dict[str, str]] = field(default_factory=list)
    steps_time: str = ""
    latest_agent_message: str = ""
    latest_agent_message_step: int = -1
    latest_agent_message_time: str = ""
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    repo_mentions: Counter = field(default_factory=Counter)
    _last_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    _last_planner_step: int = -1


class TranscriptTailer:
    """High-speed incremental tailer for large (30MB+) Antigravity transcript.jsonl files."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], SessionTranscriptState] = {}
        self._lock = threading.Lock()

    def poll(self, session_id: str, path: Path, tail_bytes: int = 6_000_000) -> dict[str, Any]:
        with self._lock:
            return self._poll_locked(session_id, path, tail_bytes)

    def _poll_locked(self, session_id: str, path: Path, tail_bytes: int = 6_000_000) -> dict[str, Any]:
        key = (session_id, tail_bytes)
        if not path.exists():
            return self._empty_snapshot(session_id)

        try:
            st = path.stat()
        except OSError:
            return self._empty_snapshot(session_id)

        state = self._cache.get(key)
        if state is None or st.st_size < state.byte_offset:
            state = SessionTranscriptState(session_id=session_id, path=path, tail_bytes=tail_bytes)
            start = max(0, st.st_size - tail_bytes)
            state.byte_offset = start
            self._cache[key] = state
            self._read_incremental(state, st.st_size, skip_first_partial=(start > 0))
            state.mtime_ns = st.st_mtime_ns
            state.file_size = st.st_size
        elif st.st_size > state.byte_offset or st.st_mtime_ns != state.mtime_ns:
            self._read_incremental(state, st.st_size, skip_first_partial=False)
            state.mtime_ns = st.st_mtime_ns
            state.file_size = st.st_size

        return self._serialize(state)

    def _read_incremental(
        self,
        state: SessionTranscriptState,
        current_size: int,
        skip_first_partial: bool,
    ) -> None:
        try:
            with state.path.open("rb") as fh:
                fh.seek(state.byte_offset)
                if skip_first_partial:
                    fh.readline()
                while True:
                    pos_before = fh.tell()
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    # If line doesn't end with newline and we're at EOF, wait until next poll
                    if not raw_line.endswith(b"\n") and fh.tell() >= current_size:
                        fh.seek(pos_before)
                        break

                    # Fast byte-level pre-filter to avoid decoding/parsing huge irrelevant JSON lines
                    if b'"type":"GENERIC"' in raw_line or b'"type": "GENERIC"' in raw_line:
                        if not any(
                            tc["name"] in ("run_command", "manage_task")
                            for tc in state._last_tool_calls
                        ):
                            continue
                    elif b'"PLANNER_RESPONSE"' in raw_line:
                        # Skip large edit_file/write_file/read_file planner turns that carry no
                        # assistant content and no task/focus/step tool calls.
                        has_tool = any(tok in raw_line for tok in _PLANNER_INTERESTING_BYTES)
                        has_content = (
                            b'"content":"' in raw_line and b'"content":""' not in raw_line
                        ) or (
                            b'"content": "' in raw_line and b'"content": ""' not in raw_line
                        )
                        if not has_tool and not has_content:
                            # Still close prior synchronous run_commands & harvest repo path hint
                            self._close_sync_tasks(state)
                            state._last_tool_calls = []
                            sm = _RAW_STEP_BYTES_RE.search(raw_line[:256])
                            if sm:
                                step_num = int(sm.group(1))
                                if step_num > state.latest_step:
                                    state.latest_step = step_num
                            tm = _RAW_TS_BYTES_RE.search(raw_line[:256])
                            if tm:
                                state.latest_timestamp = tm.group(1).decode("ascii", errors="ignore")
                            if sum(state.repo_mentions.values()) < 30:
                                pm = _RAW_PATH_BYTES_RE.search(raw_line[:4096])
                                if pm:
                                    self._record_repo_mentions(
                                        state, pm.group(1).decode("utf-8", errors="ignore")
                                    )
                            continue
                    elif b'"SYSTEM_MESSAGE"' in raw_line:
                        if b"task-" not in raw_line:
                            continue
                    else:
                        continue

                    try:
                        obj = json.loads(raw_line)
                    except Exception:
                        continue
                    self._ingest_entry(state, obj)
                state.byte_offset = fh.tell()
        except OSError:
            pass

    def _close_sync_tasks(self, state: SessionTranscriptState) -> None:
        for t in state.tasks.values():
            if t["status"] == "running" and not t.get("task_id"):
                t["status"] = "done"

    def _record_repo_mentions(self, state: SessionTranscriptState, text: str) -> None:
        for m in _ABS_PATH_RE.findall(text):
            if m.startswith(("/usr/", "/bin/", "/lib/", "/etc/", "/proc/", "/sys/", "/dev/", "/var/", "/tmp/")):
                continue
            repo_root = _find_git_root_fast(m)
            if repo_root:
                state.repo_mentions[repo_root] += 1

    def _mark_task_cancelled(self, state: SessionTranscriptState, task_id: str, ts: str) -> None:
        if not task_id:
            return
        for t in state.tasks.values():
            if t.get("task_id") == task_id or t.get("id") == task_id:
                t["status"] = "cancelled"
                t["updated_at"] = ts

    def _ingest_entry(self, state: SessionTranscriptState, obj: dict[str, Any]) -> None:
        step = obj.get("step_index")
        if isinstance(step, int) and step > state.latest_step:
            state.latest_step = step
        else:
            step = step if isinstance(step, int) else state.latest_step

        ts = obj.get("created_at") or ""
        if ts:
            state.latest_timestamp = ts

        etype = obj.get("type") or ""
        if etype == "PLANNER_RESPONSE":
            self._ingest_planner(state, obj, step, ts)
        elif etype == "GENERIC":
            self._ingest_generic(state, obj, step, ts)
        elif etype == "SYSTEM_MESSAGE":
            self._ingest_system_message(state, obj, step, ts)

    def _ingest_planner(
        self,
        state: SessionTranscriptState,
        obj: dict[str, Any],
        step: int,
        ts: str,
    ) -> None:
        self._close_sync_tasks(state)

        tool_calls = obj.get("tool_calls") or []
        state._last_tool_calls = []
        state._last_planner_step = step

        content_text = (obj.get("content") or "").strip()
        if content_text:
            state.latest_agent_message = content_text[:4000]
            state.latest_agent_message_step = step
            state.latest_agent_message_time = ts

        for idx, tc in enumerate(tool_calls):
            name = tc.get("name") or ""
            args = tc.get("args") or {}
            state._last_tool_calls.append({"name": name, "args": args, "step": step, "idx": idx})

            if name == "update_focus":
                focus = _unquote(args.get("focus", ""))
                if focus:
                    state.focus = focus
                    state.focus_time = ts
            elif name == "update_steps":
                raw_steps = _parse_json_arg(args.get("steps", []))
                if isinstance(raw_steps, list):
                    state.steps = [
                        {
                            "title": str(s.get("title", "")),
                            "status": str(s.get("status", "pending")),
                        }
                        for s in raw_steps
                        if isinstance(s, dict)
                    ]
                    state.steps_time = ts
            elif name == "run_command":
                cmd = _unquote(args.get("CommandLine", ""))
                summary = _unquote(args.get("toolSummary", "")) or (cmd.splitlines()[0][:80] if cmd else "Command")
                is_daemon = str(args.get("IsDaemon", "")).lower() == "true"
                if sum(state.repo_mentions.values()) < 40:
                    self._record_repo_mentions(state, cmd)
                cat = _classify_command(cmd, summary)
                task_key = f"cmd-{step}-{idx}"
                state.tasks[task_key] = {
                    "id": task_key,
                    "step_index": step,
                    "created_at": ts,
                    "updated_at": ts,
                    "summary": summary[:120],
                    "command": cmd[:600],
                    "category": cat,
                    "is_daemon": is_daemon,
                    "status": "running",
                    "exit_code": None,
                    "task_id": "",
                }
                if len(state.tasks) > 120:
                    oldest = sorted(state.tasks.keys(), key=lambda k: state.tasks[k]["step_index"])[:-120]
                    for k in oldest:
                        if state.tasks[k]["status"] != "running":
                            del state.tasks[k]
            elif name in ("edit_file", "write_file"):
                if sum(state.repo_mentions.values()) < 40:
                    fpath = _unquote(args.get("Path", ""))
                    if fpath:
                        self._record_repo_mentions(state, fpath)
            elif name == "manage_task":
                action = _unquote(args.get("Action", "")).lower()
                raw_tid = _unquote(args.get("TaskId", ""))
                if action == "kill" and raw_tid:
                    tm = _TASK_ID_SIMPLE_RE.search(raw_tid)
                    if tm:
                        self._mark_task_cancelled(state, tm.group(1), ts)

    def _ingest_generic(
        self,
        state: SessionTranscriptState,
        obj: dict[str, Any],
        step: int,
        ts: str,
    ) -> None:
        content = obj.get("content") or ""
        if not content:
            return

        # Match this GENERIC step 1-to-1 to the exact tool call in the preceding PLANNER_RESPONSE
        tc: dict[str, Any] | None = None
        if state._last_planner_step >= 0 and state._last_tool_calls:
            tc_idx = step - state._last_planner_step - 1
            if 0 <= tc_idx < len(state._last_tool_calls):
                tc = state._last_tool_calls[tc_idx]

        # 1. manage_task result (e.g., Task ".../task-23" cancelled.)
        if tc is not None and tc["name"] == "manage_task":
            low = content.lower()
            if any(k in low for k in ("cancelled", "canceled", "killed", "not found", "not running")):
                tm = _TASK_ID_SIMPLE_RE.search(content) or _TASK_ID_SIMPLE_RE.search(
                    _unquote((tc.get("args") or {}).get("TaskId", ""))
                )
                if tm:
                    self._mark_task_cancelled(state, tm.group(1), ts)
            return

        # 2. run_command result
        if tc is not None and tc["name"] != "run_command":
            return

        target_task: dict[str, Any] | None = None
        if tc is not None:
            target_task = state.tasks.get(f"cmd-{tc['step']}-{tc['idx']}")
        else:
            for prev_tc in state._last_tool_calls:
                if prev_tc["name"] == "run_command":
                    cand = state.tasks.get(f"cmd-{prev_tc['step']}-{prev_tc['idx']}")
                    if cand and cand["status"] == "running" and not cand.get("task_id"):
                        target_task = cand
                        break

        if not target_task:
            return

        # Prefer structured JSON status/exit_code fields when present on GENERIC entries;
        # fall back to response header (strictly before "Command output:") for minimal fixtures.
        entry_status = str(obj.get("status") or "").strip().upper()
        raw_exit_code = obj.get("exit_code")
        has_structured_exit = isinstance(raw_exit_code, int) and not isinstance(raw_exit_code, bool)

        header_part = content.split("Command output:", 1)[0][:600]
        bg_m = _BG_TASK_HEADER_RE.search(header_part)
        exit_m = _EXIT_CODE_HEADER_RE.search(header_part) or _EXIT_CODE_RE.search(header_part)
        low_hdr = header_part.lower()

        if entry_status == "CANCELED":
            target_task["status"] = "cancelled"
            target_task["updated_at"] = ts
        elif entry_status == "RUNNING":
            target_task["task_id"] = bg_m.group(1) if bg_m else f"task-{step}"
            target_task["status"] = "running"
            target_task["updated_at"] = ts
        elif has_structured_exit or entry_status in ("DONE", "ERROR"):
            if has_structured_exit:
                code = int(raw_exit_code)
            elif exit_m:
                code = int(exit_m.group(1))
            else:
                code = 0 if entry_status == "DONE" else 1
            target_task["exit_code"] = code
            target_task["updated_at"] = ts
            target_task["status"] = "done" if (entry_status != "ERROR" and code == 0) else "failed"
        elif exit_m:
            code = int(exit_m.group(1))
            target_task["exit_code"] = code
            target_task["updated_at"] = ts
            target_task["status"] = "done" if code == 0 else "failed"
        elif bg_m and "completed at:" not in low_hdr:
            target_task["task_id"] = bg_m.group(1)
            target_task["status"] = "running"
            target_task["updated_at"] = ts
        else:
            target_task["status"] = "cancelled" if ("cancel" in low_hdr or "abort" in low_hdr) else "done"
            target_task["updated_at"] = ts

    def _ingest_system_message(
        self,
        state: SessionTranscriptState,
        obj: dict[str, Any],
        step: int,
        ts: str,
    ) -> None:
        content = obj.get("content") or ""
        if not content:
            return

        blocks = re.split(r"(?=\[Message\]\s+timestamp=)", content)
        for blk in blocks:
            tm = _SENDER_TASK_RE.search(blk)
            if not tm:
                continue
            tid = tm.group(1)
            matched = next((t for t in state.tasks.values() if t.get("task_id") == tid), None)
            # Only inspect the system-message envelope before "Command output:" so arbitrary
            # stdout text (e.g., "=== STILL RUNNING ===" or "failed") can never override task state.
            header_part = blk.split("Command output:", 1)[0]
            content_m = re.search(r"\bcontent=([^\r\n]+)", header_part)
            first_line = content_m.group(1).strip().lower() if content_m else header_part[:240].lower()
            low_hdr = header_part[:600].lower()

            if "still running" in first_line:
                if matched:
                    matched["status"] = "running"
                    matched["updated_at"] = ts
                else:
                    cmd_m = re.search(r"still running after \d+s:\s*(.*)", header_part)
                    summary = cmd_m.group(1)[:100] if cmd_m else f"Background {tid}"
                    cat = _classify_command(summary, summary)
                    state.tasks[tid] = {
                        "id": tid,
                        "step_index": step,
                        "created_at": ts,
                        "updated_at": ts,
                        "summary": summary,
                        "command": summary,
                        "category": cat,
                        "is_daemon": False,
                        "status": "running",
                        "exit_code": None,
                        "task_id": tid,
                    }
            elif "finished with result" in first_line or _EXIT_CODE_HEADER_RE.search(header_part):
                exit_m = _EXIT_CODE_HEADER_RE.search(header_part) or _EXIT_CODE_RE.search(header_part)
                code = int(exit_m.group(1)) if exit_m else 0
                if matched:
                    matched["exit_code"] = code
                    matched["updated_at"] = ts
                    matched["status"] = "done" if code == 0 else "failed"
            elif any(
                k in first_line
                for k in ("was canceled", "was cancelled", "cancelled", "canceled", "killed", "terminated", "failed")
            ) or "tool execution was canceled" in low_hdr:
                self._mark_task_cancelled(state, tid, ts)

    def _serialize(self, state: SessionTranscriptState) -> dict[str, Any]:
        running_tasks = sorted(
            (t for t in state.tasks.values() if t["status"] == "running"),
            key=lambda x: x["step_index"],
            reverse=True,
        )
        inferred_repos = [repo for repo, _ in state.repo_mentions.most_common(5)]

        return {
            "session_id": state.session_id,
            "file_size": state.file_size,
            "latest_step": state.latest_step,
            "latest_timestamp": state.latest_timestamp,
            "focus": state.focus,
            "focus_time": state.focus_time,
            "steps": state.steps,
            "steps_time": state.steps_time,
            "latest_agent_message": state.latest_agent_message,
            "latest_agent_message_step": state.latest_agent_message_step,
            "latest_agent_message_time": state.latest_agent_message_time,
            "running_tasks": running_tasks,
            "inferred_repos": inferred_repos,
        }

    def _empty_snapshot(self, session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "file_size": 0,
            "latest_step": -1,
            "latest_timestamp": "",
            "focus": "",
            "focus_time": "",
            "steps": [],
            "steps_time": "",
            "latest_agent_message": "",
            "latest_agent_message_step": -1,
            "latest_agent_message_time": "",
            "running_tasks": [],
            "inferred_repos": [],
        }
