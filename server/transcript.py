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
    r"(^|\s|/|\"|')colab(\s+(status|start|stop|exec|push|pull|logs|ls|kill|run)|_|[-.]|[^\w]*a100|[^\w]*t4|[^\w]*l4)|remote_colab|colab\.research\.google",
    re.I,
)
_CI_RE = re.compile(r"\bgh\s+(pr|run|issue|workflow|checks|api)\b", re.I)
_GIT_RE = re.compile(r"(^|&&|\|\||;|\n)\s*git\s+", re.I)
_EXIT_CODE_RE = re.compile(r"Command exited with code\s+(-?\d+)")
_PYTEST_SUMMARY_RE = re.compile(
    r"=+\s*((?:\d+\s+(?:failed|passed|skipped|xfailed|xpassed|error|errors|warnings?)[,\s]*)+)\s+in\s+[0-9.]+s\s*=+",
    re.I,
)
_BG_TASK_HEADER_RE = re.compile(
    r"^Tool is running as a background task with task id:\s*(?:[0-9a-f-]+/)?(task-\d+)",
    re.I | re.M,
)
_EXIT_CODE_HEADER_RE = re.compile(r"^Command exited with code\s+(-?\d+)", re.M)
_SENDER_TASK_RE = re.compile(r"sender=[0-9a-f-]+/(task-\d+)")
_SENDER_UUID_RE = re.compile(r"sender=([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")
_CONV_ID_RE = re.compile(r"conversationId[\":\s=]+([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", re.I)
_COLAB_SESSION_RE = re.compile(r"colab\s+(status|start|stop|exec|push|pull|logs|kill)\b(?:.*?-s\s+([A-Za-z0-9_.-]+))?", re.I)
_ABS_PATH_RE = re.compile(r"(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){1,8})")
_REPO_ROOT_CACHE: dict[str, str] = {}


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


def _extract_failure_excerpt(text: str) -> str:
    lines = text.splitlines()
    picked: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if any(
            k in s
            for k in (
                "FAILED ",
                "ERROR ",
                "AssertionError",
                "Traceback",
                "Command exited with code",
                "RuntimeError",
                "ModuleNotFoundError",
                "SyntaxError",
                "FAIL:",
                "✗",
                "❌",
            )
        ):
            picked.append(s[:220])
            if len(picked) >= 8:
                break
    if picked:
        return "\n".join(picked)
    # Fallback to last non-empty lines
    tail = [ln.strip()[:220] for ln in lines[-8:] if ln.strip()]
    return "\n".join(tail)


@dataclass
class SessionTranscriptState:
    session_id: str
    path: Path
    tail_bytes: int = 3_000_000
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
    colab_events: list[dict[str, Any]] = field(default_factory=list)
    colab_sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    subagents: dict[str, dict[str, Any]] = field(default_factory=dict)
    subagent_messages: list[dict[str, Any]] = field(default_factory=list)
    file_edits: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    repo_mentions: Counter = field(default_factory=Counter)
    # Track pending tool call from immediate preceding PLANNER_RESPONSE to link with next GENERIC
    _last_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    _last_planner_step: int = -1
    _last_planner_ts: str = ""
    _seen_ids: set[str] = field(default_factory=set)


class TranscriptTailer:
    """High-speed incremental tailer for large (30MB+) Antigravity transcript.jsonl files."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], SessionTranscriptState] = {}
        self._lock = threading.Lock()

    def poll(self, session_id: str, path: Path, tail_bytes: int = 3_000_000) -> dict[str, Any]:
        with self._lock:
            return self._poll_locked(session_id, path, tail_bytes)

    def _poll_locked(self, session_id: str, path: Path, tail_bytes: int = 3_000_000) -> dict[str, Any]:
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
                    # Fast byte-level pre-filter: skip huge GENERIC tool outputs (read_file/list_dir)
                    # unless the previous turn launched a run_command, manage_task, or invoke_subagent
                    if b'"type":"GENERIC"' in raw_line or b'"type": "GENERIC"' in raw_line:
                        if not any(
                            tc["name"] in ("run_command", "manage_task", "invoke_subagent")
                            for tc in state._last_tool_calls
                        ):
                            continue
                    elif (
                        b'"PLANNER_RESPONSE"' not in raw_line
                        and b'"SYSTEM_MESSAGE"' not in raw_line
                        and b'"ERROR_MESSAGE"' not in raw_line
                    ):
                        continue
                    try:
                        obj = json.loads(raw_line)
                    except Exception:
                        continue
                    self._ingest_entry(state, obj)
                state.byte_offset = fh.tell()
        except OSError:
            pass

    def _add_timeline(self, state: SessionTranscriptState, item: dict[str, Any]) -> None:
        item_id = item["id"]
        if item_id in state._seen_ids:
            return
        state._seen_ids.add(item_id)
        state.timeline.append(item)
        if len(state.timeline) > 250:
            state.timeline = state.timeline[-250:]

    def _add_error(self, state: SessionTranscriptState, item: dict[str, Any]) -> None:
        item_id = item["id"]
        if any(e["id"] == item_id for e in state.errors):
            return
        state.errors.append(item)
        if len(state.errors) > 100:
            state.errors = state.errors[-100:]

    def _record_repo_mentions(self, state: SessionTranscriptState, text: str) -> None:
        for m in _ABS_PATH_RE.findall(text):
            if m.startswith(("/usr/", "/bin/", "/lib/", "/etc/", "/proc/", "/sys/", "/dev/", "/var/", "/tmp/")):
                continue
            repo_root = _find_git_root_fast(m)
            if repo_root:
                state.repo_mentions[repo_root] += 1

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
        elif etype == "ERROR_MESSAGE":
            err = (obj.get("error") or "Unknown error").strip()
            item = {
                "id": f"err-{step}",
                "category": "error",
                "severity": "error",
                "title": "Agent / API Error",
                "detail": err[:500],
                "step_index": step,
                "created_at": ts,
            }
            self._add_error(state, item)
            self._add_timeline(state, item)

    def _mark_task_cancelled(self, state: SessionTranscriptState, task_id: str, ts: str) -> None:
        if not task_id:
            return
        for t in state.tasks.values():
            if t.get("task_id") == task_id or t.get("id") == task_id:
                t["status"] = "cancelled"
                t["updated_at"] = ts

    def _ingest_planner(
        self,
        state: SessionTranscriptState,
        obj: dict[str, Any],
        step: int,
        ts: str,
    ) -> None:
        # Any prior synchronous run_command (no background task_id) must have ended before a new planner turn starts.
        for t in state.tasks.values():
            if t["status"] == "running" and not t.get("task_id"):
                t["status"] = "done"

        tool_calls = obj.get("tool_calls") or []
        state._last_tool_calls = []
        state._last_planner_step = step
        state._last_planner_ts = ts

        content_text = (obj.get("content") or "").strip()
        if content_text:
            state.latest_agent_message = content_text[:800]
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
                summary = _unquote(args.get("toolSummary", "")) or cmd.splitlines()[0][:80]
                is_daemon = str(args.get("IsDaemon", "")).lower() == "true"
                self._record_repo_mentions(state, cmd)
                cat = _classify_command(cmd, summary)
                task_key = f"cmd-{step}-{idx}"
                task_obj = {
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
                    "test_summary": "",
                    "output_excerpt": "",
                    "task_id": "",
                }
                state.tasks[task_key] = task_obj
                if len(state.tasks) > 120:
                    # Trim oldest
                    oldest = sorted(state.tasks.keys(), key=lambda k: state.tasks[k]["step_index"])[:-120]
                    for k in oldest:
                        del state.tasks[k]

                if cat == "colab":
                    self._record_colab_event(state, step, ts, summary, cmd, "running", "")

            elif name in ("edit_file", "write_file"):
                fpath = _unquote(args.get("Path", ""))
                if fpath:
                    self._record_repo_mentions(state, fpath)
                    prev = state.file_edits.get(fpath)
                    state.file_edits[fpath] = {
                        "path": fpath,
                        "name": os.path.basename(fpath),
                        "edits": (prev["edits"] + 1) if prev else 1,
                        "last_action": name,
                        "step_index": step,
                        "created_at": ts,
                    }
            elif name == "invoke_subagent":
                role = _unquote(args.get("Role", "")) or "Subagent"
                type_name = _unquote(args.get("TypeName", "")) or "subagent"
                prompt = _unquote(args.get("Prompt", ""))
                pending_key = f"pending-{step}-{idx}"
                state.subagents[pending_key] = {
                    "id": pending_key,
                    "role": role,
                    "type_name": type_name,
                    "prompt": prompt[:300],
                    "run_state": "RUN_STATE_RUNNING",
                    "update_time": ts,
                    "step_index": step,
                }
                self._add_timeline(
                    state,
                    {
                        "id": f"sub-launch-{step}-{idx}",
                        "category": "subagent",
                        "severity": "info",
                        "title": f"Launched subagent: {role} ({type_name})",
                        "detail": prompt[:240],
                        "step_index": step,
                        "created_at": ts,
                    },
                )
            elif name == "manage_task":
                action = _unquote(args.get("Action", "")).lower()
                raw_tid = _unquote(args.get("TaskId", ""))
                if action == "kill" and raw_tid:
                    tm = re.search(r"(task-\d+)", raw_tid)
                    if tm:
                        self._mark_task_cancelled(state, tm.group(1), ts)
            elif name == "schedule":
                prompt = _unquote(args.get("Prompt", ""))
                dur = _unquote(args.get("DurationSeconds", ""))
                cron = _unquote(args.get("CronExpression", ""))
                if _COLAB_RE.search(prompt):
                    self._record_colab_event(
                        state,
                        step,
                        ts,
                        f"Scheduled Colab check ({dur + 's' if dur else cron})",
                        prompt[:300],
                        "scheduled",
                        "",
                    )

    def _record_colab_event(
        self,
        state: SessionTranscriptState,
        step: int,
        ts: str,
        summary: str,
        command: str,
        status: str,
        output_excerpt: str,
    ) -> None:
        m = _COLAB_SESSION_RE.search(command)
        action = (m.group(1).lower() if m else "exec")
        sess_name = (m.group(2) if (m and m.group(2)) else "default")
        evt_id = f"colab-{step}"
        existing = next((e for e in state.colab_events if e["id"] == evt_id), None)
        if existing:
            existing["status"] = status
            if output_excerpt:
                existing["output_excerpt"] = output_excerpt[:500]
        else:
            state.colab_events.append(
                {
                    "id": evt_id,
                    "step_index": step,
                    "created_at": ts,
                    "action": action,
                    "session_name": sess_name,
                    "summary": summary[:140],
                    "command": command[:400],
                    "status": status,
                    "output_excerpt": output_excerpt[:500],
                }
            )
            if len(state.colab_events) > 60:
                state.colab_events = state.colab_events[-60:]

        if status != "scheduled":
            state.colab_sessions[sess_name] = {
                "session_name": sess_name,
                "last_action": action,
                "state": "stopped" if action in ("stop", "kill") else ("error" if status == "failed" else "active"),
                "last_summary": summary[:140],
                "last_output": output_excerpt[:400] if output_excerpt else state.colab_sessions.get(sess_name, {}).get("last_output", ""),
                "step_index": step,
                "updated_at": ts,
            }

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

        # 1. Subagent launch result
        if tc is None or tc["name"] == "invoke_subagent":
            conv_m = _CONV_ID_RE.search(content)
            if conv_m:
                real_cid = conv_m.group(1)
                pending_key = f"pending-{tc['step']}-{tc['idx']}" if tc else ""
                if pending_key and pending_key in state.subagents:
                    info = state.subagents.pop(pending_key)
                    info["id"] = real_cid
                    state.subagents[real_cid] = info
                else:
                    pending_keys = [k for k in state.subagents if k.startswith("pending-")]
                    if pending_keys:
                        pk = sorted(pending_keys)[-1]
                        info = state.subagents.pop(pk)
                        info["id"] = real_cid
                        state.subagents[real_cid] = info
            if tc is not None:
                return

        # 2. manage_task result (e.g., Task ".../task-23" cancelled.)
        if tc is not None and tc["name"] == "manage_task":
            low = content.lower()
            if any(k in low for k in ("cancelled", "canceled", "killed", "not found", "not running")):
                tm = re.search(r"(task-\d+)", content) or re.search(
                    r"(task-\d+)", _unquote((tc.get("args") or {}).get("TaskId", ""))
                )
                if tm:
                    self._mark_task_cancelled(state, tm.group(1), ts)
            return

        # 3. run_command result
        if tc is not None and tc["name"] != "run_command":
            return

        target_task: dict[str, Any] | None = None
        if tc is not None:
            target_task = state.tasks.get(f"cmd-{tc['step']}-{tc['idx']}")
        else:
            # Fallback only when step index mapping was unavailable
            for prev_tc in state._last_tool_calls:
                if prev_tc["name"] == "run_command":
                    cand = state.tasks.get(f"cmd-{prev_tc['step']}-{prev_tc['idx']}")
                    if cand and cand["status"] == "running" and not cand.get("task_id") and not cand.get("output_excerpt"):
                        target_task = cand
                        break

        if not target_task:
            return

        # Only inspect the tool response header (before "Command output:") so stdout text
        # quoting logs/transcripts can never be misclassified as a background task launch.
        header_part = content.split("Command output:", 1)[0][:600]
        bg_m = _BG_TASK_HEADER_RE.search(header_part)
        exit_m = _EXIT_CODE_HEADER_RE.search(header_part) or _EXIT_CODE_RE.search(header_part)
        low_hdr = header_part.lower()

        if exit_m:
            code = int(exit_m.group(1))
            self._finalize_task(state, target_task, code, content, step, ts)
        elif bg_m and "completed at:" not in low_hdr:
            target_task["task_id"] = bg_m.group(1)
            target_task["status"] = "running"
            target_task["updated_at"] = ts
        else:
            # Synchronous tool return without launching a background task (e.g. "Step was canceled")
            target_task["status"] = "cancelled" if ("cancel" in low_hdr or "abort" in low_hdr) else "done"
            target_task["updated_at"] = ts
            target_task["output_excerpt"] = content.strip()[-400:]

    def _finalize_task(
        self,
        state: SessionTranscriptState,
        task: dict[str, Any],
        exit_code: int,
        content: str,
        step: int,
        ts: str,
    ) -> None:
        task["exit_code"] = exit_code
        task["updated_at"] = ts
        excerpt = _extract_failure_excerpt(content) if exit_code != 0 else self._extract_success_excerpt(content)
        task["output_excerpt"] = excerpt[:600]

        pm = _PYTEST_SUMMARY_RE.search(content)
        if pm:
            task["test_summary"] = pm.group(1).strip()

        if exit_code == 0:
            task["status"] = "passed" if task["category"] == "test" else "done"
        else:
            task["status"] = "failed"
            err_item = {
                "id": f"fail-{task['id']}",
                "category": task["category"],
                "severity": "error",
                "title": f"{task['category'].upper()} failed (exit {exit_code}): {task['summary']}",
                "detail": excerpt[:500] or task["command"][:300],
                "step_index": step,
                "created_at": ts,
            }
            self._add_error(state, err_item)
            self._add_timeline(state, err_item)

        if task["category"] == "colab":
            self._record_colab_event(
                state,
                task["step_index"],
                ts,
                task["summary"],
                task["command"],
                task["status"],
                excerpt,
            )
        elif task["category"] == "test" and exit_code == 0:
            self._add_timeline(
                state,
                {
                    "id": f"pass-{task['id']}",
                    "category": "test",
                    "severity": "success",
                    "title": f"Tests passed: {task['summary']}",
                    "detail": task["test_summary"] or excerpt[:240],
                    "step_index": step,
                    "created_at": ts,
                },
            )

    def _extract_success_excerpt(self, content: str) -> str:
        pm = _PYTEST_SUMMARY_RE.search(content)
        if pm:
            return pm.group(0)
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        # Skip boilerplate Created At / Completed At headers
        clean = [
            ln
            for ln in lines
            if not ln.startswith(("Created At:", "Completed At:", "Command output:", "Command exited with code"))
        ]
        return "\n".join(clean[-6:])[:500]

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

        # 1. Background task notification(s) — handle one or multiple [Message] blocks in a SYSTEM_MESSAGE
        blocks = re.split(r"(?=\[Message\]\s+timestamp=)", content)
        handled_task = False
        for blk in blocks:
            tm = _SENDER_TASK_RE.search(blk)
            if not tm:
                continue
            handled_task = True
            tid = tm.group(1)
            matched = next((t for t in state.tasks.values() if t.get("task_id") == tid), None)
            low_blk = blk.lower()
            if "still running" in low_blk:
                if matched:
                    matched["status"] = "running"
                    matched["updated_at"] = ts
                else:
                    cmd_m = re.search(r"still running after \d+s:\s*(.*)", blk)
                    summary = (cmd_m.group(1)[:100] if cmd_m else f"Background {tid}")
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
                        "test_summary": "",
                        "output_excerpt": "Background command still running...",
                        "task_id": tid,
                    }
            elif "finished with result" in low_blk or "command exited with code" in low_blk:
                exit_m = _EXIT_CODE_RE.search(blk)
                code = int(exit_m.group(1)) if exit_m else 0
                if matched:
                    self._finalize_task(state, matched, code, blk, step, ts)
                else:
                    cat = _classify_command(blk[:400], tid)
                    task_obj = {
                        "id": tid,
                        "step_index": step,
                        "created_at": ts,
                        "updated_at": ts,
                        "summary": f"Background {tid}",
                        "command": "",
                        "category": cat,
                        "is_daemon": False,
                        "status": "running",
                        "exit_code": None,
                        "test_summary": "",
                        "output_excerpt": "",
                        "task_id": tid,
                    }
                    state.tasks[tid] = task_obj
                    self._finalize_task(state, task_obj, code, blk, step, ts)
            elif any(k in low_blk for k in ("cancelled", "canceled", "killed", "terminated", "failed")):
                self._mark_task_cancelled(state, tid, ts)
        if handled_task:
            return

        # 2. Subagent message reply
        sm = _SENDER_UUID_RE.search(content)
        if sm:
            sender_id = sm.group(1)
            body_m = re.search(r"content=(.*)</SYSTEM_MESSAGE>", content, re.S)
            body = (body_m.group(1).strip() if body_m else content[-400:])
            role = state.subagents.get(sender_id, {}).get("role") or sender_id[:8]
            msg = {
                "id": f"submsg-{step}",
                "subagent_id": sender_id,
                "role": role,
                "step_index": step,
                "created_at": ts,
                "body": body[:600],
            }
            state.subagent_messages.append(msg)
            if len(state.subagent_messages) > 50:
                state.subagent_messages = state.subagent_messages[-50:]
            if sender_id in state.subagents:
                state.subagents[sender_id]["update_time"] = ts
            self._add_timeline(
                state,
                {
                    "id": f"subreply-{step}",
                    "category": "subagent",
                    "severity": "info",
                    "title": f"Subagent reply: {role}",
                    "detail": body[:300],
                    "step_index": step,
                    "created_at": ts,
                },
            )

    def _serialize(self, state: SessionTranscriptState) -> dict[str, Any]:
        tasks_list = sorted(state.tasks.values(), key=lambda x: x["step_index"], reverse=True)
        tests_list = [t for t in tasks_list if t["category"] == "test"]
        running_tasks = [t for t in tasks_list if t["status"] == "running"]
        edits_list = sorted(state.file_edits.values(), key=lambda x: x["step_index"], reverse=True)[:40]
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
            "tasks": tasks_list[:50],
            "tests": tests_list[:35],
            "running_tasks": running_tasks,
            "colab_sessions": list(state.colab_sessions.values()),
            "colab_events": list(reversed(state.colab_events))[:30],
            "discovered_subagents": {
                k: v for k, v in state.subagents.items() if not k.startswith("pending-")
            },
            "subagent_messages": list(reversed(state.subagent_messages))[:25],
            "file_edits": edits_list,
            "errors": list(reversed(state.errors))[:40],
            "timeline": list(reversed(state.timeline))[:80],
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
            "tasks": [],
            "tests": [],
            "running_tasks": [],
            "colab_sessions": [],
            "colab_events": [],
            "discovered_subagents": {},
            "subagent_messages": [],
            "file_edits": [],
            "errors": [],
            "timeline": [],
            "inferred_repos": [],
        }
