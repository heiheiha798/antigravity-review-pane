from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


APP_DATA_DIR = Path(
    os.environ.get(
        "ANTIGRAVITY_APP_DATA_DIR",
        str(Path.home() / ".gemini" / "antigravity"),
    )
).expanduser()

BRAIN_DIR = Path(
    os.environ.get(
        "ANTIGRAVITY_BRAIN_DIR",
        str(APP_DATA_DIR / "brain"),
    )
).expanduser()

ANNOTATIONS_DIR = APP_DATA_DIR / "annotations"
SUMMARIES_DB_PATH = APP_DATA_DIR / "conversation_summaries.db"
SUMMARIES_WAL_PATH = APP_DATA_DIR / "conversation_summaries.db-wal"

_SUBAGENT_TAIL_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_PARENT_INVOCATIONS_CACHE: dict[tuple[str, int, int], dict[str, dict[str, str]]] = {}
_ANNOTATION_CACHE: dict[str, tuple[int, str, bool]] = {}
_SESSIONS_CACHE: tuple[tuple[int, int], list[dict[str, Any]]] | None = None
_SESSION_META_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
_CHILDREN_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

_PBTXT_TITLE_RE = re.compile(r'title:"((?:[^"\\]|\\.)*)"')
_PBTXT_ARCHIVED_RE = re.compile(r"\barchived:\s*true\b")
_CONV_ID_RE = re.compile(r'"conversationId"\s*:\s*"([^"]+)"')
_DSH_MAX_STALE_SEC = 900.0


def get_transcript_path(conversation_id: str) -> Path:
    return BRAIN_DIR / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"


def _db_version_key() -> tuple[int, int]:
    try:
        db_m = SUMMARIES_DB_PATH.stat().st_mtime_ns
    except OSError:
        db_m = 0
    try:
        wal_m = SUMMARIES_WAL_PATH.stat().st_mtime_ns
    except OSError:
        wal_m = 0
    return (db_m, wal_m)


def _read_annotation(conv_id: str) -> tuple[str, bool]:
    """Read custom AGY app title and archived flag from annotations/<id>.pbtxt with mtime cache."""
    path = ANNOTATIONS_DIR / f"{conv_id}.pbtxt"
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return "", False

    cached = _ANNOTATION_CACHE.get(conv_id)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1], cached[2]

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "", False
    title = ""
    m = _PBTXT_TITLE_RE.search(text)
    if m:
        raw = m.group(1)
        try:
            title = json.loads(f'"{raw}"')
        except Exception:
            title = raw
    archived = bool(_PBTXT_ARCHIVED_RE.search(text))
    res_title = title.strip()
    _ANNOTATION_CACHE[conv_id] = (mtime_ns, res_title, archived)
    return res_title, archived


def _normalize_run_state(status: str, mtime: float | None = None) -> str:
    s = (status or "").upper()
    if "RUNNING" in s or "IN_PROGRESS" in s:
        return "RUN_STATE_RUNNING"
    if "CANCELLING" in s:
        return "RUN_STATE_CANCELLING"
    if "IDLE" in s or "DONE" in s:
        return "RUN_STATE_IDLE"
    if mtime and (time.time() - mtime) < 20.0:
        return "RUN_STATE_RUNNING"
    return "RUN_STATE_IDLE"


def _normalize_timestamp(ts: str) -> str:
    s = (ts or "").strip()
    if not s:
        return ""
    # Reject Go zero timestamps (e.g. "0001-01-01 00:00:00+00:00") and pre-epoch dates
    if len(s) >= 4 and s[:4].isdigit() and int(s[:4]) < 1970:
        return ""
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    if s.endswith("+00:00"):
        s = s[:-6] + "Z"
    return s


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Minimal, bounds-safe protobuf wire decoder returning `(field_number, wire_type, value)`."""
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        return []
    data = bytes(buf)
    i = 0
    n = len(data)
    out: list[tuple[int, int, Any]] = []
    while i < n:
        tag = 0
        shift = 0
        while i < n and shift < 64:
            b = data[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        else:
            break
        fnum = tag >> 3
        wtype = tag & 7
        if fnum <= 0:
            break
        if wtype == 0:
            val = 0
            shift = 0
            while i < n and shift < 64:
                b = data[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            else:
                break
            out.append((fnum, 0, val))
        elif wtype == 1:
            if i + 8 > n:
                break
            out.append((fnum, 1, data[i : i + 8]))
            i += 8
        elif wtype == 2:
            ln = 0
            shift = 0
            while i < n and shift < 64:
                b = data[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            else:
                break
            if ln < 0 or i + ln > n:
                break
            out.append((fnum, 2, data[i : i + ln]))
            i += ln
        elif wtype == 5:
            if i + 4 > n:
                break
            out.append((fnum, 5, data[i : i + 4]))
            i += 4
        else:
            break
    return out


def _pb_str(raw: Any) -> str:
    if not isinstance(raw, (bytes, bytearray)):
        return ""
    return raw.decode("utf-8", errors="ignore").strip()


def _parse_raw_summary_meta(raw_summary: Any) -> dict[str, Any]:
    """Extract parent/root/workflow/subagent metadata from `conversation_summaries.raw_summary`.

    Antigravity's `run_workflow` spawns child agents with empty `parent_conversation_id`
    and `nesting_depth = 0` SQL columns, storing the true linkage & role inside the
    protobuf `raw_summary` blob (`field 17`: `6=root_id`, `12.1.{1=parent_id, 2=step,
    3.2=tool_name, 4=role}`). Standard `invoke_subagent` children also carry `17.5`,
    `17.6`, and `17.8.{1=type, 2=role, 12=model}`.
    """
    meta: dict[str, Any] = {}
    if not isinstance(raw_summary, (bytes, bytearray, memoryview)) or not raw_summary:
        return meta
    for fnum, wtype, val in _iter_pb_fields(bytes(raw_summary)):
        if fnum != 17 or wtype != 2:
            continue
        for sf, sw, sv in _iter_pb_fields(val):
            if sf == 5 and sw == 2:
                s = _pb_str(sv)
                if s:
                    meta["parent_id"] = s
            elif sf == 6 and sw == 2:
                s = _pb_str(sv)
                if s:
                    meta["root_id"] = s
            elif sf == 8 and sw == 2:
                for cf, cw, cv in _iter_pb_fields(sv):
                    if cf == 1 and cw == 2:
                        s = _pb_str(cv)
                        if s:
                            meta["sub_type"] = s
                    elif cf == 2 and cw == 2:
                        s = _pb_str(cv)
                        if s:
                            meta["sub_role"] = s
                    elif cf == 12 and cw == 2:
                        s = _pb_str(cv)
                        if s:
                            meta["sub_model"] = s
            elif sf == 12 and sw == 2:
                for wf, ww, wv in _iter_pb_fields(sv):
                    if wf != 1 or ww != 2:
                        continue
                    for af, aw, av in _iter_pb_fields(wv):
                        if af == 1 and aw == 2:
                            s = _pb_str(av)
                            if s:
                                meta["wf_parent_id"] = s
                        elif af == 2 and aw == 0 and isinstance(av, int):
                            meta["wf_step"] = av
                        elif af == 3 and aw == 2:
                            for tf, tw, tv in _iter_pb_fields(av):
                                if tf == 2 and tw == 2:
                                    s = _pb_str(tv)
                                    if s:
                                        meta["wf_tool"] = s
                        elif af == 4 and aw == 2:
                            s = _pb_str(av)
                            if s:
                                meta["wf_role"] = s
    return meta


def _is_child_of_parent(row: dict[str, Any], pb_meta: dict[str, Any], parent_id: str) -> bool:
    cid = str(row.get("conversation_id") or "")
    if not cid or cid == parent_id:
        return False
    if str(row.get("parent_conversation_id") or "") == parent_id:
        return True
    if pb_meta.get("wf_parent_id") == parent_id:
        return True
    if pb_meta.get("parent_id") == parent_id:
        return True
    if pb_meta.get("root_id") == parent_id:
        return True
    return False


def _is_non_root_conversation(row: dict[str, Any], pb_meta: dict[str, Any]) -> bool:
    cid = str(row.get("conversation_id") or "")
    if str(row.get("parent_conversation_id") or "").strip():
        return True
    if pb_meta.get("wf_parent_id") or pb_meta.get("parent_id"):
        return True
    root_id = str(pb_meta.get("root_id") or "").strip()
    if root_id and cid and root_id != cid:
        return True
    return False


def _table_columns(conn: sqlite3.Connection) -> set[str]:
    try:
        return {str(r[1]) for r in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()}
    except Exception:
        return set()


def _query_summaries_db(
    *,
    parent_id: str | None = None,
    conv_id: str | None = None,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Fast read-only SQLite lookup of Antigravity's conversation_summaries.db (~1ms)."""
    if not SUMMARIES_DB_PATH.exists():
        return []
    try:
        conn = sqlite3.connect(
            f"file:{SUMMARIES_DB_PATH}?mode=ro",
            uri=True,
            timeout=1.0,
        )
        conn.row_factory = sqlite3.Row
    except Exception:
        return []

    try:
        cols = _table_columns(conn)
        raw_col = ", raw_summary" if "raw_summary" in cols else ""
        if conv_id is not None:
            rows = conn.execute(
                f"""
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed{raw_col}
                FROM conversation_summaries
                WHERE conversation_id = ?
                """,
                (conv_id,),
            ).fetchall()
        elif parent_id is not None:
            rows = conn.execute(
                f"""
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed{raw_col}
                FROM conversation_summaries
                WHERE parent_conversation_id = ?
                ORDER BY last_modified_time DESC
                LIMIT ?
                """,
                (parent_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed{raw_col}
                FROM conversation_summaries
                WHERE (parent_conversation_id = '' OR parent_conversation_id IS NULL)
                  AND nesting_depth = 0
                  AND COALESCE(agent_name, '') = ''
                ORDER BY last_modified_time DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mtime_to_iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_agy_title(conv_id: str, db_title: str = "") -> str:
    ann_title, _ = _read_annotation(conv_id)
    for cand in (ann_title, db_title):
        if cand and cand.strip():
            return cand.strip()
    return f"会话 {conv_id[:8]}"


def list_sessions(limit: int = 25) -> list[dict[str, Any]]:
    """List top-level AGY sessions directly from local SQLite + annotations (<1ms cached)."""
    global _SESSIONS_CACHE
    db_key = _db_version_key()
    if _SESSIONS_CACHE is not None and _SESSIONS_CACHE[0] == db_key:
        return _SESSIONS_CACHE[1][:limit]

    sessions: list[dict[str, Any]] = []
    db_rows = _query_summaries_db(limit=max(limit * 2, 40))
    for row in db_rows:
        cid = row.get("conversation_id") or ""
        if not cid:
            continue
        pb_meta = _parse_raw_summary_meta(row.get("raw_summary"))
        if _is_non_root_conversation(row, pb_meta):
            continue
        _, archived = _read_annotation(cid)
        if archived:
            continue
        tpath = get_transcript_path(cid)
        try:
            st = tpath.stat()
            size = st.st_size
            mtime = st.st_mtime
        except OSError:
            continue
        db_title = (row.get("title") or row.get("preview") or "").strip()
        sessions.append(
            {
                "id": cid,
                "title": _resolve_agy_title(cid, db_title=db_title),
                "run_state": _normalize_run_state(row.get("status") or "", mtime=mtime),
                "update_time": _normalize_timestamp(row.get("last_modified_time") or "")
                or _mtime_to_iso(mtime),
                "project_id": row.get("project_id") or "",
                "parent_id": "",
                "has_transcript": True,
                "transcript_bytes": size,
                "source": "db",
            }
        )

    sessions.sort(key=lambda s: s.get("update_time") or "", reverse=True)
    _SESSIONS_CACHE = (db_key, sessions)
    return sessions[:limit]


def get_session_meta(conversation_id: str) -> dict[str, Any]:
    tpath = get_transcript_path(conversation_id)
    try:
        st = tpath.stat()
        size = st.st_size
        mtime = st.st_mtime
        mtime_ns = st.st_mtime_ns
    except OSError:
        size = 0
        mtime = 0.0
        mtime_ns = 0

    db_key = _db_version_key()
    cache_key = (conversation_id, db_key[0], db_key[1], mtime_ns, size)
    cached = _SESSION_META_CACHE.get(cache_key)
    if cached is not None:
        return cached

    db_rows = _query_summaries_db(conv_id=conversation_id)
    if db_rows:
        row = db_rows[0]
        db_title = (row.get("title") or row.get("preview") or "").strip()
        meta = {
            "id": conversation_id,
            "title": _resolve_agy_title(conversation_id, db_title=db_title),
            "run_state": _normalize_run_state(row.get("status") or "", mtime=mtime),
            "update_time": _normalize_timestamp(row.get("last_modified_time") or "")
            or (_mtime_to_iso(mtime) if mtime else ""),
            "project_id": row.get("project_id") or "",
            "transcript_bytes": size,
        }
    else:
        meta = {
            "id": conversation_id,
            "title": _resolve_agy_title(conversation_id),
            "run_state": "RUN_STATE_RUNNING" if (mtime and (time.time() - mtime) < 20.0) else "RUN_STATE_IDLE",
            "update_time": _mtime_to_iso(mtime) if mtime else "",
            "project_id": "",
            "transcript_bytes": size,
        }

    if len(_SESSION_META_CACHE) > 64:
        _SESSION_META_CACHE.clear()
    _SESSION_META_CACHE[cache_key] = meta
    return meta


def _clean_prompt_preview(prompt: str, max_len: int = 160) -> str:
    if not prompt:
        return ""
    for line in str(prompt).replace("\r\n", "\n").split("\n"):
        cleaned = " ".join(line.strip().split())
        if cleaned:
            return cleaned[:max_len]
    return ""


def _summarize_agy_tool_call(name: str, args: dict[str, Any]) -> str:
    if not isinstance(args, dict):
        return ""
    if args.get("toolSummary"):
        cand = _unquote(args.get("toolSummary"))
    elif args.get("CommandLine"):
        cand = _unquote(args.get("CommandLine"))
    elif args.get("Path"):
        raw_path = _unquote(args.get("Path"))
        cand = os.path.basename(raw_path.rstrip("/")) or raw_path
    elif args.get("focus"):
        cand = _unquote(args.get("focus"))
    elif args.get("query"):
        cand = _unquote(args.get("query"))
    elif args.get("Prompt"):
        cand = _clean_prompt_preview(_unquote(args.get("Prompt")), max_len=100)
    elif args.get("Role"):
        cand = _unquote(args.get("Role"))
    elif args.get("Description"):
        cand = _unquote(args.get("Description"))
    else:
        cand = ""
    return " ".join(cand.strip().split())[:100]


def _read_parent_subagent_invocations(parent_id: str) -> dict[str, dict[str, str]]:
    """Scan parent transcript.jsonl (mtime+size cached) to map spawned conversationId -> Role/TypeName/Prompt."""
    if not parent_id:
        return {}
    parent_tpath = get_transcript_path(parent_id)
    try:
        st = parent_tpath.stat()
    except OSError:
        return {}

    cache_key = (str(parent_tpath), st.st_mtime_ns, st.st_size)
    cached = _PARENT_INVOCATIONS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    mapping: dict[str, dict[str, str]] = {}
    pending: list[dict[str, str]] = []
    pending_planner_step = -1
    try:
        with parent_tpath.open("rb") as fh:
            for raw_line in fh:
                has_invoke = b'"invoke_subagent"' in raw_line
                has_created = b"Created the following subagent:" in raw_line
                if not has_invoke and not has_created:
                    continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                t = obj.get("type")
                step_idx = obj.get("step_index")
                if t == "PLANNER_RESPONSE" and has_invoke:
                    calls: list[dict[str, str]] = []
                    for tc in obj.get("tool_calls") or []:
                        if tc.get("name") != "invoke_subagent":
                            continue
                        args = tc.get("args") or {}
                        calls.append(
                            {
                                "role": _unquote(args.get("Role", "")).strip(),
                                "type_name": _unquote(args.get("TypeName", "")).strip(),
                                "prompt_preview": _clean_prompt_preview(
                                    _unquote(args.get("Prompt", "")),
                                    max_len=160,
                                ),
                            }
                        )
                    if calls:
                        pending = calls
                        pending_planner_step = step_idx if isinstance(step_idx, int) else -1
                elif t == "GENERIC" and has_created and pending:
                    content = obj.get("content") or ""
                    marker_idx = content.find("Created the following subagent:")
                    if marker_idx < 0:
                        continue
                    # Ignore shell command outputs quoting subagent creation messages
                    cmd_out_idx = content.find("Command output:")
                    if 0 <= cmd_out_idx < marker_idx:
                        continue
                    if (
                        pending_planner_step >= 0
                        and isinstance(step_idx, int)
                        and (step_idx - pending_planner_step) > max(len(pending) + 20, 30)
                    ):
                        pending.clear()
                        continue
                    m = _CONV_ID_RE.search(content, marker_idx)
                    if m:
                        cid = m.group(1).strip()
                        if cid:
                            mapping[cid] = pending.pop(0)
    except Exception:
        pass

    if len(_PARENT_INVOCATIONS_CACHE) > 32:
        _PARENT_INVOCATIONS_CACHE.clear()
    _PARENT_INVOCATIONS_CACHE[cache_key] = mapping
    return mapping


def subagent_sort_key(item: dict[str, Any]) -> tuple[str, str, str]:
    """Deterministic alphabetical sort key for running subagents (prevents reorder jitter)."""
    role = str(item.get("role") or "").strip()
    return (
        role.casefold(),
        role,
        str(item.get("id") or "").casefold(),
    )


def classify_subagent_state(
    raw_status: str,
    *,
    not_fully_idle: bool = False,
    live_bg_tasks: list[dict[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Classify an AGY subagent's live state into `(subagent_state, label, run_state)`.

    States:
    - ``running``: LLM / tool turn is actively executing (`CASCADE_RUN_STATUS_RUNNING`).
    - ``waiting_task``: LLM turn paused (`IDLE`), but live OS `/proc` background `run_command` task(s) are running.
    - ``waiting``: LLM turn paused (`IDLE`) with `not_fully_idle=1` (waiting on schedule/timer, grandchild subagent, or async wakeup).
    - ``cancelling``: cancellation in progress (`CANCELLING`).
    - ``idle``: fully idle / finished.
    """
    s = (raw_status or "").upper()
    if "CANCELLING" in s:
        return ("cancelling", "停止中", "RUN_STATE_CANCELLING")
    if "RUNNING" in s or "IN_PROGRESS" in s:
        return ("running", "运行中", "RUN_STATE_RUNNING")
    if live_bg_tasks:
        return ("waiting_task", "等待后台任务", "RUN_STATE_RUNNING")
    if not_fully_idle:
        return ("waiting", "等待唤醒", "RUN_STATE_RUNNING")
    return ("idle", "空闲", "RUN_STATE_IDLE")


def _query_active_child_rows(
    conn: sqlite3.Connection,
    parent_id: str,
    limit: int,
    extra_cids: list[str] | None = None,
) -> list[dict[str, Any]]:
    cols = _table_columns(conn)
    has_nfi = "not_fully_idle" in cols
    has_raw_summary = "raw_summary" in cols
    nfi_col = ", COALESCE(not_fully_idle, 0) AS not_fully_idle" if has_nfi else ""
    raw_col = ", raw_summary" if has_raw_summary else ""
    active_predicate = (
        "UPPER(status) LIKE '%RUNNING%' OR UPPER(status) LIKE '%IN_PROGRESS%' "
        "OR UPPER(status) LIKE '%CANCELLING%'"
    )
    if has_nfi:
        active_predicate += " OR COALESCE(not_fully_idle, 0) != 0"

    if has_raw_summary:
        # Active rows across the whole DB are tiny (typically 1-20 rows) and include
        # `run_workflow` children whose SQL `parent_conversation_id` is empty and whose
        # true parent/root linkage lives in `raw_summary` field 17.
        rows = conn.execute(
            f"""
            SELECT conversation_id, title, preview, step_count, last_modified_time,
                   status, project_id, agent_name, parent_conversation_id, killed{nfi_col}{raw_col}
            FROM conversation_summaries
            WHERE COALESCE(killed, 0) = 0
              AND ({active_predicate})
            ORDER BY last_modified_time DESC
            """
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT conversation_id, title, preview, step_count, last_modified_time,
                   status, project_id, agent_name, parent_conversation_id, killed{nfi_col}
            FROM conversation_summaries
            WHERE parent_conversation_id = ?
              AND COALESCE(killed, 0) = 0
              AND ({active_predicate})
            ORDER BY last_modified_time DESC
            LIMIT ?
            """,
            (parent_id, limit),
        ).fetchall()

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        d = dict(r)
        raw_blob = d.pop("raw_summary", None)
        pb_meta = _parse_raw_summary_meta(raw_blob) if has_raw_summary else {}
        if has_raw_summary and not _is_child_of_parent(d, pb_meta, parent_id):
            continue
        cid = str(d.get("conversation_id") or "")
        if not cid or cid in seen:
            continue
        d["_pb_meta"] = pb_meta
        seen.add(cid)
        out.append(d)
        if len(out) >= limit:
            break

    missing = [c for c in (extra_cids or []) if c and c not in seen]
    if missing:
        placeholders = ",".join("?" for _ in missing)
        try:
            if has_raw_summary:
                extra_rows = conn.execute(
                    f"""
                    SELECT conversation_id, title, preview, step_count, last_modified_time,
                           status, project_id, agent_name, parent_conversation_id, killed{nfi_col}{raw_col}
                    FROM conversation_summaries
                    WHERE COALESCE(killed, 0) = 0
                      AND conversation_id IN ({placeholders})
                    """,
                    (*missing,),
                ).fetchall()
            else:
                extra_rows = conn.execute(
                    f"""
                    SELECT conversation_id, title, preview, step_count, last_modified_time,
                           status, project_id, agent_name, parent_conversation_id, killed{nfi_col}
                    FROM conversation_summaries
                    WHERE parent_conversation_id = ?
                      AND COALESCE(killed, 0) = 0
                      AND conversation_id IN ({placeholders})
                    """,
                    (parent_id, *missing),
                ).fetchall()
            for r in extra_rows:
                d = dict(r)
                raw_blob = d.pop("raw_summary", None)
                pb_meta = _parse_raw_summary_meta(raw_blob) if has_raw_summary else {}
                if has_raw_summary and not _is_child_of_parent(d, pb_meta, parent_id):
                    continue
                cid = str(d.get("conversation_id") or "")
                if cid and cid not in seen:
                    d["_pb_meta"] = pb_meta
                    seen.add(cid)
                    out.append(d)
        except Exception:
            pass
    return out


def list_running_child_subagents(
    parent_id: str,
    limit: int = 20,
    *,
    live_proc_by_cid: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Fast lookup of ALL active child subagents (running, waiting on background tasks, or waiting for wakeup)."""
    if not SUMMARIES_DB_PATH.exists():
        return []
    if live_proc_by_cid is None:
        try:
            from server.proc_tasks import probe_live_run_command_tasks_by_conversation

            proc_ok, probed = probe_live_run_command_tasks_by_conversation()
            live_proc_by_cid = probed if proc_ok else {}
        except Exception:
            live_proc_by_cid = {}

    extra_proc_cids = sorted(cid for cid, tasks in live_proc_by_cid.items() if cid and tasks)
    db_key = _db_version_key()
    cache_k = (f"run:{parent_id}", db_key[0], db_key[1], tuple(extra_proc_cids))
    db_rows = _CHILDREN_CACHE.get(cache_k)
    if db_rows is None:
        try:
            conn = sqlite3.connect(f"file:{SUMMARIES_DB_PATH}?mode=ro", uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            db_rows = _query_active_child_rows(conn, parent_id, limit, extra_cids=extra_proc_cids)
            conn.close()
        except Exception:
            db_rows = []
        if len(_CHILDREN_CACHE) > 32:
            _CHILDREN_CACHE.clear()
        _CHILDREN_CACHE[cache_k] = db_rows

    if not db_rows:
        return []

    invocations = _read_parent_subagent_invocations(parent_id)
    result: list[dict[str, Any]] = []
    for row in db_rows:
        cid = row.get("conversation_id") or ""
        if not cid:
            continue
        live_bg = live_proc_by_cid.get(cid) or []
        nfi = bool(row.get("not_fully_idle"))
        sub_state, sub_state_label, run_state = classify_subagent_state(
            str(row.get("status") or ""),
            not_fully_idle=nfi,
            live_bg_tasks=live_bg,
        )
        if sub_state == "idle":
            continue
        tpath = get_transcript_path(cid)
        summary = _read_subagent_tail(tpath)
        inv = invocations.get(cid) or {}
        pb_meta = row.get("_pb_meta") if isinstance(row.get("_pb_meta"), dict) else {}
        ann_title, _ = _read_annotation(cid)
        role = (
            inv.get("role")
            or pb_meta.get("wf_role")
            or pb_meta.get("sub_role")
            or ann_title
            or (row.get("title") or "").strip()
            or summary.get("inferred_role")
            or (row.get("agent_name") or "").strip()
            or f"子 Agent {cid[:8]}"
        )
        type_name = (
            inv.get("type_name")
            or pb_meta.get("wf_tool")
            or pb_meta.get("sub_type")
            or (row.get("agent_name") or "").strip()
        )
        prompt_preview = (
            inv.get("prompt_preview")
            or _clean_prompt_preview(str(row.get("preview") or ""))
        )
        model_name = summary.get("model", "") or str(pb_meta.get("sub_model") or "")
        step_idx = int(pb_meta["wf_step"]) if isinstance(pb_meta.get("wf_step"), int) else -1
        update_time = (
            _normalize_timestamp(row.get("last_modified_time") or "")
            or _normalize_timestamp(summary.get("last_time") or "")
        )
        steps_count = max(int(row.get("step_count") or 0), int(summary.get("steps_count") or 0))
        bg_summaries = [
            {
                "task_id": str(t.get("task_id") or ""),
                "pid": int(t.get("pid") or 0),
                "summary": str(t.get("summary") or "")[:120],
            }
            for t in live_bg
        ]
        active_tool = summary.get("active_tool", "")
        active_tool_summary = summary.get("active_tool_summary", "")
        if not active_tool and bg_summaries:
            active_tool = "run_command"
            active_tool_summary = bg_summaries[0]["summary"]
        result.append(
            {
                "id": cid,
                "source": "agy",
                "role": role,
                "type_name": type_name,
                "model": model_name,
                "reasoning_effort": "",
                "prompt": prompt_preview,
                "prompt_preview": prompt_preview,
                "cwd": "",
                "run_state": run_state,
                "subagent_state": sub_state,
                "subagent_state_label": sub_state_label,
                "not_fully_idle": nfi,
                "background_tasks": bg_summaries,
                "update_time": update_time,
                "started_at": _normalize_timestamp(summary.get("started_at") or ""),
                "elapsed_ms": 0,
                "step_index": step_idx,
                "steps_count": steps_count,
                "tool_calls_count": int(summary.get("tool_calls_count") or 0),
                "active_tool": active_tool,
                "active_tool_summary": active_tool_summary,
                "latest_focus": summary.get("latest_focus", ""),
                "latest_output": summary.get("latest_output", ""),
                "last_error": summary.get("last_error", ""),
                "usage": summary.get("usage")
                or {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0},
                "has_transcript": tpath.exists(),
            }
        )
    result.sort(key=subagent_sort_key)
    return result


def _read_subagent_tail(tpath: Path, max_bytes: int = 80_000) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mtime": 0.0,
        "last_time": "",
        "started_at": "",
        "latest_focus": "",
        "latest_output": "",
        "last_error": "",
        "inferred_role": "",
        "steps_count": 0,
        "model": "",
        "active_tool": "",
        "active_tool_summary": "",
        "tool_calls_count": 0,
        "usage": {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0},
    }
    try:
        st = tpath.stat()
    except OSError:
        return out

    cache_key = (str(tpath), st.st_mtime_ns, st.st_size)
    cached = _SUBAGENT_TAIL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        out["mtime"] = st.st_mtime
        mtime_iso = _mtime_to_iso(st.st_mtime)
        out["last_time"] = mtime_iso
        size = st.st_size
        total_in = 0
        total_cache = 0
        total_out = 0
        with tpath.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                fh.readline()
            for raw_line in fh:
                if b'"PLANNER_RESPONSE"' not in raw_line and b'"ERROR_MESSAGE"' not in raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                step = obj.get("step_index")
                if isinstance(step, int) and step + 1 > out["steps_count"]:
                    out["steps_count"] = step + 1
                norm_ts = _normalize_timestamp(obj.get("created_at") or "")
                if norm_ts:
                    if not out["started_at"]:
                        out["started_at"] = norm_ts
                    out["last_time"] = norm_ts
                t = obj.get("type")
                if t == "ERROR_MESSAGE":
                    out["last_error"] = (obj.get("error") or "")[:300]
                elif t == "PLANNER_RESPONSE":
                    model = (obj.get("model") or "").strip()
                    if model:
                        out["model"] = model
                    u = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                    in_tok = int(obj.get("input_tokens") or u.get("input_tokens") or u.get("inputTokens") or 0)
                    cache_tok = int(
                        obj.get("cache_read_tokens") or u.get("cache_read_tokens") or u.get("cacheReadTokens") or 0
                    )
                    out_tok = int(obj.get("output_tokens") or u.get("output_tokens") or u.get("outputTokens") or 0)
                    total_in += in_tok
                    total_cache += cache_tok
                    total_out += out_tok

                    content = (obj.get("content") or "").strip()
                    if content:
                        out["latest_output"] = content[:600]
                    tool_calls = obj.get("tool_calls") or []
                    if tool_calls:
                        out["tool_calls_count"] += len(tool_calls)
                        last_tc = None
                        for tc in tool_calls:
                            name = (tc.get("name") or "").strip()
                            args = tc.get("args") or {}
                            if name == "update_focus":
                                out["latest_focus"] = _unquote(args.get("focus", ""))[:160]
                            elif name == "send_message":
                                msg = _unquote(args.get("Message", ""))
                                if msg:
                                    out["latest_output"] = msg[:600]
                            if name and name != "update_focus":
                                last_tc = (name, args)
                        if last_tc is None:
                            tc0 = tool_calls[-1]
                            last_tc = ((tc0.get("name") or "").strip(), tc0.get("args") or {})
                        out["active_tool"] = last_tc[0]
                        out["active_tool_summary"] = _summarize_agy_tool_call(last_tc[0], last_tc[1])
                    else:
                        out["active_tool"] = ""
                        out["active_tool_summary"] = ""
        if not out["started_at"]:
            out["started_at"] = mtime_iso
        out["usage"] = {
            "input_tokens": total_in,
            "cache_read_tokens": total_cache,
            "output_tokens": total_out,
        }
        if len(_SUBAGENT_TAIL_CACHE) > 256:
            _SUBAGENT_TAIL_CACHE.clear()
        _SUBAGENT_TAIL_CACHE[cache_key] = out
    except Exception:
        pass
    return out


_TELEMETRY_FILE_GLOBS = ("dsh_subagents_*.json", "agent_subagents_*.json")


def _get_dsh_telemetry_dirs(telemetry_dir: Path | None = None) -> list[Path]:
    if telemetry_dir is not None:
        return [Path(telemetry_dir)]
    dirs: list[Path] = []
    for env_key in ("DSH_TELEMETRY_DIR", "AGENT_TELEMETRY_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            cand = Path(override).expanduser()
            if cand not in dirs:
                dirs.append(cand)
    if dirs:
        return dirs
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        dirs.append(Path(data_dir).expanduser() / "dsh-telemetry")
    else:
        dirs.append(APP_DATA_DIR / "plugin_data" / "review-pane" / "dsh-telemetry")
    legacy_dir = APP_DATA_DIR / "review-pane-data"
    if legacy_dir not in dirs:
        dirs.append(legacy_dir)
    return dirs


def _get_dsh_telemetry_dir(telemetry_dir: Path | None = None) -> Path:
    return _get_dsh_telemetry_dirs(telemetry_dir)[0]


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _parse_iso_epoch(ts: str) -> float | None:
    norm = _normalize_timestamp(ts)
    if not norm:
        return None
    try:
        iso = norm[:-1] + "+00:00" if norm.endswith("Z") else norm
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def dsh_telemetry_fingerprint(telemetry_dir: Path | None = None) -> tuple[tuple[str, int, int], ...]:
    entries: list[tuple[str, int, int]] = []
    seen_paths: set[str] = set()
    for tdir in _get_dsh_telemetry_dirs(telemetry_dir):
        try:
            if not tdir.is_dir():
                continue
            for pattern in _TELEMETRY_FILE_GLOBS:
                for fpath in tdir.glob(pattern):
                    key = str(fpath)
                    if key in seen_paths:
                        continue
                    seen_paths.add(key)
                    try:
                        st = fpath.stat()
                        entries.append((key, st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    entries.sort()
    return tuple(entries)


def _iter_live_dsh_payloads(
    telemetry_dir: Path | None = None,
    *,
    prune_dead: bool = True,
) -> list[dict[str, Any]]:
    now = time.time()
    payloads: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    for tdir in _get_dsh_telemetry_dirs(telemetry_dir):
        if not tdir.is_dir():
            continue
        matched: list[Path] = []
        for pattern in _TELEMETRY_FILE_GLOBS:
            matched.extend(tdir.glob(pattern))
        for fpath in sorted(matched):
            fkey = str(fpath.resolve()) if fpath.exists() else str(fpath)
            if fkey in seen_files:
                continue
            seen_files.add(fkey)
            try:
                raw = fpath.read_text(encoding="utf-8", errors="ignore")
                payload = json.loads(raw)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            try:
                pid = int(payload.get("pid") or 0)
            except (TypeError, ValueError):
                pid = 0
            if not _is_pid_alive(pid):
                if prune_dead:
                    try:
                        fpath.unlink(missing_ok=True)
                    except OSError:
                        pass
                continue
            updated_epoch = _parse_iso_epoch(str(payload.get("updated_at") or ""))
            if updated_epoch is not None and (now - updated_epoch) > _DSH_MAX_STALE_SEC:
                continue
            is_cli_file = fpath.name.startswith("agent_subagents_") or payload.get("source") == "cli"
            annotated = dict(payload)
            annotated["_telemetry_source"] = "cli" if is_cli_file else "dsh"
            payloads.append(annotated)
    return payloads


def _resolve_session_source(payload: dict[str, Any], sess: dict[str, Any]) -> str:
    explicit = str(sess.get("source") or "").strip().lower()
    if explicit in ("cli", "dsh"):
        return explicit
    p_src = str(payload.get("_telemetry_source") or payload.get("source") or "").strip().lower()
    if p_src == "cli":
        return "cli"
    if sess.get("adapter") and str(sess.get("adapter")).strip().lower() != "dsh":
        return "cli"
    return "dsh"


def list_running_dsh_subagents(telemetry_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read live DSH and generic CLI agent telemetry files and return normalized running subagents."""
    result: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for payload in _iter_live_dsh_payloads(telemetry_dir=telemetry_dir, prune_dead=True):
        default_model = str(payload.get("model") or "").strip()
        default_effort = str(payload.get("reasoning_effort") or "").strip()
        default_updated = str(payload.get("updated_at") or "").strip()
        default_adapter = str(payload.get("adapter") or "").strip()
        default_adapter_label = str(payload.get("adapter_label") or "").strip()
        for s in payload.get("sessions") or []:
            if not isinstance(s, dict):
                continue
            if str(s.get("status") or "").lower() != "running":
                continue
            sid = str(s.get("session_id") or "").strip()
            if not sid:
                continue
            src = _resolve_session_source(payload, s)
            prefix = "cli" if src == "cli" else "dsh"
            full_id = f"{prefix}:{sid}"
            if full_id in seen_ids:
                continue
            seen_ids.add(full_id)
            active_tool = str(s.get("active_tool") or "").strip()
            active_tool_summary = str(s.get("active_tool_summary") or "").strip()
            latest_focus = (
                f"{active_tool}: {active_tool_summary}"
                if (active_tool and active_tool_summary)
                else active_tool
            )
            raw_usage = s.get("usage") if isinstance(s.get("usage"), dict) else {}
            usage = {
                "input_tokens": int(raw_usage.get("inputTokens") or raw_usage.get("input_tokens") or 0),
                "output_tokens": int(raw_usage.get("outputTokens") or raw_usage.get("output_tokens") or 0),
                "cache_read_tokens": int(
                    raw_usage.get("cacheReadTokens") or raw_usage.get("cache_read_tokens") or 0
                ),
            }
            latest_output = str(s.get("latest_output") or "")[:600]
            prompt_preview = _clean_prompt_preview(str(s.get("prompt_preview") or ""), max_len=160)
            if src == "cli":
                adapter = str(s.get("adapter") or default_adapter or "cli").strip()
                adapter_label = str(s.get("adapter_label") or default_adapter_label or adapter).strip()
                role = str(s.get("role") or "").strip() or f"{adapter_label} {sid[-8:]}"
                type_name = adapter
            else:
                adapter = "dsh"
                adapter_label = str(
                    s.get("adapter_label") or default_adapter_label or "DeepSeek Harness"
                ).strip()
                role = str(s.get("role") or "").strip() or f"{adapter_label} {sid[-8:]}"
                type_name = "dsh"
            item: dict[str, Any] = {
                "id": full_id,
                "source": src,
                "role": role,
                "type_name": type_name,
                "model": str(s.get("model") or default_model).strip(),
                "reasoning_effort": str(s.get("reasoning_effort") or default_effort).strip(),
                "prompt": prompt_preview,
                "prompt_preview": prompt_preview,
                "cwd": str(s.get("cwd") or "").strip(),
                "run_state": "RUN_STATE_RUNNING",
                "subagent_state": "running",
                "subagent_state_label": "运行中",
                "background_tasks": [],
                "update_time": _normalize_timestamp(str(s.get("updated_at") or default_updated)),
                "started_at": _normalize_timestamp(str(s.get("started_at") or "")),
                "elapsed_ms": int(s.get("elapsed_ms") or 0),
                "step_index": -1,
                "steps_count": int(s.get("steps") or 0),
                "tool_calls_count": int(s.get("tool_calls_count") or 0),
                "active_tool": active_tool,
                "active_tool_summary": active_tool_summary,
                "latest_focus": latest_focus,
                "latest_output": latest_output,
                "last_error": "",
                "usage": usage,
                "has_transcript": bool(s.get("recent_events") or latest_output),
            }
            item["adapter"] = adapter
            item["adapter_label"] = adapter_label
            result.append(item)
    result.sort(key=subagent_sort_key)
    return result


def get_dsh_subagent_detail(
    subagent_id: str,
    telemetry_dir: Path | None = None,
) -> dict[str, Any]:
    if subagent_id.startswith("cli:"):
        expected_source: str | None = "cli"
        target_sid = subagent_id[4:]
    elif subagent_id.startswith("dsh:"):
        expected_source = "dsh"
        target_sid = subagent_id[4:]
    else:
        expected_source = None
        target_sid = subagent_id

    for payload in _iter_live_dsh_payloads(telemetry_dir=telemetry_dir, prune_dead=False):
        default_model = str(payload.get("model") or "").strip()
        default_effort = str(payload.get("reasoning_effort") or "").strip()
        default_updated = str(payload.get("updated_at") or "").strip()
        default_adapter = str(payload.get("adapter") or "").strip()
        default_adapter_label = str(payload.get("adapter_label") or "").strip()
        for s in payload.get("sessions") or []:
            if not isinstance(s, dict):
                continue
            if str(s.get("session_id") or "").strip() != target_sid:
                continue
            src = _resolve_session_source(payload, s)
            if expected_source is not None and src != expected_source:
                continue
            status = str(s.get("status") or "").lower()
            prefix = "cli" if src == "cli" else "dsh"
            adapter = str(s.get("adapter") or default_adapter or ("cli" if src == "cli" else "dsh")).strip()
            adapter_label = str(
                s.get("adapter_label")
                or default_adapter_label
                or (adapter if src == "cli" else "DeepSeek Harness")
            ).strip()
            default_title = f"{adapter_label} {target_sid[-8:]}"
            meta: dict[str, Any] = {
                "id": f"{prefix}:{target_sid}",
                "title": str(s.get("role") or "").strip() or default_title,
                "run_state": "RUN_STATE_RUNNING" if status == "running" else "RUN_STATE_IDLE",
                "update_time": _normalize_timestamp(str(s.get("updated_at") or default_updated)),
                "project_id": "",
                "transcript_bytes": 0,
                "source": src,
                "model": str(s.get("model") or default_model).strip(),
                "reasoning_effort": str(s.get("reasoning_effort") or default_effort).strip(),
                "cwd": str(s.get("cwd") or "").strip(),
            }
            if src == "cli":
                meta["adapter"] = adapter
                meta["adapter_label"] = adapter_label
            events: list[dict[str, Any]] = []
            for ev in s.get("recent_events") or []:
                if not isinstance(ev, dict):
                    continue
                tools = [str(t) for t in (ev.get("tools") or []) if t]
                text = str(ev.get("text") or "").strip()
                if not text and tools:
                    text = f"调用工具: {', '.join(tools)}"
                events.append(
                    {
                        "step": int(ev.get("step") or 0),
                        "time": _normalize_timestamp(str(ev.get("time") or "")),
                        "kind": str(ev.get("kind") or "agent"),
                        "tools": tools,
                        "text": text[:1200],
                    }
                )
            if not events and s.get("latest_output"):
                events.append(
                    {
                        "step": int(s.get("steps") or 0),
                        "time": meta["update_time"],
                        "kind": "agent",
                        "tools": [],
                        "text": str(s.get("latest_output") or "")[:1200],
                    }
                )
            return {
                "meta": meta,
                "events": events[-30:],
            }
    fallback_source = expected_source or "dsh"
    fallback_prefix = "CLI Agent" if fallback_source == "cli" else "DeepSeek Harness"
    return {
        "meta": {
            "id": subagent_id,
            "title": f"{fallback_prefix} {target_sid[-8:]}" if target_sid else f"{fallback_prefix} Subagent",
            "run_state": "RUN_STATE_IDLE",
            "update_time": "",
            "project_id": "",
            "transcript_bytes": 0,
            "source": fallback_source,
        },
        "events": [],
    }


def get_subagent_detail(
    subagent_id: str,
    telemetry_dir: Path | None = None,
) -> dict[str, Any]:
    if subagent_id.startswith("dsh:") or subagent_id.startswith("cli:"):
        return get_dsh_subagent_detail(subagent_id, telemetry_dir=telemetry_dir)

    tpath = get_transcript_path(subagent_id)
    meta = get_session_meta(subagent_id)
    events: list[dict[str, Any]] = []
    if tpath.exists():
        try:
            size = tpath.stat().st_size
            with tpath.open("rb") as fh:
                if size > 250_000:
                    fh.seek(size - 250_000)
                    fh.readline()
                for raw_line in fh:
                    if b'"PLANNER_RESPONSE"' not in raw_line and b'"ERROR_MESSAGE"' not in raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line)
                    except Exception:
                        continue
                    t = obj.get("type")
                    step = obj.get("step_index", 0)
                    ts = _normalize_timestamp(obj.get("created_at", ""))
                    if t == "PLANNER_RESPONSE":
                        txt = (obj.get("content") or "").strip()
                        tool_calls = obj.get("tool_calls") or []
                        tools = [tc.get("name", "") for tc in tool_calls if tc.get("name")]
                        if txt or tools:
                            if not txt and tool_calls:
                                summaries = []
                                for tc in tool_calls:
                                    tname = (tc.get("name") or "").strip()
                                    tsum = _summarize_agy_tool_call(tname, tc.get("args") or {})
                                    summaries.append(f"{tname}: {tsum}" if tsum else tname)
                                fallback_txt = " | ".join(summaries)
                            else:
                                fallback_txt = f"调用工具: {', '.join(tools)}"
                            events.append(
                                {
                                    "step": step,
                                    "time": ts,
                                    "kind": "tool" if (tools and not txt) else "agent",
                                    "tools": tools,
                                    "text": txt[:1200] if txt else fallback_txt[:1200],
                                }
                            )
                    elif t == "ERROR_MESSAGE":
                        events.append(
                            {
                                "step": step,
                                "time": ts,
                                "kind": "error",
                                "tools": [],
                                "text": (obj.get("error") or "")[:800],
                            }
                        )
        except Exception:
            pass
    return {
        "meta": meta,
        "events": events[-30:],
    }


def _unquote(val: Any) -> str:
    if not isinstance(val, str):
        return str(val) if val is not None else ""
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return str(json.loads(s))
        except Exception:
            return s[1:-1]
    # Compact transcript.jsonl may truncate long JSON-encoded string args without the closing quote
    if s.startswith('"'):
        s = s[1:]
        s = s.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
    return s
