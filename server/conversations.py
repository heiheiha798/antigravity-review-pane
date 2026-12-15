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
_ANNOTATION_CACHE: dict[str, tuple[int, str, bool]] = {}
_SESSIONS_CACHE: tuple[tuple[int, int], list[dict[str, Any]]] | None = None
_SESSION_META_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}
_CHILDREN_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

_PBTXT_TITLE_RE = re.compile(r'title:"((?:[^"\\]|\\.)*)"')
_PBTXT_ARCHIVED_RE = re.compile(r"\barchived:\s*true\b")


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
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    if s.endswith("+00:00"):
        s = s[:-6] + "Z"
    return s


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
        if conv_id is not None:
            rows = conn.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed
                FROM conversation_summaries
                WHERE conversation_id = ?
                """,
                (conv_id,),
            ).fetchall()
        elif parent_id is not None:
            rows = conn.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed
                FROM conversation_summaries
                WHERE parent_conversation_id = ?
                ORDER BY last_modified_time DESC
                LIMIT ?
                """,
                (parent_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed
                FROM conversation_summaries
                WHERE (parent_conversation_id = '' OR parent_conversation_id IS NULL)
                  AND nesting_depth = 0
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


def list_running_child_subagents(
    parent_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Fast SQL-filtered lookup of ONLY currently RUNNING child subagents (zero IO when none running)."""
    if not SUMMARIES_DB_PATH.exists():
        return []
    db_key = _db_version_key()
    cache_k = (f"run:{parent_id}", db_key[0], db_key[1])
    db_rows = _CHILDREN_CACHE.get(cache_k)
    if db_rows is None:
        try:
            conn = sqlite3.connect(f"file:{SUMMARIES_DB_PATH}?mode=ro", uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       status, project_id, agent_name, parent_conversation_id, killed
                FROM conversation_summaries
                WHERE parent_conversation_id = ?
                  AND (UPPER(status) LIKE '%RUNNING%' OR UPPER(status) LIKE '%IN_PROGRESS%')
                ORDER BY last_modified_time DESC
                LIMIT ?
                """,
                (parent_id, limit),
            ).fetchall()
            db_rows = [dict(r) for r in rows]
            conn.close()
        except Exception:
            db_rows = []
        if len(_CHILDREN_CACHE) > 32:
            _CHILDREN_CACHE.clear()
        _CHILDREN_CACHE[cache_k] = db_rows

    if not db_rows:
        return []

    result: list[dict[str, Any]] = []
    for row in db_rows:
        cid = row.get("conversation_id") or ""
        if not cid:
            continue
        tpath = get_transcript_path(cid)
        summary = _read_subagent_tail(tpath)
        role = (row.get("agent_name") or row.get("title") or "").strip()
        if not role:
            ann_title, _ = _read_annotation(cid)
            role = ann_title or summary.get("inferred_role") or f"子 Agent {cid[:8]}"
        result.append(
            {
                "id": cid,
                "role": role,
                "type_name": "",
                "prompt": "",
                "run_state": "RUN_STATE_RUNNING",
                "update_time": _normalize_timestamp(row.get("last_modified_time") or "")
                or summary.get("last_time", ""),
                "step_index": -1,
                "latest_focus": summary.get("latest_focus", ""),
                "latest_output": summary.get("latest_output", ""),
                "last_error": summary.get("last_error", ""),
                "steps_count": summary.get("steps_count", 0),
                "has_transcript": tpath.exists(),
            }
        )
    return result


def _read_subagent_tail(tpath: Path, max_bytes: int = 80_000) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mtime": 0.0,
        "last_time": "",
        "latest_focus": "",
        "latest_output": "",
        "last_error": "",
        "inferred_role": "",
        "steps_count": 0,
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
        out["last_time"] = _mtime_to_iso(st.st_mtime)
        size = st.st_size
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
                if obj.get("created_at"):
                    out["last_time"] = obj["created_at"]
                t = obj.get("type")
                if t == "ERROR_MESSAGE":
                    out["last_error"] = (obj.get("error") or "")[:300]
                elif t == "PLANNER_RESPONSE":
                    content = (obj.get("content") or "").strip()
                    if content:
                        out["latest_output"] = content[:600]
                    for tc in obj.get("tool_calls") or []:
                        name = tc.get("name")
                        args = tc.get("args") or {}
                        if name == "update_focus":
                            out["latest_focus"] = _unquote(args.get("focus", ""))[:160]
                        elif name == "send_message":
                            msg = _unquote(args.get("Message", ""))
                            if msg:
                                out["latest_output"] = msg[:600]
        if len(_SUBAGENT_TAIL_CACHE) > 256:
            _SUBAGENT_TAIL_CACHE.clear()
        _SUBAGENT_TAIL_CACHE[cache_key] = out
    except Exception:
        pass
    return out


def get_subagent_detail(subagent_id: str) -> dict[str, Any]:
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
                    ts = obj.get("created_at", "")
                    if t == "PLANNER_RESPONSE":
                        txt = (obj.get("content") or "").strip()
                        tools = [tc.get("name", "") for tc in (obj.get("tool_calls") or [])]
                        if txt or tools:
                            events.append(
                                {
                                    "step": step,
                                    "time": ts,
                                    "kind": "agent",
                                    "tools": tools,
                                    "text": txt[:1200] if txt else f"调用工具: {', '.join(tools)}",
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
    return s
