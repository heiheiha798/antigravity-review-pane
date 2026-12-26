from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from server.agent_registry import load_adapters, probe_adapter
from server.colab_auth import COLAB_AUTH_MANAGER, ensure_colab_bin_wrapper
from server.colab_info import (
    COLAB_KEEPALIVE,
    COLAB_POLLER,
    get_live_colab_sessions,
    invalidate_colab_cli_options_cache,
    probe_colab_sessions_telemetry,
    stop_colab_session,
)
from server.colab_setup import COLAB_SETUP_MANAGER
from server.conversations import (
    dsh_telemetry_fingerprint,
    get_session_meta,
    get_subagent_detail,
    get_transcript_path,
    list_running_child_subagents,
    list_running_dsh_subagents,
    list_sessions,
    subagent_sort_key,
)
from server.dsh_setup import DSH_SETUP_MANAGER
from server.fleet import FLEET_MANAGER
from server.git_info import (
    discover_repos,
    get_commit_file_diff,
    get_commit_files,
    get_file_diff,
    get_git_status,
)
from server.github_info import get_cached_github_data, get_github_data
from server.local_gpu import LOCAL_GPU_MANAGER
from server.pr_state import PRStateTracker
from server.proc_tasks import (
    probe_live_run_command_tasks_by_conversation,
    proc_tasks_fingerprint,
)
from server.self_update import SelfUpdateManager
from server.state import ReviewStateStore
from server.transcript import TranscriptTailer


ROOT_DIR = Path(__file__).resolve().parent.parent
SIDECAR_HTML_PATH = ROOT_DIR / "dist" / "sidecar.html"


def get_ui_hash() -> int:
    override = os.environ.get("REVIEW_PANE_SIDECAR_HTML", "").strip()
    path = Path(override).expanduser() if override else SIDECAR_HTML_PATH
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0

_DATA_DIR = os.environ.get(
    "REVIEW_PANE_DATA_DIR",
    str(Path.home() / ".gemini" / "antigravity" / "plugin_data" / "review-pane"),
)
STORE = ReviewStateStore(_DATA_DIR)
TAILER = TranscriptTailer()
PR_STATE_TRACKER = PRStateTracker(store=STORE)
def _on_colab_installed() -> None:
    try:
        ensure_colab_bin_wrapper()
    except Exception:
        pass
    invalidate_colab_cli_options_cache()
    COLAB_AUTH_MANAGER.invalidate_cache()


try:
    ensure_colab_bin_wrapper()
except Exception:
    pass
COLAB_SETUP_MANAGER.set_on_installed(_on_colab_installed)
SELF_UPDATE_MANAGER = SelfUpdateManager(ROOT_DIR, STORE.data_dir)
_LAST_INGESTED_GH_TS: dict[str, str] = {}
_PERF_LOCK = threading.Lock()
_PERF_LOG_PATH = STORE.data_dir / "rpc_perf.log"


def _feed_pr_state_from_github(gh_data: dict[str, Any] | None) -> None:
    if not isinstance(gh_data, dict) or not gh_data.get("ok"):
        return
    slug = str(gh_data.get("repo_slug") or "").strip()
    fetched_at = str(gh_data.get("fetched_at") or "").strip()
    if not slug:
        return
    if fetched_at and _LAST_INGESTED_GH_TS.get(slug) == fetched_at:
        return
    PR_STATE_TRACKER.ingest_github_snapshot(gh_data)
    if fetched_at:
        _LAST_INGESTED_GH_TS[slug] = fetched_at


def log_perf(event: str, ms: float, extra: str = "") -> None:
    try:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {event} {ms:.2f}ms {extra}\n"
        with _PERF_LOCK:
            if _PERF_LOG_PATH.exists() and _PERF_LOG_PATH.stat().st_size > 200_000:
                _PERF_LOG_PATH.write_text("", encoding="utf-8")
            with _PERF_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:
        pass


def _resolve_session_and_repo(
    session_id: str | None,
    repo_path: str | None,
    tail_bytes: int = 6_000_000,
    workspace_paths: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], str, dict[str, Any]]:
    sessions = list_sessions(limit=25)
    active_sid = (
        (session_id or "").strip()
        or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
        or (STORE.get_pref("last_session_id") or "").strip()
    )
    session_ids = {s["id"] for s in sessions}
    if active_sid and active_sid not in session_ids:
        if not get_transcript_path(active_sid).exists():
            active_sid = ""
    if not active_sid and sessions:
        active_sid = sessions[0]["id"]

    transcript_data = (
        TAILER.poll(active_sid, get_transcript_path(active_sid), tail_bytes=tail_bytes)
        if active_sid
        else TAILER._empty_snapshot("")
    )

    inferred_repos = transcript_data.get("inferred_repos") or []
    ws_paths = [p for p in (workspace_paths or []) if p and os.path.isdir(p)]
    extra_discovery = [*inferred_repos, *ws_paths]
    repos = discover_repos(extra_paths=extra_discovery)
    repo_paths = {r["path"] for r in repos}

    # Resolve repo strictly scoped to this session:
    # 1) explicit selection -> 2) per-session saved pref -> 3) session's inferred_repos -> 4) host workspace repo -> 5) first repo
    per_session_repo = (STORE.get_pref(f"repo:{active_sid}") or "").strip() if active_sid else ""
    active_repo = (repo_path or "").strip() or per_session_repo
    if active_repo and not os.path.isdir(active_repo):
        active_repo = ""
    if not active_repo:
        if inferred_repos:
            active_repo = inferred_repos[0]
        else:
            for wp in ws_paths:
                try:
                    resolved_wp = str(Path(wp).resolve())
                except OSError:
                    continue
                if resolved_wp in repo_paths:
                    active_repo = resolved_wp
                    break
            if not active_repo and repos:
                active_repo = repos[0]["path"]
    if active_repo and active_repo not in repo_paths and os.path.isdir(active_repo):
        repos = discover_repos(extra_paths=[active_repo, *extra_discovery])

    return sessions, active_sid, repos, active_repo, transcript_data


def _merge_running_tasks_with_subagents(
    active_sid: str,
    main_tasks: list[dict[str, Any]],
    running_subagents: list[dict[str, Any]],
    live_proc_by_cid: dict[str, list[dict[str, Any]]] | None,
    *,
    proc_authoritative: bool,
) -> list[dict[str, Any]]:
    """Combine main-session tasks with live `/proc` background tasks from active child subagents."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()

    for raw in main_tasks:
        t = dict(raw)
        t["owner_scope"] = "main"
        t["subagent_id"] = ""
        t["subagent_role"] = ""
        t["subagent_state"] = ""
        key = ("main", "", str(t.get("id") or t.get("task_id") or ""), int(t.get("pid") or 0))
        if key in seen:
            continue
        seen.add(key)
        merged.append(t)

    if not proc_authoritative or not live_proc_by_cid or not running_subagents:
        return merged

    state_rank = {"waiting_task": 0, "running": 1, "waiting": 2, "cancelling": 3}
    child_subs: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for sub in running_subagents:
        if sub.get("source") != "agy":
            continue
        cid = str(sub.get("id") or "").strip()
        if not cid or cid == active_sid or cid in seen_cids:
            continue
        seen_cids.add(cid)
        child_subs.append(sub)

    child_subs.sort(
        key=lambda s: (
            state_rank.get(str(s.get("subagent_state") or ""), 9),
            str(s.get("role") or ""),
            str(s.get("id") or ""),
        )
    )

    for sub in child_subs:
        cid = str(sub.get("id") or "").strip()
        sub_tasks = list(live_proc_by_cid.get(cid) or [])
        if not sub_tasks:
            continue
        role = str(sub.get("role") or f"子 Agent {cid[:8]}").strip()
        sub_state = str(sub.get("subagent_state") or "").strip()
        sub_tasks.sort(
            key=lambda t: (
                -1 if t.get("step_index") is None else int(t.get("step_index")),
                int(t.get("pid") or 0),
            ),
            reverse=True,
        )
        for raw in sub_tasks:
            t = dict(raw)
            t["owner_scope"] = "subagent"
            t["subagent_id"] = cid
            t["subagent_role"] = role
            t["subagent_state"] = sub_state
            key = ("subagent", cid, str(t.get("id") or t.get("task_id") or ""), int(t.get("pid") or 0))
            if key in seen:
                continue
            seen.add(key)
            merged.append(t)

    return merged


def build_local_snapshot(
    session_id: str | None = None,
    repo_path: str | None = None,
    tail_mb: int = 6,
    fast_cold_bytes: int | None = None,
    workspace_paths: list[str] | None = None,
) -> dict[str, Any]:
    tail_bytes = fast_cold_bytes if fast_cold_bytes else max(1, min(int(tail_mb), 16)) * 1_000_000
    sessions, active_sid, repos, active_repo, transcript_data = _resolve_session_and_repo(
        session_id,
        repo_path,
        tail_bytes=tail_bytes,
        workspace_paths=workspace_paths,
    )

    session_meta = get_session_meta(active_sid) if active_sid else {}
    proc_authoritative, live_proc_by_cid = probe_live_run_command_tasks_by_conversation()
    agy_subagents = (
        list_running_child_subagents(
            active_sid,
            limit=20,
            live_proc_by_cid=live_proc_by_cid if proc_authoritative else {},
        )
        if active_sid
        else []
    )
    dsh_subagents = list_running_dsh_subagents()
    running_subagents = sorted(
        [*agy_subagents, *dsh_subagents],
        key=subagent_sort_key,
    )
    git_data = get_git_status(active_repo) if active_repo else {"ok": False, "files": [], "recent_commits": []}
    live_colab = get_live_colab_sessions(
        blocking_cli_probe=False,
        on_cli_ready=lambda: ENGINE.trigger_refresh(),
    )
    local_gpu = LOCAL_GPU_MANAGER.get_state()
    fleet_state = FLEET_MANAGER.get_snapshot()
    dsh_setup = DSH_SETUP_MANAGER.get_state()
    colab_setup = COLAB_SETUP_MANAGER.get_state()
    colab_auth = COLAB_AUTH_MANAGER.get_state(
        blocking=False,
        on_ready=lambda: ENGINE.trigger_refresh(),
    )
    try:
        cli_adapters = [probe_adapter(spec) for spec in load_adapters().values()]
    except Exception:
        cli_adapters = []
    gh_cached, gh_stale = get_cached_github_data(active_repo, store=STORE) if active_repo else (None, True)
    if gh_cached is not None:
        _feed_pr_state_from_github(gh_cached)
    watermark = STORE.get_watermark(active_sid) if active_sid else None

    main_proc_tasks = list(live_proc_by_cid.get(active_sid, [])) if (proc_authoritative and active_sid) else []
    base_main_tasks = main_proc_tasks if (proc_authoritative and active_sid) else transcript_data["running_tasks"]
    running_tasks = _merge_running_tasks_with_subagents(
        active_sid,
        base_main_tasks,
        running_subagents,
        live_proc_by_cid if proc_authoritative else None,
        proc_authoritative=proc_authoritative,
    )

    wm_step = watermark["last_reviewed_step"] if watermark else -1
    unread_running = sum(
        1
        for t in running_tasks
        if t.get("owner_scope", "main") == "main" and t.get("step_index", 0) > wm_step
    )

    return {
        "ui_hash": get_ui_hash(),
        "sessions": sessions,
        "active_session_id": active_sid,
        "session_meta": session_meta,
        "repos": repos,
        "active_repo_path": active_repo,
        "transcript": {
            "file_size": transcript_data["file_size"],
            "latest_step": transcript_data["latest_step"],
            "latest_timestamp": transcript_data["latest_timestamp"],
            "focus": transcript_data["focus"],
            "focus_time": transcript_data["focus_time"],
            "steps": transcript_data["steps"],
            "latest_agent_message": transcript_data.get("latest_agent_message", ""),
            "latest_agent_message_step": transcript_data.get("latest_agent_message_step", -1),
            "latest_agent_message_time": transcript_data.get("latest_agent_message_time", ""),
            "running_tasks": running_tasks,
            "inferred_repos": transcript_data["inferred_repos"],
        },
        "local_gpu": local_gpu,
        "fleet": fleet_state,
        "dsh_setup": dsh_setup,
        "colab_setup": colab_setup,
        "colab_auth": colab_auth,
        "cli_adapters": cli_adapters,
        "plugin_update": SELF_UPDATE_MANAGER.get_state(on_change=lambda: ENGINE.trigger_refresh()),
        "colab_live": live_colab,
        "colab_poller": COLAB_POLLER.get_state(),
        "colab_keepalive": COLAB_KEEPALIVE.get_state(),
        "github_cached": gh_cached,
        "github_stale": gh_stale,
        "subagents": running_subagents,
        "git": git_data,
        "watermark": watermark,
        "counts": {
            "running_tasks": len(running_tasks),
            "running_subagents": len(running_subagents),
            "unread_timeline": unread_running,
            "dirty_files": git_data.get("dirty_count", 0) if git_data.get("ok") else 0,
            "live_colab_sessions": live_colab.get("active_count", 0),
            "occupied_colab_sessions": live_colab.get("occupied_count", 0),
            "idle_colab_sessions": live_colab.get("idle_count", 0),
            "held_local_gpus": local_gpu.get("held_count", 0),
            "leased_local_gpus": local_gpu.get("leased_count", 0),
            "pending_rehold_local_gpus": local_gpu.get("pending_rehold_count", 0),
            "idle_local_gpus": local_gpu.get("idle_count", 0),
        },
    }


def _snapshot_fingerprint(snap: dict[str, Any]) -> str:
    sig = {
        "ui": snap.get("ui_hash"),
        "sid": snap.get("active_session_id"),
        "repo": snap.get("active_repo_path"),
        "run": (snap.get("session_meta") or {}).get("run_state"),
        "step": (snap.get("transcript") or {}).get("latest_step"),
        "fsize": (snap.get("transcript") or {}).get("file_size"),
        "focus": (snap.get("transcript") or {}).get("focus"),
        "steps": (snap.get("transcript") or {}).get("steps"),
        "msg": (
            (snap.get("transcript") or {}).get("latest_agent_message_step"),
            len((snap.get("transcript") or {}).get("latest_agent_message") or ""),
        ),
        "git": (
            (snap.get("git") or {}).get("branch"),
            (snap.get("git") or {}).get("dirty_count"),
            (snap.get("git") or {}).get("total_additions"),
            (snap.get("git") or {}).get("total_deletions"),
            ((snap.get("git") or {}).get("recent_commits") or [{}])[0].get("hash"),
        ),
        "local_gpu": (
            (snap.get("local_gpu") or {}).get("ok"),
            (snap.get("local_gpu") or {}).get("total_gpus"),
            (snap.get("local_gpu") or {}).get("held_count"),
            (snap.get("local_gpu") or {}).get("leased_count"),
            (snap.get("local_gpu") or {}).get("pending_rehold_count"),
            (snap.get("local_gpu") or {}).get("idle_count"),
            (snap.get("local_gpu") or {}).get("hidden_busy_count"),
            (snap.get("local_gpu") or {}).get("max_hold_cards"),
            [
                (
                    g.get("index"),
                    g.get("status"),
                    g.get("memory_used_mib"),
                    g.get("memory_free_mib"),
                    g.get("utilization_gpu"),
                    g.get("external_app_count"),
                    (g.get("holder") or {}).get("pid"),
                    (g.get("holder") or {}).get("mib"),
                    (g.get("holder") or {}).get("leased_to"),
                    g.get("numa_node"),
                    (g.get("lease") or {}).get("workload_class"),
                    bool((g.get("lease") or {}).get("draining")),
                )
                for g in ((snap.get("local_gpu") or {}).get("visible_gpus") or [])
            ],
            (snap.get("local_gpu") or {}).get("waiter_count"),
            [
                (
                    w.get("waiter_id"),
                    w.get("label"),
                    w.get("waiting_reason"),
                    w.get("waiting_detail"),
                )
                for w in ((snap.get("local_gpu") or {}).get("waiters") or [])
            ],
        ),
        "fleet": sorted(
            (
                nid,
                n.get("enabled"),
                n.get("ssh_master"),
                n.get("remote_gpu_state"),
                n.get("remote_gpu_error"),
                tuple(
                    (
                        l.get("gpu_index"),
                        l.get("lease_id"),
                        l.get("label"),
                        l.get("owner_pid"),
                        l.get("acquired_at") or l.get("started_at"),
                    )
                    for l in (n.get("external_gpu_leases") or [])
                ),
                tuple(
                    (h.get("gpu_index"), h.get("pid"), h.get("mib"), h.get("started_at"))
                    for h in (n.get("external_gpu_holders") or [])
                ),
                tuple(
                    (p.get("gpu_index"), p.get("owner_pid"), p.get("label"), p.get("started_at"))
                    for p in (n.get("external_gpu_pending_reholds") or [])
                ),
                ((n.get("pools") or {}).get("cpu_build") or {}).get("running"),
                ((n.get("pools") or {}).get("cpu_build") or {}).get("queued"),
                ((n.get("pools") or {}).get("gpu_exec") or {}).get("running"),
                ((n.get("pools") or {}).get("gpu_exec") or {}).get("queued"),
                tuple(
                    (j.get("id"), j.get("pool"), j.get("status"), j.get("label"))
                    for j in (n.get("active_jobs") or [])
                ),
            )
            for nid, n in ((snap.get("fleet") or {}).get("nodes") or {}).items()
        ),
        "colab": (
            (snap.get("colab_live") or {}).get("active_count"),
            (snap.get("colab_live") or {}).get("occupied_count"),
            (snap.get("colab_live") or {}).get("idle_count"),
            [
                (
                    s.get("name"),
                    bool(s.get("running")),
                    s.get("usage_status"),
                    bool(s.get("in_use")),
                    s.get("in_use_reason"),
                    s.get("busy_detail"),
                    (s.get("lock_holder") or {}).get("pid"),
                    (s.get("lock_holder") or {}).get("started_at"),
                    s.get("gpu_memory_used_mib"),
                    s.get("gpu_utilization"),
                    s.get("active_processes"),
                    s.get("active_process_summary"),
                    s.get("telemetry_probed_at"),
                )
                for s in ((snap.get("colab_live") or {}).get("active_sessions") or [])
            ],
            ((snap.get("colab_live") or {}).get("cli_options") or {}).get("gpu_candidates"),
            (snap.get("colab_poller") or {}).get("status"),
            (snap.get("colab_poller") or {}).get("error_kind"),
            (snap.get("colab_poller") or {}).get("attempt"),
            (snap.get("colab_poller") or {}).get("updated_at"),
            (snap.get("colab_keepalive") or {}).get("enabled"),
            (snap.get("colab_keepalive") or {}).get("interval_sec"),
            (snap.get("colab_keepalive") or {}).get("total_pings"),
            (snap.get("colab_keepalive") or {}).get("updated_at"),
            sorted(
                (
                    k,
                    v.get("last_status"),
                    v.get("ping_count"),
                    v.get("last_error"),
                )
                for k, v in ((snap.get("colab_keepalive") or {}).get("sessions") or {}).items()
            ),
        ),
        "plugin_update": (
            (snap.get("plugin_update") or {}).get("current_version"),
            (snap.get("plugin_update") or {}).get("latest_tag"),
            (snap.get("plugin_update") or {}).get("update_available"),
            (snap.get("plugin_update") or {}).get("updating"),
        ),
        "gh": (snap.get("github_cached") or {}).get("fetched_at"),
        "wm": snap.get("watermark"),
        "counts": snap.get("counts"),
        "tasks": [
            (
                t.get("id"),
                t.get("task_id"),
                t.get("pid"),
                t.get("status"),
                t.get("step_index"),
                t.get("owner_scope"),
                t.get("subagent_id"),
                t.get("subagent_role"),
                t.get("subagent_state"),
            )
            for t in ((snap.get("transcript") or {}).get("running_tasks") or [])
        ],
        "subs": [
            (
                s.get("id"),
                s.get("source"),
                s.get("role"),
                s.get("run_state"),
                s.get("subagent_state"),
                tuple((bt.get("task_id"), bt.get("pid")) for bt in (s.get("background_tasks") or [])),
                s.get("steps_count"),
                s.get("tool_calls_count"),
                s.get("active_tool"),
                s.get("active_tool_summary"),
                s.get("latest_focus"),
                s.get("update_time"),
                len(s.get("latest_output") or ""),
                (s.get("usage") or {}).get("cache_read_tokens"),
                (s.get("usage") or {}).get("input_tokens"),
            )
            for s in (snap.get("subagents") or [])
        ],
        "dsh_fp": dsh_telemetry_fingerprint(),
        "dsh_setup": (
            (snap.get("dsh_setup") or {}).get("installed"),
            (snap.get("dsh_setup") or {}).get("configured"),
            (snap.get("dsh_setup") or {}).get("dsh_version"),
            (snap.get("dsh_setup") or {}).get("node_version"),
            (snap.get("dsh_setup") or {}).get("configured_provider"),
            (snap.get("dsh_setup") or {}).get("configured_model"),
            (snap.get("dsh_setup") or {}).get("install_state"),
            (snap.get("dsh_setup") or {}).get("install_step"),
            (snap.get("dsh_setup") or {}).get("install_message"),
            (snap.get("dsh_setup") or {}).get("install_error"),
            len((snap.get("dsh_setup") or {}).get("install_log") or []),
            (snap.get("dsh_setup") or {}).get("updated_at"),
        ),
        "colab_setup": (
            (snap.get("colab_setup") or {}).get("installed"),
            (snap.get("colab_setup") or {}).get("colab_bin"),
            (snap.get("colab_setup") or {}).get("colab_version"),
            (snap.get("colab_setup") or {}).get("install_state"),
            (snap.get("colab_setup") or {}).get("install_step"),
            (snap.get("colab_setup") or {}).get("install_message"),
            (snap.get("colab_setup") or {}).get("install_error"),
            len((snap.get("colab_setup") or {}).get("install_log") or []),
            (snap.get("colab_setup") or {}).get("updated_at"),
        ),
        "colab_auth": (
            (snap.get("colab_auth") or {}).get("installed"),
            (snap.get("colab_auth") or {}).get("authenticated"),
            (snap.get("colab_auth") or {}).get("storage"),
            (snap.get("colab_auth") or {}).get("keyring_locked"),
            (snap.get("colab_auth") or {}).get("auth_state"),
            (snap.get("colab_auth") or {}).get("auth_url"),
            (snap.get("colab_auth") or {}).get("auth_message"),
            (snap.get("colab_auth") or {}).get("auth_error"),
            (snap.get("colab_auth") or {}).get("auth_warning"),
            (snap.get("colab_auth") or {}).get("account"),
            (snap.get("colab_auth") or {}).get("usage_summary"),
            (snap.get("colab_auth") or {}).get("updated_at"),
        ),
        "cli_adapters": [
            (
                a.get("id"),
                a.get("label"),
                bool(a.get("installed")),
                a.get("default_model"),
                a.get("output_format"),
                a.get("resolved_binary"),
                a.get("source"),
            )
            for a in (snap.get("cli_adapters") or [])
        ],
        "sess_n": [(s.get("id"), s.get("run_state"), s.get("title")) for s in (snap.get("sessions") or [])[:8]],
    }
    raw = json.dumps(sig, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


class BackgroundSnapshotEngine:
    """Pre-warms and continuously refreshes active snapshots & GitHub cache off the request path."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._active_targets: dict[tuple[str, str, int], float] = {("", "", 6): time.monotonic()}
        # key -> (snap_dict, rev, fingerprint, preencoded_json_bytes, unchanged_json_bytes, transcript_mtime_ns, dsh_fp, proc_fp)
        self._hot: dict[
            tuple[str, str, int],
            tuple[
                dict[str, Any],
                int,
                str,
                bytes,
                bytes,
                int,
                tuple[tuple[str, int, int], ...],
                tuple[tuple[str, str, int, int], ...],
            ],
        ] = {}
        self._rev_counter = 0
        self._gh_inflight: set[str] = set()
        self._last_disk_save: dict[str, float] = {}
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        COLAB_KEEPALIVE.start(on_change=self.trigger_refresh)
        FLEET_MANAGER.start(store=STORE, on_change=self.trigger_refresh)
        threading.Thread(target=self._loop, name="review-pane-warmer", daemon=True).start()

    def stop(self) -> None:
        FLEET_MANAGER.stop()
        COLAB_KEEPALIVE.stop()
        COLAB_POLLER.stop()
        PR_STATE_TRACKER.stop()
        LOCAL_GPU_MANAGER.stop_watchdog()
        self._started = False

    def _cache_key_str(self, key: tuple[str, str, int]) -> str:
        return f"{key[0]}|{key[1]}|{key[2]}"

    def _transcript_stat(self, sid: str) -> tuple[int, int]:
        if not sid:
            return 0, 0
        try:
            st = get_transcript_path(sid).stat()
            return st.st_size, st.st_mtime_ns
        except OSError:
            return 0, 0

    def _touch_target(self, key: tuple[str, str, int]) -> None:
        now = time.monotonic()
        self._active_targets[key] = now
        # Prune inactive targets older than 30s (always keep at least 1)
        if len(self._active_targets) > 1:
            stale = [k for k, ts in self._active_targets.items() if (now - ts) > 30.0 and k != key]
            for k in stale:
                del self._active_targets[k]

    def _store_hot(
        self,
        key: tuple[str, str, int],
        snap: dict[str, Any],
        persist: bool = True,
    ) -> tuple[dict[str, Any], bytes]:
        fp = _snapshot_fingerprint(snap)
        resolved_sid = snap.get("active_session_id") or ""
        _, t_mtime_ns = self._transcript_stat(resolved_sid)
        dsh_fp = dsh_telemetry_fingerprint()
        proc_fp = proc_tasks_fingerprint(resolved_sid) if resolved_sid else ()
        changed = False
        with self._lock:
            prev = self._hot.get(key)
            if prev is not None and prev[2] == fp:
                rev = prev[1]
                encoded = prev[3]
                unchanged_bytes = prev[4]
                snap["revision"] = rev
            else:
                changed = True
                self._rev_counter += 1
                rev = self._rev_counter
                snap["revision"] = rev
                encoded = json.dumps(snap, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                unchanged_bytes = f'{{"unchanged":true,"revision":{rev}}}'.encode("ascii")
            entry = (snap, rev, fp, encoded, unchanged_bytes, t_mtime_ns, dsh_fp, proc_fp)
            self._hot[key] = entry
            resolved_repo = snap.get("active_repo_path") or ""
            for alias in (
                (resolved_sid, resolved_repo, key[2]),
                (resolved_sid, "", key[2]),
                ("", "", key[2]),
            ):
                if alias != key:
                    self._hot[alias] = entry
        if persist and changed:
            now_s = time.time()
            ck = self._cache_key_str(key)
            if (now_s - self._last_disk_save.get(ck, 0.0)) >= 25.0:
                self._last_disk_save[ck] = now_s
                STORE.save_cached_snapshot(ck, snap)
                if key != ("", "", 6):
                    STORE.save_cached_snapshot("||6", snap)
        return snap, encoded

    def trigger_refresh(
        self,
        session_id: str | None = None,
        repo_path: str | None = None,
        tail_mb: int = 6,
    ) -> None:
        key = ((session_id or "").strip(), (repo_path or "").strip(), int(tail_mb))
        with self._lock:
            self._touch_target(key)
        self._wake.set()

    def trigger_github_refresh(self, repo_path: str) -> None:
        if not repo_path or not os.path.isdir(repo_path):
            return
        with self._lock:
            if repo_path in self._gh_inflight:
                return
            self._gh_inflight.add(repo_path)

        def _worker() -> None:
            try:
                data = get_github_data(repo_path=repo_path, force=True, store=STORE)
                _feed_pr_state_from_github(data)
                self._wake.set()
            finally:
                with self._lock:
                    self._gh_inflight.discard(repo_path)

        threading.Thread(target=_worker, name="review-pane-gh", daemon=True).start()

    def invalidate_and_refresh_now_bytes(
        self,
        session_id: str | None = None,
        repo_path: str | None = None,
        tail_mb: int = 6,
    ) -> bytes:
        key = ((session_id or "").strip(), (repo_path or "").strip(), int(tail_mb))
        with self._lock:
            self._touch_target(key)
        snap = build_local_snapshot(session_id=key[0] or None, repo_path=key[1] or None, tail_mb=key[2])
        _, encoded = self._store_hot(key, snap, persist=True)
        return encoded

    def get_instant_bytes(
        self,
        session_id: str | None = None,
        repo_path: str | None = None,
        tail_mb: int = 6,
        last_revision: int | None = None,
    ) -> bytes:
        key = ((session_id or "").strip(), (repo_path or "").strip(), int(tail_mb))
        with self._lock:
            self._touch_target(key)
            hot = self._hot.get(key)

        if hot is not None:
            snap, rev, _, encoded, unchanged_bytes, cached_mtime_ns, cached_dsh_fp, cached_proc_fp = hot
            # Instant stat check (~0.005ms): if transcript.jsonl, DSH telemetry, or live /proc
            # tasks changed, perform an immediate incremental refresh instead of waiting for _loop().
            active_sid = snap.get("active_session_id") or key[0]
            needs_refresh = dsh_telemetry_fingerprint() != cached_dsh_fp
            if not needs_refresh and active_sid:
                if proc_tasks_fingerprint(active_sid) != cached_proc_fp:
                    needs_refresh = True
            if not needs_refresh and active_sid:
                cur_size, cur_mtime_ns = self._transcript_stat(active_sid)
                cached_size = (snap.get("transcript") or {}).get("file_size", 0)
                if cur_size != cached_size or cur_mtime_ns != cached_mtime_ns:
                    needs_refresh = True
            if needs_refresh:
                fresh = build_local_snapshot(
                    session_id=key[0] or None,
                    repo_path=key[1] or None,
                    tail_mb=key[2],
                )
                fresh, encoded = self._store_hot(key, fresh, persist=True)
                if fresh.get("github_stale") and fresh.get("active_repo_path"):
                    self.trigger_github_refresh(fresh["active_repo_path"])
                if last_revision is not None and int(last_revision) == fresh.get("revision"):
                    return f'{{"unchanged":true,"revision":{fresh["revision"]}}}'.encode("ascii")
                return encoded
            if last_revision is not None and int(last_revision) == rev:
                return unchanged_bytes
            if snap.get("github_stale") and snap.get("active_repo_path"):
                self.trigger_github_refresh(snap["active_repo_path"])
            return encoded

        disk = STORE.get_cached_snapshot(self._cache_key_str(key))
        if disk is None and key[0]:
            disk = STORE.get_cached_snapshot(f"{key[0]}||{key[2]}")
        if disk is None and key == ("", "", 6):
            disk = STORE.get_cached_snapshot("||6")
        if disk is not None:
            snap, _ = disk
            sid = snap.get("active_session_id") or ""
            snap["ui_hash"] = get_ui_hash()
            snap["local_gpu"] = LOCAL_GPU_MANAGER.get_state()
            snap["fleet"] = FLEET_MANAGER.get_snapshot()
            snap["dsh_setup"] = DSH_SETUP_MANAGER.get_state()
            snap["colab_setup"] = COLAB_SETUP_MANAGER.get_state()
            snap["plugin_update"] = SELF_UPDATE_MANAGER.get_state(on_change=self.trigger_refresh)
            snap["colab_live"] = get_live_colab_sessions(
                blocking_cli_probe=False,
                on_cli_ready=self.trigger_refresh,
            )
            snap["colab_poller"] = COLAB_POLLER.get_state()
            snap["colab_keepalive"] = COLAB_KEEPALIVE.get_state()
            snap["counts"]["live_colab_sessions"] = snap["colab_live"].get("active_count", 0)
            snap["counts"]["occupied_colab_sessions"] = snap["colab_live"].get("occupied_count", 0)
            snap["counts"]["idle_colab_sessions"] = snap["colab_live"].get("idle_count", 0)
            snap["counts"]["held_local_gpus"] = snap["local_gpu"].get("held_count", 0)
            snap["counts"]["leased_local_gpus"] = snap["local_gpu"].get("leased_count", 0)
            snap["counts"]["pending_rehold_local_gpus"] = snap["local_gpu"].get("pending_rehold_count", 0)
            snap["counts"]["idle_local_gpus"] = snap["local_gpu"].get("idle_count", 0)
            if sid:
                snap["watermark"] = STORE.get_watermark(sid)
                proc_ok, live_proc_by_cid = probe_live_run_command_tasks_by_conversation()
                agy_subs = list_running_child_subagents(
                    sid,
                    limit=20,
                    live_proc_by_cid=live_proc_by_cid if proc_ok else {},
                )
                dsh_subs = list_running_dsh_subagents()
                refreshed_subs = sorted([*agy_subs, *dsh_subs], key=subagent_sort_key)
                snap["subagents"] = refreshed_subs
                snap["counts"]["running_subagents"] = len(refreshed_subs)
                if isinstance(snap.get("transcript"), dict):
                    if proc_ok:
                        main_tasks = list(live_proc_by_cid.get(sid, []))
                        merged_tasks = _merge_running_tasks_with_subagents(
                            sid,
                            main_tasks,
                            refreshed_subs,
                            live_proc_by_cid,
                            proc_authoritative=True,
                        )
                    else:
                        # Drop stale cached subagent tasks when /proc is unavailable.
                        cached_main = [
                            dict(t)
                            for t in (snap["transcript"].get("running_tasks") or [])
                            if t.get("owner_scope", "main") == "main"
                        ]
                        merged_tasks = _merge_running_tasks_with_subagents(
                            sid,
                            cached_main,
                            [],
                            None,
                            proc_authoritative=False,
                        )
                    snap["transcript"]["running_tasks"] = merged_tasks
                    snap["counts"]["running_tasks"] = len(merged_tasks)
                    wm_step = (snap["watermark"] or {}).get("last_reviewed_step", -1)
                    snap["counts"]["unread_timeline"] = sum(
                        1
                        for t in merged_tasks
                        if t.get("owner_scope", "main") == "main" and t.get("step_index", 0) > wm_step
                    )
            repo = snap.get("active_repo_path") or ""
            if repo:
                gh_cached, gh_stale = get_cached_github_data(repo, store=STORE)
                if gh_cached is not None:
                    snap["github_cached"] = gh_cached
                    snap["github_stale"] = gh_stale
                if gh_stale:
                    self.trigger_github_refresh(repo)
            snap["from_disk_cache"] = True
            _, encoded = self._store_hot(key, snap, persist=False)
            self._wake.set()
            return encoded

        snap = build_local_snapshot(
            session_id=key[0] or None,
            repo_path=key[1] or None,
            tail_mb=key[2],
            fast_cold_bytes=512_000,
        )
        stored, encoded = self._store_hot(key, snap, persist=True)
        if stored.get("active_repo_path") and stored.get("github_stale"):
            self.trigger_github_refresh(stored["active_repo_path"])
        self._wake.set()
        return encoded

    def _loop(self) -> None:
        while True:
            with self._lock:
                keys = list(self._active_targets.keys())
            for key in keys:
                try:
                    snap = build_local_snapshot(
                        session_id=key[0] or None,
                        repo_path=key[1] or None,
                        tail_mb=key[2],
                    )
                    self._store_hot(key, snap, persist=True)
                    repo = snap.get("active_repo_path") or ""
                    if repo and snap.get("github_stale"):
                        self.trigger_github_refresh(repo)
                except Exception:
                    pass
            self._wake.wait(timeout=1.5)
            self._wake.clear()


ENGINE = BackgroundSnapshotEngine()


# --- Direct API action handlers (called by Sidecar HTTP server) ---
def _action_poll(args: dict[str, Any]) -> bytes:
    sid = args.get("session_id")
    repo = args.get("repo_path")
    tail_mb = int(args.get("tail_mb") or 6)
    last_rev = args.get("last_revision")
    if args.get("force"):
        LOCAL_GPU_MANAGER.invalidate_cache()
        DSH_SETUP_MANAGER.invalidate_cache()
        COLAB_SETUP_MANAGER.invalidate_cache()
        invalidate_colab_cli_options_cache()
        return ENGINE.invalidate_and_refresh_now_bytes(session_id=sid, repo_path=repo, tail_mb=tail_mb)
    return ENGINE.get_instant_bytes(
        session_id=sid,
        repo_path=repo,
        tail_mb=tail_mb,
        last_revision=last_rev,
    )


def _action_github(args: dict[str, Any]) -> dict[str, Any]:
    repo = str(args.get("repo_path") or "")
    force = bool(args.get("force", False))
    if not force:
        cached, is_stale = get_cached_github_data(repo, store=STORE)
        if cached is not None:
            if is_stale:
                ENGINE.trigger_github_refresh(repo)
            return cached
        ENGINE.trigger_github_refresh(repo)
        return {
            "ok": True,
            "loading": True,
            "repo_path": repo,
            "prs": [],
            "issues": [],
            "runs": [],
            "errors": [],
        }
    data = get_github_data(repo_path=repo, force=True, store=STORE)
    _feed_pr_state_from_github(data)
    ENGINE.trigger_refresh()
    return data


def _action_mark_reviewed(args: dict[str, Any]) -> dict[str, Any]:
    sid = str(args.get("session_id") or "")
    wm = STORE.set_watermark(
        session_id=sid,
        last_reviewed_step=int(args.get("step_index") or 0),
        last_reviewed_at=args.get("timestamp"),
    )
    ENGINE.trigger_refresh(session_id=sid)
    return {"ok": True, "watermark": wm}


def _action_clear_watermark(args: dict[str, Any]) -> dict[str, Any]:
    sid = str(args.get("session_id") or "")
    STORE.clear_watermark(sid)
    ENGINE.trigger_refresh(session_id=sid)
    return {"ok": True}


def _action_save_prefs(args: dict[str, Any]) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    repo = args.get("repo_path")
    if sid and repo is not None:
        STORE.set_pref(f"repo:{sid}", str(repo).strip())
    elif sid and args.get("persist_global_session"):
        STORE.set_pref("last_session_id", sid)
    ENGINE.trigger_refresh(
        session_id=sid or None,
        repo_path=str(repo).strip() if repo is not None else None,
    )
    return {"ok": True}


def _action_report_perf(args: dict[str, Any]) -> dict[str, Any]:
    log_perf(
        "client/boot",
        float(args.get("total_ms") or 0),
        f"js={args.get('js_ms')}ms connect={args.get('connect_ms')}ms data={args.get('data_ms')}ms render={args.get('render_ms')}ms src={args.get('source')}",
    )
    return {"ok": True}


def _action_colab_poll_start(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_POLLER.start(
        gpu=str(args.get("gpu") or ""),
        session_name=str(args.get("session_name") or ""),
        high_mem=bool(args.get("high_mem", False)),
        interval_sec=float(args.get("interval_sec") or 60.0),
        on_change=ENGINE.trigger_refresh,
    )


def _action_colab_poll_stop(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_POLLER.stop(on_change=ENGINE.trigger_refresh)


def _action_colab_stop(args: dict[str, Any]) -> dict[str, Any]:
    res = stop_colab_session(str(args.get("session_name") or ""))
    ENGINE.trigger_refresh()
    return res


def _action_colab_probe_telemetry(args: dict[str, Any]) -> dict[str, Any]:
    return probe_colab_sessions_telemetry(
        str(args.get("session_name") or ""),
        on_change=ENGINE.trigger_refresh,
    )


def _action_colab_keepalive_start(args: dict[str, Any]) -> dict[str, Any]:
    raw_interval = args.get("interval_sec")
    if raw_interval is None or raw_interval == "":
        return COLAB_KEEPALIVE.start(on_change=ENGINE.trigger_refresh)
    return COLAB_KEEPALIVE.start(interval_sec=raw_interval, on_change=ENGINE.trigger_refresh)


def _action_colab_keepalive_stop(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_KEEPALIVE.stop(on_change=ENGINE.trigger_refresh)


def _action_local_gpu_hold(args: dict[str, Any]) -> dict[str, Any]:
    raw_idx = args.get("gpu_index")
    if raw_idx is None or raw_idx == "":
        return {"ok": False, "error": "Missing gpu_index"}
    try:
        gpu_index = int(raw_idx)
    except (ValueError, TypeError):
        return {"ok": False, "error": f"Invalid gpu_index: {raw_idx!r}"}
    raw_mib = args.get("hold_mib")
    hold_mib: int | None = None
    if raw_mib is not None and raw_mib != "":
        try:
            hold_mib = int(raw_mib)
        except (ValueError, TypeError):
            return {"ok": False, "error": f"Invalid hold_mib: {raw_mib!r}"}
    return LOCAL_GPU_MANAGER.hold_gpu(
        gpu_index=gpu_index,
        hold_mib=hold_mib,
        on_change=ENGINE.trigger_refresh,
    )


def _action_local_gpu_release(args: dict[str, Any]) -> dict[str, Any]:
    raw_idx = args.get("gpu_index")
    if raw_idx is None or raw_idx == "":
        return {"ok": False, "error": "Missing gpu_index"}
    try:
        gpu_index = int(raw_idx)
    except (ValueError, TypeError):
        return {"ok": False, "error": f"Invalid gpu_index: {raw_idx!r}"}
    force = bool(args.get("force", False))
    kill_processes = bool(args.get("kill_processes", False))
    return LOCAL_GPU_MANAGER.release_gpu(
        gpu_index=gpu_index,
        force=force,
        kill_processes=kill_processes,
        on_change=ENGINE.trigger_refresh,
    )


def _action_local_gpu_release_all(args: dict[str, Any]) -> dict[str, Any]:
    include_leases = bool(args.get("include_leases", False))
    kill_processes = bool(args.get("kill_processes", False))
    return LOCAL_GPU_MANAGER.release_all(
        include_leases=include_leases,
        kill_processes=kill_processes,
        on_change=ENGINE.trigger_refresh,
    )


def _action_local_gpu_refresh(args: dict[str, Any]) -> dict[str, Any]:
    st = LOCAL_GPU_MANAGER.get_state(force=True)
    ENGINE.trigger_refresh()
    return {"ok": True, "state": st}


def _action_local_gpu_release_lease(args: dict[str, Any]) -> dict[str, Any]:
    lease_id = str(args.get("lease_id") or "").strip()
    kill_processes = bool(args.get("kill_processes", False))
    return LOCAL_GPU_MANAGER.release_lease(
        lease_id=lease_id,
        kill_processes=kill_processes,
        on_change=ENGINE.trigger_refresh,
    )


def _action_dsh_setup_status(args: dict[str, Any]) -> dict[str, Any]:
    force = bool(args.get("force", True))
    st = DSH_SETUP_MANAGER.get_state(force=force)
    if force:
        ENGINE.trigger_refresh()
    return {"ok": True, "state": st}


def _action_dsh_setup_install(args: dict[str, Any]) -> dict[str, Any]:
    return DSH_SETUP_MANAGER.start_install(
        force=bool(args.get("force", False)),
        config_only=bool(args.get("config_only", False)),
        on_change=ENGINE.trigger_refresh,
    )


def _action_dsh_setup_dismiss(args: dict[str, Any]) -> dict[str, Any]:
    st = DSH_SETUP_MANAGER.dismiss_banner(on_change=ENGINE.trigger_refresh)
    return {"ok": True, "state": st}


def _action_colab_setup_status(args: dict[str, Any]) -> dict[str, Any]:
    force = bool(args.get("force", True))
    if force:
        invalidate_colab_cli_options_cache()
        COLAB_AUTH_MANAGER.invalidate_cache()
    st = COLAB_SETUP_MANAGER.get_state(force=force)
    if force:
        ENGINE.trigger_refresh()
    return {"ok": True, "state": st}


def _action_colab_setup_install(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_SETUP_MANAGER.start_install(
        force=bool(args.get("force", False)),
        on_change=ENGINE.trigger_refresh,
    )


def _action_colab_setup_dismiss(args: dict[str, Any]) -> dict[str, Any]:
    st = COLAB_SETUP_MANAGER.dismiss_banner(on_change=ENGINE.trigger_refresh)
    return {"ok": True, "state": st}


def _action_colab_auth_status(args: dict[str, Any]) -> dict[str, Any]:
    force = bool(args.get("force", True))
    st = COLAB_AUTH_MANAGER.get_state(force=force, blocking=force)
    if force:
        ENGINE.trigger_refresh()
    return {"ok": True, "state": st}


def _action_colab_auth_start(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_AUTH_MANAGER.start_auth(on_change=ENGINE.trigger_refresh)


def _action_colab_auth_submit(args: dict[str, Any]) -> dict[str, Any]:
    res = COLAB_AUTH_MANAGER.submit_code(
        str(args.get("code") or ""),
        on_change=ENGINE.trigger_refresh,
    )
    if res.get("ok") and (res.get("state") or {}).get("authenticated"):
        COLAB_POLLER.clear_auth_error(on_change=ENGINE.trigger_refresh)
    return res


def _action_colab_auth_cancel(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_AUTH_MANAGER.cancel_auth(on_change=ENGINE.trigger_refresh)


def _action_colab_auth_logout(args: dict[str, Any]) -> dict[str, Any]:
    return COLAB_AUTH_MANAGER.logout(on_change=ENGINE.trigger_refresh)


def _action_plugin_apply_update(args: dict[str, Any]) -> dict[str, Any]:
    return SELF_UPDATE_MANAGER.apply_update(
        on_change=ENGINE.trigger_refresh,
        sync_origin=bool(args.get("sync_origin", False)),
    )


ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any] | bytes]] = {
    "poll_local_state": _action_poll,
    "get_github_data": _action_github,
    "get_file_diff": lambda a: get_file_diff(str(a.get("repo_path") or ""), str(a.get("file_path") or "")),
    "get_commit_files": lambda a: get_commit_files(str(a.get("repo_path") or ""), str(a.get("commit_hash") or "")),
    "get_commit_file_diff": lambda a: get_commit_file_diff(
        str(a.get("repo_path") or ""),
        str(a.get("commit_hash") or ""),
        str(a.get("file_path") or ""),
    ),
    "get_subagent_detail": lambda a: get_subagent_detail(str(a.get("subagent_id") or "")),
    "colab_poll_start": _action_colab_poll_start,
    "colab_poll_stop": _action_colab_poll_stop,
    "colab_stop": _action_colab_stop,
    "colab_probe_telemetry": _action_colab_probe_telemetry,
    "colab_keepalive_start": _action_colab_keepalive_start,
    "colab_keepalive_stop": _action_colab_keepalive_stop,
    "local_gpu_hold": _action_local_gpu_hold,
    "local_gpu_release": _action_local_gpu_release,
    "local_gpu_release_all": _action_local_gpu_release_all,
    "local_gpu_refresh": _action_local_gpu_refresh,
    "local_gpu_release_lease": _action_local_gpu_release_lease,
    "dsh_setup_status": _action_dsh_setup_status,
    "dsh_setup_install": _action_dsh_setup_install,
    "dsh_setup_dismiss": _action_dsh_setup_dismiss,
    "colab_setup_status": _action_colab_setup_status,
    "colab_setup_install": _action_colab_setup_install,
    "colab_setup_dismiss": _action_colab_setup_dismiss,
    "colab_auth_status": _action_colab_auth_status,
    "colab_auth_start": _action_colab_auth_start,
    "colab_auth_submit": _action_colab_auth_submit,
    "colab_auth_cancel": _action_colab_auth_cancel,
    "colab_auth_logout": _action_colab_auth_logout,
    "plugin_apply_update": _action_plugin_apply_update,
    "mark_reviewed": _action_mark_reviewed,
    "clear_watermark": _action_clear_watermark,
    "save_preferences": _action_save_prefs,
    "report_perf": _action_report_perf,
}
