from __future__ import annotations

import copy
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

from server.github_info import run_gh_json
from server.state import utc_now_iso

if TYPE_CHECKING:
    from server.state import ReviewStateStore


VALID_PR_STATES = frozenset(
    {
        "ci_failed",
        "review_findings",
        "ci_running",
        "review_pending",
        "ready_to_merge",
        "conflict",
        "merged",
        "closed",
    }
)

PR_VIEW_FIELDS = (
    "number,title,state,isDraft,headRefName,headRefOid,baseRefName,"
    "updatedAt,url,mergeable,statusCheckRollup,comments"
)

MAX_WAIT_TIMEOUT_SEC = 300.0
DEFAULT_WAIT_TIMEOUT_SEC = 120.0
DEFAULT_TICK_INTERVAL_SEC = 15.0
DEFAULT_MIN_REFRESH_INTERVAL_SEC = 10.0

_AGENT_REVIEW_BLOCK_RE = re.compile(
    r"<!--\s*AGENT_REVIEW_RESULT\s*(\{.*?\})\s*-->",
    re.DOTALL,
)

_REVIEW_CHECK_RE = re.compile(
    r"\b(agent[\s_-]?review|ai[\s_-]?review|pr[\s_-]?review|review[\s_-]?agent|code[\s_-]?review)\b",
    re.IGNORECASE,
)

_ADVISORY_CHECK_RE = re.compile(
    r"\b(advisory|non[-_\s]?blocking|informational|optional)\b",
    re.IGNORECASE,
)


def _empty_review() -> dict[str, Any]:
    return {
        "verdict": None,
        "p0": 0,
        "p1": 0,
        "p2": 0,
        "comment_updated_at": "",
    }


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_iso_timestamp(ts: str | None) -> float | None:
    raw = (ts or "").strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw).timestamp()
    except Exception:
        return None


def _is_review_comment_stale(
    review: dict[str, Any],
    review_checks: list[dict[str, Any]],
) -> bool:
    """Return True if a FINDINGS review comment provably predates a newer passing review check."""
    if not review_checks or not all(c.get("bucket") == "passed" for c in review_checks):
        return False

    comment_ts = _parse_iso_timestamp(str(review.get("comment_updated_at") or ""))
    if comment_ts is None:
        return False

    start_times = [
        ts
        for c in review_checks
        if (ts := _parse_iso_timestamp(str(c.get("started_at") or c.get("startedAt") or ""))) is not None
    ]
    if start_times:
        return comment_ts < max(start_times)

    completed_times = [
        ts
        for c in review_checks
        if (ts := _parse_iso_timestamp(str(c.get("completed_at") or c.get("completedAt") or ""))) is not None
    ]
    if completed_times:
        return comment_ts < max(completed_times)

    return False


def parse_agent_review_result(text: str | None) -> dict[str, Any] | None:
    """Parse the latest structured AGENT_REVIEW_RESULT JSON block from comment text."""
    if not text:
        return None
    matches = _AGENT_REVIEW_BLOCK_RE.findall(text)
    if not matches:
        return None
    for raw_json in reversed(matches):
        try:
            obj = json.loads(raw_json)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        verdict_raw = obj.get("verdict")
        verdict = str(verdict_raw).strip().upper() if verdict_raw is not None and str(verdict_raw).strip() else None
        result: dict[str, Any] = {
            "verdict": verdict,
            "p0": _safe_int(obj.get("p0"), 0),
            "p1": _safe_int(obj.get("p1"), 0),
            "p2": _safe_int(obj.get("p2"), 0),
        }
        review_sha = str(obj.get("head_sha") or obj.get("sha") or obj.get("commit") or "").strip()
        if review_sha:
            result["head_sha"] = review_sha
        return result
    return None


def _sha_matches(pr_sha: str, review_sha: str) -> bool:
    if not pr_sha or not review_sha:
        return True
    a = pr_sha.lower()
    b = review_sha.lower()
    return a == b or a.startswith(b) or b.startswith(a)


def extract_agent_review_from_comments(
    comments: list[dict[str, Any]] | None,
    head_sha: str = "",
) -> dict[str, Any]:
    """Extract the most recent valid AGENT_REVIEW_RESULT across a PR's comments."""
    if not comments:
        return _empty_review()

    candidates: list[tuple[str, int, dict[str, Any]]] = []
    for idx, comment in enumerate(comments):
        if not isinstance(comment, dict):
            continue
        body = comment.get("body")
        parsed = parse_agent_review_result(body if isinstance(body, str) else "")
        if parsed is None:
            continue
        ts = str(comment.get("updatedAt") or comment.get("createdAt") or "").strip()
        candidates.append((ts, idx, parsed))

    if not candidates:
        return _empty_review()

    candidates.sort(key=lambda item: (item[0], item[1]))
    ts, _, latest = candidates[-1]
    review_sha = str(latest.get("head_sha") or "").strip()
    if review_sha and head_sha and not _sha_matches(head_sha, review_sha):
        return _empty_review()

    out = {
        "verdict": latest.get("verdict"),
        "p0": _safe_int(latest.get("p0"), 0),
        "p1": _safe_int(latest.get("p1"), 0),
        "p2": _safe_int(latest.get("p2"), 0),
        "comment_updated_at": ts,
    }
    if review_sha:
        out["head_sha"] = review_sha
    return out


def classify_check_kind(name: str, workflow: str = "") -> str:
    """Classify a check as 'review', 'advisory', or 'ci' (required)."""
    combined = f"{name} {workflow}".strip()
    if _REVIEW_CHECK_RE.search(combined):
        return "review"
    if _ADVISORY_CHECK_RE.search(combined):
        return "advisory"
    return "ci"


def normalize_checks(
    rollup_or_checks: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize raw statusCheckRollup or pre-summarized checks into canonical check rows."""
    checks_out: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    pending = 0
    skipped = 0

    for item in rollup_or_checks or []:
        if not isinstance(item, dict):
            continue
        if "bucket" in item and "name" in item and "__typename" not in item:
            name = str(item.get("name") or "check")
            workflow = str(item.get("workflow") or "")
            bucket = str(item.get("bucket") or "pending").lower()
            raw_status = str(item.get("status") or "").upper()
            url = str(item.get("url") or "")
            started_at = str(item.get("started_at") or item.get("startedAt") or "").strip()
            completed_at = str(item.get("completed_at") or item.get("completedAt") or "").strip()
            kind = str(item.get("kind") or "") or classify_check_kind(name, workflow)
            if bucket == "passed":
                passed += 1
            elif bucket == "failed":
                failed += 1
            elif bucket == "skipped":
                skipped += 1
            else:
                bucket = "pending"
                pending += 1
        else:
            typename = str(item.get("__typename") or "")
            if typename == "StatusContext" or ("context" in item and "name" not in item):
                name = str(item.get("context") or "status")
                state = str(item.get("state") or "").upper()
                url = str(item.get("targetUrl") or "")
                workflow = ""
                started_at = ""
                completed_at = str(item.get("updatedAt") or item.get("createdAt") or "").strip()
                if state == "SUCCESS":
                    bucket = "passed"
                    passed += 1
                elif state in ("FAILURE", "ERROR"):
                    bucket = "failed"
                    failed += 1
                else:
                    bucket = "pending"
                    pending += 1
                raw_status = state or "PENDING"
            else:
                name = str(item.get("name") or "check")
                status = str(item.get("status") or "").upper()
                conclusion = str(item.get("conclusion") or "").upper()
                url = str(item.get("detailsUrl") or "")
                workflow = str(item.get("workflowName") or "")
                started_at = str(item.get("startedAt") or item.get("started_at") or "").strip()
                completed_at = str(item.get("completedAt") or item.get("completed_at") or "").strip()
                if status and status != "COMPLETED":
                    bucket = "pending"
                    pending += 1
                    raw_status = status
                elif not status and not conclusion:
                    bucket = "pending"
                    pending += 1
                    raw_status = "PENDING"
                elif conclusion == "SUCCESS":
                    bucket = "passed"
                    passed += 1
                    raw_status = conclusion
                elif conclusion in ("SKIPPED", "NEUTRAL"):
                    bucket = "skipped"
                    skipped += 1
                    raw_status = conclusion
                else:
                    bucket = "failed"
                    failed += 1
                    raw_status = conclusion or "FAILURE"
            kind = classify_check_kind(name, workflow)

        row: dict[str, Any] = {
            "name": name,
            "workflow": workflow,
            "kind": kind,
            "bucket": bucket,
            "status": raw_status,
            "url": url,
        }
        if started_at:
            row["started_at"] = started_at
        if completed_at:
            row["completed_at"] = completed_at
        checks_out.append(row)

    order = {"failed": 0, "pending": 1, "passed": 2, "skipped": 3}
    checks_out.sort(key=lambda c: (order.get(c["bucket"], 9), c["name"].lower()))

    if failed > 0:
        overall = "failure"
    elif pending > 0:
        overall = "pending"
    elif passed > 0:
        overall = "success"
    else:
        overall = "none"

    summary = {
        "overall": overall,
        "total": len(checks_out),
        "passed": passed,
        "failed": failed,
        "pending": pending,
        "skipped": skipped,
    }
    return checks_out[:40], summary


def classify_pr_state(
    *,
    pr_state: str,
    mergeable: str,
    checks: list[dict[str, Any]],
    review: dict[str, Any] | None,
) -> str:
    """Classify a PR into its canonical machine-readable state."""
    lifecycle = (pr_state or "OPEN").strip().upper()
    if lifecycle == "MERGED":
        return "merged"
    if lifecycle == "CLOSED":
        return "closed"

    mg = (mergeable or "").strip().upper()
    if mg == "CONFLICTING":
        return "conflict"

    ci_checks = [c for c in checks if c.get("kind", "ci") == "ci"]
    review_checks = [c for c in checks if c.get("kind") == "review"]

    if any(c.get("bucket") == "failed" for c in ci_checks):
        return "ci_failed"
    if any(c.get("bucket") == "pending" for c in ci_checks):
        return "ci_running"

    if any(c.get("bucket") == "pending" for c in review_checks):
        return "review_pending"

    rev = review or {}
    verdict = str(rev.get("verdict") or "").strip().upper()
    p0 = _safe_int(rev.get("p0"), 0)
    p1 = _safe_int(rev.get("p1"), 0)

    has_findings = verdict == "FINDINGS" or p0 > 0 or p1 > 0
    if has_findings and not _is_review_comment_stale(rev, review_checks):
        return "review_findings"
    if any(c.get("bucket") == "failed" for c in review_checks):
        return "review_findings"
    if not ci_checks and not review_checks:
        return "ready_to_merge"
    if ci_checks and not review_checks:
        return "ready_to_merge"
    if verdict == "ZERO" and p0 == 0 and p1 == 0:
        return "ready_to_merge"
    if review_checks and all(c.get("bucket") == "passed" for c in review_checks):
        return "ready_to_merge"
    return "review_pending"


def _compute_ci_flags(checks: list[dict[str, Any]], canonical_state: str) -> tuple[bool, bool]:
    ci_checks = [c for c in checks if c.get("kind", "ci") == "ci"]
    review_checks = [c for c in checks if c.get("kind") == "review"]
    has_ci = bool(ci_checks or review_checks)
    awaiting_ci = canonical_state in ("ci_running", "review_pending")
    return has_ci, awaiting_ci


def _record_signature(record: dict[str, Any]) -> tuple[Any, ...]:
    rev = record.get("review") or {}
    checks_sig = tuple(
        (c.get("name", ""), c.get("kind", ""), c.get("bucket", ""), c.get("status", ""))
        for c in (record.get("checks") or [])
    )
    return (
        record.get("state", ""),
        record.get("pr_state", ""),
        record.get("head_sha", ""),
        record.get("mergeable", ""),
        rev.get("verdict"),
        rev.get("p0", 0),
        rev.get("p1", 0),
        rev.get("p2", 0),
        rev.get("comment_updated_at", ""),
        checks_sig,
    )


class PRStateTracker:
    """Centralized, thread-safe PR state machine with SQLite persistence & Condition-based long-poll."""

    def __init__(
        self,
        store: ReviewStateStore | None = None,
        gh_runner: Callable[[list[str], str | None, float], tuple[bool, Any, str]] | None = None,
        tick_interval_sec: float = DEFAULT_TICK_INTERVAL_SEC,
        min_refresh_interval_sec: float = DEFAULT_MIN_REFRESH_INTERVAL_SEC,
    ) -> None:
        self._store = store
        self._gh_runner = gh_runner or run_gh_json
        self._tick_interval_sec = max(0.05, float(tick_interval_sec))
        self._min_refresh_interval_sec = max(0.0, float(min_refresh_interval_sec))

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._version: int = 0
        self._records: dict[tuple[str, int], dict[str, Any]] = {}
        self._signatures: dict[tuple[str, int], tuple[Any, ...]] = {}
        self._last_touch_mono: dict[tuple[str, int], float] = {}
        self._repo_paths: dict[str, str] = {}

        # Refresh rate-limiting & deduplication
        self._refresh_lock = threading.Lock()
        self._last_refresh_mono: dict[tuple[str, int | None], float] = {}
        self._inflight: dict[tuple[str, int | None], threading.Event] = {}

        # Active waiter registry & on-demand ticker
        self._next_waiter_id = 1
        self._waiters: dict[int, tuple[str | None, tuple[int, ...] | None]] = {}
        self._ticker_thread: threading.Thread | None = None
        self._ticker_wake = threading.Event()
        self._ticker_generation = 0
        self._stopped = False

        self._load_persisted()

    def _load_persisted(self) -> None:
        if self._store is None:
            return
        loaded = self._store.load_pr_states()
        with self._lock:
            max_ver = 0
            for rec in loaded:
                repo = str(rec.get("repo") or "").strip()
                num = _safe_int(rec.get("number"), 0)
                if not repo or num <= 0:
                    continue
                if "has_ci" not in rec or "awaiting_ci" not in rec:
                    checks = rec.get("checks") or []
                    rec["state"] = classify_pr_state(
                        pr_state=str(rec.get("pr_state") or "OPEN"),
                        mergeable=str(rec.get("mergeable") or ""),
                        checks=checks,
                        review=rec.get("review"),
                    )
                    has_ci, awaiting_ci = _compute_ci_flags(checks, rec["state"])
                    rec["has_ci"] = has_ci
                    rec["awaiting_ci"] = awaiting_ci
                ver = _safe_int(rec.get("state_version"), 0)
                if ver > max_ver:
                    max_ver = ver
                self._records[(repo, num)] = rec
                self._signatures[(repo, num)] = _record_signature(rec)
            self._version = max_ver

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def known_repos(self) -> list[str]:
        with self._lock:
            repos = {repo for repo, _ in self._records.keys()} | set(self._repo_paths.keys())
            return sorted(r for r in repos if r)

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._waiters.clear()
            self._cond.notify_all()
        self._ticker_wake.set()

    def upsert_pr(
        self,
        repo: str,
        raw_pr: dict[str, Any],
        *,
        preserve_existing_review: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Classify and store a PR payload; bumps version and notifies waiters on state change."""
        repo_slug = (repo or "").strip()
        pr_number = _safe_int(raw_pr.get("number"), 0)
        if not repo_slug or pr_number <= 0:
            raise ValueError("repo and positive pr number are required")

        key = (repo_slug, pr_number)
        pr_lifecycle = str(raw_pr.get("pr_state") or raw_pr.get("state") or "OPEN").strip().upper()
        if pr_lifecycle not in ("OPEN", "MERGED", "CLOSED"):
            pr_lifecycle = "OPEN"

        head_sha = str(raw_pr.get("headRefOid") or raw_pr.get("head_sha") or "").strip()
        branch = str(raw_pr.get("headRefName") or raw_pr.get("head_branch") or raw_pr.get("branch") or "").strip()
        base_branch = str(raw_pr.get("baseRefName") or raw_pr.get("base_branch") or "").strip()
        title = str(raw_pr.get("title") or "").strip()
        url = str(raw_pr.get("url") or "").strip()
        mergeable = str(raw_pr.get("mergeable") or "").strip().upper()
        is_draft = bool(raw_pr.get("isDraft") if "isDraft" in raw_pr else raw_pr.get("is_draft", False))

        raw_checks = raw_pr.get("statusCheckRollup")
        if raw_checks is None:
            ci_obj = raw_pr.get("ci")
            if isinstance(ci_obj, dict) and isinstance(ci_obj.get("checks"), list):
                raw_checks = ci_obj["checks"]
            elif isinstance(raw_pr.get("checks"), list):
                raw_checks = raw_pr["checks"]
        checks, checks_summary = normalize_checks(raw_checks)

        # Determine review info
        review: dict[str, Any]
        if "comments" in raw_pr and isinstance(raw_pr.get("comments"), list):
            review = extract_agent_review_from_comments(raw_pr["comments"], head_sha=head_sha)
        elif isinstance(raw_pr.get("review"), dict):
            r_in = raw_pr["review"]
            v_raw = r_in.get("verdict")
            review = {
                "verdict": str(v_raw).strip().upper() if v_raw is not None and str(v_raw).strip() else None,
                "p0": _safe_int(r_in.get("p0"), 0),
                "p1": _safe_int(r_in.get("p1"), 0),
                "p2": _safe_int(r_in.get("p2"), 0),
                "comment_updated_at": str(r_in.get("comment_updated_at") or "").strip(),
            }
        else:
            review = _empty_review()

        now_iso = utc_now_iso()
        now_mono = time.monotonic()

        changed = False
        persist_record: dict[str, Any] | None = None
        persist_version = 0

        with self._cond:
            prev = self._records.get(key)
            if preserve_existing_review and "comments" not in raw_pr and "review" not in raw_pr and prev is not None:
                prev_sha = str(prev.get("head_sha") or "")
                if not head_sha or not prev_sha or prev_sha == head_sha:
                    review = copy.deepcopy(prev.get("review") or _empty_review())

            # If a closed/merged PR snapshot stripped checks, preserve previous checks if empty
            if pr_lifecycle != "OPEN" and not checks and prev is not None and prev.get("checks"):
                checks = copy.deepcopy(prev["checks"])
                checks_summary = copy.deepcopy(prev.get("checks_summary") or checks_summary)

            canonical_state = classify_pr_state(
                pr_state=pr_lifecycle,
                mergeable=mergeable,
                checks=checks,
                review=review,
            )
            has_ci, awaiting_ci = _compute_ci_flags(checks, canonical_state)

            record: dict[str, Any] = {
                "repo": repo_slug,
                "number": pr_number,
                "title": title or (prev.get("title", "") if prev else ""),
                "branch": branch or (prev.get("branch", "") if prev else ""),
                "base_branch": base_branch or (prev.get("base_branch", "") if prev else ""),
                "head_sha": head_sha or (prev.get("head_sha", "") if prev else ""),
                "url": url or (prev.get("url", "") if prev else ""),
                "pr_state": pr_lifecycle,
                "is_draft": is_draft,
                "state": canonical_state,
                "has_ci": has_ci,
                "awaiting_ci": awaiting_ci,
                "mergeable": mergeable,
                "checks": checks,
                "checks_summary": checks_summary,
                "review": review,
                "state_version": prev["state_version"] if prev is not None else 0,
                "updated_at": prev["updated_at"] if prev is not None else now_iso,
            }

            new_sig = _record_signature(record)
            old_sig = self._signatures.get(key)

            self._last_touch_mono[key] = now_mono
            if old_sig != new_sig:
                self._version += 1
                record["state_version"] = self._version
                record["updated_at"] = now_iso
                self._records[key] = record
                self._signatures[key] = new_sig
                changed = True
                persist_record = copy.deepcopy(record)
                persist_version = self._version
                self._cond.notify_all()
            else:
                # Keep non-state display fields fresh without bumping version
                self._records[key] = record
            result_copy = copy.deepcopy(record)

        if changed and persist_record is not None and self._store is not None:
            self._store.save_pr_state(repo_slug, pr_number, persist_record, persist_version)

        return result_copy, changed

    def ingest_github_snapshot(self, gh_data: dict[str, Any]) -> list[dict[str, Any]]:
        """Ingest PRs from github_info.get_github_data() without extra network calls."""
        if not isinstance(gh_data, dict) or not gh_data.get("ok"):
            return []
        repo_slug = str(gh_data.get("repo_slug") or "").strip()
        if not repo_slug:
            return []
        repo_path = str(gh_data.get("repo_path") or "").strip()
        if repo_path:
            with self._lock:
                self._repo_paths[repo_slug] = repo_path

        out: list[dict[str, Any]] = []
        for pr in gh_data.get("prs") or []:
            if not isinstance(pr, dict) or not pr.get("number"):
                continue
            try:
                rec, _ = self.upsert_pr(repo_slug, pr, preserve_existing_review=True)
                out.append(rec)
            except Exception:
                continue
        return out

    def _begin_refresh_slot(
        self,
        slot_key: tuple[str, int | None],
        force: bool,
    ) -> tuple[bool, threading.Event | None]:
        """Coordinate rate-limiting & in-flight deduplication across concurrent clients.

        Returns (should_execute, wait_event_if_coalesced).
        """
        now = time.monotonic()
        with self._refresh_lock:
            existing_ev = self._inflight.get(slot_key)
            if existing_ev is not None:
                return False, existing_ev
            if not force:
                last = self._last_refresh_mono.get(slot_key, 0.0)
                if last > 0.0 and (now - last) < self._min_refresh_interval_sec:
                    return False, None
            ev = threading.Event()
            self._inflight[slot_key] = ev
            return True, ev

    def _end_refresh_slot(self, slot_key: tuple[str, int | None], ev: threading.Event, ok: bool) -> None:
        with self._refresh_lock:
            if ok:
                self._last_refresh_mono[slot_key] = time.monotonic()
            self._inflight.pop(slot_key, None)
            ev.set()

    def refresh_pr(
        self,
        repo: str,
        pr_number: int,
        *,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch latest PR checks & comments via `gh pr view` (rate-limited & deduplicated)."""
        repo_slug = (repo or "").strip()
        num = _safe_int(pr_number, 0)
        if not repo_slug or num <= 0:
            return None

        slot_key: tuple[str, int | None] = (repo_slug, num)
        should_run, ev = self._begin_refresh_slot(slot_key, force=force)
        if not should_run:
            if ev is not None:
                ev.wait(timeout=20.0)
            with self._lock:
                rec = self._records.get((repo_slug, num))
                return copy.deepcopy(rec) if rec else None

        assert ev is not None
        ok = False
        try:
            with self._lock:
                cwd = self._repo_paths.get(repo_slug)
            args = [
                "pr",
                "view",
                str(num),
                "-R",
                repo_slug,
                "--json",
                PR_VIEW_FIELDS,
            ]
            ok_gh, data, _err = self._gh_runner(args, cwd, 14.0)
            if ok_gh and isinstance(data, dict) and data.get("number"):
                ok = True
                rec, _ = self.upsert_pr(repo_slug, data, preserve_existing_review=False)
                return rec
            with self._lock:
                rec = self._records.get((repo_slug, num))
                return copy.deepcopy(rec) if rec else None
        finally:
            self._end_refresh_slot(slot_key, ev, ok=ok)

    def refresh_repo(
        self,
        repo: str,
        *,
        pr_numbers: list[int] | None = None,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        """Refresh open PRs (or specific PR numbers) for a repository via `gh`."""
        repo_slug = (repo or "").strip()
        if not repo_slug:
            return []

        if pr_numbers:
            unique_nums = sorted({_safe_int(n, 0) for n in pr_numbers if _safe_int(n, 0) > 0})
            if not unique_nums:
                return []
            if len(unique_nums) == 1:
                rec = self.refresh_pr(repo_slug, unique_nums[0], force=force)
                return [rec] if rec else []
            out: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=min(4, len(unique_nums))) as pool:
                futs = [pool.submit(self.refresh_pr, repo_slug, num, force=force) for num in unique_nums]
                for fut in futs:
                    try:
                        rec = fut.result()
                        if rec is not None:
                            out.append(rec)
                    except Exception:
                        continue
            out.sort(key=lambda r: r["number"])
            return out

        slot_key: tuple[str, int | None] = (repo_slug, None)
        should_run, ev = self._begin_refresh_slot(slot_key, force=force)
        if not should_run:
            if ev is not None:
                ev.wait(timeout=20.0)
            return self.get_state(repo=repo_slug)["prs"]

        assert ev is not None
        ok = False
        seen_open_nums: set[int] = set()
        try:
            with self._lock:
                cwd = self._repo_paths.get(repo_slug)
                previously_open = [
                    num
                    for (r, num), rec in self._records.items()
                    if r == repo_slug and rec.get("pr_state") == "OPEN"
                ]
            args = [
                "pr",
                "list",
                "-R",
                repo_slug,
                "--state",
                "open",
                "--limit",
                "30",
                "--json",
                PR_VIEW_FIELDS,
            ]
            ok_gh, data, _err = self._gh_runner(args, cwd, 14.0)
            if ok_gh and isinstance(data, list):
                ok = True
                for item in data:
                    if isinstance(item, dict) and item.get("number"):
                        rec, _ = self.upsert_pr(repo_slug, item, preserve_existing_review=False)
                        seen_open_nums.add(rec["number"])
                # Refresh any previously open PRs that disappeared (likely merged or closed)
                vanished = [n for n in previously_open if n not in seen_open_nums]
                for num in vanished[:6]:
                    self.refresh_pr(repo_slug, num, force=True)
        finally:
            self._end_refresh_slot(slot_key, ev, ok=ok)

        return self.get_state(repo=repo_slug)["prs"]

    def _filter_locked(
        self,
        repo: str | None = None,
        pr_numbers: list[int] | tuple[int, ...] | None = None,
    ) -> list[dict[str, Any]]:
        repo_norm = (repo or "").strip() or None
        num_set = {int(n) for n in pr_numbers} if pr_numbers else None
        out: list[dict[str, Any]] = []
        for (r, num), rec in self._records.items():
            if repo_norm is not None and r != repo_norm:
                continue
            if num_set is not None and num not in num_set:
                continue
            out.append(copy.deepcopy(rec))
        out.sort(key=lambda item: (item["repo"], item["number"]))
        return out

    def get_state(
        self,
        repo: str | None = None,
        pr_numbers: list[int] | None = None,
    ) -> dict[str, Any]:
        """Instant in-memory read of tracked PR states."""
        with self._lock:
            prs = self._filter_locked(repo=repo, pr_numbers=pr_numbers)
            return {
                "ok": True,
                "version": self._version,
                "count": len(prs),
                "prs": prs,
            }

    def _is_wait_satisfied(
        self,
        matching: list[dict[str, Any]],
        baseline_version: int,
        target_set: set[str] | None,
        explicit_since: int | None,
    ) -> bool:
        if not matching:
            return False
        if target_set is not None:
            if explicit_since is not None:
                return any(
                    _safe_int(p.get("state_version"), 0) > explicit_since
                    and str(p.get("state") or "").lower() in target_set
                    for p in matching
                )
            return any(str(p.get("state") or "").lower() in target_set for p in matching)
        return any(_safe_int(p.get("state_version"), 0) > baseline_version for p in matching)

    def _needs_immediate_poll_locked(
        self,
        repo: str | None,
        pr_nums: tuple[int, ...] | None,
    ) -> bool:
        now = time.monotonic()
        if repo and pr_nums:
            for num in pr_nums:
                if (repo, num) not in self._records:
                    return True
                if (now - self._last_touch_mono.get((repo, num), 0.0)) >= self._tick_interval_sec:
                    return True
            return False
        if repo:
            matching = [k for k in self._records if k[0] == repo]
            if not matching:
                return True
            return any((now - self._last_touch_mono.get(k, 0.0)) >= self._tick_interval_sec for k in matching)
        return False

    def _ensure_ticker_locked(self) -> None:
        if self._stopped:
            return
        if self._ticker_thread is not None and self._ticker_thread.is_alive():
            return
        t = threading.Thread(target=self._ticker_loop, name="pr-state-ticker", daemon=True)
        self._ticker_thread = t
        t.start()

    def _collect_waiter_targets(self) -> dict[str, set[int] | None]:
        """Merge active waiters into a deduplicated refresh plan: repo -> set[pr_nums] or None (all open)."""
        plan: dict[str, set[int] | None] = {}
        with self._lock:
            waiter_items = list(self._waiters.values())
            all_repos = sorted({r for r, _ in self._records.keys()} | set(self._repo_paths.keys()))
        for repo, pr_nums in waiter_items:
            target_repos = [repo] if repo else all_repos
            for r in target_repos:
                if not r:
                    continue
                if pr_nums is None:
                    plan[r] = None
                elif r not in plan:
                    plan[r] = set(pr_nums)
                elif plan[r] is not None:
                    plan[r].update(pr_nums)
        return plan

    def _ticker_loop(self) -> None:
        last_gen = -1
        while True:
            with self._lock:
                if self._stopped or not self._waiters:
                    self._ticker_thread = None
                    return
                cur_gen = self._ticker_generation
                need_now = (cur_gen != last_gen) and any(
                    self._needs_immediate_poll_locked(repo, pr_nums)
                    for repo, pr_nums in self._waiters.values()
                )
            if not need_now:
                self._ticker_wake.wait(timeout=self._tick_interval_sec)
                self._ticker_wake.clear()
                with self._lock:
                    if self._stopped or not self._waiters:
                        self._ticker_thread = None
                        return
                    cur_gen = self._ticker_generation
            last_gen = cur_gen

            plan = self._collect_waiter_targets()
            for repo, pr_set in plan.items():
                if self._stopped:
                    return
                try:
                    self.refresh_repo(
                        repo,
                        pr_numbers=sorted(pr_set) if pr_set is not None else None,
                        force=False,
                    )
                except Exception:
                    pass

    def _refresh_before_wait(
        self,
        repo_norm: str | None,
        pr_tuple: tuple[int, ...] | None,
        *,
        force_refresh: bool,
    ) -> None:
        if force_refresh:
            pr_list = list(pr_tuple) if pr_tuple else None
            if repo_norm:
                self.refresh_repo(repo_norm, pr_numbers=pr_list, force=True)
            else:
                for known_repo in self.known_repos():
                    self.refresh_repo(known_repo, pr_numbers=pr_list, force=True)
            return

        # Even without explicit refresh=True, fetch cold/untracked PRs so we know
        # whether they are awaiting CI before deciding to return immediately vs wait.
        with self._lock:
            if repo_norm and pr_tuple:
                missing_nums = [n for n in pr_tuple if (repo_norm, n) not in self._records]
                cold_repo = False
            elif repo_norm:
                missing_nums = []
                cold_repo = not any(r == repo_norm for r, _ in self._records)
            elif pr_tuple:
                present_nums = {num for _, num in self._records}
                missing_nums = [n for n in pr_tuple if n not in present_nums]
                cold_repo = False
            else:
                missing_nums = []
                cold_repo = False

        if repo_norm and missing_nums:
            self.refresh_repo(repo_norm, pr_numbers=missing_nums, force=False)
        elif repo_norm and cold_repo:
            self.refresh_repo(repo_norm, pr_numbers=None, force=False)
        elif not repo_norm and missing_nums:
            for known_repo in self.known_repos():
                self.refresh_repo(known_repo, pr_numbers=missing_nums, force=False)

    def wait_for_transition(
        self,
        repo: str | None = None,
        pr_numbers: list[int] | None = None,
        *,
        since_version: int | None = None,
        target_states: list[str] | set[str] | tuple[str, ...] | None = None,
        timeout_sec: float = DEFAULT_WAIT_TIMEOUT_SEC,
        only_pending_ci: bool = True,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Block on Condition until any matching PR transitions or reaches target_states, or timeout.

        When `only_pending_ci=True` (default), returns immediately (0ms) with
        `immediate=True, reason='no_pending_ci'` if none of the matched PRs have
        pending CI/Review (`awaiting_ci == True`).
        """
        repo_norm = (repo or "").strip() or None
        pr_tuple = tuple(sorted({_safe_int(n, 0) for n in pr_numbers if _safe_int(n, 0) > 0})) if pr_numbers else None
        clamped_timeout = max(0.0, min(float(timeout_sec), MAX_WAIT_TIMEOUT_SEC))
        target_set = (
            {str(s).strip().lower() for s in target_states if str(s).strip()}
            if target_states
            else None
        )
        explicit_since = int(since_version) if since_version is not None else None

        with self._lock:
            pre_matching = self._filter_locked(repo=repo_norm, pr_numbers=pr_tuple)
            pre_versions: dict[tuple[str, int], int] = {
                (str(p.get("repo") or ""), _safe_int(p.get("number"), 0)): _safe_int(p.get("state_version"), 0)
                for p in pre_matching
            }

        self._refresh_before_wait(repo_norm, pr_tuple, force_refresh=refresh)

        deadline = time.monotonic() + clamped_timeout
        waiter_id: int | None = None

        with self._cond:
            matching = self._filter_locked(repo=repo_norm, pr_numbers=pr_tuple)
            if explicit_since is not None:
                baseline_version = explicit_since
            elif pre_versions:
                baseline_version = max(pre_versions.values())
            else:
                baseline_version = max(
                    (_safe_int(p.get("state_version"), 0) for p in matching),
                    default=self._version,
                )

            if explicit_since is not None and self._is_wait_satisfied(
                matching, baseline_version, target_set, explicit_since
            ):
                return {
                    "ok": True,
                    "immediate": True,
                    "reason": "transitioned",
                    "changed": True,
                    "timed_out": False,
                    "version": self._version,
                    "prs": matching,
                }

            if pre_versions:
                refreshed_transition = any(
                    _safe_int(p.get("state_version"), 0)
                    > pre_versions.get((str(p.get("repo") or ""), _safe_int(p.get("number"), 0)), 0)
                    and (
                        target_set is None
                        or str(p.get("state") or "").lower() in target_set
                        or (only_pending_ci and not bool(p.get("awaiting_ci")))
                    )
                    for p in matching
                    if (str(p.get("repo") or ""), _safe_int(p.get("number"), 0)) in pre_versions
                )
                if refreshed_transition:
                    return {
                        "ok": True,
                        "immediate": True,
                        "reason": "transitioned",
                        "changed": True,
                        "timed_out": False,
                        "version": self._version,
                        "prs": matching,
                    }

            if only_pending_ci and not any(bool(p.get("awaiting_ci")) for p in matching):
                return {
                    "ok": True,
                    "immediate": True,
                    "reason": "no_pending_ci",
                    "changed": False,
                    "timed_out": False,
                    "version": self._version,
                    "prs": matching,
                }

            if not only_pending_ci and self._is_wait_satisfied(
                matching, baseline_version, target_set, explicit_since
            ):
                return {
                    "ok": True,
                    "immediate": True,
                    "reason": "transitioned",
                    "changed": True,
                    "timed_out": False,
                    "version": self._version,
                    "prs": matching,
                }

            if clamped_timeout <= 0.0 or self._stopped:
                return {
                    "ok": True,
                    "immediate": True,
                    "reason": "timeout",
                    "changed": False,
                    "timed_out": True,
                    "version": self._version,
                    "prs": matching,
                }

            initially_pending_keys = {
                (str(p.get("repo") or ""), _safe_int(p.get("number"), 0))
                for p in matching
                if bool(p.get("awaiting_ci"))
            }
            loop_since = explicit_since if explicit_since is not None else baseline_version

            waiter_id = self._next_waiter_id
            self._next_waiter_id += 1
            self._waiters[waiter_id] = (repo_norm, pr_tuple)
            need_immediate = self._needs_immediate_poll_locked(repo_norm, pr_tuple)
            if need_immediate:
                self._ticker_generation += 1
            self._ensure_ticker_locked()
            if need_immediate:
                self._ticker_wake.set()

            def _check_wakeup(cur_matching: list[dict[str, Any]]) -> str | None:
                if only_pending_ci:
                    if self._is_wait_satisfied(cur_matching, baseline_version, target_set, loop_since):
                        return "transitioned"
                    for p in cur_matching:
                        key = (str(p.get("repo") or ""), _safe_int(p.get("number"), 0))
                        if key in initially_pending_keys and not bool(p.get("awaiting_ci")):
                            return "ci_settled"
                    return None
                if self._is_wait_satisfied(cur_matching, baseline_version, target_set, explicit_since):
                    return "transitioned"
                return None

            try:
                while not self._stopped:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cond.wait(timeout=remaining)
                    matching = self._filter_locked(repo=repo_norm, pr_numbers=pr_tuple)
                    wake_reason = _check_wakeup(matching)
                    if wake_reason is not None:
                        return {
                            "ok": True,
                            "immediate": False,
                            "reason": wake_reason,
                            "changed": True,
                            "timed_out": False,
                            "version": self._version,
                            "prs": matching,
                        }
                matching = self._filter_locked(repo=repo_norm, pr_numbers=pr_tuple)
                wake_reason = _check_wakeup(matching)
                changed = wake_reason is not None
                return {
                    "ok": True,
                    "immediate": False,
                    "reason": wake_reason or "timeout",
                    "changed": changed,
                    "timed_out": not changed,
                    "version": self._version,
                    "prs": matching,
                }
            finally:
                if waiter_id is not None:
                    self._waiters.pop(waiter_id, None)
                    if not self._waiters:
                        self._ticker_wake.set()


# Alias for clarity
PRStateStore = PRStateTracker
