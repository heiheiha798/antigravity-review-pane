from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from server.git_info import _read_git_meta_fast, parse_github_slug

if TYPE_CHECKING:
    from server.state import ReviewStateStore


_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 45.0
GITHUB_CACHE_SCHEMA_VERSION = 4
_PR_NUM_IN_TITLE_RE = re.compile(r"\(#(\d+)\)")

_DEFAULT_GH_CANDIDATES = (
    Path.home() / ".local" / "bin" / "gh",
    Path("/usr/local/bin/gh"),
    Path("/usr/bin/gh"),
    Path("/opt/homebrew/bin/gh"),
)


def resolve_gh_bin() -> str | None:
    explicit = os.environ.get("GH_CLI_BIN", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)
    found = shutil.which("gh")
    if found:
        return found
    for cand in _DEFAULT_GH_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return None


def run_gh_json(
    args: list[str],
    cwd: str | None = None,
    timeout: float = 14.0,
) -> tuple[bool, Any, str]:
    gh_bin = resolve_gh_bin()
    if not gh_bin:
        return False, None, "未安装 gh CLI"
    env = dict(os.environ)
    env.setdefault("GH_PROMPT_DISABLED", "1")
    env.setdefault("NO_COLOR", "1")
    try:
        proc = subprocess.run(
            [gh_bin, *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return False, None, (proc.stderr or proc.stdout or f"gh exited {proc.returncode}").strip()
        raw = proc.stdout.strip()
        if not raw:
            return True, [], ""
        return True, json.loads(raw), ""
    except FileNotFoundError:
        return False, None, "未安装 gh CLI"
    except subprocess.TimeoutExpired:
        return False, None, "gh 命令超时"
    except Exception as exc:
        return False, None, str(exc)


def _run_gh(repo_path: str, args: list[str], timeout: float = 14.0) -> tuple[bool, Any, str]:
    return run_gh_json(args, cwd=repo_path or None, timeout=timeout)


def _summarize_checks(rollup: list[dict[str, Any]] | None) -> dict[str, Any]:
    checks_out: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    pending = 0
    skipped = 0

    for item in rollup or []:
        typename = item.get("__typename") or ""
        if typename == "StatusContext":
            name = item.get("context") or "status"
            state = (item.get("state") or "").upper()
            url = item.get("targetUrl") or ""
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
            raw_status = state
        else:
            name = item.get("name") or "check"
            status = (item.get("status") or "").upper()
            conclusion = (item.get("conclusion") or "").upper()
            url = item.get("detailsUrl") or ""
            workflow = item.get("workflowName") or ""
            started_at = str(item.get("startedAt") or "").strip()
            completed_at = str(item.get("completedAt") or "").strip()
            if status != "COMPLETED":
                bucket = "pending"
                pending += 1
                raw_status = status or "PENDING"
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

        row: dict[str, Any] = {
            "name": name,
            "workflow": workflow,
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

    return {
        "overall": overall,
        "total": len(checks_out),
        "passed": passed,
        "failed": failed,
        "pending": pending,
        "skipped": skipped,
        "checks": checks_out[:40],
    }


def get_cached_github_data(
    repo_path: str,
    store: ReviewStateStore | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Return (cached_data, is_stale) in <1ms from RAM or SQLite without blocking on network."""
    if not repo_path:
        return None, True
    now = time.time()
    mem = _CACHE.get(repo_path)
    if mem is not None:
        data = dict(mem[1])
        data["from_cache"] = True
        stale = (now - mem[0]) >= _CACHE_TTL_SECONDS or data.get("schema_version") != GITHUB_CACHE_SCHEMA_VERSION
        return data, stale

    if store is not None:
        disk = store.get_cached_github(repo_path)
        if disk is not None:
            payload, updated_at = disk
            _CACHE[repo_path] = (updated_at, payload)
            data = dict(payload)
            data["from_cache"] = True
            stale = (now - updated_at) >= _CACHE_TTL_SECONDS or data.get("schema_version") != GITHUB_CACHE_SCHEMA_VERSION
            return data, stale

    return None, True


def get_github_data(
    repo_path: str,
    force: bool = False,
    store: ReviewStateStore | None = None,
) -> dict[str, Any]:
    """Fetch remote repo Issues, PRs (with CI rollup), and Workflow Runs via `gh` CLI."""
    if not repo_path or not os.path.isdir(repo_path):
        return {"ok": False, "error": "未选择 Git 仓库", "prs": [], "issues": [], "runs": []}

    now = time.time()
    if not force:
        cached, is_stale = get_cached_github_data(repo_path, store=store)
        if cached is not None and not is_stale:
            return cached

    fast_meta = _read_git_meta_fast(Path(repo_path).resolve())
    current_branch = fast_meta[0] if fast_meta else ""
    remote_slug = parse_github_slug(fast_meta[1]) if fast_meta else ""

    if not remote_slug:
        return {
            "ok": False,
            "error": "该仓库未检测到 GitHub origin 远端地址",
            "repo_path": repo_path,
            "branch": current_branch,
            "prs": [],
            "issues": [],
            "runs": [],
        }

    pr_fields = (
        "number,title,state,isDraft,author,headRefName,headRefOid,baseRefName,mergeCommit,updatedAt,"
        "url,reviewDecision,mergeable,statusCheckRollup,labels,additions,deletions,changedFiles"
    )
    issue_fields = "number,title,state,author,labels,assignees,updatedAt,comments,url"
    run_fields = (
        "databaseId,displayTitle,name,headBranch,headSha,status,conclusion,event,createdAt,updatedAt,url"
    )

    with ThreadPoolExecutor(max_workers=5) as pool:
        f_open_prs = pool.submit(
            _run_gh,
            repo_path,
            ["pr", "list", "--state", "open", "--limit", "50", "--json", pr_fields],
        )
        f_recent_prs = pool.submit(
            _run_gh,
            repo_path,
            ["pr", "list", "--state", "closed", "--limit", "20", "--json", pr_fields],
        )
        f_open_issues = pool.submit(
            _run_gh,
            repo_path,
            ["issue", "list", "--state", "open", "--limit", "50", "--json", issue_fields],
        )
        f_closed_issues = pool.submit(
            _run_gh,
            repo_path,
            ["issue", "list", "--state", "closed", "--limit", "15", "--json", issue_fields],
        )
        f_runs = pool.submit(
            _run_gh,
            repo_path,
            ["run", "list", "--limit", "15", "--json", run_fields],
        )
        ok_open_prs, raw_open_prs, err_open_prs = f_open_prs.result()
        ok_recent_prs, raw_recent_prs, err_recent_prs = f_recent_prs.result()
        ok_open_issues, raw_open_issues, err_open_issues = f_open_issues.result()
        ok_closed_issues, raw_closed_issues, err_closed_issues = f_closed_issues.result()
        ok_runs, raw_runs, err_runs = f_runs.result()

    ok_prs = ok_open_prs or ok_recent_prs
    err_prs = err_open_prs if not ok_open_prs else (err_recent_prs if not ok_recent_prs else "")
    raw_prs_by_num: dict[Any, dict[str, Any]] = {}
    for batch in (raw_open_prs, raw_recent_prs):
        if isinstance(batch, list):
            for pr in batch:
                num = pr.get("number")
                if num not in raw_prs_by_num:
                    raw_prs_by_num[num] = pr
    raw_prs = list(raw_prs_by_num.values())

    ok_issues = ok_open_issues or ok_closed_issues
    err_issues = err_open_issues if not ok_open_issues else (err_closed_issues if not ok_closed_issues else "")
    raw_issues_by_num: dict[Any, dict[str, Any]] = {}
    for batch in (raw_open_issues, raw_closed_issues):
        if isinstance(batch, list):
            for iss in batch:
                num = iss.get("number")
                if num not in raw_issues_by_num:
                    raw_issues_by_num[num] = iss
    raw_issues = list(raw_issues_by_num.values())

    prs: list[dict[str, Any]] = []
    if ok_prs and isinstance(raw_prs, list):
        for pr in raw_prs:
            pr_state = pr.get("state") or "OPEN"
            ci = _summarize_checks(pr.get("statusCheckRollup"))
            if pr_state != "OPEN":
                # Keep CI summary counts on closed/merged PRs without bloating payload with historical check rows
                ci["checks"] = []
            head_branch = pr.get("headRefName") or ""
            prs.append(
                {
                    "number": pr.get("number"),
                    "title": pr.get("title") or "",
                    "state": pr_state,
                    "is_draft": bool(pr.get("isDraft")),
                    "author": (pr.get("author") or {}).get("login") or "",
                    "head_branch": head_branch,
                    "head_sha": pr.get("headRefOid") or "",
                    "merge_commit_sha": (pr.get("mergeCommit") or {}).get("oid") or "",
                    "base_branch": pr.get("baseRefName") or "",
                    "is_current_branch": bool(current_branch and head_branch == current_branch),
                    "updated_at": pr.get("updatedAt") or "",
                    "url": pr.get("url") or "",
                    "review_decision": pr.get("reviewDecision") or "",
                    "mergeable": pr.get("mergeable") or "",
                    "additions": pr.get("additions") or 0,
                    "deletions": pr.get("deletions") or 0,
                    "changed_files": pr.get("changedFiles") or 0,
                    "labels": [lb.get("name", "") for lb in (pr.get("labels") or [])],
                    "ci": ci,
                }
            )
        prs.sort(
            key=lambda p: (
                0 if p["state"] == "OPEN" else 1,
                not p["is_current_branch"],
                0 if p["ci"]["overall"] == "failure" else (1 if p["ci"]["overall"] == "pending" else 2),
                p["updated_at"],
            )
        )

    issues: list[dict[str, Any]] = []
    if ok_issues and isinstance(raw_issues, list):
        for iss in raw_issues:
            issues.append(
                {
                    "number": iss.get("number"),
                    "title": iss.get("title") or "",
                    "state": (iss.get("state") or "OPEN").upper(),
                    "author": (iss.get("author") or {}).get("login") or "",
                    "labels": [lb.get("name", "") for lb in (iss.get("labels") or [])],
                    "assignees": [a.get("login", "") for a in (iss.get("assignees") or [])],
                    "comments_count": len(iss.get("comments") or []),
                    "updated_at": iss.get("updatedAt") or "",
                    "url": iss.get("url") or "",
                }
            )
        # Keep OPEN first, each group newest-first
        open_iss = sorted([i for i in issues if i["state"] == "OPEN"], key=lambda x: x["updated_at"], reverse=True)
        closed_iss = sorted([i for i in issues if i["state"] != "OPEN"], key=lambda x: x["updated_at"], reverse=True)
        issues = open_iss + closed_iss

    runs: list[dict[str, Any]] = []
    if ok_runs and isinstance(raw_runs, list):
        for run in raw_runs:
            runs.append(
                {
                    "id": run.get("databaseId"),
                    "title": run.get("displayTitle") or "",
                    "workflow": run.get("name") or "",
                    "branch": run.get("headBranch") or "",
                    "head_sha": run.get("headSha") or "",
                    "is_current_branch": bool(current_branch and run.get("headBranch") == current_branch),
                    "status": (run.get("status") or "").lower(),
                    "conclusion": (run.get("conclusion") or "").lower(),
                    "event": run.get("event") or "",
                    "created_at": run.get("createdAt") or "",
                    "updated_at": run.get("updatedAt") or "",
                    "url": run.get("url") or "",
                }
            )

    # Bind CI runs strictly to currently OPEN PRs.
    # Any run belonging to a merged/closed PR (including post-merge push runs on main/master),
    # an outdated PR commit SHA, a superseded workflow attempt, or a non-PR push is marked
    # superseded so merged PRs never leave stale CI failures on the board.
    open_pr_by_branch: dict[str, dict[str, Any]] = {}
    closed_pr_by_branch: dict[str, dict[str, Any]] = {}
    closed_pr_by_num: dict[int, dict[str, Any]] = {}
    merged_commit_to_pr: dict[str, dict[str, Any]] = {}
    for p in prs:
        hb = p.get("head_branch") or ""
        pnum = p.get("number")
        if p["state"] == "OPEN":
            if hb:
                prev = open_pr_by_branch.get(hb)
                if prev is None or (p.get("updated_at") or "") > (prev.get("updated_at") or ""):
                    open_pr_by_branch[hb] = p
        elif p["state"] in ("MERGED", "CLOSED"):
            if isinstance(pnum, int):
                closed_pr_by_num[pnum] = p
            if hb:
                prev = closed_pr_by_branch.get(hb)
                if prev is None or (p.get("updated_at") or "") > (prev.get("updated_at") or ""):
                    closed_pr_by_branch[hb] = p
            msha = p.get("merge_commit_sha") or ""
            if msha:
                merged_commit_to_pr[msha] = p

    latest_by_wf_branch: dict[tuple[str, str], tuple[str, int]] = {}
    for r in runs:
        key = (r.get("workflow") or "", r.get("branch") or "")
        rank = (r.get("created_at") or "", int(r.get("id") or 0))
        prev_rank = latest_by_wf_branch.get(key)
        if prev_rank is None or rank > prev_rank:
            latest_by_wf_branch[key] = rank

    for r in runs:
        br = r.get("branch") or ""
        ev = (r.get("event") or "").lower()
        wf = r.get("workflow") or ""
        sha = r.get("head_sha") or ""
        title = r.get("title") or ""
        rank = (r.get("created_at") or "", int(r.get("id") or 0))
        superseded = False
        reason = ""
        pr_number: int | None = None
        belongs_to_open_pr = False

        if br in open_pr_by_branch:
            opr = open_pr_by_branch[br]
            pr_number = opr.get("number")
            if sha and opr.get("head_sha") and sha != opr["head_sha"]:
                superseded = True
                reason = f"PR #{opr['number']} 已有新提交"
            elif latest_by_wf_branch.get((wf, br), rank) > rank:
                superseded = True
                reason = "已有更新运行"
            else:
                belongs_to_open_pr = True
        else:
            # Not tied to any currently OPEN PR -> always superseded/hidden by default
            superseded = True
            matched_closed: dict[str, Any] | None = None
            if sha and sha in merged_commit_to_pr:
                matched_closed = merged_commit_to_pr[sha]
            elif br in closed_pr_by_branch and (ev in ("pull_request", "pull_request_target") or br not in ("main", "master")):
                matched_closed = closed_pr_by_branch[br]
            else:
                tm = _PR_NUM_IN_TITLE_RE.search(title)
                if tm:
                    matched_closed = closed_pr_by_num.get(int(tm.group(1)))

            if matched_closed is not None:
                pr_number = matched_closed.get("number")
                reason = (
                    f"PR #{matched_closed['number']} 已合并"
                    if matched_closed["state"] == "MERGED"
                    else f"PR #{matched_closed['number']} 已关闭"
                )
            elif ev == "push" and br in ("main", "master"):
                reason = "已合入主分支"
            else:
                reason = "非开启 PR"

        r["pr_number"] = pr_number
        r["belongs_to_open_pr"] = belongs_to_open_pr
        r["superseded"] = superseded
        r["superseded_reason"] = reason

    errors = [e for e in (err_prs, err_issues, err_runs) if e]
    result = {
        "ok": ok_prs or ok_issues or ok_runs,
        "schema_version": GITHUB_CACHE_SCHEMA_VERSION,
        "repo_slug": remote_slug,
        "repo_path": repo_path,
        "branch": current_branch,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "from_cache": False,
        "errors": errors,
        "prs": prs,
        "issues": issues,
        "runs": runs,
        "summary": {
            "open_prs": sum(1 for p in prs if p["state"] == "OPEN"),
            "total_prs": len(prs),
            "failing_prs": sum(1 for p in prs if p["state"] == "OPEN" and p["ci"]["overall"] == "failure"),
            "pending_prs": sum(1 for p in prs if p["state"] == "OPEN" and p["ci"]["overall"] == "pending"),
            "open_issues": sum(1 for i in issues if i["state"] == "OPEN"),
            "total_issues": len(issues),
            "failing_runs": sum(1 for r in runs if not r["superseded"] and r["conclusion"] == "failure"),
            "active_runs": sum(
                1
                for r in runs
                if not r["superseded"]
                and (
                    r["status"] != "completed"
                    or r["conclusion"] not in ("success", "cancelled", "canceled", "skipped", "neutral", "stale")
                )
            ),
            "total_runs": len(runs),
        },
    }
    _CACHE[repo_path] = (now, result)
    if store is not None and result["ok"]:
        store.save_cached_github(repo_path, result)
    return result
