#!/usr/bin/env python3
"""Lightweight zero-dependency CLI signal waiter for review-pane PR state transitions.

Designed to be launched as a background command in Antigravity (AGY) so active-CI PRs
wake the current session immediately upon transition with zero blocking and zero polling,
while normal/no-CI or already-settled PRs return immediately (0ms wait).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_SIDECAR_URL_FILE = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_url.txt"
)
DEFAULT_TARGET_STATES = "ready_to_merge,review_findings,ci_failed,conflict,merged,closed"
DEFAULT_TIMEOUT_SEC = 600.0
MAX_TIMEOUT_SEC = 1800.0
SIDECAR_SLICE_MAX_SEC = 300.0

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def resolve_sidecar_url(url_override: str | None = None, port_override: int | None = None) -> str:
    if url_override and url_override.strip():
        return url_override.strip().rstrip("/")
    if port_override is not None:
        if port_override <= 0 or port_override > 65535:
            raise ValueError(f"Invalid sidecar port: {port_override}")
        return f"http://127.0.0.1:{port_override}"

    env_url = os.environ.get("REVIEW_PANE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")

    file_override = os.environ.get("REVIEW_PANE_SIDECAR_URL_FILE", "").strip()
    url_file = Path(file_override).expanduser() if file_override else DEFAULT_SIDECAR_URL_FILE
    try:
        if url_file.is_file():
            content = url_file.read_text(encoding="utf-8").strip()
            if content:
                return content.splitlines()[0].strip().rstrip("/")
    except OSError as exc:
        raise RuntimeError(f"Failed reading sidecar discovery file {url_file}: {exc}") from exc

    raise RuntimeError(
        f"Review-pane sidecar URL not found. Expected {url_file}, REVIEW_PANE_URL, --url, or --port."
    )


def parse_pr_csv(raw: str) -> str:
    tokens = [t.strip() for t in (raw or "").split(",") if t.strip()]
    if not tokens:
        raise ValueError("--pr requires one or more positive PR numbers")
    nums: list[int] = []
    for tok in tokens:
        try:
            num = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid PR number: {tok!r}") from exc
        if num <= 0:
            raise ValueError(f"PR number must be positive: {num}")
        nums.append(num)
    return ",".join(str(n) for n in sorted(set(nums)))


def _http_get_wait(base_url: str, query: dict[str, str], http_timeout: float) -> dict[str, Any]:
    qs = urllib.parse.urlencode({k: v for k, v in query.items() if v != ""})
    full_url = f"{base_url}/api/prs/wait?{qs}" if qs else f"{base_url}/api/prs/wait"
    headers = {"Accept": "application/json"}
    token = os.environ.get("REVIEW_PANE_TOKEN", "").strip()
    if token:
        headers["X-Sidecar-Token"] = token

    req = urllib.request.Request(full_url, headers=headers, method="GET")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=http_timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        detail = body or exc.reason
        raise RuntimeError(f"Sidecar HTTP {exc.code} on /api/prs/wait: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach review-pane sidecar at {base_url}: {exc.reason}") from exc


def summarize_pr(pr: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": pr.get("number"),
        "title": pr.get("title", ""),
        "state": pr.get("state", ""),
        "has_ci": bool(pr.get("has_ci", False)),
        "awaiting_ci": bool(pr.get("awaiting_ci", False)),
        "head_sha": pr.get("head_sha", ""),
        "mergeable": pr.get("mergeable", ""),
        "checks_summary": pr.get("checks_summary") or {},
        "review": pr.get("review") or {},
        "url": pr.get("url", ""),
    }


def summarize_wait_response(result: dict[str, Any]) -> dict[str, Any]:
    timed_out = bool(result.get("timed_out", False))
    changed = bool(result.get("changed", False))
    immediate = bool(result.get("immediate", False))
    reason = str(result.get("reason") or ("timeout" if timed_out else "transitioned"))
    prs_raw = result.get("prs") or []
    return {
        "ok": bool(result.get("ok", True)),
        "immediate": immediate,
        "reason": reason,
        "changed": changed,
        "timed_out": timed_out,
        "version": int(result.get("version") or 0),
        "prs": [summarize_pr(p) for p in prs_raw if isinstance(p, dict)],
    }


def wait_for_pr_signal(
    *,
    pr_csv: str,
    repo: str | None = None,
    target_states: str = DEFAULT_TARGET_STATES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    all_prs: bool = False,
    no_refresh: bool = False,
    since_version: int | None = None,
    url_override: str | None = None,
    port_override: int | None = None,
    slice_max_sec: float = SIDECAR_SLICE_MAX_SEC,
) -> dict[str, Any]:
    pr_param = parse_pr_csv(pr_csv)
    base_url = resolve_sidecar_url(url_override=url_override, port_override=port_override)
    total_timeout = max(0.0, min(float(timeout_sec), MAX_TIMEOUT_SEC))
    slice_cap = max(0.05, min(float(slice_max_sec), SIDECAR_SLICE_MAX_SEC))

    deadline = time.monotonic() + total_timeout
    current_since = since_version
    first_iter = True
    last_resp: dict[str, Any] = {
        "ok": True,
        "immediate": False,
        "reason": "timeout",
        "changed": False,
        "timed_out": True,
        "version": 0,
        "prs": [],
    }

    while True:
        remaining = max(0.0, deadline - time.monotonic())
        slice_timeout = 0.0 if total_timeout <= 0.0 else min(remaining, slice_cap)

        query: dict[str, str] = {
            "pr": pr_param,
            "only_pending_ci": "0" if all_prs else "1",
            "timeout": f"{slice_timeout:.3f}",
        }
        if repo and repo.strip():
            query["repo"] = repo.strip()
        if target_states and target_states.strip():
            query["target_states"] = target_states.strip()
        if first_iter and not no_refresh:
            query["refresh"] = "1"
        if current_since is not None:
            query["since_version"] = str(current_since)

        extra_http = 35.0 if query.get("refresh") == "1" else 20.0
        resp = _http_get_wait(base_url, query, http_timeout=slice_timeout + extra_http)
        last_resp = resp
        first_iter = False

        if resp.get("immediate") or resp.get("changed") or not resp.get("timed_out"):
            break

        if current_since is None and resp.get("version") is not None:
            try:
                current_since = int(resp["version"])
            except (TypeError, ValueError):
                pass

        if total_timeout <= 0.0 or (deadline - time.monotonic()) <= 0.05:
            break

    return summarize_wait_response(last_resp)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-pane-pr-wait",
        description=(
            "Wait for a PR CI/Review state transition signal from the review-pane sidecar. "
            "Returns immediately for normal/no-CI or already-settled PRs unless --all-prs is set."
        ),
    )
    parser.add_argument(
        "--pr",
        required=True,
        help="PR number or comma-separated PR numbers (e.g. 42 or 42,43).",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Optional GitHub repository slug in 'owner/repo' format.",
    )
    parser.add_argument(
        "--target-states",
        default=DEFAULT_TARGET_STATES,
        help=f"Comma-separated target PR states (default: {DEFAULT_TARGET_STATES}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"Total wait timeout in seconds (default: {int(DEFAULT_TIMEOUT_SEC)}, max: {int(MAX_TIMEOUT_SEC)}).",
    )
    parser.add_argument(
        "--all-prs",
        action="store_true",
        help="Wait even on no-CI or already-settled PRs (sets only_pending_ci=0).",
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Skip initial live GitHub refresh before evaluating immediate return vs wait.",
    )
    parser.add_argument(
        "--since-version",
        type=int,
        default=None,
        help="Optional last observed state_version; wake only on transitions newer than this version.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override sidecar localhost port.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override sidecar base URL (e.g. http://127.0.0.1:42987).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = wait_for_pr_signal(
            pr_csv=args.pr,
            repo=args.repo,
            target_states=args.target_states,
            timeout_sec=args.timeout,
            all_prs=args.all_prs,
            no_refresh=args.no_refresh,
            since_version=args.since_version,
            url_override=args.url,
            port_override=args.port,
        )
    except Exception as exc:
        err_payload = {"ok": False, "error": str(exc)}
        sys.stderr.write(json.dumps(err_payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stderr.flush()
        return 1

    sys.stdout.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
