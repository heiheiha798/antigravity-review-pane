#!/usr/bin/env python3
"""Thin zero-dependency MCP stdio bridge for the review-pane PR State Machine server."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


MCP_SERVER_INFO = {"name": "review-pane-pr-state", "version": "0.1.0"}
DEFAULT_SIDECAR_URL_FILE = (
    Path.home() / ".gemini" / "antigravity" / "review-pane-data" / "sidecar_url.txt"
)
MAX_TIMEOUT_SEC = 300.0
DEFAULT_TIMEOUT_SEC = 120.0

TOOLS: list[dict[str, Any]] = [
    {
        "name": "pr_state",
        "description": (
            "Instant read of the centralized PR state machine from the running review-pane sidecar "
            "(ci_failed, review_findings, ci_running, review_pending, ready_to_merge, conflict, merged, closed). "
            "Set refresh=true to force a live GitHub refresh before returning."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": {
                    "type": "string",
                    "description": "Optional GitHub repository slug in 'owner/repo' format.",
                },
                "pr": {
                    "oneOf": [
                        {"type": "integer"},
                        {"type": "string"},
                        {"type": "array", "items": {"type": "integer"}},
                    ],
                    "description": "Optional PR number, comma-separated PR numbers, or list of PR numbers to filter.",
                },
                "refresh": {
                    "type": "boolean",
                    "description": "If true, force a live refresh from GitHub via the sidecar before returning (default false).",
                },
            },
        },
    },
    {
        "name": "pr_wait_transition",
        "description": (
            "Event-driven long-poll waiting for one or more PRs to transition state "
            "(CI pass/fail, Agent Review ZERO/FINDINGS, ready_to_merge, conflict, merged, closed). "
            "By default (only_pending_ci=true), normal/no-CI or already-settled PRs return immediately "
            "(immediate=true, reason='no_pending_ci') without waiting; it only blocks when a matched PR "
            "has active pending CI or review (awaiting_ci=true). "
            "For long CI waits without blocking the current AGY turn, prefer launching "
            "`bin/review-pane-pr-wait --pr <num>` as a background command so AGY natively wakes the "
            "current session immediately upon PR signal."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pr": {
                    "oneOf": [
                        {"type": "integer"},
                        {"type": "string"},
                        {"type": "array", "items": {"type": "integer"}},
                    ],
                    "description": "PR number (or list / comma-separated list of PR numbers) to watch.",
                },
                "repo": {
                    "type": "string",
                    "description": "Optional GitHub repository slug in 'owner/repo' format.",
                },
                "since_version": {
                    "type": "integer",
                    "description": "Optional last observed state_version; wake only on transitions newer than this version.",
                },
                "target_states": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": (
                        "Optional canonical state(s) to wait for: ci_failed, review_findings, "
                        "ci_running, review_pending, ready_to_merge, conflict, merged, closed."
                    ),
                },
                "only_pending_ci": {
                    "type": "boolean",
                    "description": (
                        "If true (default), return immediately for no-CI or already-settled PRs and "
                        "only block when at least one matched PR has pending CI/Review (awaiting_ci=true). "
                        "Set false to wait for transitions on any PR regardless of CI status."
                    ),
                },
                "refresh": {
                    "type": "boolean",
                    "description": "If true, force a live GitHub refresh before evaluating immediate return vs wait (default false).",
                },
                "timeout_sec": {
                    "type": "number",
                    "description": "Maximum seconds to wait before returning cleanly (default 120, max 300).",
                },
            },
            "required": ["pr"],
        },
    },
]

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _log(msg: str) -> None:
    sys.stderr.write(f"[pr-state-mcp] {msg}\n")
    sys.stderr.flush()


def resolve_sidecar_url() -> str:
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
        f"Review-pane sidecar URL not found. Expected {url_file} or REVIEW_PANE_URL environment variable."
    )


def _format_pr_param(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        raise ValueError("'pr' must be an integer, string, or list of integers")
    if isinstance(val, int):
        if val <= 0:
            raise ValueError(f"'pr' must be positive: {val}")
        return str(val)
    if isinstance(val, (list, tuple)):
        parts: list[str] = []
        for item in val:
            if isinstance(item, bool):
                raise ValueError("'pr' items must be positive integers")
            num = int(item)
            if num <= 0:
                raise ValueError(f"'pr' number must be positive: {num}")
            parts.append(str(num))
        return ",".join(parts)
    if isinstance(val, str):
        tokens = [t.strip() for t in val.split(",") if t.strip()]
        if not tokens:
            return ""
        parts = []
        for tok in tokens:
            num = int(tok)
            if num <= 0:
                raise ValueError(f"'pr' number must be positive: {num}")
            parts.append(str(num))
        return ",".join(parts)
    raise ValueError("'pr' must be an integer, string, or list of integers")


def _format_target_states(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        tokens = [t.strip().lower() for t in val.split(",") if t.strip()]
        return ",".join(tokens)
    if isinstance(val, (list, tuple)):
        tokens = [str(t).strip().lower() for t in val if str(t).strip()]
        return ",".join(tokens)
    raise ValueError("'target_states' must be a string or list of strings")


def _http_get_json(path: str, query: dict[str, str], timeout_sec: float) -> dict[str, Any]:
    base_url = resolve_sidecar_url()
    qs = urllib.parse.urlencode({k: v for k, v in query.items() if v != ""})
    full_url = f"{base_url}{path}?{qs}" if qs else f"{base_url}{path}"
    headers = {"Accept": "application/json"}
    token = os.environ.get("REVIEW_PANE_TOKEN", "").strip()
    if token:
        headers["X-Sidecar-Token"] = token

    req = urllib.request.Request(full_url, headers=headers, method="GET")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        detail = body or exc.reason
        raise RuntimeError(f"Sidecar HTTP {exc.code} on {path}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach review-pane sidecar at {base_url}: {exc.reason}") from exc


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")

    if name == "pr_state":
        query: dict[str, str] = {}
        repo = str(arguments.get("repo") or "").strip()
        if repo:
            query["repo"] = repo
        pr_str = _format_pr_param(arguments.get("pr"))
        if pr_str:
            query["pr"] = pr_str
        refresh = bool(arguments.get("refresh", False))
        if refresh:
            query["refresh"] = "1"
        http_timeout = 35.0 if refresh else 15.0
        return _http_get_json("/api/prs/state", query, timeout_sec=http_timeout)

    if name == "pr_wait_transition":
        pr_str = _format_pr_param(arguments.get("pr"))
        if not pr_str:
            raise ValueError("pr_wait_transition requires a valid 'pr' number or list of PR numbers")
        query = {"pr": pr_str}
        repo = str(arguments.get("repo") or "").strip()
        if repo:
            query["repo"] = repo
        since_ver = arguments.get("since_version")
        if since_ver is not None:
            if isinstance(since_ver, bool):
                raise ValueError("'since_version' must be an integer")
            query["since_version"] = str(int(since_ver))
        states_str = _format_target_states(arguments.get("target_states"))
        if states_str:
            query["target_states"] = states_str
        only_pending_ci = arguments.get("only_pending_ci")
        if only_pending_ci is None:
            query["only_pending_ci"] = "1"
        else:
            if not isinstance(only_pending_ci, bool):
                raise ValueError("'only_pending_ci' must be a boolean")
            query["only_pending_ci"] = "1" if only_pending_ci else "0"
        refresh = arguments.get("refresh")
        if refresh is not None:
            if not isinstance(refresh, bool):
                raise ValueError("'refresh' must be a boolean")
            if refresh:
                query["refresh"] = "1"
        raw_timeout = arguments.get("timeout_sec")
        timeout_sec = (
            max(0.0, min(float(raw_timeout), MAX_TIMEOUT_SEC))
            if raw_timeout is not None
            else DEFAULT_TIMEOUT_SEC
        )
        query["timeout"] = str(timeout_sec)
        extra = 35.0 if refresh else 15.0
        return _http_get_json("/api/prs/wait", query, timeout_sec=timeout_sec + extra)

    raise KeyError(name)


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    if "id" not in msg:
        return None

    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    try:
        if method == "initialize":
            proto = params.get("protocolVersion")
            protocol_version = proto if isinstance(proto, str) and proto else "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": MCP_SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = call_tool(tool_name, tool_args)
            except KeyError:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def run_stdio_server() -> None:
    stdout_lock = threading.Lock()
    workers: set[threading.Thread] = set()
    workers_lock = threading.Lock()

    def write_response(resp: dict[str, Any]) -> None:
        line = json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n"
        with stdout_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def dispatch(msg: dict[str, Any]) -> None:
        resp = handle_rpc_message(msg)
        if resp is not None:
            write_response(resp)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _log(f"ignoring malformed JSON line: {exc}")
            continue
        if not isinstance(msg, dict):
            continue
        if "id" not in msg:
            continue

        # Run fast control messages inline, long-running tools in threads so ping/pr_state stay responsive
        if msg.get("method") == "tools/call":
            t = threading.Thread(target=dispatch, args=(msg,), daemon=True)
            with workers_lock:
                workers.add(t)
            t.start()

            def _reap() -> None:
                with workers_lock:
                    dead = [w for w in workers if not w.is_alive()]
                    for w in dead:
                        workers.discard(w)

            _reap()
        else:
            dispatch(msg)

    # Wait for any in-flight tool calls before exiting on stdin EOF
    with workers_lock:
        remaining = list(workers)
    for t in remaining:
        t.join(timeout=MAX_TIMEOUT_SEC + 20.0)


if __name__ == "__main__":
    run_stdio_server()
