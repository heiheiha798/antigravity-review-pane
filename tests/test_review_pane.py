from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import server.conversations as conversations
from server.colab_info import (
    COLAB_KEEPALIVE,
    ColabKeepaliveManager,
    ColabPollerManager,
    _parse_supported_variants,
    get_colab_cli_options,
    stop_colab_session,
)
from server.engine import build_local_snapshot
from server.git_info import parse_github_slug
from server.github_info import GITHUB_CACHE_SCHEMA_VERSION, get_github_data
from server.pr_state import (
    PRStateTracker,
    classify_pr_state,
    extract_agent_review_from_comments,
    normalize_checks,
    parse_agent_review_result,
)
from server.sidecar_http import create_sidecar_server, write_sidecar_url_file
from server.state import ReviewStateStore
from server.transcript import TranscriptTailer


class TestTranscriptTailer(unittest.TestCase):
    def _write_lines(self, path: Path, objs: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for obj in objs:
                fh.write(json.dumps(obj) + "\n")

    def test_parallel_run_command_and_background_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "transcript.jsonl"
            self._write_lines(
                tpath,
                [
                    {
                        "step_index": 10,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T10:00:00Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "update_focus", "args": {"focus": '"Running tests"'}},
                            {"name": "run_command", "args": {"CommandLine": '"sleep 100"', "toolSummary": '"BG watch"'}},
                            {"name": "run_command", "args": {"CommandLine": '"echo hi"', "toolSummary": '"Sync echo"'}},
                        ],
                    },
                    {"step_index": 11, "type": "GENERIC", "created_at": "2026-12-15T10:00:01Z", "content": "OK"},
                    {
                        "step_index": 12,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T10:00:01Z",
                        "content": "Created At: 2026-12-15T10:00:01Z\nTool is running as a background task with task id: sess/task-12\n",
                    },
                    {
                        "step_index": 13,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T10:00:02Z",
                        "content": "Created At: 2026-12-15T10:00:01Z\nCompleted At: 2026-12-15T10:00:02Z\nCommand exited with code 0.\n\nCommand output:\nhi\n",
                    },
                ],
            )
            snap = TranscriptTailer().poll("sess", tpath)
            self.assertEqual(snap["focus"], "Running tests")
            self.assertEqual(len(snap["running_tasks"]), 1)
            self.assertEqual(snap["running_tasks"][0]["task_id"], "task-12")
            self.assertEqual(snap["running_tasks"][0]["summary"], "BG watch")

    def test_stdout_quoting_bg_task_text_not_misclassified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "transcript.jsonl"
            self._write_lines(
                tpath,
                [
                    {
                        "step_index": 20,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T10:01:00Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": '"grep task transcript"', "toolSummary": '"Inspect log"'}},
                        ],
                    },
                    {
                        "step_index": 21,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T10:01:01Z",
                        "content": (
                            "Created At: 2026-12-15T10:01:00Z\n"
                            "Completed At: 2026-12-15T10:01:01Z\n"
                            "Command exited with code 0.\n\n"
                            "Command output:\n"
                            "Tool is running as a background task with task id: sess/task-999\n"
                        ),
                    },
                ],
            )
            snap = TranscriptTailer().poll("sess", tpath)
            self.assertEqual(snap["running_tasks"], [])

    def test_manage_task_kill_and_step_canceled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "transcript.jsonl"
            self._write_lines(
                tpath,
                [
                    {
                        "step_index": 30,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T10:02:00Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": '"long_job"', "toolSummary": '"Long job"'}},
                            {"name": "run_command", "args": {"CommandLine": '"cancel_me"', "toolSummary": '"Canceled cmd"'}},
                        ],
                    },
                    {
                        "step_index": 31,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T10:02:01Z",
                        "content": "Created At: 2026-12-15T10:02:00Z\nTool is running as a background task with task id: sess/task-31\n",
                    },
                    {
                        "step_index": 32,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T10:02:02Z",
                        "content": "Created At: 2026-12-15T10:02:00Z\nCompleted At: 2026-12-15T10:02:02Z\nStep was canceled",
                    },
                    {
                        "step_index": 33,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T10:02:05Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "manage_task", "args": {"Action": '"kill"', "TaskId": '"sess/task-31"'}},
                        ],
                    },
                ],
            )
            snap = TranscriptTailer().poll("sess", tpath)
            self.assertEqual(snap["running_tasks"], [])


class TestGitHubSupersededRuns(unittest.TestCase):
    def test_superseded_merged_pr_and_updated_sha_and_newer_run(self) -> None:
        fake_prs = [
            {
                "number": 10,
                "title": "Active PR",
                "state": "OPEN",
                "isDraft": False,
                "author": {"login": "dev"},
                "headRefName": "feat/active",
                "headRefOid": "sha-new",
                "baseRefName": "main",
                "updatedAt": "2026-12-15T05:00:00Z",
                "url": "https://github.com/org/repo/pull/10",
                "statusCheckRollup": [],
                "labels": [],
            },
            {
                "number": 9,
                "title": "Merged PR",
                "state": "MERGED",
                "isDraft": False,
                "author": {"login": "dev"},
                "headRefName": "feat/merged",
                "headRefOid": "sha-merged",
                "baseRefName": "main",
                "updatedAt": "2026-12-15T04:00:00Z",
                "url": "https://github.com/org/repo/pull/9",
                "statusCheckRollup": [{"name": "CI", "status": "COMPLETED", "conclusion": "FAILURE"}],
                "labels": [],
            },
        ]
        fake_runs = [
            # Active failing run on open PR latest commit -> NOT superseded
            {
                "databaseId": 105,
                "displayTitle": "Active PR new commit",
                "name": "CI",
                "headBranch": "feat/active",
                "headSha": "sha-new",
                "status": "completed",
                "conclusion": "failure",
                "event": "pull_request",
                "createdAt": "2026-12-15T05:00:00Z",
                "updatedAt": "2026-12-15T05:01:00Z",
                "url": "https://github.com/org/repo/actions/runs/105",
            },
            # Old failing run on open PR old commit -> superseded by newer commit SHA
            {
                "databaseId": 104,
                "displayTitle": "Active PR old commit",
                "name": "Lint",
                "headBranch": "feat/active",
                "headSha": "sha-old",
                "status": "completed",
                "conclusion": "failure",
                "event": "pull_request",
                "createdAt": "2026-12-15T04:50:00Z",
                "updatedAt": "2026-12-15T04:51:00Z",
                "url": "https://github.com/org/repo/actions/runs/104",
            },
            # Failing run on already-merged PR -> superseded by PR #9 merge
            {
                "databaseId": 103,
                "displayTitle": "Merged PR advisory",
                "name": "Review",
                "headBranch": "feat/merged",
                "headSha": "sha-merged",
                "status": "completed",
                "conclusion": "failure",
                "event": "pull_request",
                "createdAt": "2026-12-15T04:00:00Z",
                "updatedAt": "2026-12-15T04:01:00Z",
                "url": "https://github.com/org/repo/actions/runs/103",
            },
            # Newer main push succeeded -> supersedes older main push failure
            {
                "databaseId": 102,
                "displayTitle": "Fix main",
                "name": "CI",
                "headBranch": "main",
                "headSha": "sha-main-2",
                "status": "completed",
                "conclusion": "success",
                "event": "push",
                "createdAt": "2026-12-15T04:10:00Z",
                "updatedAt": "2026-12-15T04:15:00Z",
                "url": "https://github.com/org/repo/actions/runs/102",
            },
            {
                "databaseId": 101,
                "displayTitle": "Broken main",
                "name": "CI",
                "headBranch": "main",
                "headSha": "sha-main-1",
                "status": "completed",
                "conclusion": "failure",
                "event": "push",
                "createdAt": "2026-12-15T03:00:00Z",
                "updatedAt": "2026-12-15T03:05:00Z",
                "url": "https://github.com/org/repo/actions/runs/101",
            },
        ]

        def fake_run_gh(_repo: str, args: list[str], timeout: float = 14.0):
            if args[0] == "pr":
                if "open" in args:
                    return True, [p for p in fake_prs if p["state"] == "OPEN"], ""
                return True, [p for p in fake_prs if p["state"] != "OPEN"], ""
            if args[0] == "issue":
                if "open" in args:
                    return True, [{"number": 42, "title": "Old open issue", "state": "OPEN", "author": {"login": "dev"}, "labels": [], "assignees": [], "updatedAt": "2026-12-01T00:00:00Z", "comments": [], "url": "https://github.com/org/repo/issues/42"}], ""
                return True, [{"number": 99, "title": "Recent closed issue", "state": "CLOSED", "author": {"login": "dev"}, "labels": [], "assignees": [], "updatedAt": "2026-12-15T00:00:00Z", "comments": [], "url": "https://github.com/org/repo/issues/99"}], ""
            return True, fake_runs, ""

        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch("server.github_info._read_git_meta_fast", return_value=("feat/active", "git@github.com:org/repo.git", False)),
                mock.patch("server.github_info._run_gh", side_effect=fake_run_gh),
            ):
                res = get_github_data(td, force=True)

        self.assertTrue(res["ok"])
        self.assertEqual(res["schema_version"], GITHUB_CACHE_SCHEMA_VERSION)
        self.assertEqual(res["summary"]["open_issues"], 1)
        self.assertEqual(res["summary"]["total_issues"], 2)
        self.assertEqual(res["summary"]["failing_runs"], 1)
        by_id = {r["id"]: r for r in res["runs"]}
        self.assertFalse(by_id[105]["superseded"])
        self.assertTrue(by_id[104]["superseded"])
        self.assertTrue(by_id[103]["superseded"])
        self.assertTrue(by_id[101]["superseded"])
        # Merged PR strips historical checks array
        merged_pr = next(p for p in res["prs"] if p["number"] == 9)
        self.assertEqual(merged_pr["ci"]["checks"], [])


class TestColabAndState(unittest.TestCase):
    def test_parse_cli_variants_and_mock_poller(self) -> None:
        sample_help = """
        │ --gpu <str> GPU accelerator variant. Supported: T4, L4, G4, │
        │             H100, A100.                                      │
        │ --high-mem <bool> High RAM.                                  │
        """
        self.assertEqual(_parse_supported_variants(sample_help, "--gpu"), ["T4", "L4", "G4", "H100", "A100"])

        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "colab"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "a = sys.argv[1:]\n"
                "if a[:2] == ['new', '--help']:\n"
                "    print('--gpu <str> Supported: T4, A100.\\n--high-mem <bool>')\n"
                "    sys.exit(0)\n"
                "if a[:1] == ['new']:\n"
                "    print('unavailable', file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "if a[:1] == ['stop']:\n"
                "    print('stopped')\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            with mock.patch.dict(os.environ, {"COLAB_CLI_BIN": str(fake_bin)}):
                opts = get_colab_cli_options(force=True)
                self.assertEqual(opts["gpu_candidates"], ["T4", "A100"])
                poller = ColabPollerManager()
                self.assertFalse(poller.start(gpu="BOGUS")["ok"])
                started = poller.start(gpu="A100", session_name="test-a100", interval_sec=10)
                self.assertTrue(started["ok"])
                self.assertEqual(started["poller"]["interval_sec"], 60)
                for _ in range(30):
                    if poller.get_state()["attempt"] >= 1:
                        break
                    time.sleep(0.05)
                stopped = poller.stop()
                self.assertTrue(stopped["was_running"])
                self.assertEqual(poller.get_state()["status"], "cancelled")
                self.assertTrue(stop_colab_session("test-a100")["ok"])

    def test_state_store_and_slug(self) -> None:
        self.assertEqual(parse_github_slug("git@github.com:org/repo.git"), "org/repo")
        self.assertEqual(parse_github_slug("https://github.com/org/repo"), "org/repo")
        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            store.set_pref("last_session_id", "abc")
            self.assertEqual(store.get_pref("last_session_id"), "abc")
            wm = store.set_watermark("abc", 42)
            self.assertEqual(wm["last_reviewed_step"], 42)
            self.assertEqual(store.get_watermark("abc")["last_reviewed_step"], 42)
            store.clear_watermark("abc")
            self.assertIsNone(store.get_watermark("abc"))


class TestColabKeepalive(unittest.TestCase):
    def _write_sessions(self, cfg_dir: Path, payload: dict) -> None:
        (cfg_dir / "sessions.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_ping_idle_stale_session_and_skip_recent_ping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            now_ts = 1_750_000_000.0
            stale_str = datetime.fromtimestamp(now_ts - 600).strftime("%Y-%m-%d %H:%M:%S")
            self._write_sessions(
                cfg,
                {
                    "colab-a100": {
                        "name": "colab-a100",
                        "accelerator": "A100",
                        "running": None,
                        "last_execution": ["stdin", None, stale_str],
                    }
                },
            )
            fake_proc = subprocess.CompletedProcess(args=["colab"], returncode=0, stdout="keepalive\n", stderr="")
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)

            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.run", return_value=fake_proc) as run_mock,
                mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:7890"}),
            ):
                state = ka.tick_once(now=now_ts)

                self.assertEqual(run_mock.call_count, 1)
                args, kwargs = run_mock.call_args
                self.assertEqual(args[0], ["/usr/local/bin/colab", "exec", "-s", "colab-a100", "--timeout", "30"])
                self.assertEqual(kwargs["input"], 'print("keepalive")\n')
                self.assertEqual(kwargs["timeout"], 45.0)
                self.assertEqual(kwargs["env"]["NO_COLOR"], "1")
                self.assertEqual(kwargs["env"]["HTTPS_PROXY"], "http://127.0.0.1:7890")

                sess_state = state["sessions"]["colab-a100"]
                self.assertEqual(sess_state["last_status"], "ok")
                self.assertEqual(sess_state["ping_count"], 1)
                self.assertEqual(sess_state["last_error"], "")
                self.assertEqual(state["total_pings"], 1)

                # Immediately ticking again within interval_sec * 0.8 skips based on last_ping_at
                state2 = ka.tick_once(now=now_ts + 60.0)
                self.assertEqual(run_mock.call_count, 1)
                self.assertEqual(state2["sessions"]["colab-a100"]["last_status"], "skipped_recent")
                self.assertEqual(state2["sessions"]["colab-a100"]["ping_count"], 1)

    def test_skip_running_session_busy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self._write_sessions(
                cfg,
                {
                    "colab-a100": {
                        "name": "colab-a100",
                        "accelerator": "A100",
                        "running": "remote_gpu.py",
                        "last_execution": None,
                    }
                },
            )
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.run") as run_mock,
            ):
                state = ka.tick_once(now=1_750_000_000.0)
                run_mock.assert_not_called()
                self.assertEqual(state["sessions"]["colab-a100"]["last_status"], "skipped_busy")
                self.assertEqual(state["sessions"]["colab-a100"]["ping_count"], 0)

    def test_skip_recently_executed_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            now_ts = 1_750_000_000.0
            # Executed 100s ago (< 240 * 0.8 = 192s)
            recent_str = datetime.fromtimestamp(now_ts - 100).strftime("%Y-%m-%d %H:%M:%S")
            self._write_sessions(
                cfg,
                {
                    "colab-l4": {
                        "name": "colab-l4",
                        "accelerator": "L4",
                        "running": None,
                        "last_execution": ["stdin", None, recent_str],
                    }
                },
            )
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.run") as run_mock,
            ):
                state = ka.tick_once(now=now_ts)
                run_mock.assert_not_called()
                self.assertEqual(state["sessions"]["colab-l4"]["last_status"], "skipped_recent")
                self.assertEqual(state["sessions"]["colab-l4"]["ping_count"], 0)

    def test_no_active_sessions_does_not_spawn_colab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self._write_sessions(cfg, {})
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.run") as run_mock,
            ):
                state = ka.tick_once(now=1_750_000_000.0)
                run_mock.assert_not_called()
                self.assertEqual(state["sessions"], {})

    def test_colab_exec_failure_graceful_and_thread_survives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self._write_sessions(
                cfg,
                {
                    "colab-t4": {
                        "name": "colab-t4",
                        "accelerator": "T4",
                        "running": None,
                        "last_execution": None,
                    }
                },
            )
            failed_proc = subprocess.CompletedProcess(
                args=["colab"], returncode=1, stdout="", stderr="Connection reset by peer\n"
            )
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.run", return_value=failed_proc),
            ):
                started = ka.start(interval_sec=120)
                self.assertTrue(started["ok"])
                for _ in range(40):
                    st = ka.get_state()
                    if "colab-t4" in st["sessions"]:
                        break
                    time.sleep(0.02)
                st = ka.get_state()
                self.assertTrue(st["enabled"])
                self.assertIsNotNone(ka._thread)
                self.assertTrue(ka._thread.is_alive())
                self.assertEqual(st["sessions"]["colab-t4"]["last_status"], "error")
                self.assertIn("Connection reset", st["sessions"]["colab-t4"]["last_error"])
                stopped = ka.stop()
                self.assertTrue(stopped["was_enabled"])
                self.assertFalse(ka.get_state()["enabled"])

    def test_http_keepalive_endpoints_and_snapshot_shape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self._write_sessions(cfg, {})
            # Ensure global singleton is stopped before & after test and uses empty temp config dir
            COLAB_KEEPALIVE.stop()
            orig_cfg = COLAB_KEEPALIVE._config_dir
            COLAB_KEEPALIVE._config_dir = cfg
            httpd = create_sidecar_server(port=0, ui_token="test-tok")
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                def post_json(path: str, payload: dict) -> dict:
                    req = Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Sidecar-Token": "test-tok"},
                        method="POST",
                    )
                    with urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        return json.loads(resp.read().decode("utf-8"))

                # Start with interval below 60s -> clamped to 60s
                res_start = post_json("/api/colab/keepalive/start", {"interval_sec": 30})
                self.assertTrue(res_start["ok"])
                self.assertTrue(res_start["keepalive"]["enabled"])
                self.assertEqual(res_start["keepalive"]["interval_sec"], 60)

                # Update interval to 240s while running
                res_upd = post_json("/api/colab/keepalive/start", {"interval_sec": 240})
                self.assertTrue(res_upd["ok"])
                self.assertTrue(res_upd["keepalive"]["enabled"])
                self.assertEqual(res_upd["keepalive"]["interval_sec"], 240)

                # Verify snapshot includes colab_keepalive with expected shape
                with mock.patch("server.colab_info.COLAB_CONFIG_DIR", cfg):
                    snap = build_local_snapshot()
                self.assertIn("colab_keepalive", snap)
                ka_snap = snap["colab_keepalive"]
                self.assertTrue(ka_snap["enabled"])
                self.assertEqual(ka_snap["interval_sec"], 240)
                for key in ("enabled", "interval_sec", "next_check_at", "sessions", "logs"):
                    self.assertIn(key, ka_snap)

                # Stop via HTTP endpoint
                res_stop = post_json("/api/colab/keepalive/stop", {})
                self.assertTrue(res_stop["ok"])
                self.assertTrue(res_stop["was_enabled"])
                self.assertFalse(res_stop["keepalive"]["enabled"])
            finally:
                COLAB_KEEPALIVE.stop()
                COLAB_KEEPALIVE._config_dir = orig_cfg
                httpd.shutdown()
                httpd.server_close()


class TestPRStateMachineAndMCP(unittest.TestCase):
    def _make_raw_pr(
        self,
        *,
        number: int = 42,
        state: str = "OPEN",
        mergeable: str = "MERGEABLE",
        head_sha: str = "abc1234",
        checks: list[dict] | None = None,
        comments: list[dict] | None = None,
    ) -> dict:
        return {
            "number": number,
            "title": f"PR #{number}",
            "state": state,
            "isDraft": False,
            "headRefName": f"feat/pr-{number}",
            "headRefOid": head_sha,
            "baseRefName": "main",
            "updatedAt": "2026-12-15T06:00:00Z",
            "url": f"https://github.com/org/repo/pull/{number}",
            "mergeable": mergeable,
            "statusCheckRollup": checks if checks is not None else [],
            "comments": comments if comments is not None else [],
        }

    def test_parse_agent_review_result_and_all_state_classifications(self) -> None:
        # 1. Direct JSON parsing + latest comment selection + stale SHA filtering
        body_findings = (
            "Summary of review\n"
            "<!-- AGENT_REVIEW_RESULT\n"
            '{"verdict":"FINDINGS","p0":0,"p1":2,"p2":1}\n'
            "-->\n"
        )
        parsed = parse_agent_review_result(body_findings)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["verdict"], "FINDINGS")
        self.assertEqual(parsed["p0"], 0)
        self.assertEqual(parsed["p1"], 2)
        self.assertEqual(parsed["p2"], 1)

        comments = [
            {
                "body": body_findings,
                "updatedAt": "2026-12-15T06:00:00Z",
            },
            {
                "body": 'All fixed!\n<!-- AGENT_REVIEW_RESULT\n{"verdict":"ZERO","p0":0,"p1":0,"p2":1}\n-->',
                "updatedAt": "2026-12-15T06:10:00Z",
            },
        ]
        latest = extract_agent_review_from_comments(comments, head_sha="sha-1")
        self.assertEqual(latest["verdict"], "ZERO")
        self.assertEqual(latest["p0"], 0)
        self.assertEqual(latest["p1"], 0)
        self.assertEqual(latest["p2"], 1)
        self.assertEqual(latest["comment_updated_at"], "2026-12-15T06:10:00Z")

        # Stale head_sha inside AGENT_REVIEW_RESULT is ignored for a newer PR commit
        stale_comments = [
            {
                "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"ZERO","p0":0,"p1":0,"p2":0,"head_sha":"oldsha"}\n-->',
                "updatedAt": "2026-12-15T06:10:00Z",
            }
        ]
        self.assertIsNone(extract_agent_review_from_comments(stale_comments, head_sha="newsha")["verdict"])

        green_ci = [
            {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "Agent Review", "status": "COMPLETED", "conclusion": "SUCCESS"},
        ]

        # 2. ci_failed (non-advisory CI failure)
        checks_failed, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "FAILURE"},
                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_failed, review=latest),
            "ci_failed",
        )

        # Advisory failure does NOT trigger ci_failed
        checks_advisory_fail, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "Coverage (Advisory)", "status": "COMPLETED", "conclusion": "FAILURE"},
                {"name": "Agent Review", "status": "COMPLETED", "conclusion": "SUCCESS"},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_advisory_fail, review=latest),
            "ready_to_merge",
        )

        # 3. ci_running
        checks_running, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "CPU Unit Tests", "status": "IN_PROGRESS", "conclusion": ""},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_running, review=latest),
            "ci_running",
        )

        # 4. review_pending (CI green, Agent Review still running or not yet posted)
        checks_rev_pending, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "Agent Review", "status": "QUEUED", "conclusion": ""},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_rev_pending, review=latest),
            "review_pending",
        )
        checks_green, _ = normalize_checks(green_ci)
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_green, review=None),
            "review_pending",
        )

        # 5. review_findings (CI green, p0>0 or p1>0 or verdict==FINDINGS)
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_green,
                review={"verdict": "FINDINGS", "p0": 0, "p1": 1, "p2": 0},
            ),
            "review_findings",
        )
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_green,
                review={"verdict": "ZERO", "p0": 1, "p1": 0, "p2": 0},
            ),
            "review_findings",
        )

        # 6. ready_to_merge (CI green + Agent Review ZERO + mergeable != CONFLICTING)
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_green, review=latest),
            "ready_to_merge",
        )

        # 7. conflict
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="CONFLICTING", checks=checks_green, review=latest),
            "conflict",
        )

        # 8. merged / closed
        self.assertEqual(
            classify_pr_state(pr_state="MERGED", mergeable="UNKNOWN", checks=checks_failed, review=None),
            "merged",
        )
        self.assertEqual(
            classify_pr_state(pr_state="CLOSED", mergeable="UNKNOWN", checks=checks_failed, review=None),
            "closed",
        )

    def test_condition_instant_wakeup_persistence_and_target_states(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(
                store=store,
                gh_runner=lambda _args, _cwd, _timeout: (False, None, "no network in test"),
                tick_interval_sec=30.0,
            )
            try:
                rec1, changed1 = tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=10,
                        checks=[{"name": "CPU Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                    ),
                )
                self.assertTrue(changed1)
                self.assertEqual(rec1["state"], "ci_running")
                v1 = rec1["state_version"]

                # Re-upserting identical payload does not bump version
                rec1_dup, changed_dup = tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=10,
                        checks=[{"name": "CPU Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                    ),
                )
                self.assertFalse(changed_dup)
                self.assertEqual(rec1_dup["state_version"], v1)

                # Background thread transitions ci_running -> review_pending -> ready_to_merge.
                # Waiter asks for target_states=["ready_to_merge", "ci_failed"] with since_version=v1,
                # so it ignores intermediate review_pending and wakes immediately on ready_to_merge.
                def _updater() -> None:
                    time.sleep(0.05)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=10,
                            checks=[{"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                        ),
                    )
                    time.sleep(0.05)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=10,
                            checks=[
                                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
                                {"name": "Agent Review", "status": "COMPLETED", "conclusion": "SUCCESS"},
                            ],
                            comments=[
                                {
                                    "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"ZERO","p0":0,"p1":0,"p2":0}\n-->',
                                    "updatedAt": "2026-12-15T06:20:00Z",
                                }
                            ],
                        ),
                    )

                updater_thread = threading.Thread(target=_updater, daemon=True)
                t0 = time.monotonic()
                updater_thread.start()
                wait_res = tracker.wait_for_transition(
                    repo="org/repo",
                    pr_numbers=[10],
                    since_version=v1,
                    target_states=["ready_to_merge", "ci_failed"],
                    timeout_sec=5.0,
                )
                elapsed = time.monotonic() - t0
                updater_thread.join(timeout=2.0)

                self.assertTrue(wait_res["changed"])
                self.assertFalse(wait_res["timed_out"])
                self.assertLess(elapsed, 2.0)
                self.assertEqual(wait_res["prs"][0]["state"], "ready_to_merge")
                self.assertGreater(wait_res["version"], v1)

                # Clean timeout when no transition occurs
                timeout_res = tracker.wait_for_transition(
                    repo="org/repo",
                    pr_numbers=[10],
                    since_version=wait_res["version"],
                    timeout_sec=0.06,
                )
                self.assertFalse(timeout_res["changed"])
                self.assertTrue(timeout_res["timed_out"])

                # Verify SQLite persistence across a fresh tracker instance
                tracker2 = PRStateTracker(store=store)
                try:
                    snap2 = tracker2.get_state(repo="org/repo", pr_numbers=[10])
                    self.assertEqual(snap2["count"], 1)
                    self.assertEqual(snap2["prs"][0]["state"], "ready_to_merge")
                    self.assertEqual(snap2["version"], wait_res["version"])
                finally:
                    tracker2.stop()
            finally:
                tracker.stop()

    def test_http_pr_state_and_wait_endpoints_and_discovery_file(self) -> None:
        gh_calls: list[list[str]] = []

        def fake_gh(args: list[str], _cwd: str | None, _timeout: float):
            gh_calls.append(args)
            if args[:2] == ["pr", "view"]:
                return (
                    True,
                    self._make_raw_pr(
                        number=77,
                        checks=[{"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                        comments=[
                            {
                                "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"FINDINGS","p0":0,"p1":1,"p2":2}\n-->',
                                "updatedAt": "2026-12-15T07:00:00Z",
                            }
                        ],
                    ),
                    "",
                )
            return True, [], ""

        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(store=store, gh_runner=fake_gh, tick_interval_sec=30.0)
            httpd = create_sidecar_server(port=0, ui_token="secret-tok", pr_tracker=tracker)
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            opener = build_opener(ProxyHandler({}))

            def get_json(path: str) -> dict:
                with opener.open(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    return json.loads(resp.read().decode("utf-8"))

            try:
                # Discovery file write & 0600 permissions
                url_file = Path(td) / "sidecar_url.txt"
                write_sidecar_url_file(f"http://127.0.0.1:{port}", path=url_file)
                self.assertEqual(url_file.read_text(encoding="utf-8").strip(), f"http://127.0.0.1:{port}")
                self.assertEqual(stat.S_IMODE(url_file.stat().st_mode), 0o600)

                # GET /api/prs/state?refresh=1 triggers mocked gh pr view
                state_res = get_json("/api/prs/state?repo=org/repo&pr=77&refresh=1")
                self.assertTrue(state_res["ok"])
                self.assertEqual(state_res["count"], 1)
                self.assertEqual(state_res["prs"][0]["state"], "review_findings")
                self.assertEqual(state_res["prs"][0]["review"]["p1"], 1)
                self.assertEqual(len(gh_calls), 1)

                # Instant cached read does not invoke gh again
                cached_res = get_json("/api/prs/state?repo=org/repo&pr=77")
                self.assertEqual(cached_res["prs"][0]["state"], "review_findings")
                self.assertEqual(len(gh_calls), 1)

                # Invalid target_states returns HTTP 400
                with self.assertRaises(HTTPError) as ctx:
                    opener.open(f"http://127.0.0.1:{port}/api/prs/wait?target_states=bogus", timeout=5)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()

                # Event-driven GET /api/prs/wait wakes immediately when PR #77 becomes ready_to_merge
                v_before = cached_res["version"]

                def _resolve_findings() -> None:
                    time.sleep(0.06)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=77,
                            checks=[{"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                            comments=[
                                {
                                    "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"ZERO","p0":0,"p1":0,"p2":0}\n-->',
                                    "updatedAt": "2026-12-15T07:05:00Z",
                                }
                            ],
                        ),
                    )

                t_upd = threading.Thread(target=_resolve_findings, daemon=True)
                t0 = time.monotonic()
                t_upd.start()
                wait_res = get_json(
                    f"/api/prs/wait?repo=org/repo&pr=77&since_version={v_before}&target_states=ready_to_merge&timeout=5"
                )
                elapsed = time.monotonic() - t0
                t_upd.join(timeout=2.0)

                self.assertTrue(wait_res["changed"])
                self.assertLess(elapsed, 2.0)
                self.assertEqual(wait_res["prs"][0]["state"], "ready_to_merge")
            finally:
                tracker.stop()
                httpd.shutdown()
                httpd.server_close()

    def test_mcp_stdio_bridge_against_local_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(
                store=store,
                gh_runner=lambda _args, _cwd, _timeout: (False, None, "offline"),
                tick_interval_sec=30.0,
            )
            rec, _ = tracker.upsert_pr(
                "org/repo",
                self._make_raw_pr(
                    number=55,
                    checks=[{"name": "CPU Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                ),
            )
            v0 = rec["state_version"]

            httpd = create_sidecar_server(port=0, ui_token="", pr_tracker=tracker)
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()

            url_file = Path(td) / "sidecar_url.txt"
            write_sidecar_url_file(f"http://127.0.0.1:{port}", path=url_file)

            mcp_script = Path(__file__).resolve().parent.parent / "server" / "pr_state_mcp.py"
            env = dict(os.environ)
            env.pop("REVIEW_PANE_URL", None)
            env["REVIEW_PANE_SIDECAR_URL_FILE"] = str(url_file)

            proc = subprocess.Popen(
                ["python3", "-S", str(mcp_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )

            def rpc(msg: dict) -> dict:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    err_text = proc.stderr.read() if proc.stderr else ""
                    self.fail(f"MCP exited early; stderr={err_text}")
                return json.loads(line)

            try:
                # 1. initialize
                init_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2024-11-05"},
                    }
                )
                self.assertEqual(init_resp["id"], 1)
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "review-pane-pr-state")

                # Notification produces no response
                assert proc.stdin is not None
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
                proc.stdin.flush()

                # 2. tools/list
                list_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                tool_names = [t["name"] for t in list_resp["result"]["tools"]]
                self.assertEqual(tool_names, ["pr_state", "pr_wait_transition"])

                # 3. tools/call pr_state
                state_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "pr_state", "arguments": {"repo": "org/repo", "pr": 55}},
                    }
                )
                state_payload = json.loads(state_resp["result"]["content"][0]["text"])
                self.assertEqual(state_payload["count"], 1)
                self.assertEqual(state_payload["prs"][0]["state"], "ci_running")

                # 4. tools/call pr_wait_transition wakes instantly when background thread merges PR #55
                def _merge_pr() -> None:
                    time.sleep(0.08)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(number=55, state="MERGED"),
                    )

                t_merge = threading.Thread(target=_merge_pr, daemon=True)
                t_merge.start()
                wait_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "pr_wait_transition",
                            "arguments": {
                                "repo": "org/repo",
                                "pr": [55],
                                "since_version": v0,
                                "target_states": ["merged", "ready_to_merge"],
                                "timeout_sec": 5,
                            },
                        },
                    }
                )
                t_merge.join(timeout=2.0)
                wait_payload = json.loads(wait_resp["result"]["content"][0]["text"])
                self.assertTrue(wait_payload["changed"])
                self.assertEqual(wait_payload["prs"][0]["state"], "merged")

                # 5. Unknown tool returns JSON-RPC -32602
                err_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "nonexistent_tool", "arguments": {}},
                    }
                )
                self.assertEqual(err_resp["error"]["code"], -32602)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                tracker.stop()
                httpd.shutdown()
                httpd.server_close()

    def test_waiter_ticker_polls_cold_pr_and_ingest_preserves_review(self) -> None:
        call_count = {"n": 0}

        def fake_gh(args: list[str], _cwd: str | None, _timeout: float):
            call_count["n"] += 1
            if args[:2] == ["pr", "view"]:
                # First poll sees ci_running, second poll sees ready_to_merge
                if call_count["n"] == 1:
                    return (
                        True,
                        self._make_raw_pr(
                            number=88,
                            head_sha="sha-88",
                            checks=[{"name": "CPU Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                        ),
                        "",
                    )
                return (
                    True,
                    self._make_raw_pr(
                        number=88,
                        head_sha="sha-88",
                        checks=[{"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                        comments=[
                            {
                                "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"ZERO","p0":0,"p1":0,"p2":0}\n-->',
                                "updatedAt": "2026-12-15T07:30:00Z",
                            }
                        ],
                    ),
                    "",
                )
            return True, [], ""

        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(
                store=store,
                gh_runner=fake_gh,
                tick_interval_sec=0.08,
                min_refresh_interval_sec=0.02,
            )
            try:
                # Cold wait on untracked PR #88 triggers immediate poll then second tick -> ready_to_merge
                res = tracker.wait_for_transition(
                    repo="org/repo",
                    pr_numbers=[88],
                    target_states=["ready_to_merge"],
                    timeout_sec=3.0,
                )
                self.assertTrue(res["changed"])
                self.assertEqual(res["prs"][0]["state"], "ready_to_merge")
                self.assertGreaterEqual(call_count["n"], 2)

                # Once waiter leaves, ticker thread stops cleanly
                for _ in range(40):
                    if tracker._ticker_thread is None:
                        break
                    time.sleep(0.02)
                self.assertIsNone(tracker._ticker_thread)

                # ingest_github_snapshot without comments preserves existing review on same head_sha
                tracker.ingest_github_snapshot(
                    {
                        "ok": True,
                        "repo_slug": "org/repo",
                        "repo_path": td,
                        "prs": [
                            {
                                "number": 88,
                                "title": "PR #88",
                                "state": "OPEN",
                                "head_branch": "feat/pr-88",
                                "head_sha": "sha-88",
                                "mergeable": "MERGEABLE",
                                "ci": {
                                    "checks": [
                                        {
                                            "name": "CPU Unit Tests",
                                            "workflow": "CI",
                                            "bucket": "passed",
                                            "status": "SUCCESS",
                                            "url": "",
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                )
                snap = tracker.get_state(repo="org/repo", pr_numbers=[88])
                self.assertEqual(snap["prs"][0]["state"], "ready_to_merge")
                self.assertEqual(snap["prs"][0]["review"]["verdict"], "ZERO")

                # ingest_github_snapshot transitions to merged immediately
                tracker.ingest_github_snapshot(
                    {
                        "ok": True,
                        "repo_slug": "org/repo",
                        "repo_path": td,
                        "prs": [
                            {
                                "number": 88,
                                "title": "PR #88",
                                "state": "MERGED",
                                "head_branch": "feat/pr-88",
                                "head_sha": "sha-88",
                                "mergeable": "UNKNOWN",
                                "ci": {"checks": []},
                            }
                        ],
                    }
                )
                snap2 = tracker.get_state(repo="org/repo", pr_numbers=[88])
                self.assertEqual(snap2["prs"][0]["state"], "merged")
            finally:
                tracker.stop()


class TestSubagentObservability(unittest.TestCase):
    def _write_jsonl(self, path: Path, objs: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for obj in objs:
                fh.write(json.dumps(obj) + "\n")

    def test_normalize_timestamp_rejects_go_zero_dates(self) -> None:
        self.assertEqual(conversations._normalize_timestamp("0001-01-01 00:00:00+00:00"), "")
        self.assertEqual(conversations._normalize_timestamp("0001-01-01T00:00:00Z"), "")
        self.assertEqual(conversations._normalize_timestamp("0000-01-01 00:00:00+00:00"), "")
        self.assertEqual(
            conversations._normalize_timestamp("2026-12-15 07:55:27+00:00"),
            "2026-12-15T07:55:27Z",
        )

    def test_parent_invoke_subagent_join_and_child_tail_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain_dir = root / "brain"
            ann_dir = root / "annotations"
            ann_dir.mkdir(parents=True, exist_ok=True)
            db_path = root / "conversation_summaries.db"
            wal_path = root / "conversation_summaries.db-wal"

            parent_id = "parent-uuid-0001"
            child1_id = "child-uuid-aaaa"
            child2_id = "child-uuid-bbbb"

            # Parent transcript with 2 parallel invoke_subagent calls + a decoy Command output line
            self._write_jsonl(
                brain_dir / parent_id / ".system_generated" / "logs" / "transcript.jsonl",
                [
                    {
                        "step_index": 10,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T07:50:00Z",
                        "model": "gemini-4-neon-high",
                        "tool_calls": [
                            {
                                "name": "invoke_subagent",
                                "args": {
                                    "Role": '"ReviewPane Worker"',
                                    "TypeName": '"self"',
                                    "Prompt": '"Upgrade live subagent observability\\nDetails on line 2 (truncated...',
                                },
                            },
                            {
                                "name": "invoke_subagent",
                                "args": {
                                    "Role": '"Codebase Explorer"',
                                    "TypeName": '"research"',
                                    "Prompt": '"Audit tests and git status"',
                                },
                            },
                        ],
                    },
                    {
                        "step_index": 11,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T07:50:01Z",
                        "content": (
                            "Command exited with code 0.\n\nCommand output:\n"
                            'Created the following subagent:\n{"conversationId": "decoy-not-real"}\n'
                        ),
                    },
                    {
                        "step_index": 12,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T07:50:02Z",
                        "content": (
                            "Created At: 2026-12-15T15:50:00+08:00\n"
                            "Completed At: 2026-12-15T15:50:02+08:00\n"
                            "Created the following subagent:\n"
                            f'{{\n  "conversationId": "{child1_id}"\n}}'
                        ),
                    },
                    {
                        "step_index": 13,
                        "type": "GENERIC",
                        "created_at": "2026-12-15T07:50:03Z",
                        "content": (
                            "Created At: 2026-12-15T15:50:00+08:00\n"
                            "Completed At: 2026-12-15T15:50:03+08:00\n"
                            "Created the following subagent:\n"
                            f'{{\n  "conversationId": "{child2_id}"\n}}'
                        ),
                    },
                ],
            )

            # Child 1 transcript with model, usage, and tool calls
            self._write_jsonl(
                brain_dir / child1_id / ".system_generated" / "logs" / "transcript.jsonl",
                [
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T07:51:00Z",
                        "model": "gemini-4-neon-high",
                        "input_tokens": 5000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "tool_calls": [
                            {"name": "read_file", "args": {"Path": '"/repo/server/conversations.py"'}},
                        ],
                    },
                    {
                        "step_index": 4,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-15T07:52:00Z",
                        "model": "gemini-4-neon-high",
                        "input_tokens": 1000,
                        "cache_read_tokens": 9000,
                        "output_tokens": 300,
                        "content": "Working on parser",
                        "tool_calls": [
                            {
                                "name": "run_command",
                                "args": {
                                    "CommandLine": '"python3 -m unittest"',
                                    "toolSummary": '"Run unit tests"',
                                },
                            },
                        ],
                    },
                ],
            )

            # SQLite summaries DB with Go zero timestamp on child1
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE conversation_summaries (
                    conversation_id TEXT,
                    title TEXT,
                    preview TEXT,
                    step_count INTEGER,
                    last_modified_time TEXT,
                    status TEXT,
                    project_id TEXT,
                    agent_name TEXT,
                    parent_conversation_id TEXT,
                    killed INTEGER,
                    nesting_depth INTEGER
                )
                """
            )
            conn.execute(
                """
                INSERT INTO conversation_summaries VALUES
                (?, '', '', 2, '0001-01-01 00:00:00+00:00', 'RUNNING', 'proj', 'self', ?, 0, 1)
                """,
                (child1_id, parent_id),
            )
            conn.commit()
            conn.close()

            with (
                mock.patch.object(conversations, "BRAIN_DIR", brain_dir),
                mock.patch.object(conversations, "ANNOTATIONS_DIR", ann_dir),
                mock.patch.object(conversations, "SUMMARIES_DB_PATH", db_path),
                mock.patch.object(conversations, "SUMMARIES_WAL_PATH", wal_path),
            ):
                conversations._PARENT_INVOCATIONS_CACHE.clear()
                conversations._CHILDREN_CACHE.clear()
                conversations._SUBAGENT_TAIL_CACHE.clear()

                subs = conversations.list_running_child_subagents(parent_id, limit=10)
                self.assertEqual(len(subs), 1)
                s = subs[0]
                self.assertEqual(s["id"], child1_id)
                self.assertEqual(s["source"], "agy")
                self.assertEqual(s["role"], "ReviewPane Worker")
                self.assertEqual(s["type_name"], "self")
                self.assertEqual(s["prompt_preview"], "Upgrade live subagent observability")
                self.assertEqual(s["model"], "gemini-4-neon-high")
                self.assertEqual(s["active_tool"], "run_command")
                self.assertEqual(s["active_tool_summary"], "Run unit tests")
                self.assertEqual(s["tool_calls_count"], 2)
                self.assertEqual(s["steps_count"], 5)
                self.assertEqual(s["started_at"], "2026-12-15T07:51:00Z")
                # Must NOT return Go zero timestamp; falls back to child transcript timestamp
                self.assertEqual(s["update_time"], "2026-12-15T07:52:00Z")
                self.assertEqual(s["usage"]["input_tokens"], 6000)
                self.assertEqual(s["usage"]["cache_read_tokens"], 9000)
                self.assertEqual(s["usage"]["output_tokens"], 500)

                # Verify decoy was ignored and child2 mapped correctly in parent invocation cache
                inv = conversations._read_parent_subagent_invocations(parent_id)
                self.assertNotIn("decoy-not-real", inv)
                self.assertEqual(inv[child2_id]["role"], "Codebase Explorer")
                self.assertEqual(inv[child2_id]["type_name"], "research")

    def test_dsh_subagents_live_ingestion_detail_and_dead_pid_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            live_pid = os.getpid()
            dead_pid = 999_999_999
            now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            live_file = tdir / f"dsh_subagents_{live_pid}.json"
            dead_file = tdir / f"dsh_subagents_{dead_pid}.json"

            live_payload = {
                "pid": live_pid,
                "updated_at": now_iso,
                "provider": "tokencake",
                "model": "deepseek/deepseek-v4.1-flash",
                "reasoning_effort": "high",
                "sessions": [
                    {
                        "session_id": "session-mcp-live-1",
                        "role": "R2B Pre-Review",
                        "prompt_preview": "Review PR #588 diff for regressions",
                        "cwd": "/data/home/ytj/code/LoopServe",
                        "status": "running",
                        "provider": "tokencake",
                        "model": "deepseek/deepseek-v4.1-flash",
                        "reasoning_effort": "high",
                        "turn": 1,
                        "steps": 4,
                        "active_tool": "bash",
                        "active_tool_summary": "git diff main...HEAD",
                        "latest_output": "Checking edge cases in parser...",
                        "recent_events": [
                            {
                                "step": 3,
                                "time": now_iso,
                                "kind": "tool",
                                "tools": ["bash"],
                                "text": "bash: git diff main...HEAD",
                            },
                            {
                                "step": 4,
                                "time": now_iso,
                                "kind": "agent",
                                "tools": [],
                                "text": "Checking edge cases in parser...",
                            },
                        ],
                        "tool_calls_count": 7,
                        "subagents_count": 0,
                        "usage": {
                            "inputTokens": 12000,
                            "outputTokens": 400,
                            "cacheReadTokens": 10000,
                            "lastTotalTokens": 12400,
                        },
                        "started_at": now_iso,
                        "updated_at": now_iso,
                        "elapsed_ms": 15200,
                    },
                    {
                        "session_id": "session-mcp-idle-2",
                        "role": "Finished Task",
                        "status": "idle",
                        "steps": 2,
                        "updated_at": now_iso,
                    },
                ],
            }
            dead_payload = {
                "pid": dead_pid,
                "updated_at": now_iso,
                "sessions": [
                    {
                        "session_id": "session-mcp-dead",
                        "role": "Ghost Subagent",
                        "status": "running",
                        "steps": 1,
                        "updated_at": now_iso,
                    }
                ],
            }

            live_file.write_text(json.dumps(live_payload), encoding="utf-8")
            dead_file.write_text(json.dumps(dead_payload), encoding="utf-8")

            fp_before = conversations.dsh_telemetry_fingerprint(telemetry_dir=tdir)
            self.assertEqual(len(fp_before), 2)

            running = conversations.list_running_dsh_subagents(telemetry_dir=tdir)
            # Dead PID file auto-pruned; idle session filtered out; live running session normalized
            self.assertFalse(dead_file.exists())
            self.assertTrue(live_file.exists())
            self.assertEqual(len(running), 1)
            item = running[0]
            self.assertEqual(item["id"], "dsh:session-mcp-live-1")
            self.assertEqual(item["source"], "dsh")
            self.assertEqual(item["role"], "R2B Pre-Review")
            self.assertEqual(item["type_name"], "dsh")
            self.assertEqual(item["model"], "deepseek/deepseek-v4.1-flash")
            self.assertEqual(item["reasoning_effort"], "high")
            self.assertEqual(item["steps_count"], 4)
            self.assertEqual(item["tool_calls_count"], 7)
            self.assertEqual(item["active_tool"], "bash")
            self.assertEqual(item["active_tool_summary"], "git diff main...HEAD")
            self.assertEqual(item["latest_focus"], "bash: git diff main...HEAD")
            self.assertEqual(item["usage"]["input_tokens"], 12000)
            self.assertEqual(item["usage"]["cache_read_tokens"], 10000)
            self.assertEqual(item["usage"]["output_tokens"], 400)
            self.assertTrue(item["has_transcript"])

            # get_subagent_detail routes "dsh:..." cleanly
            detail = conversations.get_subagent_detail("dsh:session-mcp-live-1", telemetry_dir=tdir)
            self.assertEqual(detail["meta"]["id"], "dsh:session-mcp-live-1")
            self.assertEqual(detail["meta"]["title"], "R2B Pre-Review")
            self.assertEqual(detail["meta"]["source"], "dsh")
            self.assertEqual(len(detail["events"]), 2)
            self.assertEqual(detail["events"][0]["kind"], "tool")
            self.assertEqual(detail["events"][0]["tools"], ["bash"])

            fp_after = conversations.dsh_telemetry_fingerprint(telemetry_dir=tdir)
            self.assertNotEqual(fp_before, fp_after)
            self.assertEqual(len(fp_after), 1)


if __name__ == "__main__":
    unittest.main()
