from __future__ import annotations

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from server.colab_info import ColabPollerManager, _parse_supported_variants, get_colab_cli_options, stop_colab_session
from server.git_info import parse_github_slug
from server.github_info import GITHUB_CACHE_SCHEMA_VERSION, get_github_data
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


if __name__ == "__main__":
    unittest.main()
