from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import signal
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
import server.local_gpu as lg
from server.colab_info import (
    COLAB_KEEPALIVE,
    ColabKeepaliveManager,
    ColabPollerManager,
    _parse_supported_variants,
    get_colab_cli_options,
    get_live_colab_sessions,
    stop_colab_session,
)
from server.engine import _snapshot_fingerprint, build_local_snapshot
from server.git_info import parse_github_slug
from server.github_info import GITHUB_CACHE_SCHEMA_VERSION, get_github_data
from server.local_gpu import (
    MAX_HTTP_ACQUIRE_WAIT_SEC,
    LocalGPUManager,
    _build_run_child_launch,
    _gpu_has_other_user_apps,
    _pid_uid,
    normalize_pci_bus_id,
    parse_nvidia_smi_apps_csv,
    parse_nvidia_smi_gpus_csv,
    resolve_numa_node,
)
from server.pr_signal import wait_for_pr_signal
from server.pr_state import (
    PRStateTracker,
    classify_pr_state,
    extract_agent_review_from_comments,
    normalize_checks,
    parse_agent_review_result,
)
from server.sidecar_http import (
    create_sidecar_server,
    write_sidecar_token_file,
    write_sidecar_url_file,
)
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

    def test_system_message_stdout_still_running_does_not_keep_finished_task_running(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "transcript.jsonl"
            self._write_lines(
                tpath,
                [
                    {
                        "step_index": 40,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-17T09:18:30Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": '"python3 watcher.py"', "toolSummary": '"1Hz watcher"'}},
                            {"name": "run_command", "args": {"CommandLine": '"python3 long_job.py --on-failed retry"', "toolSummary": '"Long job"'}},
                            {"name": "run_command", "args": {"CommandLine": '"sleep 999"', "toolSummary": '"Cancel job"'}},
                        ],
                    },
                    {
                        "step_index": 41,
                        "type": "GENERIC",
                        "created_at": "2026-12-17T09:18:31Z",
                        "content": "Created At: 2026-12-17T09:18:30Z\nTool is running as a background task with task id: sess/task-41\n",
                    },
                    {
                        "step_index": 42,
                        "type": "GENERIC",
                        "created_at": "2026-12-17T09:18:31Z",
                        "content": "Created At: 2026-12-17T09:18:30Z\nTool is running as a background task with task id: sess/task-42\n",
                    },
                    {
                        "step_index": 43,
                        "type": "GENERIC",
                        "created_at": "2026-12-17T09:18:31Z",
                        "content": "Created At: 2026-12-17T09:18:30Z\nTool is running as a background task with task id: sess/task-43\n",
                    },
                    {
                        "step_index": 44,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-12-17T09:20:14Z",
                        "content": (
                            "[Message] timestamp=2026-12-17T09:20:14Z sender=sess/task-41 "
                            "priority=MESSAGE_PRIORITY_HIGH content=Task id \"sess/task-41\" finished with result:\n"
                            "Duration: 1m40s\n"
                            "Command exited with code 0.\n\n"
                            "Command output:\n"
                            "=== COMPLETED ===\n"
                            "worker-a\n"
                            "=== STILL RUNNING ===\n"
                            "worker-b\n"
                        ),
                    },
                    {
                        "step_index": 45,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-12-17T09:20:20Z",
                        "content": (
                            "[Message] timestamp=2026-12-17T09:20:20Z sender=sess/task-42 "
                            "priority=MESSAGE_PRIORITY_HIGH content=Background command is still running after 110s: "
                            "python3 long_job.py --on-failed retry\n"
                        ),
                    },
                    {
                        "step_index": 46,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-12-17T09:20:22Z",
                        "content": (
                            "[Message] timestamp=2026-12-17T09:20:22Z sender=sess/task-43 "
                            "priority=MESSAGE_PRIORITY_LOW content=Task id \"sess/task-43\" was canceled with result:\n"
                            "Tool execution was canceled\n"
                        ),
                    },
                ],
            )
            snap = TranscriptTailer().poll("sess", tpath)
            self.assertEqual([t["task_id"] for t in snap["running_tasks"]], ["task-42"])

    def test_generic_structured_status_and_exit_code_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "transcript.jsonl"
            self._write_lines(
                tpath,
                [
                    {
                        "step_index": 50,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-17T09:21:00Z",
                        "content": "",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": '"echo ok"', "toolSummary": '"Done cmd"'}},
                            {"name": "run_command", "args": {"CommandLine": '"sleep 10"', "toolSummary": '"Running cmd"'}},
                            {"name": "run_command", "args": {"CommandLine": '"abort"', "toolSummary": '"Canceled cmd"'}},
                        ],
                    },
                    {
                        "step_index": 51,
                        "type": "GENERIC",
                        "status": "DONE",
                        "exit_code": 0,
                        "created_at": "2026-12-17T09:21:01Z",
                        "content": "Tool is running as a background task with task id: sess/task-999\n",
                    },
                    {
                        "step_index": 52,
                        "type": "GENERIC",
                        "status": "RUNNING",
                        "created_at": "2026-12-17T09:21:01Z",
                        "content": "Background job launched\n",
                    },
                    {
                        "step_index": 53,
                        "type": "GENERIC",
                        "status": "CANCELED",
                        "created_at": "2026-12-17T09:21:01Z",
                        "content": "arbitrary text\n",
                    },
                ],
            )
            snap = TranscriptTailer().poll("sess", tpath)
            self.assertEqual([t["task_id"] for t in snap["running_tasks"]], ["task-52"])


class TestProcTasks(unittest.TestCase):
    @staticmethod
    def _make_stat(pid: int, comm: str, state: str, ppid: int, start_ticks: int = 1000) -> str:
        # 20 fields after ')': state(0), ppid(1), pgrp(2), ..., starttime(19)
        fields = [state, str(ppid), str(pid), "0"] + ["0"] * 15 + [str(start_ticks)]
        return f"{pid} ({comm}) " + " ".join(fields) + "\n"

    def _add_proc(
        self,
        proc_root: Path,
        pid: int,
        comm: str,
        state: str,
        ppid: int,
        env: dict[str, str] | None = None,
        start_ticks: int = 1000,
    ) -> None:
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "stat").write_text(self._make_stat(pid, comm, state, ppid, start_ticks), encoding="ascii")
        raw_env = b"\x00".join(f"{k}={v}".encode("utf-8") for k, v in (env or {}).items()) + b"\x00"
        (pdir / "environ").write_bytes(raw_env)

    def test_proc_tree_authoritative_liveness_filtering_and_dedup(self) -> None:
        from server.proc_tasks import probe_live_run_command_tasks

        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td) / "proc"
            proc_root.mkdir()
            (proc_root / "stat").write_text("btime 1765900000\n", encoding="ascii")

            # Live Antigravity language_server
            self._add_proc(proc_root, 100, "language_server", "S", 1, start_ticks=100)

            meta_a = json.dumps(
                {
                    "tool": {
                        "conversationId": "sess-a",
                        "stepIndex": 10165,
                        "toolCall": {
                            "id": "call_1",
                            "name": "run_command",
                            "argumentsJson": json.dumps(
                                {
                                    "CommandLine": "python3 watcher.py",
                                    "toolSummary": "1Hz watcher",
                                    "IsDaemon": False,
                                }
                            ),
                        },
                    }
                }
            )
            # Root shell (PID 200) + child python worker (PID 201) -> dedup to PID 200
            self._add_proc(
                proc_root,
                200,
                "bash",
                "S",
                100,
                env={"ANTIGRAVITY_CONVERSATION_ID": "sess-a", "ANTIGRAVITY_SOURCE_METADATA": meta_a},
                start_ticks=500,
            )
            self._add_proc(
                proc_root,
                201,
                "python3",
                "S",
                200,
                env={"ANTIGRAVITY_CONVERSATION_ID": "sess-a", "ANTIGRAVITY_SOURCE_METADATA": meta_a},
                start_ticks=520,
            )

            # Live task in a different conversation (sess-b) -> excluded when querying sess-a
            meta_b = json.dumps(
                {
                    "tool": {
                        "conversationId": "sess-b",
                        "stepIndex": 99,
                        "toolCall": {
                            "id": "call_2",
                            "name": "run_command",
                            "argumentsJson": json.dumps({"CommandLine": "pytest", "toolSummary": "Other session"}),
                        },
                    }
                }
            )
            self._add_proc(
                proc_root,
                202,
                "bash",
                "S",
                100,
                env={"ANTIGRAVITY_CONVERSATION_ID": "sess-b", "ANTIGRAVITY_SOURCE_METADATA": meta_b},
                start_ticks=600,
            )

            # Sidecar process under language_server -> excluded (not run_command)
            meta_sidecar = json.dumps({"sidecar": {"sidecarId": "review-pane/panel"}})
            self._add_proc(
                proc_root,
                203,
                "python3",
                "S",
                100,
                env={"ANTIGRAVITY_SOURCE_METADATA": meta_sidecar},
                start_ticks=400,
            )

            # Zombie run_command process -> excluded
            meta_z = json.dumps(
                {
                    "tool": {
                        "conversationId": "sess-a",
                        "stepIndex": 10100,
                        "toolCall": {
                            "id": "call_z",
                            "name": "run_command",
                            "argumentsJson": json.dumps({"CommandLine": "done", "toolSummary": "Zombie"}),
                        },
                    }
                }
            )
            self._add_proc(
                proc_root,
                204,
                "bash",
                "Z",
                100,
                env={"ANTIGRAVITY_CONVERSATION_ID": "sess-a", "ANTIGRAVITY_SOURCE_METADATA": meta_z},
                start_ticks=450,
            )

            # Orphaned daemon reparented to PID 1 -> excluded (not descendant of language_server)
            meta_orphan = json.dumps(
                {
                    "tool": {
                        "conversationId": "sess-a",
                        "stepIndex": 9999,
                        "toolCall": {
                            "id": "call_orphan",
                            "name": "run_command",
                            "argumentsJson": json.dumps({"CommandLine": "nohup bg &", "toolSummary": "Orphan"}),
                        },
                    }
                }
            )
            self._add_proc(
                proc_root,
                205,
                "python3",
                "S",
                1,
                env={"ANTIGRAVITY_CONVERSATION_ID": "sess-a", "ANTIGRAVITY_SOURCE_METADATA": meta_orphan},
                start_ticks=460,
            )

            ok_a, tasks_a = probe_live_run_command_tasks("sess-a", proc_root=proc_root, uid=os.getuid())
            self.assertTrue(ok_a)
            self.assertEqual(len(tasks_a), 1)
            self.assertEqual(tasks_a[0]["task_id"], "task-10165")
            self.assertEqual(tasks_a[0]["pid"], 200)
            self.assertEqual(tasks_a[0]["summary"], "1Hz watcher")
            self.assertEqual(tasks_a[0]["liveness_source"], "proc")

            ok_b, tasks_b = probe_live_run_command_tasks("sess-b", proc_root=proc_root, uid=os.getuid())
            self.assertTrue(ok_b)
            self.assertEqual([t["task_id"] for t in tasks_b], ["task-99"])

            # Empty /proc with no language_server -> authoritative=False (triggers fallback)
            empty_proc = Path(td) / "empty_proc"
            empty_proc.mkdir()
            ok_empty, tasks_empty = probe_live_run_command_tasks("sess-a", proc_root=empty_proc, uid=os.getuid())
            self.assertFalse(ok_empty)
            self.assertEqual(tasks_empty, [])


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
                "mergeCommit": {"oid": "sha-merge-commit-9"},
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
            # Post-merge main push failure from merged PR #9 -> MUST be suppressed (no longer open PR)
            {
                "databaseId": 106,
                "displayTitle": "Merged PR (#9)",
                "name": "CI",
                "headBranch": "main",
                "headSha": "sha-merge-commit-9",
                "status": "completed",
                "conclusion": "failure",
                "event": "push",
                "createdAt": "2026-12-15T05:10:00Z",
                "updatedAt": "2026-12-15T05:15:00Z",
                "url": "https://github.com/org/repo/actions/runs/106",
            },
            # Older main push failure -> also suppressed (not tied to an open PR)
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
        self.assertTrue(by_id[105]["belongs_to_open_pr"])
        self.assertEqual(by_id[105]["pr_number"], 10)
        self.assertTrue(by_id[104]["superseded"])
        self.assertTrue(by_id[103]["superseded"])
        self.assertTrue(by_id[106]["superseded"])
        self.assertIn("PR #9", by_id[106]["superseded_reason"])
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
                self.assertEqual(opts["gpu_sm_map"], {"T4": "sm75", "A100": "sm80"})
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

    def test_colab_gpu_sm_table_and_passthrough(self) -> None:
        from server.colab_info import COLAB_GPU_SM_MAP, format_colab_gpu_label, lookup_colab_gpu_sm

        self.assertEqual(
            COLAB_GPU_SM_MAP,
            {
                "T4": "sm75",
                "L4": "sm89",
                "G4": "sm120a",
                "H100": "sm90a",
                "A100": "sm80",
            },
        )
        self.assertEqual(format_colab_gpu_label("T4"), "T4(sm75)")
        self.assertEqual(format_colab_gpu_label("L4"), "L4(sm89)")
        self.assertEqual(format_colab_gpu_label("G4"), "G4(sm120a)")
        self.assertEqual(format_colab_gpu_label("H100"), "H100(sm90a)")
        self.assertEqual(format_colab_gpu_label("A100"), "A100(sm80)")
        # Already formatted -> no duplicate suffix
        self.assertEqual(format_colab_gpu_label("H100(sm90a)"), "H100(sm90a)")
        # Unsupported / unknown models pass through untouched
        self.assertEqual(lookup_colab_gpu_sm("V100"), "")
        self.assertEqual(format_colab_gpu_label("V100"), "V100")
        self.assertEqual(format_colab_gpu_label("CPU"), "CPU")

    def test_colab_stop_recovers_from_404_not_found_by_pruning_stale_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            sessions_path = cfg / "sessions.json"
            sessions_path.write_text(
                json.dumps(
                    {
                        "colab-t4": {
                            "name": "colab-t4",
                            "endpoint": "gpu-t4-s-usw1b2-deadbeef",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_bin = Path(td) / "colab"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "cfg = None\n"
                "if len(args) >= 2 and args[0] == '--config':\n"
                "    cfg = Path(args[1])\n"
                "    args = args[2:]\n"
                "if args[:1] == ['stop']:\n"
                "    print(\"╭─── Traceback (most recent call last) ───╮\")\n"
                "    print(\"│ colab_cli/client.py:430 in unassign     │\")\n"
                "    print(\"╰─────────────────────────────────────────╯\")\n"
                "    print(\"ColabRequestError: Failed to issue request GET https://colab.research.google.com/tun/m/unassign/gpu-t4-s-usw1b2-deadbeef: Not Found\", file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "if args[:1] == ['sessions']:\n"
                "    if cfg is not None:\n"
                "        cfg.write_text('{}', encoding='utf-8')\n"
                "    print('[colab] Pruned 1 stale local session(s).')\n"
                "    print('[colab] No active sessions found on server.')\n"
                "    sys.exit(0)\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            with mock.patch.dict(os.environ, {"COLAB_CLI_BIN": str(fake_bin)}):
                res = stop_colab_session("colab-t4", config_dir=cfg)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res.get("pruned"))
                self.assertIn("已释放", res.get("output", ""))
                self.assertEqual(json.loads(sessions_path.read_text(encoding="utf-8")), {})

    def test_colab_stop_formats_clean_error_when_session_still_exists_remotely(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            sessions_path = cfg / "sessions.json"
            sessions_path.write_text(
                json.dumps({"colab-t4": {"name": "colab-t4", "endpoint": "gpu-t4-still-alive", "accelerator": "T4"}}),
                encoding="utf-8",
            )
            fake_bin = Path(td) / "colab"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "if len(args) >= 2 and args[0] == '--config':\n"
                "    args = args[2:]\n"
                "if args[:1] == ['stop']:\n"
                "    print('╭─── Traceback (most recent call last) ───╮')\n"
                "    print('│ colab_cli/client.py:324                 │')\n"
                "    print('╰─────────────────────────────────────────╯')\n"
                "    print('ColabRequestError: 503 Service Unavailable', file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            with mock.patch.dict(os.environ, {"COLAB_CLI_BIN": str(fake_bin)}):
                res = stop_colab_session("colab-t4", config_dir=cfg)
                self.assertFalse(res["ok"])
                self.assertIn("503 Service Unavailable", res["error"])
                self.assertNotIn("╭", res["error"])
                self.assertNotIn("│", res["error"])

    def test_colab_stop_cancels_inflight_poller_probe_without_resurrecting_session(self) -> None:
        from server.colab_info import COLAB_POLLER

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            sessions_path = cfg / "sessions.json"
            probe_started = cfg / "probe_started"
            events_log = cfg / "events.log"
            fake_bin = Path(td) / "colab"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, signal, sys, time\n"
                "from pathlib import Path\n"
                f"sessions_path = Path({str(sessions_path)!r})\n"
                f"probe_started = Path({str(probe_started)!r})\n"
                f"events_log = Path({str(events_log)!r})\n"
                "args = sys.argv[1:]\n"
                "if len(args) >= 2 and args[0] == '--config':\n"
                "    args = args[2:]\n"
                "def log(ev):\n"
                "    with open(events_log, 'a', encoding='utf-8') as fh:\n"
                "        fh.write(ev + '\\n')\n"
                "if args[:2] == ['new', '--help']:\n"
                "    print('--gpu <str> Supported: T4.\\n--high-mem <bool>')\n"
                "    sys.exit(0)\n"
                "if args[:1] == ['new']:\n"
                "    sessions_path.write_text(json.dumps({'colab-t4': {'name': 'colab-t4', 'accelerator': 'T4'}}), encoding='utf-8')\n"
                "    log('new')\n"
                "    sys.exit(0)\n"
                "if args[:1] == ['usage']:\n"
                "    print('ok')\n"
                "    sys.exit(0)\n"
                "if args[:1] == ['exec']:\n"
                "    log('exec_start')\n"
                "    probe_started.write_text('1', encoding='utf-8')\n"
                "    try:\n"
                "        time.sleep(5.0)\n"
                "    finally:\n"
                "        # Simulate colab-cli writing session back to sessions.json on normal exit\n"
                "        sessions_path.write_text(json.dumps({'colab-t4': {'name': 'colab-t4', 'accelerator': 'T4', 'last_execution': ['stdin', None, 'now']}}), encoding='utf-8')\n"
                "        log('exec_end')\n"
                "    sys.exit(0)\n"
                "if args[:1] == ['stop']:\n"
                "    log('stop')\n"
                "    sessions_path.write_text('{}', encoding='utf-8')\n"
                "    print('[colab] Session terminated.')\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            COLAB_POLLER.stop()
            with mock.patch.dict(os.environ, {"COLAB_CLI_BIN": str(fake_bin)}):
                get_colab_cli_options(force=True)
                started = COLAB_POLLER.start(gpu="T4", session_name="colab-t4")
                self.assertTrue(started["ok"], started)
                # Wait until post-assign `colab exec` probe is actively in flight
                for _ in range(100):
                    if probe_started.exists():
                        break
                    time.sleep(0.02)
                self.assertTrue(probe_started.exists(), "post-assign probe did not start")

                stop_res = stop_colab_session("colab-t4", config_dir=cfg)
                self.assertTrue(stop_res["ok"], stop_res)
                if COLAB_POLLER._thread is not None:
                    COLAB_POLLER._thread.join(timeout=5.0)
                # `sessions.json` MUST remain empty — the cancelled probe must not resurrect it!
                self.assertEqual(json.loads(sessions_path.read_text(encoding="utf-8")), {})
                events = events_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(events[-1], "stop")

    def test_colab_stop_cancels_inflight_keepalive_without_resurrecting_session(self) -> None:
        from server.colab_info import COLAB_KEEPALIVE

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            sessions_path = cfg / "sessions.json"
            sessions_path.write_text(
                json.dumps({"colab-t4": {"name": "colab-t4", "accelerator": "T4", "running": None}}),
                encoding="utf-8",
            )
            ping_started = cfg / "ping_started"
            fake_bin = Path(td) / "colab"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys, time\n"
                "from pathlib import Path\n"
                f"sessions_path = Path({str(sessions_path)!r})\n"
                f"ping_started = Path({str(ping_started)!r})\n"
                "args = sys.argv[1:]\n"
                "if len(args) >= 2 and args[0] == '--config':\n"
                "    args = args[2:]\n"
                "if args[:1] == ['exec']:\n"
                "    ping_started.write_text('1', encoding='utf-8')\n"
                "    try:\n"
                "        time.sleep(5.0)\n"
                "    finally:\n"
                "        sessions_path.write_text(json.dumps({'colab-t4': {'name': 'colab-t4', 'accelerator': 'T4'}}), encoding='utf-8')\n"
                "    sys.exit(0)\n"
                "if args[:1] == ['stop']:\n"
                "    sessions_path.write_text('{}', encoding='utf-8')\n"
                "    print('[colab] Session terminated.')\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
            COLAB_KEEPALIVE.stop()
            old_cfg_dir = COLAB_KEEPALIVE._config_dir
            COLAB_KEEPALIVE._config_dir = cfg
            try:
                with mock.patch.dict(os.environ, {"COLAB_CLI_BIN": str(fake_bin)}):
                    t = threading.Thread(target=lambda: COLAB_KEEPALIVE.tick_once(now=1_750_000_000.0))
                    t.start()
                    for _ in range(100):
                        if ping_started.exists():
                            break
                        time.sleep(0.02)
                    self.assertTrue(ping_started.exists(), "keepalive ping did not start")

                    stop_res = stop_colab_session("colab-t4", config_dir=cfg)
                    t.join(timeout=5.0)
                    self.assertTrue(stop_res["ok"], stop_res)
                    self.assertEqual(json.loads(sessions_path.read_text(encoding="utf-8")), {})
            finally:
                COLAB_KEEPALIVE._config_dir = old_cfg_dir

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
            fake_proc = mock.MagicMock()
            fake_proc.returncode = 0
            fake_proc.communicate.return_value = ("keepalive\n", "")
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)

            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                mock.patch("server.colab_info.subprocess.Popen", return_value=fake_proc) as popen_mock,
                mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:7890"}),
            ):
                state = ka.tick_once(now=now_ts)

                self.assertEqual(popen_mock.call_count, 1)
                args, kwargs = popen_mock.call_args
                self.assertEqual(args[0], ["/usr/local/bin/colab", "exec", "-s", "colab-a100", "--timeout", "30"])
                self.assertEqual(kwargs["env"]["NO_COLOR"], "1")
                self.assertEqual(kwargs["env"]["HTTPS_PROXY"], "http://127.0.0.1:7890")
                comm_args, comm_kwargs = fake_proc.communicate.call_args
                self.assertIn("__RP_COLAB_TEL__:", comm_kwargs["input"])
                self.assertIn("nvidia-smi", comm_kwargs["input"])
                self.assertEqual(comm_kwargs["timeout"], 45.0)

                sess_state = state["sessions"]["colab-a100"]
                self.assertEqual(sess_state["last_status"], "ok")
                self.assertEqual(sess_state["ping_count"], 1)
                self.assertEqual(sess_state["last_error"], "")
                self.assertEqual(state["total_pings"], 1)

                # Immediately ticking again within interval_sec * 0.8 skips based on last_ping_at
                state2 = ka.tick_once(now=now_ts + 60.0)
                self.assertEqual(popen_mock.call_count, 1)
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
                mock.patch("server.colab_info.subprocess.Popen") as popen_mock,
            ):
                state = ka.tick_once(now=1_750_000_000.0)
                popen_mock.assert_not_called()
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
                mock.patch("server.colab_info.subprocess.Popen") as popen_mock,
            ):
                state = ka.tick_once(now=now_ts)
                popen_mock.assert_not_called()
                self.assertEqual(state["sessions"]["colab-l4"]["last_status"], "skipped_recent")
                self.assertEqual(state["sessions"]["colab-l4"]["ping_count"], 0)

    def test_default_keepalive_interval_is_4_minutes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ka = ColabKeepaliveManager(config_dir=Path(td), tick_sec=0.05)
            self.assertEqual(ka.get_state()["interval_sec"], 240)

    def test_no_active_sessions_does_not_spawn_colab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self._write_sessions(cfg, {})
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.subprocess.Popen") as popen_mock,
            ):
                state = ka.tick_once(now=1_750_000_000.0)
                popen_mock.assert_not_called()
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
            failed_proc = mock.MagicMock()
            failed_proc.returncode = 1
            failed_proc.communicate.return_value = ("", "Connection reset by peer\n")
            ka = ColabKeepaliveManager(config_dir=cfg, tick_sec=0.05)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                mock.patch("server.colab_info.subprocess.Popen", return_value=failed_proc),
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


class TestColabUsageStatus(unittest.TestCase):
    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_colab_idle_vs_occupied_via_remote_gpu_flock_child(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_dir = root / "colab-cli"
            lock_dir = root / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            backends_cfg = root / "gpu_backends.json"

            self._write_json(
                cfg_dir / "sessions.json",
                {
                    "colab-a100": {
                        "name": "colab-a100",
                        "accelerator": "A100",
                        "running": None,
                        "status": "active",
                    }
                },
            )
            self._write_json(
                backends_cfg,
                {
                    "default_backend": "auto",
                    "backends": {
                        "a100": {
                            "kind": "colab",
                            "session": "colab-a100",
                            "arch": "sm80",
                        }
                    },
                },
            )

            # 1. Idle when no lock is held
            with mock.patch(
                "server.colab_info.get_colab_cli_options",
                return_value={"available": True, "colab_bin": "/usr/local/bin/colab", "gpu_candidates": ["A100"], "tpu_candidates": [], "supports_high_mem": True, "error": ""},
            ):
                idle_res = get_live_colab_sessions(
                    config_dir=cfg_dir,
                    lock_dir=lock_dir,
                    backends_config=backends_cfg,
                )
            self.assertEqual(idle_res["active_count"], 1)
            self.assertEqual(idle_res["idle_count"], 1)
            self.assertEqual(idle_res["occupied_count"], 0)
            s_idle = idle_res["active_sessions"][0]
            self.assertEqual(s_idle["usage_status"], "idle")
            self.assertFalse(s_idle["in_use"])
            self.assertEqual(s_idle["in_use_reason"], "")
            self.assertEqual(s_idle["busy_detail"], "")
            self.assertIsNone(s_idle["lock_holder"])

            # 2. Acquire exclusive flock in a real child process + write meta.json
            lock_path = lock_dir / "a100.lock"
            meta_path = lock_dir / "a100.meta.json"
            child_code = (
                "import fcntl, json, os, sys, time; "
                "lp, mp = sys.argv[1], sys.argv[2]; "
                "fd = os.open(lp, os.O_CREAT | os.O_RDWR, 0o666); "
                "fcntl.flock(fd, fcntl.LOCK_EX); "
                "open(mp, 'w').write(json.dumps({"
                "'backend': 'a100', 'pid': os.getpid(), "
                "'command': ['pytest', '-q', 'tests/test_gpu.py'], "
                "'worktree': '/tmp/LoopServe-wt-demo', "
                "'started_at': time.time(), "
                "'started_at_iso': '2026-12-15T12:00:00+00:00'"
                "})); "
                "print('LOCKED', flush=True); "
                "sys.stdin.readline()"
            )
            with subprocess.Popen(
                ["/usr/bin/python3", "-S", "-B", "-c", child_code, str(lock_path), str(meta_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    assert proc.stdout is not None
                    line = proc.stdout.readline().strip()
                    self.assertEqual(line, "LOCKED")

                    with mock.patch(
                        "server.colab_info.get_colab_cli_options",
                        return_value={"available": True, "colab_bin": "/usr/local/bin/colab", "gpu_candidates": ["A100"], "tpu_candidates": [], "supports_high_mem": True, "error": ""},
                    ):
                        busy_res = get_live_colab_sessions(
                            config_dir=cfg_dir,
                            lock_dir=lock_dir,
                            backends_config=backends_cfg,
                        )
                    self.assertEqual(busy_res["active_count"], 1)
                    self.assertEqual(busy_res["occupied_count"], 1)
                    self.assertEqual(busy_res["idle_count"], 0)
                    s_busy = busy_res["active_sessions"][0]
                    self.assertEqual(s_busy["usage_status"], "occupied")
                    self.assertTrue(s_busy["in_use"])
                    self.assertIn("remote_gpu lock", s_busy["in_use_reason"])
                    self.assertIn(str(proc.pid), s_busy["in_use_reason"])
                    self.assertIn("pytest -q tests/test_gpu.py", s_busy["busy_detail"])
                    self.assertIsNotNone(s_busy["lock_holder"])
                    self.assertEqual(s_busy["lock_holder"]["pid"], proc.pid)
                    self.assertEqual(s_busy["lock_holder"]["backend"], "a100")

                    # Snapshot fingerprint must change between idle and occupied
                    fp_idle = _snapshot_fingerprint({"colab_live": idle_res})
                    fp_busy = _snapshot_fingerprint({"colab_live": busy_res})
                    self.assertNotEqual(fp_idle, fp_busy)

                    # Keepalive must skip pinging while flock is held
                    ka = ColabKeepaliveManager(
                        config_dir=cfg_dir,
                        lock_dir=lock_dir,
                        backends_config=backends_cfg,
                        tick_sec=0.05,
                    )
                    with (
                        mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                        mock.patch("server.colab_info.subprocess.Popen") as popen_mock,
                    ):
                        ka_state = ka.tick_once(now=1_750_000_000.0)
                        popen_mock.assert_not_called()
                        self.assertEqual(ka_state["sessions"]["colab-a100"]["last_status"], "skipped_busy")
                finally:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.write("\n")
                            proc.stdin.flush()
                        except OSError:
                            pass
                    proc.wait(timeout=5)

            # 3. Immediately back to idle after child exits (even with stale meta.json left on disk)
            self.assertTrue(meta_path.exists())
            with mock.patch(
                "server.colab_info.get_colab_cli_options",
                return_value={"available": True, "colab_bin": "/usr/local/bin/colab", "gpu_candidates": ["A100"], "tpu_candidates": [], "supports_high_mem": True, "error": ""},
            ):
                after_res = get_live_colab_sessions(
                    config_dir=cfg_dir,
                    lock_dir=lock_dir,
                    backends_config=backends_cfg,
                )
            self.assertEqual(after_res["occupied_count"], 0)
            self.assertEqual(after_res["idle_count"], 1)
            s_after = after_res["active_sessions"][0]
            self.assertEqual(s_after["usage_status"], "idle")
            self.assertFalse(s_after["in_use"])
            self.assertIsNone(s_after["lock_holder"])

    def test_colab_occupied_via_gpu_telemetry_running_and_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_dir = root / "colab-cli"
            lock_dir = root / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            backends_cfg = root / "gpu_backends.json"

            self._write_json(
                cfg_dir / "sessions.json",
                {
                    "colab-idle": {
                        "name": "colab-idle",
                        "accelerator": "A100",
                        "running": None,
                        "gpu_memory_used_mib": 128,
                        "gpu_memory_total_mib": 40960,
                        "gpu_utilization": 0,
                        "active_processes": 0,
                    },
                    "colab-vram": {
                        "name": "colab-vram",
                        "accelerator": "A100",
                        "running": None,
                        "gpu_telemetry": {
                            "memory_used_mib": 14540,
                            "memory_total_mib": 40960,
                            "utilization_gpu": 0,
                        },
                    },
                    "colab-running": {
                        "name": "colab-running",
                        "accelerator": "L4",
                        "running": "python train.py",
                    },
                    "colab-offline": {
                        "name": "colab-offline",
                        "accelerator": "T4",
                        "status": "offline",
                        "gpu_memory_used_mib": 8192,
                    },
                },
            )
            with mock.patch(
                "server.colab_info.get_colab_cli_options",
                return_value={"available": True, "colab_bin": "/usr/local/bin/colab", "gpu_candidates": ["A100"], "tpu_candidates": [], "supports_high_mem": True, "error": ""},
            ):
                res = get_live_colab_sessions(
                    config_dir=cfg_dir,
                    lock_dir=lock_dir,
                    backends_config=backends_cfg,
                )
            by_name = {s["name"]: s for s in res["active_sessions"]}
            self.assertEqual(res["active_count"], 4)
            self.assertEqual(res["idle_count"], 1)
            self.assertEqual(res["occupied_count"], 2)

            self.assertEqual(by_name["colab-idle"]["usage_status"], "idle")
            self.assertFalse(by_name["colab-idle"]["in_use"])

            self.assertEqual(by_name["colab-vram"]["usage_status"], "occupied")
            self.assertTrue(by_name["colab-vram"]["in_use"])
            self.assertIn("14.2 GiB used", by_name["colab-vram"]["in_use_reason"])

            self.assertEqual(by_name["colab-running"]["usage_status"], "occupied")
            self.assertTrue(by_name["colab-running"]["in_use"])
            self.assertIn("python train.py", by_name["colab-running"]["busy_detail"])

            self.assertEqual(by_name["colab-offline"]["usage_status"], "offline")
            self.assertFalse(by_name["colab-offline"]["in_use"])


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
        # All review checks passed without a FINDINGS comment -> ready_to_merge
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_green, review=None),
            "ready_to_merge",
        )

        # Indeterminate review check (e.g. skipped, no ZERO verdict) -> review_pending
        checks_rev_skipped, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "Agent Review", "status": "COMPLETED", "conclusion": "SKIPPED"},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_rev_skipped, review=None),
            "review_pending",
        )

        # No-CI PR (no checks at all) -> ready_to_merge
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=[], review=None),
            "ready_to_merge",
        )

        # CI-only repo (all CI checks passed, no review check) -> ready_to_merge
        checks_ci_only, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
            ]
        )
        self.assertEqual(
            classify_pr_state(pr_state="OPEN", mergeable="MERGEABLE", checks=checks_ci_only, review=None),
            "ready_to_merge",
        )

        # Stale FINDINGS comment from older commit does NOT override a freshly passed review check
        checks_fresh_review, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {
                    "name": "Agent Review (non-blocking)",
                    "status": "COMPLETED",
                    "conclusion": "SUCCESS",
                    "startedAt": "2026-12-15T06:20:00Z",
                    "completedAt": "2026-12-15T06:21:30Z",
                },
            ]
        )
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_fresh_review,
                review={
                    "verdict": "FINDINGS",
                    "p0": 0,
                    "p1": 1,
                    "p2": 0,
                    "comment_updated_at": "2026-12-15T06:00:00Z",
                },
            ),
            "ready_to_merge",
        )

        # Real FINDINGS comment posted DURING the latest passing non-blocking review check is NOT hidden
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_fresh_review,
                review={
                    "verdict": "FINDINGS",
                    "p0": 0,
                    "p1": 1,
                    "p2": 0,
                    "comment_updated_at": "2026-12-15T06:21:10Z",
                },
            ),
            "review_findings",
        )

        # Real FINDINGS when review check FAILED or when NO review check exists is NEVER hidden
        checks_failed_review, _ = normalize_checks(
            [
                {"name": "Static Gates", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {
                    "name": "Agent Review",
                    "status": "COMPLETED",
                    "conclusion": "FAILURE",
                    "startedAt": "2026-12-15T06:20:00Z",
                    "completedAt": "2026-12-15T06:21:30Z",
                },
            ]
        )
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_failed_review,
                review={
                    "verdict": "FINDINGS",
                    "p0": 0,
                    "p1": 1,
                    "p2": 0,
                    "comment_updated_at": "2026-12-15T06:00:00Z",
                },
            ),
            "review_findings",
        )
        self.assertEqual(
            classify_pr_state(
                pr_state="OPEN",
                mergeable="MERGEABLE",
                checks=checks_ci_only,
                review={
                    "verdict": "FINDINGS",
                    "p0": 0,
                    "p1": 1,
                    "p2": 0,
                    "comment_updated_at": "2026-12-15T06:00:00Z",
                },
            ),
            "review_findings",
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
                            checks=[
                                {"name": "CPU Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
                                {"name": "Agent Review", "status": "IN_PROGRESS", "conclusion": ""},
                            ],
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
                self.assertFalse(wait_res["immediate"])
                self.assertLess(elapsed, 2.0)
                self.assertEqual(wait_res["prs"][0]["state"], "ready_to_merge")
                self.assertTrue(wait_res["prs"][0]["has_ci"])
                self.assertFalse(wait_res["prs"][0]["awaiting_ci"])
                self.assertGreater(wait_res["version"], v1)

                # Default only_pending_ci=True returns immediately for already-settled PR
                imm_res = tracker.wait_for_transition(
                    repo="org/repo",
                    pr_numbers=[10],
                    since_version=wait_res["version"],
                    timeout_sec=5.0,
                )
                self.assertTrue(imm_res["immediate"])
                self.assertEqual(imm_res["reason"], "no_pending_ci")
                self.assertFalse(imm_res["changed"])
                self.assertFalse(imm_res["timed_out"])

                # Clean timeout when only_pending_ci=False and no transition occurs
                timeout_res = tracker.wait_for_transition(
                    repo="org/repo",
                    pr_numbers=[10],
                    since_version=wait_res["version"],
                    timeout_sec=0.06,
                    only_pending_ci=False,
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

                # Event-driven GET /api/prs/wait with only_pending_ci=1 returns immediately for settled PR #77
                v_before = cached_res["version"]
                t0_imm = time.monotonic()
                imm_wait_res = get_json(
                    f"/api/prs/wait?repo=org/repo&pr=77&since_version={v_before}&target_states=ready_to_merge&only_pending_ci=1&timeout=5"
                )
                self.assertLess(time.monotonic() - t0_imm, 0.5)
                self.assertTrue(imm_wait_res["immediate"])
                self.assertEqual(imm_wait_res["reason"], "no_pending_ci")
                self.assertFalse(imm_wait_res["changed"])
                self.assertFalse(imm_wait_res["timed_out"])

                # With only_pending_ci=0, GET /api/prs/wait waits and wakes immediately when PR #77 becomes ready_to_merge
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
                    f"/api/prs/wait?repo=org/repo&pr=77&since_version={v_before}&target_states=ready_to_merge&only_pending_ci=0&timeout=5"
                )
                elapsed = time.monotonic() - t0
                t_upd.join(timeout=2.0)

                self.assertTrue(wait_res["changed"])
                self.assertFalse(wait_res["immediate"])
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
                tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
                self.assertEqual(list(tools_by_name.keys()), ["pr_state", "pr_wait_transition"])
                wait_tool = tools_by_name["pr_wait_transition"]
                self.assertIn("only_pending_ci", wait_tool["inputSchema"]["properties"])
                self.assertIn("bin/review-pane-pr-wait", wait_tool["description"])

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

                # 4b. Subsequent pr_wait_transition on settled (merged) PR returns immediately by default
                imm_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 41,
                        "method": "tools/call",
                        "params": {
                            "name": "pr_wait_transition",
                            "arguments": {
                                "repo": "org/repo",
                                "pr": 55,
                                "since_version": wait_payload["version"],
                                "timeout_sec": 5,
                            },
                        },
                    }
                )
                imm_payload = json.loads(imm_resp["result"]["content"][0]["text"])
                self.assertTrue(imm_payload["immediate"])
                self.assertEqual(imm_payload["reason"], "no_pending_ci")
                self.assertFalse(imm_payload["changed"])
                self.assertFalse(imm_payload["timed_out"])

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

    def test_ci_only_flags_and_http_wait_immediate_vs_signal(self) -> None:
        refresh_calls: list[list[str]] = []

        def fake_gh(args: list[str], _cwd: str | None, _timeout: float):
            refresh_calls.append(args)
            if args[:2] == ["pr", "view"] and "101" in args:
                return True, self._make_raw_pr(number=101, checks=[], comments=[]), ""
            return False, None, "offline"

        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(
                store=store,
                gh_runner=fake_gh,
                tick_interval_sec=30.0,
                min_refresh_interval_sec=0.0,
            )
            httpd = create_sidecar_server(port=0, ui_token="", pr_tracker=tracker)
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            opener = build_opener(ProxyHandler({}))

            def get_json(path: str) -> dict:
                with opener.open(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    return json.loads(resp.read().decode("utf-8"))

            try:
                # 1. No-CI PR: ready_to_merge, has_ci=False, awaiting_ci=False
                rec_noci, _ = tracker.upsert_pr("org/repo", self._make_raw_pr(number=101, checks=[]))
                self.assertEqual(rec_noci["state"], "ready_to_merge")
                self.assertFalse(rec_noci["has_ci"])
                self.assertFalse(rec_noci["awaiting_ci"])

                # 2. CI-only passed PR: ready_to_merge, has_ci=True, awaiting_ci=False
                rec_passed, _ = tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=102,
                        checks=[{"name": "pytest", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                    ),
                )
                self.assertEqual(rec_passed["state"], "ready_to_merge")
                self.assertTrue(rec_passed["has_ci"])
                self.assertFalse(rec_passed["awaiting_ci"])

                # 3. Active CI PR: ci_running, has_ci=True, awaiting_ci=True
                rec_running, _ = tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=103,
                        checks=[{"name": "pytest", "status": "IN_PROGRESS", "conclusion": ""}],
                    ),
                )
                self.assertEqual(rec_running["state"], "ci_running")
                self.assertTrue(rec_running["has_ci"])
                self.assertTrue(rec_running["awaiting_ci"])

                # 4. Pending review PR: review_pending, has_ci=True, awaiting_ci=True
                rec_rev_pend, _ = tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=104,
                        checks=[
                            {"name": "pytest", "status": "COMPLETED", "conclusion": "SUCCESS"},
                            {"name": "Agent Review", "status": "QUEUED", "conclusion": ""},
                        ],
                    ),
                )
                self.assertEqual(rec_rev_pend["state"], "review_pending")
                self.assertTrue(rec_rev_pend["has_ci"])
                self.assertTrue(rec_rev_pend["awaiting_ci"])

                # HTTP /api/prs/wait?only_pending_ci=1 returns immediately (<0.5s) for no-CI PR #101 (with refresh=1)
                t0 = time.monotonic()
                res_noci = get_json("/api/prs/wait?repo=org/repo&pr=101&only_pending_ci=1&refresh=1&timeout=10")
                self.assertLess(time.monotonic() - t0, 0.5)
                self.assertTrue(res_noci["ok"])
                self.assertTrue(res_noci["immediate"])
                self.assertEqual(res_noci["reason"], "no_pending_ci")
                self.assertFalse(res_noci["changed"])
                self.assertFalse(res_noci["timed_out"])
                self.assertEqual(res_noci["prs"][0]["state"], "ready_to_merge")
                self.assertFalse(res_noci["prs"][0]["has_ci"])
                self.assertFalse(res_noci["prs"][0]["awaiting_ci"])
                self.assertGreaterEqual(len(refresh_calls), 1)

                # HTTP /api/prs/wait?only_pending_ci=1 returns immediately (<0.5s) for already-settled PR #102
                t0 = time.monotonic()
                res_settled = get_json("/api/prs/wait?repo=org/repo&pr=102&only_pending_ci=1&timeout=10")
                self.assertLess(time.monotonic() - t0, 0.5)
                self.assertTrue(res_settled["immediate"])
                self.assertEqual(res_settled["reason"], "no_pending_ci")
                self.assertFalse(res_settled["changed"])
                self.assertFalse(res_settled["timed_out"])

                # HTTP /api/prs/wait?only_pending_ci=1 blocks for ci_running PR #103 and wakes on Condition signal
                def _finish_ci() -> None:
                    time.sleep(0.08)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=103,
                            checks=[{"name": "pytest", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                        ),
                    )

                t_ci = threading.Thread(target=_finish_ci, daemon=True)
                t0 = time.monotonic()
                t_ci.start()
                res_ci = get_json(
                    "/api/prs/wait?repo=org/repo&pr=103&only_pending_ci=1&target_states=ready_to_merge,ci_failed&timeout=5"
                )
                elapsed = time.monotonic() - t0
                t_ci.join(timeout=2.0)

                self.assertFalse(res_ci["immediate"])
                self.assertTrue(res_ci["changed"])
                self.assertFalse(res_ci["timed_out"])
                self.assertLess(elapsed, 2.0)
                self.assertEqual(res_ci["prs"][0]["state"], "ready_to_merge")
                self.assertFalse(res_ci["prs"][0]["awaiting_ci"])

                # Stale review comment reconciled on freshly passed review check via tracker upsert
                tracker.upsert_pr(
                    "org/repo",
                    self._make_raw_pr(
                        number=105,
                        head_sha="sha-new",
                        checks=[
                            {"name": "pytest", "status": "COMPLETED", "conclusion": "SUCCESS"},
                            {
                                "name": "Agent Review (non-blocking)",
                                "status": "COMPLETED",
                                "conclusion": "SUCCESS",
                                "startedAt": "2026-12-15T08:10:00Z",
                                "completedAt": "2026-12-15T08:11:00Z",
                            },
                        ],
                        comments=[
                            {
                                "body": '<!-- AGENT_REVIEW_RESULT\n{"verdict":"FINDINGS","p0":0,"p1":1,"p2":0}\n-->',
                                "updatedAt": "2026-12-15T08:00:00Z",
                            }
                        ],
                    ),
                )
                snap_105 = tracker.get_state(repo="org/repo", pr_numbers=[105])
                self.assertEqual(snap_105["prs"][0]["state"], "ready_to_merge")
                self.assertFalse(snap_105["prs"][0]["awaiting_ci"])
            finally:
                tracker.stop()
                httpd.shutdown()
                httpd.server_close()

    def test_pr_signal_cli_end_to_end_immediate_and_active_ci_wakeup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ReviewStateStore(td)
            tracker = PRStateTracker(
                store=store,
                gh_runner=lambda _args, _cwd, _timeout: (False, None, "offline"),
                tick_interval_sec=30.0,
            )
            tracker.upsert_pr("org/repo", self._make_raw_pr(number=201, checks=[]))
            tracker.upsert_pr(
                "org/repo",
                self._make_raw_pr(
                    number=202,
                    checks=[{"name": "Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                ),
            )
            tracker.upsert_pr(
                "org/repo",
                self._make_raw_pr(
                    number=203,
                    checks=[{"name": "Unit Tests", "status": "IN_PROGRESS", "conclusion": ""}],
                ),
            )

            httpd = create_sidecar_server(port=0, ui_token="", pr_tracker=tracker)
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()

            url_file = Path(td) / "sidecar_url.txt"
            write_sidecar_url_file(f"http://127.0.0.1:{port}", path=url_file)

            repo_root = Path(__file__).resolve().parent.parent
            cli_bin = repo_root / "bin" / "review-pane-pr-wait"
            env = dict(os.environ)
            env.pop("REVIEW_PANE_URL", None)
            env["REVIEW_PANE_SIDECAR_URL_FILE"] = str(url_file)

            try:
                # 1. Normal/no-CI PR #201 returns immediately via bin/review-pane-pr-wait (exit 0)
                t0 = time.monotonic()
                proc_imm = subprocess.run(
                    [str(cli_bin), "--pr", "201", "--repo", "org/repo", "--no-refresh", "--timeout", "10"],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=5.0,
                )
                elapsed_imm = time.monotonic() - t0
                self.assertEqual(proc_imm.returncode, 0, msg=proc_imm.stderr)
                self.assertLess(elapsed_imm, 1.5)
                payload_imm = json.loads(proc_imm.stdout.strip())
                self.assertTrue(payload_imm["ok"])
                self.assertTrue(payload_imm["immediate"])
                self.assertEqual(payload_imm["reason"], "no_pending_ci")
                self.assertFalse(payload_imm["changed"])
                self.assertFalse(payload_imm["timed_out"])
                self.assertEqual(len(payload_imm["prs"]), 1)
                pr_out = payload_imm["prs"][0]
                self.assertEqual(
                    set(pr_out.keys()),
                    {
                        "number",
                        "title",
                        "state",
                        "has_ci",
                        "awaiting_ci",
                        "head_sha",
                        "mergeable",
                        "checks_summary",
                        "review",
                        "url",
                    },
                )
                self.assertEqual(pr_out["number"], 201)
                self.assertEqual(pr_out["state"], "ready_to_merge")
                self.assertFalse(pr_out["has_ci"])
                self.assertFalse(pr_out["awaiting_ci"])

                # 2. Active-CI PR #202 blocks and wakes immediately upon signal via --port override
                def _signal_pr_202() -> None:
                    time.sleep(0.12)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=202,
                            checks=[{"name": "Unit Tests", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                        ),
                    )

                t_sig = threading.Thread(target=_signal_pr_202, daemon=True)
                t0 = time.monotonic()
                t_sig.start()
                proc_sig = subprocess.run(
                    [
                        str(cli_bin),
                        "--pr",
                        "202",
                        "--repo",
                        "org/repo",
                        "--port",
                        str(port),
                        "--no-refresh",
                        "--timeout",
                        "10",
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=5.0,
                )
                elapsed_sig = time.monotonic() - t0
                t_sig.join(timeout=2.0)

                self.assertEqual(proc_sig.returncode, 0, msg=proc_sig.stderr)
                self.assertLess(elapsed_sig, 2.5)
                payload_sig = json.loads(proc_sig.stdout.strip())
                self.assertTrue(payload_sig["ok"])
                self.assertFalse(payload_sig["immediate"])
                self.assertTrue(payload_sig["changed"])
                self.assertFalse(payload_sig["timed_out"])
                self.assertEqual(payload_sig["prs"][0]["number"], 202)
                self.assertEqual(payload_sig["prs"][0]["state"], "ready_to_merge")
                self.assertTrue(payload_sig["prs"][0]["has_ci"])
                self.assertFalse(payload_sig["prs"][0]["awaiting_ci"])

                # 3. Multi-slice re-wait across slice_max_sec boundary succeeds cleanly
                def _signal_pr_203() -> None:
                    time.sleep(0.22)
                    tracker.upsert_pr(
                        "org/repo",
                        self._make_raw_pr(
                            number=203,
                            checks=[{"name": "Unit Tests", "status": "COMPLETED", "conclusion": "FAILURE"}],
                        ),
                    )

                t_sig2 = threading.Thread(target=_signal_pr_203, daemon=True)
                t_sig2.start()
                multi_res = wait_for_pr_signal(
                    pr_csv="203",
                    repo="org/repo",
                    timeout_sec=3.0,
                    no_refresh=True,
                    port_override=port,
                    slice_max_sec=0.08,
                )
                t_sig2.join(timeout=2.0)
                self.assertTrue(multi_res["ok"])
                self.assertTrue(multi_res["changed"])
                self.assertFalse(multi_res["timed_out"])
                self.assertEqual(multi_res["prs"][0]["state"], "ci_failed")
            finally:
                tracker.stop()
                httpd.shutdown()
                httpd.server_close()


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

    def test_subagents_sorted_alphabetically_stable_across_timestamp_updates(self) -> None:
        from server import conversations

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            telem_file = tdir / f"agent_subagents_{os.getpid()}.json"
            telem_file.write_text(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "source": "cli",
                        "adapter": "qoderclicn",
                        "updated_at": now_iso,
                        "sessions": [
                            {
                                "session_id": "s-z",
                                "role": "W2C Finisher",
                                "status": "running",
                                "updated_at": "2026-12-17T10:00:30Z",
                            },
                            {
                                "session_id": "s-a2",
                                "role": "W2A Reviewer",
                                "status": "running",
                                "updated_at": "2026-12-17T10:00:05Z",
                            },
                            {
                                "session_id": "s-a1",
                                "role": "W2A Reviewer",
                                "status": "running",
                                "updated_at": "2026-12-17T10:00:20Z",
                            },
                            {
                                "session_id": "s-b",
                                "role": "w2b coder",
                                "status": "running",
                                "updated_at": "2026-12-17T10:00:10Z",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            running = conversations.list_running_dsh_subagents(telemetry_dir=tdir)
            self.assertEqual(
                [x["id"] for x in running],
                ["cli:s-a1", "cli:s-a2", "cli:s-b", "cli:s-z"],
            )

    def test_child_subagents_not_fully_idle_proc_tasks_and_state_classification(self) -> None:
        from server import conversations

        self.assertEqual(
            conversations.classify_subagent_state("CASCADE_RUN_STATUS_RUNNING", not_fully_idle=True),
            ("running", "运行中", "RUN_STATE_RUNNING"),
        )
        self.assertEqual(
            conversations.classify_subagent_state(
                "CASCADE_RUN_STATUS_IDLE",
                not_fully_idle=True,
                live_bg_tasks=[{"task_id": "task-1", "pid": 123, "summary": "pytest"}],
            ),
            ("waiting_task", "等待后台任务", "RUN_STATE_RUNNING"),
        )
        self.assertEqual(
            conversations.classify_subagent_state("CASCADE_RUN_STATUS_IDLE", not_fully_idle=True),
            ("waiting", "等待唤醒", "RUN_STATE_RUNNING"),
        )
        self.assertEqual(
            conversations.classify_subagent_state("CASCADE_RUN_STATUS_CANCELLING", not_fully_idle=True),
            ("cancelling", "停止中", "RUN_STATE_CANCELLING"),
        )
        self.assertEqual(
            conversations.classify_subagent_state("CASCADE_RUN_STATUS_IDLE", not_fully_idle=False),
            ("idle", "空闲", "RUN_STATE_IDLE"),
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain_dir = root / "brain"
            db_path = root / "conversation_summaries.db"
            parent_id = "parent-nfi-1"
            c_run = "child-a-running"
            c_wait_task = "child-b-wait-task"
            c_wait_wake = "child-c-wait-wake"
            c_wal_lag = "child-d-wal-lag"
            c_cancel = "child-e-cancelling"
            c_idle = "child-f-idle"
            c_killed = "child-g-killed"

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
                    not_fully_idle INTEGER
                )
                """
            )
            rows = [
                (c_run, "A Running", "", 10, "2026-12-18 00:20:00+00:00", "CASCADE_RUN_STATUS_RUNNING", "", "self", parent_id, 0, 1),
                (c_wait_task, "B Wait Task", "", 12, "2026-12-18 00:19:00+00:00", "CASCADE_RUN_STATUS_IDLE", "", "self", parent_id, 0, 1),
                (c_wait_wake, "C Wait Wake", "", 14, "2026-12-18 00:18:00+00:00", "CASCADE_RUN_STATUS_IDLE", "", "self", parent_id, 0, 1),
                (c_wal_lag, "D WAL Lag", "", 15, "2026-12-18 00:17:00+00:00", "CASCADE_RUN_STATUS_IDLE", "", "self", parent_id, 0, 0),
                (c_cancel, "E Cancelling", "", 16, "2026-12-18 00:16:00+00:00", "CASCADE_RUN_STATUS_CANCELLING", "", "self", parent_id, 0, 1),
                (c_idle, "F Done Idle", "", 20, "2026-12-18 00:15:00+00:00", "CASCADE_RUN_STATUS_IDLE", "", "self", parent_id, 0, 0),
                (c_killed, "G Killed", "", 22, "2026-12-18 00:14:00+00:00", "CASCADE_RUN_STATUS_IDLE", "", "self", parent_id, 1, 1),
            ]
            conn.executemany(
                "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
            conn.close()

            live_proc_by_cid = {
                c_wait_task: [{"task_id": "task-179", "pid": 5555, "summary": "Run diag on GPU 1"}],
                c_wal_lag: [{"task_id": "task-200", "pid": 6666, "summary": "Compile CUDA kernel"}],
            }

            with (
                mock.patch.object(conversations, "BRAIN_DIR", brain_dir),
                mock.patch.object(conversations, "SUMMARIES_DB_PATH", db_path),
                mock.patch.object(conversations, "SUMMARIES_WAL_PATH", root / "none.wal"),
                mock.patch.object(conversations, "ANNOTATIONS_DIR", root / "ann"),
            ):
                conversations._CHILDREN_CACHE.clear()
                subs = conversations.list_running_child_subagents(
                    parent_id,
                    limit=20,
                    live_proc_by_cid=live_proc_by_cid,
                )
                by_id = {s["id"]: s for s in subs}
                self.assertEqual(
                    [s["id"] for s in subs],
                    [c_run, c_wait_task, c_wait_wake, c_wal_lag, c_cancel],
                )
                self.assertEqual(by_id[c_run]["subagent_state"], "running")
                self.assertEqual(by_id[c_wait_task]["subagent_state"], "waiting_task")
                self.assertEqual(by_id[c_wait_task]["background_tasks"][0]["summary"], "Run diag on GPU 1")
                self.assertEqual(by_id[c_wait_task]["active_tool"], "run_command")
                self.assertEqual(by_id[c_wait_wake]["subagent_state"], "waiting")
                self.assertEqual(by_id[c_wal_lag]["subagent_state"], "waiting_task")
                self.assertEqual(by_id[c_cancel]["subagent_state"], "cancelling")
                self.assertEqual(by_id[c_cancel]["run_state"], "RUN_STATE_CANCELLING")
                self.assertNotIn(c_idle, by_id)
                self.assertNotIn(c_killed, by_id)

    def test_run_workflow_subagents_and_grandchildren_via_raw_summary_protobuf(self) -> None:
        from server import conversations

        def _varint(v: int) -> bytes:
            out = bytearray()
            while True:
                b = v & 0x7F
                v >>= 7
                if v:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    break
            return bytes(out)

        def _pb_bytes(fnum: int, payload: bytes) -> bytes:
            return _varint((fnum << 3) | 2) + _varint(len(payload)) + payload

        def _pb_str(fnum: int, s: str) -> bytes:
            return _pb_bytes(fnum, s.encode("utf-8"))

        def _pb_int(fnum: int, v: int) -> bytes:
            return _varint((fnum << 3) | 0) + _varint(v)

        def _make_raw_summary(
            *,
            root_id: str,
            parent_id: str = "",
            wf_parent_id: str = "",
            wf_step: int | None = None,
            wf_tool: str = "",
            wf_role: str = "",
            sub_type: str = "",
            sub_role: str = "",
            sub_model: str = "",
        ) -> bytes:
            meta = b""
            if parent_id:
                meta += _pb_str(5, parent_id)
            if root_id:
                meta += _pb_str(6, root_id)
            if sub_type or sub_role or sub_model:
                sub = b""
                if sub_type:
                    sub += _pb_str(1, sub_type)
                if sub_role:
                    sub += _pb_str(2, sub_role)
                if sub_model:
                    sub += _pb_str(12, sub_model)
                meta += _pb_bytes(8, sub)
            if wf_parent_id or wf_role or wf_tool:
                wf_inner = b""
                if wf_parent_id:
                    wf_inner += _pb_str(1, wf_parent_id)
                if wf_step is not None:
                    wf_inner += _pb_int(2, wf_step)
                if wf_tool:
                    wf_inner += _pb_bytes(3, _pb_str(1, "call_123") + _pb_str(2, wf_tool))
                if wf_role:
                    wf_inner += _pb_str(4, wf_role)
                meta += _pb_bytes(12, _pb_int(3, 1) + _pb_bytes(1, wf_inner))
            return _pb_bytes(17, meta)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain_dir = root / "brain"
            db_path = root / "conversation_summaries.db"
            parent_id = "parent-wf-root"
            other_parent_id = "other-wf-root"
            wf_run = "wf-child-1-running"
            wf_bg = "wf-child-2-bg-task"
            wf_grand = "wf-grandchild-3"
            wf_other = "wf-child-other-parent"

            for cid in (parent_id, other_parent_id, wf_run, wf_bg, wf_grand, wf_other):
                tpath = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
                tpath.parent.mkdir(parents=True, exist_ok=True)
                tpath.write_text("", encoding="utf-8")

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
                    nesting_depth INTEGER,
                    not_fully_idle INTEGER,
                    raw_summary BLOB
                )
                """
            )
            rows = [
                (
                    parent_id,
                    "Repo Codebase Review",
                    "Review repo",
                    48,
                    "2026-12-30 05:55:00+00:00",
                    "CASCADE_RUN_STATUS_IDLE",
                    "proj",
                    "",
                    "",
                    0,
                    0,
                    1,
                    _make_raw_summary(root_id=parent_id),
                ),
                (
                    wf_run,
                    "",
                    "Audit CUDA & C++ runtime",
                    126,
                    "2026-12-30 05:56:52+00:00",
                    "CASCADE_RUN_STATUS_RUNNING",
                    "proj",
                    "self",
                    "",
                    0,
                    0,
                    1,
                    _make_raw_summary(
                        root_id=parent_id,
                        wf_parent_id=parent_id,
                        wf_step=32,
                        wf_tool="run_workflow",
                        wf_role="CUDA & C++ Runtime (csrc/)",
                    ),
                ),
                (
                    wf_bg,
                    "",
                    "Audit Engine Core",
                    90,
                    "2026-12-30 05:56:40+00:00",
                    "CASCADE_RUN_STATUS_IDLE",
                    "proj",
                    "self",
                    "",
                    0,
                    0,
                    0,
                    _make_raw_summary(
                        root_id=parent_id,
                        wf_parent_id=parent_id,
                        wf_step=32,
                        wf_tool="run_workflow",
                        wf_role="Engine Core (engine/)",
                    ),
                ),
                (
                    wf_grand,
                    "",
                    "Review diff",
                    22,
                    "2026-12-30 05:56:55+00:00",
                    "CASCADE_RUN_STATUS_RUNNING",
                    "proj",
                    "research",
                    wf_run,
                    0,
                    1,
                    1,
                    _make_raw_summary(
                        root_id=parent_id,
                        parent_id=wf_run,
                        sub_type="research",
                        sub_role="Adversarial PR Reviewer",
                        sub_model="Gemini Helium (High)",
                    ),
                ),
                (
                    wf_other,
                    "",
                    "Unrelated workflow",
                    15,
                    "2026-12-30 05:56:59+00:00",
                    "CASCADE_RUN_STATUS_RUNNING",
                    "proj",
                    "self",
                    "",
                    0,
                    0,
                    1,
                    _make_raw_summary(
                        root_id=other_parent_id,
                        wf_parent_id=other_parent_id,
                        wf_step=10,
                        wf_tool="run_workflow",
                        wf_role="Other Session Worker",
                    ),
                ),
            ]
            conn.executemany(
                "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
            conn.close()

            live_proc_by_cid = {
                wf_bg: [{"task_id": "task-12", "pid": 7777, "summary": "pytest engine"}],
            }

            with (
                mock.patch.object(conversations, "BRAIN_DIR", brain_dir),
                mock.patch.object(conversations, "SUMMARIES_DB_PATH", db_path),
                mock.patch.object(conversations, "SUMMARIES_WAL_PATH", root / "none.wal"),
                mock.patch.object(conversations, "ANNOTATIONS_DIR", root / "ann"),
            ):
                conversations._SESSIONS_CACHE = None
                conversations._CHILDREN_CACHE.clear()
                conversations._PARENT_INVOCATIONS_CACHE.clear()
                conversations._SUBAGENT_TAIL_CACHE.clear()

                # Top-level session list must NOT include depth=0 run_workflow children
                top_sessions = conversations.list_sessions(limit=20)
                self.assertEqual([s["id"] for s in top_sessions], [parent_id])

                # Running child subagents must include workflow children + grandchild, not other session's
                subs = conversations.list_running_child_subagents(
                    parent_id,
                    limit=20,
                    live_proc_by_cid=live_proc_by_cid,
                )
                by_id = {s["id"]: s for s in subs}
                self.assertEqual(set(by_id.keys()), {wf_run, wf_bg, wf_grand})
                self.assertNotIn(wf_other, by_id)

                self.assertEqual(by_id[wf_run]["role"], "CUDA & C++ Runtime (csrc/)")
                self.assertEqual(by_id[wf_run]["type_name"], "run_workflow")
                self.assertEqual(by_id[wf_run]["step_index"], 32)
                self.assertEqual(by_id[wf_run]["subagent_state"], "running")
                self.assertEqual(by_id[wf_run]["prompt_preview"], "Audit CUDA & C++ runtime")

                self.assertEqual(by_id[wf_bg]["role"], "Engine Core (engine/)")
                self.assertEqual(by_id[wf_bg]["subagent_state"], "waiting_task")
                self.assertEqual(by_id[wf_bg]["background_tasks"][0]["summary"], "pytest engine")

                self.assertEqual(by_id[wf_grand]["role"], "Adversarial PR Reviewer")
                self.assertEqual(by_id[wf_grand]["type_name"], "research")
                self.assertEqual(by_id[wf_grand]["model"], "Gemini Helium (High)")


class _MockLocalGPUManager(LocalGPUManager):
    """Test double that simulates nvidia-smi and holder child processes without touching real GPUs."""

    def __init__(
        self,
        *,
        gpus_csv: str,
        apps_csv: str = "",
        registry_path: Path,
        max_hold_cards: int | None = None,
        initial_alive_pids: set[int] | None = None,
        watchdog_interval_sec: float = 0.05,
        drain_timeout_sec: float = 0.1,
        drain_poll_sec: float = 0.02,
        inline_rehold_wait_sec: float = 0.04,
        rehold_wait_timeout_sec: float = 5.0,
        pending_rehold_poll_sec: float = 0.03,
        handoff_poll_sec: float = 0.02,
        pid_uids: dict[int, int | None] | None = None,
        hold_max_existing_mib: int | None = None,
        on_state_change=None,
    ) -> None:
        self.mock_gpus = parse_nvidia_smi_gpus_csv(gpus_csv)
        self.mock_apps = parse_nvidia_smi_apps_csv(apps_csv)
        self.mock_smi_ok = True
        self.mock_smi_err = ""
        self.alive_pids: set[int] = set(initial_alive_pids or ())
        self.terminated_pids: list[int] = []
        self.spawned_calls: list[tuple[int, int]] = []
        self.pid_uids: dict[int, int | None] = dict(pid_uids or {})
        self._next_pid = 800001
        super().__init__(
            max_hold_cards=max_hold_cards,
            hold_max_existing_mib=hold_max_existing_mib,
            cache_ttl_sec=0.0,
            registry_path=registry_path,
            watchdog_interval_sec=watchdog_interval_sec,
            drain_timeout_sec=drain_timeout_sec,
            drain_poll_sec=drain_poll_sec,
            inline_rehold_wait_sec=inline_rehold_wait_sec,
            rehold_wait_timeout_sec=rehold_wait_timeout_sec,
            pending_rehold_poll_sec=pending_rehold_poll_sec,
            handoff_poll_sec=handoff_poll_sec,
            on_state_change=on_state_change,
        )

    def _get_pid_uid(self, pid: int) -> int | None:
        if pid in self.pid_uids:
            return self.pid_uids[pid]
        return super()._get_pid_uid(pid)

    def _is_holder_alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def _query_nvidia_smi(self) -> tuple[bool, list[dict], list[dict], str]:
        if not self.mock_smi_ok:
            return False, [], [], self.mock_smi_err or "nvidia-smi unavailable"
        gpus_out: list[dict] = []
        apps_out = [dict(a) for a in self.mock_apps]
        for g in self.mock_gpus:
            gd = dict(g)
            entry = self._entries.get(str(gd["index"]))
            if entry and not entry.get("leased_to") and entry.get("pid") in self.alive_pids:
                held_mib = int(entry["mib"])
                gd["memory_used_mib"] = held_mib
                gd["memory_free_mib"] = max(0, gd["memory_total_mib"] - held_mib)
                apps_out.append(
                    {
                        "gpu_uuid": gd["uuid"],
                        "pid": int(entry["pid"]),
                        "process_name": "/usr/bin/python3",
                        "used_memory_mib": held_mib,
                    }
                )
            gpus_out.append(gd)
        return True, gpus_out, apps_out, ""

    def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
        pid = self._next_pid
        self._next_pid += 1
        self.alive_pids.add(pid)
        self.spawned_calls.append((gpu_index, hold_mib))
        return pid, hold_mib

    def _terminate_holder(self, pid: int) -> None:
        self.alive_pids.discard(pid)
        self.terminated_pids.append(pid)


class TestLocalGPUManager(unittest.TestCase):
    SAMPLE_GPUS_CSV = "\n".join(
        [
            "0, GPU-0000, NVIDIA A800-SXM4-80GB, 74235, 6917, 81920, 100",
            "1, GPU-1111, NVIDIA A800-SXM4-80GB, 15167, 65985, 81920, 0",
            "2, GPU-2222, NVIDIA A800-SXM4-80GB, 0, 81152, 81920, 0",
            "3, GPU-3333, NVIDIA A800-SXM4-80GB, 0, 81152, 81920, 0",
            "4, GPU-4444, NVIDIA A800-SXM4-80GB, 800, 80352, 81920, 0",
            "5, GPU-5555, NVIDIA RTX 4090, 12, 24000, 24576, 0",
        ]
    )
    SAMPLE_APPS_CSV = "\n".join(
        [
            "GPU-0000, 10001, VLLM::EngineCore, 74226",
            "GPU-1111, 10002, /home/other/python, 15158",
        ]
    )

    def test_csv_parsing_and_idle_filtering(self) -> None:
        gpus = parse_nvidia_smi_gpus_csv(
            self.SAMPLE_GPUS_CSV + "\n6, GPU-6666, NVIDIA T4, 0, 15000, 15360, [N/A]\n"
        )
        self.assertEqual(len(gpus), 7)
        self.assertEqual(gpus[0]["index"], 0)
        self.assertEqual(gpus[0]["memory_used_mib"], 74235)
        self.assertEqual(gpus[6]["utilization_gpu"], 0)

        apps = parse_nvidia_smi_apps_csv(
            "GPU-0000, 1234, /tmp/a,b/python, 2048\nGPU-1111, 5678, vllm, [N/A]\n"
        )
        self.assertEqual(len(apps), 2)
        self.assertEqual(apps[0]["process_name"], "/tmp/a,b/python")
        self.assertEqual(apps[0]["used_memory_mib"], 2048)
        self.assertEqual(apps[1]["used_memory_mib"], 0)

        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            st = mgr.get_state(force=True)
            self.assertTrue(st["ok"])
            self.assertEqual(st["total_gpus"], 6)
            self.assertEqual(st["held_count"], 0)
            # GPUs 0, 1 (compute apps) are hidden as other_busy; GPU 4 (800 MiB < 1024 MiB, 0% util) is holdable_low_vram
            self.assertEqual(st["hidden_busy_count"], 2)
            self.assertEqual(st["idle_count"], 3)
            self.assertEqual(st["holdable_low_vram_count"], 1)
            visible_indices = [g["index"] for g in st["visible_gpus"]]
            self.assertEqual(visible_indices, [2, 3, 5, 4])
            for g in st["visible_gpus"]:
                if g["index"] == 4:
                    self.assertFalse(g["is_idle"])
                    self.assertTrue(g["is_holdable"])
                    self.assertTrue(g["is_holdable_low_vram"])
                    self.assertEqual(g["status"], "holdable_low_vram")
                else:
                    self.assertTrue(g["is_idle"])
                    self.assertEqual(g["status"], "idle")

    def test_hold_unlimited_non_idle_refusal_clamp_and_readopt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=reg,
            )
            self.assertIsNone(mgr.max_hold_cards)

            # Refuse busy GPU 0 (external process with 74226 MiB >= 1024 MiB)
            r_busy0 = mgr.hold_gpu(0)
            self.assertFalse(r_busy0["ok"])
            self.assertIn("not idle", r_busy0["error"])

            # GPU 4 (800 MiB < 1024 MiB, 0% util, no apps) is allowed via sub-1GiB hold rule
            # only when explicitly requested; test strict refusal via hold_max_existing_mib=0
            mgr_strict = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders_strict.json",
                hold_max_existing_mib=0,
            )
            r_busy4 = mgr_strict.hold_gpu(4)
            self.assertFalse(r_busy4["ok"])
            self.assertIn("not idle", r_busy4["error"])

            # Hold idle GPU 3 (80GB -> default 49152 MiB)
            r1 = mgr.hold_gpu(3)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["mib"], 49152)
            self.assertEqual(r1["state"]["held_count"], 1)
            self.assertEqual(r1["state"]["idle_count"], 2)
            self.assertTrue(r1["state"]["can_hold_more"])
            # Held GPU sorted first, idle next, holdable_low_vram (GPU 4) last
            self.assertEqual([g["index"] for g in r1["state"]["visible_gpus"]], [3, 2, 5, 4])
            self.assertEqual(r1["state"]["visible_gpus"][0]["status"], "held")

            # Hold smaller idle GPU 5 (24000 MiB free -> clamped to 85% = 20400 MiB)
            r2 = mgr.hold_gpu(5)
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["mib"], int(24000 * 0.85))
            self.assertEqual(r2["state"]["held_count"], 2)
            self.assertTrue(r2["state"]["can_hold_more"])

            # Unlimited holds: 3rd idle GPU 2 succeeds without any 2-card cap
            r3 = mgr.hold_gpu(2)
            self.assertTrue(r3["ok"])
            self.assertEqual(r3["state"]["held_count"], 3)
            self.assertEqual(r3["state"]["idle_count"], 0)
            self.assertTrue(r3["state"]["can_hold_more"])

            # Registry persisted & re-adopted across restart (pruning dead PIDs)
            pid3, pid5, pid2 = r1["pid"], r2["pid"], r3["pid"]
            self.assertTrue(reg.exists())
            # Copy registry to a separate file so mgr2's pruning does not disturb mgr's state
            reg_copy = Path(td) / "holders_restart.json"
            reg_copy.write_text(reg.read_text(encoding="utf-8"), encoding="utf-8")
            mgr2 = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=reg_copy,
                initial_alive_pids={pid3},
            )
            st2 = mgr2.get_state(force=True)
            self.assertEqual(st2["held_count"], 1)
            self.assertEqual([g["index"] for g in st2["visible_gpus"] if g["is_held"]], [3])

            # Release single GPU and release_all
            rel = mgr.release_gpu(3)
            self.assertTrue(rel["ok"])
            self.assertIn(pid3, mgr.terminated_pids)
            self.assertEqual(rel["state"]["held_count"], 2)

            rel_all = mgr.release_all()
            self.assertTrue(rel_all["ok"])
            self.assertEqual(rel_all["released"], [2, 5])
            self.assertIn(pid2, mgr.terminated_pids)
            self.assertIn(pid5, mgr.terminated_pids)
            self.assertEqual(rel_all["state"]["held_count"], 0)
            self.assertEqual(rel_all["state"]["idle_count"], 3)

    def test_lease_acquire_yield_and_rehold_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            # Hold GPU 3 first
            h = mgr.hold_gpu(3)
            self.assertTrue(h["ok"])
            first_pid = h["pid"]

            # Acquire lease -> yields held GPU 3 holder immediately
            acq = mgr.acquire_lease(lease_id="pytest-1", rehold_on_release=True)
            self.assertTrue(acq["ok"])
            self.assertEqual(acq["gpu_index"], 3)
            self.assertEqual(acq["lease_id"], "pytest-1")
            self.assertTrue(acq["yielded_holder"])
            self.assertIn(first_pid, mgr.terminated_pids)
            self.assertEqual(acq["state"]["held_count"], 0)
            self.assertEqual(acq["state"]["leased_count"], 1)

            # Release lease -> GPU 3 is idle, so it automatically re-holds with a new PID!
            rel = mgr.release_lease("pytest-1")
            self.assertTrue(rel["ok"])
            self.assertEqual(rel["gpu_index"], 3)
            self.assertTrue(rel["reheld"])
            self.assertEqual(rel["state"]["held_count"], 1)
            self.assertEqual(rel["state"]["leased_count"], 0)
            new_holder = next(g["holder"] for g in rel["state"]["visible_gpus"] if g["index"] == 3)
            self.assertNotEqual(new_holder["pid"], first_pid)

            # Acquire lease on GPU 3 again, and simulate an external process occupying part of it on release:
            # Anti-intrusion re-hold MUST immediately reclaim available safe free VRAM instead of surrendering!
            acq2 = mgr.acquire_lease(lease_id="pytest-2", gpu_index=3, rehold_on_release=True)
            self.assertTrue(acq2["ok"])
            g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
            g3_mock["memory_used_mib"] = 4096
            g3_mock["memory_free_mib"] = 77824
            mgr.mock_apps.append(
                {
                    "gpu_uuid": "GPU-3333",
                    "pid": 99999,
                    "process_name": "pytest",
                    "used_memory_mib": 4096,
                }
            )
            rel2 = mgr.release_lease("pytest-2")
            self.assertTrue(rel2["ok"])
            self.assertTrue(rel2["reheld"])
            self.assertEqual(rel2["state"]["held_count"], 1)
            self.assertEqual(rel2["state"]["leased_count"], 0)

    def test_http_local_gpu_endpoints_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            httpd = create_sidecar_server(port=0, ui_token="gpu-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                def get_json(path: str) -> dict:
                    req = Request(f"http://127.0.0.1:{port}{path}", method="GET")
                    with opener.open(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        return json.loads(resp.read().decode("utf-8"))

                def post_json(path: str, payload: dict, expect_status: int = 200) -> dict:
                    req = Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Sidecar-Token": "gpu-tok"},
                        method="POST",
                    )
                    try:
                        with opener.open(req, timeout=5) as resp:
                            self.assertEqual(resp.status, expect_status)
                            return json.loads(resp.read().decode("utf-8"))
                    except HTTPError as exc:
                        try:
                            self.assertEqual(exc.code, expect_status)
                            return json.loads(exc.read().decode("utf-8"))
                        finally:
                            exc.close()

                # GET /api/gpu/local/state
                st = get_json("/api/gpu/local/state?refresh=1")
                self.assertTrue(st["ok"])
                self.assertEqual(st["idle_count"], 3)
                self.assertEqual(st["holdable_low_vram_count"], 1)
                self.assertEqual(st["hidden_busy_count"], 2)

                # POST /api/gpu/local/hold missing gpu_index -> 400
                bad = post_json("/api/gpu/local/hold", {}, expect_status=400)
                self.assertFalse(bad["ok"])

                # Hold all 3 idle GPUs (no 2-card cap)
                h2 = post_json("/api/gpu/local/hold", {"gpu_index": 2})
                self.assertTrue(h2["ok"])
                self.assertEqual(h2["state"]["held_count"], 1)

                h3 = post_json("/api/gpu/local/hold", {"gpu_index": 3})
                self.assertTrue(h3["ok"])
                self.assertEqual(h3["state"]["held_count"], 2)

                h5 = post_json("/api/gpu/local/hold", {"gpu_index": 5})
                self.assertTrue(h5["ok"])
                self.assertEqual(h5["state"]["held_count"], 3)

                # Non-idle GPU 0 still refused
                h0 = post_json("/api/gpu/local/hold", {"gpu_index": 0})
                self.assertFalse(h0["ok"])

                # Acquire lease -> yields one held GPU -> release lease re-holds it
                acq = post_json("/api/gpu/local/acquire", {"lease_id": "http-job-1"})
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["gpu_index"], 2)
                self.assertEqual(acq["state"]["leased_count"], 1)
                self.assertEqual(acq["state"]["held_count"], 2)

                rel_lease = post_json("/api/gpu/local/release_lease", {"lease_id": "http-job-1"})
                self.assertTrue(rel_lease["ok"])
                self.assertTrue(rel_lease["reheld"])
                self.assertEqual(rel_lease["state"]["held_count"], 3)

                # Release single GPU 2, then verify snapshot, then release_all remaining GPUs 3 & 5
                r2 = post_json("/api/gpu/local/release", {"gpu_index": 2})
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["state"]["held_count"], 2)

                # Verify snapshot includes local_gpu and counts
                with mock.patch("server.engine.LOCAL_GPU_MANAGER", mgr):
                    snap = build_local_snapshot()
                self.assertIn("local_gpu", snap)
                self.assertEqual(snap["counts"]["held_local_gpus"], 2)
                self.assertEqual(snap["counts"]["idle_local_gpus"], 1)

                r_all = post_json("/api/gpu/local/release_all", {})
                self.assertTrue(r_all["ok"])
                self.assertEqual(r_all["released"], [3, 5])
                self.assertEqual(r_all["state"]["held_count"], 0)
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_held_only_policy_and_never_rehold_unheld_idle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            httpd = create_sidecar_server(port=0, ui_token="tok-a", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                # Option A default (held_only=True): even though GPUs 2, 3, 5 are idle,
                # acquire_lease refuses with reason="no_held_gpu" and HTTP 409.
                acq_direct = mgr.acquire_lease(lease_id="should-fail")
                self.assertFalse(acq_direct["ok"])
                self.assertEqual(acq_direct["reason"], "no_held_gpu")

                req = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps({"lease_id": "http-no-held"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Sidecar-Token": "tok-a"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    opener.open(req, timeout=5)
                try:
                    self.assertEqual(ctx.exception.code, 409)
                    body = json.loads(ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
                self.assertFalse(body["ok"])
                self.assertEqual(body["reason"], "no_held_gpu")

                # Explicit allow_idle=True (held_only=False) borrows idle GPU,
                # but NEVER allows rehold_on_release=True when was_held=False!
                req_idle = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps(
                        {
                            "lease_id": "http-allow-idle",
                            "allow_idle": True,
                            "rehold_on_release": True,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Sidecar-Token": "tok-a"},
                    method="POST",
                )
                with opener.open(req_idle, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    acq_idle = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(acq_idle["ok"])
                self.assertFalse(acq_idle["was_held"])
                self.assertFalse(acq_idle["rehold_on_release"])
                self.assertEqual(mgr.spawned_calls, [])

                rel = mgr.release_lease("http-allow-idle")
                self.assertTrue(rel["ok"])
                self.assertFalse(rel["reheld"])
                self.assertEqual(mgr.spawned_calls, [])
                self.assertEqual(rel["state"]["held_count"], 0)
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_sidecar_token_file_permissions_and_auth_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = Path(td) / "sidecar_token.txt"
            written = write_sidecar_token_file("super-secret-token", path=tok_path)
            self.assertEqual(written, tok_path)
            self.assertTrue(tok_path.exists())
            self.assertEqual(tok_path.read_text(encoding="utf-8").strip(), "super-secret-token")
            mode = stat.S_IMODE(tok_path.stat().st_mode)
            self.assertEqual(mode, 0o600)

            # Empty token unlinks stale token file
            write_sidecar_token_file("", path=tok_path)
            self.assertFalse(tok_path.exists())

            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            mgr.hold_gpu(3)
            httpd = create_sidecar_server(port=0, ui_token="super-secret-token", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                # Unauthenticated POST -> 401
                req_no_auth = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps({"lease_id": "unauth-test"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    opener.open(req_no_auth, timeout=5)
                try:
                    self.assertEqual(ctx.exception.code, 401)
                finally:
                    ctx.exception.close()

                # Authenticated with X-Sidecar-Token -> 200
                req_auth = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps({"lease_id": "auth-test", "label": "pytest"}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Sidecar-Token": "super-secret-token",
                    },
                    method="POST",
                )
                with opener.open(req_auth, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["gpu_index"], 3)
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_pid_watchdog_auto_rehold_after_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=reg,
                watchdog_interval_sec=0.05,
                drain_timeout_sec=0.1,
                drain_poll_sec=0.02,
            )
            child = subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(30)"])
            try:
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                first_pid = h["pid"]
                first_mib = h["mib"]

                acq = mgr.acquire_lease(
                    lease_id="watchdog-job",
                    owner_pid=child.pid,
                    label="dummy sleep job",
                )
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["gpu_index"], 3)
                self.assertEqual(acq["owner_pid"], child.pid)
                self.assertTrue(acq["was_held"])
                self.assertTrue(acq["rehold_on_release"])
                self.assertEqual(acq["hold_mib"], first_mib)

                # Verify persisted lease in new {"holders", "leases"} registry format
                reg_data = json.loads(reg.read_text(encoding="utf-8"))
                self.assertIn("leases", reg_data)
                self.assertIn("watchdog-job", reg_data["leases"])
                self.assertEqual(reg_data["leases"]["watchdog-job"]["owner_pid"], child.pid)

                # Hard-kill the owner process (SIGKILL) and wait for OS reap
                child.kill()
                child.wait(timeout=2.0)

                # Watchdog should detect death and automatically re-hold GPU 3 within ~0.5s
                deadline = time.monotonic() + 2.0
                reheld = False
                while time.monotonic() < deadline:
                    st = mgr.get_state(force=True)
                    if st["held_count"] == 1 and st["leased_count"] == 0:
                        reheld = True
                        break
                    time.sleep(0.03)
                self.assertTrue(reheld, "Watchdog did not auto-rehold GPU 3 after owner SIGKILL")
                g3 = next(g for g in st["visible_gpus"] if g["index"] == 3)
                self.assertTrue(g3["is_held"])
                self.assertNotEqual(g3["holder"]["pid"], first_pid)
                self.assertEqual(g3["holder"]["mib"], first_mib)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=2.0)
                mgr.stop_watchdog()

    def test_release_lease_external_sneak_in_anti_intrusion_reholds_free_vram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                inline_rehold_wait_sec=0.05,
                rehold_wait_timeout_sec=5.0,
            )
            try:
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                spawns_before = len(mgr.spawned_calls)

                acq = mgr.acquire_lease(lease_id="sneak-test", label="short job")
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["gpu_index"], 3)

                # Another tenant sneaks onto our held GPU 3 taking 16 GiB (64 GiB still free):
                # Anti-intrusion re-hold MUST immediately lock down safe free VRAM up to hold_mib!
                g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3_mock["memory_used_mib"] = 16384
                g3_mock["memory_free_mib"] = 65536
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": 77777,
                        "process_name": "other_user_train.py",
                        "used_memory_mib": 16384,
                    }
                )
                rel = mgr.release_lease("sneak-test")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["reheld"])
                self.assertEqual(len(mgr.spawned_calls), spawns_before + 1)
                self.assertEqual(rel["state"]["held_count"], 1)
                self.assertEqual(rel["state"]["leased_count"], 0)
            finally:
                mgr.stop_watchdog()

    def test_cli_run_wrapper_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=td_path / "holders.json",
            )
            h = mgr.hold_gpu(3)
            self.assertTrue(h["ok"])
            first_pid = h["pid"]

            httpd = create_sidecar_server(port=0, ui_token="cli-tok-123", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                url_file = write_sidecar_url_file(
                    f"http://127.0.0.1:{port}",
                    path=td_path / "sidecar_url.txt",
                )
                tok_file = write_sidecar_token_file(
                    "cli-tok-123",
                    path=td_path / "sidecar_token.txt",
                )
                repo_root = str(Path(__file__).resolve().parent.parent)
                env = dict(os.environ)
                env.pop("REVIEW_PANE_URL", None)
                env.pop("REVIEW_PANE_SIDECAR_TOKEN", None)
                env["REVIEW_PANE_SIDECAR_URL_FILE"] = str(url_file)
                env["REVIEW_PANE_SIDECAR_TOKEN_FILE"] = str(tok_file)
                env["PYTHONPATH"] = repo_root
                # Bogus proxy must be bypassed by _NO_PROXY_OPENER
                env["HTTP_PROXY"] = "http://127.0.0.1:9"
                env["HTTPS_PROXY"] = "http://127.0.0.1:9"

                proc = subprocess.run(
                    [
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-m",
                        "server.local_gpu",
                        "--run",
                        "--label",
                        "pytest gpu smoke",
                        "--",
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-c",
                        "import os, sys; print(os.environ.get('CUDA_DEVICE_ORDER'), os.environ.get('CUDA_VISIBLE_DEVICES')); sys.exit(0)",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(proc.stdout.strip(), "PCI_BUS_ID 3")

                # GPU 3 should have been released and automatically re-held
                st_after = mgr.get_state(force=True)
                self.assertEqual(st_after["held_count"], 1)
                self.assertEqual(st_after["leased_count"], 0)
                g3 = next(g for g in st_after["visible_gpus"] if g["index"] == 3)
                self.assertNotEqual(g3["holder"]["pid"], first_pid)
                second_pid = g3["holder"]["pid"]

                # Non-zero exit code propagation + clean re-hold
                proc_fail = subprocess.run(
                    [
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-m",
                        "server.local_gpu",
                        "--run",
                        "--",
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-c",
                        "import sys; sys.exit(42)",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                self.assertEqual(proc_fail.returncode, 42)
                st_after2 = mgr.get_state(force=True)
                self.assertEqual(st_after2["held_count"], 1)
                self.assertEqual(st_after2["leased_count"], 0)
                g3_after2 = next(g for g in st_after2["visible_gpus"] if g["index"] == 3)
                self.assertNotEqual(g3_after2["holder"]["pid"], second_pid)
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_pending_rehold_waits_for_same_uid_orphan_then_reholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            change_events: list[float] = []
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=reg,
                watchdog_interval_sec=0.04,
                drain_timeout_sec=0.08,
                drain_poll_sec=0.02,
                inline_rehold_wait_sec=0.04,
                rehold_wait_timeout_sec=5.0,
                pending_rehold_poll_sec=0.03,
                on_state_change=lambda: change_events.append(time.monotonic()),
            )
            owner = subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(30)"])
            try:
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                first_pid = h["pid"]
                first_mib = h["mib"]
                spawns_before = len(mgr.spawned_calls)

                acq = mgr.acquire_lease(
                    lease_id="orphan-repro",
                    owner_pid=owner.pid,
                    label="pytest remote_gpu",
                )
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["gpu_index"], 3)
                self.assertEqual(acq["state"]["leased_count"], 1)

                # Simulate our own orphaned pytest child (same Linux UID) holding 10GB VRAM on GPU 3
                orphan_pid = 654321
                mgr.pid_uids[orphan_pid] = os.getuid()
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": orphan_pid,
                        "process_name": "pytest",
                        "used_memory_mib": 10240,
                    }
                )
                g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3_mock["memory_used_mib"] = 10240
                g3_mock["memory_free_mib"] = g3_mock["memory_total_mib"] - 10240

                # SIGKILL owner_pid while same-UID orphan stays alive longer than drain_timeout_sec
                owner.kill()
                owner.wait(timeout=2.0)

                # Wait for watchdog to reap dead owner_pid and transition GPU 3 -> pending_rehold
                deadline = time.monotonic() + 2.0
                entered_pending = False
                st_pending: dict = {}
                while time.monotonic() < deadline:
                    st_pending = mgr.get_state(force=True)
                    if st_pending["leased_count"] == 0 and st_pending["pending_rehold_count"] == 1:
                        entered_pending = True
                        break
                    time.sleep(0.02)
                self.assertTrue(
                    entered_pending,
                    f"GPU 3 did not transition leased -> pending_rehold: {st_pending}",
                )
                self.assertEqual(st_pending["held_count"], 0)
                g3_pending = next(g for g in st_pending["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3_pending["status"], "pending_rehold")
                self.assertTrue(g3_pending["is_pending_rehold"])
                self.assertEqual(g3_pending["pending_rehold"]["reason"], "draining_same_uid")

                # Verify persisted pending_reholds in registry JSON
                reg_data = json.loads(reg.read_text(encoding="utf-8"))
                self.assertIn("pending_reholds", reg_data)
                self.assertIn("3", reg_data["pending_reholds"])

                # Stay occupied by same-UID orphan across several watchdog polls (> 4x poll interval)
                time.sleep(0.15)
                st_still_pending = mgr.get_state(force=True)
                self.assertEqual(st_still_pending["pending_rehold_count"], 1)
                self.assertEqual(st_still_pending["held_count"], 0)
                self.assertEqual(len(mgr.spawned_calls), spawns_before)

                # Now orphan exits and VRAM drains to 0 -> watchdog MUST automatically re-hold GPU 3!
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] != orphan_pid]
                g3_mock["memory_used_mib"] = 0
                g3_mock["memory_free_mib"] = g3_mock["memory_total_mib"]

                deadline = time.monotonic() + 2.0
                reheld = False
                st_reheld: dict = {}
                while time.monotonic() < deadline:
                    st_reheld = mgr.get_state(force=True)
                    if st_reheld["held_count"] == 1 and st_reheld["pending_rehold_count"] == 0:
                        reheld = True
                        break
                    time.sleep(0.02)
                self.assertTrue(
                    reheld,
                    f"GPU 3 did not automatically re-hold after same-UID orphan exited: {st_reheld}",
                )
                self.assertEqual(st_reheld["leased_count"], 0)
                g3_held = next(g for g in st_reheld["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3_held["status"], "held")
                self.assertTrue(g3_held["is_held"])
                self.assertNotEqual(g3_held["holder"]["pid"], first_pid)
                self.assertEqual(g3_held["holder"]["mib"], first_mib)
                self.assertGreaterEqual(len(change_events), 2)
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=2.0)
                mgr.stop_watchdog()

    def test_pending_rehold_fails_closed_on_other_uid_tenant(self) -> None:
        # Direct unit checks for _pid_uid and _gpu_has_other_user_apps
        self.assertEqual(_pid_uid(os.getpid()), os.getuid())
        self.assertIsNone(_pid_uid(999_999_999))
        self.assertFalse(_gpu_has_other_user_apps([{"pid": os.getpid()}], os.getuid()))
        self.assertTrue(
            _gpu_has_other_user_apps(
                [{"pid": 12345}],
                os.getuid(),
                pid_uid_fn=lambda _p: os.getuid() + 999,
            )
        )
        self.assertFalse(
            _gpu_has_other_user_apps(
                [{"pid": 12345}],
                os.getuid(),
                pid_uid_fn=lambda _p: None,
            )
        )

        with tempfile.TemporaryDirectory() as td:
            other_uid = os.getuid() + 1000
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                watchdog_interval_sec=0.04,
                drain_timeout_sec=0.08,
                drain_poll_sec=0.02,
                inline_rehold_wait_sec=0.04,
                rehold_wait_timeout_sec=5.0,
                pending_rehold_poll_sec=0.03,
            )
            try:
                # Case A: different-UID intruder takes 16 GiB (64 GiB free) during release_lease ->
                # anti-intrusion re-hold immediately locks down safe free VRAM instead of surrendering!
                h1 = mgr.hold_gpu(3)
                self.assertTrue(h1["ok"])
                acq1 = mgr.acquire_lease(lease_id="other-uid-direct")
                self.assertTrue(acq1["ok"])
                spawns_before = len(mgr.spawned_calls)

                other_pid_1 = 700001
                mgr.pid_uids[other_pid_1] = other_uid
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": other_pid_1,
                        "process_name": "tenant_train.py",
                        "used_memory_mib": 16384,
                    }
                )
                g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3_mock["memory_used_mib"] = 16384
                g3_mock["memory_free_mib"] = 65536

                rel1 = mgr.release_lease("other-uid-direct")
                self.assertTrue(rel1["ok"])
                self.assertTrue(rel1["reheld"])
                self.assertFalse(rel1["pending_rehold"])
                self.assertEqual(len(mgr.spawned_calls), spawns_before + 1)
                self.assertEqual(rel1["state"]["pending_rehold_count"], 0)
                self.assertEqual(rel1["state"]["held_count"], 1)

                # Clear GPU 3 for Case B
                mgr.release_gpu(3)
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] != other_pid_1]
                g3_mock["memory_used_mib"] = 0
                g3_mock["memory_free_mib"] = 81920

                # Case B: GPU enters pending_rehold for same-UID orphan, then another-UID intruder appears
                # with 56 GiB still free -> watchdog MUST immediately reclaim safe free VRAM!
                h2 = mgr.hold_gpu(3)
                self.assertTrue(h2["ok"])
                acq2 = mgr.acquire_lease(lease_id="other-uid-during-pending")
                self.assertTrue(acq2["ok"])
                spawns_before_b = len(mgr.spawned_calls)

                same_pid = 700002
                mgr.pid_uids[same_pid] = os.getuid()
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": same_pid,
                        "process_name": "my_pytest",
                        "used_memory_mib": 4096,
                    }
                )
                g3_mock["memory_used_mib"] = 4096
                g3_mock["memory_free_mib"] = 77824

                rel2 = mgr.release_lease("other-uid-during-pending")
                self.assertTrue(rel2["ok"])
                self.assertFalse(rel2["reheld"])
                self.assertTrue(rel2["pending_rehold"])
                self.assertEqual(rel2["state"]["pending_rehold_count"], 1)

                # Another tenant now appears on GPU 3 (24 GiB used, 56 GiB free) -> watchdog immediately reclaims!
                other_pid_2 = 700003
                mgr.pid_uids[other_pid_2] = other_uid
                mgr.mock_apps[:] = [
                    a for a in mgr.mock_apps if a["pid"] != same_pid
                ] + [
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": other_pid_2,
                        "process_name": "other_tenant_vllm",
                        "used_memory_mib": 24576,
                    }
                ]
                g3_mock["memory_used_mib"] = 24576
                g3_mock["memory_free_mib"] = 57344

                deadline = time.monotonic() + 2.0
                reclaimed = False
                st_after: dict = {}
                while time.monotonic() < deadline:
                    st_after = mgr.get_state(force=True)
                    if st_after["pending_rehold_count"] == 0 and st_after["held_count"] == 1:
                        reclaimed = True
                        break
                    time.sleep(0.02)
                self.assertTrue(reclaimed, f"pending_rehold did not reclaim on other-UID intruder with free VRAM: {st_after}")
                self.assertEqual(st_after["held_count"], 1)
                self.assertEqual(len(mgr.spawned_calls), spawns_before_b + 1)
                g3_after = next(g for g in st_after["gpus"] if g["index"] == 3)
                self.assertEqual(g3_after["status"], "held")
            finally:
                mgr.stop_watchdog()

    def test_release_gpu_cancels_pending_rehold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                watchdog_interval_sec=0.04,
                drain_timeout_sec=0.08,
                drain_poll_sec=0.02,
                inline_rehold_wait_sec=0.04,
                rehold_wait_timeout_sec=5.0,
                pending_rehold_poll_sec=0.03,
            )
            try:
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                acq = mgr.acquire_lease(lease_id="cancel-pending-test")
                self.assertTrue(acq["ok"])
                spawns_before = len(mgr.spawned_calls)

                same_pid = 700004
                mgr.pid_uids[same_pid] = os.getuid()
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": same_pid,
                        "process_name": "my_pytest",
                        "used_memory_mib": 4096,
                    }
                )
                g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3_mock["memory_used_mib"] = 4096

                rel = mgr.release_lease("cancel-pending-test")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["pending_rehold"])
                self.assertEqual(rel["state"]["pending_rehold_count"], 1)

                # User explicitly cancels pending_rehold via release_gpu(3)
                cancel_res = mgr.release_gpu(3)
                self.assertTrue(cancel_res["ok"])
                self.assertTrue(cancel_res["cancelled_pending_rehold"])
                self.assertEqual(cancel_res["state"]["pending_rehold_count"], 0)
                self.assertEqual(cancel_res["state"]["held_count"], 0)

                # Even after same-UID process exits, GPU 3 must remain idle (NOT re-held)
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] != same_pid]
                g3_mock["memory_used_mib"] = 0
                time.sleep(0.12)
                st_final = mgr.get_state(force=True)
                self.assertEqual(st_final["held_count"], 0)
                self.assertEqual(st_final["pending_rehold_count"], 0)
                self.assertEqual(len(mgr.spawned_calls), spawns_before)
                g3_final = next(g for g in st_final["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3_final["status"], "idle")
            finally:
                mgr.stop_watchdog()

    @unittest.skipUnless(os.name == "posix" and os.path.exists("/proc/self/status"), "Linux PR_SET_PDEATHSIG test")
    def test_cli_run_pdeathsig_kills_child_on_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=td_path / "holders.json",
            )
            h = mgr.hold_gpu(3)
            self.assertTrue(h["ok"])

            httpd = create_sidecar_server(port=0, ui_token="pdeath-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            wrapper = None
            child_pid: int | None = None
            try:
                url_file = write_sidecar_url_file(
                    f"http://127.0.0.1:{port}",
                    path=td_path / "sidecar_url.txt",
                )
                tok_file = write_sidecar_token_file(
                    "pdeath-tok",
                    path=td_path / "sidecar_token.txt",
                )
                pid_file = td_path / "child_pid.txt"
                repo_root = str(Path(__file__).resolve().parent.parent)
                env = dict(os.environ)
                env.pop("REVIEW_PANE_URL", None)
                env.pop("REVIEW_PANE_SIDECAR_TOKEN", None)
                env["REVIEW_PANE_SIDECAR_URL_FILE"] = str(url_file)
                env["REVIEW_PANE_SIDECAR_TOKEN_FILE"] = str(tok_file)
                env["PYTHONPATH"] = repo_root

                wrapper = subprocess.Popen(
                    [
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-m",
                        "server.local_gpu",
                        "--run",
                        "--",
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-c",
                        f"import os, pathlib, time; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)",
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                # Wait for child to start and write its PID
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not pid_file.exists():
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists(), "Child under --run did not start in time")
                child_pid = int(pid_file.read_text(encoding="utf-8").strip())

                # SIGKILL the --run wrapper! Linux PR_SET_PDEATHSIG must immediately SIGKILL the child!
                wrapper.kill()
                wrapper.wait(timeout=2.0)

                deadline = time.monotonic() + 2.0
                child_dead = False
                while time.monotonic() < deadline:
                    try:
                        os.kill(child_pid, 0)
                    except ProcessLookupError:
                        child_dead = True
                        break
                    time.sleep(0.02)
                self.assertTrue(child_dead, f"Child PID {child_pid} survived SIGKILL of --run wrapper!")
            finally:
                if wrapper is not None and wrapper.poll() is None:
                    wrapper.kill()
                    wrapper.wait(timeout=2.0)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, 9)
                    except OSError:
                        pass
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_zero_gap_sentinel_shrink_expand_and_handoff_to_child_app(self) -> None:
        class _ControllableMockGPUManager(_MockLocalGPUManager):
            def __init__(self, **kwargs) -> None:
                self.holder_commands: list[tuple[int, str]] = []
                self.holder_mib: dict[int, int] = {}
                super().__init__(**kwargs)

            def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
                pid, mib = super()._spawn_holder(gpu_index, hold_mib)
                self.holder_mib[pid] = mib
                return pid, mib

            def _is_holder_controllable(self, pid: int) -> bool:
                return pid in self.alive_pids

            def _send_holder_command(self, pid: int, command: str, *, timeout_sec: float = 5.0):
                self.holder_commands.append((pid, command))
                parts = command.strip().split()
                verb = parts[0].upper()
                mib = int(parts[1]) if len(parts) > 1 else 0
                if verb in ("SHRINK", "EXPAND", "HOLD") and pid in self.alive_pids:
                    self.holder_mib[pid] = mib
                    return True, mib, ""
                return False, 0, "dead"

            def _query_nvidia_smi(self):
                ok, gpus_out, apps_out, err = super()._query_nvidia_smi()
                if not ok:
                    return ok, gpus_out, apps_out, err
                for lease in self._leases.values():
                    spid = lease.get("handoff_sentinel_pid")
                    if isinstance(spid, int) and spid in self.alive_pids:
                        smib = self.holder_mib.get(spid, 1024)
                        for gd in gpus_out:
                            if gd["index"] == lease["gpu_index"]:
                                gd["memory_used_mib"] = max(gd["memory_used_mib"], smib)
                                apps_out.append(
                                    {
                                        "gpu_uuid": gd["uuid"],
                                        "pid": spid,
                                        "process_name": "/usr/bin/python3",
                                        "used_memory_mib": smib,
                                    }
                                )
                return ok, gpus_out, apps_out, err

        with tempfile.TemporaryDirectory() as td:
            mgr = _ControllableMockGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                watchdog_interval_sec=0.05,
                handoff_poll_sec=0.02,
            )
            try:
                # Case 1: Short job never touches CUDA -> SHRINK on acquire, EXPAND same PID on release (0-MiB gap = 0ms)
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                first_pid = h["pid"]
                first_mib = h["mib"]
                spawns_after_hold = len(mgr.spawned_calls)

                acq = mgr.acquire_lease(lease_id="short-nocuda", gpu_index=3)
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["handoff_sentinel_pid"], first_pid)
                self.assertEqual(acq["handoff_sentinel_mib"], 4096)
                self.assertNotIn(first_pid, mgr.terminated_pids)
                self.assertIn((first_pid, "SHRINK 4096"), mgr.holder_commands)

                rel = mgr.release_lease("short-nocuda")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["reheld"])
                self.assertEqual(len(mgr.spawned_calls), spawns_after_hold)
                g3 = next(g for g in rel["state"]["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3["holder"]["pid"], first_pid)
                self.assertEqual(g3["holder"]["mib"], first_mib)
                self.assertIn((first_pid, f"EXPAND {first_mib}"), mgr.holder_commands)

                # Case 2: Real CUDA job appears on GPU -> watchdog immediately retires sentinel, then release re-holds
                acq2 = mgr.acquire_lease(lease_id="real-cuda-job", gpu_index=3)
                self.assertTrue(acq2["ok"])
                self.assertEqual(acq2["handoff_sentinel_pid"], first_pid)

                job_pid = 710001
                mgr.pid_uids[job_pid] = os.getuid()
                mgr.mock_apps.append(
                    {
                        "gpu_uuid": "GPU-3333",
                        "pid": job_pid,
                        "process_name": "python3",
                        "used_memory_mib": 12000,
                    }
                )
                g3_mock = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3_mock["memory_used_mib"] = 12000

                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and first_pid in mgr.alive_pids:
                    time.sleep(0.02)
                self.assertNotIn(first_pid, mgr.alive_pids, "Watchdog did not retire sentinel after CUDA job started")
                self.assertIn(first_pid, mgr.terminated_pids)

                # Job finishes -> release_lease re-holds cleanly
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] != job_pid]
                g3_mock["memory_used_mib"] = 0
                rel2 = mgr.release_lease("real-cuda-job")
                self.assertTrue(rel2["ok"])
                self.assertTrue(rel2["reheld"])
                self.assertEqual(rel2["state"]["held_count"], 1)
            finally:
                mgr.stop_watchdog()

    def test_release_lease_transient_smi_failure_queues_pending_rehold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                watchdog_interval_sec=0.04,
                pending_rehold_poll_sec=0.02,
                rehold_wait_timeout_sec=5.0,
            )
            try:
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                acq = mgr.acquire_lease(lease_id="smi-flake-job", gpu_index=3)
                self.assertTrue(acq["ok"])

                # Simulate transient nvidia-smi timeout during release_lease
                mgr.mock_smi_ok = False
                mgr.mock_smi_err = "nvidia-smi timed out"
                rel = mgr.release_lease("smi-flake-job")
                self.assertTrue(rel["ok"])
                self.assertFalse(rel["reheld"])
                self.assertTrue(rel["pending_rehold"])
                self.assertEqual(rel["state"]["pending_rehold_count"], 1)
                self.assertEqual(rel["state"]["pending_reholds"][0]["reason"], "smi_unavailable")

                # Once query recovers, watchdog MUST automatically re-hold GPU 3!
                mgr.mock_smi_ok = True
                mgr.mock_smi_err = ""
                deadline = time.monotonic() + 2.0
                reheld = False
                while time.monotonic() < deadline:
                    st = mgr.get_state(force=True)
                    if st["held_count"] == 1 and st["pending_rehold_count"] == 0:
                        reheld = True
                        break
                    time.sleep(0.02)
                self.assertTrue(reheld, "GPU 3 was not re-held after transient smi outage recovered")
            finally:
                mgr.stop_watchdog()

    def test_claim_idle_explicit_opt_in_reholds_unheld_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                acq = mgr.acquire_lease(
                    lease_id="claim-idle-job",
                    gpu_index=3,
                    held_only=False,
                    claim_idle=True,
                )
                self.assertTrue(acq["ok"])
                self.assertFalse(acq["was_held"])
                self.assertTrue(acq["claim_idle"])
                self.assertTrue(acq["rehold_on_release"])

                rel = mgr.release_lease("claim-idle-job")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["reheld"])
                self.assertEqual(rel["state"]["held_count"], 1)
            finally:
                mgr.stop_watchdog()

    def test_nvml_query_schema_when_available(self) -> None:
        from server.local_gpu import query_nvml_raw

        ok, gpus, apps, err = query_nvml_raw()
        if not ok:
            self.assertIsInstance(err, str)
            return
        self.assertGreater(len(gpus), 0)
        for g in gpus:
            for k in (
                "index",
                "uuid",
                "name",
                "pci_bus_id",
                "numa_node",
                "memory_used_mib",
                "memory_free_mib",
                "memory_total_mib",
                "utilization_gpu",
            ):
                self.assertIn(k, g)
        for a in apps:
            for k in ("gpu_uuid", "pid", "process_name", "used_memory_mib"):
                self.assertIn(k, a)

    def test_sentinel_expand_fail_closed_on_non_sentinel_vram_and_stale_pid_kill_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                inline_rehold_wait_sec=0.04,
            )
            try:
                # 1. _terminate_holder must NEVER signal a live non-holder PID (PID reuse guard)
                # Use a real sleep subprocess (not a --hold-worker) and verify LocalGPUManager._terminate_holder skips it
                dummy = subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(10)"])
                try:
                    LocalGPUManager._terminate_holder(mgr, dummy.pid)
                    time.sleep(0.05)
                    self.assertIsNone(dummy.poll(), "Stale PID guard failed: non-holder PID was killed!")
                finally:
                    dummy.kill()
                    dummy.wait(timeout=2.0)

                # 2. Non-sentinel VRAM (e.g. 1476 MiB graphics memory on 80 GiB card) must NEVER kill
                #    our live anti-poach sentinel: instead monotonically EXPAND it to safe free VRAM!
                mgr.hold_gpu(3)
                g3 = next(g for g in mgr.mock_gpus if g["index"] == 3)
                g3["memory_used_mib"] = 2500  # 1024 sentinel + 1476 non-sentinel, 79420 free
                g3["memory_free_mib"] = 79420
                mgr._leases["non-sentinel-vram"] = {
                    "lease_id": "non-sentinel-vram",
                    "gpu_index": 3,
                    "uuid": "GPU-3333",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": 800001,
                    "handoff_sentinel_mib": 1024,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-18T00:00:00Z",
                    "started_at": "2026-12-18T00:00:00Z",
                }
                mgr._holders.pop("3", None)
                with (
                    mock.patch.object(mgr, "_is_holder_controllable", side_effect=lambda p: p == 800001),
                    mock.patch.object(mgr, "_send_holder_command", return_value=(True, 49152, "")),
                ):
                    rel = mgr.release_lease("non-sentinel-vram")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["reheld"])
                self.assertNotIn(800001, mgr.terminated_pids)
                self.assertEqual(mgr._holders["3"]["pid"], 800001)
                self.assertEqual(mgr._holders["3"]["mib"], 49152)
            finally:
                mgr.stop_watchdog()

    def test_claim_idle_respects_max_hold_cards_and_http_implies_allow_idle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                max_hold_cards=1,
            )
            httpd = create_sidecar_server(port=0, ui_token="claim-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                # HTTP claim_idle=True alone (without allow_idle) claims idle GPU 2 cleanly under cap=1
                req1 = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps({"lease_id": "claim-1", "gpu_index": 2, "claim_idle": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Sidecar-Token": "claim-tok"},
                    method="POST",
                )
                with opener.open(req1, timeout=5) as resp:
                    body1 = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body1["ok"])
                self.assertTrue(body1["claim_idle"])
                self.assertTrue(body1["rehold_on_release"])

                # 2nd claim_idle must be refused with HTTP 409 + reason="max_hold_cards"
                req2 = Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/acquire",
                    data=json.dumps({"lease_id": "claim-2", "gpu_index": 3, "claim_idle": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Sidecar-Token": "claim-tok"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    opener.open(req2, timeout=5)
                try:
                    self.assertEqual(ctx.exception.code, 409)
                    body2 = json.loads(ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
                self.assertEqual(body2["reason"], "max_hold_cards")
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    @staticmethod
    def _wait_for(predicate, timeout: float = 3.0, interval: float = 0.01) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(interval)
        return bool(predicate())

    @staticmethod
    def _set_gpu_numa(mgr: _MockLocalGPUManager, mapping: dict[int, int | None]) -> None:
        for idx, node in mapping.items():
            g = next(g for g in mgr.mock_gpus if g["index"] == idx)
            g["numa_node"] = node
            if node is not None:
                g["pci_bus_id"] = f"0000:{idx + 1:02x}:00.0"

    def test_pci_numa_discovery_parsing_caching_and_persistence(self) -> None:
        self.assertEqual(normalize_pci_bus_id("00000000:1A:00.0"), "0000:1a:00.0")
        self.assertEqual(normalize_pci_bus_id("0000:1b:00.1"), "0000:1b:00.1")
        self.assertEqual(normalize_pci_bus_id(""), "")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sysfs = td_path / "sysfs"
            (sysfs / "0000:1a:00.0").mkdir(parents=True)
            (sysfs / "0000:1b:00.0").mkdir(parents=True)
            (sysfs / "0000:1c:00.0").mkdir(parents=True)
            (sysfs / "0000:1a:00.0" / "numa_node").write_text("0\n", encoding="utf-8")
            (sysfs / "0000:1b:00.0" / "numa_node").write_text("1\n", encoding="utf-8")
            (sysfs / "0000:1c:00.0" / "numa_node").write_text("-1\n", encoding="utf-8")
            lg.clear_numa_cache()
            with mock.patch.object(lg, "PCI_SYSFS_ROOT", sysfs):
                self.assertEqual(resolve_numa_node("00000000:1a:00.0", gpu_uuid="gpu-a"), 0)
                self.assertEqual(resolve_numa_node("0000:1b:00.0", gpu_uuid="gpu-b"), 1)
                self.assertIsNone(resolve_numa_node("0000:1c:00.0", gpu_uuid="gpu-c"))
                self.assertIsNone(resolve_numa_node("0000:99:00.0", gpu_uuid="gpu-missing"))
                # Cached result is returned even if sysfs entry changes until cache is cleared
                (sysfs / "0000:1a:00.0" / "numa_node").write_text("-1\n", encoding="utf-8")
                self.assertEqual(resolve_numa_node("00000000:1a:00.0", gpu_uuid="gpu-a"), 0)
                lg.clear_numa_cache()
                self.assertIsNone(resolve_numa_node("00000000:1a:00.0", gpu_uuid="gpu-a"))
            (sysfs / "0000:1a:00.0" / "numa_node").write_text("0\n", encoding="utf-8")

            # Parsing: CSV with optional pci.bus_id column and sysfs NUMA resolution
            gpus_csv = "\n".join(
                [
                    "0, GPU-0000, NVIDIA A800-SXM4-80GB, 74235, 6917, 81920, 100",
                    "1, GPU-1111, NVIDIA A800-SXM4-80GB, 15167, 65985, 81920, 0",
                    "2, GPU-2222, NVIDIA A800-SXM4-80GB, 0, 81152, 81920, 0, 00000000:1A:00.0",
                    "3, GPU-3333, NVIDIA A800-SXM4-80GB, 0, 81152, 81920, 0, 00000000:1b:00.0",
                    "4, GPU-4444, NVIDIA A800-SXM4-80GB, 800, 80352, 81920, 0",
                    "5, GPU-5555, NVIDIA RTX 4090, 12, 24000, 81920, 0, 00000000:1c:00.0",
                ]
            )
            parsed = parse_nvidia_smi_gpus_csv(gpus_csv)
            self.assertEqual(parsed[2]["pci_bus_id"], "0000:1a:00.0")
            self.assertEqual(parsed[3]["pci_bus_id"], "0000:1b:00.0")
            self.assertEqual(parsed[5]["pci_bus_id"], "0000:1c:00.0")

            reg = td_path / "holders.json"
            lg.clear_numa_cache()
            with mock.patch.object(lg, "PCI_SYSFS_ROOT", sysfs):
                mgr = _MockLocalGPUManager(
                    gpus_csv=gpus_csv,
                    apps_csv=self.SAMPLE_APPS_CSV,
                    registry_path=reg,
                )
                try:
                    st = mgr.get_state(force=True)
                    self.assertTrue(st["ok"])
                    gpus_by_idx = {g["index"]: g for g in st["gpus"]}
                    self.assertEqual(gpus_by_idx[2]["pci_bus_id"], "0000:1a:00.0")
                    self.assertEqual(gpus_by_idx[2]["numa_node"], 0)
                    self.assertEqual(gpus_by_idx[3]["pci_bus_id"], "0000:1b:00.0")
                    self.assertEqual(gpus_by_idx[3]["numa_node"], 1)
                    self.assertIsNone(gpus_by_idx[5]["numa_node"])

                    # Hold GPU 3 (NUMA 1), then hold GPU 2 (NUMA 0) and lease GPU 2:
                    # holder and lease must both persist numa_node in JSON.
                    h3 = mgr.hold_gpu(3)
                    self.assertTrue(h3["ok"])
                    h2 = mgr.hold_gpu(2)
                    self.assertTrue(h2["ok"])
                    acq = mgr.acquire_lease(lease_id="numa-persist")
                    self.assertTrue(acq["ok"])
                    self.assertEqual(acq["gpu_index"], 2)
                    self.assertEqual(acq["numa_node"], 0)
                    self.assertEqual(acq["pci_bus_id"], "0000:1a:00.0")
                    reg_data = json.loads(reg.read_text(encoding="utf-8"))
                    self.assertEqual(reg_data["holders"]["3"]["numa_node"], 1)
                    self.assertEqual(reg_data["holders"]["3"]["pci_bus_id"], "0000:1b:00.0")
                    self.assertEqual(reg_data["leases"]["numa-persist"]["numa_node"], 0)
                    self.assertEqual(reg_data["leases"]["numa-persist"]["pci_bus_id"], "0000:1a:00.0")

                    # Reload registry in a fresh manager: persisted numa_node survives.
                    reg_reload = td_path / "holders_reload.json"
                    reg_reload.write_text(reg.read_text(encoding="utf-8"), encoding="utf-8")
                    mgr2 = _MockLocalGPUManager(
                        gpus_csv=gpus_csv,
                        apps_csv=self.SAMPLE_APPS_CSV,
                        registry_path=reg_reload,
                        initial_alive_pids={h3["pid"]},
                    )
                    try:
                        self.assertEqual(mgr2._leases["numa-persist"]["numa_node"], 0)
                        self.assertEqual(mgr2._holders["3"]["numa_node"], 1)
                    finally:
                        mgr2.stop_watchdog()
                finally:
                    mgr.stop_watchdog()
            lg.clear_numa_cache()

    def test_one_per_numa_blocks_same_numa_allows_opposite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self._set_gpu_numa(mgr, {2: 0, 3: 1, 5: 0})
                for idx in (2, 3, 5):
                    h = mgr.hold_gpu(idx)
                    self.assertTrue(h["ok"], msg=f"hold {idx}: {h}")

                acq1 = mgr.acquire_lease(lease_id="one-numa-a", label="job-a")
                self.assertTrue(acq1["ok"])
                self.assertEqual(acq1["numa_policy"], "one-per-numa")
                self.assertEqual(acq1["workload_class"], "default")
                self.assertEqual(acq1["gpu_index"], 2)
                self.assertEqual(acq1["numa_node"], 0)

                # GPU 5 is also held on NUMA 0, but must NOT be granted while NUMA 0 has an active lease.
                acq_block = mgr.acquire_lease(
                    lease_id="one-numa-blocked",
                    gpu_index=5,
                    numa_policy="one-per-numa",
                )
                self.assertFalse(acq_block["ok"])
                self.assertEqual(acq_block["reason"], "numa_busy")

                # Auto selection should take GPU 3 on the opposite NUMA 1 instead of hot-standby GPU 5.
                acq2 = mgr.acquire_lease(lease_id="one-numa-b", label="job-b")
                self.assertTrue(acq2["ok"])
                self.assertEqual(acq2["gpu_index"], 3)
                self.assertEqual(acq2["numa_node"], 1)

                # Both NUMA domains now occupied -> third one-per-numa lease must wait/fail.
                acq3 = mgr.acquire_lease(lease_id="one-numa-c")
                self.assertFalse(acq3["ok"])
                self.assertEqual(acq3["reason"], "numa_busy")
                self.assertFalse(mgr._leases.get("one-numa-c"))

                # Explicit gpu_index defaults numa_policy to "any", so GPU 5 becomes available.
                acq_any = mgr.acquire_lease(
                    lease_id="one-numa-any",
                    gpu_index=5,
                    workload_class="verify",
                )
                self.assertTrue(acq_any["ok"])
                self.assertEqual(acq_any["gpu_index"], 5)
                self.assertEqual(acq_any["numa_policy"], "any")
                self.assertEqual(acq_any["workload_class"], "verify")
                stored_lease = next(
                    l for l in acq_any["state"]["leases"] if l["lease_id"] == "one-numa-any"
                )
                self.assertEqual(stored_lease["workload_class"], "verify")
                self.assertEqual(stored_lease["numa_policy"], "any")
                g5_state = next(g for g in acq_any["state"]["visible_gpus"] if g["index"] == 5)
                self.assertEqual(g5_state["lease"]["workload_class"], "verify")
                # Invalid enum values are rejected cleanly.
                bad_wc = mgr.acquire_lease(lease_id="bad-wc", workload_class="nope")
                self.assertFalse(bad_wc["ok"])
                self.assertEqual(bad_wc["reason"], "invalid_workload_class")
                bad_pol = mgr.acquire_lease(lease_id="bad-pol", numa_policy="nope")
                self.assertFalse(bad_pol["ok"])
                self.assertEqual(bad_pol["reason"], "invalid_numa_policy")
            finally:
                mgr.stop_watchdog()

    def test_spread_policy_and_benchmark_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self._set_gpu_numa(mgr, {2: 0, 3: 0, 5: 1})
                for idx in (2, 3, 5):
                    self.assertTrue(mgr.hold_gpu(idx)["ok"])

                # spread prefers a free NUMA domain first: GPU 2 (NUMA 0)
                a1 = mgr.acquire_lease(lease_id="spread-1", numa_policy="spread")
                self.assertTrue(a1["ok"])
                self.assertEqual(a1["gpu_index"], 2)
                # second spread prefers free NUMA 1 (GPU 5) over sharing NUMA 0 (GPU 3)
                a2 = mgr.acquire_lease(lease_id="spread-2", numa_policy="spread")
                self.assertTrue(a2["ok"])
                self.assertEqual(a2["gpu_index"], 5)
                # both domains have default leases (no benchmark) -> sharing allowed on GPU 3
                a3 = mgr.acquire_lease(lease_id="spread-3", numa_policy="spread")
                self.assertTrue(a3["ok"])
                self.assertEqual(a3["gpu_index"], 3)
            finally:
                mgr.stop_watchdog()

        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self._set_gpu_numa(mgr, {2: 0, 3: 0, 5: 1})
                for idx in (2, 3, 5):
                    self.assertTrue(mgr.hold_gpu(idx)["ok"])

                bench = mgr.acquire_lease(
                    lease_id="bench-1",
                    numa_policy="spread",
                    workload_class="benchmark",
                )
                self.assertTrue(bench["ok"])
                self.assertEqual(bench["gpu_index"], 2)
                self.assertEqual(bench["workload_class"], "benchmark")
                # benchmark lease on NUMA 0 protects GPU 3 from sharing; GPU 5 on free NUMA 1 gets chosen.
                v2 = mgr.acquire_lease(
                    lease_id="verify-2",
                    numa_policy="spread",
                    workload_class="verify",
                )
                self.assertTrue(v2["ok"])
                self.assertEqual(v2["gpu_index"], 5)
                # GPU 3 is held but on NUMA 0 with benchmark -> spread blocked.
                blocked = mgr.acquire_lease(lease_id="spread-blocked", numa_policy="spread")
                self.assertFalse(blocked["ok"])
                self.assertEqual(blocked["reason"], "numa_busy")
                # Explicit gpu_index under spread also refuses benchmark-shared NUMA.
                blocked_explicit = mgr.acquire_lease(
                    lease_id="spread-blocked-explicit",
                    gpu_index=3,
                    numa_policy="spread",
                )
                self.assertFalse(blocked_explicit["ok"])
                self.assertEqual(blocked_explicit["reason"], "numa_busy")
                # any ignores NUMA occupancy and can take GPU 3 despite benchmark protection.
                any_acq = mgr.acquire_lease(
                    lease_id="spread-any",
                    gpu_index=3,
                    numa_policy="any",
                )
                self.assertTrue(any_acq["ok"])
                self.assertEqual(any_acq["gpu_index"], 3)
                self.assertEqual(mgr._leases["spread-any"]["numa_policy"], "any")
                reg_data = json.loads((Path(td) / "holders.json").read_text(encoding="utf-8"))
                self.assertEqual(reg_data["leases"]["bench-1"]["workload_class"], "benchmark")
                self.assertEqual(reg_data["leases"]["verify-2"]["workload_class"], "verify")
            finally:
                mgr.stop_watchdog()

    def test_event_driven_fifo_wait_queue_release_and_hold_wake(self) -> None:
        # Part 1: waiting acquire wakes immediately on release_lease() (which re-holds the GPU).
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                busy = mgr.acquire_lease(lease_id="busy-job", gpu_index=3)
                self.assertTrue(busy["ok"])
                results: dict[str, dict] = {}

                def _worker() -> None:
                    results["w1"] = mgr.acquire_lease(
                        lease_id="wait-lease-1",
                        owner_pid=os.getpid(),
                        label="waiter-one",
                        workload_class="verify",
                        numa_policy="one-per-numa",
                        waiter_id="waiter-1",
                        wait_sec=3.0,
                    )

                th = threading.Thread(target=_worker, daemon=True)
                th.start()
                self.assertTrue(
                    self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1),
                    "waiter was not registered",
                )
                st = mgr.get_state(force=True)
                self.assertEqual(st["waiter_count"], 1)
                w = st["waiters"][0]
                self.assertEqual(w["waiter_id"], "waiter-1")
                self.assertEqual(w["label"], "waiter-one")
                self.assertEqual(w["workload_class"], "verify")
                self.assertEqual(w["numa_policy"], "one-per-numa")
                self.assertEqual(w["owner_pid"], os.getpid())
                self.assertGreaterEqual(w["waiting_sec"], 0.0)

                t0 = time.monotonic()
                rel = mgr.release_lease("busy-job")
                self.assertTrue(rel["ok"])
                th.join(timeout=2.0)
                wake_elapsed = time.monotonic() - t0
                self.assertFalse(th.is_alive(), "waiter did not wake on release_lease")
                self.assertLess(wake_elapsed, 0.5)
                acq1 = results["w1"]
                self.assertTrue(acq1["ok"])
                self.assertEqual(acq1["lease_id"], "wait-lease-1")
                self.assertEqual(acq1["gpu_index"], 3)
                self.assertEqual(acq1["workload_class"], "verify")
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)
            finally:
                mgr.stop_watchdog()

        # Part 2: strict FIFO w1 before w2; w2 only gets lease after w1 releases.
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="fifo-lock", gpu_index=3)["ok"])
                results = {}
                errors = {}

                def _spawn_waiter(key: str, lease_id: str, waiter_id: str, label: str) -> threading.Thread:
                    def _run() -> None:
                        try:
                            results[key] = mgr.acquire_lease(
                                lease_id=lease_id,
                                label=label,
                                waiter_id=waiter_id,
                                wait_sec=5.0,
                            )
                        except Exception as exc:  # pragma: no cover
                            errors[key] = str(exc)

                    t = threading.Thread(target=_run, daemon=True)
                    t.start()
                    return t

                t1 = _spawn_waiter("first", "fifo-lease-1", "fifo-w1", "first-waiter")
                self.assertTrue(self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1))
                t2 = _spawn_waiter("second", "fifo-lease-2", "fifo-w2", "second-waiter")
                self.assertTrue(self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 2))
                st_w = mgr.get_state(force=True)
                self.assertEqual([w["waiter_id"] for w in st_w["waiters"]], ["fifo-w1", "fifo-w2"])

                mgr.release_lease("fifo-lock")
                t1.join(timeout=2.0)
                self.assertFalse(t1.is_alive())
                self.assertNotIn("first", errors)
                self.assertTrue(results["first"]["ok"])
                self.assertEqual(results["first"]["gpu_index"], 3)
                self.assertEqual(results["first"]["waiter_id"] if "waiter_id" in results["first"] else "ok", "ok")
                time.sleep(0.08)
                self.assertTrue(t2.is_alive(), "Second waiter jumped FIFO queue ahead of first waiter")
                self.assertNotIn("second", results)

                mgr.release_lease("fifo-lease-1")
                t2.join(timeout=2.0)
                self.assertFalse(t2.is_alive())
                self.assertTrue(results["second"]["ok"])
                self.assertEqual(results["second"]["lease_id"], "fifo-lease-2")
            finally:
                mgr.stop_watchdog()

        # Part 3: clicking Hold on a brand new idle card wakes a waiter immediately.
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                results = {}

                def _hold_waiter() -> None:
                    results["hold_wait"] = mgr.acquire_lease(
                        lease_id="hold-wait-lease",
                        label="hold-click-job",
                        waiter_id="hold-waiter-1",
                        wait_sec=3.0,
                    )

                th = threading.Thread(target=_hold_waiter, daemon=True)
                th.start()
                self.assertTrue(
                    self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1),
                    "waiter not queued while no held GPUs exist",
                )
                t0 = time.monotonic()
                held = mgr.hold_gpu(2)
                self.assertTrue(held["ok"])
                th.join(timeout=2.0)
                wake_elapsed = time.monotonic() - t0
                self.assertFalse(th.is_alive(), "waiter did not wake after hold_gpu()")
                self.assertLess(wake_elapsed, 0.5)
                acq = results["hold_wait"]
                self.assertTrue(acq["ok"])
                self.assertEqual(acq["gpu_index"], 2)
                self.assertEqual(acq["lease_id"], "hold-wait-lease")
                self.assertTrue(acq["was_held"])
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)
            finally:
                mgr.stop_watchdog()

        # Part 4: retry with same waiter_id preserves FIFO position via stored enqueued_at.
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="retry-lock", gpu_index=3)["ok"])
                timeout_res = mgr.acquire_lease(
                    lease_id="retry-first-attempt",
                    waiter_id="retry-w1",
                    wait_sec=0.06,
                )
                self.assertFalse(timeout_res["ok"])
                self.assertEqual(timeout_res["reason"], "timeout")
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)

                results = {}
                t2 = threading.Thread(
                    target=lambda: results.__setitem__(
                        "w2",
                        mgr.acquire_lease(
                            lease_id="retry-w2-lease",
                            waiter_id="retry-w2",
                            wait_sec=5.0,
                        ),
                    ),
                    daemon=True,
                )
                t2.start()
                self.assertTrue(self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1))
                t1 = threading.Thread(
                    target=lambda: results.__setitem__(
                        "w1",
                        mgr.acquire_lease(
                            lease_id="retry-w1-lease",
                            waiter_id="retry-w1",
                            wait_sec=5.0,
                        ),
                    ),
                    daemon=True,
                )
                t1.start()
                self.assertTrue(self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 2))
                st_w = mgr.get_state(force=True)
                self.assertEqual([w["waiter_id"] for w in st_w["waiters"]], ["retry-w1", "retry-w2"])

                mgr.release_lease("retry-lock")
                t1.join(timeout=2.0)
                self.assertFalse(t1.is_alive())
                self.assertTrue(results["w1"]["ok"])
                self.assertEqual(results["w1"]["lease_id"], "retry-w1-lease")
                time.sleep(0.05)
                self.assertTrue(t2.is_alive(), "retried waiter lost its original FIFO position")
                mgr.release_lease("retry-w1-lease")
                t2.join(timeout=2.0)
                self.assertFalse(t2.is_alive())
                self.assertEqual(results["w2"]["lease_id"], "retry-w2-lease")
            finally:
                mgr.stop_watchdog()

    def test_watchdog_dead_owner_wakes_waiter_and_http_wait_concurrency_cap(self) -> None:
        # Watchdog dead-owner reap releases/re-holds and notifies waiters.
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
                watchdog_interval_sec=0.03,
                drain_timeout_sec=0.05,
                drain_poll_sec=0.01,
            )
            child = subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(30)"])
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(
                    mgr.acquire_lease(
                        lease_id="watchdog-lock",
                        owner_pid=child.pid,
                        gpu_index=3,
                    )["ok"]
                )
                results = {}
                th = threading.Thread(
                    target=lambda: results.__setitem__(
                        "waiter",
                        mgr.acquire_lease(
                            lease_id="watchdog-waiter-lease",
                            waiter_id="watchdog-waiter",
                            wait_sec=3.0,
                        ),
                    ),
                    daemon=True,
                )
                th.start()
                self.assertTrue(self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1))
                t0 = time.monotonic()
                child.kill()
                child.wait(timeout=2.0)
                th.join(timeout=2.0)
                elapsed = time.monotonic() - t0
                self.assertFalse(th.is_alive(), "waiter did not wake after watchdog dead-owner reap")
                self.assertLess(elapsed, 1.0)
                self.assertTrue(results["waiter"]["ok"])
                self.assertEqual(results["waiter"]["gpu_index"], 3)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=2.0)
                mgr.stop_watchdog()

        # HTTP acquire long-poll waits without blocking other endpoints and caps wait_sec.
        with tempfile.TemporaryDirectory() as td:
            recorded_waits: list[float] = []

            class _RecordingGPUManager(_MockLocalGPUManager):
                def acquire_lease(self, **kwargs):
                    recorded_waits.append(float(kwargs.get("wait_sec") or 0.0))
                    return super().acquire_lease(**kwargs)

            mgr = _RecordingGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            httpd = create_sidecar_server(port=0, ui_token="wait-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="http-lock", gpu_index=3)["ok"])
                acq_result: dict[str, dict] = {}
                acq_thread = threading.Thread(
                    target=lambda: acq_result.__setitem__(
                        "res",
                        self._http_post_json(
                            opener,
                            port,
                            "/api/gpu/local/acquire",
                            {
                                "lease_id": "http-wait-lease",
                                "waiter_id": "http-waiter-1",
                                "label": "http-wait-job",
                                "workload_class": "verify",
                                "numa_policy": "one-per-numa",
                                "wait_sec": 100.0,
                            },
                            "wait-tok",
                            expect_status=200,
                            timeout=15.0,
                        ),
                    ),
                    daemon=True,
                )
                acq_thread.start()
                self.assertTrue(
                    self._wait_for(
                        lambda: self._http_get_json(
                            opener, port, "/api/gpu/local/state?refresh=1", timeout=3.0
                        ).get("waiter_count")
                        == 1
                    ),
                    "HTTP waiter was not visible in state",
                )
                # GET state and POST hold must be served while acquire long-poll is still blocked.
                t0 = time.monotonic()
                st = self._http_get_json(opener, port, "/api/gpu/local/state?refresh=1", timeout=2.0)
                self.assertEqual(st["waiter_count"], 1)
                w = st["waiters"][0]
                self.assertEqual(w["waiter_id"], "http-waiter-1")
                self.assertEqual(w["label"], "http-wait-job")
                self.assertEqual(w["workload_class"], "verify")
                self.assertEqual(w["numa_policy"], "one-per-numa")
                hold = self._http_post_json(
                    opener,
                    port,
                    "/api/gpu/local/hold",
                    {"gpu_index": 2},
                    "wait-tok",
                    expect_status=200,
                    timeout=2.0,
                )
                self.assertTrue(hold["ok"])
                elapsed_nonblocking = time.monotonic() - t0
                self.assertLess(elapsed_nonblocking, 1.0)
                acq_thread.join(timeout=3.0)
                self.assertFalse(acq_thread.is_alive(), "HTTP long-poll did not return on hold_gpu")
                res = acq_result["res"]
                self.assertTrue(res["ok"])
                self.assertEqual(res["gpu_index"], 2)
                self.assertEqual(res["lease_id"], "http-wait-lease")
                self.assertEqual(recorded_waits[-1], MAX_HTTP_ACQUIRE_WAIT_SEC)
                self.assertEqual(
                    self._http_get_json(opener, port, "/api/gpu/local/state?refresh=1", timeout=2.0)[
                        "waiter_count"
                    ],
                    0,
                )

                # Release the blocker lease so GPU 2 is the only active lease during drain checks.
                self.assertTrue(mgr.release_lease("http-lock")["ok"])
                # HTTP graceful drain keeps lease pinned/draining until force=True drops it.
                drain = self._http_post_json(
                    opener,
                    port,
                    "/api/gpu/local/release",
                    {"gpu_index": 2},
                    "wait-tok",
                    expect_status=200,
                    timeout=3.0,
                )
                self.assertTrue(drain["ok"])
                self.assertTrue(drain["draining"])
                self.assertEqual(drain["lease_id"], "http-wait-lease")
                self.assertEqual(drain["state"]["leased_count"], 1)
                self.assertTrue(drain["state"]["leases"][0]["draining"])
                force_drop = self._http_post_json(
                    opener,
                    port,
                    "/api/gpu/local/release",
                    {"gpu_index": 2, "force": True},
                    "wait-tok",
                    expect_status=200,
                    timeout=3.0,
                )
                self.assertTrue(force_drop["ok"])
                self.assertFalse(force_drop["draining"])
                self.assertEqual(force_drop["state"]["leased_count"], 0)
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_graceful_drain_release_gpu_keeps_lease_until_job_exits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=reg,
            )
            try:
                self._set_gpu_numa(mgr, {2: 0, 3: 1})
                h = mgr.hold_gpu(3)
                self.assertTrue(h["ok"])
                acq = mgr.acquire_lease(
                    lease_id="drain-job",
                    gpu_index=3,
                    workload_class="benchmark",
                )
                self.assertTrue(acq["ok"])
                # Simulate a live handoff sentinel holder that must be terminated on drain.
                sentinel_pid = 990001
                mgr.alive_pids.add(sentinel_pid)
                mgr._leases["drain-job"]["handoff_sentinel_pid"] = sentinel_pid
                mgr._leases["drain-job"]["handoff_sentinel_mib"] = 1024
                spawns_before_drain = len(mgr.spawned_calls)

                drain = mgr.release_gpu(3)
                self.assertTrue(drain["ok"])
                self.assertTrue(drain["draining"])
                self.assertEqual(drain["lease_id"], "drain-job")
                self.assertEqual(drain["gpu_index"], 3)
                lease_kept = mgr._leases["drain-job"]
                self.assertTrue(lease_kept["draining"])
                self.assertFalse(lease_kept["rehold_on_release"])
                self.assertIsNone(lease_kept["handoff_sentinel_pid"])
                self.assertIn(sentinel_pid, mgr.terminated_pids)
                self.assertEqual(drain["state"]["leased_count"], 1)
                self.assertEqual(drain["state"]["held_count"], 0)
                g3 = next(g for g in drain["state"]["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3["status"], "leased")
                self.assertTrue(g3["lease"]["draining"])
                self.assertEqual(g3["lease"]["workload_class"], "benchmark")
                self.assertFalse(g3["lease"]["rehold_on_release"])
                reg_data = json.loads(reg.read_text(encoding="utf-8"))
                self.assertTrue(reg_data["leases"]["drain-job"]["draining"])
                self.assertFalse(reg_data["leases"]["drain-job"]["rehold_on_release"])

                # Running job exits -> release_lease drops the draining lease and does NOT re-hold.
                done = mgr.release_lease("drain-job")
                self.assertTrue(done["ok"])
                self.assertFalse(done["reheld"])
                self.assertFalse(done["pending_rehold"])
                self.assertEqual(done["state"]["leased_count"], 0)
                self.assertEqual(done["state"]["held_count"], 0)
                self.assertEqual(done["state"]["pending_rehold_count"], 0)
                self.assertEqual(len(mgr.spawned_calls), spawns_before_drain)
                g3_idle = next(g for g in done["state"]["visible_gpus"] if g["index"] == 3)
                self.assertEqual(g3_idle["status"], "idle")

                # force=True retains immediate drop behavior.
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="force-job", gpu_index=3)["ok"])
                spawns_before_force = len(mgr.spawned_calls)
                forced = mgr.release_gpu(3, force=True)
                self.assertTrue(forced["ok"])
                self.assertFalse(forced["draining"])
                self.assertEqual(forced["state"]["leased_count"], 0)
                self.assertNotIn("force-job", mgr._leases)
                self.assertEqual(len(mgr.spawned_calls), spawns_before_force)
            finally:
                mgr.stop_watchdog()

    @staticmethod
    def _http_get_json(opener, port: int, path: str, timeout: float = 5.0) -> dict:
        req = Request(f"http://127.0.0.1:{port}{path}", method="GET")
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _http_post_json(
        opener,
        port: int,
        path: str,
        payload: dict,
        token: str,
        *,
        expect_status: int = 200,
        timeout: float = 5.0,
    ) -> dict:
        req = Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Sidecar-Token": token},
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != expect_status:
                    raise AssertionError(f"Expected HTTP {expect_status}, got {resp.status}")
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                if exc.code != expect_status:
                    raise AssertionError(f"Expected HTTP {expect_status}, got {exc.code}")
                return json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def test_cli_run_wait_numa_bind_env_cmd_construction(self) -> None:
        # Unit construction checks for env + numactl wrapping.
        with mock.patch.dict(os.environ, {"LOCAL_GPU_NUMA_NODE": "9"}, clear=False):
            env, launch_cmd = _build_run_child_launch(
                ["/usr/bin/python3", "-c", "pass"],
                gpu_index=3,
                lease_id="lease-abc",
                workload_class="benchmark",
                numa_node=1,
                numa_bind=None,
                numactl_bin="/usr/bin/numactl",
            )
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(env["LOCAL_GPU_INDEX"], "3")
            self.assertEqual(env["LOCAL_GPU_LEASE_ID"], "lease-abc")
            self.assertEqual(env["LOCAL_GPU_WORKLOAD_CLASS"], "benchmark")
            self.assertEqual(env["LOCAL_GPU_NUMA_NODE"], "1")
            self.assertEqual(
                launch_cmd,
                [
                    "/usr/bin/numactl",
                    "--cpunodebind=1",
                    "--membind=1",
                    "--",
                    "/usr/bin/python3",
                    "-c",
                    "pass",
                ],
            )

            env_off, cmd_off = _build_run_child_launch(
                ["cmd"],
                gpu_index=2,
                lease_id="lease-off",
                workload_class="verify",
                numa_node=0,
                numa_bind=False,
                numactl_bin="/usr/bin/numactl",
            )
            self.assertEqual(cmd_off, ["cmd"])
            self.assertEqual(env_off["LOCAL_GPU_NUMA_NODE"], "0")

            env_unknown, cmd_unknown = _build_run_child_launch(
                ["cmd"],
                gpu_index=2,
                lease_id="lease-unknown",
                workload_class="default",
                numa_node=None,
                numa_bind=None,
                numactl_bin="/usr/bin/numactl",
            )
            self.assertEqual(cmd_unknown, ["cmd"])
            self.assertNotIn("LOCAL_GPU_NUMA_NODE", env_unknown)

            env_no_bin, cmd_no_bin = _build_run_child_launch(
                ["cmd"],
                gpu_index=2,
                lease_id="lease-nobin",
                workload_class="default",
                numa_node=0,
                numa_bind=None,
                numactl_bin="",
            )
            self.assertEqual(cmd_no_bin, ["cmd"])
            self.assertEqual(env_no_bin["LOCAL_GPU_NUMA_NODE"], "0")

        # End-to-end CLI: --run --wait queues, wakes on release, and wraps with numactl --cpunodebind/--membind.
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mgr = _MockLocalGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=td_path / "holders.json",
            )
            self._set_gpu_numa(mgr, {3: 0})
            self.assertTrue(mgr.hold_gpu(3)["ok"])
            self.assertTrue(mgr.acquire_lease(lease_id="cli-blocker", gpu_index=3)["ok"])

            httpd = create_sidecar_server(port=0, ui_token="cli-wait-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            proc = None
            try:
                url_file = write_sidecar_url_file(
                    f"http://127.0.0.1:{port}",
                    path=td_path / "sidecar_url.txt",
                )
                tok_file = write_sidecar_token_file(
                    "cli-wait-tok",
                    path=td_path / "sidecar_token.txt",
                )
                fake_bin = td_path / "bin"
                fake_bin.mkdir()
                numactl_record = td_path / "numactl_record.txt"
                fake_numactl = fake_bin / "numactl"
                fake_numactl.write_text(
                    "#!/bin/sh\n"
                    'printf "%s\\n" "$@" > "$NUMACTL_RECORD"\n'
                    'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\n'
                    'if [ "$#" -gt 0 ]; then shift; fi\n'
                    'exec "$@"\n',
                    encoding="utf-8",
                )
                fake_numactl.chmod(0o755)

                repo_root = str(Path(__file__).resolve().parent.parent)
                env = dict(os.environ)
                env.pop("REVIEW_PANE_URL", None)
                env.pop("REVIEW_PANE_SIDECAR_TOKEN", None)
                env.pop("LOCAL_GPU_NUMA_NODE", None)
                env["REVIEW_PANE_SIDECAR_URL_FILE"] = str(url_file)
                env["REVIEW_PANE_SIDECAR_TOKEN_FILE"] = str(tok_file)
                env["PYTHONPATH"] = repo_root
                env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
                env["NUMACTL_RECORD"] = str(numactl_record)

                proc = subprocess.Popen(
                    [
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-m",
                        "server.local_gpu",
                        "--run",
                        "--wait",
                        "--wait-timeout",
                        "10",
                        "--workload-class",
                        "benchmark",
                        "--label",
                        "cli-wait-job",
                        "--",
                        "/usr/bin/python3",
                        "-S",
                        "-B",
                        "-c",
                        "import os; print(os.environ.get('CUDA_DEVICE_ORDER'), os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('LOCAL_GPU_INDEX'), os.environ.get('LOCAL_GPU_NUMA_NODE'), os.environ.get('LOCAL_GPU_WORKLOAD_CLASS'), bool(os.environ.get('LOCAL_GPU_LEASE_ID')))",
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self.assertTrue(
                    self._wait_for(
                        lambda: any(
                            w["label"] == "cli-wait-job"
                            for w in mgr.get_state(force=True)["waiters"]
                        ),
                        timeout=4.0,
                    ),
                    "CLI --run --wait did not enqueue a waiter",
                )
                st_wait = mgr.get_state(force=True)
                self.assertEqual(st_wait["waiter_count"], 1)
                cli_waiter = st_wait["waiters"][0]
                self.assertEqual(cli_waiter["label"], "cli-wait-job")
                self.assertEqual(cli_waiter["workload_class"], "benchmark")
                self.assertEqual(cli_waiter["owner_pid"], proc.pid)
                self.assertEqual(cli_waiter["numa_policy"], "one-per-numa")

                mgr.release_lease("cli-blocker")
                out, err = proc.communicate(timeout=10.0)
                self.assertEqual(proc.returncode, 0, msg=err)
                self.assertEqual(
                    out.strip(),
                    "PCI_BUS_ID 3 3 0 benchmark True",
                )
                record_lines = numactl_record.read_text(encoding="utf-8").splitlines()
                self.assertIn("--cpunodebind=0", record_lines)
                self.assertIn("--membind=0", record_lines)
                self.assertIn("--", record_lines)
                st_after = mgr.get_state(force=True)
                self.assertEqual(st_after["leased_count"], 0)
                self.assertEqual(st_after["waiter_count"], 0)
                self.assertEqual(st_after["held_count"], 1)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    @staticmethod
    def _run_cli_args(**overrides) -> argparse.Namespace:
        defaults = {
            "run": True,
            "hold_worker": False,
            "control_stdin": False,
            "standby": False,
            "gpu": None,
            "mib": 49152,
            "ready_file": None,
            "label": "review-job",
            "lease_id": None,
            "allow_idle": False,
            "claim_idle": False,
            "no_rehold": False,
            "numa_policy": None,
            "workload_class": "default",
            "numa_bind": None,
            "wait": False,
            "wait_timeout": 0.0,
            "url": None,
            "token": None,
            "command": [],
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_release_lease_does_not_wake_before_rehold_completes(self) -> None:
        class _TrackingNotifyGPUManager(_MockLocalGPUManager):
            def __init__(self, **kwargs) -> None:
                self.notify_states: list[dict] = []
                super().__init__(**kwargs)

            def _notify_availability_locked(self) -> None:
                with self._lock:
                    self.notify_states.append(
                        {
                            "held3": "3" in self._holders,
                            "lease_ids": list(self._leases.keys()),
                            "pending": list(self._pending_reholds.keys()),
                        }
                    )
                super()._notify_availability_locked()

        with tempfile.TemporaryDirectory() as td:
            mgr = _TrackingNotifyGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                apps_csv=self.SAMPLE_APPS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self.assertTrue(mgr.hold_gpu(3)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="race-lock", gpu_index=3)["ok"])
                results: dict[str, dict] = {}
                waiter = threading.Thread(
                    target=lambda: results.__setitem__(
                        "waiter",
                        mgr.acquire_lease(
                            lease_id="race-waiter-lease",
                            waiter_id="race-waiter",
                            gpu_index=3,
                            held_only=False,
                            numa_policy="one-per-numa",
                            wait_sec=3.0,
                            workload_class="verify",
                        ),
                    ),
                    daemon=True,
                )
                waiter.start()
                self.assertTrue(
                    self._wait_for(lambda: mgr.get_state(force=True)["waiter_count"] == 1),
                    "race waiter did not register",
                )
                # Clear setup notifications so only release_lease notifications remain.
                mgr.notify_states.clear()

                rel = mgr.release_lease("race-lock")
                self.assertTrue(rel["ok"])
                self.assertTrue(rel["reheld"])
                waiter.join(timeout=2.0)
                self.assertFalse(waiter.is_alive(), "race waiter did not wake after release_lease")
                self.assertGreaterEqual(len(mgr.notify_states), 1)
                first_notify = mgr.notify_states[0]
                self.assertTrue(
                    first_notify["held3"],
                    "release_lease woke waiters before the self-held GPU was re-held",
                )
                self.assertNotIn("race-lock", first_notify["lease_ids"])
                self.assertEqual(first_notify["pending"], [])

                waiter_res = results["waiter"]
                self.assertTrue(waiter_res["ok"])
                self.assertEqual(waiter_res["gpu_index"], 3)
                self.assertTrue(
                    waiter_res["was_held"],
                    "waiter stole released GPU as unheld idle instead of claiming re-held placeholder",
                )
                self.assertTrue(waiter_res["rehold_on_release"])
                # Releasing the waiter's lease must still restore the self-held placeholder.
                after_waiter = mgr.release_lease("race-waiter-lease")
                self.assertTrue(after_waiter["reheld"])
                self.assertEqual(after_waiter["state"]["held_count"], 1)
            finally:
                mgr.stop_watchdog()

    def test_dead_holder_prune_notifies_waiters(self) -> None:
        class _TrackingNotifyGPUManager(_MockLocalGPUManager):
            def __init__(self, **kwargs) -> None:
                self.notify_count = 0
                super().__init__(**kwargs)

            def _notify_availability_locked(self) -> None:
                self.notify_count += 1
                super()._notify_availability_locked()

        with tempfile.TemporaryDirectory() as td:
            mgr = _TrackingNotifyGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                mgr._holders["2"] = {
                    "gpu_index": 2,
                    "pid": 777777,
                    "uuid": "GPU-2222",
                    "pci_bus_id": "",
                    "numa_node": None,
                    "mib": 1024,
                    "started_at": "2026-12-21T00:00:00Z",
                }
                self.assertNotIn(777777, mgr.alive_pids)
                gen_before = mgr._availability_gen
                notify_before = mgr.notify_count
                woke = threading.Event()
                start_gen = mgr._availability_gen

                def _cond_waiter() -> None:
                    with mgr._cond:
                        while mgr._availability_gen == start_gen:
                            mgr._cond.wait(timeout=2.0)
                    woke.set()

                t = threading.Thread(target=_cond_waiter, daemon=True)
                t.start()
                time.sleep(0.02)
                with mgr._lock:
                    changed = mgr._prune_dead_holders_locked()
                self.assertTrue(changed)
                self.assertNotIn("2", mgr._holders)
                self.assertGreater(mgr.notify_count, notify_before)
                self.assertGreater(mgr._availability_gen, gen_before)
                self.assertTrue(woke.wait(timeout=0.5), "dead-holder prune missed Condition wakeup")
            finally:
                mgr.stop_watchdog()

    def test_pending_rehold_terminal_transitions_notify_waiters(self) -> None:
        class _TrackingNotifyGPUManager(_MockLocalGPUManager):
            def __init__(self, **kwargs) -> None:
                self.notify_count = 0
                super().__init__(**kwargs)

            def _notify_availability_locked(self) -> None:
                self.notify_count += 1
                super()._notify_availability_locked()

        def _pending_entry(idx: int, uuid: str, *, deadline: float | None = None) -> dict:
            now_epoch = time.time()
            now_mono = time.monotonic()
            deadline_mono = (now_mono + 10.0) if deadline is None else deadline
            return {
                "gpu_index": idx,
                "uuid": uuid,
                "hold_mib": 1024,
                "lease_id": "",
                "label": "",
                "created_at": "2026-12-21T00:00:00Z",
                "deadline_at": "2026-12-21T00:01:00Z",
                "deadline_epoch": now_epoch + max(0.0, deadline_mono - now_mono),
                "deadline_monotonic": deadline_mono,
                "reason": "draining_same_uid",
            }

        with tempfile.TemporaryDirectory() as td:
            mgr = _TrackingNotifyGPUManager(
                gpus_csv=self.SAMPLE_GPUS_CSV,
                registry_path=Path(td) / "holders.json",
            )
            try:
                gpu2 = next(g for g in mgr.mock_gpus if g["index"] == 2)

                # Case 1: intruder present with free VRAM -> immediately reclaims + notifies waiters.
                mgr._pending_reholds["2"] = _pending_entry(2, "GPU-2222")
                other_pid = 888001
                mgr.pid_uids[other_pid] = os.getuid() + 1000
                raw_gpu2 = dict(gpu2)
                raw_gpu2["memory_used_mib"] = 4096
                raw_gpu2["memory_free_mib"] = 77824
                raw_apps = [
                    {
                        "gpu_uuid": "GPU-2222",
                        "pid": other_pid,
                        "process_name": "other",
                        "used_memory_mib": 4096,
                    }
                ]
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked(
                        "2", True, [raw_gpu2], raw_apps, ""
                    )
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertIn("2", mgr._holders)
                self.assertGreater(mgr.notify_count, before)
                mgr._holders.pop("2", None)

                # Case 1b: intruder fills 100% VRAM past deadline -> times out cleanly + notifies waiters.
                mgr._pending_reholds["2"] = _pending_entry(
                    2, "GPU-2222", deadline=time.monotonic() - 1.0
                )
                full_gpu2 = dict(gpu2)
                full_gpu2["memory_used_mib"] = 81920
                full_gpu2["memory_free_mib"] = 0
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked(
                        "2", True, [full_gpu2], raw_apps, ""
                    )
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertNotIn("2", mgr._holders)
                self.assertGreater(mgr.notify_count, before)

                # Case 2: GPU not found abort.
                mgr._pending_reholds["2"] = _pending_entry(2, "GPU-2222")
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked("2", True, [], [], "")
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertGreater(mgr.notify_count, before)

                # Case 3: SMI unavailable deadline timeout abort.
                mgr._pending_reholds["2"] = _pending_entry(
                    2, "GPU-2222", deadline=time.monotonic() - 1.0
                )
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked(
                        "2", False, [], [], "smi unavailable"
                    )
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertGreater(mgr.notify_count, before)

                # Case 4: clean GPU but max-hold limit blocks re-hold -> notify.
                mgr.max_hold_cards = 1
                mgr._leases["other-lease"] = {
                    "lease_id": "other-lease",
                    "gpu_index": 5,
                    "uuid": "GPU-5555",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 1024,
                    "rehold_on_release": False,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-21T00:00:00Z",
                    "deadline": "",
                }
                mgr._pending_reholds["2"] = _pending_entry(2, "GPU-2222")
                clean_gpu2 = dict(gpu2)
                clean_gpu2["memory_used_mib"] = 0
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked(
                        "2", True, [clean_gpu2], [], ""
                    )
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertNotIn("2", mgr._holders)
                self.assertGreater(mgr.notify_count, before)

                # Case 5: already manually held / re-leased -> drop pending + notify.
                mgr._leases.clear()
                mgr.max_hold_cards = None
                mgr._pending_reholds["2"] = _pending_entry(2, "GPU-2222")
                mgr._holders["2"] = {
                    "gpu_index": 2,
                    "pid": mgr.alive_pids and next(iter(mgr.alive_pids)) or 123456,
                    "uuid": "GPU-2222",
                    "pci_bus_id": "",
                    "numa_node": None,
                    "mib": 1024,
                    "started_at": "2026-12-21T00:00:00Z",
                }
                before = mgr.notify_count
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked(
                        "2", True, [clean_gpu2], [], ""
                    )
                self.assertTrue(done)
                self.assertNotIn("2", mgr._pending_reholds)
                self.assertGreater(mgr.notify_count, before)
            finally:
                mgr.stop_watchdog()

    def test_cli_run_signal_after_acquire_releases_lease_without_escape(self) -> None:
        args = self._run_cli_args()
        post_calls: list[tuple[str, str, str]] = []

        def fake_post(url, path, payload, *, token="", timeout=15.0):
            post_calls.append((url, path, payload.get("lease_id"), token))
            if path.endswith("/api/gpu/local/acquire"):
                return 200, {
                    "ok": True,
                    "gpu_index": 3,
                    "lease_id": "sig-acquired-lease",
                    "workload_class": "default",
                    "numa_node": None,
                    "state": {},
                }
            if path.endswith("/api/gpu/local/release_lease"):
                return 200, {"ok": True}
            return 200, {"ok": True}

        def fake_build(*_args, **_kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.005)
            return ({"CUDA_VISIBLE_DEVICES": "3"}, ["/usr/bin/python3", "-c", "pass"])

        with mock.patch.object(lg, "_resolve_sidecar_url", return_value="http://fake-sidecar"),              mock.patch.object(lg, "_resolve_sidecar_token", return_value="tok"),              mock.patch.object(lg, "_sidecar_post_json", side_effect=fake_post),              mock.patch.object(lg, "_build_run_child_launch", side_effect=fake_build),              mock.patch.object(lg.subprocess, "Popen") as popen_mock:
            rc = lg._run_with_lease(args, ["echo", "hi"])
        self.assertEqual(rc, 130)
        self.assertFalse(popen_mock.called, "child should not launch after pre-Popen signal")
        release_calls = [c for c in post_calls if c[1].endswith("/api/gpu/local/release_lease")]
        self.assertEqual(len(release_calls), 1)
        self.assertEqual(release_calls[0][2], "sig-acquired-lease")
        self.assertEqual(release_calls[0][0], "http://fake-sidecar")

    def test_cli_run_forwarded_signal_exit_code_is_128_plus_signal(self) -> None:
        args = self._run_cli_args()
        post_calls: list[str] = []

        def fake_post(url, path, payload, *, token="", timeout=15.0):
            post_calls.append(path)
            if path.endswith("/api/gpu/local/acquire"):
                return 200, {
                    "ok": True,
                    "gpu_index": 3,
                    "lease_id": "sig-child-lease",
                    "workload_class": "default",
                    "numa_node": None,
                    "state": {},
                }
            if path.endswith("/api/gpu/local/release_lease"):
                return 200, {"ok": True}
            return 200, {"ok": True}

        class _SignalChild:
            def __init__(self) -> None:
                self.pid = 999999
                self.returncode: int | None = None
                self.signaled = False

            def poll(self) -> int | None:
                return self.returncode

            def wait(self, timeout: float | None = None) -> int:
                if not self.signaled:
                    self.signaled = True
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(0.005)
                    self.returncode = -15
                    return -15
                return -15 if self.returncode is None else self.returncode

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

        with mock.patch.object(lg, "_resolve_sidecar_url", return_value="http://fake-sidecar"),              mock.patch.object(lg, "_resolve_sidecar_token", return_value="tok"),              mock.patch.object(lg, "_sidecar_post_json", side_effect=fake_post),              mock.patch.object(lg.subprocess, "Popen", side_effect=lambda *_a, **_kw: _SignalChild()),              mock.patch.object(lg.os, "killpg", side_effect=OSError("no such process group")):
            rc = lg._run_with_lease(args, ["sleep", "30"])
        self.assertEqual(rc, 128 + signal.SIGINT)
        self.assertEqual(post_calls.count("/api/gpu/local/release_lease"), 1)

    def test_cli_run_release_checks_http_status_and_retries_with_fresh_credentials(self) -> None:
        class _QuickChild:
            def __init__(self) -> None:
                self.pid = 424242
                self.returncode = 0

            def poll(self) -> int:
                return self.returncode

            def wait(self, timeout: float | None = None) -> int:
                return self.returncode

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

        def _run_release_case(
            release_responses: list[tuple[int, dict] | Exception],
            *,
            url_responses: list[str] | None = None,
            token_responses: list[str] | None = None,
        ) -> tuple[int, list[tuple[str, str, str]], str]:
            args = self._run_cli_args()
            calls: list[tuple[str, str, str]] = []
            release_idx = 0

            def fake_post(url, path, payload, *, token="", timeout=15.0):
                nonlocal release_idx
                calls.append((url, path, token))
                if path.endswith("/api/gpu/local/acquire"):
                    return 200, {
                        "ok": True,
                        "gpu_index": 3,
                        "lease_id": "rel-lease",
                        "workload_class": "default",
                        "numa_node": None,
                        "state": {},
                    }
                if path.endswith("/api/gpu/local/release_lease"):
                    resp = release_responses[min(release_idx, len(release_responses) - 1)]
                    release_idx += 1
                    if isinstance(resp, Exception):
                        raise resp
                    return resp
                return 200, {"ok": True}

            url_side = list(url_responses or ["http://old-sidecar"])
            tok_side = list(token_responses or ["tok-old"])
            url_calls = 0
            tok_calls = 0

            def fake_resolve_url(_override=None):
                nonlocal url_calls
                val = url_side[min(url_calls, len(url_side) - 1)]
                url_calls += 1
                return val

            def fake_resolve_token(_override=None):
                nonlocal tok_calls
                val = tok_side[min(tok_calls, len(tok_side) - 1)]
                tok_calls += 1
                return val

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf),                  mock.patch.object(lg, "_resolve_sidecar_url", side_effect=fake_resolve_url),                  mock.patch.object(lg, "_resolve_sidecar_token", side_effect=fake_resolve_token),                  mock.patch.object(lg, "_sidecar_post_json", side_effect=fake_post),                  mock.patch.object(lg.subprocess, "Popen", side_effect=lambda *_a, **_kw: _QuickChild()):
                rc = lg._run_with_lease(args, ["/usr/bin/python3", "-c", "pass"])
            return rc, calls, stderr_buf.getvalue()

        # Case A: HTTP 401 on rotated token -> fresh re-resolve retry succeeds.
        rc, calls, stderr = _run_release_case(
            [(401, {"ok": False, "error": "unauthorized"}), (200, {"ok": True})],
            url_responses=["http://old-sidecar", "http://fresh-sidecar"],
            token_responses=["tok-old", "tok-fresh"],
        )
        self.assertEqual(rc, 0)
        releases = [c for c in calls if c[1].endswith("/api/gpu/local/release_lease")]
        self.assertEqual(len(releases), 2)
        self.assertEqual(releases[0], ("http://old-sidecar", "/api/gpu/local/release_lease", "tok-old"))
        self.assertEqual(
            releases[1], ("http://fresh-sidecar", "/api/gpu/local/release_lease", "tok-fresh")
        )
        self.assertNotIn("warning: failed to release lease", stderr)

        # Case B: HTTP 500 then retry also fails -> retry once + warning, child status preserved.
        rc, calls, stderr = _run_release_case(
            [
                (500, {"ok": False, "error": "internal server error"}),
                (503, {"ok": False, "error": "restarting"}),
            ],
            url_responses=["http://old-sidecar", "http://fresh-sidecar"],
            token_responses=["tok-old", "tok-fresh"],
        )
        self.assertEqual(rc, 0)
        releases = [c for c in calls if c[1].endswith("/api/gpu/local/release_lease")]
        self.assertEqual(len(releases), 2)
        self.assertEqual(releases[1][0], "http://fresh-sidecar")
        self.assertEqual(releases[1][2], "tok-fresh")
        self.assertIn("warning: failed to release lease rel-lease", stderr)

        # Case C: transport exception then fresh retry succeeds.
        rc, calls, stderr = _run_release_case(
            [RuntimeError("connection refused"), (200, {"ok": True})],
            url_responses=["http://old-sidecar", "http://fresh-sidecar"],
            token_responses=["tok-old", "tok-fresh"],
        )
        self.assertEqual(rc, 0)
        releases = [c for c in calls if c[1].endswith("/api/gpu/local/release_lease")]
        self.assertEqual(len(releases), 2)
        self.assertEqual(releases[1][0], "http://fresh-sidecar")
        self.assertEqual(releases[1][2], "tok-fresh")
        self.assertNotIn("warning: failed to release lease", stderr)

        # Case D: HTTP 200 with ok=False is never treated as silent success.
        rc, calls, stderr = _run_release_case(
            [(200, {"ok": False, "error": "Lease not found"})],
        )
        self.assertEqual(rc, 0)
        releases = [c for c in calls if c[1].endswith("/api/gpu/local/release_lease")]
        self.assertEqual(len(releases), 1)
        self.assertIn("warning: failed to release lease rel-lease", stderr)
        self.assertIn("Lease not found", stderr)

    def test_real_hold_worker_control_stdin_zero_gap_shrink_expand_and_standby_eof(self) -> None:
        """Exercise real _run_hold_worker subprocess with fake cudart verifying monotonic zero-gap SHRINK/EXPAND & standby EOF."""
        repo_root = str(Path(__file__).resolve().parent.parent)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ready1 = td_path / "r1.ready"
            trace1 = td_path / "trace1.json"
            driver_code = """
import ctypes, json, pathlib, sys
import server.local_gpu as lg

trace_path = pathlib.Path(sys.argv[1])
ready_path = sys.argv[2]
standby = sys.argv[3] == "1"
total = 24000 * 1024 * 1024
held = {}
next_ptr = 1000
history = []

class FakeFn:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None
    def __call__(self, *a):
        return self._fn(*a)

class FakeCudart:
    def __init__(self):
        self.cudaSetDevice = FakeFn(lambda d: 0)
        self.cudaMemGetInfo = FakeFn(self._meminfo)
        self.cudaMalloc = FakeFn(self._malloc)
        self.cudaFree = FakeFn(self._free)
    def _meminfo(self, free_p, total_p):
        used = sum(held.values())
        free_p._obj.value = max(0, total - used)
        total_p._obj.value = total
        return 0
    def _malloc(self, ptr_p, sz):
        global next_ptr
        n = int(sz.value)
        if sum(held.values()) + n > total:
            return 2
        next_ptr += 1
        held[next_ptr] = n
        ptr_p._obj.value = next_ptr
        history.append(("malloc", n // (1024 * 1024), sum(held.values()) // (1024 * 1024)))
        return 0
    def _free(self, ptr):
        p = int(ptr.value or 0)
        sz = held.pop(p, 0)
        history.append(("free", sz // (1024 * 1024), sum(held.values()) // (1024 * 1024)))
        return 0

lg._load_cudart = lambda: FakeCudart()
rc = lg._run_hold_worker(0, 10000, ready_path, control_stdin=True, standby=standby)
trace_path.write_text(json.dumps({"rc": rc, "history": history}), encoding="utf-8")
sys.exit(rc)
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = repo_root

            # 1. Active worker: READY -> SHRINK 1024 -> EXPAND 10000 -> QUIT (VRAM must NEVER drop to 0 until QUIT!)
            p1 = subprocess.Popen(
                ["/usr/bin/python3", "-S", "-B", "-c", driver_code, str(trace1), str(ready1), "0"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not ready1.exists() and p1.poll() is None:
                    time.sleep(0.02)
                if not ready1.exists():
                    err_txt = p1.stderr.read().decode("utf-8", errors="replace") if p1.stderr else ""
                    self.fail(f"worker did not write ready file (rc={p1.poll()}): {err_txt}")
                self.assertTrue(ready1.read_text(encoding="utf-8").startswith("READY "))
                assert p1.stdin is not None and p1.stdout is not None

                p1.stdin.write(b"SHRINK 1024\n")
                p1.stdin.flush()
                self.assertEqual(p1.stdout.readline().decode().strip(), "OK 1024")

                p1.stdin.write(b"EXPAND 10000\n")
                p1.stdin.flush()
                self.assertEqual(p1.stdout.readline().decode().strip(), "OK 10000")

                p1.stdin.write(b"QUIT\n")
                p1.stdin.flush()
                self.assertEqual(p1.stdout.readline().decode().strip(), "OK 0")
                self.assertEqual(p1.wait(timeout=5.0), 0)
            finally:
                if p1.poll() is None:
                    p1.kill()
                    p1.wait(timeout=2.0)

            t1 = json.loads(trace1.read_text(encoding="utf-8"))
            # Before final QUIT free, active VRAM must NEVER drop below 1024 MiB!
            active_totals = [row[2] for row in t1["history"][:-2]]
            self.assertTrue(active_totals and all(tot >= 1024 for tot in active_totals), f"VRAM dropped below sentinel: {t1['history']}")

            # 2. Standby worker: starts at 0 VRAM, exits cleanly on stdin EOF without leaking
            ready2 = td_path / "r2.ready"
            trace2 = td_path / "trace2.json"
            p2 = subprocess.Popen(
                ["/usr/bin/python3", "-S", "-B", "-c", driver_code, str(trace2), str(ready2), "1"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not ready2.exists():
                    time.sleep(0.02)
                self.assertTrue(ready2.read_text(encoding="utf-8").strip().endswith(" 0"))
                assert p2.stdin is not None
                p2.stdin.close()
                self.assertEqual(p2.wait(timeout=5.0), 0)
            finally:
                if p2.poll() is None:
                    p2.kill()
                    p2.wait(timeout=2.0)
            t2 = json.loads(trace2.read_text(encoding="utf-8"))
            self.assertEqual(t2["history"], [])

    def test_release_gpu_and_lease_kill_owned_process_tree_and_respects_uid_isolation(self) -> None:
        import signal
        import sys
        import urllib.request
        from server.local_gpu import LocalGPUManager, _pid_is_alive_non_zombie
        from server.sidecar_http import create_sidecar_server

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Real parent + child subprocess tree killed by release_gpu(kill_processes=True)
            child_pid_file = td_path / "child.pid"
            parent = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import pathlib, subprocess, sys, time\n"
                        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid))\n"
                        "time.sleep(60)\n"
                    ),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            child_pid = 0
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not child_pid_file.is_file():
                    time.sleep(0.02)
                child_pid = int(child_pid_file.read_text().strip())
                self.assertTrue(_pid_is_alive_non_zombie(parent.pid))
                self.assertTrue(_pid_is_alive_non_zombie(child_pid))

                def _smi_for_gpu6():
                    apps = []
                    if _pid_is_alive_non_zombie(child_pid):
                        apps.append({"gpu_uuid": "GPU-6", "pid": child_pid, "used_memory_mib": 12000})
                    mem_used = 12000 if apps else 0
                    return (
                        True,
                        [
                            {
                                "index": 6,
                                "uuid": "GPU-6",
                                "name": "NVIDIA RTX 4090",
                                "memory_used_mib": mem_used,
                                "memory_free_mib": 24564 - mem_used,
                                "memory_total_mib": 24564,
                                "utilization_gpu": 90 if apps else 0,
                                "pci_bus_id": "0000:8b:00.0",
                                "numa_node": 1,
                            }
                        ],
                        apps,
                        "",
                    )

                mgr = LocalGPUManager(
                    registry_path=td_path / "reg1.json",
                    enable_watchdog=False,
                )
                mgr._get_raw_smi = lambda force=False: _smi_for_gpu6()  # type: ignore[method-assign]
                mgr._leases["lease-gpu6"] = {
                    "lease_id": "lease-gpu6",
                    "gpu_index": 6,
                    "uuid": "GPU-6",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 10000,
                    "rehold_on_release": True,
                    "owner_pid": parent.pid,
                    "label": "test-job-gpu6",
                    "worktree": "",
                    "acquired_at": "2026-12-23T08:00:00Z",
                    "started_at": "2026-12-23T08:00:00Z",
                }

                # Default kill_processes=False enters graceful draining without killing parent/child
                drain = mgr.release_gpu(6, force=False, kill_processes=False)
                self.assertTrue(drain["ok"], drain)
                self.assertTrue(drain["draining"])
                self.assertEqual(drain["killed_pids"], [])
                self.assertTrue(_pid_is_alive_non_zombie(parent.pid))
                self.assertTrue(_pid_is_alive_non_zombie(child_pid))

                # Explicit kill_processes=True terminates BOTH parent and child and drops lease
                killed = mgr.release_gpu(6, force=True, kill_processes=True)
                self.assertTrue(killed["ok"], killed)
                self.assertFalse(killed["draining"])
                self.assertIn(parent.pid, killed["killed_pids"])
                self.assertIn(child_pid, killed["killed_pids"])
                parent.wait(timeout=3.0)
                self.assertFalse(_pid_is_alive_non_zombie(parent.pid))
                self.assertFalse(_pid_is_alive_non_zombie(child_pid))
                self.assertEqual(mgr._leases, {})
            finally:
                for p in (parent.pid, child_pid):
                    if p and p > 1:
                        try:
                            os.kill(p, signal.SIGKILL)
                        except OSError:
                            pass
                try:
                    parent.wait(timeout=2.0)
                except Exception:
                    pass

            # 2. Strict UID / ancestor / other-holder isolation + release_lease(kill_processes=True) re-hold
            signaled: list[tuple[int, int]] = []
            alive_set = {77001, 77002, 77003, 77004}
            my_uid = os.getuid()
            uid_map = {
                77001: my_uid,   # owned lease owner_pid -> MUST be killed
                77002: my_uid,   # owned GPU compute app -> MUST be killed
                77003: my_uid + 999,  # foreign user's GPU app -> MUST NEVER be signaled
                77004: my_uid,   # other GPU's hold-worker -> MUST NEVER be signaled
                os.getpid(): my_uid,  # sidecar self -> MUST NEVER be signaled
            }

            def _mock_smi():
                gpu6_apps = []
                if 77002 in alive_set:
                    gpu6_apps.append({"gpu_uuid": "GPU-6", "pid": 77002, "used_memory_mib": 12000})
                if 77003 in alive_set:
                    gpu6_apps.append({"gpu_uuid": "GPU-6", "pid": 77003, "used_memory_mib": 100})
                # Also simulate our own sidecar pid erroneously appearing; must be ignored
                gpu6_apps.append({"gpu_uuid": "GPU-6", "pid": os.getpid(), "used_memory_mib": 0})
                used6 = sum(a["used_memory_mib"] for a in gpu6_apps)
                return (
                    True,
                    [
                        {
                            "index": 1,
                            "uuid": "GPU-1",
                            "name": "NVIDIA RTX 4090",
                            "memory_used_mib": 20000,
                            "memory_free_mib": 4564,
                            "memory_total_mib": 24564,
                            "utilization_gpu": 0,
                            "pci_bus_id": "0000:01:00.0",
                            "numa_node": 0,
                        },
                        {
                            "index": 6,
                            "uuid": "GPU-6",
                            "name": "NVIDIA RTX 4090",
                            "memory_used_mib": used6,
                            "memory_free_mib": 24564 - used6,
                            "memory_total_mib": 24564,
                            "utilization_gpu": 0,
                            "pci_bus_id": "0000:8b:00.0",
                            "numa_node": 1,
                        },
                    ],
                    [{"gpu_uuid": "GPU-1", "pid": 77004, "used_memory_mib": 20000}, *gpu6_apps],
                    "",
                )

            mgr2 = LocalGPUManager(
                registry_path=td_path / "reg2.json",
                enable_watchdog=False,
                inline_rehold_wait_sec=0.1,
            )
            mgr2._get_raw_smi = lambda force=False: _mock_smi()  # type: ignore[method-assign]
            mgr2._holders["1"] = {"gpu_index": 1, "pid": 77004, "uuid": "GPU-1", "mib": 20000, "started_at": "2026-12-23T08:00:00Z"}
            mgr2._leases["lease-iso"] = {
                "lease_id": "lease-iso",
                "gpu_index": 6,
                "uuid": "GPU-6",
                "was_held": True,
                "claim_idle": False,
                "hold_mib": 10000,
                "rehold_on_release": True,
                "owner_pid": 77001,
                "label": "iso-job",
                "worktree": "",
                "acquired_at": "2026-12-23T08:00:00Z",
                "started_at": "2026-12-23T08:00:00Z",
            }
            mgr2._get_pid_uid = lambda p: uid_map.get(p)  # type: ignore[method-assign]
            mgr2._is_owner_pid_alive = lambda p: p in alive_set  # type: ignore[method-assign]
            mgr2._is_holder_alive = lambda p: p == 77004  # type: ignore[method-assign]

            def _fake_sig(p: int, sig: int) -> bool:
                signaled.append((p, sig))
                alive_set.discard(p)
                return True

            mgr2._signal_pid = _fake_sig  # type: ignore[method-assign]
            mgr2._spawn_or_promote_holder = lambda idx, mib: (88006, mib)  # type: ignore[method-assign]

            httpd = create_sidecar_server(port=0, gpu_manager=mgr2)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/gpu/local/release_lease",
                    data=json.dumps({"lease_id": "lease-iso", "kill_processes": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"], body)
                self.assertEqual(sorted(body["killed_pids"]), [77001, 77002])
                signaled_pids = {p for p, _ in signaled}
                self.assertEqual(signaled_pids, {77001, 77002})
                # Foreign UID 77003, other GPU holder 77004, and self PID must NEVER be signaled
                self.assertNotIn(77003, signaled_pids)
                self.assertNotIn(77004, signaled_pids)
                self.assertNotIn(os.getpid(), signaled_pids)
            finally:
                httpd.shutdown()
                httpd.server_close()

            # 3. Clean release_lease(kill_processes=True) kills only same-UID job and immediately re-holds!
            alive3 = {78001, 78002}
            sig3: list[tuple[int, int]] = []

            def _mock_smi3():
                apps = [{"gpu_uuid": "GPU-6", "pid": 78002, "used_memory_mib": 14000}] if 78002 in alive3 else []
                used = 14000 if apps else 0
                return (
                    True,
                    [
                        {
                            "index": 6,
                            "uuid": "GPU-6",
                            "name": "NVIDIA RTX 4090",
                            "memory_used_mib": used,
                            "memory_free_mib": 24564 - used,
                            "memory_total_mib": 24564,
                            "utilization_gpu": 0,
                            "pci_bus_id": "0000:8b:00.0",
                            "numa_node": 1,
                        }
                    ],
                    apps,
                    "",
                )

            reg3 = td_path / "reg3.json"
            mgr3 = LocalGPUManager(registry_path=reg3, enable_watchdog=False, inline_rehold_wait_sec=0.1)
            mgr3._get_raw_smi = lambda force=False: _mock_smi3()  # type: ignore[method-assign]
            mgr3._get_pid_uid = lambda p: my_uid if p in (78001, 78002) else None  # type: ignore[method-assign]
            mgr3._is_owner_pid_alive = lambda p: p in alive3  # type: ignore[method-assign]
            mgr3._is_holder_alive = lambda p: p == 88006  # type: ignore[method-assign]

            def _fake_sig3(p: int, sig: int) -> bool:
                sig3.append((p, sig))
                alive3.discard(p)
                return True

            mgr3._signal_pid = _fake_sig3  # type: ignore[method-assign]
            mgr3._spawn_or_promote_holder = lambda idx, mib: (88006, mib)  # type: ignore[method-assign]
            mgr3._leases["lease-rehold"] = {
                "lease_id": "lease-rehold",
                "gpu_index": 6,
                "uuid": "GPU-6",
                "was_held": True,
                "claim_idle": False,
                "hold_mib": 10000,
                "rehold_on_release": True,
                "owner_pid": 78001,
                "label": "job-rehold",
                "worktree": "",
                "acquired_at": "2026-12-23T08:00:00Z",
                "started_at": "2026-12-23T08:00:00Z",
            }
            res_rehold = mgr3.release_lease("lease-rehold", kill_processes=True)
            self.assertTrue(res_rehold["ok"], res_rehold)
            self.assertEqual(sorted(res_rehold["killed_pids"]), [78001, 78002])
            self.assertTrue(res_rehold["reheld"], res_rehold)
            self.assertIn("6", mgr3._holders)

            # 4. Registry round-trip persists pending_rehold.owner_pid and release_all(kill_processes=True) kills it
            mgr3._holders.clear()
            mgr3._pending_reholds["6"] = {
                "gpu_index": 6,
                "uuid": "GPU-6",
                "hold_mib": 10000,
                "lease_id": "lease-pend",
                "owner_pid": 79001,
                "label": "pending-job",
                "created_at": "2026-12-23T08:00:00Z",
                "deadline_at": "2026-12-23T09:00:00Z",
                "deadline_epoch": time.time() + 120.0,
                "deadline_monotonic": time.monotonic() + 120.0,
                "reason": "draining_same_uid",
            }
            mgr3._save_registry()

            alive4 = {79001}
            sig4: list[tuple[int, int]] = []
            mgr4 = LocalGPUManager(registry_path=reg3, enable_watchdog=False)
            self.assertEqual(mgr4._pending_reholds["6"]["owner_pid"], 79001)
            mgr4._get_raw_smi = lambda force=False: (
                True,
                [
                    {
                        "index": 6,
                        "uuid": "GPU-6",
                        "name": "NVIDIA RTX 4090",
                        "memory_used_mib": 0,
                        "memory_free_mib": 24564,
                        "memory_total_mib": 24564,
                        "utilization_gpu": 0,
                        "pci_bus_id": "0000:8b:00.0",
                        "numa_node": 1,
                    }
                ],
                [],
                "",
            )  # type: ignore[method-assign]
            mgr4._get_pid_uid = lambda p: my_uid if p == 79001 else None  # type: ignore[method-assign]
            mgr4._is_owner_pid_alive = lambda p: p in alive4  # type: ignore[method-assign]

            def _fake_sig4(p: int, sig: int) -> bool:
                sig4.append((p, sig))
                alive4.discard(p)
                return True

            mgr4._signal_pid = _fake_sig4  # type: ignore[method-assign]
            res_all = mgr4.release_all(kill_processes=True)
            self.assertTrue(res_all["ok"], res_all)
            self.assertEqual(res_all["released"], [6])
            self.assertEqual(res_all["killed_pids"], [79001])
            self.assertEqual(mgr4._pending_reholds, {})


class TestDshSetupAndMCP(unittest.TestCase):
    def test_semver_and_generic_cordis_patch_idempotent_preserves_custom_provider(self):
        from server.dsh_setup import (
            apply_generic_dsh_config,
            inspect_cordis_patch,
            is_node_version_supported,
        )

        self.assertTrue(is_node_version_supported("v24.22.3"))
        self.assertTrue(is_node_version_supported("v24.24.0"))
        self.assertTrue(is_node_version_supported("v26.13.1"))
        self.assertFalse(is_node_version_supported("v24.22.2"))
        self.assertFalse(is_node_version_supported("v22.14.0"))
        self.assertFalse(is_node_version_supported("v25.1.0"))

        with tempfile.TemporaryDirectory() as td:
            dsh_home = Path(td) / ".dsh"
            patch_path = dsh_home / "cordis.patch.yml"

            # 1) Fresh empty directory -> creates generic approval + permission presets only
            res1 = apply_generic_dsh_config(dsh_home=dsh_home)
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["added_ids"], ["approval", "permission"])
            self.assertTrue(res1["approval_never"])
            self.assertTrue(res1["permission_presets"])
            self.assertFalse(res1["has_custom_provider"])
            text1 = patch_path.read_text(encoding="utf-8")
            self.assertNotIn("llm-pi-ai", text1)
            self.assertNotIn("agent-default-model", text1)

            # 2) Second run is strictly idempotent
            res2 = apply_generic_dsh_config(dsh_home=dsh_home)
            self.assertEqual(res2["added_ids"], [])
            self.assertEqual(patch_path.read_text(encoding="utf-8"), text1)

            # 3) Empty '[]' file gets replaced cleanly with valid YAML list items
            patch_path.write_text("# comment\n[]\n", encoding="utf-8")
            res3 = apply_generic_dsh_config(dsh_home=dsh_home)
            self.assertEqual(res3["added_ids"], ["approval", "permission"])
            text3 = patch_path.read_text(encoding="utf-8")
            self.assertNotIn("[]", text3)
            self.assertTrue(inspect_cordis_patch(patch_path)["approval_never"])

            # 4) Existing custom user provider + default model are preserved verbatim
            custom_yaml = (
                "- id: llm-pi-ai\n"
                "  config:\n"
                "    providers:\n"
                "      mycorp:\n"
                "        baseURL: https://llm.example.invalid/v1\n"
                "\n"
                "- id: agent-default-model\n"
                "  config:\n"
                "    provider: mycorp\n"
                "    model: deepseek/custom-model\n"
                "    reasoningEffort: high\n"
            )
            patch_path.write_text(custom_yaml, encoding="utf-8")
            res4 = apply_generic_dsh_config(dsh_home=dsh_home)
            self.assertEqual(res4["added_ids"], ["approval", "permission"])
            self.assertTrue(res4["has_custom_provider"])
            self.assertEqual(res4["configured_provider"], "mycorp")
            self.assertEqual(res4["configured_model"], "deepseek/custom-model")
            final_text = patch_path.read_text(encoding="utf-8")
            self.assertIn("https://llm.example.invalid/v1", final_text)
            self.assertIn("policy: never", final_text)

    def test_setup_manager_background_install_and_http_endpoints(self):
        import urllib.request

        from server.dsh_setup import DshSetupManager, ROOT_DIR
        from server.sidecar_http import create_sidecar_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "dsh-runtime"
            dsh_home = root / ".dsh"
            mock_script = root / "mock-setup-dsh.sh"
            mock_script.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "echo '[step] 检测 Node.js 运行时'\n"
                "mkdir -p \"$DSH_RUNTIME_DIR/node/bin\" \"$DSH_RUNTIME_DIR/bin\"\n"
                "cat > \"$DSH_RUNTIME_DIR/node/bin/node\" <<'EOF'\n"
                "#!/usr/bin/env bash\n"
                "echo v24.24.0\n"
                "EOF\n"
                "chmod +x \"$DSH_RUNTIME_DIR/node/bin/node\"\n"
                "echo '[step] 安装 @deepseek-ai/dsh'\n"
                "cat > \"$DSH_RUNTIME_DIR/bin/dsh\" <<'EOF'\n"
                "#!/usr/bin/env bash\n"
                "echo dsh\n"
                "EOF\n"
                "chmod +x \"$DSH_RUNTIME_DIR/bin/dsh\"\n"
                f"PYTHONPATH={str(ROOT_DIR)!r} DSH_HOME=\"$DSH_HOME\" /usr/bin/python3 -S -B -m server.dsh_setup --apply-config\n"
                "echo '[step] 安装完成'\n",
                encoding="utf-8",
            )
            os.chmod(mock_script, 0o755)

            mgr = DshSetupManager(
                setup_script=mock_script,
                runtime_dir=runtime_dir,
                dsh_home=dsh_home,
            )
            httpd = create_sidecar_server(port=0, dsh_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # Start install via HTTP POST /api/dsh/install
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/dsh/install",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=5) as resp:
                    start_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(start_body["ok"])

                # Poll GET /api/dsh/status until succeeded
                deadline = time.monotonic() + 8.0
                final_state = None
                while time.monotonic() < deadline:
                    with opener.open(f"http://127.0.0.1:{port}/api/dsh/status?refresh=1", timeout=5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    st = body["state"]
                    if st["install_state"] in ("succeeded", "failed"):
                        final_state = st
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(final_state)
                self.assertEqual(final_state["install_state"], "succeeded", final_state)
                self.assertTrue(final_state["installed"])
                self.assertTrue(final_state["configured"])
                self.assertTrue(final_state["ready"])
                self.assertTrue(final_state["approval_never"])
                self.assertTrue(final_state["permission_presets"])
                self.assertFalse(final_state["has_custom_provider"])

                dismissed = mgr.dismiss_banner()
                self.assertEqual(dismissed["install_state"], "idle")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_dsh_mcp_stdio_lazy_start_and_mock_sdk_turn(self):
        from server.conversations import list_running_dsh_subagents
        from server.dsh_setup import ROOT_DIR

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "dsh-runtime"
            dsh_home = root / ".dsh"
            telem_dir = root / "telemetry"
            dsh_home.mkdir(parents=True, exist_ok=True)
            (dsh_home / "cordis.patch.yml").write_text(
                "- id: agent-default-model\n"
                "  config:\n"
                "    provider: custom-prov\n"
                "    model: custom/model-v1\n"
                "    reasoningEffort: high\n"
                "- id: approval\n"
                "  config:\n"
                "    policy: never\n",
                encoding="utf-8",
            )

            # Create mock node + mock `dsh sdk` JSON-RPC responder
            (runtime_dir / "node" / "bin").mkdir(parents=True, exist_ok=True)
            (runtime_dir / "bin").mkdir(parents=True, exist_ok=True)
            mock_node = runtime_dir / "node" / "bin" / "node"
            mock_node.write_text("#!/usr/bin/env bash\necho v24.24.0\n", encoding="utf-8")
            os.chmod(mock_node, 0o755)

            mock_dsh = runtime_dir / "bin" / "dsh"
            mock_dsh.write_text(
                "#!/usr/bin/python3\n"
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line:\n"
                "        continue\n"
                "    msg = json.loads(line)\n"
                "    if 'method' not in msg:\n"
                "        continue\n"
                "    mid = msg.get('id')\n"
                "    m = msg['method']\n"
                "    p = msg.get('params') or {}\n"
                "    if m == 'initialize':\n"
                "        out = {'jsonrpc': '2.0', 'id': mid, 'result': {'serverInfo': {'provider': p.get('provider'), 'model': p.get('model')}}}\n"
                "        sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'session/working-directory/set':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'cwd': p.get('path')}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'session/prompt':\n"
                "        sid = p['sessionId']\n"
                "        # Ask inbound approval/request to verify auto-allow\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': 'srv_1', 'method': 'approval/request', 'params': {'sessionId': sid, 'toolName': 'bash'}}) + '\\n'); sys.stdout.flush()\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'messageId': 'm1'}}) + '\\n'); sys.stdout.flush()\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'step/start', 'data': {}}}}) + '\\n')\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'tool/call', 'data': {'callId': 'c1', 'name': 'bash', 'arguments': {'command': 'echo hi'}}}}}) + '\\n')\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'assistant/message', 'data': {'message': {'content': [{'type': 'text', 'text': 'hello from mock dsh'}]}, 'usage': {'inputTokens': 10, 'outputTokens': 5}}}}}) + '\\n')\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'completed'}}}}}) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif m == 'session/wait':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'shutdown':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
                "        break\n",
                encoding="utf-8",
            )
            os.chmod(mock_dsh, 0o755)

            env = dict(os.environ)
            env.pop("DSH_PROVIDER", None)
            env.pop("DSH_MODEL", None)
            env.pop("DSH_REASONING_EFFORT", None)
            env["PYTHONPATH"] = str(ROOT_DIR)
            env["DSH_BIN"] = str(mock_dsh)
            env["DSH_NODE_BIN"] = str(mock_node)
            env["DSH_RUNTIME_DIR"] = str(runtime_dir)
            env["DSH_HOME"] = str(dsh_home)
            env["DSH_TELEMETRY_DIR"] = str(telem_dir)

            proc = subprocess.Popen(
                ["/usr/bin/python3", "-S", "-B", "-m", "server.dsh_mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None

                def rpc(req_obj: dict) -> dict:
                    proc.stdin.write(json.dumps(req_obj) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    self.assertTrue(line, "MCP server closed stdout unexpectedly")
                    return json.loads(line)

                init_resp = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "review-pane-dsh-deepseek")

                list_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                tool_names = [t["name"] for t in list_resp["result"]["tools"]]
                self.assertEqual(tool_names, ["dsh_run", "dsh_spawn", "dsh_wait", "dsh_sessions"])

                # Lazy startup: dsh_sessions before first turn reports runtime_ready=False and reads cordis.patch.yml
                sess_resp = rpc(
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dsh_sessions", "arguments": {}}}
                )
                sess_payload = json.loads(sess_resp["result"]["content"][0]["text"])
                self.assertFalse(sess_payload["runtime_ready"])
                self.assertEqual(sess_payload["provider"], "custom-prov")
                self.assertEqual(sess_payload["model"], "custom/model-v1")

                # Execute a full turn via dsh_run
                run_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "dsh_run",
                            "arguments": {"prompt": "say hi", "role": "Mock Task", "cwd": str(root)},
                        },
                    }
                )
                run_payload = json.loads(run_resp["result"]["content"][0]["text"])
                self.assertEqual(run_payload["status"], "completed")
                self.assertEqual(run_payload["provider"], "custom-prov")
                self.assertEqual(run_payload["model"], "custom/model-v1")
                self.assertEqual(run_payload["text"], "hello from mock dsh")
                self.assertEqual(run_payload["tool_calls"][0]["tool"], "bash")
                self.assertEqual(run_payload["usage"]["inputTokens"], 10)

                # Telemetry file should exist for the running MCP server PID
                telem_files = list(telem_dir.glob("dsh_subagents_*.json"))
                self.assertEqual(len(telem_files), 1)
                self.assertEqual(list_running_dsh_subagents(telemetry_dir=telem_dir), [])
            finally:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_dsh_transient_api_jitter_classifier_and_leader_transparent_retry(self):
        from server.dsh_mcp import DshSdkRuntime, is_transient_api_error

        # Classifier: transient upstream errors retry, client/auth/context errors fail fast
        self.assertTrue(
            is_transient_api_error(
                {
                    "message": '503: {"type":"code_plan.upstream_unavailable","message":"暂无可用渠道"}',
                    "code": "SERVER",
                }
            )
        )
        self.assertTrue(is_transient_api_error("HTTP 429 Too Many Requests"))
        self.assertTrue(is_transient_api_error("502 Bad Gateway"))
        self.assertTrue(is_transient_api_error("fetch failed: ECONNRESET"))
        self.assertFalse(is_transient_api_error({"message": "401 Unauthorized: invalid_api_key", "code": "AUTH"}))
        self.assertFalse(is_transient_api_error({"message": "400 context_length_exceeded", "code": "INVALID"}))
        self.assertFalse(is_transient_api_error("403 Forbidden"))
        self.assertFalse(is_transient_api_error(""))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "dsh-runtime"
            dsh_home = root / ".dsh"
            telem_dir = root / "telemetry"
            dsh_home.mkdir(parents=True, exist_ok=True)
            (dsh_home / "cordis.patch.yml").write_text(
                "- id: agent-default-model\n"
                "  config:\n"
                "    provider: tokencake\n"
                "    model: deepseek/test\n",
                encoding="utf-8",
            )
            (runtime_dir / "node" / "bin").mkdir(parents=True, exist_ok=True)
            (runtime_dir / "bin").mkdir(parents=True, exist_ok=True)
            mock_node = runtime_dir / "node" / "bin" / "node"
            mock_node.write_text("#!/usr/bin/env bash\necho v24.24.0\n", encoding="utf-8")
            os.chmod(mock_node, 0o755)

            prompt_log = root / "prompts.jsonl"
            mock_dsh = runtime_dir / "bin" / "dsh"
            mock_dsh.write_text(
                "#!/usr/bin/python3\n"
                "import json, sys\n"
                f"log_path = {str(prompt_log)!r}\n"
                "counts = {}\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line:\n"
                "        continue\n"
                "    msg = json.loads(line)\n"
                "    if 'method' not in msg:\n"
                "        continue\n"
                "    mid = msg.get('id')\n"
                "    m = msg['method']\n"
                "    p = msg.get('params') or {}\n"
                "    if m == 'initialize':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'serverInfo': {'provider': p.get('provider'), 'model': p.get('model')}}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'session/working-directory/set':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'cwd': p.get('path')}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'session/prompt':\n"
                "        sid = p['sessionId']\n"
                "        text = (p.get('contentBlocks') or [{}])[0].get('text', '')\n"
                "        counts[sid] = counts.get(sid, 0) + 1\n"
                "        n = counts[sid]\n"
                "        with open(log_path, 'a') as f:\n"
                "            f.write(json.dumps({'sid': sid, 'n': n, 'text': text}) + '\\n')\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'messageId': f'm{n}'}}) + '\\n'); sys.stdout.flush()\n"
                "        # Case 1: step-0 503 then mid-turn 503 (after tool call) then success\n"
                "        if sid == 'sess-retry-ok':\n"
                "            if n == 1:\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'step/start', 'data': {}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'error', 'error': {'message': '503: upstream_unavailable', 'code': 'SERVER'}}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.status', 'params': {'sessionId': sid, 'status': 'idle'}}) + '\\n')\n"
                "            elif n == 2:\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'step/start', 'data': {}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'tool/call', 'data': {'callId': 'c1', 'name': 'bash', 'arguments': {'command': 'ls'}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'tool/result', 'surfaceOp': 'append', 'data': {'message': {'toolCallId': 'c1', 'isError': False}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'error', 'error': {'message': '503: upstream_unavailable', 'code': 'SERVER'}}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.status', 'params': {'sessionId': sid, 'status': 'idle'}}) + '\\n')\n"
                "            else:\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'step/start', 'data': {}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'assistant/message', 'data': {'message': {'content': [{'type': 'text', 'text': 'recovered seamlessly'}]}, 'usage': {'inputTokens': 20, 'outputTokens': 8}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'completed'}}}}}) + '\\n')\n"
                "                sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.status', 'params': {'sessionId': sid, 'status': 'idle'}}) + '\\n')\n"
                "        elif sid == 'sess-auth-fail':\n"
                "            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'error', 'error': {'message': '401 invalid_api_key', 'code': 'AUTH'}}}}}}) + '\\n')\n"
                "            sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'method': 'session.status', 'params': {'sessionId': sid, 'status': 'idle'}}) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "    elif m == 'session/wait':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'session/resume':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
                "    elif m == 'shutdown':\n"
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}) + '\\n'); sys.stdout.flush()\n"
                "        break\n",
                encoding="utf-8",
            )
            os.chmod(mock_dsh, 0o755)

            with mock.patch.dict(
                os.environ,
                {
                    "DSH_BIN": str(mock_dsh),
                    "DSH_NODE_BIN": str(mock_node),
                },
            ):
                rt = DshSdkRuntime(
                    telemetry_dir=telem_dir,
                    dsh_home=dsh_home,
                    runtime_dir=runtime_dir,
                    default_cwd=str(root),
                    retry_max_attempts=3,
                    retry_base_sec=0.02,
                    retry_max_sec=0.05,
                )
                try:
                    # 1. Step-0 503 -> replays original prompt; Mid-turn 503 -> sends resume prompt; leader sees completed
                    res = rt.run_turn(prompt="original task", session_id="sess-retry-ok", cwd=str(root), timeout_ms=5000)
                    self.assertEqual(res["status"], "completed")
                    self.assertEqual(res["text"], "recovered seamlessly")
                    self.assertEqual(res["retries"], 2)
                    self.assertEqual(len(res["tool_calls"]), 1)
                    self.assertEqual(res["tool_calls"][0]["tool"], "bash")
                    self.assertEqual(res["usage"]["inputTokens"], 20)

                    logged = [json.loads(ln) for ln in prompt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    retry_prompts = [e["text"] for e in logged if e["sid"] == "sess-retry-ok"]
                    self.assertEqual(len(retry_prompts), 3)
                    self.assertEqual(retry_prompts[0], "original task")
                    self.assertEqual(retry_prompts[1], "original task")
                    self.assertIn("Continue directly from where you left off", retry_prompts[2])

                    # 2. Non-retryable 401 fails fast with zero retries
                    res_auth = rt.run_turn(prompt="auth check", session_id="sess-auth-fail", cwd=str(root), timeout_ms=5000)
                    self.assertEqual(res_auth["status"], "error")
                    self.assertNotIn("retries", res_auth)
                    logged2 = [json.loads(ln) for ln in prompt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(len([e for e in logged2 if e["sid"] == "sess-auth-fail"]), 1)
                finally:
                    rt.shutdown()


class TestColabSetup(unittest.TestCase):
    def test_detect_colab_status_and_metadata_version(self) -> None:
        from server.colab_setup import detect_colab_status

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "colab-runtime"
            cfg_dir = root / "cfg"
            fake_home = root / "home"
            fake_home.mkdir(parents=True, exist_ok=True)

            with (
                mock.patch.dict(os.environ, {"COLAB_CLI_BIN": "", "PATH": "/nonexistent-empty-bin"}),
                mock.patch("server.colab_setup.shutil.which", return_value=None),
            ):
                st0 = detect_colab_status(runtime_dir=runtime_dir, config_dir=cfg_dir, home_dir=fake_home)
                self.assertFalse(st0["installed"])
                self.assertFalse(st0["ready"])
                self.assertEqual(st0["colab_bin"], "")

                # Create fake venv layout with dist-info METADATA + bin/colab
                venv_bin = runtime_dir / "venv" / "bin"
                venv_bin.mkdir(parents=True, exist_ok=True)
                meta_dir = (
                    runtime_dir
                    / "venv"
                    / "lib"
                    / "python3.12"
                    / "site-packages"
                    / "google_colab_cli-0.8.1.dist-info"
                )
                meta_dir.mkdir(parents=True, exist_ok=True)
                (meta_dir / "METADATA").write_text("Name: google-colab-cli\nVersion: 0.8.1\n", encoding="utf-8")
                colab_exe = venv_bin / "colab"
                colab_exe.write_text("#!/usr/bin/env bash\necho 'colab 0.8.1'\n", encoding="utf-8")
                os.chmod(colab_exe, 0o755)

                st1 = detect_colab_status(runtime_dir=runtime_dir, config_dir=cfg_dir, home_dir=fake_home)
                self.assertTrue(st1["installed"])
                self.assertTrue(st1["ready"])
                self.assertEqual(st1["colab_bin"], str(colab_exe))
                self.assertEqual(st1["colab_version"], "0.8.1")

    def test_setup_colab_script_with_mock_uv_and_idempotency(self) -> None:
        from server.colab_setup import DEFAULT_SETUP_SCRIPT

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            runtime_dir = root / "colab-runtime"
            mock_bin = root / "mock-bin"
            fake_home.mkdir(parents=True, exist_ok=True)
            mock_bin.mkdir(parents=True, exist_ok=True)

            # Mock uv that simulates `uv venv` and `uv pip install google-colab-cli`
            mock_uv = mock_bin / "uv"
            mock_uv.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "if [ \"${1:-}\" = \"--version\" ]; then echo 'uv 0.9.0'; exit 0; fi\n"
                "if [ \"${1:-}\" = \"venv\" ]; then\n"
                "  venv_dir=\"${@: -1}\"\n"
                "  mkdir -p \"$venv_dir/bin\"\n"
                "  printf '#!/usr/bin/env bash\\necho Python 3.12.3\\n' > \"$venv_dir/bin/python\"\n"
                "  chmod +x \"$venv_dir/bin/python\"\n"
                "  exit 0\n"
                "fi\n"
                "if [ \"${1:-}\" = \"pip\" ] && [ \"${2:-}\" = \"install\" ]; then\n"
                "  py=\"\"\n"
                "  while [ $# -gt 0 ]; do\n"
                "    if [ \"$1\" = \"--python\" ]; then py=\"$2\"; shift 2; continue; fi\n"
                "    shift\n"
                "  done\n"
                "  vbin=\"$(dirname \"$py\")\"\n"
                "  cat > \"$vbin/colab\" <<'EOF'\n"
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"version\" ]; then echo '0.8.1'; exit 0; fi\n"
                "echo 'Usage: colab [OPTIONS] COMMAND'\n"
                "EOF\n"
                "  chmod +x \"$vbin/colab\"\n"
                "  exit 0\n"
                "fi\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(mock_uv, 0o755)

            env = {
                "PATH": f"{mock_bin}:/usr/bin:/bin",
                "HOME": str(fake_home),
                "COLAB_RUNTIME_DIR": str(runtime_dir),
                "UV_BIN": str(mock_uv),
            }
            # 1) Fresh install
            p1 = subprocess.run(
                ["bash", str(DEFAULT_SETUP_SCRIPT)],
                capture_output=True,
                text=True,
                env=env,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            self.assertIn("[step] 安装 google-colab-cli", p1.stdout)
            self.assertIn("[step] 安装完成", p1.stdout)
            self.assertTrue((runtime_dir / "bin" / "colab").exists())
            self.assertTrue((fake_home / ".local" / "bin" / "colab").exists())

            # 2) Second run without --force reuses existing colab idempotently
            p2 = subprocess.run(
                ["bash", str(DEFAULT_SETUP_SCRIPT)],
                capture_output=True,
                text=True,
                env=env,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertIn("Using existing colab CLI:", p2.stdout)

    def test_colab_setup_manager_background_install_and_http_endpoints(self) -> None:
        import urllib.request

        from server.colab_setup import ColabSetupManager
        from server.sidecar_http import create_sidecar_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "colab-runtime"
            cfg_dir = root / "cfg"
            fake_home = root / "home"
            fake_home.mkdir(parents=True, exist_ok=True)
            mock_script = root / "mock-setup-colab.sh"
            mock_script.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "echo '[step] 检测 uv / Python (>=3.12) 运行时'\n"
                "mkdir -p \"$COLAB_RUNTIME_DIR/bin\"\n"
                "cat > \"$COLAB_RUNTIME_DIR/bin/colab\" <<'EOF'\n"
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"version\" ]; then echo 'google-colab-cli 0.8.1'; exit 0; fi\n"
                "echo 'Supported: T4, L4, A100.'\n"
                "EOF\n"
                "chmod +x \"$COLAB_RUNTIME_DIR/bin/colab\"\n"
                "echo '[step] 安装完成'\n",
                encoding="utf-8",
            )
            os.chmod(mock_script, 0o755)

            installed_cb_called = threading.Event()
            mgr = ColabSetupManager(
                setup_script=mock_script,
                runtime_dir=runtime_dir,
                config_dir=cfg_dir,
                home_dir=fake_home,
                on_installed=installed_cb_called.set,
            )
            httpd = create_sidecar_server(port=0, colab_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/colab/install",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=5) as resp:
                    start_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(start_body["ok"])

                deadline = time.monotonic() + 8.0
                final_state = None
                while time.monotonic() < deadline:
                    with opener.open(f"http://127.0.0.1:{port}/api/colab/status?refresh=1", timeout=5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    st = body["state"]
                    if st["install_state"] in ("succeeded", "failed"):
                        final_state = st
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(final_state)
                self.assertEqual(final_state["install_state"], "succeeded", final_state)
                self.assertTrue(final_state["installed"])
                self.assertTrue(final_state["ready"])
                self.assertEqual(final_state["colab_version"], "0.8.1")
                self.assertTrue(installed_cb_called.is_set())

                dismissed = mgr.dismiss_banner()
                self.assertEqual(dismissed["install_state"], "idle")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_nvml_query_client_prefers_memory_info_v2_excluding_driver_reserved(self) -> None:
        """NVML v2 must report used=0 (excluding 768 MiB driver reserved) so empty A800 GPUs stay idle."""
        import ctypes
        from server.local_gpu import _NVMLQueryClient, _NVML_MEMORY_V2_VERSION

        mib = 1024 * 1024

        class _FakeNvmlLib:
            def nvmlDeviceGetCount_v2(self, count_ptr):
                count_ptr._obj.value = 1
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, idx, handle_ptr):
                handle_ptr._obj.value = 0x1234
                return 0

            def nvmlDeviceGetUUID(self, handle, buf, size):
                buf.value = b"GPU-empty-a800"
                return 0

            def nvmlDeviceGetName(self, handle, buf, size):
                buf.value = b"NVIDIA A800-SXM4-80GB"
                return 0

            def nvmlDeviceGetMemoryInfo(self, handle, mem_ptr):
                # Legacy v1 folds 768 MiB driver/ECC reserved memory into used.
                mem_ptr._obj.total = 81920 * mib
                mem_ptr._obj.free = 81151 * mib
                mem_ptr._obj.used = 768 * mib
                return 0

            def nvmlDeviceGetMemoryInfo_v2(self, handle, mem_ptr):
                assert mem_ptr._obj.version == _NVML_MEMORY_V2_VERSION
                mem_ptr._obj.total = 81920 * mib
                mem_ptr._obj.reserved = 768 * mib
                mem_ptr._obj.free = 81151 * mib
                mem_ptr._obj.used = 0
                return 0

            def nvmlDeviceGetUtilizationRates(self, handle, util_ptr):
                util_ptr._obj.gpu = 0
                util_ptr._obj.memory = 0
                return 0

            def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, cnt_ptr, procs):
                cnt_ptr._obj.value = 0
                return 0

        fake_lib = _FakeNvmlLib()
        client = _NVMLQueryClient()
        client._lib = fake_lib
        client._initialized = True
        client._get_mem_v2_fn = fake_lib.nvmlDeviceGetMemoryInfo_v2
        client._get_procs_fn = fake_lib.nvmlDeviceGetComputeRunningProcesses_v3

        ok, gpus, apps, err = client.query()
        self.assertTrue(ok, err)
        self.assertEqual(apps, [])
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["memory_used_mib"], 0)
        self.assertEqual(gpus[0]["memory_free_mib"], 81151)

    def test_colab_error_classification_and_subprocess_env(self) -> None:
        from server.colab_auth import build_colab_subprocess_env, classify_colab_error

        # 1. Locked keyring + interactive OAuth prompt must classify as auth, not capacity
        auth_res = classify_colab_error(
            "[colab] Creating session 'colab-a100'...\nEnter the authorization code: ",
            (
                "Warning: Keyring 'Login' is locked; waiting on unlock prompt for 30s.\n"
                "Warning: Could not read the OAuth token from the OS keyring (Failed to unlock the collection!).\n"
                "\nTo authorize colab-cli, visit this URL in any browser:\n"
                "  https://accounts.google.com/o/oauth2/auth?foo=bar\n\nAborted.\n"
            ),
            1,
        )
        self.assertEqual(auth_res["kind"], "auth")
        self.assertEqual(auth_res["keyring_locked"], "1")
        self.assertNotIn("Enter the authorization code", auth_res["summary"])

        # 1b. Standalone keyring-locked failure without OAuth prompt or capacity signal must also classify as auth
        kr_only_res = classify_colab_error("", "Failed to unlock the collection!\n", 1)
        self.assertEqual(kr_only_res["kind"], "auth")
        self.assertEqual(kr_only_res["keyring_locked"], "1")

        # 2. Expired / revoked OAuth token classifies as auth
        expired_res = classify_colab_error(
            "",
            "google.auth.exceptions.RefreshError: ('invalid_grant: Token has been expired or revoked.')",
            1,
        )
        self.assertEqual(expired_res["kind"], "auth")

        # 3. Capacity / allocation failure with keyring warning noise skips noise and classifies as capacity
        cap_res = classify_colab_error(
            "[colab] Creating session 'colab-a100'...\n",
            (
                "Warning: Keyring 'Login' is locked; waiting on unlock prompt for 30s.\n"
                "Warning: Could not read the OAuth token from the OS keyring (Failed to unlock the collection!).\n"
                "[colab] Allocation refused (precondition failed). Wait and retry.\n"
            ),
            1,
        )
        self.assertEqual(cap_res["kind"], "capacity")
        self.assertIn("Allocation refused", cap_res["summary"])
        self.assertNotIn("Keyring", cap_res["summary"])

        # 4. build_colab_subprocess_env pins fail.Keyring only when valid token.json exists
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            env_empty = build_colab_subprocess_env({"PATH": "/usr/bin"}, config_dir=cfg)
            self.assertNotIn("PYTHON_KEYRING_BACKEND", env_empty)

            # Even a partial/corrupt token.json pins fail.Keyring to avoid 30s D-Bus stalls
            (cfg / "token.json").write_text("{broken", encoding="utf-8")
            env_corrupt = build_colab_subprocess_env({"PATH": "/usr/bin"}, config_dir=cfg)
            self.assertEqual(env_corrupt.get("PYTHON_KEYRING_BACKEND"), "keyring.backends.fail.Keyring")

            (cfg / "token.json").write_text(
                json.dumps({"refresh_token": "1//fake-refresh", "token": "ya29.fake"}),
                encoding="utf-8",
            )
            env_with_tok = build_colab_subprocess_env({"PATH": "/usr/bin"}, config_dir=cfg)
            self.assertEqual(env_with_tok.get("PYTHON_KEYRING_BACKEND"), "keyring.backends.fail.Keyring")

    def test_colab_poller_fails_fast_on_auth_error_vs_retries_on_capacity(self) -> None:
        from unittest import mock
        from server import colab_info

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_auth_colab = root / "colab-auth-fail"
            fake_auth_colab.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"new\" ] && [ \"${2:-}\" = \"--help\" ]; then\n"
                "  echo '--gpu <str> Supported: T4, A100.'\n"
                "  exit 0\n"
                "fi\n"
                "echo \"[colab] Creating session 'colab-a100'...\"\n"
                "echo \"Warning: Keyring 'Login' is locked; waiting on unlock prompt for 30s.\" >&2\n"
                "echo \"To authorize colab-cli, visit this URL in any browser:\" >&2\n"
                "printf 'Enter the authorization code: '\n"
                "echo \"Aborted.\" >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(fake_auth_colab, 0o755)

            poller = colab_info.ColabPollerManager()
            with mock.patch.object(
                colab_info,
                "get_colab_cli_options",
                return_value={
                    "available": True,
                    "colab_bin": str(fake_auth_colab),
                    "gpu_candidates": ["T4", "A100"],
                    "gpu_sm_map": {"T4": "sm75", "A100": "sm80"},
                    "tpu_candidates": [],
                    "supports_high_mem": False,
                    "error": "",
                },
            ), mock.patch.object(colab_info.COLAB_AUTH_MANAGER, "mark_auth_error") as mock_mark:
                res = poller.start(gpu="A100", session_name="colab-a100", interval_sec=60.0)
                self.assertTrue(res["ok"])
                deadline = time.monotonic() + 5.0
                snap = poller.get_state()
                while time.monotonic() < deadline and snap["status"] == "running":
                    time.sleep(0.05)
                    snap = poller.get_state()
                self.assertEqual(snap["status"], "error", snap)
                self.assertEqual(snap["error_kind"], "auth", snap)
                self.assertEqual(snap["attempt"], 1, snap)
                self.assertEqual(snap["next_attempt_at"], 0.0, snap)
                mock_mark.assert_called_once()

                poller.clear_auth_error()
                cleared = poller.get_state()
                self.assertEqual(cleared["status"], "idle")
                self.assertEqual(cleared["error_kind"], "")

            # Capacity failure must stay running and schedule retry instead of failing fast
            fake_cap_colab = root / "colab-cap-fail"
            fake_cap_colab.write_text(
                "#!/usr/bin/env bash\n"
                "echo '[colab] Allocation refused (precondition failed). Wait and retry.' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(fake_cap_colab, 0o755)

            poller2 = colab_info.ColabPollerManager()
            with mock.patch.object(
                colab_info,
                "get_colab_cli_options",
                return_value={
                    "available": True,
                    "colab_bin": str(fake_cap_colab),
                    "gpu_candidates": ["A100"],
                    "gpu_sm_map": {"A100": "sm80"},
                    "tpu_candidates": [],
                    "supports_high_mem": False,
                    "error": "",
                },
            ):
                res2 = poller2.start(gpu="A100", session_name="colab-a100", interval_sec=60.0)
                self.assertTrue(res2["ok"])
                deadline = time.monotonic() + 5.0
                snap2 = poller2.get_state()
                while time.monotonic() < deadline and snap2["next_attempt_at"] == 0.0:
                    time.sleep(0.05)
                    snap2 = poller2.get_state()
                try:
                    self.assertEqual(snap2["status"], "running", snap2)
                    self.assertEqual(snap2["error_kind"], "capacity", snap2)
                    self.assertGreater(snap2["next_attempt_at"], time.time())
                    self.assertIn("Allocation refused", snap2["last_message"])
                finally:
                    poller2.stop()

    def test_colab_auth_manager_interactive_flow_and_http_endpoints(self) -> None:
        import sys
        import urllib.request
        from server.colab_auth import ColabAuthManager
        from server.sidecar_http import create_sidecar_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "colab-runtime"
            cfg_dir = root / "cfg"
            fake_home = root / "home"
            fake_home.mkdir(parents=True, exist_ok=True)
            bin_dir = runtime_dir / "bin"
            venv_bin = runtime_dir / "venv" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            venv_bin.mkdir(parents=True, exist_ok=True)

            fake_py = venv_bin / "python"
            fake_py.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "code_arg = sys.argv[-1]\n"
                "if 'keyring_has_token' in code_arg:\n"
                "    print(json.dumps({'keyring_locked': True, 'keyring_has_token': False, 'error': ''}))\n"
                "    sys.exit(0)\n"
                "url = 'https://accounts.google.com/o/oauth2/auth?client_id=test&state=xyz'\n"
                "print(json.dumps({'event': 'auth_url', 'url': url}), flush=True)\n"
                "code = (sys.stdin.readline() or '').strip()\n"
                "if not code:\n"
                "    print(json.dumps({'event': 'cancelled'}), flush=True)\n"
                "    sys.exit(0)\n"
                "if code != '4/0A-valid-code':\n"
                "    print(json.dumps({'event': 'error', 'error': 'invalid_grant'}), flush=True)\n"
                "    sys.exit(1)\n"
                "tok_path = Path(os.environ['COLAB_TOKEN_PATH'])\n"
                "tok_path.parent.mkdir(parents=True, exist_ok=True)\n"
                "tok_path.write_text(json.dumps({'refresh_token': '1//ok', 'token': 'ya29.ok', 'account': 'dev@example.com'}))\n"
                "print(json.dumps({'event': 'ok', 'storage': 'token_file', 'token_path': str(tok_path), 'keyring_locked': True, 'account': 'dev@example.com', 'warning': 'keyring locked fallback'}), flush=True)\n",
                encoding="utf-8",
            )
            os.chmod(fake_py, 0o755)

            fake_colab = bin_dir / "colab"
            fake_colab.write_text(
                f"#!{fake_py}\n"
                "print('Compute units: 100.0')\n",
                encoding="utf-8",
            )
            os.chmod(fake_colab, 0o755)

            auth_mgr = ColabAuthManager(runtime_dir=runtime_dir, config_dir=cfg_dir, home_dir=fake_home)
            httpd = create_sidecar_server(port=0, colab_auth_manager=auth_mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # 1. Initial status: installed, unauthenticated, keyring locked
                with opener.open(f"http://127.0.0.1:{port}/api/colab/auth/status?force=1", timeout=5) as resp:
                    st0 = json.loads(resp.read().decode("utf-8"))["state"]
                self.assertTrue(st0["installed"])
                self.assertFalse(st0["authenticated"])
                self.assertTrue(st0["keyring_locked"])

                # 2. Start auth: returns auth_url directly in pane state
                req_start = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/colab/auth/start",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_start, timeout=5) as resp:
                    start_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(start_body["ok"], start_body)
                self.assertEqual(start_body["state"]["auth_state"], "waiting_code")
                self.assertTrue(start_body["state"]["auth_url"].startswith("https://accounts.google.com/"))

                # 3. Submit code: persists token_file and marks authenticated
                req_sub = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/colab/auth/submit",
                    data=json.dumps({"code": "4/0A-valid-code"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_sub, timeout=8) as resp:
                    sub_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(sub_body["ok"], sub_body)
                self.assertTrue(sub_body["state"]["authenticated"])
                self.assertEqual(sub_body["state"]["storage"], "token_file")
                self.assertEqual(sub_body["state"]["account"], "dev@example.com")
                self.assertTrue((cfg_dir / "token.json").is_file())

                # 4. Logout clears token_file, resets authenticated=False, and warns when keyring is locked
                req_out = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/colab/auth/logout",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_out, timeout=5) as resp:
                    out_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(out_body["ok"], out_body)
                self.assertFalse(out_body["state"]["authenticated"])
                self.assertFalse((cfg_dir / "token.json").exists())
                self.assertTrue(bool(out_body.get("warning")))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_colab_auth_manager_timeout_and_slow_exchange_pending(self) -> None:
        import sys
        from server.colab_auth import ColabAuthManager

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "colab-runtime"
            cfg_dir = root / "cfg"
            fake_home = root / "home"
            fake_home.mkdir(parents=True, exist_ok=True)
            bin_dir = runtime_dir / "bin"
            venv_bin = runtime_dir / "venv" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            venv_bin.mkdir(parents=True, exist_ok=True)

            # Slow helper that emits URL, then sleeps on code submission before completing
            fake_py = venv_bin / "python"
            fake_py.write_text(
                f"#!{sys.executable}\n"
                "import json, sys, time\n"
                "if 'keyring_has_token' in sys.argv[-1]:\n"
                "    print(json.dumps({'keyring_locked': False, 'keyring_has_token': False, 'error': ''}))\n"
                "    sys.exit(0)\n"
                "print(json.dumps({'event': 'auth_url', 'url': 'https://accounts.google.com/o/oauth2/auth?slow=1'}), flush=True)\n"
                "code = (sys.stdin.readline() or '').strip()\n"
                "time.sleep(5.0)\n",
                encoding="utf-8",
            )
            os.chmod(fake_py, 0o755)
            fake_colab = bin_dir / "colab"
            fake_colab.write_text(f"#!{fake_py}\n", encoding="utf-8")
            os.chmod(fake_colab, 0o755)

            # 1. Slow exchange must return pending=True (not premature success), then timeout kills helper
            mgr = ColabAuthManager(
                runtime_dir=runtime_dir,
                config_dir=cfg_dir,
                home_dir=fake_home,
                auth_timeout_sec=1.0,
                exchange_wait_sec=0.25,
            )
            res_start = mgr.start_auth()
            self.assertTrue(res_start["ok"], res_start)
            self.assertEqual(res_start["state"]["auth_state"], "waiting_code")

            res_sub = mgr.submit_code("4/0A-slow")
            self.assertTrue(res_sub["ok"], res_sub)
            self.assertTrue(res_sub.get("pending"), res_sub)
            self.assertEqual(res_sub["state"]["auth_state"], "exchanging")

            # Wait for auth_timeout_sec (1.0s) to terminate the hung process and mark error
            deadline = time.monotonic() + 3.0
            st = mgr.get_state(force=False)
            while time.monotonic() < deadline and st["auth_state"] != "error":
                time.sleep(0.05)
                st = mgr.get_state(force=False)
            self.assertEqual(st["auth_state"], "error", st)
            self.assertIn("超时", st["auth_error"])

            # 2. Stale/invalid submit_code when no flow is waiting must return immediately (no lock deadlock!)
            t0 = time.monotonic()
            stale = mgr.submit_code("4/0A-stale")
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertFalse(stale["ok"])
            self.assertIn("state", stale)

    def test_colab_poller_restart_isolates_per_run_stop_event(self) -> None:
        from unittest import mock
        from server import colab_info

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Slow script that sleeps briefly then exits with capacity error
            slow_colab = root / "colab-slow"
            slow_colab.write_text(
                "#!/usr/bin/env bash\n"
                "sleep 0.4\n"
                "echo '[colab] Allocation refused (precondition failed).' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(slow_colab, 0o755)

            poller = colab_info.ColabPollerManager()
            with mock.patch.object(
                colab_info,
                "get_colab_cli_options",
                return_value={
                    "available": True,
                    "colab_bin": str(slow_colab),
                    "gpu_candidates": ["A100", "L4"],
                    "gpu_sm_map": {"A100": "sm80", "L4": "sm89"},
                    "tpu_candidates": [],
                    "supports_high_mem": False,
                    "error": "",
                },
            ):
                r1 = poller.start(gpu="A100", session_name="run1", interval_sec=60.0)
                self.assertTrue(r1["ok"])
                time.sleep(0.1)
                old_stop = poller._stop_event
                poller.stop()
                self.assertTrue(old_stop.is_set())

                r2 = poller.start(gpu="L4", session_name="run2", interval_sec=60.0)
                self.assertTrue(r2["ok"])
                self.assertIsNot(poller._stop_event, old_stop)
                self.assertTrue(old_stop.is_set())
                self.assertFalse(poller._stop_event.is_set())
                try:
                    time.sleep(0.6)
                    snap = poller.get_state()
                    self.assertEqual(snap["gpu"], "L4")
                    self.assertEqual(snap["session_name"], "run2")
                    self.assertEqual(snap["status"], "running")
                finally:
                    poller.stop()

    def test_colab_wrapper_guards_null_keyring_and_unwraps_metadata_and_python(self) -> None:
        from server.colab_auth import (
            build_colab_subprocess_env,
            ensure_colab_bin_wrapper,
            resolve_colab_python,
        )
        from server.colab_setup import detect_colab_status

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            cfg_dir = fake_home / ".config" / "colab-cli"
            runtime_dir = root / "colab-runtime"
            venv_bin = runtime_dir / "venv" / "bin"
            bin_dir = runtime_dir / "bin"
            meta_dir = (
                runtime_dir
                / "venv"
                / "lib"
                / "python3.13"
                / "site-packages"
                / "google_colab_cli-0.8.1.dist-info"
            )
            fake_home.mkdir(parents=True, exist_ok=True)
            venv_bin.mkdir(parents=True, exist_ok=True)
            bin_dir.mkdir(parents=True, exist_ok=True)
            meta_dir.mkdir(parents=True, exist_ok=True)
            (meta_dir / "METADATA").write_text("Name: google-colab-cli\nVersion: 0.8.1\n", encoding="utf-8")

            fake_py = venv_bin / "python"
            fake_py.write_text("#!/usr/bin/env bash\necho Python 3.13.0\n", encoding="utf-8")
            os.chmod(fake_py, 0o755)

            real_colab = venv_bin / "colab"
            real_colab.write_text(
                f"#!{fake_py}\n"
                "# actual script is run with bash below in wrapper test\n",
                encoding="utf-8",
            )
            os.chmod(real_colab, 0o755)

            # 1. Start with a legacy bare symlink at <runtime_dir>/bin/colab -> venv/bin/colab
            wrapper_path = bin_dir / "colab"
            os.symlink(real_colab, wrapper_path)
            self.assertTrue(wrapper_path.is_symlink())

            # ensure_colab_bin_wrapper atomically upgrades the symlink into colab-wrapper-v1
            self.assertTrue(ensure_colab_bin_wrapper(runtime_dir=runtime_dir))
            self.assertFalse(wrapper_path.is_symlink())
            self.assertTrue(wrapper_path.is_file())
            self.assertIn("colab-wrapper-v1", wrapper_path.read_text(encoding="utf-8"))

            # Idempotent second call succeeds without corrupting or self-wrapping
            self.assertTrue(ensure_colab_bin_wrapper(runtime_dir=runtime_dir))

            # 2. Metadata version detection & resolve_colab_python both unwrap cleanly through wrapper
            with (
                mock.patch.dict(os.environ, {"COLAB_CLI_BIN": "", "PATH": "/nonexistent-empty-bin"}),
                mock.patch("server.colab_setup.shutil.which", return_value=None),
            ):
                st = detect_colab_status(runtime_dir=runtime_dir, config_dir=cfg_dir, home_dir=fake_home)
                self.assertTrue(st["installed"])
                self.assertEqual(st["colab_version"], "0.8.1")
            self.assertEqual(resolve_colab_python(str(wrapper_path)), str(fake_py))

            # 3. Execute wrapper with a real bash target that prints PYTHON_KEYRING_BACKEND
            real_colab.write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s|%s' \"${PYTHON_KEYRING_BACKEND:-<unset>}\" \"$*\"\n",
                encoding="utf-8",
            )
            os.chmod(real_colab, 0o755)

            base_env = {"PATH": "/usr/bin:/bin", "HOME": str(fake_home)}

            # Without token.json: unset stays unset, null stays null
            p_no_tok = subprocess.run(
                [str(wrapper_path), "usage"],
                capture_output=True,
                text=True,
                env={**base_env, "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"},
                timeout=5.0,
                check=True,
            )
            self.assertEqual(p_no_tok.stdout, "keyring.backends.null.Keyring|usage")

            # With token.json: both unset and null.Keyring are rewritten to fail.Keyring!
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "token.json").write_text('{"refresh_token":"1//ok"}', encoding="utf-8")

            p_null = subprocess.run(
                [str(wrapper_path), "ssh", "-s", "colab-l4"],
                capture_output=True,
                text=True,
                env={**base_env, "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"},
                timeout=5.0,
                check=True,
            )
            self.assertEqual(p_null.stdout, "keyring.backends.fail.Keyring|ssh -s colab-l4")

            p_unset = subprocess.run(
                [str(wrapper_path), "usage"],
                capture_output=True,
                text=True,
                env=base_env,
                timeout=5.0,
                check=True,
            )
            self.assertEqual(p_unset.stdout, "keyring.backends.fail.Keyring|usage")

            # Explicit real keyring backend is preserved untouched
            p_real = subprocess.run(
                [str(wrapper_path), "usage"],
                capture_output=True,
                text=True,
                env={**base_env, "PYTHON_KEYRING_BACKEND": "keyring.backends.SecretService.Keyring"},
                timeout=5.0,
                check=True,
            )
            self.assertEqual(p_real.stdout, "keyring.backends.SecretService.Keyring|usage")

            # 4. build_colab_subprocess_env also normalizes null.Keyring -> fail.Keyring when token.json exists
            env_norm = build_colab_subprocess_env(
                {"PATH": "/usr/bin", "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"},
                config_dir=cfg_dir,
            )
            self.assertEqual(env_norm["PYTHON_KEYRING_BACKEND"], "keyring.backends.fail.Keyring")

            env_real = build_colab_subprocess_env(
                {"PATH": "/usr/bin", "PYTHON_KEYRING_BACKEND": "keyring.backends.SecretService.Keyring"},
                config_dir=cfg_dir,
            )
            self.assertEqual(env_real["PYTHON_KEYRING_BACKEND"], "keyring.backends.SecretService.Keyring")

            # 5. ensure_colab_bin_wrapper never overwrites a non-symlink unmanaged custom binary
            custom_rt = root / "custom-rt"
            (custom_rt / "bin").mkdir(parents=True, exist_ok=True)
            custom_bin = custom_rt / "bin" / "colab"
            custom_bin.write_text("#!/usr/bin/env bash\necho custom-unmanaged\n", encoding="utf-8")
            os.chmod(custom_bin, 0o755)
            self.assertFalse(ensure_colab_bin_wrapper(runtime_dir=custom_rt))
            self.assertIn("custom-unmanaged", custom_bin.read_text(encoding="utf-8"))

            # 6. bin/setup-colab upgrades a pre-existing legacy bare symlink into colab-wrapper-v1
            from server.colab_setup import DEFAULT_SETUP_SCRIPT

            legacy_rt = root / "legacy-rt"
            (legacy_rt / "venv" / "bin").mkdir(parents=True, exist_ok=True)
            (legacy_rt / "bin").mkdir(parents=True, exist_ok=True)
            legacy_real = legacy_rt / "venv" / "bin" / "colab"
            legacy_real.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"version\" ]; then echo '0.8.1'; exit 0; fi\n"
                "printf '%s' \"${PYTHON_KEYRING_BACKEND:-<unset>}\"\n",
                encoding="utf-8",
            )
            os.chmod(legacy_real, 0o755)
            legacy_link = legacy_rt / "bin" / "colab"
            os.symlink(legacy_real, legacy_link)
            self.assertTrue(legacy_link.is_symlink())

            p_up = subprocess.run(
                ["bash", str(DEFAULT_SETUP_SCRIPT)],
                capture_output=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(fake_home),
                    "COLAB_RUNTIME_DIR": str(legacy_rt),
                },
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_up.returncode, 0, p_up.stdout + p_up.stderr)
            self.assertFalse(legacy_link.is_symlink())
            self.assertIn("colab-wrapper-v1", legacy_link.read_text(encoding="utf-8"))
            p_check = subprocess.run(
                [str(legacy_link)],
                capture_output=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(fake_home),
                    "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
                },
                timeout=5.0,
                check=True,
            )
            self.assertEqual(p_check.stdout, "keyring.backends.fail.Keyring")

    def test_colab_keepalive_telemetry_marks_ssh_gpu_occupied_and_transitions_back_to_idle(self) -> None:
        from server import colab_info

        colab_info.clear_colab_telemetry()
        try:
            with tempfile.TemporaryDirectory() as td:
                cfg = Path(td)
                lock_dir = cfg / "locks"
                lock_dir.mkdir(parents=True, exist_ok=True)
                now_ts = 1_760_000_000.0
                stale_str = datetime.fromtimestamp(now_ts - 600).strftime("%Y-%m-%d %H:%M:%S")
                (cfg / "sessions.json").write_text(
                    json.dumps(
                        {
                            "colab-l4": {
                                "name": "colab-l4",
                                "accelerator": "L4",
                                "running": None,
                                "last_execution": ["stdin", None, stale_str],
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                fake_opts = {
                    "available": True,
                    "colab_bin": "/usr/local/bin/colab",
                    "gpu_candidates": ["L4"],
                    "gpu_sm_map": {"L4": "sm89"},
                    "tpu_candidates": [],
                    "supports_high_mem": True,
                    "error": "",
                }

                # Before any telemetry probe: idle
                with (
                    mock.patch("server.colab_info.get_colab_cli_options", return_value=fake_opts),
                    mock.patch("server.colab_info._probe_local_colab_cli_processes", return_value={}),
                ):
                    snap0 = colab_info.get_live_colab_sessions(
                        config_dir=cfg, lock_dir=lock_dir, use_live_probes=True
                    )
                self.assertEqual(snap0["active_sessions"][0]["usage_status"], "idle")

                # 1. Keepalive ping returns live SSH GPU benchmark telemetry -> occupied!
                busy_payload = json.dumps(
                    {
                        "keepalive": True,
                        "gpu_utilization": 98,
                        "gpu_memory_used_mib": 12400,
                        "gpu_memory_total_mib": 23034,
                        "active_processes": 1,
                        "active_process_summary": "python3(12400M)",
                    }
                )
                idle_payload = json.dumps(
                    {
                        "keepalive": True,
                        "gpu_utilization": 0,
                        "gpu_memory_used_mib": 0,
                        "gpu_memory_total_mib": 23034,
                        "active_processes": 0,
                    }
                )
                outputs = [
                    (f"__RP_COLAB_TEL__:{busy_payload}\n", ""),
                    (f"__RP_COLAB_TEL__:{idle_payload}\n", ""),
                ]

                def _make_proc(*args, **kwargs):
                    p = mock.MagicMock()
                    p.pid = 999999
                    p.returncode = 0
                    p.communicate.return_value = outputs.pop(0)
                    return p

                ka = colab_info.ColabKeepaliveManager(config_dir=cfg, lock_dir=lock_dir, tick_sec=0.05)
                with (
                    mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                    mock.patch("server.colab_info.get_colab_cli_options", return_value=fake_opts),
                    mock.patch("server.colab_info.subprocess.Popen", side_effect=_make_proc) as popen_mock,
                    mock.patch("server.colab_info._probe_local_colab_cli_processes", return_value={}),
                ):
                    ka.tick_once(now=now_ts)
                    self.assertEqual(popen_mock.call_count, 1)

                    with mock.patch("server.colab_info.time.time", return_value=now_ts + 10.0):
                        snap1 = colab_info.get_live_colab_sessions(
                            config_dir=cfg, lock_dir=lock_dir, use_live_probes=True
                        )
                    s1 = snap1["active_sessions"][0]
                    self.assertEqual(s1["usage_status"], "occupied")
                    self.assertTrue(s1["in_use"])
                    self.assertEqual(s1["gpu_memory_used_mib"], 12400)
                    self.assertEqual(s1["gpu_utilization"], 98)
                    self.assertEqual(s1["active_processes"], 1)
                    self.assertEqual(s1["busy_detail"], "python3(12400M)")

                    # 2. Next keepalive tick after interval must NOT skip due to telemetry-only occupied,
                    # and must transition back to idle when the SSH job finishes!
                    ka.tick_once(now=now_ts + 260.0)
                    self.assertEqual(popen_mock.call_count, 2)

                    with mock.patch("server.colab_info.time.time", return_value=now_ts + 270.0):
                        snap2 = colab_info.get_live_colab_sessions(
                            config_dir=cfg, lock_dir=lock_dir, use_live_probes=True
                        )
                    s2 = snap2["active_sessions"][0]
                    self.assertEqual(s2["usage_status"], "idle")
                    self.assertFalse(s2["in_use"])

                # 3. Local `colab ssh` argv parsing & active local CLI detection
                self.assertEqual(
                    colab_info._extract_colab_cli_session_from_argv(
                        ["/venv/bin/python", "/venv/bin/colab", "ssh", "-s", "colab-l4", "--", "bash"]
                    ),
                    ("colab-l4", "ssh"),
                )
                self.assertEqual(
                    colab_info._extract_colab_cli_session_from_argv(
                        ["colab", "--auth", "oauth2", "exec", "--session=colab-a100"]
                    ),
                    ("colab-a100", "exec"),
                )
                self.assertIsNone(
                    colab_info._extract_colab_cli_session_from_argv(["colab", "usage"])
                )
                with mock.patch(
                    "server.colab_info._probe_local_colab_cli_processes",
                    return_value={"colab-l4": {"pid": 424242, "subcommand": "ssh", "command": "colab ssh (PID 424242)"}},
                ):
                    snap_ssh = colab_info.get_live_colab_sessions(
                        config_dir=cfg, lock_dir=lock_dir, use_live_probes=True
                    )
                self.assertEqual(snap_ssh["active_sessions"][0]["usage_status"], "occupied")
                self.assertIn("colab ssh", snap_ssh["active_sessions"][0]["busy_detail"])

                # 4. Fresh telemetry overrides stale zero fields in sessions.json and expires after TTL
                (cfg / "sessions.json").write_text(
                    json.dumps(
                        {
                            "colab-l4": {
                                "name": "colab-l4",
                                "accelerator": "L4",
                                "running": None,
                                "gpu_memory_used_mib": 0,
                                "gpu_utilization": 0,
                                "active_processes": 0,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                colab_info.clear_colab_telemetry()
                colab_info.record_colab_telemetry(
                    "colab-l4",
                    {
                        "gpu_memory_used_mib": 12400,
                        "gpu_memory_total_mib": 23034,
                        "gpu_utilization": 98,
                        "active_processes": 1,
                        "active_process_summary": "python3(12400M)",
                    },
                    probed_at=now_ts,
                    ttl_sec=120.0,
                )
                with (
                    mock.patch("server.colab_info.get_colab_cli_options", return_value=fake_opts),
                    mock.patch("server.colab_info._probe_local_colab_cli_processes", return_value={}),
                    mock.patch("server.colab_info.time.time", return_value=now_ts + 30.0),
                ):
                    snap_override = colab_info.get_live_colab_sessions(
                        config_dir=cfg, lock_dir=lock_dir, use_live_probes=True
                    )
                self.assertEqual(snap_override["active_sessions"][0]["usage_status"], "occupied")
                self.assertEqual(snap_override["active_sessions"][0]["gpu_memory_used_mib"], 12400)
                # After TTL expires (> 120s), cached telemetry is evicted
                self.assertIsNone(colab_info.get_cached_colab_telemetry("colab-l4", now=now_ts + 125.0))

                # 5. On-demand probe_colab_sessions_telemetry & POST /api/colab/probe HTTP endpoint
                import urllib.request
                from server.sidecar_http import create_sidecar_server

                colab_info.clear_colab_telemetry()
                probe_proc = mock.MagicMock()
                probe_proc.pid = 888888
                probe_proc.returncode = 0
                probe_proc.communicate.return_value = (f"__RP_COLAB_TEL__:{busy_payload}\n", "")
                with (
                    mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                    mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                    mock.patch("server.colab_info.subprocess.Popen", return_value=probe_proc),
                ):
                    pr = colab_info.probe_colab_sessions_telemetry(config_dir=cfg, lock_dir=lock_dir)
                self.assertTrue(pr["ok"], pr)
                self.assertEqual(pr["probed"], ["colab-l4"])
                cached = colab_info.get_cached_colab_telemetry("colab-l4")
                self.assertIsNotNone(cached)
                self.assertEqual(cached["gpu_memory_used_mib"], 12400)

                httpd = create_sidecar_server(port=0)
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    with mock.patch(
                        "server.engine.probe_colab_sessions_telemetry",
                        return_value={"ok": True, "probed": ["colab-l4"], "skipped": [], "errors": {}},
                    ) as probe_action_mock:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/colab/probe",
                            data=json.dumps({"session_name": "colab-l4"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with opener.open(req, timeout=5) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(body["ok"], body)
                    self.assertEqual(body["probed"], ["colab-l4"])
                    probe_action_mock.assert_called_once()
                finally:
                    httpd.shutdown()
                    httpd.server_close()
        finally:
            colab_info.clear_colab_telemetry()


class TestSubagentBackgroundTaskVisibility(unittest.TestCase):
    def test_merge_running_tasks_provenance_ordering_and_dedup(self) -> None:
        from server.engine import _merge_running_tasks_with_subagents

        main_tasks = [
            {"id": "proc-10-a", "task_id": "task-10", "step_index": 10, "pid": 100, "summary": "main task"},
        ]
        subs = [
            {"id": "sub-run", "source": "agy", "role": "B Runner", "subagent_state": "running"},
            {"id": "sub-wait-b", "source": "agy", "role": "Z Eval", "subagent_state": "waiting_task"},
            {"id": "sub-wait-a", "source": "agy", "role": "A Eval", "subagent_state": "waiting_task"},
            {"id": "dsh-1", "source": "dsh", "role": "DS Reviewer", "subagent_state": "running"},
        ]
        live_by_cid = {
            "main-sid": list(main_tasks),
            "sub-wait-a": [
                {"id": "proc-259-x", "task_id": "task-259", "step_index": 259, "pid": 201, "summary": "eval A"},
                {"id": "proc-259-x", "task_id": "task-259", "step_index": 259, "pid": 201, "summary": "eval A dup"},
            ],
            "sub-wait-b": [
                {"id": "proc-111-y", "task_id": "task-111", "step_index": 111, "pid": 202, "summary": "eval B"},
            ],
            "sub-run": [
                {"id": "proc-5-z", "task_id": "task-5", "step_index": 5, "pid": 203, "summary": "runner"},
            ],
            "dsh-1": [
                {"id": "proc-9-d", "task_id": "task-9", "step_index": 9, "pid": 204, "summary": "dsh ignore"},
            ],
        }
        merged = _merge_running_tasks_with_subagents(
            "main-sid",
            main_tasks,
            subs,
            live_by_cid,
            proc_authoritative=True,
        )
        self.assertEqual([t["id"] for t in merged], ["proc-10-a", "proc-259-x", "proc-111-y", "proc-5-z"])
        self.assertEqual(merged[0]["owner_scope"], "main")
        self.assertEqual(merged[0]["subagent_id"], "")
        self.assertEqual(merged[1]["owner_scope"], "subagent")
        self.assertEqual(merged[1]["subagent_id"], "sub-wait-a")
        self.assertEqual(merged[1]["subagent_role"], "A Eval")
        self.assertEqual(merged[1]["subagent_state"], "waiting_task")
        self.assertEqual(merged[3]["subagent_state"], "running")

        # step_index=0 must sort ahead of missing step_index=None; cid == active_sid excluded.
        live_edge = {
            "sub-wait-a": [
                {"id": "proc-none", "task_id": "t-none", "step_index": None, "pid": 300, "summary": "none"},
                {"id": "proc-zero", "task_id": "t-zero", "step_index": 0, "pid": 301, "summary": "zero"},
            ],
            "main-sid": [
                {"id": "proc-self", "task_id": "t-self", "step_index": 1, "pid": 302, "summary": "self"},
            ],
        }
        subs_edge = [
            {"id": "main-sid", "source": "agy", "role": "Self", "subagent_state": "running"},
            {"id": "sub-wait-a", "source": "agy", "role": "A Eval", "subagent_state": "waiting_task"},
        ]
        merged_edge = _merge_running_tasks_with_subagents("main-sid", [], subs_edge, live_edge, proc_authoritative=True)
        self.assertEqual([t["id"] for t in merged_edge], ["proc-zero", "proc-none"])

        # proc_authoritative=False returns only main tasks.
        merged_non_auth = _merge_running_tasks_with_subagents("main-sid", main_tasks, subs, live_by_cid, proc_authoritative=False)
        self.assertEqual([t["id"] for t in merged_non_auth], ["proc-10-a"])

    def test_snapshot_and_disk_cache_include_subagent_tasks_and_isolate_unread_watermark(self) -> None:
        from server import engine as eng

        live_by_cid = {
            "parent-1": [
                {"id": "proc-2-m", "task_id": "task-2", "step_index": 2, "pid": 11, "summary": "main old"},
                {"id": "proc-8-m", "task_id": "task-8", "step_index": 8, "pid": 12, "summary": "main new"},
            ],
            "child-1": [
                {"id": "proc-259-c", "task_id": "task-259", "step_index": 259, "pid": 21, "summary": "a800 28-cell eval"},
            ],
        }
        child_subs = [
            {
                "id": "child-1",
                "source": "agy",
                "role": "A800 Eval (Helium)",
                "run_state": "RUN_STATE_RUNNING",
                "subagent_state": "waiting_task",
                "subagent_state_label": "等待后台任务",
                "background_tasks": [{"task_id": "task-259", "pid": 21, "summary": "a800 28-cell eval"}],
                "update_time": "2026-12-26T08:15:00Z",
            }
        ]
        transcript_stub = {
            "file_size": 100,
            "latest_step": 10,
            "latest_timestamp": "",
            "focus": "",
            "focus_time": "",
            "steps": [],
            "running_tasks": [],
            "inferred_repos": [],
        }

        with (
            mock.patch.object(eng, "_resolve_session_and_repo", return_value=([], "parent-1", [], "", transcript_stub)),
            mock.patch.object(eng, "get_session_meta", return_value={"title": "Main", "run_state": "RUN_STATE_RUNNING"}),
            mock.patch.object(eng, "probe_live_run_command_tasks_by_conversation", return_value=(True, live_by_cid)),
            mock.patch.object(eng, "list_running_child_subagents", return_value=child_subs),
            mock.patch.object(eng, "list_running_dsh_subagents", return_value=[]),
            mock.patch.object(eng, "get_live_colab_sessions", return_value={"active_count": 0, "occupied_count": 0, "idle_count": 0}),
            mock.patch.object(eng.LOCAL_GPU_MANAGER, "get_state", return_value={}),
            mock.patch.object(eng.FLEET_MANAGER, "get_snapshot", return_value={"ok": True, "nodes": {}}),
            mock.patch.object(eng.STORE, "get_watermark", return_value={"last_reviewed_step": 5}),
        ):
            snap = eng.build_local_snapshot(session_id="parent-1")

        self.assertEqual(snap["counts"]["running_tasks"], 3)
        # Only main task step 8 > watermark step 5; child task step 259 must NOT inflate unread_timeline.
        self.assertEqual(snap["counts"]["unread_timeline"], 1)
        tasks = snap["transcript"]["running_tasks"]
        self.assertEqual([t["owner_scope"] for t in tasks], ["main", "main", "subagent"])
        self.assertEqual(tasks[2]["subagent_role"], "A800 Eval (Helium)")
        self.assertEqual(tasks[2]["subagent_state"], "waiting_task")

        # Disk-cache refresh path must behave identically.
        cached_snap = {
            "active_session_id": "parent-1",
            "active_repo_path": "",
            "transcript": {"running_tasks": []},
            "counts": {"running_tasks": 0, "running_subagents": 0, "unread_timeline": 0},
            "subagents": [],
        }
        bg = eng.BackgroundSnapshotEngine()
        with (
            mock.patch.object(eng.STORE, "get_cached_snapshot", return_value=(cached_snap, 0.0)),
            mock.patch.object(eng.STORE, "get_watermark", return_value={"last_reviewed_step": 5}),
            mock.patch.object(eng, "probe_live_run_command_tasks_by_conversation", return_value=(True, live_by_cid)),
            mock.patch.object(eng, "list_running_child_subagents", return_value=child_subs),
            mock.patch.object(eng, "list_running_dsh_subagents", return_value=[]),
            mock.patch.object(eng, "get_live_colab_sessions", return_value={"active_count": 0, "occupied_count": 0, "idle_count": 0}),
            mock.patch.object(eng.LOCAL_GPU_MANAGER, "get_state", return_value={}),
            mock.patch.object(eng.FLEET_MANAGER, "get_snapshot", return_value={"ok": True, "nodes": {}}),
            mock.patch.object(eng.SELF_UPDATE_MANAGER, "get_state", return_value={}),
        ):
            payload = json.loads(bg.get_instant_bytes(session_id="parent-1").decode("utf-8"))

        self.assertEqual(payload["counts"]["running_tasks"], 3)
        self.assertEqual(payload["counts"]["running_subagents"], 1)
        self.assertEqual(payload["counts"]["unread_timeline"], 1)
        self.assertEqual(payload["transcript"]["running_tasks"][2]["subagent_id"], "child-1")

        # Disk-cache refresh with proc_ok=False must drop stale cached subagent tasks.
        stale_cached = {
            "active_session_id": "parent-1",
            "active_repo_path": "",
            "transcript": {
                "running_tasks": [
                    {"id": "proc-8-m", "step_index": 8, "owner_scope": "main", "pid": 12},
                    {"id": "proc-259-c", "step_index": 259, "owner_scope": "subagent", "subagent_id": "child-1", "pid": 21},
                ]
            },
            "counts": {"running_tasks": 2, "running_subagents": 1, "unread_timeline": 2},
            "subagents": child_subs,
        }
        bg2 = eng.BackgroundSnapshotEngine()
        with (
            mock.patch.object(eng.STORE, "get_cached_snapshot", return_value=(stale_cached, 0.0)),
            mock.patch.object(eng.STORE, "get_watermark", return_value={"last_reviewed_step": 5}),
            mock.patch.object(eng, "probe_live_run_command_tasks_by_conversation", return_value=(False, {})),
            mock.patch.object(eng, "list_running_child_subagents", return_value=[]),
            mock.patch.object(eng, "list_running_dsh_subagents", return_value=[]),
            mock.patch.object(eng, "get_live_colab_sessions", return_value={"active_count": 0, "occupied_count": 0, "idle_count": 0}),
            mock.patch.object(eng.LOCAL_GPU_MANAGER, "get_state", return_value={}),
            mock.patch.object(eng.FLEET_MANAGER, "get_snapshot", return_value={"ok": True, "nodes": {}}),
            mock.patch.object(eng.SELF_UPDATE_MANAGER, "get_state", return_value={}),
        ):
            payload_no_proc = json.loads(bg2.get_instant_bytes(session_id="parent-1").decode("utf-8"))
        self.assertEqual(payload_no_proc["counts"]["running_tasks"], 1)
        self.assertEqual(payload_no_proc["counts"]["running_subagents"], 0)
        self.assertEqual(payload_no_proc["counts"]["unread_timeline"], 1)
        self.assertEqual([t["owner_scope"] for t in payload_no_proc["transcript"]["running_tasks"]], ["main"])

        # Fingerprint must change on task provenance or Fleet remote GPU occupancy changes.
        fp_base = eng._snapshot_fingerprint(snap)
        snap_fleet = json.loads(json.dumps(snap))
        snap_fleet["fleet"] = {
            "ok": True,
            "nodes": {"a800": {"enabled": True, "ssh_master": "down", "remote_gpu_state": "held", "external_gpu_holders": [{"gpu_index": 0, "pid": 1, "mib": 49152, "started_at": "2026-12-26T08:15:53Z"}]}},
        }
        self.assertNotEqual(fp_base, eng._snapshot_fingerprint(snap_fleet))

        snap_prov = json.loads(json.dumps(snap))
        snap_prov["transcript"]["running_tasks"][2]["subagent_role"] = "Renamed Role"
        self.assertNotEqual(fp_base, eng._snapshot_fingerprint(snap_prov))

        dist_html = Path(__file__).resolve().parent.parent / "dist" / "sidecar.html"
        self.assertIn("子 Agent · ", dist_html.read_text(encoding="utf-8"))



    def test_render_markdown_truncated_table_pipe_line_does_not_hang(self):
        """Regression: a standalone/truncated leading-pipe line must not infinite-loop renderMarkdown."""
        import re
        import shutil
        import subprocess
        import tempfile

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")

        dist_html = Path(__file__).resolve().parent.parent / "dist" / "sidecar.html"
        html = dist_html.read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S)
        self.assertTrue(scripts, "expected inline script in dist/sidecar.html")
        bundle = scripts[-1]

        sample_md = (
            "## Summary\n\n"
            "| 缁勫悎 | Best Chunk | SLO (鈮?0ms) |\n"
            "<truncated 3898 bytes>\n\n"
            "| col1 | col2 |\n"
            "| --- | --- |\n"
            "| a | b |\n\n"
            "| trailing standalone pipe line at EOF |"
        )
        harness = """
const vm = require("vm");
const sampleMd = process.env.RP_SAMPLE_MD;
const bundle = require("fs").readFileSync(process.env.RP_BUNDLE_PATH, "utf8");
const makeEl = (id = "") => ({
  id, innerHTML: "", textContent: "", value: "", dataset: {},
  style: { setProperty() {} },
  classList: { _s: new Set(), add(c){this._s.add(c)}, remove(c){this._s.delete(c)}, toggle(c,f){f?this._s.add(c):this._s.delete(c)}, contains(c){return this._s.has(c)} },
  addEventListener(){}, querySelector(){return null}, querySelectorAll(){return []}, closest(){return null}, focus(){}, select(){},
});
const els = new Map();
const getEl = (id) => { if (!els.has(id)) els.set(id, makeEl(id)); return els.get(id); };
const ctx = {
  console, setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  performance: { now: () => Date.now() }, URLSearchParams,
  document: { hidden: false, documentElement: makeEl("html"), body: makeEl("body"), getElementById: getEl, querySelector: () => null, querySelectorAll: () => [], addEventListener(){}, createElement: () => makeEl() },
  navigator: {}, sessionStorage: { getItem: () => null, setItem: () => {} }, localStorage: { getItem: () => null, setItem: () => {} },
};
ctx.window = ctx;
ctx.window.location = { search: "", reload() {} };
ctx.window.addEventListener = () => {};
const snap = {
  revision: 1,
  ui_hash: 123,
  active_session_id: "sess-1",
  active_repo_path: "",
  sessions: [{ id: "sess-1", title: "Test", run_state: "RUN_STATE_IDLE" }],
  repos: [],
  counts: { unread_timeline: 1, running_tasks: 0, running_subagents: 0 },
  transcript: {
    latest_agent_message: sampleMd,
    timeline: [{ id: "t1", step_index: 1, kind: "agent", title: "msg", body: sampleMd, unread: true }],
    running_tasks: [],
  },
  subagents: [],
  git: {},
  local_gpu: {},
  fleet: { ok: true, nodes: {} },
};
ctx.window.sidecar = {
  conversationId: "sess-1",
  fetch: async (_url, opts) => {
    const body = JSON.parse(opts.body);
    if (body.name === "poll_local_state") {
      return { ok: true, status: 200, json: async () => snap, text: async () => JSON.stringify(snap) };
    }
    if (body.name === "report_perf") {
      const contentHtml = getEl("content").innerHTML;
      if (!contentHtml.includes('<table class="md-table">')) {
        console.error("Missing rendered valid table");
        process.exit(2);
      }
      if (!contentHtml.includes("trailing standalone pipe line at EOF")) {
        console.error("Missing rendered standalone pipe line");
        process.exit(3);
      }
      console.log("OK");
      process.exit(0);
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }), text: async () => "{}" };
  },
};
vm.runInNewContext(bundle, ctx, { filename: "sidecar.js" });
"""
        with tempfile.TemporaryDirectory() as td:
            bundle_path = Path(td) / "bundle.js"
            bundle_path.write_text(bundle, encoding="utf-8")
            env = dict(os.environ, RP_SAMPLE_MD=sample_md, RP_BUNDLE_PATH=str(bundle_path))
            proc = subprocess.run(
                [node, "-e", harness],
                env=env,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"sidecar render failed/hung: rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}",
            )
            self.assertIn("OK", proc.stdout)

if __name__ == "__main__":
    unittest.main()
