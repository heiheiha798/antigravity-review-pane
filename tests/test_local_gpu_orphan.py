from __future__ import annotations

import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from server.local_gpu import (
    DEFAULT_REGISTRY_PATH,
    LocalGPUManager,
    _env_registry_path,
    _is_hold_worker_cmdline_for_gpu,
    _open_pidfd,
    _pid_uid,
    _pidfd_target_pid,
    _read_pid_cmdline_tokens,
    _read_pid_ppid_state,
    _read_pid_starttime,
    parse_nvidia_smi_apps_csv,
    parse_nvidia_smi_gpus_csv,
)


class _OrphanTestGPUManager(LocalGPUManager):
    """Isolated test double simulating nvidia-smi, /proc metadata, signals, and holder children."""

    def __init__(
        self,
        *,
        gpus_csv: str,
        apps_csv: str = "",
        registry_path: Path | None = None,
        state_path: Path | None = None,
        data_dir: Path | None = None,
        our_uid: int = 1000,
        pid_uids: dict[int, int | None] | None = None,
        pid_ppid_states: dict[int, tuple[int, str] | None] | None = None,
        pid_cmdlines: dict[int, list[str] | None] | None = None,
        pid_starttimes: dict[int, int | None] | None = None,
        alive_pids: set[int] | None = None,
        ignore_sigterm_pids: set[int] | None = None,
        ignore_sigkill_pids: set[int] | None = None,
        on_signal_hook: Any = None,
        pidfd_available: bool = True,
        pidfd_target_override: dict[int, int] | None = None,
        drain_timeout_sec: float = 0.5,
        drain_poll_sec: float = 0.01,
        max_hold_cards: int | None = None,
    ) -> None:
        self.mock_gpus = parse_nvidia_smi_gpus_csv(gpus_csv)
        self.mock_apps = parse_nvidia_smi_apps_csv(apps_csv)
        self.our_uid = our_uid
        self.pid_uids: dict[int, int | None] = dict(pid_uids or {})
        self.pid_ppid_states: dict[int, tuple[int, str] | None] = dict(pid_ppid_states or {})
        self.pid_cmdlines: dict[int, list[str] | None] = dict(pid_cmdlines or {})
        self.pid_starttimes: dict[int, int | None] = dict(pid_starttimes or {})
        for p in set(self.pid_uids) | set(self.pid_ppid_states) | set(self.pid_cmdlines) | set(alive_pids or ()):
            self.pid_starttimes.setdefault(p, 100000 + p)
        self.alive_pids: set[int] = set(alive_pids or ())
        self.ignore_sigterm_pids: set[int] = set(ignore_sigterm_pids or ())
        self.ignore_sigkill_pids: set[int] = set(ignore_sigkill_pids or ())
        self.on_signal_hook = on_signal_hook
        self.pidfd_available = pidfd_available
        self.pidfd_target_override: dict[int, int] = dict(pidfd_target_override or {})
        self._next_pidfd = 5000
        self._pidfd_to_pid: dict[int, int] = {}
        self.closed_pidfds: list[int] = []
        self.signals_sent: list[tuple[int, int]] = []
        self.spawned_calls: list[tuple[int, int]] = []
        self.terminated_pids: list[int] = []
        self.post_reclaim_apps: list[dict[str, Any]] | None = None
        self.post_reclaim_mem_used: dict[int, int] | None = None
        self._next_pid = 900001
        super().__init__(
            max_hold_cards=max_hold_cards,
            cache_ttl_sec=0.0,
            registry_path=registry_path,
            state_path=state_path,
            data_dir=data_dir,
            drain_timeout_sec=drain_timeout_sec,
            drain_poll_sec=drain_poll_sec,
            enable_warm_standby=False,
            enable_watchdog=False,
        )

    def _get_our_uid(self) -> int:
        return self.our_uid

    def _get_pid_uid(self, pid: int) -> int | None:
        return self.pid_uids.get(pid)

    def _get_pid_ppid_state(self, pid: int) -> tuple[int, str] | None:
        return self.pid_ppid_states.get(pid)

    def _get_pid_cmdline_tokens(self, pid: int) -> list[str] | None:
        return self.pid_cmdlines.get(pid)

    def _get_pid_starttime(self, pid: int) -> int | None:
        return self.pid_starttimes.get(pid)

    def _open_pidfd(self, pid: int) -> int | None:
        if not self.pidfd_available or pid not in self.alive_pids:
            return None
        fd = self._next_pidfd
        self._next_pidfd += 1
        self._pidfd_to_pid[fd] = pid
        return fd

    def _get_pidfd_target_pid(self, pidfd: int) -> int | None:
        pid = self._pidfd_to_pid.get(pidfd)
        if pid is None:
            return None
        return self.pidfd_target_override.get(pid, pid)

    def _is_pidfd_alive(self, pidfd: int) -> bool:
        pid = self._pidfd_to_pid.get(pidfd)
        return pid is not None and pid in self.alive_pids

    def _send_signal_pidfd(self, pidfd: int, sig: int) -> bool:
        pid = self._pidfd_to_pid.get(pidfd)
        if pid is None:
            return False
        return self._signal_pid(pid, sig)

    def _close_pidfd(self, pidfd: int) -> None:
        self.closed_pidfds.append(pidfd)
        self._pidfd_to_pid.pop(pidfd, None)

    def _is_owner_pid_alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def _is_holder_alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def _signal_pid(self, pid: int, sig: int) -> bool:
        self.signals_sent.append((pid, int(sig)))
        if self.on_signal_hook is not None:
            self.on_signal_hook(self, pid, sig)
        if pid not in self.alive_pids:
            return False
        if sig == signal.SIGTERM and pid not in self.ignore_sigterm_pids:
            self._remove_mock_pid(pid)
        elif sig == signal.SIGKILL and pid not in self.ignore_sigkill_pids:
            self._remove_mock_pid(pid)
        return True

    def _remove_mock_pid(self, pid: int) -> None:
        self.alive_pids.discard(pid)
        removed_uuids = {a["gpu_uuid"] for a in self.mock_apps if a["pid"] == pid}
        self.mock_apps = [a for a in self.mock_apps if a["pid"] != pid]
        if self.post_reclaim_apps is not None:
            self.mock_apps.extend(self.post_reclaim_apps)
            self.post_reclaim_apps = None
        for g in self.mock_gpus:
            if g["uuid"] in removed_uuids:
                still_used = sum(
                    int(a["used_memory_mib"]) for a in self.mock_apps if a["gpu_uuid"] == g["uuid"]
                )
                if self.post_reclaim_mem_used and g["index"] in self.post_reclaim_mem_used:
                    still_used = self.post_reclaim_mem_used.pop(g["index"])
                g["memory_used_mib"] = still_used
                g["memory_free_mib"] = max(0, g["memory_total_mib"] - still_used)

    def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        gpus_out: list[dict[str, Any]] = []
        apps_out = [dict(a) for a in self.mock_apps]
        for g in self.mock_gpus:
            gd = dict(g)
            entry = self._holders.get(str(gd["index"]))
            if entry and entry.get("pid") in self.alive_pids:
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


def _orphan_cmd(gpu_index: int, mib: int = 20025) -> list[str]:
    return [
        "/usr/bin/python3",
        "-S",
        "-B",
        "-m",
        "server.local_gpu",
        "--hold-worker",
        "--gpu",
        str(gpu_index),
        "--mib",
        str(mib),
        "--control-stdin",
    ]


class TestLocalGPUOrphanHold(unittest.TestCase):
    GPUS_CSV = "\n".join(
        [
            "0, GPU-0000, NVIDIA RTX 4090, 0, 24000, 24576, 0",
            "1, GPU-1111, NVIDIA RTX 4090, 15000, 9576, 24576, 0",
            "2, GPU-2222, NVIDIA RTX 4090, 20025, 4551, 24576, 0",
            "3, GPU-3333, NVIDIA RTX 4090, 1200, 23376, 24576, 0",
        ]
    )

    def test_cmdline_matcher(self) -> None:
        self.assertTrue(_is_hold_worker_cmdline_for_gpu(_orphan_cmd(2), 2))
        self.assertTrue(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--gpu=2"],
                2,
            )
        )
        # Wrong GPU index
        self.assertFalse(_is_hold_worker_cmdline_for_gpu(_orphan_cmd(2), 3))
        # Conflicting --gpu flags
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--gpu", "2", "--gpu", "3"],
                2,
            )
        )
        # Missing --gpu or invalid value
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker"],
                0,
            )
        )
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--gpu", "abc"],
                2,
            )
        )
        # Missing --hold-worker
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--run", "--gpu", "2"],
                2,
            )
        )
        # Flags after -- must be ignored
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--run", "--", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        # Non -m invocations
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/grep", "server.local_gpu", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-c", "server.local_gpu --hold-worker --gpu 2"],
                2,
            )
        )
        # Valid interpreter option variants & hold-worker options
        self.assertTrue(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3.12", "-uSm", "server.local_gpu", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        self.assertTrue(
            _is_hold_worker_cmdline_for_gpu(
                [
                    "/usr/bin/python3",
                    "-W",
                    "ignore",
                    "-m",
                    "server.local_gpu",
                    "--hold-worker",
                    "--gpu",
                    "2",
                    "--mib",
                    "1024",
                    "--ready-file",
                    "/tmp/x.ready",
                ],
                2,
            )
        )
        # Non-python executable or -m after script / -c
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/bin/bash", "-m", "server.local_gpu", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "train.py", "-m", "server.local_gpu", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-c", "pass", "-m", "server.local_gpu", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        # Unknown flag / value-smuggling rejected
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--label", "--hold-worker", "--gpu", "2"],
                2,
            )
        )
        self.assertFalse(
            _is_hold_worker_cmdline_for_gpu(
                ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--ready-file", "--gpu", "2"],
                2,
            )
        )
        self.assertFalse(_is_hold_worker_cmdline_for_gpu([], 2))
        self.assertFalse(_is_hold_worker_cmdline_for_gpu(None, 2))

    def test_detects_single_and_multiple_same_user_ppid1_orphans_visible(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apps_csv = "\n".join(
                [
                    "GPU-2222, 4242, /usr/bin/python3, 20025",
                    "GPU-1111, 5151, /usr/bin/python3, 7500",
                    "GPU-1111, 5152, /usr/bin/python3, 7500",
                ]
            )
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv=apps_csv,
                registry_path=Path(td) / "holders.json",
                our_uid=1000,
                pid_uids={4242: 1000, 5151: 1000, 5152: 1000},
                pid_ppid_states={4242: (1, "S"), 5151: (1, "S"), 5152: (1, "S")},
                pid_cmdlines={
                    4242: _orphan_cmd(2, 20025),
                    5151: _orphan_cmd(1, 7500),
                    5152: _orphan_cmd(1, 7500),
                },
                alive_pids={4242, 5151, 5152},
            )
            st = mgr.get_state(force=True)
            self.assertTrue(st["ok"])
            self.assertEqual(st["orphaned_hold_count"], 2)
            # Only GPU 3 (memory-only busy with no apps) remains hidden other_busy.
            self.assertEqual(st["hidden_busy_count"], 1)
            self.assertEqual(st["idle_count"], 1)
            self.assertEqual(st["managed_count"], 0)

            by_idx = {g["index"]: g for g in st["gpus"]}
            self.assertTrue(by_idx[2]["is_orphaned_hold"])
            self.assertFalse(by_idx[2]["is_other_busy"])
            self.assertEqual(by_idx[2]["status"], "orphaned_hold")
            self.assertEqual(by_idx[2]["orphan_hold_pids"], [4242])

            self.assertTrue(by_idx[1]["is_orphaned_hold"])
            self.assertEqual(by_idx[1]["orphan_hold_pids"], [5151, 5152])

            self.assertFalse(by_idx[3]["is_orphaned_hold"])
            self.assertTrue(by_idx[3]["is_other_busy"])
            self.assertEqual(by_idx[3]["orphan_hold_pids"], [])

            visible_indices = [g["index"] for g in st["visible_gpus"]]
            # Orphaned holds appear before idle GPUs and are never silently hidden.
            self.assertEqual(visible_indices, [1, 2, 0])

    def test_negative_controls_never_classified_or_killed(self) -> None:
        cases = [
            (
                "different_uid",
                "GPU-2222, 6001, /usr/bin/python3, 20025",
                {6001: 2000},
                {6001: (1, "S")},
                {6001: _orphan_cmd(2)},
            ),
            (
                "unknown_uid",
                "GPU-2222, 6002, /usr/bin/python3, 20025",
                {6002: None},
                {6002: (1, "S")},
                {6002: _orphan_cmd(2)},
            ),
            (
                "non_hold_worker_cmdline",
                "GPU-2222, 6003, /usr/bin/python3, 20025",
                {6003: 1000},
                {6003: (1, "S")},
                {6003: ["/usr/bin/python3", "train.py", "--gpu", "2"]},
            ),
            (
                "ppid_not_1_active_other_sidecar",
                "GPU-2222, 6004, /usr/bin/python3, 20025",
                {6004: 1000},
                {6004: (55555, "S")},
                {6004: _orphan_cmd(2)},
            ),
            (
                "zombie_process",
                "GPU-2222, 6005, /usr/bin/python3, 20025",
                {6005: 1000},
                {6005: (1, "Z")},
                {6005: _orphan_cmd(2)},
            ),
            (
                "wrong_gpu_flag",
                "GPU-2222, 6006, /usr/bin/python3, 20025",
                {6006: 1000},
                {6006: (1, "S")},
                {6006: _orphan_cmd(3)},
            ),
            (
                "mixed_orphan_and_other_app",
                "GPU-2222, 6007, /usr/bin/python3, 10000\nGPU-2222, 6008, vllm, 10025",
                {6007: 1000, 6008: 1000},
                {6007: (1, "S"), 6008: (1, "S")},
                {6007: _orphan_cmd(2), 6008: ["/usr/bin/python3", "-m", "vllm.entrypoints"]},
            ),
            (
                "mixed_orphan_and_other_user_orphan",
                "GPU-2222, 6009, /usr/bin/python3, 10000\nGPU-2222, 6010, /usr/bin/python3, 10025",
                {6009: 1000, 6010: 2000},
                {6009: (1, "S"), 6010: (1, "S")},
                {6009: _orphan_cmd(2), 6010: _orphan_cmd(2)},
            ),
        ]
        for name, apps_csv, pid_uids, pid_ppid_states, pid_cmdlines in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                all_pids = set(pid_uids.keys())
                mgr = _OrphanTestGPUManager(
                    gpus_csv=self.GPUS_CSV,
                    apps_csv=apps_csv,
                    registry_path=Path(td) / "holders.json",
                    our_uid=1000,
                    pid_uids=pid_uids,
                    pid_ppid_states=pid_ppid_states,
                    pid_cmdlines=pid_cmdlines,
                    alive_pids=all_pids,
                )
                st = mgr.get_state(force=True)
                g2 = next(g for g in st["gpus"] if g["index"] == 2)
                self.assertFalse(g2["is_orphaned_hold"])
                self.assertEqual(g2["orphan_hold_pids"], [])
                self.assertTrue(g2["is_other_busy"])
                self.assertEqual(g2["status"], "other_busy")
                self.assertNotIn(2, [g["index"] for g in st["visible_gpus"]])

                res = mgr.hold_gpu(2)
                self.assertFalse(res["ok"])
                self.assertIn("not idle", res["error"])
                self.assertEqual(mgr.signals_sent, [])
                self.assertEqual(mgr.spawned_calls, [])

        # Memory-only busy GPU with zero compute apps must never be classified or reclaimed.
        with tempfile.TemporaryDirectory() as td:
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="",
                registry_path=Path(td) / "holders.json",
            )
            st = mgr.get_state(force=True)
            g3 = next(g for g in st["gpus"] if g["index"] == 3)
            self.assertFalse(g3["is_orphaned_hold"])
            self.assertTrue(g3["is_other_busy"])
            res = mgr.hold_gpu(3)
            self.assertFalse(res["ok"])
            self.assertEqual(mgr.signals_sent, [])

    def test_tracked_standby_or_managed_pid_never_treated_as_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 7001, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders.json",
                our_uid=1000,
                pid_uids={7001: 1000},
                pid_ppid_states={7001: (1, "S")},
                pid_cmdlines={7001: _orphan_cmd(2)},
                alive_pids={7001},
            )
            fake_proc = mock.Mock(pid=7001)
            mgr._procs[7001] = fake_proc
            st = mgr.get_state(force=True)
            g2 = next(g for g in st["gpus"] if g["index"] == 2)
            self.assertFalse(g2["is_orphaned_hold"])
            self.assertEqual(g2["orphan_hold_pids"], [])
            res = mgr.hold_gpu(2)
            self.assertFalse(res["ok"])
            self.assertEqual(mgr.signals_sent, [])

    def test_hold_gpu_reclaims_orphan_sigterm_and_registers_fresh_holder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "local_gpu_holders.json"
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4242, /usr/bin/python3, 20025",
                registry_path=reg,
                our_uid=1000,
                pid_uids={4242: 1000},
                pid_ppid_states={4242: (1, "S")},
                pid_cmdlines={4242: _orphan_cmd(2, 20025)},
                alive_pids={4242},
            )
            res = mgr.hold_gpu(2, hold_mib=20000)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["reclaimed_orphan_pids"], [4242])
            self.assertEqual(mgr.signals_sent, [(4242, int(signal.SIGTERM))])
            # Verify fresh holder used post-reclaim free VRAM (24576 * 0.85), NOT pre-reclaim 4551 MiB!
            self.assertEqual(res["mib"], 20000)
            self.assertNotEqual(res["pid"], 4242)
            self.assertEqual(mgr.spawned_calls, [(2, 20000)])

            saved = json.loads(reg.read_text(encoding="utf-8"))
            self.assertEqual(saved["holders"]["2"]["pid"], res["pid"])
            self.assertEqual(saved["holders"]["2"]["mib"], 20000)

            g2 = next(g for g in res["state"]["visible_gpus"] if g["index"] == 2)
            self.assertEqual(g2["status"], "held")
            self.assertTrue(g2["is_held"])
            self.assertFalse(g2["is_orphaned_hold"])
            self.assertEqual(g2["orphan_hold_pids"], [])

    def test_hold_gpu_fails_closed_when_pidfd_unavailable_or_mismatched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr_no_fd = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4646, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders1.json",
                our_uid=1000,
                pid_uids={4646: 1000},
                pid_ppid_states={4646: (1, "S")},
                pid_cmdlines={4646: _orphan_cmd(2, 20025)},
                alive_pids={4646},
                pidfd_available=False,
            )
            res = mgr_no_fd.hold_gpu(2)
            self.assertFalse(res["ok"])
            self.assertIn("pidfd unavailable", res["error"])
            self.assertEqual(mgr_no_fd.signals_sent, [])
            self.assertEqual(mgr_no_fd.spawned_calls, [])

            mgr_bad_fd = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4747, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders2.json",
                our_uid=1000,
                pid_uids={4747: 1000},
                pid_ppid_states={4747: (1, "S")},
                pid_cmdlines={4747: _orphan_cmd(2, 20025)},
                alive_pids={4747},
                pidfd_target_override={4747: 99999},
            )
            res2 = mgr_bad_fd.hold_gpu(2)
            self.assertFalse(res2["ok"])
            self.assertIn("pidfd target mismatch", res2["error"])
            self.assertEqual(mgr_bad_fd.signals_sent, [])
            self.assertEqual(mgr_bad_fd.spawned_calls, [])

    def test_starttime_drift_blocks_detection_and_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4848, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders.json",
                our_uid=1000,
                pid_uids={4848: 1000},
                pid_ppid_states={4848: (1, "S")},
                pid_cmdlines={4848: _orphan_cmd(2, 20025)},
                alive_pids={4848},
            )
            calls = [0]

            def _drifting_start(_pid: int) -> int:
                calls[0] += 1
                return 1000 + calls[0]

            mgr._get_pid_starttime = _drifting_start  # type: ignore[method-assign]
            st = mgr.get_state(force=True)
            g2 = next(g for g in st["gpus"] if g["index"] == 2)
            self.assertFalse(g2["is_orphaned_hold"])
            self.assertEqual(g2["orphan_hold_pids"], [])

    def test_hold_gpu_escalates_sigkill_after_sigterm_wait(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "local_gpu_holders.json"
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4343, /usr/bin/python3, 20025",
                registry_path=reg,
                our_uid=1000,
                pid_uids={4343: 1000},
                pid_ppid_states={4343: (1, "S")},
                pid_cmdlines={4343: _orphan_cmd(2, 20025)},
                alive_pids={4343},
                ignore_sigterm_pids={4343},
            )
            # Speed up test while verifying real escalation sequence via _reclaim_orphan_hold_pids
            orig_reclaim = mgr._reclaim_orphan_hold_pids

            def _fast_reclaim(*args: Any, **kwargs: Any) -> tuple[bool, list[int], str]:
                kwargs["term_wait_sec"] = 0.08
                kwargs["kill_wait_sec"] = 0.2
                return orig_reclaim(*args, **kwargs)

            mgr._reclaim_orphan_hold_pids = _fast_reclaim  # type: ignore[method-assign]
            res = mgr.hold_gpu(2, hold_mib=16000)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["reclaimed_orphan_pids"], [4343])
            self.assertEqual(
                mgr.signals_sent,
                [(4343, int(signal.SIGTERM)), (4343, int(signal.SIGKILL))],
            )
            self.assertEqual(mgr.spawned_calls, [(2, 16000)])

    def test_hold_gpu_refuses_sigkill_if_pid_identity_changes_mid_reclaim(self) -> None:
        def _mutate_identity(m: _OrphanTestGPUManager, pid: int, sig: int) -> None:
            if sig == signal.SIGTERM:
                # Simulate PID being reused by an unrelated process before SIGKILL
                m.pid_cmdlines[pid] = ["/usr/bin/python3", "important_job.py"]

        with tempfile.TemporaryDirectory() as td:
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4444, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders.json",
                our_uid=1000,
                pid_uids={4444: 1000},
                pid_ppid_states={4444: (1, "S")},
                pid_cmdlines={4444: _orphan_cmd(2, 20025)},
                alive_pids={4444},
                ignore_sigterm_pids={4444},
                on_signal_hook=_mutate_identity,
            )
            orig_reclaim = mgr._reclaim_orphan_hold_pids

            def _fast_reclaim(*args: Any, **kwargs: Any) -> tuple[bool, list[int], str]:
                kwargs["term_wait_sec"] = 0.05
                kwargs["kill_wait_sec"] = 0.1
                return orig_reclaim(*args, **kwargs)

            mgr._reclaim_orphan_hold_pids = _fast_reclaim  # type: ignore[method-assign]
            res = mgr.hold_gpu(2)
            self.assertFalse(res["ok"])
            self.assertIn("Refused to SIGKILL", res["error"])
            self.assertEqual(mgr.signals_sent, [(4444, int(signal.SIGTERM))])
            self.assertEqual(mgr.spawned_calls, [])

    def test_hold_gpu_fails_closed_if_foreign_app_appears_after_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _OrphanTestGPUManager(
                gpus_csv=self.GPUS_CSV,
                apps_csv="GPU-2222, 4545, /usr/bin/python3, 20025",
                registry_path=Path(td) / "holders.json",
                our_uid=1000,
                pid_uids={4545: 1000, 9999: 2000},
                pid_ppid_states={4545: (1, "S"), 9999: (8888, "S")},
                pid_cmdlines={4545: _orphan_cmd(2, 20025), 9999: ["/usr/bin/python3", "other.py"]},
                alive_pids={4545, 9999},
            )
            mgr.post_reclaim_apps = [
                {
                    "gpu_uuid": "GPU-2222",
                    "pid": 9999,
                    "process_name": "/usr/bin/python3",
                    "used_memory_mib": 12000,
                }
            ]
            res = mgr.hold_gpu(2)
            self.assertFalse(res["ok"])
            self.assertIn("not idle after reclaiming", res["error"])
            self.assertEqual(mgr.signals_sent, [(4545, int(signal.SIGTERM))])
            self.assertEqual(mgr.spawned_calls, [])

    def test_state_path_data_dir_and_env_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            state_file = base / "custom_state" / "my_holders.json"
            mgr_state = _OrphanTestGPUManager(gpus_csv=self.GPUS_CSV, state_path=state_file)
            self.assertEqual(mgr_state._registry_path, state_file)
            self.assertEqual(mgr_state._ready_dir, state_file.parent)
            res = mgr_state.hold_gpu(0, hold_mib=1024)
            self.assertTrue(res["ok"])
            self.assertTrue(state_file.exists())

            data_dir = base / "isolated_data"
            mgr_data = _OrphanTestGPUManager(gpus_csv=self.GPUS_CSV, data_dir=data_dir)
            self.assertEqual(mgr_data._registry_path, data_dir / "local_gpu_holders.json")
            self.assertEqual(mgr_data._ready_dir, data_dir)

            with self.assertRaises(ValueError):
                LocalGPUManager(
                    registry_path=base / "a.json",
                    state_path=base / "b.json",
                    enable_watchdog=False,
                )

            # _spawn_holder_process must create ready files under self._ready_dir, never global review-pane-data.
            ready_dirs_seen: list[str] = []
            orig_mkstemp = tempfile.mkstemp

            def _capture_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
                ready_dirs_seen.append(str(kwargs.get("dir", "")))
                return orig_mkstemp(*args, **kwargs)

            fake_proc = mock.Mock(pid=777777, stdin=None, stdout=None, stderr=None)
            fake_proc.poll.return_value = 1
            with (
                mock.patch("server.local_gpu.tempfile.mkstemp", side_effect=_capture_mkstemp),
                mock.patch("server.local_gpu.subprocess.Popen", return_value=fake_proc),
            ):
                with self.assertRaises(RuntimeError):
                    mgr_data._spawn_holder_process(0, 1024, control_stdin=False)
            self.assertEqual(ready_dirs_seen, [str(data_dir)])
            self.assertNotIn("review-pane-data", ready_dirs_seen[0])

            # Env resolution: REVIEW_PANE_DATA_DIR isolates registry; explicit REVIEW_PANE_LOCAL_GPU_REGISTRY overrides.
            env_data = base / "env_data"
            env_reg = base / "env_override" / "holders.json"
            with mock.patch.dict(os.environ, {"REVIEW_PANE_DATA_DIR": str(env_data)}, clear=False):
                os.environ.pop("REVIEW_PANE_LOCAL_GPU_REGISTRY", None)
                self.assertEqual(_env_registry_path(), env_data / "local_gpu_holders.json")
            with mock.patch.dict(
                os.environ,
                {
                    "REVIEW_PANE_DATA_DIR": str(env_data),
                    "REVIEW_PANE_LOCAL_GPU_REGISTRY": str(env_reg),
                },
                clear=False,
            ):
                self.assertEqual(_env_registry_path(), env_reg)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("REVIEW_PANE_DATA_DIR", None)
                os.environ.pop("REVIEW_PANE_LOCAL_GPU_REGISTRY", None)
                self.assertEqual(_env_registry_path(), DEFAULT_REGISTRY_PATH)

    def test_proc_helpers_sanity(self) -> None:
        my_pid = os.getpid()
        self.assertEqual(_pid_uid(my_pid), os.getuid())
        stat_info = _read_pid_ppid_state(my_pid)
        self.assertIsNotNone(stat_info)
        start_ts = _read_pid_starttime(my_pid)
        self.assertIsNotNone(start_ts)
        fd = _open_pidfd(my_pid)
        self.assertIsNotNone(fd)
        assert fd is not None
        try:
            self.assertEqual(_pidfd_target_pid(fd), my_pid)
        finally:
            os.close(fd)
        tokens = _read_pid_cmdline_tokens(my_pid)
        self.assertIsNotNone(tokens)
        self.assertGreater(len(tokens or []), 0)
        self.assertIsNone(_read_pid_cmdline_tokens(-1))
        self.assertIsNone(_read_pid_cmdline_tokens(0))


if __name__ == "__main__":
    unittest.main()
