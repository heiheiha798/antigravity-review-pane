from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest import mock

import server.local_gpu as lg
from server.fleet import FleetManager, FleetValidationError


class _IdleWatchMockManager(lg.LocalGPUManager):
    def __init__(
        self,
        *,
        registry_path: Path,
        idle_lease_warn_sec: float = 30.0,
        idle_lease_mem_mib: int = 512,
        idle_lease_poll_sec: float = 0.05,
        enable_watchdog: bool = False,
    ) -> None:
        self.gpu_mem_mib = 109
        self.gpu_util = 0
        self.alive_pids: set[int] = set()
        self.terminated_pids: list[int] = []
        self._next_pid = 820000
        super().__init__(
            default_hold_mib=16384,
            cache_ttl_sec=0.0,
            registry_path=registry_path,
            idle_lease_warn_sec=idle_lease_warn_sec,
            idle_lease_mem_mib=idle_lease_mem_mib,
            idle_lease_poll_sec=idle_lease_poll_sec,
            enable_watchdog=enable_watchdog,
        )

    def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        return (
            True,
            [
                {
                    "index": 2,
                    "uuid": "GPU-22222222-2222-2222-2222-222222222222",
                    "name": "NVIDIA Mock GPU",
                    "pci_bus_id": "0000:03:00.0",
                    "numa_node": 0,
                    "memory_used_mib": self.gpu_mem_mib,
                    "memory_free_mib": max(0, 24576 - self.gpu_mem_mib),
                    "memory_total_mib": 24576,
                    "utilization_gpu": self.gpu_util,
                }
            ],
            [],
            "",
        )

    def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
        self._next_pid += 1
        pid = self._next_pid
        self.alive_pids.add(pid)
        return pid, hold_mib

    def _is_holder_alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def _is_owner_pid_alive(self, pid: int) -> bool:
        return True

    def _is_holder_controllable(self, pid: int) -> bool:
        return False

    def _terminate_holder(self, pid: int) -> None:
        self.alive_pids.discard(pid)
        self.terminated_pids.append(pid)

    def _ensure_standby_holder_locked(self, gpu_index: int) -> None:
        return None


class BuildOutsideLeaseGuardTests(unittest.TestCase):
    def test_detect_build_commands(self) -> None:
        cases = [
            (["python3", "scripts/dev/build.py", "--unit", "u1"], "build.py"),
            (["./scripts/dev/build.py"], "build.py"),
            (["cmake", "-B", "build"], "cmake"),
            (["ninja", "-C", "build"], "ninja"),
            (["make", "-j8"], "make"),
            (["nvcc", "kernel.cu"], "nvcc"),
            (["pip", "install", "-e", "."], "pip install"),
            (["python3", "-m", "pip", "install", "torch"], "pip install"),
            (["git", "checkout", "HEAD~1"], "git checkout"),
            (["git", "-C", "/repo", "switch", "main"], "git switch"),
            (["env", "FOO=1", "taskset", "-c", "0-3", "python3", "scripts/dev/build.py"], "build.py"),
            (["taskset", "-c", "0-3", "cc", "kernel.c"], "cc"),
            (["sudo", "-u", "root", "make", "-j4"], "make"),
            (["time", "-f", "%e", "cmake", "-B", "build"], "cmake"),
            (["env", "-S", "python3 scripts/dev/build.py"], "build.py"),
            (["timeout", "--", "5", "ninja", "-C", "build"], "ninja"),
            (["python3", "-mpip", "install", "-e", "."], "pip install"),
            (["python3", "-mbuild"], "python -m build"),
            (["uv", "run", "python3", "scripts/dev/build.py"], "build.py"),
            (["uv", "run", "--with", "numpy", "python3", "scripts/dev/build.py"], "build.py"),
            (["chrt", "-f", "10", "make", "-j4"], "make"),
            (["sudo", "--user", "root", "make", "-j4"], "make"),
            (["numactl", "--cpunodebind=0", "--membind=0", "--", "make", "-j"], "make"),
            (["bash", "--norc", "-c", "cmake -B build"], "cmake"),
            (["bash", "-o", "pipefail", "-c", "make -j4"], "make"),
            (["bash", "-c", "python run.py & make"], "make"),
            (["bash", "-c", "if true; then cmake -B build; fi"], "cmake"),
            (["bash", "-c", "git checkout abc && python3 scripts/dev/build.py && python3 run.py"], "git checkout"),
            (["sh", "-c", "cd /repo && ninja -C build"], "ninja"),
        ]
        for cmd, expected in cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(lg.detect_build_command_in_lease(cmd), expected)

    def test_allows_non_build_commands(self) -> None:
        cases = [
            ["python3", "scripts/run_bridgemoe.py", "--mode", "ar"],
            ["python3", "scripts/run_bridgemoe.py", "--label", "build.py"],
            ["python3", "-c", "print('cmake ninja build.py')"],
            ["git", "status"],
            ["pytest", "tests/dev/test_build.py"],
            ["bash", "-c", "echo 'remember build.py' && python3 run.py"],
            ["bash", "-c", "export FOO=1; python3 run.py"],
            ["command", "-v", "cmake"],
            ["bash", "-c", "# cmake -B build\npython3 run.py"],
            ["bash", "-c", "python3 run.py # note && make"],
        ]
        for cmd in cases:
            with self.subTest(cmd=cmd):
                self.assertIsNone(lg.detect_build_command_in_lease(cmd))

    def test_run_with_lease_rejects_build_before_sidecar(self) -> None:
        args = argparse.Namespace(
            url="http://127.0.0.1:9",
            token="tok",
            label="",
            lease_id=None,
            allow_idle=False,
            claim_idle=False,
            no_rehold=False,
            allow_build_in_lease=False,
            gpu=None,
            numa_policy=None,
            workload_class="default",
            numa_bind=None,
            wait=False,
            wait_timeout=0.0,
        )
        err = io.StringIO()
        with (
            mock.patch.object(lg, "_sidecar_post_json") as post_mock,
            redirect_stderr(err),
        ):
            rc = lg._run_with_lease(args, ["bash", "-c", "python3 scripts/dev/build.py"])
        self.assertEqual(rc, 2)
        self.assertIn("Build-Outside-Lease", err.getvalue())
        self.assertIn("--allow-build-in-lease", err.getvalue())
        post_mock.assert_not_called()

        # Escape hatch: --allow-build-in-lease bypasses guard on an otherwise-rejected build command
        with tempfile.TemporaryDirectory() as td:
            fake_build = Path(td) / "build.py"
            fake_build.write_text("print('escaped')\n", encoding="utf-8")
            args.allow_build_in_lease = True
            with (
                mock.patch.object(
                    lg,
                    "_sidecar_post_json",
                    side_effect=[
                        (200, {"ok": True, "lease_id": "l-esc", "gpu_index": 2, "numa_node": 0}),
                        (200, {"ok": True}),
                    ],
                ) as post_esc,
                mock.patch.object(lg.shutil, "which", return_value=""),
            ):
                rc_esc = lg._run_with_lease(args, ["python3", str(fake_build)])
            self.assertEqual(rc_esc, 0)
            self.assertEqual(post_esc.call_count, 2)

    def test_fleet_gpu_exec_rejects_build_and_allows_cpu_build_and_escape_hatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "fleet.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "nodes": {
                            "local-test": {
                                "transport": "local",
                                "gpu_indices": [0],
                                "gpu_mode": "direct",
                                "repo_root": td,
                                "python_bin": "python3",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            mgr = FleetManager(config_path=cfg_path, data_dir=Path(td) / "data", register_colab_hook=False)
            try:
                with self.assertRaises(FleetValidationError) as ctx:
                    mgr.submit_exec(
                        node="local-test",
                        pool="gpu_exec",
                        cmd=["bash", "-c", "git checkout main && python3 scripts/dev/build.py"],
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.reason, "build_in_lease_forbidden")
                self.assertIn("Build-Outside-Lease", str(ctx.exception))

                cpu_res = mgr.submit_exec(
                    node="local-test",
                    pool="cpu_build",
                    cmd=["bash", "-c", "true || cmake --version"],
                )
                self.assertTrue(cpu_res["ok"])

                esc_res = mgr.submit_exec(
                    node="local-test",
                    pool="gpu_exec",
                    cmd=["bash", "-c", "true || git checkout main"],
                    allow_build_in_lease=True,
                )
                self.assertTrue(esc_res["ok"])
            finally:
                mgr.stop()

    def test_idle_lease_watchdog_warns_non_destructively_and_clears_on_activity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            mgr = _IdleWatchMockManager(
                registry_path=reg,
                idle_lease_warn_sec=30.0,
                idle_lease_mem_mib=512,
                enable_watchdog=False,
            )
            try:
                acq = mgr.acquire_lease(
                    gpu_index=2,
                    owner_pid=os.getpid(),
                    held_only=False,
                    label="bisect-wrapper",
                )
                self.assertTrue(acq["ok"], acq)
                lid = acq["lease_id"]

                # Sample 1: t=100 -> idle starts, no warning yet
                _, raw_gpus, _, _ = mgr._query_nvidia_smi()
                err = io.StringIO()
                with redirect_stderr(err):
                    emitted = mgr._evaluate_idle_leases(raw_gpus, now_mono=100.0)
                self.assertEqual(emitted, [])
                self.assertEqual(err.getvalue(), "")

                # Sample 2: t=125 -> 25s <= 30s, still no warning
                with redirect_stderr(err):
                    emitted = mgr._evaluate_idle_leases(raw_gpus, now_mono=125.0)
                self.assertEqual(emitted, [])
                self.assertIsNone(mgr._leases[lid].get("idle_lease_warning"))

                # Sample 3: t=131 -> 31s > 30s, emits structured warning & attaches telemetry
                with redirect_stderr(err):
                    emitted = mgr._evaluate_idle_leases(raw_gpus, now_mono=131.0)
                self.assertEqual(len(emitted), 1)
                self.assertIn("[local-gpu] IDLE_LEASE_WARNING ", err.getvalue())
                self.assertTrue(mgr._leases[lid]["idle_lease_warning"]["active"])
                # Non-destructive: lease remains active and nothing terminated!
                self.assertIn(lid, mgr._leases)
                self.assertEqual(mgr.terminated_pids, [])
                state = mgr.get_state(force=True)
                gpu2 = next(g for g in state["gpus"] if g["index"] == 2)
                self.assertTrue(gpu2["is_leased"])
                self.assertTrue(gpu2["lease"]["idle_lease_warning"]["active"])
                self.assertTrue(gpu2["holder"]["idle_lease_warning"]["active"])

                # Sample 4: t=145 -> still idle, does NOT spam stderr again
                err2 = io.StringIO()
                with redirect_stderr(err2):
                    emitted2 = mgr._evaluate_idle_leases(raw_gpus, now_mono=145.0)
                self.assertEqual(emitted2, [])
                self.assertEqual(err2.getvalue(), "")

                # Sample 5: GPU becomes active (2048 MiB, 85% util) -> warning clears
                mgr.gpu_mem_mib = 2048
                mgr.gpu_util = 85
                _, active_gpus, _, _ = mgr._query_nvidia_smi()
                mgr._evaluate_idle_leases(active_gpus, now_mono=150.0)
                self.assertIsNone(mgr._leases[lid].get("idle_lease_warning"))
                self.assertNotIn(lid, mgr._lease_idle_since)

                # Sample 6: Sentinel holds 1024 MiB (total 1133 MiB, 0% util, with a live idle user CUDA app)
                # -> idle_lease_warning MUST subtract sentinel_mib and still detect idle lease!
                mgr._leases[lid]["handoff_sentinel_pid"] = 777777
                mgr._leases[lid]["handoff_sentinel_mib"] = 1024
                mgr.gpu_mem_mib = 1133
                mgr.gpu_util = 0
                _, sent_gpus, _, _ = mgr._query_nvidia_smi()
                sent_apps = [
                    {
                        "gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222",
                        "pid": 777777,
                        "process_name": "python3",
                        "used_memory_mib": 1024,
                    },
                    {
                        "gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222",
                        "pid": 888888,
                        "process_name": "python3",
                        "used_memory_mib": 109,
                    },
                ]
                mgr._evaluate_idle_leases(sent_gpus, raw_apps=sent_apps, now_mono=200.0)
                err3 = io.StringIO()
                with redirect_stderr(err3):
                    emitted3 = mgr._evaluate_idle_leases(sent_gpus, raw_apps=sent_apps, now_mono=231.0)
                self.assertEqual(len(emitted3), 1)
                self.assertEqual(emitted3[0]["memory_used_mib"], 109)
                self.assertEqual(emitted3[0]["sentinel_mib"], 1024)
                self.assertIn("[local-gpu] IDLE_LEASE_WARNING ", err3.getvalue())
            finally:
                mgr.stop_watchdog()

    def test_rearm_idle_lease_sentinel_during_inter_subprocess_gap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "holders.json"
            mgr = _IdleWatchMockManager(
                registry_path=reg,
                idle_lease_warn_sec=30.0,
                idle_lease_mem_mib=512,
                enable_watchdog=False,
            )
            try:
                acq = mgr.acquire_lease(
                    gpu_index=2,
                    owner_pid=os.getpid(),
                    held_only=False,
                    claim_idle=True,
                    rehold_on_release=True,
                    label="multi-cell-bench",
                )
                self.assertTrue(acq["ok"], acq)
                lid = acq["lease_id"]
                self.assertIsNone(mgr._leases[lid].get("handoff_sentinel_pid"))

                class _FakeStandby:
                    pid = 999123

                    def poll(self) -> int | None:
                        return None

                standby = _FakeStandby()
                mgr._standby_procs[2] = standby  # type: ignore[assignment]
                sent_cmds: list[str] = []

                def _fake_send(proc: Any, cmd: str, *, timeout_sec: float = 5.0) -> tuple[bool, int, str]:
                    sent_cmds.append(cmd)
                    return True, 4096, ""

                with mock.patch.object(mgr, "_send_proc_command", side_effect=_fake_send):
                    # Active app present -> must NOT re-arm yet
                    mgr.gpu_mem_mib = 4096
                    mgr.gpu_util = 40
                    _, busy_gpus, _, _ = mgr._query_nvidia_smi()
                    busy_apps = [
                        {
                            "gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222",
                            "pid": 555001,
                            "process_name": "python3",
                            "used_memory_mib": 4096,
                        }
                    ]
                    mgr._rearm_idle_lease_sentinels(
                        busy_gpus, busy_apps, [(lid, 2, "GPU-22222222-2222-2222-2222-222222222222", 16384)]
                    )
                    self.assertEqual(sent_cmds, [])
                    self.assertIsNone(mgr._leases[lid].get("handoff_sentinel_pid"))

                    # Inter-subprocess gap: 0 apps, 109 MiB, 0% util -> MUST re-arm immediately
                    mgr.gpu_mem_mib = 109
                    mgr.gpu_util = 0
                    _, idle_gpus, _, _ = mgr._query_nvidia_smi()
                    mgr._rearm_idle_lease_sentinels(
                        idle_gpus, [], [(lid, 2, "GPU-22222222-2222-2222-2222-222222222222", 16384)]
                    )
                    self.assertEqual(sent_cmds, ["HOLD 4096"])
                    self.assertEqual(mgr._leases[lid]["handoff_sentinel_pid"], 999123)
                    self.assertEqual(mgr._leases[lid]["handoff_sentinel_mib"], 4096)
                    self.assertIn(999123, mgr._procs)
                    self.assertNotIn(2, mgr._standby_procs)
            finally:
                mgr.stop_watchdog()

    def test_build_run_child_launch_exports_sentinel_pid_and_env_override(self) -> None:
        env, _cmd = lg._build_run_child_launch(
            ["python3", "run.py"],
            gpu_index=3,
            lease_id="l-1",
            numa_node=0,
            numactl_bin="",
            sentinel_pid=54321,
        )
        self.assertEqual(env["AGY_GPU_SENTINEL_PID"], "54321")
        env2, _cmd2 = lg._build_run_child_launch(
            ["python3", "run.py"],
            gpu_index=3,
            lease_id="l-1",
            numa_node=0,
            numactl_bin="",
            sentinel_pid=None,
        )
        self.assertNotIn("AGY_GPU_SENTINEL_PID", env2)
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {lg.ENV_HANDOFF_SENTINEL_MIB: "2048"}
        ):
            mgr = _IdleWatchMockManager(registry_path=Path(td) / "h.json", enable_watchdog=False)
            self.assertEqual(mgr.handoff_sentinel_mib, 2048)
            self.assertLessEqual(mgr.handoff_poll_sec, 0.05)


if __name__ == "__main__":
    unittest.main()
