"""Unit tests for Colab SSH-first telemetry/keepalive (#45) and local_gpu FIFO queue (#44)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from server import colab_info
from server.fleet_ssh import (
    build_colab_ssh_command,
    build_colab_ssh_options,
    build_ssh_base_argv,
    build_ssh_options,
)
from server.local_gpu import LocalGPUManager


class _MockFIFOGPUManager(LocalGPUManager):
    """Minimal in-memory LocalGPUManager for deterministic FIFO waiter testing."""

    def __init__(
        self,
        *,
        registry_path: Path,
        gpu_indices: tuple[int, ...] = (2, 3),
        waiter_reservation_sec: float = 0.5,
        enable_watchdog: bool = False,
    ) -> None:
        self.mock_gpus = [
            {
                "index": idx,
                "uuid": f"GPU-MOCK-{idx}",
                "name": "NVIDIA L4",
                "memory_total_mib": 24576,
                "memory_used_mib": 0,
                "memory_free_mib": 24576,
                "utilization_gpu": 0,
                "pci_bus_id": f"0000:0{idx}:00.0",
                "numa_node": 0,
            }
            for idx in gpu_indices
        ]
        self.mock_apps: list[dict] = []
        self._alive_pids: set[int] = {os.getpid()}
        self._next_holder_pid = 80000
        super().__init__(
            registry_path=registry_path,
            cache_ttl_sec=0.0,
            enable_warm_standby=False,
            enable_watchdog=enable_watchdog,
            watchdog_interval_sec=0.05,
            drain_timeout_sec=0.05,
            drain_poll_sec=0.01,
            inline_rehold_wait_sec=0.05,
            rehold_wait_timeout_sec=0.5,
            waiter_reservation_sec=waiter_reservation_sec,
        )

    def _get_raw_smi(self, *, force: bool = False):  # type: ignore[override]
        return True, [dict(g) for g in self.mock_gpus], [dict(a) for a in self.mock_apps], ""

    def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:  # type: ignore[override]
        self._next_holder_pid += 1
        pid = self._next_holder_pid
        self._alive_pids.add(pid)
        return pid, hold_mib

    def _is_holder_alive(self, pid: int) -> bool:  # type: ignore[override]
        return pid in self._alive_pids

    def _terminate_holder(self, pid: int) -> None:  # type: ignore[override]
        self._alive_pids.discard(pid)

    def _is_owner_pid_alive(self, pid: int) -> bool:  # type: ignore[override]
        return pid in self._alive_pids

    def mark_pid_alive(self, pid: int) -> None:
        self._alive_pids.add(pid)

    def mark_pid_dead(self, pid: int) -> None:
        self._alive_pids.discard(pid)


class TestColabSSHKeepaliveHardening(unittest.TestCase):
    def test_colab_ssh_options_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl_dir = Path(td) / "ctrl"
            opts = build_colab_ssh_options(
                "/usr/local/bin/colab",
                "colab-l4",
                "/tmp/id_ed25519_colab",
                "/tmp/id_ed25519_colab.pub",
            )
            self.assertIn("ServerAliveInterval=15", opts)
            self.assertIn("ServerAliveCountMax=3", opts)
            self.assertIn("TCPKeepAlive=yes", opts)
            self.assertIn("ConnectTimeout=15", opts)
            self.assertTrue(any(o.startswith("ProxyCommand=") and "--proxy-mode" in o for o in opts))

            # Merging into build_ssh_options must not duplicate single-valued flags
            # and preserves caller's explicit ConnectTimeout=20 (OpenSSH first-match-wins).
            argv = build_ssh_base_argv(
                "root@colab-l4",
                control_dir=ctrl_dir,
                connect_timeout_sec=20,
                ssh_bin="/usr/bin/ssh",
                extra_ssh_options=opts,
            )
            opt_vals = [argv[i + 1] for i in range(len(argv) - 1) if argv[i] == "-o"]
            for key in ("ServerAliveInterval", "ServerAliveCountMax", "TCPKeepAlive", "ConnectTimeout", "ProxyCommand"):
                matches = [v for v in opt_vals if v.lower().startswith(f"{key.lower()}=")]
                self.assertEqual(len(matches), 1, f"duplicate option {key}: {opt_vals}")
            self.assertIn("ConnectTimeout=20", opt_vals)
            self.assertIn("TCPKeepAlive=yes", opt_vals)

            # build_ssh_options also includes TCPKeepAlive=yes without duplicates
            base_opts = build_ssh_options(control_dir=ctrl_dir, extra_ssh_options=["-o", "TCPKeepAlive=no"])
            base_vals = [base_opts[i + 1] for i in range(len(base_opts) - 1) if base_opts[i] == "-o"]
            tcp_matches = [v for v in base_vals if v.lower().startswith("tcpkeepalive=")]
            self.assertEqual(tcp_matches, ["TCPKeepAlive=yes"])

            # Standalone probe command uses ServerAliveInterval=15, CountMax=2, ConnectTimeout=10, BatchMode=yes
            probe_argv = build_colab_ssh_command(
                "/usr/local/bin/colab",
                "colab-l4",
                "/tmp/id_ed25519_colab",
                "/tmp/id_ed25519_colab.pub",
                remote_command="python3 -",
                config_path="/tmp/custom-cfg/sessions.json",
                extra_ssh_options=["-o", "ConnectTimeout=7", "-o", "ServerAliveInterval 20"],
            )
            probe_vals = [probe_argv[i + 1] for i in range(len(probe_argv) - 1) if probe_argv[i] == "-o"]
            self.assertIn("BatchMode=yes", probe_vals)
            self.assertIn("ControlMaster=no", probe_vals)
            self.assertIn("ServerAliveInterval 20", probe_vals)
            self.assertNotIn("ServerAliveInterval=15", probe_vals)
            self.assertIn("ServerAliveCountMax=2", probe_vals)
            self.assertIn("TCPKeepAlive=yes", probe_vals)
            self.assertIn("ConnectTimeout=7", probe_vals)
            self.assertNotIn("ConnectTimeout=10", probe_vals)
            self.assertTrue(any("--config /tmp/custom-cfg/sessions.json" in v for v in probe_vals))
            self.assertEqual(probe_argv[-2:], ["root@colab-l4", "python3 -"])


class TestColabSSHFirstTelemetryAndKeepalive(unittest.TestCase):
    _TEL_PAYLOAD = json.dumps(
        {
            "keepalive": True,
            "gpu_utilization": 42,
            "gpu_memory_used_mib": 11200,
            "gpu_memory_total_mib": 23034,
            "active_processes": 1,
            "active_process_summary": "python3(11200M)",
        }
    )

    def _write_session(self, cfg: Path, name: str = "colab-l4", endpoint: str = "m-s-l4") -> None:
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "sessions.json").write_text(
            json.dumps({name: {"name": name, "endpoint": endpoint, "status": "active", "accelerator": "L4"}}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        colab_info.clear_colab_telemetry()

    def test_probe_prefers_ssh_when_keypair_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "cfg"
            lock_dir = root / "locks"
            self._write_session(cfg)

            ssh_proc = mock.MagicMock()
            ssh_proc.pid = 777111
            ssh_proc.returncode = 0
            ssh_proc.communicate.return_value = (f"__RP_COLAB_TEL__:{self._TEL_PAYLOAD}\n", "")

            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch(
                    "server.colab_info.resolve_colab_ssh_identity",
                    return_value=("/tmp/id_ed25519_colab", "/tmp/id_ed25519_colab.pub"),
                ),
                mock.patch("server.colab_info.subprocess.Popen", return_value=ssh_proc) as popen_mock,
            ):
                res = colab_info.probe_colab_sessions_telemetry("colab-l4", config_dir=cfg, lock_dir=lock_dir)

            self.assertTrue(res["ok"], res)
            self.assertEqual(res["probed"], ["colab-l4"])
            self.assertEqual(popen_mock.call_count, 1)
            argv = popen_mock.call_args.args[0]
            self.assertIn("ssh", os.path.basename(argv[0]))
            self.assertIn("ServerAliveInterval=15", argv)
            self.assertIn("ServerAliveCountMax=2", argv)
            self.assertIn("ConnectTimeout=10", argv)
            self.assertIn("BatchMode=yes", argv)
            self.assertTrue(any("--proxy-mode" in tok for tok in argv))
            self.assertTrue(any(f"--config {cfg / 'sessions.json'}" in tok for tok in argv))
            self.assertEqual(popen_mock.call_args.kwargs["env"].get("COLAB_CLI_CONFIG_DIR"), str(cfg))
            cached = colab_info.get_cached_colab_telemetry("colab-l4")
            self.assertIsNotNone(cached)
            self.assertEqual(cached["gpu_memory_used_mib"], 11200)

    def test_keepalive_detects_post_connect_cpu_downgrade_over_ssh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "cfg"
            self._write_session(cfg)
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            colab_info.record_colab_telemetry(
                "colab-l4",
                {"gpu_memory_used_mib": 8192, "gpu_utilization": 50},
                endpoint="m-s-l4",
            )

            ssh_proc = mock.MagicMock()
            ssh_proc.pid = 777199
            ssh_proc.returncode = 0

            def _downgrade_on_ssh(*_args, **_kwargs):
                # Simulate `colab ssh --proxy-mode` replacing the expired L4 with a CPU runtime
                (cfg / "sessions.json").write_text(
                    json.dumps(
                        {"colab-l4": {"name": "colab-l4", "endpoint": "m-s-cpu", "status": "active", "accelerator": "NONE"}}
                    ),
                    encoding="utf-8",
                )
                return (f"__RP_COLAB_TEL__:{self._TEL_PAYLOAD}\n", "")

            ssh_proc.communicate.side_effect = _downgrade_on_ssh
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch(
                    "server.colab_info.resolve_colab_ssh_identity",
                    return_value=("/tmp/id_ed25519_colab", "/tmp/id_ed25519_colab.pub"),
                ),
                mock.patch("server.colab_info.subprocess.Popen", return_value=ssh_proc),
            ):
                st = ka.tick_once(now=1_750_000_000.0)
            self.assertEqual(st["sessions"]["colab-l4"]["last_status"], "expired")
            self.assertIn("colab_session_downgraded_to_cpu", st["sessions"]["colab-l4"]["last_error"])
            self.assertIsNone(colab_info.get_cached_colab_telemetry("colab-l4"))

    def test_probe_falls_back_to_exec_when_ssh_fails_and_preserves_cache_on_transient_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "cfg"
            lock_dir = root / "locks"
            self._write_session(cfg)
            colab_info.record_colab_telemetry(
                "colab-l4",
                {"gpu_memory_used_mib": 9000, "gpu_utilization": 30},
                endpoint="m-s-l4",
            )

            ssh_fail = mock.MagicMock()
            ssh_fail.pid = 777201
            ssh_fail.returncode = 255
            ssh_fail.communicate.return_value = ("", "kex_exchange_identification: Connection closed\n")

            exec_lost = mock.MagicMock()
            exec_lost.pid = 777202
            exec_lost.returncode = 1
            exec_lost.communicate.return_value = ("", "RuntimeError: Connection was lost.\n")

            exec_ok = mock.MagicMock()
            exec_ok.pid = 777203
            exec_ok.returncode = 0
            exec_ok.communicate.return_value = (f"__RP_COLAB_TEL__:{self._TEL_PAYLOAD}\n", "")

            # Case 1: SSH fails -> exec hits transient Connection was lost -> retry succeeds
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch(
                    "server.colab_info.resolve_colab_ssh_identity",
                    return_value=("/tmp/id_ed25519_colab", "/tmp/id_ed25519_colab.pub"),
                ),
                mock.patch("server.colab_info.time.sleep"),
                mock.patch(
                    "server.colab_info.subprocess.Popen",
                    side_effect=[ssh_fail, exec_lost, exec_ok],
                ) as popen_mock,
            ):
                res = colab_info.probe_colab_sessions_telemetry("colab-l4", config_dir=cfg, lock_dir=lock_dir)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["probed"], ["colab-l4"])
            self.assertEqual(popen_mock.call_count, 3)
            self.assertEqual(popen_mock.call_args_list[1].args[0][1:3], ["--config", str(cfg / "sessions.json")])
            self.assertIn("exec", popen_mock.call_args_list[1].args[0])

            # Case 2: Both exec attempts hit Connection was lost -> cached telemetry is NOT cleared
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                mock.patch("server.colab_info.time.sleep"),
                mock.patch("server.colab_info.subprocess.Popen", side_effect=[exec_lost, exec_lost]),
            ):
                res2 = colab_info.probe_colab_sessions_telemetry("colab-l4", config_dir=cfg, lock_dir=lock_dir)
            self.assertFalse(res2["ok"])
            self.assertIn("colab-l4", res2["errors"])
            cached = colab_info.get_cached_colab_telemetry("colab-l4")
            self.assertIsNotNone(cached, "transient Connection was lost must not prune cached telemetry")

    def test_keepalive_prefers_ssh_and_backs_off_on_transient_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "cfg"
            self._write_session(cfg)
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)

            # 1) SSH-first keepalive succeeds without calling colab exec
            ssh_ok = mock.MagicMock()
            ssh_ok.pid = 777301
            ssh_ok.returncode = 0
            ssh_ok.communicate.return_value = (f"__RP_COLAB_TEL__:{self._TEL_PAYLOAD}\n", "")
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch(
                    "server.colab_info.resolve_colab_ssh_identity",
                    return_value=("/tmp/id_ed25519_colab", "/tmp/id_ed25519_colab.pub"),
                ),
                mock.patch("server.colab_info.subprocess.Popen", return_value=ssh_ok) as popen_mock,
            ):
                st = ka.tick_once(now=1_750_000_000.0)
            self.assertEqual(popen_mock.call_count, 1)
            self.assertIn("ssh", os.path.basename(popen_mock.call_args.args[0][0]))
            self.assertEqual(st["sessions"]["colab-l4"]["last_status"], "ok")
            self.assertEqual(st["sessions"]["colab-l4"]["transport"], "ssh")
            self.assertEqual(st["sessions"]["colab-l4"]["ping_count"], 1)

            # 2) Later transient Connection was lost preserves ping_count/telemetry and applies backoff
            exec_lost = mock.MagicMock()
            exec_lost.pid = 777302
            exec_lost.returncode = 1
            exec_lost.communicate.return_value = ("", "RuntimeError: Connection was lost.\n")
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                mock.patch("server.colab_info.subprocess.Popen", return_value=exec_lost),
            ):
                st2 = ka.tick_once(now=1_750_000_300.0)
            sess2 = st2["sessions"]["colab-l4"]
            self.assertNotEqual(sess2["last_status"], "expired")
            self.assertEqual(sess2["ping_count"], 1)
            self.assertEqual(sess2["last_ping_at"], 1_750_000_000.0)
            self.assertIsNotNone(colab_info.get_cached_colab_telemetry("colab-l4", now=1_750_000_300.0))
            self.assertGreater(ka._retry_after["colab-l4"], 1_750_000_300.0)

            # 3) Timeout also preserves healthy session state and applies bounded backoff
            timeout_proc = mock.MagicMock()
            timeout_proc.pid = 777303
            timeout_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd="colab", timeout=45.0)
            with (
                mock.patch("server.colab_info.resolve_colab_bin", return_value="/usr/local/bin/colab"),
                mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                mock.patch("server.colab_info.subprocess.Popen", return_value=timeout_proc),
                mock.patch("server.colab_info._reap_colab_exec_timeout") as reap_mock,
            ):
                st3 = ka.tick_once(now=1_750_000_400.0)
            reap_mock.assert_called_once()
            self.assertNotEqual(st3["sessions"]["colab-l4"]["last_status"], "expired")
            self.assertEqual(st3["sessions"]["colab-l4"]["ping_count"], 1)
            self.assertIsNotNone(colab_info.get_cached_colab_telemetry("colab-l4", now=1_750_000_400.0))


class TestLocalGPUFIFOReservationQueue(unittest.TestCase):
    def test_older_waiter_beats_newly_arriving_caller_during_reservation_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockFIFOGPUManager(
                registry_path=Path(td) / "holders.json",
                gpu_indices=(2,),
                waiter_reservation_sec=2.0,
            )
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="initial-hold", gpu_index=2)["ok"])

                older_pid = 91001
                newer_pid = 91002
                mgr.mark_pid_alive(older_pid)
                mgr.mark_pid_alive(newer_pid)

                # Older waiter completes one short poll and enters its bounded reservation window.
                poll1 = mgr.acquire_lease(
                    lease_id="older-job",
                    gpu_index=2,
                    owner_pid=older_pid,
                    label="older-job",
                    waiter_id="waiter-older",
                    wait_sec=0.05,
                )
                self.assertFalse(poll1["ok"])
                self.assertEqual(poll1["reason"], "timeout")
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)

                # Release GPU 2 while older waiter is between long-polls!
                self.assertTrue(mgr.release_lease("initial-hold")["ok"])

                # A brand-new non-waiting caller at t=0 MUST NOT steal GPU 2 ahead of older waiter.
                steal_nowait = mgr.acquire_lease(
                    lease_id="steal-nowait",
                    gpu_index=2,
                    owner_pid=newer_pid,
                    label="steal-nowait",
                    wait_sec=0.0,
                )
                self.assertFalse(steal_nowait["ok"])
                self.assertEqual(steal_nowait["reason"], "busy")
                self.assertEqual(steal_nowait.get("reserved_for_waiter"), "waiter-older")

                # A brand-new wildcard caller at t=0 also MUST NOT steal reserved GPU 2.
                steal_wild = mgr.acquire_lease(
                    lease_id="steal-wild",
                    gpu_index=None,
                    owner_pid=newer_pid,
                    label="steal-wild",
                    wait_sec=0.0,
                )
                self.assertFalse(steal_wild["ok"])
                self.assertEqual(steal_wild["reason"], "busy")
                self.assertEqual(steal_wild.get("reserved_for_waiter"), "waiter-older")

                # A brand-new waiting caller queues behind older waiter and cannot jump ahead.
                results: dict[str, dict] = {}
                t_new = threading.Thread(
                    target=lambda: results.__setitem__(
                        "newer",
                        mgr.acquire_lease(
                            lease_id="newer-job",
                            gpu_index=2,
                            owner_pid=newer_pid,
                            label="newer-job",
                            waiter_id="waiter-newer",
                            wait_sec=3.0,
                        ),
                    ),
                    daemon=True,
                )
                t_new.start()
                time.sleep(0.08)
                self.assertTrue(t_new.is_alive(), "newer waiter jumped ahead of reserved older waiter")
                self.assertNotIn("newer", results)

                # Older waiter re-polls and immediately claims GPU 2.
                win = mgr.acquire_lease(
                    lease_id="older-job",
                    gpu_index=2,
                    owner_pid=older_pid,
                    label="older-job",
                    waiter_id="waiter-older",
                    wait_sec=0.2,
                )
                self.assertTrue(win["ok"], win)
                self.assertEqual(win["gpu_index"], 2)
                self.assertEqual(win["lease_id"], "older-job")

                # Once older waiter releases, newer waiter acquires next.
                self.assertTrue(mgr.release_lease("older-job")["ok"])
                t_new.join(timeout=2.0)
                self.assertFalse(t_new.is_alive())
                self.assertTrue(results["newer"]["ok"])
                self.assertEqual(results["newer"]["lease_id"], "newer-job")
            finally:
                mgr.stop_watchdog()

    def test_dead_head_of_line_waiter_pruned_immediately_and_next_acquires(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockFIFOGPUManager(
                registry_path=Path(td) / "holders.json",
                gpu_indices=(2,),
                waiter_reservation_sec=5.0,
            )
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="busy", gpu_index=2)["ok"])

                dead_pid = 92001
                next_pid = 92002
                mgr.mark_pid_alive(dead_pid)
                mgr.mark_pid_alive(next_pid)

                r1 = mgr.acquire_lease(
                    lease_id="dead-hol",
                    gpu_index=2,
                    owner_pid=dead_pid,
                    waiter_id="waiter-dead",
                    wait_sec=0.05,
                )
                self.assertFalse(r1["ok"])
                self.assertEqual(r1["reason"], "timeout")

                # Dead head-of-line waiter crashes before GPU becomes free.
                mgr.mark_pid_dead(dead_pid)
                self.assertTrue(mgr.release_lease("busy")["ok"])

                # Next waiter must acquire immediately without waiting 5s for reservation expiry.
                t0 = time.monotonic()
                r2 = mgr.acquire_lease(
                    lease_id="next-job",
                    gpu_index=2,
                    owner_pid=next_pid,
                    waiter_id="waiter-next",
                    wait_sec=0.5,
                )
                elapsed = time.monotonic() - t0
                self.assertTrue(r2["ok"], r2)
                self.assertEqual(r2["gpu_index"], 2)
                self.assertLess(elapsed, 0.4)
            finally:
                mgr.stop_watchdog()

    def test_expired_reservation_unblocks_next_waiter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockFIFOGPUManager(
                registry_path=Path(td) / "holders.json",
                gpu_indices=(2,),
                waiter_reservation_sec=0.15,
            )
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="busy", gpu_index=2)["ok"])

                ghost_pid = 93001
                next_pid = 93002
                mgr.mark_pid_alive(ghost_pid)
                mgr.mark_pid_alive(next_pid)

                r1 = mgr.acquire_lease(
                    lease_id="ghost-hol",
                    gpu_index=2,
                    owner_pid=ghost_pid,
                    waiter_id="waiter-ghost",
                    wait_sec=0.05,
                )
                self.assertFalse(r1["ok"])
                self.assertEqual(r1["reason"], "timeout")
                self.assertTrue(mgr.release_lease("busy")["ok"])

                # Next waiter blocks only until ghost waiter's 0.15s reservation expires.
                t0 = time.monotonic()
                r2 = mgr.acquire_lease(
                    lease_id="next-after-expire",
                    gpu_index=2,
                    owner_pid=next_pid,
                    waiter_id="waiter-next-2",
                    wait_sec=2.0,
                )
                elapsed = time.monotonic() - t0
                self.assertTrue(r2["ok"], r2)
                self.assertGreaterEqual(elapsed, 0.1)
                self.assertLess(elapsed, 1.0)
            finally:
                mgr.stop_watchdog()

    def test_cancel_waiter_clears_history_and_reservation_and_history_ttl_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _MockFIFOGPUManager(
                registry_path=Path(td) / "holders.json",
                gpu_indices=(2,),
                waiter_reservation_sec=0.5,
            )
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="busy", gpu_index=2)["ok"])
                pid = 94001
                mgr.mark_pid_alive(pid)
                r1 = mgr.acquire_lease(
                    lease_id="job-cancel",
                    gpu_index=2,
                    owner_pid=pid,
                    waiter_id="w-cancel",
                    wait_sec=0.05,
                )
                self.assertFalse(r1["ok"])
                self.assertIn("w-cancel", mgr._waiter_reservations)
                self.assertIn("w-cancel", mgr._waiter_enqueued_history)

                mgr.cancel_waiter("w-cancel")
                self.assertNotIn("w-cancel", mgr._waiter_reservations)
                self.assertNotIn("w-cancel", mgr._waiter_enqueued_history)

                # Abandoned history entries expire after history TTL.
                mgr._waiter_enqueued_history["w-stale"] = (1.0, 1.0, 99, time.monotonic() - 120.0)
                with mgr._lock:
                    mgr._prune_dead_waiters_locked(notify=False)
                self.assertNotIn("w-stale", mgr._waiter_enqueued_history)
            finally:
                mgr.stop_watchdog()


if __name__ == "__main__":
    unittest.main()
