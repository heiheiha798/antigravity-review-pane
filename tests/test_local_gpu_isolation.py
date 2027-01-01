from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import server.local_gpu as lg
from server.local_gpu import (
    ENV_ALLOW_UNHELD_GPU_WHEN_HELD,
    LocalGPUManager,
    _run_with_lease,
    parse_nvidia_smi_apps_csv,
    parse_nvidia_smi_gpus_csv,
)
from server.sidecar_http import create_sidecar_server


class _IsolationMockGPUManager(LocalGPUManager):
    """In-memory mock GPU manager with configurable PCIe NUMA topology."""

    def __init__(
        self,
        *,
        gpus_csv: str,
        numa_by_gpu: dict[int, int | None],
        registry_path: Path,
        max_hold_cards: int | None = None,
    ) -> None:
        self.mock_gpus = parse_nvidia_smi_gpus_csv(gpus_csv)
        for g in self.mock_gpus:
            idx = int(g["index"])
            nn = numa_by_gpu.get(idx)
            g["numa_node"] = nn
            g["pci_bus_id"] = f"0000:{idx + 1:02x}:00.0" if nn is not None else ""
        self.mock_apps = parse_nvidia_smi_apps_csv("")
        self.alive_pids: set[int] = set()
        self.spawned_calls: list[tuple[int, int]] = []
        self.terminated_pids: list[int] = []
        self._next_pid = 910000
        super().__init__(
            default_hold_mib=16384,
            max_hold_cards=max_hold_cards,
            cache_ttl_sec=0.0,
            registry_path=registry_path,
            inline_rehold_wait_sec=0.05,
        )

    def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
        gpus_out: list[dict[str, Any]] = []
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
        self._next_pid += 1
        pid = self._next_pid
        self.alive_pids.add(pid)
        self.spawned_calls.append((gpu_index, hold_mib))
        return pid, hold_mib

    def _is_holder_alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def _is_holder_controllable(self, pid: int) -> bool:
        return False

    def _terminate_holder(self, pid: int) -> None:
        self.alive_pids.discard(pid)
        self.terminated_pids.append(pid)

    def _ensure_standby_holder_locked(self, gpu_index: int) -> None:
        return None


# GPU layout modeled on the gpu4 incident:
#   GPU 1: NUMA 0 (unheld idle)
#   GPU 2: NUMA 0 (user held)
#   GPU 3: NUMA 1 (unheld idle)
#   GPU 4: NUMA 2 (unheld idle, disjoint NUMA)
#   GPU 5: NUMA 0 (unheld idle)
#   GPU 7: NUMA 1 (user held)
_INCIDENT_GPUS_CSV = "\n".join(
    [
        "1, GPU-1111, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:01:00.0",
        "2, GPU-2222, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:02:00.0",
        "3, GPU-3333, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:03:00.0",
        "4, GPU-4444, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:04:00.0",
        "5, GPU-5555, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:05:00.0",
        "7, GPU-7777, NVIDIA GeForce RTX 4090, 0, 24000, 24564, 0, 0000:07:00.0",
    ]
)
_INCIDENT_NUMA = {1: 0, 2: 0, 3: 1, 4: 2, 5: 0, 7: 1}


def _cli_args(**overrides: Any) -> argparse.Namespace:
    defaults: dict[str, Any] = {
        "run": True,
        "hold_worker": False,
        "control_stdin": False,
        "standby": False,
        "gpu": None,
        "mib": 49152,
        "ready_file": None,
        "label": "isolation-test",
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


class TestLocalGPUIsolation(unittest.TestCase):
    def _post_acquire(
        self, port: int, token: str, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        opener = build_opener(ProxyHandler({}))
        req = Request(
            f"http://127.0.0.1:{port}/api/gpu/local/acquire",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Sidecar-Token": token},
            method="POST",
        )
        try:
            with opener.open(req, timeout=5) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                return int(exc.code), json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def test_allow_idle_rejected_on_unheld_gpu_when_other_gpus_held(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            httpd = create_sidecar_server(port=0, ui_token="iso-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # Hold GPU 2 (NUMA 0) and GPU 7 (NUMA 1), and lease both to reproduce the incident.
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.hold_gpu(7)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="held-2", gpu_index=2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="held-7", gpu_index=7)["ok"])

                # 1) Direct manager call: --allow-idle on unheld GPU 1 MUST fail closed.
                direct = mgr.acquire_lease(lease_id="rogue-1", gpu_index=1, held_only=False)
                self.assertFalse(direct["ok"])
                self.assertEqual(direct["reason"], "unheld_gpu_denied")
                self.assertEqual(direct["held_gpus"], [2, 7])
                self.assertIn("--wait", direct["error"])
                self.assertIn("2", direct["error"])
                self.assertIn("7", direct["error"])

                # 2) Auto-select with allow_idle MUST also fail closed instead of grabbing GPU 1/3/4/5.
                auto = mgr.acquire_lease(lease_id="rogue-auto", held_only=False)
                self.assertFalse(auto["ok"])
                self.assertEqual(auto["reason"], "unheld_gpu_denied")
                self.assertEqual(auto["held_gpus"], [2, 7])

                # 3) claim_idle cannot bypass held-GPU boundary when max_hold_cards is None.
                claim = mgr.acquire_lease(
                    lease_id="rogue-claim", gpu_index=4, held_only=False, claim_idle=True
                )
                self.assertFalse(claim["ok"])
                self.assertEqual(claim["reason"], "unheld_gpu_denied")

                # 4) Sidecar HTTP /api/gpu/local/acquire returns 403 unheld_gpu_denied.
                status, body = self._post_acquire(
                    port,
                    "iso-tok",
                    {"lease_id": "http-rogue-1", "gpu_index": 1, "allow_idle": True},
                )
                self.assertEqual(status, 403)
                self.assertFalse(body["ok"])
                self.assertEqual(body["reason"], "unheld_gpu_denied")
                self.assertIn("2, 7", body["error"])

                # 5) CLI _run_with_lease with --allow-idle --gpu 1 (--wait) fails fast with exit code 2.
                stderr_buf = io.StringIO()
                with redirect_stderr(stderr_buf):
                    rc = _run_with_lease(
                        _cli_args(
                            gpu=1,
                            allow_idle=True,
                            wait=True,
                            wait_timeout=5.0,
                            url=f"http://127.0.0.1:{port}",
                            token="iso-tok",
                        ),
                        ["echo", "should-not-run"],
                    )
                self.assertEqual(rc, 2)
                self.assertIn("unheld_gpu_denied", stderr_buf.getvalue())
                self.assertIn("--wait", stderr_buf.getvalue())

                # 6) Disjoint-NUMA unheld GPU 4 is also blocked by held-GPU boundary without operator env.
                status4, body4 = self._post_acquire(
                    port,
                    "iso-tok",
                    {"lease_id": "http-rogue-4", "gpu_index": 4, "allow_idle": True},
                )
                self.assertEqual(status4, 403)
                self.assertEqual(body4["reason"], "unheld_gpu_denied")

                # 7) With operator-only env var, disjoint NUMA 2 (GPU 4) is allowed,
                #    but same-NUMA GPU 1 (NUMA 0) is STILL rejected by same-NUMA conflict guard!
                with mock.patch.dict(os.environ, {ENV_ALLOW_UNHELD_GPU_WHEN_HELD: "1"}):
                    numa_blk = mgr.acquire_lease(lease_id="op-numa-blk", gpu_index=1, held_only=False)
                    self.assertFalse(numa_blk["ok"])
                    self.assertEqual(numa_blk["reason"], "numa_conflict")
                    self.assertIn("gpu 1 shares NUMA 0", numa_blk["error"])
                    self.assertIn("gpu 2", numa_blk["error"])

                    disjoint_ok = mgr.acquire_lease(lease_id="op-disjoint", gpu_index=4, held_only=False)
                    self.assertTrue(disjoint_ok["ok"], disjoint_ok)
                    self.assertEqual(disjoint_ok["gpu_index"], 4)
                    self.assertFalse(disjoint_ok["rehold_on_release"])
                    self.assertTrue(mgr.release_lease("op-disjoint")["ok"])
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_cli_precheck_blocks_even_against_older_sidecar(self) -> None:
        fake_state = {
            "ok": True,
            "gpus": [
                {"index": 1, "is_held": False, "is_idle": True, "is_leased": False, "numa_node": 0},
                {"index": 2, "is_held": True, "is_idle": False, "is_leased": False, "numa_node": 0},
                {"index": 7, "is_held": False, "is_idle": False, "is_leased": True, "numa_node": 1, "lease": {"was_held": True}},
            ],
            "leases": [{"gpu_index": 7, "was_held": True, "numa_node": 1}],
            "pending_reholds": [],
        }
        post_called = False

        def _fake_post(*_args: Any, **_kwargs: Any) -> tuple[int, dict[str, Any]]:
            nonlocal post_called
            post_called = True
            return 200, {"ok": True, "lease_id": "should-not-happen", "gpu_index": 1}

        stderr_buf = io.StringIO()
        with (
            mock.patch.object(lg, "_sidecar_get_json", return_value=(200, fake_state)),
            mock.patch.object(lg, "_sidecar_post_json", side_effect=_fake_post),
            mock.patch.dict(os.environ, {}, clear=False),
            redirect_stderr(stderr_buf),
        ):
            os.environ.pop(ENV_ALLOW_UNHELD_GPU_WHEN_HELD, None)
            rc = _run_with_lease(
                _cli_args(
                    gpu=1,
                    allow_idle=True,
                    url="http://127.0.0.1:9999",
                    token="old-tok",
                ),
                ["echo", "must-not-run"],
            )
        self.assertEqual(rc, 2)
        self.assertFalse(post_called, "CLI pre-check should block before calling older sidecar")
        self.assertIn("unheld_gpu_denied", stderr_buf.getvalue())
        self.assertIn("2, 7", stderr_buf.getvalue())

    def test_allow_idle_allowed_only_when_zero_held_and_blocks_same_numa_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            httpd = create_sidecar_server(port=0, ui_token="zero-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # 0 GPUs held -> allow_idle on GPU 3 (NUMA 1) succeeds.
                st1, b1 = self._post_acquire(
                    port,
                    "zero-tok",
                    {"lease_id": "unheld-3", "gpu_index": 3, "allow_idle": True},
                )
                self.assertEqual(st1, 200, b1)
                self.assertTrue(b1["ok"])
                self.assertEqual(b1["gpu_index"], 3)
                self.assertFalse(b1["rehold_on_release"])

                # 0 GPUs held -> allow_idle on GPU 1 (NUMA 0, opposite NUMA) succeeds.
                st2, b2 = self._post_acquire(
                    port,
                    "zero-tok",
                    {"lease_id": "unheld-1", "gpu_index": 1, "allow_idle": True},
                )
                self.assertEqual(st2, 200, b2)
                self.assertTrue(b2["ok"])
                self.assertEqual(b2["gpu_index"], 1)

                # Same-NUMA GPU 5 (NUMA 0) MUST be rejected because GPU 1 is actively leased on NUMA 0.
                st3, b3 = self._post_acquire(
                    port,
                    "zero-tok",
                    {"lease_id": "unheld-5-conflict", "gpu_index": 5, "allow_idle": True},
                )
                self.assertEqual(st3, 409)
                self.assertFalse(b3["ok"])
                self.assertEqual(b3["reason"], "numa_conflict")
                self.assertIn("gpu 5 shares NUMA 0 with leased gpu 1", b3["error"])

                # Auto-select skips NUMA 0 (1, 2, 5) and NUMA 1 (3, 7), picks disjoint NUMA 2 (GPU 4).
                auto_ok = mgr.acquire_lease(lease_id="unheld-auto", held_only=False)
                self.assertTrue(auto_ok["ok"], auto_ok)
                self.assertEqual(auto_ok["gpu_index"], 4)

                # All remaining idle GPUs (2, 5, 7) conflict with leased NUMA 0 or NUMA 1.
                auto_blk = mgr.acquire_lease(lease_id="unheld-auto-blk", held_only=False)
                self.assertFalse(auto_blk["ok"])
                self.assertEqual(auto_blk["reason"], "numa_conflict")
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_held_gpus_wait_queue_works_seamlessly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.hold_gpu(7)["ok"])

                # Lease both held GPUs
                self.assertTrue(mgr.acquire_lease(lease_id="run-2a", gpu_index=2)["ok"])
                self.assertTrue(mgr.acquire_lease(lease_id="run-7a", gpu_index=7)["ok"])

                # Queued waiters for held GPUs 2 and 7 succeed once released
                results: dict[str, dict[str, Any]] = {}

                def _wait_gpu(key: str, gpu_idx: int) -> None:
                    results[key] = mgr.acquire_lease(
                        lease_id=f"wait-{key}",
                        gpu_index=gpu_idx,
                        held_only=True,
                        wait_sec=3.0,
                    )

                t2 = threading.Thread(target=_wait_gpu, args=("2b", 2), daemon=True)
                t7 = threading.Thread(target=_wait_gpu, args=("7b", 7), daemon=True)
                t2.start()
                t7.start()
                time.sleep(0.05)

                self.assertTrue(mgr.release_lease("run-2a")["ok"])
                self.assertTrue(mgr.release_lease("run-7a")["ok"])
                t2.join(timeout=2.0)
                t7.join(timeout=2.0)

                self.assertFalse(t2.is_alive())
                self.assertFalse(t7.is_alive())
                self.assertTrue(results["2b"]["ok"], results["2b"])
                self.assertEqual(results["2b"]["gpu_index"], 2)
                self.assertTrue(results["2b"]["was_held"])
                self.assertTrue(results["7b"]["ok"], results["7b"])
                self.assertEqual(results["7b"]["gpu_index"], 7)
                self.assertTrue(results["7b"]["was_held"])
            finally:
                mgr.stop_watchdog()

    def test_pending_rehold_blocks_unheld_allow_idle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                mgr._pending_reholds["2"] = {
                    "gpu_index": 2,
                    "uuid": "GPU-2222",
                    "hold_mib": 49152,
                    "lease_id": "prev-2",
                    "label": "draining",
                    "created_at": "2026-12-25T00:00:00Z",
                    "deadline_at": "2026-12-25T00:02:00Z",
                    "deadline_monotonic": time.monotonic() + 120.0,
                    "reason": "draining_same_uid",
                    "numa_node": 0,
                    "pci_bus_id": "0000:02:00.0",
                }
                res = mgr.acquire_lease(lease_id="rogue-during-rehold", gpu_index=4, held_only=False)
                self.assertFalse(res["ok"])
                self.assertEqual(res["reason"], "unheld_gpu_denied")
                self.assertEqual(res["held_gpus"], [2])
            finally:
                mgr.stop_watchdog()

    def test_claim_idle_with_max_hold_cards_still_returns_403_when_real_gpus_held(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
                max_hold_cards=2,
            )
            httpd = create_sidecar_server(port=0, ui_token="cap-tok", gpu_manager=mgr)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                self.assertTrue(mgr.hold_gpu(2)["ok"])
                self.assertTrue(mgr.hold_gpu(7)["ok"])
                st, body = self._post_acquire(
                    port,
                    "cap-tok",
                    {"lease_id": "claim-rogue", "gpu_index": 1, "claim_idle": True},
                )
                self.assertEqual(st, 403, body)
                self.assertEqual(body["reason"], "unheld_gpu_denied")
                self.assertEqual(body["held_gpus"], [2, 7])
            finally:
                mgr.stop_watchdog()
                httpd.shutdown()
                httpd.server_close()

    def test_cli_precheck_fails_closed_on_state_error_and_rejects_abbreviations(self) -> None:
        stderr_buf = io.StringIO()
        with (
            mock.patch.object(lg, "_sidecar_get_json", return_value=(500, {"ok": False})),
            redirect_stderr(stderr_buf),
        ):
            rc = _run_with_lease(
                _cli_args(
                    gpu=1,
                    allow_idle=True,
                    url="http://127.0.0.1:9999",
                    token="old-tok",
                ),
                ["echo", "must-not-run"],
            )
        self.assertEqual(rc, 2)
        self.assertIn("state_check_failed", stderr_buf.getvalue())

        # local_gpu parser must reject abbreviated flags like --allow-i
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                lg._main(["--run", "--allow-i", "--gpu", "1", "--", "true"])
        self.assertEqual(ctx.exception.code, 2)

        # CLI auto-select precheck must reject when 0 GPUs held and all idle GPUs conflict on NUMA
        conflict_state = {
            "ok": True,
            "gpus": [
                {"index": 1, "is_held": False, "is_idle": False, "is_leased": True, "numa_node": 0},
                {"index": 5, "is_held": False, "is_idle": True, "is_leased": False, "numa_node": 0},
            ],
            "leases": [{"gpu_index": 1, "was_held": False, "numa_node": 0}],
            "pending_reholds": [],
        }
        err_auto = io.StringIO()
        with (
            mock.patch.object(lg, "_sidecar_get_json", return_value=(200, conflict_state)),
            redirect_stderr(err_auto),
        ):
            rc_auto = _run_with_lease(
                _cli_args(
                    gpu=None,
                    allow_idle=True,
                    url="http://127.0.0.1:9999",
                    token="old-tok",
                ),
                ["echo", "must-not-run"],
            )
        self.assertEqual(rc_auto, 2)
        self.assertIn("numa_conflict", err_auto.getvalue())

        # CLI auto-select precheck must reject when free held GPU is NUMA-blocked by active lease
        # (so older sidecar cannot fall through to disjoint unheld idle GPU 4).
        numa_blocked_held = {
            "ok": True,
            "gpus": [
                {"index": 2, "is_held": True, "is_idle": False, "is_leased": False, "numa_node": 0},
                {"index": 5, "is_held": False, "is_idle": False, "is_leased": True, "numa_node": 0, "lease": {"was_held": True}},
                {"index": 4, "is_held": False, "is_idle": True, "is_leased": False, "numa_node": 2},
            ],
            "leases": [{"gpu_index": 5, "was_held": True, "numa_node": 0, "workload_class": "default"}],
            "pending_reholds": [],
        }
        err_blocked_held = io.StringIO()
        with (
            mock.patch.object(lg, "_sidecar_get_json", return_value=(200, numa_blocked_held)),
            redirect_stderr(err_blocked_held),
        ):
            rc_bh = _run_with_lease(
                _cli_args(
                    gpu=None,
                    allow_idle=True,
                    numa_policy="one-per-numa",
                    url="http://127.0.0.1:9999",
                    token="old-tok",
                ),
                ["echo", "must-not-run"],
            )
        self.assertEqual(rc_bh, 2)
        self.assertIn("unheld_gpu_denied", err_blocked_held.getvalue())

        # Server-reported allow_unheld_when_held=False overrides CLI env=1; missing field defaults False.
        with (
            mock.patch.object(lg, "_sidecar_get_json", return_value=(200, numa_blocked_held)),
            mock.patch.dict(os.environ, {ENV_ALLOW_UNHELD_GPU_WHEN_HELD: "1"}),
            redirect_stderr(io.StringIO()),
        ):
            rc_cli_env = _run_with_lease(
                _cli_args(
                    gpu=4,
                    allow_idle=True,
                    url="http://127.0.0.1:9999",
                    token="old-tok",
                ),
                ["echo", "must-not-run"],
            )
        self.assertEqual(rc_cli_env, 2)

        # Server-reported allow_unheld_when_held=True passes CLI precheck even with CLI env unset.
        server_override_state = dict(numa_blocked_held, allow_unheld_when_held=True)
        self.assertIsNone(
            lg._check_allow_idle_state_precheck(server_override_state, 4, numa_policy="any")
        )

    def test_explicit_gpu_wait_fails_fast_on_unheld_idle_and_expired_pending_rehold(self) -> None:
        # 1. Explicit --gpu 7 --wait fails fast immediately when GPU 7 is unheld idle.
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                t0 = time.monotonic()
                res = mgr.acquire_lease(
                    lease_id="unheld-7",
                    gpu_index=7,
                    label="wait-unheld-7",
                    held_only=True,
                    wait_sec=5.0,
                )
                elapsed = time.monotonic() - t0
                self.assertFalse(res["ok"])
                self.assertEqual(res["reason"], "no_held_gpu")
                self.assertTrue(res.get("unheld_idle"))
                self.assertEqual(res.get("gpu_index"), 7)
                self.assertIn("wait-for-hold", res["error"])
                self.assertLess(elapsed, 0.5)
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)
            finally:
                mgr.stop_watchdog()

        # 2. Waiter queued while GPU 7 is pending_rehold wakes & fails fast once pending_rehold expires.
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                gpu7 = next(g for g in mgr.mock_gpus if g["index"] == 7)
                gpu7_uuid = str(gpu7["uuid"])
                now_mono = time.monotonic()
                mgr._pending_reholds["7"] = {
                    "gpu_index": 7,
                    "uuid": gpu7_uuid,
                    "hold_mib": 1024,
                    "lease_id": "prev-7",
                    "label": "prev-job",
                    "created_at": "2026-12-26T13:00:00Z",
                    "deadline_at": "2026-12-26T13:01:00Z",
                    "deadline_epoch": time.time() - 1.0,
                    "deadline_monotonic": now_mono - 1.0,
                    "reason": "draining_same_uid",
                }
                result_box: dict[str, Any] = {}

                def _wait_gpu7() -> None:
                    result_box["res"] = mgr.acquire_lease(
                        lease_id="wait-expiring-7",
                        gpu_index=7,
                        label="issue-41-job",
                        held_only=True,
                        wait_sec=5.0,
                    )

                th = threading.Thread(target=_wait_gpu7, daemon=True)
                th.start()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.get_state(force=True)["waiter_count"] == 0:
                    time.sleep(0.02)
                st_waiting = mgr.get_state(force=True)
                self.assertEqual(st_waiting["waiter_count"], 1)
                self.assertEqual(st_waiting["waiters"][0]["waiting_reason"], "busy")
                self.assertEqual(st_waiting["waiters"][0]["gpu_index"], 7)

                # Simulate pending_rehold expiry while the same-UID stray process is STILL occupying GPU 7.
                stray_pid = 999123
                busy_gpu7 = dict(gpu7)
                busy_gpu7["memory_used_mib"] = 2048
                busy_apps = [
                    {
                        "gpu_uuid": gpu7_uuid,
                        "pid": stray_pid,
                        "process_name": "stray",
                        "used_memory_mib": 2048,
                    }
                ]
                gpu7["memory_used_mib"] = 2048
                mgr.mock_apps = list(busy_apps)
                with mock.patch.object(mgr, "_get_pid_uid", return_value=os.getuid()):
                    with mgr._lock:
                        done = mgr._process_pending_rehold_locked("7", True, [busy_gpu7], busy_apps, "")
                self.assertTrue(done)
                self.assertNotIn("7", mgr._pending_reholds)
                self.assertNotIn("7", mgr._holders)

                th.join(timeout=2.0)
                self.assertFalse(th.is_alive(), "waiter stayed stuck after pending_rehold expired")
                res = result_box["res"]
                self.assertFalse(res["ok"])
                self.assertEqual(res["reason"], "no_held_gpu")
                self.assertTrue(res.get("unheld"))
                self.assertFalse(res.get("unheld_idle"))
                self.assertEqual(mgr.get_state(force=True)["waiter_count"], 0)
            finally:
                mgr.stop_watchdog()

        # 3. Explicit wait_for_hold=True waits with waiting_reason="no_held_gpu" and wakes on hold_gpu(7).
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                result_box = {}

                def _wait_for_hold_7() -> None:
                    result_box["res"] = mgr.acquire_lease(
                        lease_id="wait-hold-7",
                        gpu_index=7,
                        label="wait-hold-job",
                        held_only=True,
                        wait_for_hold=True,
                        wait_sec=3.0,
                    )

                th = threading.Thread(target=_wait_for_hold_7, daemon=True)
                th.start()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.get_state(force=True)["waiter_count"] == 0:
                    time.sleep(0.02)
                st_w = mgr.get_state(force=True)
                self.assertEqual(st_w["waiter_count"], 1)
                self.assertEqual(st_w["waiters"][0]["waiting_reason"], "no_held_gpu")
                self.assertEqual(st_w["waiters"][0]["gpu_index"], 7)

                self.assertTrue(mgr.hold_gpu(7)["ok"])
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive())
                self.assertTrue(result_box["res"]["ok"])
                self.assertEqual(result_box["res"]["gpu_index"], 7)
            finally:
                mgr.stop_watchdog()

        # 4. Wildcard gpu_index=None with no held GPUs still waits with waiting_reason="no_held_gpu".
        with tempfile.TemporaryDirectory() as td:
            mgr = _IsolationMockGPUManager(
                gpus_csv=_INCIDENT_GPUS_CSV,
                numa_by_gpu=_INCIDENT_NUMA,
                registry_path=Path(td) / "holders.json",
            )
            try:
                result_box = {}

                def _wait_any() -> None:
                    result_box["res"] = mgr.acquire_lease(
                        lease_id="wait-any",
                        gpu_index=None,
                        label="wait-any-job",
                        held_only=True,
                        wait_sec=3.0,
                    )

                th = threading.Thread(target=_wait_any, daemon=True)
                th.start()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.get_state(force=True)["waiter_count"] == 0:
                    time.sleep(0.02)
                st_any = mgr.get_state(force=True)
                self.assertEqual(st_any["waiter_count"], 1)
                self.assertEqual(st_any["waiters"][0]["waiting_reason"], "no_held_gpu")

                self.assertTrue(mgr.hold_gpu(2)["ok"])
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive())
                self.assertTrue(result_box["res"]["ok"])
                self.assertEqual(result_box["res"]["gpu_index"], 2)
            finally:
                mgr.stop_watchdog()

        # 5. CLI _run_with_lease --gpu 7 --wait fails fast on 409 no_held_gpu (even from older sidecar).
        cli_args = argparse.Namespace(
            gpu=7,
            label="cli-unheld-7",
            lease_id=None,
            allow_idle=False,
            claim_idle=False,
            no_rehold=False,
            allow_build_in_lease=True,
            numa_policy=None,
            workload_class="default",
            numa_bind=False,
            wait=True,
            wait_for_hold=False,
            wait_timeout=0.0,
            url="http://127.0.0.1:9999",
            token="tok",
        )
        post_calls: list[dict[str, Any]] = []

        def _fake_post(_url: str, path: str, payload: dict[str, Any], **_kw: Any) -> tuple[int, dict[str, Any]]:
            post_calls.append({"path": path, **payload})
            return (409, {"ok": False, "reason": "no_held_gpu", "error": "GPU 7 is unheld idle"})

        with mock.patch.object(lg, "_sidecar_post_json", side_effect=_fake_post), redirect_stderr(io.StringIO()):
            rc = _run_with_lease(cli_args, ["echo", "hi"])
        self.assertEqual(rc, 2)
        self.assertEqual(len(post_calls), 1)
        self.assertEqual(post_calls[0]["path"], "/api/gpu/local/acquire")

        # 6. CLI _run_with_lease --gpu 7 --wait --wait-for-hold retries until hold arrives.
        cli_args.wait_for_hold = True
        post_calls_retry: list[dict[str, Any]] = []

        def _fake_post_then_ok(_url: str, path: str, payload: dict[str, Any], **_kw: Any) -> tuple[int, dict[str, Any]]:
            post_calls_retry.append({"path": path, **payload})
            if path == "/api/gpu/local/acquire":
                if len([c for c in post_calls_retry if c["path"] == "/api/gpu/local/acquire"]) == 1:
                    return (409, {"ok": False, "reason": "no_held_gpu", "unheld_idle": True, "error": "unheld"})
                return (200, {"ok": True, "lease_id": "cli-lease-7", "gpu_index": 7, "was_held": True})
            return (200, {"ok": True})

        with mock.patch.object(lg, "_sidecar_post_json", side_effect=_fake_post_then_ok), redirect_stderr(io.StringIO()):
            rc2 = _run_with_lease(cli_args, ["true"])
        self.assertEqual(rc2, 0)
        acq_calls = [c for c in post_calls_retry if c["path"] == "/api/gpu/local/acquire"]
        self.assertEqual(len(acq_calls), 2)
        self.assertTrue(acq_calls[0].get("wait_for_hold"))


class TestLocalGPUSub1GiBHold(unittest.TestCase):
    """Tests for allowing holds on GPUs with <1 GiB idle background/display VRAM."""

    def _make_mgr(
        self,
        td: str,
        gpus_csv: str,
        apps_csv: str = "",
        *,
        pid_uids: dict[int, int | None] | None = None,
        pid_starttimes: dict[int, int | None] | None = None,
        our_uid: int = 1000,
        hold_max_existing_mib: int | None = None,
        default_hold_mib: int = 49152,
    ) -> LocalGPUManager:
        mock_gpus = parse_nvidia_smi_gpus_csv(gpus_csv)
        mock_apps = parse_nvidia_smi_apps_csv(apps_csv)
        alive_pids: set[int] = set()
        spawned: list[tuple[int, int]] = []
        terminated: list[int] = []
        next_pid = [930000]
        uids = dict(pid_uids or {})
        starttimes = dict(pid_starttimes or {})

        class _Sub1GMockManager(LocalGPUManager):
            def __init__(self) -> None:
                self.mock_gpus = mock_gpus
                self.mock_apps = mock_apps
                self.alive_pids = alive_pids
                self.spawned_calls = spawned
                self.terminated_pids = terminated
                self.sentinel_pids: dict[int, int] = {}
                self.pid_starttimes = starttimes
                super().__init__(
                    default_hold_mib=default_hold_mib,
                    hold_max_existing_mib=hold_max_existing_mib,
                    cache_ttl_sec=0.0,
                    registry_path=Path(td) / "holders.json",
                    inline_rehold_wait_sec=0.05,
                    rehold_wait_timeout_sec=5.0,
                    drain_timeout_sec=0.1,
                    drain_poll_sec=0.02,
                    watchdog_interval_sec=0.03,
                    pending_rehold_poll_sec=0.02,
                    enable_warm_standby=False,
                )

            def _get_our_uid(self) -> int:
                return our_uid

            def _get_pid_uid(self, pid: int) -> int | None:
                return uids.get(pid)

            def _get_pid_starttime(self, pid: int) -> int | None:
                if pid in self.pid_starttimes:
                    return self.pid_starttimes[pid]
                return None

            def _query_nvidia_smi(self) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
                gpus_out: list[dict[str, Any]] = []
                apps_out = [dict(a) for a in self.mock_apps]
                for g in self.mock_gpus:
                    gd = dict(g)
                    extra_used = 0
                    entry = self._entries.get(str(gd["index"]))
                    if entry and not entry.get("leased_to") and entry.get("pid") in self.alive_pids:
                        held_mib = int(entry["mib"])
                        extra_used += held_mib
                        apps_out.append(
                            {
                                "gpu_uuid": gd["uuid"],
                                "pid": int(entry["pid"]),
                                "process_name": "/usr/bin/python3",
                                "used_memory_mib": held_mib,
                            }
                        )
                    for lid, lease in self._leases.items():
                        spid = lease.get("handoff_sentinel_pid")
                        smib = int(lease.get("handoff_sentinel_mib") or 0)
                        if (
                            int(lease.get("gpu_index", -1)) == int(gd["index"])
                            and isinstance(spid, int)
                            and spid in self.alive_pids
                            and smib > 0
                        ):
                            extra_used += smib
                            apps_out.append(
                                {
                                    "gpu_uuid": gd["uuid"],
                                    "pid": spid,
                                    "process_name": "/usr/bin/python3",
                                    "used_memory_mib": smib,
                                }
                            )
                    if extra_used > 0:
                        gd["memory_used_mib"] = int(gd["memory_used_mib"]) + extra_used
                        gd["memory_free_mib"] = max(0, int(gd["memory_total_mib"]) - int(gd["memory_used_mib"]))
                    gpus_out.append(gd)
                return True, gpus_out, apps_out, ""

            def _spawn_holder(self, gpu_index: int, hold_mib: int) -> tuple[int, int]:
                next_pid[0] += 1
                pid = next_pid[0]
                self.alive_pids.add(pid)
                self.spawned_calls.append((gpu_index, hold_mib))
                return pid, hold_mib

            def _is_holder_alive(self, pid: int) -> bool:
                return pid in self.alive_pids

            def _is_holder_controllable(self, pid: int) -> bool:
                return pid in self.sentinel_pids.values()

            def _send_holder_command(self, pid: int, command: str) -> tuple[bool, int, str]:
                parts = command.split()
                if parts and parts[0] in ("SHRINK", "EXPAND") and len(parts) == 2:
                    return True, int(parts[1]), ""
                return False, 0, "unsupported"

            def _terminate_holder(self, pid: int) -> None:
                self.alive_pids.discard(pid)
                self.terminated_pids.append(pid)

            def _ensure_standby_holder_locked(self, gpu_index: int) -> None:
                return None

        return _Sub1GMockManager()

    def test_display_daemon_392mib_hold_acquire_and_rehold(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 0, 0000:01:00.0"
        apps_csv = "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            # Daemon runs under a DIFFERENT UID (e.g. gdm/120 != our_uid 1000)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120},
                pid_starttimes={555: 12345},
                our_uid=1000,
            )
            try:
                st = mgr.get_state(force=True)
                self.assertEqual(st["hold_max_existing_mib"], 1024)
                self.assertEqual(st["hold_max_util_pct"], 10)
                self.assertEqual(st["idle_count"], 0)
                self.assertEqual(st["holdable_low_vram_count"], 1)
                self.assertEqual(st["hidden_busy_count"], 0)
                g0 = st["gpus"][0]
                self.assertFalse(g0["is_idle"])  # keeps --allow-idle anti-poach boundary intact
                self.assertTrue(g0["is_holdable"])
                self.assertTrue(g0["is_holdable_low_vram"])
                self.assertFalse(g0["is_other_busy"])
                self.assertEqual(g0["status"], "holdable_low_vram")
                self.assertEqual([g["index"] for g in st["visible_gpus"]], [0])

                # --allow-idle must NOT poach unheld GPU 0 with external display daemon app
                poach = mgr.acquire_lease(lease_id="poach-0", gpu_index=0, held_only=False)
                self.assertFalse(poach["ok"])

                # Hold succeeds and sizes safely from free VRAM (24564 - 392 = 24172 -> 85% = 20546)
                h = mgr.hold_gpu(0)
                self.assertTrue(h["ok"], h)
                self.assertTrue(h["sub1g_system_vram"])
                self.assertEqual(h["mib"], int(24172 * 0.85))
                self.assertEqual(h["state"]["held_count"], 1)

                # Acquire & release lease re-holds cleanly without false foreign_process failure
                acq = mgr.acquire_lease(lease_id="bench-0", gpu_index=0, held_only=True)
                self.assertTrue(acq["ok"], acq)
                self.assertTrue(acq["was_held"])
                rel = mgr.release_lease("bench-0")
                self.assertTrue(rel["ok"], rel)
                self.assertTrue(rel["reheld"], rel)
                self.assertEqual(rel["state"]["held_count"], 1)
                self.assertEqual(rel["state"]["gpus"][0]["holder"]["mib"], int(24172 * 0.85))

                # Also verify sentinel EXPAND fast path succeeds with 392 MiB display daemon
                holder_pid = rel["state"]["gpus"][0]["holder"]["pid"]
                mgr.sentinel_pids[0] = holder_pid  # type: ignore[attr-defined]
                acq2 = mgr.acquire_lease(lease_id="bench-0-sentinel", gpu_index=0, held_only=True)
                self.assertTrue(acq2["ok"], acq2)
                self.assertEqual(acq2["handoff_sentinel_pid"], holder_pid)
                rel2 = mgr.release_lease("bench-0-sentinel")
                self.assertTrue(rel2["ok"], rel2)
                self.assertTrue(rel2["reheld"], rel2)
                self.assertEqual(rel2["state"]["gpus"][0]["holder"]["pid"], holder_pid)

                # Also verify pending_rehold succeeds when job drains back to 392 MiB display daemon
                mgr._holders.pop("0", None)
                mgr._pending_reholds["0"] = {
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "hold_mib": int(24172 * 0.85),
                    "lease_id": "prev-0",
                    "label": "draining",
                    "created_at": "2026-12-27T00:00:00Z",
                    "deadline_at": "2026-12-27T00:05:00Z",
                    "deadline_epoch": time.time() + 300.0,
                    "deadline_monotonic": time.monotonic() + 300.0,
                    "reason": "draining_same_uid",
                    "baseline_system_apps": [{"pid": 555, "starttime": 12345}],
                }
                ok_raw, raw_gpus, raw_apps, err_raw = mgr._get_raw_smi(force=True)
                with mgr._lock:
                    done = mgr._process_pending_rehold_locked("0", ok_raw, raw_gpus, raw_apps, err_raw)
                self.assertTrue(done)
                self.assertNotIn("0", mgr._pending_reholds)
                self.assertIn("0", mgr._holders)
            finally:
                mgr.stop_watchdog()

    def test_draining_same_uid_with_foreign_uid_baseline_daemon(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 0, 0000:01:00.0"
        apps_csv = "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            # Daemon PID 555 (foreign UID 120), our job PID 777 (our UID 1000), rogue foreign PID 888 (UID 2000)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120, 777: 1000, 888: 2000},
                pid_starttimes={555: 12345, 777: 23456, 888: 34567},
                our_uid=1000,
            )
            try:
                h = mgr.hold_gpu(0)
                self.assertTrue(h["ok"], h)
                self.assertEqual(mgr._holders["0"]["baseline_system_apps"], [{"pid": 555, "starttime": 12345}])

                acq = mgr.acquire_lease(lease_id="drain-0", gpu_index=0, held_only=True)
                self.assertTrue(acq["ok"], acq)
                self.assertEqual(mgr._leases["drain-0"]["baseline_system_apps"], [{"pid": 555, "starttime": 12345}])

                # Simulate same-UID job still draining (2000 MiB) alongside baseline foreign-UID daemon (392 MiB)
                mgr.mock_apps.append(  # type: ignore[attr-defined]
                    {
                        "gpu_uuid": "GPU-0000",
                        "pid": 777,
                        "process_name": "python3",
                        "used_memory_mib": 2000,
                    }
                )
                mgr.mock_gpus[0]["memory_used_mib"] = 2392  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 22172  # type: ignore[attr-defined]

                # 1. _wait_for_gpu_drain waits (does not abort early on baseline daemon PID 555)
                t0 = time.monotonic()
                mgr._wait_for_gpu_drain(
                    0,
                    "GPU-0000",
                    baseline_system_apps=[{"pid": 555, "starttime": 12345}],
                )
                self.assertGreaterEqual(time.monotonic() - t0, 0.08)

                # 2. release_lease queues pending_rehold instead of failing closed as "another user"
                rel = mgr.release_lease("drain-0")
                self.assertTrue(rel["ok"], rel)
                self.assertFalse(rel["reheld"])
                self.assertTrue(rel["pending_rehold"], rel)
                self.assertEqual(
                    mgr._pending_reholds["0"]["baseline_system_apps"],
                    [{"pid": 555, "starttime": 12345}],
                )

                # 3. _process_pending_rehold_locked stays pending while same-UID job drains alongside baseline daemon
                ok_raw, raw_gpus, raw_apps, err_raw = mgr._get_raw_smi(force=True)
                with mgr._lock:
                    done_busy = mgr._process_pending_rehold_locked("0", ok_raw, raw_gpus, raw_apps, err_raw)
                self.assertFalse(done_busy)
                self.assertIn("0", mgr._pending_reholds)

                # 4. Brand-new foreign-UID intruder (PID 888, NOT in baseline) at 392 MiB and 0% util:
                #    anti-intrusion re-hold MUST immediately reclaim safe free VRAM (NEVER surrender
                #    our already-held GPU and NEVER absorb PID 888 into baseline_system_apps)!
                mgr.mock_apps[:] = [  # type: ignore[attr-defined]
                    a for a in mgr.mock_apps if a["pid"] != 777  # type: ignore[attr-defined]
                ] + [
                    {
                        "gpu_uuid": "GPU-0000",
                        "pid": 888,
                        "process_name": "stranger_job",
                        "used_memory_mib": 392,
                    }
                ]
                mgr.mock_gpus[0]["memory_used_mib"] = 784  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 23780  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["utilization_gpu"] = 0  # type: ignore[attr-defined]

                # 4a. _wait_for_gpu_drain returns immediately on stranger PID 888 so release_lease can reclaim immediately
                t_fail = time.monotonic()
                mgr._wait_for_gpu_drain(
                    0,
                    "GPU-0000",
                    baseline_system_apps=[{"pid": 555, "starttime": 12345}],
                )
                self.assertLess(time.monotonic() - t_fail, 0.05)

                # 4b. pending_rehold immediately reclaims safe free VRAM without absorbing PID 888 into baseline
                ok_raw2, raw_gpus2, raw_apps2, err_raw2 = mgr._get_raw_smi(force=True)
                with mgr._lock:
                    done_foreign = mgr._process_pending_rehold_locked("0", ok_raw2, raw_gpus2, raw_apps2, err_raw2)
                self.assertTrue(done_foreign)
                self.assertNotIn("0", mgr._pending_reholds)
                self.assertIn("0", mgr._holders)
                self.assertEqual(mgr._holders["0"]["baseline_system_apps"], [{"pid": 555, "starttime": 12345}])
                mgr._holders.pop("0", None)

                # 4c. standard release_lease immediately re-holds safe free VRAM without absorbing PID 888 into baseline
                mgr._leases["std-foreign"] = {
                    "lease_id": "std-foreign",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 16384,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-27T00:00:00Z",
                    "started_at": "2026-12-27T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [{"pid": 555, "starttime": 12345}],
                }
                rel_foreign = mgr.release_lease("std-foreign")
                self.assertTrue(rel_foreign["ok"])
                self.assertTrue(rel_foreign["reheld"])
                self.assertEqual(mgr._holders["0"]["baseline_system_apps"], [{"pid": 555, "starttime": 12345}])
                mgr._holders.pop("0", None)

                # 4d. sentinel EXPAND preserves & expands our live sentinel instead of killing it on intruder PID 888
                sent_pid = 930999
                mgr.alive_pids.add(sent_pid)  # type: ignore[attr-defined]
                mgr.sentinel_pids[0] = sent_pid  # type: ignore[attr-defined]
                mgr._leases["sent-foreign"] = {
                    "lease_id": "sent-foreign",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 16384,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": sent_pid,
                    "handoff_sentinel_mib": 4096,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-27T00:00:00Z",
                    "started_at": "2026-12-27T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [{"pid": 555, "starttime": 12345}],
                }
                rel_sent = mgr.release_lease("sent-foreign")
                self.assertTrue(rel_sent["ok"])
                self.assertTrue(rel_sent["reheld"])
                self.assertNotIn(sent_pid, mgr.terminated_pids)  # type: ignore[attr-defined]
                self.assertEqual(mgr._holders["0"]["pid"], sent_pid)
                self.assertEqual(mgr._holders["0"]["baseline_system_apps"], [{"pid": 555, "starttime": 12345}])
            finally:
                mgr.stop_watchdog()

    def test_baseline_starttime_fail_closed_on_none_and_pid_reuse(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 0, 0000:01:00.0"
        apps_csv = "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120},
                pid_starttimes={555: None},
                our_uid=1000,
            )
            try:
                # Unreadable starttime -> NOT captured into baseline, legacy None entries dropped
                self.assertEqual(mgr._capture_baseline_system_apps(mgr.mock_apps), [])  # type: ignore[attr-defined]
                self.assertEqual(
                    lg._normalize_baseline_system_apps([{"pid": 555, "starttime": None}, {"pid": 555, "starttime": 42}]),
                    [{"pid": 555, "starttime": 42}],
                )
                # PID reuse (starttime changed 12345 -> 99999) -> NOT filtered out!
                mgr.pid_starttimes[555] = 99999  # type: ignore[attr-defined]
                self.assertEqual(
                    len(mgr._filter_non_baseline_apps(mgr.mock_apps, [{"pid": 555, "starttime": 12345}])),  # type: ignore[attr-defined]
                    1,
                )
            finally:
                mgr.stop_watchdog()

    def test_rearm_sentinel_with_daemon_at_5pct_util_and_rejects_stranger(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 5, 0000:01:00.0"
        apps_csv = "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120, 888: 2000},
                pid_starttimes={555: 12345, 888: 34567},
                our_uid=1000,
            )
            try:
                fake_proc = mock.MagicMock()
                fake_proc.pid = 999321
                fake_proc.poll.return_value = None
                mgr._standby_procs[0] = fake_proc
                mgr._leases["l-rearm"] = {
                    "lease_id": "l-rearm",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 16384,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-27T00:00:00Z",
                    "started_at": "2026-12-27T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [{"pid": 555, "starttime": 12345}],
                }
                # Stranger PID 888 present at 0% util -> MUST NOT re-arm!
                mgr.mock_apps.append(  # type: ignore[attr-defined]
                    {"gpu_uuid": "GPU-0000", "pid": 888, "process_name": "stranger", "used_memory_mib": 200}
                )
                ok_s, raw_gs, raw_as, _ = mgr._get_raw_smi(force=True)
                self.assertTrue(ok_s)
                with mock.patch.object(mgr, "_send_proc_command", return_value=(True, 4096, "")):
                    mgr._rearm_idle_lease_sentinels(raw_gs, raw_as, [("l-rearm", 0, "GPU-0000", 16384)])
                self.assertIsNone(mgr._leases["l-rearm"]["handoff_sentinel_pid"])

                # Only baseline daemon PID 555 at 5% util -> MUST re-arm cleanly!
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] == 555]  # type: ignore[attr-defined]
                ok_raw, raw_gpus, raw_apps, _ = mgr._get_raw_smi(force=True)
                self.assertTrue(ok_raw)
                with mock.patch.object(mgr, "_send_proc_command", return_value=(True, 4096, "")):
                    mgr._rearm_idle_lease_sentinels(raw_gpus, raw_apps, [("l-rearm", 0, "GPU-0000", 16384)])
                self.assertEqual(mgr._leases["l-rearm"]["handoff_sentinel_pid"], 999321)
                self.assertEqual(mgr._leases["l-rearm"]["handoff_sentinel_mib"], 4096)
            finally:
                mgr.stop_watchdog()

    def test_watchdog_keeps_sentinel_alive_with_baseline_daemon(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 0, 0000:01:00.0"
        apps_csv = "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120, 777: 1000},
                pid_starttimes={555: 12345, 777: 23456},
                our_uid=1000,
            )
            try:
                h = mgr.hold_gpu(0)
                self.assertTrue(h["ok"], h)
                holder_pid = h["pid"]
                mgr.sentinel_pids[0] = holder_pid  # type: ignore[attr-defined]
                acq = mgr.acquire_lease(lease_id="wd-0", gpu_index=0, held_only=True)
                self.assertTrue(acq["ok"], acq)
                self.assertEqual(acq["handoff_sentinel_pid"], holder_pid)
                # Let watchdog poll twice with ONLY baseline daemon present -> sentinel MUST stay alive!
                time.sleep(0.10)
                self.assertEqual(mgr._leases["wd-0"]["handoff_sentinel_pid"], holder_pid)
                self.assertIn(holder_pid, mgr.alive_pids)  # type: ignore[attr-defined]

                # Now a real non-baseline app PID 777 starts -> sentinel MUST yield!
                mgr.mock_apps.append(  # type: ignore[attr-defined]
                    {"gpu_uuid": "GPU-0000", "pid": 777, "process_name": "python3", "used_memory_mib": 2000}
                )
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline and mgr._leases["wd-0"].get("handoff_sentinel_pid") is not None:
                    time.sleep(0.02)
                self.assertIsNone(mgr._leases["wd-0"]["handoff_sentinel_pid"])
                self.assertIn(holder_pid, mgr.terminated_pids)  # type: ignore[attr-defined]
            finally:
                mgr.stop_watchdog()

    def test_anti_intrusion_rehold_util_lag_sentinel_and_full_vram_retry(self) -> None:
        """Verify Issue #53 anti-intrusion re-hold invariants:
        1. NVML 1s trailing utilization_gpu=95% with 0 apps MUST NOT delay release_lease re-hold or sentinel re-arm.
        2. Active-lease sentinel MUST NOT yield to a confirmed foreign-UID poacher before our job starts.
        3. Live sentinel on release_lease retains its stake (never killed) even when EXPAND fails or free VRAM is tight.
        4. Intruder filling 100% VRAM queues pending_rehold(intruder_occupied) and snaps GPU back when VRAM opens up.
        """
        gpus_csv = "0, GPU-0000, NVIDIA A800-SXM4-80GB, 0, 81920, 81920, 95, 0000:01:00.0"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                pid_uids={888: 2000, 777: 1000},
                pid_starttimes={888: 11111, 777: 22222},
                our_uid=1000,
            )
            try:
                # 1a. Initial hold_gpu MUST still strictly reject 95% util
                self.assertFalse(mgr.hold_gpu(0)["ok"])

                # 1b. Re-hold after clean job exit with 95% NVML trailing util MUST succeed immediately
                mgr._leases["util-lag-rehold"] = {
                    "lease_id": "util-lag-rehold",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2027-01-01T00:00:00Z",
                    "started_at": "2027-01-01T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                t0 = time.monotonic()
                rel_lag = mgr.release_lease("util-lag-rehold")
                self.assertTrue(rel_lag["ok"])
                self.assertTrue(rel_lag["reheld"], f"NVML util lag must not block re-hold: {rel_lag}")
                self.assertLess(time.monotonic() - t0, 0.25)

                # 1c. Inter-subprocess sentinel re-arm MUST also ignore trailing 95% util when 0 apps
                fake_proc = mock.MagicMock()
                fake_proc.pid = 999444
                fake_proc.poll.return_value = None
                mgr._holders.pop("0", None)
                mgr._standby_procs[0] = fake_proc
                mgr._leases["rearm-lag"] = {
                    "lease_id": "rearm-lag",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2027-01-01T00:00:00Z",
                    "started_at": "2027-01-01T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                ok_r, raw_g, raw_a, _ = mgr._get_raw_smi(force=True)
                self.assertTrue(ok_r)
                with mock.patch.object(mgr, "_send_proc_command", return_value=(True, 4096, "")):
                    mgr._rearm_idle_lease_sentinels(raw_g, raw_a, [("rearm-lag", 0, "GPU-0000", 49152)])
                self.assertEqual(mgr._leases["rearm-lag"]["handoff_sentinel_pid"], 999444)
                mgr._leases.pop("rearm-lag", None)

                # 2. Watchdog anti-poach sentinel MUST NOT yield to:
                #    (a) confirmed foreign-UID poacher PID 888,
                #    (b) foreign-UID poacher coexisting with same-UID PID 777, or
                #    (c) unknown-UID app PID 999 (fail-closed!).
                mgr.mock_gpus[0]["utilization_gpu"] = 0  # type: ignore[attr-defined]
                h = mgr.hold_gpu(0)
                self.assertTrue(h["ok"], h)
                spid = h["pid"]
                mgr.sentinel_pids[0] = spid  # type: ignore[attr-defined]
                acq = mgr.acquire_lease(lease_id="anti-poach-sent", gpu_index=0, held_only=True)
                self.assertTrue(acq["ok"], acq)
                self.assertEqual(acq["handoff_sentinel_pid"], spid)
                mgr.mock_apps[:] = [  # type: ignore[attr-defined]
                    {"gpu_uuid": "GPU-0000", "pid": 888, "process_name": "poacher", "used_memory_mib": 10000},
                    {"gpu_uuid": "GPU-0000", "pid": 777, "process_name": "our_draining", "used_memory_mib": 2000},
                ]
                mgr.mock_gpus[0]["memory_used_mib"] = 12000  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 69920  # type: ignore[attr-defined]
                time.sleep(0.10)
                self.assertEqual(mgr._leases["anti-poach-sent"]["handoff_sentinel_pid"], spid)
                self.assertNotIn(spid, mgr.terminated_pids)  # type: ignore[attr-defined]

                # Unknown-UID app only (PID 999 not in pid_uids -> None) -> MUST also keep sentinel!
                mgr.mock_apps[:] = [  # type: ignore[attr-defined]
                    {"gpu_uuid": "GPU-0000", "pid": 999, "process_name": "unknown_uid", "used_memory_mib": 2000},
                ]
                time.sleep(0.10)
                self.assertEqual(mgr._leases["anti-poach-sent"]["handoff_sentinel_pid"], spid)
                self.assertNotIn(spid, mgr.terminated_pids)  # type: ignore[attr-defined]

                # 3a. Release lease with tight free VRAM (77624 poacher + 4096 sentinel = 81720 used, 200 free;
                #     85% of (200+4096) = 3651 <= 4096): MUST retain live sentinel at 4096 MiB instead of killing it!
                mgr.mock_apps[:] = [  # type: ignore[attr-defined]
                    {"gpu_uuid": "GPU-0000", "pid": 888, "process_name": "poacher", "used_memory_mib": 77624},
                    {"gpu_uuid": "GPU-0000", "pid": spid, "process_name": "/usr/bin/python3", "used_memory_mib": 4096},
                ]
                mgr.mock_gpus[0]["memory_used_mib"] = 81720  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 200  # type: ignore[attr-defined]
                rel_tight = mgr.release_lease("anti-poach-sent")
                self.assertTrue(rel_tight["ok"])
                self.assertTrue(rel_tight["reheld"])
                self.assertNotIn(spid, mgr.terminated_pids)  # type: ignore[attr-defined]
                self.assertEqual(mgr._holders["0"]["pid"], spid)
                self.assertEqual(mgr._holders["0"]["mib"], 4096)
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] != spid]  # type: ignore[attr-defined]

                # 3b. Release lease when EXPAND fails transiently (e.g. OOM race) while sentinel stays alive:
                #     MUST retain live sentinel as holder instead of killing it!
                mgr._holders.pop("0", None)
                mgr.mock_gpus[0]["memory_used_mib"] = 10000  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 71920  # type: ignore[attr-defined]
                mgr._leases["expand-fail-sent"] = {
                    "lease_id": "expand-fail-sent",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": spid,
                    "handoff_sentinel_mib": 4096,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2027-01-01T00:00:00Z",
                    "started_at": "2027-01-01T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                with mock.patch.object(mgr, "_send_holder_command", return_value=(False, 0, "OOM race")) as cmd_mock:
                    rel_exp_fail = mgr.release_lease("expand-fail-sent")
                cmd_mock.assert_called_once()
                self.assertTrue(rel_exp_fail["ok"])
                self.assertTrue(rel_exp_fail["reheld"])
                self.assertNotIn(spid, mgr.terminated_pids)  # type: ignore[attr-defined]
                self.assertEqual(mgr._holders["0"]["pid"], spid)
                self.assertEqual(mgr._holders["0"]["mib"], 4096)

                # 3c. Alive-but-uncontrollable sentinel (post sidecar restart) with intruder present:
                #     MUST retain live sentinel in _holders without killing it!
                mgr._holders.pop("0", None)
                mgr.sentinel_pids.clear()  # type: ignore[attr-defined]
                mgr._leases["post-restart-sent"] = {
                    "lease_id": "post-restart-sent",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": spid,
                    "handoff_sentinel_mib": 4096,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2027-01-01T00:00:00Z",
                    "started_at": "2027-01-01T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                rel_unctrl = mgr.release_lease("post-restart-sent")
                self.assertTrue(rel_unctrl["ok"])
                self.assertTrue(rel_unctrl["reheld"])
                self.assertNotIn(spid, mgr.terminated_pids)  # type: ignore[attr-defined]
                self.assertEqual(mgr._holders["0"]["pid"], spid)
                self.assertEqual(mgr._holders["0"]["mib"], 4096)

                # 4. Intruder fills 100% VRAM (0 free) without live sentinel -> queues pending_rehold(intruder_occupied),
                #    persists pci_bus_id & numa_node across registry reload, and immediately snaps GPU back when VRAM opens!
                mgr._holders.pop("0", None)
                mgr.mock_gpus[0]["memory_used_mib"] = 81900  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 20  # type: ignore[attr-defined]
                mgr._leases["full-intruder"] = {
                    "lease_id": "full-intruder",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 49152,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2027-01-01T00:00:00Z",
                    "started_at": "2027-01-01T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 1,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                rel_full = mgr.release_lease("full-intruder")
                self.assertTrue(rel_full["ok"])
                self.assertFalse(rel_full["reheld"])
                self.assertTrue(rel_full["pending_rehold"])
                self.assertEqual(rel_full["state"]["pending_reholds"][0]["reason"], "intruder_occupied")

                # Verify pending_rehold persists pci_bus_id & numa_node in registry and reloads cleanly
                reg_raw = json.loads((Path(td) / "holders.json").read_text(encoding="utf-8"))
                self.assertEqual(reg_raw["pending_reholds"]["0"]["pci_bus_id"], "0000:01:00.0")
                self.assertEqual(reg_raw["pending_reholds"]["0"]["numa_node"], 1)
                mgr._load_registry()
                self.assertEqual(mgr._pending_reholds["0"]["pci_bus_id"], "0000:01:00.0")
                self.assertEqual(mgr._pending_reholds["0"]["numa_node"], 1)

                # Intruder frees half the card -> watchdog immediately reclaims!
                mgr.mock_gpus[0]["memory_used_mib"] = 30000  # type: ignore[attr-defined]
                mgr.mock_gpus[0]["memory_free_mib"] = 51920  # type: ignore[attr-defined]
                deadline = time.monotonic() + 2.0
                reclaimed = False
                while time.monotonic() < deadline:
                    st_now = mgr.get_state(force=True)
                    if st_now["held_count"] == 1 and st_now["pending_rehold_count"] == 0:
                        reclaimed = True
                        break
                    time.sleep(0.02)
                self.assertTrue(reclaimed, "pending_rehold did not reclaim GPU when intruder freed VRAM")
                self.assertEqual(mgr._holders["0"]["mib"], int(51920 * 0.85))
                self.assertEqual(mgr._holders["0"]["pci_bus_id"], "0000:01:00.0")
            finally:
                mgr.stop_watchdog()

    def test_orphan_reclaim_with_daemon_and_async_drain_race(self) -> None:
        gpus_csv = "\n".join(
            [
                "0, GPU-0000, NVIDIA GeForce RTX 4090, 20417, 4147, 24564, 0, 0000:01:00.0",
                "1, GPU-1111, NVIDIA GeForce RTX 4090, 512, 24052, 24564, 0, 0000:02:00.0",
            ]
        )
        apps_csv = "\n".join(
            [
                "GPU-0000, 555, /usr/libexec/gnome-remote-desktop-daemon, 392",
                "GPU-0000, 4242, /usr/bin/python3, 20025",
                "GPU-1111, 4343, /usr/bin/python3, 512",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(
                td,
                gpus_csv,
                apps_csv,
                pid_uids={555: 120, 4242: 1000, 4343: 1000},
                pid_starttimes={4242: 100, 4343: 200, 555: 300},
                our_uid=1000,
            )
            reclaimed_seen: list[tuple[int, list[int]]] = []

            def _fake_ppid(pid: int) -> tuple[int, str] | None:
                return {4242: (1, "S"), 4343: (1, "S"), 555: (1, "S")}.get(pid)

            def _fake_cmd(pid: int) -> list[str] | None:
                return {
                    4242: ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--gpu", "0"],
                    4343: ["/usr/bin/python3", "-m", "server.local_gpu", "--hold-worker", "--gpu", "1"],
                    555: ["/usr/libexec/gnome-remote-desktop-daemon"],
                }.get(pid)

            def _fake_reclaim(gpu_index: int, orphan_pids: list[int], **_kw: Any) -> tuple[bool, list[int], str]:
                reclaimed_seen.append((gpu_index, list(orphan_pids)))
                mgr.mock_apps[:] = [a for a in mgr.mock_apps if a["pid"] not in orphan_pids]  # type: ignore[attr-defined]
                if gpu_index == 1:
                    mgr.mock_gpus[1]["memory_used_mib"] = 0  # type: ignore[attr-defined]
                    mgr.mock_gpus[1]["memory_free_mib"] = 24564  # type: ignore[attr-defined]
                # For GPU 0, simulate async VRAM drain: memory drops to 392 MiB only on the 2nd poll!
                return True, list(orphan_pids), ""

            orig_query = mgr._query_nvidia_smi
            gpu0_poll_after_reclaim = [0]

            def _delayed_gpu0_query() -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], str]:
                if reclaimed_seen and reclaimed_seen[0][0] == 0 and mgr.mock_gpus[0]["memory_used_mib"] > 392:  # type: ignore[attr-defined]
                    gpu0_poll_after_reclaim[0] += 1
                    if gpu0_poll_after_reclaim[0] >= 2:
                        mgr.mock_gpus[0]["memory_used_mib"] = 392  # type: ignore[attr-defined]
                        mgr.mock_gpus[0]["memory_free_mib"] = 24172  # type: ignore[attr-defined]
                return orig_query()

            try:
                with (
                    mock.patch.object(mgr, "_get_pid_ppid_state", side_effect=_fake_ppid),
                    mock.patch.object(mgr, "_get_pid_cmdline_tokens", side_effect=_fake_cmd),
                    mock.patch.object(mgr, "_reclaim_orphan_hold_pids", side_effect=_fake_reclaim),
                    mock.patch.object(mgr, "_query_nvidia_smi", side_effect=_delayed_gpu0_query),
                ):
                    st = mgr.get_state(force=True)
                    g0, g1 = st["gpus"][0], st["gpus"][1]
                    # GPU 0: orphan + 392 MiB daemon -> orphaned_hold with ONLY PID 4242 targeted
                    self.assertTrue(g0["is_orphaned_hold"])
                    self.assertEqual(g0["orphan_hold_pids"], [4242])
                    # GPU 1: sub-1GiB orphan (512 MiB) -> NOT misclassified as holdable_low_vram!
                    self.assertTrue(g1["is_orphaned_hold"])
                    self.assertFalse(g1["is_holdable_low_vram"])
                    self.assertEqual(g1["orphan_hold_pids"], [4343])

                    # hold_gpu(0) waits through async VRAM drain with daemon 555 still present, then holds cleanly
                    h0 = mgr.hold_gpu(0)
                    self.assertTrue(h0["ok"], h0)
                    self.assertGreaterEqual(gpu0_poll_after_reclaim[0], 2)
                    self.assertTrue(h0["sub1g_system_vram"])
                    self.assertEqual(h0["reclaimed_orphan_pids"], [4242])
                    self.assertEqual(reclaimed_seen[0], (0, [4242]))
                    self.assertEqual([a["pid"] for a in mgr.mock_apps if a["gpu_uuid"] == "GPU-0000"], [555])  # type: ignore[attr-defined]

                    # hold_gpu(1) reclaims sub-1GiB orphan 4343 instead of spawning a duplicate holder
                    h1 = mgr.hold_gpu(1)
                    self.assertTrue(h1["ok"], h1)
                    self.assertEqual(h1["reclaimed_orphan_pids"], [4343])
                    self.assertEqual(reclaimed_seen[1], (1, [4343]))
            finally:
                mgr.stop_watchdog()

    def test_low_or_zero_free_vram_refuses_hold_and_rehold_safely(self) -> None:
        gpus_csv = "\n".join(
            [
                "0, GPU-0000, NVIDIA Tiny GPU, 392, 50, 442, 0, 0000:01:00.0",
                "1, GPU-1111, NVIDIA Tiny GPU, 392, 0, 392, 0, 0000:02:00.0",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(td, gpus_csv)
            try:
                for idx in (0, 1):
                    res = mgr.hold_gpu(idx)
                    self.assertFalse(res["ok"], f"GPU {idx} should refuse insufficient free VRAM: {res}")
                    self.assertIn("Insufficient free VRAM", res["error"])

                # Also verify release_lease re-hold refuses safely when free VRAM < 64 MiB
                mgr._leases["low-rehold"] = {
                    "lease_id": "low-rehold",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "was_held": True,
                    "claim_idle": False,
                    "hold_mib": 16384,
                    "rehold_on_release": True,
                    "owner_pid": None,
                    "handoff_sentinel_pid": None,
                    "handoff_sentinel_mib": 0,
                    "label": "",
                    "worktree": "",
                    "acquired_at": "2026-12-27T00:00:00Z",
                    "started_at": "2026-12-27T00:00:00Z",
                    "workload_class": "default",
                    "numa_policy": "",
                    "pci_bus_id": "0000:01:00.0",
                    "numa_node": 0,
                    "draining": False,
                    "baseline_system_apps": [],
                }
                rel = mgr.release_lease("low-rehold")
                self.assertTrue(rel["ok"])
                self.assertFalse(rel["reheld"])
                self.assertIn("Insufficient free VRAM", rel["rehold_error"])
                self.assertEqual(mgr.spawned_calls, [])  # type: ignore[attr-defined]
            finally:
                mgr.stop_watchdog()

    def test_stale_reported_free_mib_still_sizes_from_total_minus_used(self) -> None:
        # reported free_mib erroneously says full 24564 while used_mib is 392
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 392, 24564, 24564, 0, 0000:01:00.0"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(td, gpus_csv)
            try:
                h = mgr.hold_gpu(0)
                self.assertTrue(h["ok"], h)
                self.assertEqual(h["mib"], int((24564 - 392) * 0.85))
            finally:
                mgr.stop_watchdog()

    def test_boundary_1024mib_and_14136mib_strictly_refused(self) -> None:
        gpus_csv = "\n".join(
            [
                "0, GPU-0000, NVIDIA GeForce RTX 4090, 1024, 23540, 24564, 0, 0000:01:00.0",
                "1, GPU-1111, NVIDIA GeForce RTX 4090, 14136, 10428, 24564, 0, 0000:02:00.0",
                "2, GPU-2222, NVIDIA GeForce RTX 4090, 200, 24364, 24564, 0, 0000:03:00.0",
            ]
        )
        # GPU 2 has stale total used=200 but app reports 1024 MiB -> must still refuse!
        apps_csv = "GPU-2222, 888, /usr/bin/python3, 1024"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(td, gpus_csv, apps_csv, pid_uids={888: 2000})
            try:
                st = mgr.get_state(force=True)
                self.assertEqual(st["hidden_busy_count"], 3)
                self.assertEqual(st["visible_gpus"], [])
                for idx in (0, 1, 2):
                    res = mgr.hold_gpu(idx)
                    self.assertFalse(res["ok"], f"GPU {idx} should be refused: {res}")
                    self.assertIn("not idle", res["error"])
            finally:
                mgr.stop_watchdog()

    def test_low_vram_high_util_strictly_refused(self) -> None:
        gpus_csv = "\n".join(
            [
                "0, GPU-0000, NVIDIA GeForce RTX 4090, 500, 24064, 24564, 85, 0000:01:00.0",
                "1, GPU-1111, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 11, 0000:02:00.0",
                "2, GPU-2222, NVIDIA GeForce RTX 4090, 392, 24172, 24564, 10, 0000:03:00.0",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(lg.ENV_HOLD_MAX_EXISTING_MIB, None)
            mgr = self._make_mgr(td, gpus_csv)
            try:
                # 500 MiB @ 85% util -> REFUSED
                r0 = mgr.hold_gpu(0)
                self.assertFalse(r0["ok"], r0)
                self.assertIn("not idle", r0["error"])
                self.assertIn("85%", r0["error"])

                # 392 MiB @ 11% util -> REFUSED (> 10%)
                r1 = mgr.hold_gpu(1)
                self.assertFalse(r1["ok"], r1)
                self.assertIn("not idle", r1["error"])

                # 392 MiB @ 10% util -> ALLOWED (boundary <= 10%)
                r2 = mgr.hold_gpu(2)
                self.assertTrue(r2["ok"], r2)
                self.assertEqual(r2["mib"], int((24564 - 392) * 0.85))
            finally:
                mgr.stop_watchdog()

    def test_env_override_review_pane_hold_max_existing_mib(self) -> None:
        gpus_csv = "0, GPU-0000, NVIDIA GeForce RTX 4090, 1200, 23364, 24564, 0, 0000:01:00.0"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {lg.ENV_HOLD_MAX_EXISTING_MIB: "2048"}),
        ):
            mgr = self._make_mgr(td, gpus_csv)
            try:
                self.assertEqual(mgr.hold_max_existing_mib, 2048)
                res = mgr.hold_gpu(0)
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["mib"], int((24564 - 1200) * 0.85))
            finally:
                mgr.stop_watchdog()

        for bad_val in ("invalid", "-1"):
            with (
                self.subTest(env_val=bad_val),
                tempfile.TemporaryDirectory() as td,
                mock.patch.dict(os.environ, {lg.ENV_HOLD_MAX_EXISTING_MIB: bad_val}),
            ):
                mgr = self._make_mgr(td, gpus_csv)
                try:
                    self.assertEqual(mgr.hold_max_existing_mib, lg.HOLD_ALLOW_EXISTING_VRAM_MIB)
                    self.assertFalse(mgr.hold_gpu(0)["ok"])
                finally:
                    mgr.stop_watchdog()

    def test_release_lease_sweeps_escaped_same_uid_gpu_apps_without_killing_owner(self) -> None:
        """Escaped same-UID child (e.g. compute-sanitizer TreeLauncherSubreaper) is swept on release,
        leaving owner_pid and baseline_system_apps untouched and immediately re-holding the GPU."""
        gpu_idle = "0, GPU-0000, NVIDIA A800-SXM4-80GB, 0, 81920, 81920, 0, 0000:23:00.0"
        gpu_busy = "0, GPU-0000, NVIDIA A800-SXM4-80GB, 5726, 76194, 81920, 0, 0000:23:00.0"
        owner_pid = 41000
        escaped_pid = 42000
        baseline_pid = 43000
        escaped_alive = {"v": True}
        signaled: list[tuple[int, int]] = []

        def fake_query():
            apps = [{"gpu_uuid": "GPU-0000", "pid": baseline_pid, "process_name": "Xorg", "used_memory_mib": 120}]
            if escaped_alive["v"]:
                apps.append({"gpu_uuid": "GPU-0000", "pid": escaped_pid, "process_name": "python3", "used_memory_mib": 5606})
                gpus = [{"index": 0, "uuid": "GPU-0000", "name": "NVIDIA A800-SXM4-80GB", "memory_used_mib": 5726, "memory_free_mib": 76194, "memory_total_mib": 81920, "utilization_gpu": 0, "pci_bus_id": "0000:23:00.0", "numa_node": 0}]
            else:
                gpus = [{"index": 0, "uuid": "GPU-0000", "name": "NVIDIA A800-SXM4-80GB", "memory_used_mib": 120, "memory_free_mib": 81800, "memory_total_mib": 81920, "utilization_gpu": 0, "pci_bus_id": "0000:23:00.0", "numa_node": 0}]
            return True, gpus, apps, ""

        with tempfile.TemporaryDirectory() as td:
            mgr = self._make_mgr(td, gpu_idle)
            try:
                our_uid = mgr._get_our_uid()
                mgr._query_nvidia_smi = fake_query  # type: ignore[method-assign]
                mgr._get_pid_uid = lambda p: our_uid  # type: ignore[method-assign]
                mgr._get_pid_starttime = lambda p: 12345  # type: ignore[method-assign]
                mgr._is_owner_pid_alive = lambda p: (p == escaped_pid and escaped_alive["v"]) or p in (owner_pid, baseline_pid)  # type: ignore[method-assign]

                def fake_signal(pid: int, sig: int) -> bool:
                    signaled.append((pid, sig))
                    if pid == escaped_pid:
                        escaped_alive["v"] = False
                    return True

                mgr._signal_pid = fake_signal  # type: ignore[method-assign]

                # Inject active lease as if GPU 0 was held with baseline_pid then leased to owner_pid
                mgr._leases["lease-esc"] = {
                    "lease_id": "lease-esc",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "pci_bus_id": "0000:23:00.0",
                    "numa_node": 0,
                    "owner_pid": owner_pid,
                    "label": "sanitizer-test",
                    "was_held": True,
                    "claim_idle": False,
                    "rehold_on_release": True,
                    "hold_mib": 49152,
                    "baseline_system_apps": [{"pid": baseline_pid, "starttime": 12345, "process_name": "Xorg"}],
                }

                res = mgr.release_lease("lease-esc", kill_escaped_gpu_apps=True)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["reheld"], res)
                self.assertIn(escaped_pid, res["killed_pids"])
                signaled_pids = {p for p, _ in signaled}
                self.assertIn(escaped_pid, signaled_pids)
                self.assertNotIn(owner_pid, signaled_pids)
                self.assertNotIn(baseline_pid, signaled_pids)
            finally:
                mgr.stop_watchdog()

    def test_release_lease_auto_reaped_sweeps_escaped_same_uid_gpu_apps(self) -> None:
        """When watchdog auto-reaps a dead owner_pid, escaped same-UID GPU apps must be swept so rehold succeeds."""
        gpu_idle = "0, GPU-0000, NVIDIA A800-SXM4-80GB, 0, 81920, 81920, 0, 0000:23:00.0"
        escaped_pid = 42100
        escaped_alive = {"v": True}

        def fake_query():
            if escaped_alive["v"]:
                return (
                    True,
                    [{"index": 0, "uuid": "GPU-0000", "name": "NVIDIA A800-SXM4-80GB", "memory_used_mib": 4096, "memory_free_mib": 77824, "memory_total_mib": 81920, "utilization_gpu": 0, "pci_bus_id": "0000:23:00.0", "numa_node": 0}],
                    [{"gpu_uuid": "GPU-0000", "pid": escaped_pid, "process_name": "python3", "used_memory_mib": 4096}],
                    "",
                )
            return (
                True,
                [{"index": 0, "uuid": "GPU-0000", "name": "NVIDIA A800-SXM4-80GB", "memory_used_mib": 0, "memory_free_mib": 81920, "memory_total_mib": 81920, "utilization_gpu": 0, "pci_bus_id": "0000:23:00.0", "numa_node": 0}],
                [],
                "",
            )

        with tempfile.TemporaryDirectory() as td:
            mgr = self._make_mgr(td, gpu_idle)
            try:
                our_uid = mgr._get_our_uid()
                mgr._query_nvidia_smi = fake_query  # type: ignore[method-assign]
                mgr._get_pid_uid = lambda p: our_uid  # type: ignore[method-assign]
                mgr._is_owner_pid_alive = lambda p: p == escaped_pid and escaped_alive["v"]  # type: ignore[method-assign]

                def fake_signal(pid: int, sig: int) -> bool:
                    if pid == escaped_pid:
                        escaped_alive["v"] = False
                    return True

                mgr._signal_pid = fake_signal  # type: ignore[method-assign]
                mgr._leases["lease-reap"] = {
                    "lease_id": "lease-reap",
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "pci_bus_id": "0000:23:00.0",
                    "numa_node": 0,
                    "owner_pid": 41999,
                    "label": "dead-owner",
                    "was_held": True,
                    "claim_idle": False,
                    "rehold_on_release": True,
                    "hold_mib": 49152,
                    "baseline_system_apps": [],
                }
                res = mgr.release_lease("lease-reap", auto_reaped=True)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["reheld"], res)
                self.assertIn(escaped_pid, res["killed_pids"])
            finally:
                mgr.stop_watchdog()

    def test_pending_rehold_last_resort_sweep_rescues_same_uid_never_other_user(self) -> None:
        """Pending rehold requests one last-resort sweep for stuck same-UID apps before giving up,
        while still failing closed immediately on foreign-UID apps."""
        gpu_idle = "0, GPU-0000, NVIDIA A800-SXM4-80GB, 0, 81920, 81920, 0, 0000:23:00.0"
        with tempfile.TemporaryDirectory() as td:
            mgr = self._make_mgr(td, gpu_idle)
            try:
                our_uid = mgr._get_our_uid()
                mgr._get_pid_uid = lambda p: our_uid if p == 55001 else (our_uid + 1)  # type: ignore[method-assign]
                mgr._pending_reholds["0"] = {
                    "gpu_index": 0,
                    "uuid": "GPU-0000",
                    "hold_mib": 49152,
                    "deadline_monotonic": 0.0,
                    "baseline_system_apps": [],
                }
                raw_gpus = [{"index": 0, "uuid": "GPU-0000", "memory_used_mib": 4096, "memory_free_mib": 77824, "memory_total_mib": 81920, "utilization_gpu": 0}]
                raw_apps = [{"gpu_uuid": "GPU-0000", "pid": 55001, "process_name": "python3", "used_memory_mib": 4096}]
                sweeps: list[tuple[int, str, set[int]]] = []
                with mgr._lock:
                    changed = mgr._process_pending_rehold_locked("0", True, raw_gpus, raw_apps, "", sweep_out=sweeps)
                self.assertFalse(changed)
                self.assertEqual(len(sweeps), 1)
                self.assertEqual(sweeps[0][0], 0)
                self.assertIn("0", mgr._pending_reholds)
                self.assertTrue(mgr._pending_reholds["0"].get("last_resort_swept"))

                # Foreign-UID app must STILL fail closed immediately with zero sweep requests
                mgr._pending_reholds["0"]["deadline_monotonic"] = 0.0
                mgr._pending_reholds["0"].pop("last_resort_swept", None)
                foreign_apps = [{"gpu_uuid": "GPU-0000", "pid": 66001, "process_name": "vllm", "used_memory_mib": 4096}]
                sweeps2: list[tuple[int, str, set[int]]] = []
                with mgr._lock:
                    changed2 = mgr._process_pending_rehold_locked("0", True, raw_gpus, foreign_apps, "", sweep_out=sweeps2)
                self.assertTrue(changed2)
                self.assertEqual(sweeps2, [])
                self.assertNotIn("0", mgr._pending_reholds)
            finally:
                mgr.stop_watchdog()


if __name__ == "__main__":
    unittest.main()
