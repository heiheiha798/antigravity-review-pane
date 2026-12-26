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


if __name__ == "__main__":
    unittest.main()
