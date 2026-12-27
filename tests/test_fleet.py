from __future__ import annotations

import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

from server.colab_info import (
    _OWN_COLAB_PIDS,
    _OWN_COLAB_PIDS_LOCK,
    _PROBE_PROCS,
    _PROBE_PROCS_LOCK,
    ColabKeepaliveManager,
    ColabPollerManager,
    _get_session_lock,
    _probe_colab_session_lock,
    cancel_fleet_jobs_for_colab_session,
    clear_colab_telemetry,
    get_cached_colab_telemetry,
    get_live_colab_sessions,
    probe_colab_sessions_telemetry,
    read_colab_session_raw_state,
    record_colab_telemetry,
    _reap_colab_exec_timeout,
    register_fleet_cancel_hook,
    stop_colab_session,
)
from server.fleet import (
    TERMINAL_STATUSES,
    FleetManager,
    FleetValidationError,
    _build_colab_exec_python,
    _compute_colab_remote_timeout,
    load_fleet_config,
    resolve_fleet_config_path,
)
from server.fleet_ssh import (
    SyncProcTracker,
    TrackedProc,
    _pgid_is_alive,
    build_colab_ssh_options,
    build_colab_ssh_proxy_command,
    build_colab_ssh_target,
    build_remote_pgid_launcher,
    build_remote_reap_cmd,
    build_ssh_base_argv,
    build_ssh_control_argv,
    control_socket_dir,
    evaluate_colab_gpu_session_guard,
    evaluate_colab_post_connect_guard,
    parse_pgid_marker,
    reap_remote_pgid,
    resolve_colab_ssh_identity,
    sync_worktree_ssh,
    terminate_session_group,
    warm_ssh_master,
)
from server.local_gpu import _pid_is_alive_non_zombie
from server.sidecar_http import create_sidecar_server
from server.state import ReviewStateStore


class _FakeGPUManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.acquire_calls: list[dict[str, Any]] = []
        self.release_calls: list[dict[str, Any]] = []
        self.active_leases: dict[str, dict[str, Any]] = {}
        self.held_by_gpu: dict[int, str] = {}
        self._seq = 0

    def acquire_lease(self, **kwargs: Any) -> dict[str, Any]:
        gpu_idx = kwargs.get("gpu_index")
        with self.lock:
            self.acquire_calls.append(dict(kwargs))
            if gpu_idx is not None and gpu_idx in self.held_by_gpu:
                return {"ok": False, "reason": "busy", "error": f"gpu {gpu_idx} busy"}
            self._seq += 1
            lid = f"fake-lease-{self._seq}"
            self.active_leases[lid] = dict(kwargs)
            if gpu_idx is not None:
                self.held_by_gpu[int(gpu_idx)] = lid
            return {"ok": True, "lease_id": lid, "gpu_index": gpu_idx}

    def release_lease(self, lease_id: str, **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            self.release_calls.append({"lease_id": lease_id, **kwargs})
            entry = self.active_leases.pop(lease_id, None)
            if entry is not None:
                gidx = entry.get("gpu_index")
                if gidx is not None and self.held_by_gpu.get(int(gidx)) == lease_id:
                    self.held_by_gpu.pop(int(gidx), None)
            return {"ok": True, "lease_id": lease_id}


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["X-Sidecar-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return int(exc.code), payload


def _wait_for_job(mgr: FleetManager, job_id: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = mgr.get_job(job_id, wait_sec=0.2)
        job = res.get("job") or {}
        if job.get("status") in TERMINAL_STATUSES:
            return job
    return (mgr.get_job(job_id).get("job") or {})


class TestFleetConfigAndSSH(unittest.TestCase):
    def test_config_lookup_order_and_absent_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            (home / ".config" / "bridgemoe").mkdir(parents=True)
            (home / ".config" / "review-pane").mkdir(parents=True)

            p1 = root / "env_rp.json"
            p2 = root / "env_bm.json"
            p3 = home / ".config" / "bridgemoe" / "cross_hw_hosts.json"
            p4 = home / ".config" / "review-pane" / "fleet_hosts.json"
            for p, name in ((p1, "p1"), (p2, "p2"), (p3, "p3"), (p4, "p4")):
                p.write_text(json.dumps({"hosts": {name: {"transport": "local"}}}), encoding="utf-8")

            with mock.patch.object(Path, "home", return_value=home):
                with mock.patch.dict(
                    os.environ,
                    {"REVIEW_PANE_FLEET_CONFIG": str(p1), "BRIDGEMOE_CROSS_HW_CONFIG": str(p2)},
                    clear=False,
                ):
                    self.assertEqual(resolve_fleet_config_path(), p1)

                with mock.patch.dict(
                    os.environ,
                    {"REVIEW_PANE_FLEET_CONFIG": "", "BRIDGEMOE_CROSS_HW_CONFIG": str(p2)},
                    clear=False,
                ):
                    self.assertEqual(resolve_fleet_config_path(), p2)

                with mock.patch.dict(
                    os.environ,
                    {"REVIEW_PANE_FLEET_CONFIG": "", "BRIDGEMOE_CROSS_HW_CONFIG": ""},
                    clear=False,
                ):
                    self.assertEqual(resolve_fleet_config_path(), p3)
                    p3.unlink()
                    self.assertEqual(resolve_fleet_config_path(), p4)
                    p4.unlink()
                    self.assertIsNone(resolve_fleet_config_path())
                    cfg_path, nodes = load_fleet_config()
                    self.assertEqual(cfg_path, "")
                    self.assertEqual(nodes, {})

    def test_ssh_control_master_argv_and_0700_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl_dir = Path(td) / "ssh-ctrl"
            argv = build_ssh_base_argv("example-host", control_dir=ctrl_dir)
            self.assertTrue(ctrl_dir.is_dir())
            mode = stat.S_IMODE(ctrl_dir.stat().st_mode)
            self.assertEqual(mode, 0o700)

            self.assertIn("ControlMaster=auto", argv)
            self.assertIn("ControlPersist=600", argv)
            self.assertIn(f"ControlPath={ctrl_dir}/%C", argv)
            self.assertIn("ServerAliveInterval=15", argv)
            self.assertIn("ServerAliveCountMax=3", argv)
            self.assertIn("BatchMode=yes", argv)
            self.assertEqual(argv[-1], "example-host")

            check_argv = build_ssh_control_argv("example-host", "check", control_dir=ctrl_dir)
            self.assertIn("-O", check_argv)
            self.assertIn("check", check_argv)

            # Symlink must be rejected
            link_path = Path(td) / "symlink-ctrl"
            link_path.symlink_to(ctrl_dir)
            with self.assertRaises(PermissionError):
                control_socket_dir(link_path)

    def test_remote_pgid_launcher_and_reap_cmd(self) -> None:
        script = build_remote_pgid_launcher(
            "job-123",
            ["python3", "-c", "print('hi')"],
            cwd="/tmp/my worktree",
            env={"FOO": "bar baz"},
        )
        self.assertIn("setsid -w sh -c", script)
        self.assertNotIn("&;", script)
        self.assertIn("__RP_PGID__=", script)
        self.assertIn("job-123.pgid", script)
        # shlex.quote wraps the `FOO=bar baz` token; check the quoted substring explicitly
        self.assertIn("FOO=bar baz", script)
        self.assertEqual(parse_pgid_marker("__RP_PGID__=4242\n"), 4242)
        self.assertIsNone(parse_pgid_marker("normal output line"))

        # Env var name shell-injection must be rejected
        with self.assertRaises(ValueError):
            build_remote_pgid_launcher("job-bad", ["echo", "hi"], env={"BAD;id": "1"})

        reap = build_remote_reap_cmd("job-123", remote_pgid=9999, grace_sec=1.0)
        self.assertIn("PGID=9999", reap)
        self.assertIn('kill -TERM "-$PGID"', reap)
        self.assertIn('kill -KILL "-$PGID"', reap)
        self.assertIn('rm -f "$PGID_FILE"', reap)

    def test_remote_pgid_launcher_real_sh_execution_and_signal_reap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pgid_path = str(Path(td) / "test.pgid")
            pgid_dir = Path(td)

            # 0) Syntax check with real /bin/sh -n including multi-line python3 payload + env + cwd
            syntax_script = build_remote_pgid_launcher(
                "job-syntax",
                [sys.executable, "-c", "import sys\nprint('hello from multiline')\nsys.exit(0)"],
                cwd=td,
                env={"FOO": "bar baz"},
                pgid_file=str(pgid_dir / "syntax.pgid"),
            )
            chk = subprocess.run(["/bin/sh", "-n", "-c", syntax_script], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"sh -n failed: {chk.stderr}")

            # 1) Command exiting 0 (outer shell is session/PGID leader via start_new_session=True, matching sshd)
            ok_script = build_remote_pgid_launcher(
                "job-ok",
                [sys.executable, "-c", "import os\nprint('out=' + os.environ['GREET'])"],
                cwd=td,
                env={"GREET": "hi world"},
                pgid_file=pgid_path,
            )
            ok_proc = subprocess.run(
                ["/bin/sh", "-c", ok_script],
                capture_output=True,
                text=True,
                start_new_session=True,
                timeout=10.0,
            )
            self.assertEqual(ok_proc.returncode, 0, f"stderr={ok_proc.stderr} stdout={ok_proc.stdout}")
            ok_pgids = [parse_pgid_marker(line) for line in ok_proc.stdout.splitlines()]
            ok_pgids = [p for p in ok_pgids if p is not None]
            self.assertEqual(len(ok_pgids), 1, f"expected __RP_PGID__ in stdout={ok_proc.stdout!r}")
            self.assertIn("out=hi world", ok_proc.stdout)
            self.assertFalse(Path(pgid_path).exists(), "pgid file should be cleaned up on exit 0")

            # 2) Command exiting 42 must propagate exact rc=42 (NOT rc=0 from setsid without -w!)
            rc42_script = build_remote_pgid_launcher(
                "job-42",
                [sys.executable, "-c", "import sys; sys.exit(42)"],
                pgid_file=pgid_path,
            )
            rc42_proc = subprocess.run(
                ["/bin/sh", "-c", rc42_script],
                capture_output=True,
                text=True,
                start_new_session=True,
                timeout=10.0,
            )
            self.assertEqual(rc42_proc.returncode, 42, f"stderr={rc42_proc.stderr} stdout={rc42_proc.stdout}")
            rc42_pgids = [parse_pgid_marker(line) for line in rc42_proc.stdout.splitlines()]
            rc42_pgids = [p for p in rc42_pgids if p is not None]
            self.assertEqual(len(rc42_pgids), 1, f"expected __RP_PGID__ in stdout={rc42_proc.stdout!r}")
            self.assertFalse(Path(pgid_path).exists(), "pgid file should be cleaned up on exit 42")

            # 3) Long-running sleep 30: SIGTERM to captured PGID kills child cleanly and exits non-zero
            sleep_script = build_remote_pgid_launcher(
                "job-sleep",
                ["/bin/sh", "-c", "sleep 30"],
                pgid_file=pgid_path,
            )
            proc = subprocess.Popen(
                ["/bin/sh", "-c", sleep_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                assert proc.stdout is not None
                pgid = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    pgid = parse_pgid_marker(line)
                    if pgid is not None:
                        break
                self.assertIsNotNone(pgid, "failed to capture __RP_PGID__ for sleep job")
                assert pgid is not None
                self.assertNotEqual(pgid, proc.pid, "setsid -w should run child in a distinct session/PGID")
                os.killpg(pgid, signal.SIGTERM)
                rc = proc.wait(timeout=5.0)
                self.assertNotEqual(rc, 0, f"expected non-zero exit after SIGTERM, got {rc}")
                dead_deadline = time.monotonic() + 3.0
                while time.monotonic() < dead_deadline:
                    try:
                        os.killpg(pgid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)
                else:
                    self.fail(f"PGID {pgid} still alive after SIGTERM")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                for p in (proc.stdout, proc.stderr):
                    if p is not None:
                        p.close()

    def test_warm_ssh_master_uses_devnull_and_rsync_uses_secluded_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_dir = root / "ctrl"
            wt = root / "wt"
            wt.mkdir()
            (wt / "f.txt").write_text("x", encoding="utf-8")

            calls: list[dict[str, Any]] = []

            class _FakePopen:
                def __init__(self, argv: list[str], **kwargs: Any) -> None:
                    calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
                    self.pid = 42424
                    self.returncode = 0
                    self.stdin = None
                    self.stdout = None
                    self.stderr = None

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with mock.patch("server.fleet_ssh.subprocess.Popen", side_effect=_FakePopen):
                ok = warm_ssh_master("example-host", control_dir=ctrl_dir)
            self.assertTrue(ok)
            self.assertEqual(calls[0]["kwargs"].get("stdin"), subprocess.DEVNULL)
            self.assertEqual(calls[0]["kwargs"].get("stdout"), subprocess.DEVNULL)
            self.assertEqual(calls[0]["kwargs"].get("stderr"), subprocess.DEVNULL)
            self.assertTrue(calls[0]["kwargs"].get("start_new_session"))
            self.assertEqual(calls[0]["argv"][-1], "true")

            rsync_calls: list[dict[str, Any]] = []

            class _FakeSyncPopen:
                def __init__(self, argv: list[str], **kwargs: Any) -> None:
                    rsync_calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
                    self.pid = 42425
                    self.returncode = 0
                    self.stdin = None
                    self.stdout = None
                    self.stderr = None

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with (
                mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value="/usr/bin/rsync"),
                mock.patch("server.fleet_ssh.subprocess.Popen", side_effect=_FakeSyncPopen),
            ):
                res = sync_worktree_ssh("example-host", str(wt), "/tmp/dest dir", control_dir=ctrl_dir)
            self.assertTrue(res["ok"])
            self.assertEqual(res["method"], "rsync")
            self.assertIn("-azs", rsync_calls[1]["argv"])
            self.assertTrue(rsync_calls[0]["kwargs"].get("start_new_session"))
            self.assertTrue(rsync_calls[1]["kwargs"].get("start_new_session"))

            # Traversal / control chars in dest rejected
            with self.assertRaises(ValueError):
                sync_worktree_ssh("example-host", str(wt), "/tmp/../etc", control_dir=ctrl_dir)
            with self.assertRaises(ValueError):
                sync_worktree_ssh("example-host", str(wt), "/tmp/bad\npath", control_dir=ctrl_dir)


class TestFleetManagerScheduling(unittest.TestCase):
    def _write_cfg(self, path: Path, hosts: dict[str, Any]) -> Path:
        path.write_text(json.dumps({"schema_version": 1, "hosts": hosts}), encoding="utf-8")
        return path

    def test_validation_guards_forbid_flags_and_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "shared": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "forbid_flags": ["--no-rehold"],
                        "forbid_gpus": [3],
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--run", "--gpu", "{gpu}", "--label", "{label}", "--"],
                    },
                    "off": {"enabled": False, "transport": "ssh", "ssh_target": "off-host"},
                },
            )
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="gpu_exec", cmd=["python3", "x.py", "--no-rehold"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="gpu_exec", cmd=["python3", "x.py", "--no-rehold=1"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="gpu_exec", gpu_index=3, cmd=["python3", "x.py"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="gpu_exec", cmd=["python3", "x.py", "--gpu", "3"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="shared",
                    pool="gpu_exec",
                    cmd=["python3", "x.py"],
                    env={"CUDA_VISIBLE_DEVICES": "1,3"},
                )
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="off", pool="cpu_build", cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="cpu_build", needs_gpu=True, cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 400)

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="missing", pool="cpu_build", cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 404)

            # cpu_build must NOT bypass forbid_gpus
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", pool="cpu_build", cmd=["python3", "x.py", "--gpu", "3"])
            self.assertEqual(ctx.exception.status_code, 400)
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="shared",
                    pool="cpu_build",
                    cmd=["python3", "x.py"],
                    env={"CUDA_VISIBLE_DEVICES": "3"},
                )
            self.assertEqual(ctx.exception.status_code, 400)
            # Non-boolean needs_gpu rejected
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="shared", needs_gpu="false", cmd=["echo", "hi"])  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.status_code, 400)

            # Forbidden flag or GPU inside expanded gpu_lease_cmd rejected synchronously with 400
            bad_cfg = self._write_cfg(
                root / "bad_hosts.json",
                {
                    "bad-flag": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "forbid_flags": ["--no-rehold"],
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--no-rehold", "--"],
                    },
                    "bad-gpu": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "forbid_gpus": [3],
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--gpu", "3", "--"],
                    },
                },
            )
            bad_mgr = FleetManager(config_path=bad_cfg, data_dir=root / "bad_data", register_colab_hook=False)
            with self.assertRaises(FleetValidationError) as ctx:
                bad_mgr.submit_exec(node="bad-flag", pool="gpu_exec", cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 400)
            with self.assertRaises(FleetValidationError) as ctx:
                bad_mgr.submit_exec(node="bad-gpu", pool="gpu_exec", cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 400)

            # Template-expanded env CUDA_VISIBLE_DEVICES must NOT bypass forbid_gpus
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="shared",
                    pool="cpu_build",
                    worktree="3",
                    env={"CUDA_VISIBLE_DEVICES": "{worktree}"},
                    cmd=["echo", "hi"],
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_gpu")

            # `{gpu}` must expand identically in validation and enqueue on cpu_build (defaults to 0)
            gpu0_cfg = self._write_cfg(
                root / "gpu0_hosts.json",
                {
                    "forbid-zero": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 1,
                        "forbid_gpus": [0],
                        "gpu_mode": "dedicated",
                    }
                },
            )
            gpu0_mgr = FleetManager(config_path=gpu0_cfg, data_dir=root / "gpu0_data", register_colab_hook=False)
            with self.assertRaises(FleetValidationError) as ctx:
                gpu0_mgr.submit_exec(
                    node="forbid-zero",
                    pool="cpu_build",
                    env={"CUDA_VISIBLE_DEVICES": "{gpu}"},
                    cmd=["echo", "hi"],
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_gpu")

            # CUDA_VISIBLE_DEVICES=<forbidden> inside expanded gpu_lease_cmd must return 400
            env_gpu_cfg = self._write_cfg(
                root / "env_gpu_hosts.json",
                {
                    "bad-env-gpu": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "forbid_gpus": [3],
                        "gpu_lease_cmd": ["env", "CUDA_VISIBLE_DEVICES=3", "python3", "-m", "x"],
                    }
                },
            )
            env_gpu_mgr = FleetManager(config_path=env_gpu_cfg, data_dir=root / "env_gpu_data", register_colab_hook=False)
            with self.assertRaises(FleetValidationError) as ctx:
                env_gpu_mgr.submit_exec(node="bad-env-gpu", pool="gpu_exec", cmd=["echo", "hi"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_gpu")

    def test_cpu_build_concurrent_no_gpu_lease_vs_gpu_exec_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-gpu": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "cpu_build_limit": 2,
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            fake_gpu = _FakeGPUManager()
            store = ReviewStateStore(root / "data")
            mgr = FleetManager(
                config_path=cfg,
                store=store,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )

            # 1) Two cpu_build jobs MUST overlap concurrently without acquiring any GPU lease
            marker_dir = root / "barrier"
            marker_dir.mkdir()
            py_cpu = (
                "import pathlib, sys, time\n"
                "d = pathlib.Path(sys.argv[1]); me = sys.argv[2]\n"
                "(d / me).write_text('1')\n"
                "other = 'b' if me == 'a' else 'a'\n"
                "t0 = time.monotonic()\n"
                "while not (d / other).exists() and time.monotonic() - t0 < 5.0:\n"
                "    time.sleep(0.02)\n"
                "assert (d / other).exists(), 'cpu_build jobs did not run concurrently!'\n"
                "print(f'ok-{me}')\n"
            )
            r1 = mgr.submit_exec(node="local-gpu", needs_gpu=False, cmd=[sys.executable, "-c", py_cpu, str(marker_dir), "a"])
            r2 = mgr.submit_exec(node="local-gpu", needs_gpu=False, cmd=[sys.executable, "-c", py_cpu, str(marker_dir), "b"])
            j1 = _wait_for_job(mgr, r1["job_id"])
            j2 = _wait_for_job(mgr, r2["job_id"])
            self.assertEqual(j1["status"], "succeeded", j1)
            self.assertEqual(j2["status"], "succeeded", j2)
            self.assertEqual(fake_gpu.acquire_calls, [])

            # 2) Two gpu_exec jobs on the same GPU MUST run strictly serially and borrow/rehold
            events_file = root / "gpu_events.jsonl"
            py_gpu = (
                "import json, pathlib, sys, time\n"
                "f = pathlib.Path(sys.argv[1]); tag = sys.argv[2]\n"
                "with f.open('a') as fh: fh.write(json.dumps(('start', tag, time.monotonic())) + '\\n')\n"
                "time.sleep(0.15)\n"
                "with f.open('a') as fh: fh.write(json.dumps(('end', tag, time.monotonic())) + '\\n')\n"
            )
            g1 = mgr.submit_exec(node="local-gpu", needs_gpu=True, cmd=[sys.executable, "-c", py_gpu, str(events_file), "g1"], label="job-g1")
            g2 = mgr.submit_exec(node="local-gpu", needs_gpu=True, cmd=[sys.executable, "-c", py_gpu, str(events_file), "g2"], label="job-g2")
            res1 = _wait_for_job(mgr, g1["job_id"])
            res2 = _wait_for_job(mgr, g2["job_id"])
            self.assertEqual(res1["status"], "succeeded", res1)
            self.assertEqual(res2["status"], "succeeded", res2)

            events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
            in_flight = 0
            max_in_flight = 0
            for kind, _tag, _ts in events:
                in_flight += 1 if kind == "start" else -1
                max_in_flight = max(max_in_flight, in_flight)
            self.assertEqual(max_in_flight, 1)
            self.assertEqual(len(fake_gpu.acquire_calls), 2)
            self.assertEqual(len(fake_gpu.release_calls), 2)
            self.assertTrue(all(c.get("rehold_on_release") is True for c in fake_gpu.acquire_calls))
            self.assertTrue(all(c.get("held_only") is True for c in fake_gpu.acquire_calls))

    def test_ssh_gpu_lease_cmd_expansion_and_cancel_reap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "remote-a": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "mock-remote",
                        "gpu_index": 1,
                        "python_bin": "/opt/py/bin/python3",
                        "forbid_flags": ["--no-rehold"],
                        "forbid_gpus": [3],
                        "gpu_lease_cmd": [
                            "/opt/py/bin/python3", "-m", "server.local_gpu",
                            "--run", "--gpu", "{gpu}", "--label", "{label}", "--",
                        ],
                    }
                },
            )
            reaped_calls: list[dict[str, Any]] = []

            def fake_reaper(target: str, job_id: str, remote_pgid: int | None = None, **kwargs: Any) -> dict[str, Any]:
                reaped_calls.append({"target": target, "job_id": job_id, "remote_pgid": remote_pgid})
                return {"ok": True, "reaped": True}

            warmed: list[str] = []

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_warmer=lambda target, **kw: (warmed.append(target) or True),
                remote_reaper=fake_reaper,
                register_colab_hook=False,
            )

            # Verify cpu_build does NOT wrap gpu_lease_cmd, while gpu_exec DOES
            node_cfg = mgr._nodes["remote-a"]
            from server.fleet import _FleetJobRecord
            cpu_rec = _FleetJobRecord(
                id="j-cpu", node="remote-a", pool="cpu_build", status="queued",
                label="cpu", cmd=["make", "-j4"], cwd="/w", env={}, worktree="/w",
                conversation_id="", gpu_index=None, owner_pid=None, timeout_sec=60,
                colab_session="", log_path=str(root / "c.log"), created_at=time.time(),
            )
            gpu_rec = _FleetJobRecord(
                id="j-gpu", node="remote-a", pool="gpu_exec", status="queued",
                label="bench1", cmd=["python3", "run.py"], cwd="/w", env={}, worktree="/w",
                conversation_id="", gpu_index=1, owner_pid=None, timeout_sec=60,
                colab_session="", log_path=str(root / "g.log"), created_at=time.time(),
            )
            self.assertEqual(mgr._expand_remote_cmd(node_cfg, cpu_rec), ["make", "-j4"])
            expanded = mgr._expand_remote_cmd(node_cfg, gpu_rec)
            self.assertIn("server.local_gpu", expanded)
            self.assertIn("1", expanded)
            self.assertIn("bench1", expanded)
            self.assertEqual(expanded[-2:], ["python3", "run.py"])

            # Fake local ssh binary echoing __RP_PGID__=7777 then sleeping
            fake_ssh = root / "fake_ssh.py"
            fake_ssh.write_text(
                f"#!{sys.executable}\n"
                "import time\n"
                "print('__RP_PGID__=7777', flush=True)\n"
                "print('hello-ssh', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)):
                sub = mgr.submit_exec(node="remote-a", pool="gpu_exec", cmd=["python3", "run.py"], label="ssh-test")
                jid = sub["job_id"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    j = mgr.get_job(jid)["job"]
                    if j.get("remote_pgid") == 7777:
                        break
                    time.sleep(0.05)
                job_mid = mgr.get_job(jid)["job"]
                self.assertEqual(job_mid["remote_pgid"], 7777)
                # Internal PGID marker must NOT leak into log output
                self.assertNotIn("__RP_PGID__", job_mid["log_chunk"])
                self.assertIn("hello-ssh", job_mid["log_chunk"])

                cancel_res = mgr.cancel_job(jid)
                self.assertTrue(cancel_res["ok"])
                self.assertEqual(cancel_res["status"], "cancelled")
                self.assertTrue(len(reaped_calls) >= 1)
                self.assertEqual(reaped_calls[0]["remote_pgid"], 7777)
                self.assertEqual(reaped_calls[0]["target"], "mock-remote")
                self.assertIn("mock-remote", warmed)

    def test_colab_kernel_serialization_flock_keepalive_and_stop_hook_no_deadlock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_dir = root / "gpu_locks"
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-t": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "test-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            # Mock colab CLI executing stdin Python directly (like `colab exec -s <name>`)
            fake_colab = root / "fake_colab.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "code = sys.stdin.read()\n"
                "ns = {'__name__': '__main__'}\n"
                "exec(compile(code, '<mock_colab>', 'exec'), ns)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=True,
            )
            mgr.start()
            try:
                # 1) Two cpu_build jobs serialize on kernel mutex WITHOUT acquiring flock
                events_file = root / "colab_cpu_events.jsonl"
                py_cpu = (
                    "import json, pathlib, sys, time\n"
                    "f = pathlib.Path(sys.argv[1]); tag = sys.argv[2]\n"
                    "with f.open('a') as fh: fh.write(json.dumps(('start', tag)) + '\\n')\n"
                    "time.sleep(0.15)\n"
                    "with f.open('a') as fh: fh.write(json.dumps(('end', tag)) + '\\n')\n"
                )
                c1 = mgr.submit_exec(node="colab-t", pool="cpu_build", cmd=[sys.executable, "-c", py_cpu, str(events_file), "c1"])
                c2 = mgr.submit_exec(node="colab-t", pool="cpu_build", cmd=[sys.executable, "-c", py_cpu, str(events_file), "c2"])
                self.assertEqual(_wait_for_job(mgr, c1["job_id"])["status"], "succeeded")
                self.assertEqual(_wait_for_job(mgr, c2["job_id"])["status"], "succeeded")
                events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
                depth = max_depth = 0
                for kind, _ in events:
                    depth += 1 if kind == "start" else -1
                    max_depth = max(max_depth, depth)
                self.assertEqual(max_depth, 1)
                self.assertFalse((lock_dir / "test-l4.lock").exists())

                # 2) gpu_exec holds cross-process flock + .meta.json visible to keepalive probe,
                #    AND does NOT hold _get_session_lock('test-l4') while running!
                sub = mgr.submit_exec(
                    node="colab-t",
                    pool="gpu_exec",
                    cmd=[sys.executable, "-c", "import time; print('gpu-running', flush=True); time.sleep(30)"],
                    label="colab-bench",
                )
                jid = sub["job_id"]
                holder = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    holder = _probe_colab_session_lock("test-l4", lock_dir=lock_dir, backend_session_map={})
                    if holder is not None:
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(holder)
                self.assertEqual(holder["backend"], "test-l4")

                # Verify _get_session_lock is NOT held during the long-running job (zero deadlock!)
                sess_lock = _get_session_lock("test-l4")
                acquired = sess_lock.acquire(timeout=0.5)
                self.assertTrue(acquired, "_get_session_lock must NOT be held across long Colab job!")
                sess_lock.release()

                # Exercise stop_colab_session() end-to-end (must fire cancel hook BEFORE _get_session_lock!)
                with mock.patch("server.colab_info.resolve_colab_bin", return_value="/bin/true"):
                    stop_res = stop_colab_session("test-l4")
                self.assertTrue(stop_res.get("ok"), stop_res)
                final = _wait_for_job(mgr, jid, timeout_sec=5.0)
                self.assertEqual(final["status"], "cancelled")

                # Lock must be released after cancellation so keepalive resumes cleanly
                holder_after = _probe_colab_session_lock("test-l4", lock_dir=lock_dir, backend_session_map={})
                self.assertIsNone(holder_after)

                # Calling cancel hook directly remains idempotent
                cancel_fleet_jobs_for_colab_session("test-l4")
            finally:
                mgr.stop()
                register_fleet_cancel_hook(None)

    def test_dead_owner_pid_watchdog_and_sqlite_restart_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()

            # Create a legacy DB *without* fleet_jobs table to verify schema migration
            db_path = data_dir / "review_pane.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "CREATE TABLE pr_state (repo TEXT, pr_number INTEGER, payload_json TEXT, "
                "state_version INTEGER, updated_at REAL, PRIMARY KEY (repo, pr_number))"
            )
            conn.commit()
            conn.close()

            store = ReviewStateStore(data_dir)
            store.upsert_fleet_job(
                {
                    "id": "job-orphan-1",
                    "node": "ssh-node",
                    "pool": "gpu_exec",
                    "status": "running",
                    "label": "stale-run",
                    "cmd": ["python3", "train.py"],
                    "remote_pgid": 43210,
                    "lease_id": "stale-lease-9",
                    "created_at": time.time() - 60,
                }
            )
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-1": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                    "ssh-node": {"enabled": True, "transport": "ssh", "ssh_target": "mock-ssh"},
                },
            )
            fake_gpu = _FakeGPUManager()
            reap_event = threading.Event()
            reaped_orphans: list[tuple[str, str, int | None]] = []

            def fake_reaper(target: str, job_id: str, remote_pgid: int | None = None, **kwargs: Any) -> dict[str, Any]:
                reaped_orphans.append((target, job_id, remote_pgid))
                reap_event.set()
                return {"ok": True, "reaped": True}

            mgr = FleetManager(
                config_path=cfg,
                store=store,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=data_dir,
                watchdog_interval_sec=0.1,
                remote_reaper=fake_reaper,
                register_colab_hook=False,
            )
            mgr.start()
            try:
                orphan = store.get_fleet_job("job-orphan-1")
                self.assertIsNotNone(orphan)
                self.assertEqual(orphan["status"], "aborted")
                self.assertTrue(reap_event.wait(timeout=3.0))
                self.assertEqual(reaped_orphans[0], ("mock-ssh", "job-orphan-1", 43210))
                self.assertTrue(any(c["lease_id"] == "stale-lease-9" and c["auto_reaped"] for c in fake_gpu.release_calls))

                # Dead owner_pid watchdog test
                dummy_owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
                child_pid_file = root / "child.pid"
                sub = mgr.submit_exec(
                    node="local-1",
                    pool="cpu_build",
                    owner_pid=dummy_owner.pid,
                    cmd=[
                        sys.executable, "-c",
                        f"import os, pathlib, time; pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)",
                    ],
                )
                jid = sub["job_id"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not child_pid_file.exists():
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.exists())
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                self.assertTrue(_pid_is_alive_non_zombie(child_pid))

                # Kill owner_pid; watchdog must reap child process group automatically
                dummy_owner.kill()
                dummy_owner.wait(timeout=5.0)
                final = _wait_for_job(mgr, jid, timeout_sec=5.0)
                self.assertEqual(final["status"], "cancelled")
                self.assertIn("owner_pid", final["error"])
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and _pid_is_alive_non_zombie(child_pid):
                    time.sleep(0.05)
                self.assertFalse(_pid_is_alive_non_zombie(child_pid))
            finally:
                mgr.stop()


class TestFleetHTTPAPI(unittest.TestCase):
    def test_token_enforcement_and_full_http_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "hello.txt").write_text("hi", encoding="utf-8")
            cfg = root / "hosts.json"
            cfg.write_text(
                json.dumps(
                    {
                        "hosts": {
                            "loc": {
                                "enabled": True,
                                "transport": "local",
                                "gpu_mode": "dedicated",
                                "forbid_flags": ["--no-rehold"],
                                "forbid_gpus": [3],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            store = ReviewStateStore(root / "data")
            mgr = FleetManager(
                config_path=cfg,
                store=store,
                data_dir=root / "data",
                register_colab_hook=False,
            )
            secret = "test-secret-fleet-token-12345"
            httpd = create_sidecar_server(port=0, ui_token=secret, fleet_manager=mgr)
            port = httpd.server_address[1]
            base = f"http://127.0.0.1:{port}"
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # 1) HARD SECURITY INVARIANT: ALL /fleet/* methods reject missing/wrong/query/non-ASCII token
                for method, path, payload in (
                    ("GET", "/fleet/nodes", None),
                    ("GET", "/fleet/nodes?token=" + secret, None),
                    ("GET", "/fleet/jobs/job-missing", None),
                    ("POST", "/fleet/sync?token=" + secret, {"worktree": str(wt), "nodes": ["loc"]}),
                    ("POST", "/fleet/exec?token=" + secret, {"node": "loc", "cmd": ["echo", "nope"]}),
                    ("POST", "/fleet/reload?token=" + secret, {}),
                    ("DELETE", "/fleet/jobs/job-missing?token=" + secret, None),
                ):
                    code, _ = _http_json(f"{base}{path}", method=method, token=None, body=payload)
                    self.assertEqual(code, 401, f"{method} {path} without token returned {code}")
                    code, _ = _http_json(f"{base}{path}", method=method, token="wrong-token", body=payload)
                    self.assertEqual(code, 401, f"{method} {path} with wrong token returned {code}")
                # Non-ASCII token header must yield clean 401 (never TypeError/500)
                import http.client
                conn_na = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn_na.putrequest("GET", "/fleet/nodes")
                    conn_na.putheader("X-Sidecar-Token", "t\u00e9st".encode("latin-1"))
                    conn_na.endheaders()
                    resp_na = conn_na.getresponse()
                    self.assertEqual(resp_na.status, 401)
                    resp_na.read()
                finally:
                    conn_na.close()

                # 2) GET /fleet/nodes
                code, nodes_resp = _http_json(f"{base}/fleet/nodes", token=secret)
                self.assertEqual(code, 200)
                self.assertTrue(nodes_resp["ok"])
                self.assertIn("loc", nodes_resp["nodes"])

                # 3) POST /fleet/sync (local noop + invalid timeout_sec -> 400 + failing sync -> 502)
                code, sync_resp = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(wt), "nodes": ["loc"]},
                )
                self.assertEqual(code, 200)
                self.assertTrue(sync_resp["ok"])
                self.assertEqual(sync_resp["results"]["loc"]["method"], "local_noop")

                code, _ = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(wt), "nodes": ["loc"], "timeout_sec": "bad"},
                )
                self.assertEqual(code, 400)
                code, _ = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(wt), "nodes": ["loc"], "timeout_sec": -1},
                )
                self.assertEqual(code, 400)
                code, unknown_sync = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(wt), "nodes": ["no-such-node"]},
                )
                self.assertEqual(code, 404)
                self.assertEqual(unknown_sync.get("reason"), "unknown_node")
                with self.assertRaises(FleetValidationError) as ctx:
                    mgr.sync_worktree(worktree=str(wt), nodes=["loc"], timeout_sec=float("inf"))
                self.assertEqual(ctx.exception.status_code, 400)
                with self.assertRaises(FleetValidationError) as ctx:
                    mgr.sync_worktree(worktree=str(wt), nodes=["loc"], timeout_sec=float("nan"))
                self.assertEqual(ctx.exception.status_code, 400)
                code, fail_sync = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(root / "does-not-exist"), "nodes": ["loc"]},
                )
                self.assertEqual(code, 400)
                self.assertFalse(fail_sync["ok"])
                with mock.patch.object(mgr, "_sync_single_node", return_value={"ok": False, "error": "boom"}):
                    code, s502 = _http_json(
                        f"{base}/fleet/sync",
                        method="POST",
                        token=secret,
                        body={"worktree": str(wt), "nodes": ["loc"]},
                    )
                self.assertEqual(code, 502)
                self.assertFalse(s502["ok"])

                # 4) Validation 400
                code, bad_resp = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "loc", "needs_gpu": True, "cmd": ["echo", "--no-rehold"]},
                )
                self.assertEqual(code, 400)
                self.assertEqual(bad_resp.get("reason"), "forbidden_flag")

                # 5) POST /fleet/exec + GET /fleet/jobs/{id} incremental log + wait_sec
                code, exec_resp = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={
                        "node": "loc",
                        "pool": "cpu_build",
                        "label": "stream-test",
                        "cmd": [sys.executable, "-c", "import time; print('LINE1', flush=True); time.sleep(0.05); print('LINE2', flush=True)"],
                    },
                )
                self.assertEqual(code, 202)
                jid = exec_resp["job_id"]

                code, chunk1 = _http_json(f"{base}/fleet/jobs/{jid}?offset=0&limit=6&wait_sec=5", token=secret)
                self.assertEqual(code, 200)
                self.assertEqual(chunk1["job"]["log_chunk"], "LINE1\n")
                self.assertEqual(chunk1["job"]["next_offset"], 6)

                code, chunk2 = _http_json(
                    f"{base}/fleet/jobs/{jid}?offset=6&limit=1024&wait_sec=5",
                    token=secret,
                )
                self.assertEqual(code, 200)
                self.assertIn("LINE2", chunk2["job"]["log_chunk"])
                # Wait until terminal EOF
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    code, fin = _http_json(f"{base}/fleet/jobs/{jid}?offset=0&limit=1024&wait_sec=1", token=secret)
                    if fin["job"]["eof"]:
                        break
                self.assertTrue(fin["job"]["eof"])
                self.assertEqual(fin["job"]["status"], "succeeded")

                # 6) DELETE /fleet/jobs/{id} cancels running job cleanly (and 404 on unknown)
                code, _ = _http_json(f"{base}/fleet/jobs/nonexistent", method="DELETE", token=secret)
                self.assertEqual(code, 404)

                code, slow_resp = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "loc", "pool": "cpu_build", "cmd": [sys.executable, "-c", "import time; time.sleep(30)"]},
                )
                self.assertEqual(code, 202)
                slow_id = slow_resp["job_id"]
                code, del_resp = _http_json(f"{base}/fleet/jobs/{slow_id}", method="DELETE", token=secret)
                self.assertEqual(code, 200)
                self.assertTrue(del_resp["ok"])
                self.assertEqual(del_resp["status"], "cancelled")
                self.assertTrue(del_resp["reaped"])

                # Idempotent repeat DELETE
                code, del2 = _http_json(f"{base}/fleet/jobs/{slow_id}", method="DELETE", token=secret)
                self.assertEqual(code, 200)
                self.assertEqual(del2["status"], "cancelled")
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=2.0)


class TestFleetSyncCancelAndColabTimeout(unittest.TestCase):
    def _write_cfg(self, path: Path, hosts: dict[str, Any]) -> Path:
        path.write_text(json.dumps({"schema_version": 1, "hosts": hosts}), encoding="utf-8")
        return path

    @staticmethod
    def _atomic_pid_writer_py(pids_file: Path, *, ignore_sigterm_grandchild: bool = False) -> str:
        tmp_path = pids_file.with_suffix(pids_file.suffix + ".tmp")
        gc_code = (
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
            if ignore_sigterm_grandchild
            else "import time; time.sleep(30)"
        )
        return (
            f"grandchild = subprocess.Popen([sys.executable, '-c', {gc_code!r}])\n"
            f"_tmp = pathlib.Path({str(tmp_path)!r})\n"
            f"_dst = pathlib.Path({str(pids_file)!r})\n"
            "_tmp.write_text(json.dumps({'pid': os.getpid(), 'sid': os.getsid(0), 'grandchild': grandchild.pid}))\n"
            "os.replace(_tmp, _dst)\n"
        )

    def _wait_read_json(self, path: Path, timeout_sec: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    last_err = exc
            time.sleep(0.02)
        self.fail(f"Timed out waiting for valid JSON at {path} (last_err={last_err})")

    def _force_kill_recorded(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        for key in ("grandchild", "pid"):
            pid = info.get(key)
            if isinstance(pid, int) and pid > 1 and _pid_is_alive_non_zombie(pid):
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass

    def _wait_pids_dead(self, pids: list[int], timeout_sec: float = 3.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if all(not _pid_is_alive_non_zombie(pid) for pid in pids):
                return
            time.sleep(0.05)
        alive = [pid for pid in pids if _pid_is_alive_non_zombie(pid)]
        self.fail(f"Leaked live processes after cancel/timeout: {alive}")

    def test_sync_worktree_ssh_rsync_cancels_child_pgid_promptly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "a.txt").write_text("hello", encoding="utf-8")
            pids_file = root / "rsync_pids.json"

            fake_ssh = root / "fake_ssh.py"
            fake_ssh.write_text(f"#!{sys.executable}\nimport sys; sys.exit(0)\n", encoding="utf-8")
            fake_ssh.chmod(0o755)

            fake_rsync = root / "fake_rsync.py"
            fake_rsync.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                + self._atomic_pid_writer_py(pids_file)
                + "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_rsync.chmod(0o755)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "ssh-r": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "mock-host",
                        "worktree_root": "/tmp/remote_wt",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_warmer=lambda target, **kw: True,
                reap_grace_sec=0.5,
                register_colab_hook=False,
            )

            ext_cancel = threading.Event()
            holder: dict[str, Any] = {}

            def _run_sync() -> None:
                holder["t0"] = time.monotonic()
                holder["res"] = mgr.sync_worktree(
                    worktree=str(wt),
                    nodes=["ssh-r"],
                    timeout_sec=30.0,
                    cancel_event=ext_cancel,
                )
                holder["elapsed"] = time.monotonic() - holder["t0"]

            th: threading.Thread | None = None
            try:
                with (
                    mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)),
                    mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value=str(fake_rsync)),
                ):
                    th = threading.Thread(target=_run_sync, daemon=True)
                    th.start()
                    info = self._wait_read_json(pids_file)
                    self.assertEqual(info["pid"], info["sid"], "rsync must run in its own session")
                    ext_cancel.set()
                    th.join(timeout=4.0)
                    self.assertFalse(th.is_alive(), "sync_worktree did not return promptly after cancel")

                res = holder["res"]
                self.assertFalse(res["ok"])
                self.assertIn("cancelled", res["results"]["ssh-r"]["error"])
                self.assertLess(holder["elapsed"], 3.0)
                self._wait_pids_dead([info["pid"], info["grandchild"]])
            finally:
                ext_cancel.set()
                if th is not None:
                    th.join(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_sync_worktree_ssh_tar_pipeline_cancels_both_pgids_promptly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "b.txt").write_text("world", encoding="utf-8")
            pids_file = root / "tar_ssh_pids.json"

            # First ssh call is mkdir (exits 0); second is tar untar (hangs with grandchild)
            call_count = root / "ssh_count"
            fake_ssh = root / "fake_ssh_tar.py"
            fake_ssh.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                f"cf = pathlib.Path({str(call_count)!r})\n"
                "n = int(cf.read_text()) if cf.exists() else 0\n"
                "cf.write_text(str(n + 1))\n"
                "if n == 0:\n"
                "    sys.exit(0)\n"
                + self._atomic_pid_writer_py(pids_file)
                + "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "ssh-tar": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "mock-host",
                        "worktree_root": "/tmp/remote_wt",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_warmer=lambda target, **kw: True,
                reap_grace_sec=0.5,
                register_colab_hook=False,
            )

            ext_cancel = threading.Event()
            holder: dict[str, Any] = {}

            def _run_sync() -> None:
                holder["t0"] = time.monotonic()
                holder["res"] = mgr.sync_worktree(
                    worktree=str(wt),
                    nodes=["ssh-tar"],
                    timeout_sec=30.0,
                    cancel_event=ext_cancel,
                )
                holder["elapsed"] = time.monotonic() - holder["t0"]

            th: threading.Thread | None = None
            try:
                with (
                    mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)),
                    mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value=None),
                ):
                    th = threading.Thread(target=_run_sync, daemon=True)
                    th.start()
                    info = self._wait_read_json(pids_file)
                    self.assertEqual(info["pid"], info["sid"])
                    ext_cancel.set()
                    th.join(timeout=4.0)
                    self.assertFalse(th.is_alive())

                res = holder["res"]
                self.assertFalse(res["ok"])
                self.assertIn("cancelled", res["results"]["ssh-tar"]["error"])
                self.assertLess(holder["elapsed"], 3.0)
                self._wait_pids_dead([info["pid"], info["grandchild"]])
            finally:
                ext_cancel.set()
                if th is not None:
                    th.join(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_sync_worktree_colab_cancels_in_flight_snippet_and_releases_kernel_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "c.txt").write_text("colab-sync", encoding="utf-8")
            pids_file = root / "colab_sync_pids.json"

            fake_colab = root / "fake_colab_hang.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                "_ = sys.stdin.read()\n"
                + self._atomic_pid_writer_py(pids_file)
                + "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-s": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "hang-sync",
                        "colab_transport": "exec",
                        "worktree_root": "/content/wt",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                reap_grace_sec=0.5,
                register_colab_hook=False,
            )

            ext_cancel = threading.Event()
            holder: dict[str, Any] = {}

            def _run_sync() -> None:
                holder["t0"] = time.monotonic()
                holder["res"] = mgr.sync_worktree(
                    worktree=str(wt),
                    nodes=["colab-s"],
                    timeout_sec=30.0,
                    cancel_event=ext_cancel,
                )
                holder["elapsed"] = time.monotonic() - holder["t0"]

            th: threading.Thread | None = None
            try:
                th = threading.Thread(target=_run_sync, daemon=True)
                th.start()
                info = self._wait_read_json(pids_file)
                self.assertEqual(info["pid"], info["sid"], "colab sync must run in its own session")

                ext_cancel.set()
                th.join(timeout=4.0)
                self.assertFalse(th.is_alive(), "colab sync did not exit promptly after cancel")
                self.assertFalse(holder["res"]["ok"])
                self.assertIn("cancelled", holder["res"]["results"]["colab-s"]["error"])
                self.assertLess(holder["elapsed"], 3.0)
                self._wait_pids_dead([info["pid"], info["grandchild"]])

                # Kernel mutex must be released cleanly
                lk = mgr._get_colab_kernel_lock("hang-sync")
                self.assertTrue(lk.acquire(timeout=0.5), "Colab kernel mutex leaked after sync cancel")
                lk.release()
            finally:
                ext_cancel.set()
                if th is not None:
                    th.join(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_sync_worktree_join_deadline_terminates_tracked_proc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "d.txt").write_text("join", encoding="utf-8")
            pids_file = root / "tracked_pids.json"
            unblock = threading.Event()

            def stubborn_syncer(
                ssh_target: str,
                local_worktree: str,
                remote_dest: str,
                *,
                proc_tracker: Any = None,
                **kwargs: Any,
            ) -> dict[str, Any]:
                proc = subprocess.Popen(
                    [
                        sys.executable, "-c",
                        "import json, os, pathlib, subprocess, sys, time\n"
                        + self._atomic_pid_writer_py(pids_file)
                        + "time.sleep(30)\n",
                    ],
                    start_new_session=True,
                )
                assert proc_tracker is not None
                proc_tracker.register(proc)
                try:
                    # Deliberately ignore cancel_event to simulate a stalled worker
                    unblock.wait(timeout=10.0)
                    return {"ok": False, "error": "stubborn"}
                finally:
                    proc_tracker.unregister(proc)
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=2.0)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "ssh-stub": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "mock-host",
                        "worktree_root": "/tmp/remote_wt",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_warmer=lambda target, **kw: True,
                ssh_syncer=stubborn_syncer,
                reap_grace_sec=0.5,
                register_colab_hook=False,
            )
            try:
                t0 = time.monotonic()
                res = mgr.sync_worktree(worktree=str(wt), nodes=["ssh-stub"], timeout_sec=0.6)
                elapsed = time.monotonic() - t0
                self.assertFalse(res["ok"])
                self.assertIn("timed out", res["results"]["ssh-stub"]["error"])
                self.assertLess(elapsed, 5.0)
                info = self._wait_read_json(pids_file, timeout_sec=2.0)
                self.assertEqual(info["pid"], info["sid"])
                self._wait_pids_dead([info["pid"], info["grandchild"]])
            finally:
                unblock.set()
                self._force_kill_recorded(pids_file)

    def test_sigterm_ignoring_grandchild_escalated_to_sigkill_and_reaped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pids_file = root / "sigterm_ign.json"
            proc = subprocess.Popen(
                [
                    sys.executable, "-c",
                    "import json, os, pathlib, subprocess, sys, time\n"
                    + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                    + "time.sleep(30)\n",
                ],
                start_new_session=True,
            )
            try:
                info = self._wait_read_json(pids_file)
                self.assertEqual(info["pid"], info["sid"])
                self.assertTrue(_pid_is_alive_non_zombie(info["grandchild"]))
                t0 = time.monotonic()
                rc = terminate_session_group(proc, timeout_sec=0.3)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.5)
                self.assertNotEqual(rc, 137, "zombie-aware PGID check should reap cleanly without returning 137")
                self._wait_pids_dead([info["pid"], info["grandchild"]])
                self.assertFalse(_pgid_is_alive(info["pid"]))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_direct_child_exited_leaves_sigterm_ignoring_grandchild_reaped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pids_file = root / "exited_parent.json"
            proc = subprocess.Popen(
                [
                    sys.executable, "-c",
                    "import json, os, pathlib, subprocess, sys\n"
                    + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                    + "sys.exit(0)\n",
                ],
                start_new_session=True,
            )
            tracked = TrackedProc(proc)
            try:
                info = self._wait_read_json(pids_file)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and tracked.poll() is None:
                    time.sleep(0.02)
                self.assertEqual(tracked.poll(), 0)
                self.assertTrue(_pid_is_alive_non_zombie(info["grandchild"]))
                self.assertTrue(_pgid_is_alive(info["pid"]))

                tracked.cleanup_if_alive(timeout_sec=0.25)
                self._wait_pids_dead([info["grandchild"]])
                self.assertFalse(_pgid_is_alive(info["pid"]))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_sync_proc_tracker_identity_keying_and_batched_terminate_all(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tracker = SyncProcTracker()
            # Each child atomically writes a ready file AFTER installing SIG_IGN
            procs: list[subprocess.Popen[Any]] = []
            ready_files: list[Path] = []
            try:
                for i in range(3):
                    rf = root / f"ready_{i}"
                    ready_files.append(rf)
                    ign = (
                        "import os, pathlib, signal, time; "
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        f"t = pathlib.Path({str(rf) + '.tmp'!r}); d = pathlib.Path({str(rf)!r}); "
                        "t.write_text('1'); os.replace(t, d); "
                        "time.sleep(30)"
                    )
                    p = subprocess.Popen([sys.executable, "-c", ign], start_new_session=True)
                    procs.append(p)
                    tracker.register(p)

                # Wait until ALL 3 children have installed SIG_IGN (no timing race!)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not all(rf.exists() for rf in ready_files):
                    time.sleep(0.02)
                self.assertTrue(all(rf.exists() for rf in ready_files), "children did not install SIG_IGN in time")

                # A distinct object impersonating procs[0]'s PID must NOT unregister the real entry
                class _FakeDup:
                    pid = procs[0].pid

                tracker.unregister(_FakeDup())  # type: ignore[arg-type]
                t0 = time.monotonic()
                killed = tracker.terminate_all(timeout_sec=0.35)
                elapsed = time.monotonic() - t0
                self.assertEqual(killed, 3)
                # Sequential 3 * 0.35s = 1.05s+ before SIGKILL; batched finishes around ~0.4-0.5s
                self.assertLess(elapsed, 0.9, f"two-phase batched terminate_all took {elapsed:.2f}s (expected shared window)")
                self._wait_pids_dead([p.pid for p in procs])
            finally:
                for p in procs:
                    tracker.unregister(p)
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=2.0)

    def test_sync_proc_tracker_kills_pre_exited_parent_leaving_sigterm_ignoring_grandchild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pids_file = root / "pre_exited_tracker.json"
            tracker = SyncProcTracker()
            proc = subprocess.Popen(
                [
                    sys.executable, "-c",
                    "import json, os, pathlib, subprocess, sys\n"
                    + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                    + "sys.exit(0)\n",
                ],
                start_new_session=True,
            )
            tracked = tracker.register(proc)
            try:
                info = self._wait_read_json(pids_file)
                # Wait for direct child to exit WITHOUT calling tracked.poll()!
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                    time.sleep(0.02)
                self.assertTrue(_pid_is_alive_non_zombie(info["grandchild"]))
                self.assertTrue(_pgid_is_alive(info["pid"]))

                killed = tracker.terminate_all(timeout_sec=0.25)
                self.assertEqual(killed, 1, "terminate_all must probe and kill leftover PGID even when parent exited")
                self._wait_pids_dead([info["grandchild"]])
                self.assertFalse(_pgid_is_alive(info["pid"]))
                # Subsequent cleanup_if_alive must stay safe and see no live group
                tracked.cleanup_if_alive(timeout_sec=0.25)
                self.assertFalse(_pgid_is_alive(info["pid"]))
            finally:
                tracker.unregister(proc)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_sync_worktree_ssh_tar_timeout_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "t.txt").write_text("tar-timeout", encoding="utf-8")
            fake_ssh = root / "fake_ssh_ok.py"
            fake_ssh.write_text(f"#!{sys.executable}\nimport sys; sys.exit(0)\n", encoding="utf-8")
            fake_ssh.chmod(0o755)
            fake_tar = root / "fake_tar_hang.py"
            fake_tar.write_text(f"#!{sys.executable}\nimport time; time.sleep(30)\n", encoding="utf-8")
            fake_tar.chmod(0o755)

            real_popen = subprocess.Popen

            def _popen_patch(argv: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
                if argv and argv[0] == "tar":
                    return real_popen([str(fake_tar)], *args, **kwargs)
                return real_popen(argv, *args, **kwargs)

            with (
                mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)),
                mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value=None),
                mock.patch("server.fleet_ssh.subprocess.Popen", side_effect=_popen_patch),
            ):
                t0 = time.monotonic()
                res = sync_worktree_ssh(
                    "mock-host",
                    str(wt),
                    "/tmp/remote_wt",
                    control_dir=root / "ssh-ctrl",
                    timeout_sec=0.4,
                    reap_grace_sec=0.3,
                )
                elapsed = time.monotonic() - t0
            self.assertFalse(res["ok"])
            self.assertEqual(res["method"], "tar_ssh")
            self.assertIn("timed out", res["error"])
            self.assertLess(elapsed, 2.5)

    def test_sync_colab_respects_blocked_session_lock_and_legacy_ssh_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            (wt / "e.txt").write_text("compat", encoding="utf-8")

            # 1) Legacy SSH callbacks (without cancel_event/proc_tracker/reap_grace_sec) still work
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "ssh-legacy": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "legacy-host",
                        "worktree_root": "/tmp/remote_wt",
                    },
                    "colab-locked": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "locked-sess-test",
                        "colab_transport": "exec",
                        "worktree_root": "/content/wt",
                    },
                },
            )
            legacy_warmed: list[str] = []

            def legacy_warmer(ssh_target: str, control_dir: Any = None) -> bool:
                legacy_warmed.append(ssh_target)
                return True

            def legacy_syncer(
                ssh_target: str,
                local_worktree: str,
                remote_dest: str,
                control_dir: Any = None,
                timeout_sec: float = 120.0,
            ) -> dict[str, Any]:
                return {"ok": True, "method": "legacy", "dest": remote_dest}

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=root / "gpu_locks",
                ssh_master_warmer=legacy_warmer,
                ssh_syncer=legacy_syncer,
                colab_bin_resolver=lambda: "/bin/true",
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            res_ssh = mgr.sync_worktree(worktree=str(wt), nodes=["ssh-legacy"], timeout_sec=5.0)
            self.assertTrue(res_ssh["ok"], res_ssh)
            self.assertEqual(legacy_warmed, ["legacy-host"])
            self.assertEqual(res_ssh["results"]["ssh-legacy"]["method"], "legacy")

            # 2) Held _get_session_lock must NOT block _sync_colab_node OR _exec_colab past timeout_sec
            sess_lock = _get_session_lock("locked-sess-test")
            self.assertTrue(sess_lock.acquire(timeout=1.0))
            try:
                t0 = time.monotonic()
                res_colab = mgr.sync_worktree(worktree=str(wt), nodes=["colab-locked"], timeout_sec=0.3)
                elapsed = time.monotonic() - t0
                self.assertFalse(res_colab["ok"])
                self.assertIn("session lock", res_colab["results"]["colab-locked"]["error"])
                self.assertLess(elapsed, 2.0)

                t1 = time.monotonic()
                sub = mgr.submit_exec(
                    node="colab-locked",
                    pool="cpu_build",
                    cmd=["echo", "blocked"],
                    timeout_sec=1.0,
                )
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=4.0)
                elapsed_exec = time.monotonic() - t1
                self.assertEqual(fin["status"], "timeout", fin)
                self.assertIn("session lock", fin["error"])
                self.assertLess(elapsed_exec, 3.0)
            finally:
                sess_lock.release()

    def test_colab_exec_hard_client_timeout_reaps_pgid_and_releases_locks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_dir = root / "gpu_locks"
            pids_file = root / "colab_exec_pids.json"

            # Simulate real live colab CLI hang: ignores `--timeout 10`, spawns grandchild, stalls forever
            fake_colab = root / "fake_colab_exec_hang.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                "_ = sys.stdin.read()\n"
                + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                + "print('kernel-stalled-line', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-hang": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "hang-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            # Huge watchdog interval so this test proves _exec_colab enforces the hard client deadline itself
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.5,
                register_colab_hook=False,
            )

            try:
                t0 = time.monotonic()
                sub = mgr.submit_exec(
                    node="colab-hang",
                    pool="gpu_exec",
                    cmd=[sys.executable, "-c", "print('never')"],
                    label="hang-test",
                    timeout_sec=1.0,
                )
                jid = sub["job_id"]
                final = _wait_for_job(mgr, jid, timeout_sec=5.0)
                elapsed = time.monotonic() - t0

                self.assertEqual(final["status"], "timeout", final)
                self.assertIn("timeout", final["error"])
                self.assertLess(elapsed, 4.0)
                info = self._wait_read_json(pids_file, timeout_sec=2.0)
                self.assertEqual(info["pid"], info["sid"], "colab exec must run in its own session")
                self._wait_pids_dead([info["pid"], info["grandchild"]])

                # Log captured streamed line emitted before stall
                log_resp = mgr.get_job(jid)["job"]
                self.assertIn("kernel-stalled-line", log_resp["log_chunk"])

                # Both kernel mutex AND default_gpu_lock_dir() flock must already be released
                lk = mgr._get_colab_kernel_lock("hang-l4")
                self.assertTrue(lk.acquire(timeout=0.5), "Colab kernel mutex leaked after timeout")
                lk.release()
                holder_after = _probe_colab_session_lock("hang-l4", lock_dir=lock_dir, backend_session_map={})
                self.assertIsNone(holder_after, "Colab GPU flock leaked after timeout")
                self.assertNotIn("hang-l4", mgr._colab_procs)
            finally:
                self._force_kill_recorded(pids_file)

    def test_colab_exec_large_stdin_and_no_trailing_newline_exit_marker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_colab = root / "fake_colab_nolf.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "data = sys.stdin.read()\n"
                "assert len(data) > 100_000, f'expected large stdin, got {len(data)}'\n"
                "sys.stdout.write('no-nl-line\\n__RP_EXIT__=0')\n"
                "sys.stdout.flush()\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-big": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "big-stdin",
                        "colab_transport": "exec",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            sub = mgr.submit_exec(
                node="colab-big",
                pool="cpu_build",
                cmd=["echo", "ok"],
                env={"BIG_PAYLOAD": "x" * 120_000},
                timeout_sec=5.0,
            )
            final = _wait_for_job(mgr, sub["job_id"], timeout_sec=5.0)
            self.assertEqual(final["status"], "succeeded", final)
            self.assertEqual(final["exit_code"], 0)
            log_resp = mgr.get_job(sub["job_id"])["job"]
            self.assertIn("no-nl-line", log_resp["log_chunk"])
            self.assertNotIn("__RP_EXIT__", log_resp["log_chunk"])

    def test_read_log_chunk_preserves_multibyte_utf8_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {"local-cpu": {"enabled": True, "transport": "local", "gpu_mode": "none"}},
            )
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)

            sample = "abc你好世界├─┤└┘🚀🔥xyz\n"
            log_path = root / "utf8.log"
            raw_sample = sample.encode("utf-8")
            log_path.write_bytes(raw_sample)

            for lim in range(4, 13):
                offset = 0
                parts: list[str] = []
                steps = 0
                while offset < len(raw_sample):
                    chunk, next_off, fsize = mgr._read_log_chunk(str(log_path), offset=offset, limit=lim)
                    self.assertEqual(fsize, len(raw_sample))
                    self.assertGreater(next_off, offset, f"stalled at offset={offset} limit={lim}")
                    self.assertNotIn("\ufffd", chunk, f"spurious U+FFFD at limit={lim}, offset={offset}: {chunk!r}")
                    parts.append(chunk)
                    offset = next_off
                    steps += 1
                    self.assertLessEqual(steps, len(raw_sample) + 1)
                self.assertEqual("".join(parts), sample)

            # Tiny limits (< 4) still guarantee strictly positive forward progress
            for lim in (1, 2, 3):
                offset = 0
                steps = 0
                while offset < len(raw_sample):
                    _chunk, next_off, _fsize = mgr._read_log_chunk(str(log_path), offset=offset, limit=lim)
                    self.assertGreater(next_off, offset, f"stalled at tiny limit={lim} offset={offset}")
                    offset = next_off
                    steps += 1
                    self.assertLessEqual(steps, len(raw_sample) + 1)

            # Genuinely invalid UTF-8 bytes & truncated bytes at EOF emit U+FFFD and advance cleanly
            invalid_cases = [
                b"ok\xff\x80\xfe\xe0\x80done",
                b"prefix\xe4\xbd",
                b"a\xf0\x9f\x98 b",
                b"\xe4\xbd\x20tail",
            ]
            for idx, payload in enumerate(invalid_cases):
                bad_log = root / f"bad_{idx}.log"
                bad_log.write_bytes(payload)
                for lim in (4, 5, 6, len(payload)):
                    offset = 0
                    chunks: list[str] = []
                    steps = 0
                    while offset < len(payload):
                        chunk, next_off, _fsize = mgr._read_log_chunk(str(bad_log), offset=offset, limit=lim)
                        self.assertGreater(next_off, offset, f"stalled on invalid payload {idx} limit={lim}")
                        chunks.append(chunk)
                        offset = next_off
                        steps += 1
                        self.assertLessEqual(steps, len(payload) + 1)
                    self.assertIn("\ufffd", "".join(chunks))

    def test_exec_local_releases_gpu_lease_before_terminal_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-gpu": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_mode": "held",
                        "gpu_index": 0,
                        "max_concurrent_cpu": 2,
                    }
                },
            )
            fake_gpu = _FakeGPUManager()
            observed_in_release: list[tuple[str, str]] = []
            orig_release = fake_gpu.release_lease
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                gpu_manager=fake_gpu,
                register_colab_hook=False,
            )

            def _checked_release(lease_id: str, on_change: Any = None) -> dict[str, Any]:
                with mgr._lock:
                    for jid, rec in mgr._jobs.items():
                        if rec.lease_id == lease_id:
                            observed_in_release.append((jid, rec.status))
                time.sleep(0.05)  # widen window so polling callers would catch any premature terminal status
                return orig_release(lease_id, on_change=on_change)

            fake_gpu.release_lease = _checked_release  # type: ignore[method-assign]

            for exit_code, expected_status in ((0, "succeeded"), (3, "failed")):
                sub = mgr.submit_exec(
                    node="local-gpu",
                    needs_gpu=True,
                    cmd=[sys.executable, "-c", f"import sys; sys.exit({exit_code})"],
                    label=f"order-{exit_code}",
                )
                jid = sub["job_id"]
                seen_terminal_with_lease_held = False
                deadline = time.monotonic() + 10.0
                final_job: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    final_job = mgr.get_job(jid)["job"]
                    if final_job["status"] in TERMINAL_STATUSES:
                        with fake_gpu.lock:
                            if fake_gpu.active_leases:
                                seen_terminal_with_lease_held = True
                        break
                    time.sleep(0.005)
                self.assertEqual(final_job["status"], expected_status, final_job)
                self.assertFalse(
                    seen_terminal_with_lease_held,
                    f"lease still active when caller observed terminal status for {jid}",
                )

            self.assertEqual(len(observed_in_release), 2)
            for jid, status_during_release in observed_in_release:
                self.assertNotIn(
                    status_during_release,
                    TERMINAL_STATUSES,
                    f"job {jid} reached terminal status {status_during_release!r} before release_lease()",
                )

    def test_colab_exec_probes_and_keepalive_reap_process_group_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_dir = root / "colab-cfg"
            cfg_dir.mkdir()
            lock_dir = root / "gpu-locks"
            lock_dir.mkdir()
            sess_name = "probe-hang-l4"
            (cfg_dir / "sessions.json").write_text(
                json.dumps(
                    {
                        sess_name: {
                            "name": sess_name,
                            "accelerator": "L4",
                            "status": "active",
                            "running": None,
                            "last_execution": None,
                        }
                    }
                ),
                encoding="utf-8",
            )

            real_popen = subprocess.Popen

            def _make_fake_colab(pids_file: Path) -> Path:
                script = root / f"fake_colab_{pids_file.stem}.py"
                script.write_text(
                    f"#!{sys.executable}\n"
                    "import json, os, pathlib, signal, subprocess, sys, time\n"
                    "args = sys.argv[1:]\n"
                    "if 'new' in args or 'usage' in args:\n"
                    "    print('ok')\n"
                    "    sys.exit(0)\n"
                    "if 'exec' not in args:\n"
                    "    sys.exit(0)\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "gc = subprocess.Popen(\n"
                    "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
                    "    stdin=subprocess.DEVNULL,\n"
                    ")\n"
                    f"pathlib.Path({str(pids_file)!r}).write_text(json.dumps({{'pid': os.getpid(), 'sid': os.getsid(0), 'grandchild': gc.pid}}))\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                script.chmod(0o755)
                return script

            class _ShortTimeoutPopen:
                def __init__(self, args: list[str], **kwargs: Any) -> None:
                    self._is_exec = isinstance(args, list) and "exec" in args
                    if self._is_exec:
                        observed_kwargs.append(dict(kwargs))
                    self._proc = real_popen(args, **kwargs)

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._proc, name)

                def communicate(self, input: Any = None, timeout: float | None = None) -> Any:
                    if self._is_exec and timeout is not None:
                        wait_deadline = time.monotonic() + 3.0
                        while active_pids_file is not None and not active_pids_file.exists():
                            if time.monotonic() >= wait_deadline:
                                break
                            time.sleep(0.02)
                        eff_timeout = min(timeout, 0.25)
                    else:
                        eff_timeout = timeout
                    return self._proc.communicate(input=input, timeout=eff_timeout)

            def _assert_spawn_hardening(label: str) -> None:
                self.assertTrue(observed_kwargs, f"{label}: expected colab exec Popen call")
                kw = observed_kwargs[-1]
                self.assertIs(kw.get("start_new_session"), True, f"{label}: missing start_new_session=True")
                if sys.platform.startswith("linux"):
                    self.assertTrue(callable(kw.get("preexec_fn")), f"{label}: missing PR_SET_PDEATHSIG preexec_fn")

            def _verify_reaped(pids_file: Path, label: str) -> None:
                info = self._wait_read_json(pids_file, timeout_sec=3.0)
                self.assertEqual(info["pid"], info["sid"], f"{label}: colab exec must run in own session")
                self._wait_pids_dead([info["pid"], info["grandchild"]], timeout_sec=4.0)
                with _OWN_COLAB_PIDS_LOCK:
                    self.assertNotIn(info["pid"], _OWN_COLAB_PIDS, f"{label}: leaked own colab PID")
                lk = _get_session_lock(sess_name)
                self.assertTrue(lk.acquire(blocking=False), f"{label}: session lock leaked after timeout")
                lk.release()

            # 1) probe_colab_sessions_telemetry
            pids1 = root / "pids_telemetry.json"
            active_pids_file: Path | None = pids1
            colab1 = _make_fake_colab(pids1)
            observed_kwargs: list[dict[str, Any]] = []
            try:
                with (
                    mock.patch("server.colab_info.resolve_colab_bin", return_value=str(colab1)),
                    mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                    mock.patch("server.colab_info.subprocess.Popen", side_effect=_ShortTimeoutPopen),
                ):
                    res = probe_colab_sessions_telemetry(sess_name, config_dir=cfg_dir, lock_dir=lock_dir)
                self.assertIn(sess_name, res["errors"])
                self.assertIn("超时", res["errors"][sess_name])
                _assert_spawn_hardening("telemetry")
                with _PROBE_PROCS_LOCK:
                    self.assertNotIn(sess_name, _PROBE_PROCS)
                _verify_reaped(pids1, "telemetry")
            finally:
                self._force_kill_recorded(pids1)

            # 2) ColabPollerManager post-assign `colab exec` nvidia-smi probe
            pids2 = root / "pids_poller.json"
            active_pids_file = pids2
            colab2 = _make_fake_colab(pids2)
            observed_kwargs.clear()
            poller = ColabPollerManager()
            stop_ev = threading.Event()
            poller._stop_event = stop_ev
            try:
                with (
                    mock.patch("server.colab_info.subprocess.Popen", side_effect=_ShortTimeoutPopen),
                    mock.patch("server.colab_info.build_colab_subprocess_env", return_value=dict(os.environ)),
                ):
                    poller._run_loop(stop_ev, str(colab2), "L4", sess_name, False, 60.0, None)
                _assert_spawn_hardening("poller")
                self.assertIsNone(poller._probe_proc)
                _verify_reaped(pids2, "poller")
            finally:
                stop_ev.set()
                self._force_kill_recorded(pids2)

            # 3) ColabKeepaliveManager.tick_once
            pids3 = root / "pids_keepalive.json"
            active_pids_file = pids3
            colab3 = _make_fake_colab(pids3)
            observed_kwargs.clear()
            ka = ColabKeepaliveManager(config_dir=cfg_dir, lock_dir=lock_dir, tick_sec=0.05)
            try:
                with (
                    mock.patch("server.colab_info.resolve_colab_bin", return_value=str(colab3)),
                    mock.patch("server.colab_info.subprocess.Popen", side_effect=_ShortTimeoutPopen),
                ):
                    state = ka.tick_once(now=1_750_000_000.0)
                self.assertEqual(state["sessions"][sess_name]["last_status"], "error")
                _assert_spawn_hardening("keepalive")
                self.assertIsNone(ka._ping_proc)
                _verify_reaped(pids3, "keepalive")
            finally:
                self._force_kill_recorded(pids3)

            # 4) Verify _reap_colab_exec_timeout closes all pipes & waits on normal return, TimeoutExpired, and OSError
            for outcome in ("ok", "timeout", "oserror"):
                fake_proc = mock.MagicMock()
                fake_proc.pid = 0  # exercise mock-safe kill fallback without touching real PGIDs
                fake_proc.poll.return_value = None
                fake_proc.stdin = mock.MagicMock()
                fake_proc.stdout = mock.MagicMock()
                fake_proc.stderr = mock.MagicMock()
                if outcome == "ok":
                    fake_proc.communicate.return_value = ("", "")
                elif outcome == "timeout":
                    fake_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd="colab", timeout=1.0)
                else:
                    fake_proc.communicate.side_effect = OSError("broken pipe")
                _reap_colab_exec_timeout(fake_proc, timeout_sec=0.2)
                fake_proc.stdin.close.assert_called_once()
                fake_proc.stdout.close.assert_called_once()
                fake_proc.stderr.close.assert_called_once()
                fake_proc.wait.assert_called_once_with(timeout=0.2)

    def test_colab_kernel_lock_wait_does_not_burn_exec_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_dir = root / "gpu_locks"
            fake_colab = root / "fake_colab_exec.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "code = sys.stdin.read()\n"
                "ns = {'__name__': '__main__'}\n"
                "exec(compile(code, '<mock_colab>', 'exec'), ns)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-q": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "queue-deadline-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: {**os.environ, "HOME": str(root / "fake_home")},
                watchdog_interval_sec=0.1,
                register_colab_hook=False,
            )
            mgr.start()
            try:
                # 1) Long gpu_exec holds kernel_lock for 1.5s; short cpu_build (timeout_sec=1.0)
                #    queued behind it must NOT time out while waiting for kernel_lock.
                gpu_sub = mgr.submit_exec(
                    node="colab-q",
                    pool="gpu_exec",
                    cmd=[sys.executable, "-c", "import time; time.sleep(1.5); print('gpu-done')"],
                    label="gpu-holder",
                    timeout_sec=10.0,
                )
                time.sleep(0.15)
                cpu_sub = mgr.submit_exec(
                    node="colab-q",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('cleanup-ok')"],
                    label="short-cleanup",
                    timeout_sec=1.0,
                )
                gpu_fin = _wait_for_job(mgr, gpu_sub["job_id"], timeout_sec=6.0)
                cpu_fin = _wait_for_job(mgr, cpu_sub["job_id"], timeout_sec=6.0)
                self.assertEqual(gpu_fin["status"], "succeeded", gpu_fin)
                self.assertEqual(cpu_fin["status"], "succeeded", cpu_fin)
                self.assertEqual(cpu_fin["exit_code"], 0)
                cpu_log = mgr.get_job(cpu_sub["job_id"])["job"]["log_chunk"]
                self.assertIn("cleanup-ok", cpu_log)
                self.assertNotIn("__RP_START__", cpu_log)

                # 2) Explicit short queue_timeout_sec bounds kernel_lock wait cleanly.
                lk = mgr._get_colab_kernel_lock("queue-deadline-l4")
                self.assertTrue(lk.acquire(timeout=1.0))
                try:
                    qt_sub = mgr.submit_exec(
                        node="colab-q",
                        pool="cpu_build",
                        cmd=[sys.executable, "-c", "print('never')"],
                        label="queue-timeout",
                        timeout_sec=5.0,
                        queue_timeout_sec=0.3,
                    )
                    qt_fin = _wait_for_job(mgr, qt_sub["job_id"], timeout_sec=3.0)
                    self.assertEqual(qt_fin["status"], "timeout", qt_fin)
                    self.assertIn("kernel mutex", qt_fin["error"])
                finally:
                    lk.release()
            finally:
                mgr.stop()

    def test_colab_transient_retry_pre_exec_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_dir = root / "gpu_locks"
            pre_calls = root / "pre_calls.txt"
            pre_effect = root / "pre_effect.txt"
            post_calls = root / "post_calls.txt"
            post_effect = root / "post_effect.txt"

            fake_pre = root / "fake_colab_pre_drop.py"
            fake_pre.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"calls_p = pathlib.Path({str(pre_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "code = sys.stdin.read()\n"
                "if n == 1:\n"
                "    sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "    sys.stdout.flush()\n"
                "    sys.exit(1)\n"
                "ns = {'__name__': '__main__'}\n"
                "exec(compile(code, '<mock_colab>', 'exec'), ns)\n",
                encoding="utf-8",
            )
            fake_pre.chmod(0o755)

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-r": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "retry-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            mgr_pre = FleetManager(
                config_path=cfg,
                data_dir=root / "data_pre",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_pre),
                colab_env_builder=lambda: {**os.environ, "HOME": str(root / "fake_home_pre")},
                register_colab_hook=False,
            )
            with mock.patch("server.fleet.random.uniform", return_value=0.05):
                sub_pre = mgr_pre.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[
                        sys.executable,
                        "-c",
                        (
                            f"import pathlib; p = pathlib.Path({str(pre_effect)!r}); "
                            "p.write_text((p.read_text() if p.exists() else '') + 'ran\\n'); "
                            "print('retry-succeeded')"
                        ),
                    ],
                    timeout_sec=10.0,
                )
                fin_pre = _wait_for_job(mgr_pre, sub_pre["job_id"], timeout_sec=6.0)
            self.assertEqual(fin_pre["status"], "succeeded", fin_pre)
            self.assertEqual(fin_pre["exit_code"], 0)
            self.assertEqual(len(pre_calls.read_text().splitlines()), 2)
            self.assertEqual(len(pre_effect.read_text().splitlines()), 1)
            log_pre = mgr_pre.get_job(sub_pre["job_id"])["job"]["log_chunk"]
            self.assertIn("retrying (2/3)", log_pre)
            self.assertIn("retry-succeeded", log_pre)
            self.assertNotIn("__RP_START__", log_pre)

            # Post-start disconnect (after __RP_START__) must NOT retry / double-execute!
            fake_post = root / "fake_colab_post_drop.py"
            fake_post.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"calls_p = pathlib.Path({str(post_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "code = sys.stdin.read()\n"
                "ns = {'__name__': '__main__'}\n"
                "exec(compile(code, '<mock_colab>', 'exec'), ns)\n"
                "sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_post.chmod(0o755)
            # Replace wrapper so it omits __RP_EXIT__ to mimic mid-command drop AFTER __RP_START__
            mgr_post = FleetManager(
                config_path=cfg,
                data_dir=root / "data_post",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_post),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            with mock.patch(
                "server.fleet._build_colab_exec_python",
                return_value=(
                    "import pathlib, sys\n"
                    "print('__RP_START__', flush=True)\n"
                    f"p = pathlib.Path({str(post_effect)!r})\n"
                    "p.write_text((p.read_text() if p.exists() else '') + 'ran\\n')\n"
                ),
            ):
                sub_post = mgr_post.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('unused')"],
                    timeout_sec=10.0,
                )
                fin_post = _wait_for_job(mgr_post, sub_post["job_id"], timeout_sec=6.0)
            self.assertEqual(fin_post["status"], "failed", fin_post)
            self.assertEqual(fin_post["exit_code"], 1)
            self.assertEqual(len(post_calls.read_text().splitlines()), 1, "post-start drop must NOT retry")
            self.assertEqual(len(post_effect.read_text().splitlines()), 1, "user command must NOT double-execute")

            # 3) Marker-lost-after-remote-start: attempt 1 executes code (creating atomic guard file)
            #    but drops stdout before __RP_START__ reaches client; attempt 2 must see FileExistsError
            #    on the remote guard, emit __RP_ALREADY_STARTED__, and NEVER double-execute!
            lost_calls = root / "lost_calls.txt"
            lost_effect = root / "lost_effect.txt"
            fake_lost = root / "fake_colab_marker_lost.py"
            fake_lost.write_text(
                f"#!{sys.executable}\n"
                "import io, pathlib, sys\n"
                f"calls_p = pathlib.Path({str(lost_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "code = sys.stdin.read()\n"
                "if n == 1:\n"
                "    # Execute remote wrapper with suppressed stdout to simulate WebSocket drop before __RP_START__ arrives\n"
                "    old_out = sys.stdout\n"
                "    sys.stdout = io.StringIO()\n"
                "    try:\n"
                "        exec(compile(code, '<mock_colab>', 'exec'), {'__name__': '__main__'})\n"
                "    finally:\n"
                "        sys.stdout = old_out\n"
                "    sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "    sys.stdout.flush()\n"
                "    sys.exit(1)\n"
                "exec(compile(code, '<mock_colab>', 'exec'), {'__name__': '__main__'})\n",
                encoding="utf-8",
            )
            fake_lost.chmod(0o755)
            mgr_lost = FleetManager(
                config_path=cfg,
                data_dir=root / "data_lost",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_lost),
                colab_env_builder=lambda: {**os.environ, "HOME": str(root / "fake_home")},
                register_colab_hook=False,
            )
            with mock.patch("server.fleet.random.uniform", return_value=0.05):
                sub_lost = mgr_lost.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[
                        sys.executable,
                        "-c",
                        (
                            f"import pathlib; p = pathlib.Path({str(lost_effect)!r}); "
                            "p.write_text((p.read_text() if p.exists() else '') + 'ran\\n'); "
                            "print('should-run-once')"
                        ),
                    ],
                    timeout_sec=10.0,
                )
                fin_lost = _wait_for_job(mgr_lost, sub_lost["job_id"], timeout_sec=6.0)
            self.assertEqual(fin_lost["status"], "failed", fin_lost)
            self.assertIn("already started", fin_lost["error"])
            self.assertEqual(len(lost_calls.read_text().splitlines()), 2)
            self.assertEqual(len(lost_effect.read_text().splitlines()), 1, "marker loss must NOT double-execute")
            lost_log = mgr_lost.get_job(sub_lost["job_id"])["job"]["log_chunk"]
            self.assertNotIn("__RP_ALREADY_STARTED__", lost_log)

            # 4a) Max-retry bound for non-ReadTimeout transient error: stops after 1 + 2 = 3 attempts
            max_calls = root / "max_calls.txt"
            fake_always_drop = root / "fake_colab_always_drop.py"
            fake_always_drop.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"calls_p = pathlib.Path({str(max_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_always_drop.chmod(0o755)
            mgr_max = FleetManager(
                config_path=cfg,
                data_dir=root / "data_max",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_always_drop),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            with mock.patch("server.fleet.random.uniform", return_value=0.05):
                sub_max = mgr_max.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('never')"],
                    timeout_sec=10.0,
                )
                fin_max = _wait_for_job(mgr_max, sub_max["job_id"], timeout_sec=6.0)
            self.assertEqual(fin_max["status"], "failed", fin_max)
            self.assertEqual(len(max_calls.read_text().splitlines()), 3, "expected exactly 1 initial + 2 retries")
            self.assertIn("colab_transport_error", fin_max["error"])
            max_log = mgr_max.get_job(sub_max["job_id"])["job"]["log_chunk"]
            self.assertIn("reason=colab_transport_error", max_log)
            self.assertIn("queue_wait_s=", max_log)
            self.assertIn("attempt_count=3", max_log)
            self.assertIn("exec_elapsed_s=", max_log)

            # 4b) ReadTimeout fail-fast bound: stops after 1 initial + 1 retry = 2 attempts
            rt_calls = root / "rt_calls.txt"
            fake_rt_drop = root / "fake_colab_rt_drop.py"
            fake_rt_drop.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"calls_p = pathlib.Path({str(rt_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "sys.stdout.write('urllib3 ReadTimeout: Read timed out. (read timeout=10)\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_rt_drop.chmod(0o755)
            mgr_rt = FleetManager(
                config_path=cfg,
                data_dir=root / "data_rt",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_rt_drop),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            with mock.patch("server.fleet._COLAB_READ_TIMEOUT_BACKOFF_SEC", 0.05):
                sub_rt = mgr_rt.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('never')"],
                    timeout_sec=360.0,
                )
                fin_rt = _wait_for_job(mgr_rt, sub_rt["job_id"], timeout_sec=6.0)
            self.assertEqual(fin_rt["status"], "failed", fin_rt)
            self.assertEqual(len(rt_calls.read_text().splitlines()), 2, "ReadTimeout must stop after 1 initial + 1 retry")
            self.assertIn("colab_tunnel_unresponsive", fin_rt["error"])
            rt_log = mgr_rt.get_job(sub_rt["job_id"])["job"]["log_chunk"]
            self.assertIn("reason=colab_tunnel_unresponsive", rt_log)
            self.assertIn("queue_wait_s=", rt_log)
            self.assertIn("attempt_count=2", rt_log)
            self.assertIn("exec_elapsed_s=", rt_log)

            # 5) Cancel-aware backoff: cancelling during retry backoff exits promptly without spawning retry 2
            cancel_calls = root / "cancel_calls.txt"
            fake_cancel = root / "fake_colab_cancel_backoff.py"
            fake_cancel.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"calls_p = pathlib.Path({str(cancel_calls)!r})\n"
                "n = len(calls_p.read_text().splitlines()) + 1 if calls_p.exists() else 1\n"
                "calls_p.write_text((calls_p.read_text() if calls_p.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_cancel.chmod(0o755)
            mgr_cancel = FleetManager(
                config_path=cfg,
                data_dir=root / "data_cancel",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_cancel),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            with mock.patch("server.fleet.random.uniform", return_value=5.0):
                sub_cancel = mgr_cancel.submit_exec(
                    node="colab-r",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('never')"],
                    timeout_sec=10.0,
                )
                deadline_c = time.monotonic() + 3.0
                while time.monotonic() < deadline_c:
                    if cancel_calls.exists() and len(cancel_calls.read_text().splitlines()) >= 1:
                        break
                    time.sleep(0.02)
                time.sleep(0.1)
                t_c = time.monotonic()
                mgr_cancel.cancel_job(sub_cancel["job_id"], reason="cancelled during backoff")
                fin_cancel = _wait_for_job(mgr_cancel, sub_cancel["job_id"], timeout_sec=3.0)
                self.assertLess(time.monotonic() - t_c, 1.5, "cancel must interrupt retry backoff immediately")
            self.assertEqual(fin_cancel["status"], "cancelled", fin_cancel)
            self.assertEqual(len(cancel_calls.read_text().splitlines()), 1, "cancelled job must not retry")

    def test_colab_compute_remote_timeout_strictly_shorter(self) -> None:
        self.assertEqual(_compute_colab_remote_timeout(360.0), 352.0)
        self.assertEqual(_compute_colab_remote_timeout(60.0), 52.0)
        self.assertEqual(_compute_colab_remote_timeout(10.0), 8.0)
        self.assertEqual(_compute_colab_remote_timeout(5.5), 3.5)
        for t in (360.0, 60.0, 10.0, 5.5, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05):
            rt = _compute_colab_remote_timeout(t)
            self.assertGreater(rt, 0.0, f"remote_timeout must be positive for {t}")
            self.assertLess(rt, t, f"remote_timeout {rt} must be strictly shorter than {t}")

    def test_colab_remote_wrapper_post_exit_grandchild_drain_and_reap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Case A: chatty grandchild writing every 50ms after parent exits 0
            # must NOT extend _post_exit_deadline past 0.5s or turn exit 0 into 124!
            chatty_pids = root / "chatty_pids.json"
            chatty_tmp = chatty_pids.with_suffix(".json.tmp")
            chatty_script = (
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', "
                "'import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "\\nwhile True: sys.stdout.write(\"beat\\\\n\"); sys.stdout.flush(); time.sleep(0.05)'])\n"
                f"pathlib.Path({str(chatty_tmp)!r}).write_text(json.dumps({{'pid': os.getpid(), 'grandchild': gc.pid}}))\n"
                f"os.replace({str(chatty_tmp)!r}, {str(chatty_pids)!r})\n"
                "print('parent-done', flush=True)\n"
                "sys.exit(0)\n"
            )
            wrapper_a = _build_colab_exec_python(
                [sys.executable, "-c", chatty_script],
                timeout_sec=5.0,
                kill_grace_sec=0.25,
            )
            t0 = time.monotonic()
            proc_a = subprocess.Popen(
                [sys.executable, "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out_a, err_a = proc_a.communicate(input=wrapper_a, timeout=5.0)
                elapsed_a = time.monotonic() - t0
                self.assertEqual(proc_a.returncode, 0, f"stderr={err_a}")
                self.assertLess(elapsed_a, 3.0, f"chatty grandchild extended post-exit drain: {elapsed_a:.2f}s")
                self.assertIn("parent-done", out_a)
                self.assertNotIn("__RP_REMOTE_TIMEOUT__", out_a)
                self.assertIn("__RP_EXIT__=0", out_a.splitlines())
                info_a = self._wait_read_json(chatty_pids, timeout_sec=2.0)
                self._wait_pids_dead([info_a["grandchild"]], timeout_sec=2.0)
            finally:
                if proc_a.poll() is None:
                    proc_a.kill()
                    proc_a.wait(timeout=2.0)
                self._force_kill_recorded(chatty_pids)

            # Case B: quiet SIGTERM-ignoring grandchild holding stdout open after parent exits 0
            # must be reaped via SIGTERM->SIGKILL after the 0.5s drain window.
            quiet_pids = root / "quiet_pids.json"
            quiet_script = (
                "import json, os, pathlib, signal, subprocess, sys\n"
                + self._atomic_pid_writer_py(quiet_pids, ignore_sigterm_grandchild=True)
                + "print('quiet-parent-done', flush=True)\n"
                "sys.exit(0)\n"
            )
            wrapper_b = _build_colab_exec_python(
                [sys.executable, "-c", quiet_script],
                timeout_sec=5.0,
                kill_grace_sec=0.25,
            )
            t1 = time.monotonic()
            proc_b = subprocess.Popen(
                [sys.executable, "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out_b, err_b = proc_b.communicate(input=wrapper_b, timeout=5.0)
                elapsed_b = time.monotonic() - t1
                self.assertEqual(proc_b.returncode, 0, f"stderr={err_b}")
                self.assertLess(elapsed_b, 3.0, f"quiet grandchild stalled exit: {elapsed_b:.2f}s")
                self.assertIn("quiet-parent-done", out_b)
                self.assertNotIn("__RP_REMOTE_TIMEOUT__", out_b)
                self.assertIn("__RP_EXIT__=0", out_b.splitlines())
                info_b = self._wait_read_json(quiet_pids, timeout_sec=2.0)
                self._wait_pids_dead([info_b["grandchild"]], timeout_sec=2.0)
            finally:
                if proc_b.poll() is None:
                    proc_b.kill()
                    proc_b.wait(timeout=2.0)
                self._force_kill_recorded(quiet_pids)

    def test_colab_remote_wrapper_self_timeout_kills_pgid_and_grandchild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pids_file = root / "remote_watchdog_pids.json"
            child_script = (
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                + "sys.stdout.write('partial-without-newline')\n"
                "sys.stdout.flush()\n"
                "time.sleep(30)\n"
            )
            wrapper_py = _build_colab_exec_python(
                [sys.executable, "-c", child_script],
                timeout_sec=1.5,
                kill_grace_sec=0.3,
            )
            # Execute the ACTUAL generated remote Python payload via real python3
            t0 = time.monotonic()
            proc = subprocess.Popen(
                [sys.executable, "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = proc.communicate(input=wrapper_py, timeout=6.0)
                elapsed = time.monotonic() - t0
                self.assertEqual(proc.returncode, 0, f"wrapper exited abnormally rc={proc.returncode} stderr={err}")
                self.assertLess(elapsed, 4.0, f"remote self-timeout took too long: {elapsed:.2f}s")
                lines = out.splitlines()
                self.assertIn("__RP_START__", lines, f"missing __RP_START__ in {out!r}")
                timeout_lines = [ln for ln in lines if ln.startswith("__RP_REMOTE_TIMEOUT__=")]
                self.assertEqual(len(timeout_lines), 1, f"expected __RP_REMOTE_TIMEOUT__ on own line, got {out!r}")
                reported_elapsed = float(timeout_lines[0].split("=", 1)[1])
                self.assertGreater(reported_elapsed, 0.5)
                self.assertIn("__RP_EXIT__=124", lines, f"expected __RP_EXIT__=124 on own line, got {out!r}")
                self.assertIn("partial-without-newline", out)

                info = self._wait_read_json(pids_file, timeout_sec=2.0)
                self.assertNotEqual(info["pid"], proc.pid, "remote child must run in its own session/PGID")
                self.assertEqual(info["pid"], info["sid"], "remote child must be session leader")
                self._wait_pids_dead([info["pid"], info["grandchild"]], timeout_sec=2.0)
                self.assertFalse(_pgid_is_alive(info["pid"]))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                self._force_kill_recorded(pids_file)

            # End-to-end through FleetManager._exec_colab: remote timeout frees session for immediate follow-up
            lock_dir = root / "gpu_locks"
            pids_file_e2e = root / "remote_watchdog_e2e_pids.json"
            fake_colab = root / "fake_colab_exec_live.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "code = sys.stdin.read()\n"
                "exec(compile(code, '<mock_colab>', 'exec'), {'__name__': '__main__'})\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-wd": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "wd-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data_wd",
                colab_lock_dir=lock_dir,
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: {**os.environ, "HOME": str(root / "fake_home")},
                watchdog_interval_sec=60.0,
                register_colab_hook=False,
            )
            e2e_child = (
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                + self._atomic_pid_writer_py(pids_file_e2e, ignore_sigterm_grandchild=True)
                + "print('working-before-timeout', flush=True)\n"
                "time.sleep(30)\n"
            )
            try:
                t1 = time.monotonic()
                sub = mgr.submit_exec(
                    node="colab-wd",
                    pool="gpu_exec",
                    cmd=[sys.executable, "-c", e2e_child],
                    label="wd-hang",
                    timeout_sec=2.0,
                )
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=6.0)
                e2e_elapsed = time.monotonic() - t1
                self.assertEqual(fin["status"], "timeout", fin)
                self.assertEqual(fin["exit_code"], 124, fin)
                self.assertIn("colab_remote_timeout", fin["error"])
                self.assertLess(e2e_elapsed, 5.0)
                info2 = self._wait_read_json(pids_file_e2e, timeout_sec=2.0)
                self._wait_pids_dead([info2["pid"], info2["grandchild"]], timeout_sec=2.0)
                log_wd = mgr.get_job(sub["job_id"])["job"]["log_chunk"]
                self.assertIn("working-before-timeout", log_wd)
                self.assertNotIn("__RP_REMOTE_TIMEOUT__", log_wd)
                self.assertNotIn("__RP_EXIT__", log_wd)
                self.assertIn("reason=colab_remote_timeout", log_wd)
                self.assertIn("queue_wait_s=", log_wd)
                self.assertIn("attempt_count=1", log_wd)
                self.assertIn("exec_elapsed_s=", log_wd)

                # Follow-up exec on the SAME session succeeds immediately (kernel not wedged)
                sub_next = mgr.submit_exec(
                    node="colab-wd",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('kernel-healthy-after-timeout')"],
                    timeout_sec=5.0,
                )
                fin_next = _wait_for_job(mgr, sub_next["job_id"], timeout_sec=5.0)
                self.assertEqual(fin_next["status"], "succeeded", fin_next)
                self.assertIn(
                    "kernel-healthy-after-timeout",
                    mgr.get_job(sub_next["job_id"])["job"]["log_chunk"],
                )
            finally:
                self._force_kill_recorded(pids_file_e2e)

    def test_colab_remote_wrapper_sigterm_kills_child_pgid_and_restores_handler(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pids_file = root / "remote_sigterm_pids.json"
            child_script = (
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                + "time.sleep(30)\n"
            )
            wrapper_py = _build_colab_exec_python(
                [sys.executable, "-c", child_script],
                timeout_sec=30.0,
                kill_grace_sec=0.25,
            )
            driver = (
                "import json, pathlib, signal, sys\n"
                "def _sentinel(s, f): pass\n"
                "signal.signal(signal.SIGTERM, _sentinel)\n"
                + wrapper_py
                + "assert signal.getsignal(signal.SIGTERM) is _sentinel, 'SIGTERM handler not restored!'\n"
                + f"_info = json.loads(pathlib.Path({str(pids_file)!r}).read_text())\n"
                + "_cpid = _info['pid']\n"
                + "_cstat = pathlib.Path(f'/proc/{_cpid}/stat')\n"
                + "if _cstat.exists():\n"
                + "    _txt = _cstat.read_text()\n"
                + "    _state = _txt[_txt.rfind(')') + 2:].split()[0]\n"
                + "    assert _state != 'Z', f'direct child {_cpid} left as zombie inside persistent kernel!'\n"
                + "print('HANDLER_RESTORED=1', flush=True)\n"
            )
            driver_path = root / "sigterm_driver.py"
            driver_path.write_text(driver, encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(driver_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                info = self._wait_read_json(pids_file, timeout_sec=5.0)
                os.kill(proc.pid, signal.SIGTERM)
                out, err = proc.communicate(timeout=5.0)
                self.assertEqual(proc.returncode, 0, f"stderr={err} out={out}")
                self.assertIn("__RP_EXIT__=143", out)
                self.assertIn("HANDLER_RESTORED=1", out)
                self._wait_pids_dead([info["pid"], info["grandchild"]], timeout_sec=2.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                self._force_kill_recorded(pids_file)

    def test_colab_read_timeout_startup_timeout_fails_fast_instead_of_360s(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls_file = root / "st_calls.txt"
            pids_file = root / "st_pids.json"
            fake_colab = root / "fake_colab_rt_then_hang.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                f"cf = pathlib.Path({str(calls_file)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "if n == 1:\n"
                "    sys.stdout.write('ReadTimeout: HTTPSConnectionPool(...): Read timed out. (read timeout=10)\\n')\n"
                "    sys.stdout.flush()\n"
                "    sys.exit(1)\n"
                + self._atomic_pid_writer_py(pids_file, ignore_sigterm_grandchild=True)
                + "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-st": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "st-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data_st",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.4,
                register_colab_hook=False,
            )
            try:
                with (
                    mock.patch("server.fleet._COLAB_READ_TIMEOUT_BACKOFF_SEC", 0.1),
                    mock.patch("server.fleet._COLAB_READ_TIMEOUT_STARTUP_TIMEOUT_SEC", 0.5),
                    mock.patch("server.fleet._COLAB_RETRY_WALL_BUDGET_SEC", 5.0),
                ):
                    t0 = time.monotonic()
                    sub = mgr.submit_exec(
                        node="colab-st",
                        pool="gpu_exec",
                        cmd=[sys.executable, "-c", "print('never')"],
                        timeout_sec=360.0,
                    )
                    fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=6.0)
                    elapsed = time.monotonic() - t0
                self.assertEqual(fin["status"], "failed", fin)
                self.assertIn("colab_tunnel_unresponsive", fin["error"])
                self.assertEqual(len(calls_file.read_text().splitlines()), 2)
                self.assertLess(elapsed, 4.0, f"retry after ReadTimeout hung instead of failing fast: {elapsed:.2f}s")
                info = self._wait_read_json(pids_file, timeout_sec=2.0)
                self._wait_pids_dead([info["pid"], info["grandchild"]], timeout_sec=2.0)
                log_st = mgr.get_job(sub["job_id"])["job"]["log_chunk"]
                self.assertIn("reason=colab_tunnel_unresponsive", log_st)
                self.assertIn("attempt_count=2", log_st)
                self.assertIn("queue_wait_s=", log_st)
                self.assertIn("exec_elapsed_s=", log_st)
            finally:
                self._force_kill_recorded(pids_file)

    def test_colab_retry_wall_budget_stops_repeated_connection_drops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls_file = root / "budget_calls.txt"
            fake_colab = root / "fake_colab_budget_drop.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys, time\n"
                f"cf = pathlib.Path({str(calls_file)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "time.sleep(0.25)\n"
                "sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "sys.stdout.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-b": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "budget-l4",
                        "colab_transport": "exec",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data_b",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            with (
                mock.patch("server.fleet._COLAB_RETRY_WALL_BUDGET_SEC", 0.15),
                mock.patch("server.fleet.random.uniform", return_value=0.05),
            ):
                sub = mgr.submit_exec(
                    node="colab-b",
                    pool="cpu_build",
                    cmd=[sys.executable, "-c", "print('never')"],
                    timeout_sec=360.0,
                )
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=5.0)
            self.assertEqual(fin["status"], "failed", fin)
            self.assertIn("colab_transport_error", fin["error"])
            self.assertEqual(len(calls_file.read_text().splitlines()), 1, "exhausted wall budget must stop retries immediately")

            # Also verify retry_budget_deadline bounds a HUNG non-ReadTimeout retry attempt
            # (attempt 1 drops with Connection was lost., attempt 2 hangs before __RP_START__).
            hang_calls = root / "budget_hang_calls.txt"
            hang_pids = root / "budget_hang_pids.json"
            fake_hang = root / "fake_colab_budget_hang.py"
            fake_hang.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, subprocess, sys, time\n"
                f"cf = pathlib.Path({str(hang_calls)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                "_ = sys.stdin.read()\n"
                "if n == 1:\n"
                "    sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "    sys.stdout.flush()\n"
                "    sys.exit(1)\n"
                + self._atomic_pid_writer_py(hang_pids, ignore_sigterm_grandchild=True)
                + "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_hang.chmod(0o755)
            mgr_hang = FleetManager(
                config_path=cfg,
                data_dir=root / "data_bh",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_hang),
                colab_env_builder=lambda: dict(os.environ),
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.4,
                register_colab_hook=False,
            )
            try:
                with (
                    mock.patch("server.fleet._COLAB_RETRY_WALL_BUDGET_SEC", 0.5),
                    mock.patch("server.fleet.random.uniform", return_value=0.05),
                ):
                    t_h = time.monotonic()
                    sub_h = mgr_hang.submit_exec(
                        node="colab-b",
                        pool="cpu_build",
                        cmd=[sys.executable, "-c", "print('never')"],
                        timeout_sec=360.0,
                    )
                    fin_h = _wait_for_job(mgr_hang, sub_h["job_id"], timeout_sec=5.0)
                    elapsed_h = time.monotonic() - t_h
                self.assertEqual(fin_h["status"], "failed", fin_h)
                self.assertIn("colab_tunnel_unresponsive", fin_h["error"])
                self.assertIn("retry budget", fin_h["error"])
                self.assertNotIn("15.0s", fin_h["error"])
                self.assertIn("remote watchdog bounds", fin_h["error"])
                self.assertEqual(len(hang_calls.read_text().splitlines()), 2)
                self.assertLess(elapsed_h, 3.0, f"hung non-ReadTimeout retry ignored wall budget: {elapsed_h:.2f}s")
                info_h = self._wait_read_json(hang_pids, timeout_sec=2.0)
                self._wait_pids_dead([info_h["pid"], info_h["grandchild"]], timeout_sec=2.0)
            finally:
                self._force_kill_recorded(hang_pids)

            # Verify missing colab CLI emits diagnostic log line
            mgr_missing = FleetManager(
                config_path=cfg,
                data_dir=root / "data_miss",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: None,
                colab_env_builder=lambda: dict(os.environ),
                register_colab_hook=False,
            )
            sub_m = mgr_missing.submit_exec(
                node="colab-b",
                pool="cpu_build",
                cmd=["echo", "hi"],
                timeout_sec=5.0,
            )
            fin_m = _wait_for_job(mgr_missing, sub_m["job_id"], timeout_sec=3.0)
            self.assertEqual(fin_m["status"], "failed", fin_m)
            log_m = mgr_missing.get_job(sub_m["job_id"])["job"]["log_chunk"]
            self.assertIn("reason=colab_cli_not_found", log_m)
            self.assertIn("queue_wait_s=", log_m)
            self.assertIn("attempt_count=0", log_m)
            self.assertIn("exec_elapsed_s=", log_m)
            self.assertIn("rc=127", log_m)

    def test_colab_ssh_identity_and_proxy_argv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            ssh_dir = home / ".ssh"
            ssh_dir.mkdir(parents=True)
            ctrl_dir = root / "ctrl"

            def _write_key(name: str, key_type: str) -> tuple[Path, Path]:
                priv = ssh_dir / name
                pub = ssh_dir / f"{name}.pub"
                priv.write_text("PRIVATE\n", encoding="utf-8")
                pub.write_text(f"{key_type} AAAATEST test@host\n", encoding="utf-8")
                return priv, pub

            # Empty ~/.ssh -> None
            self.assertIsNone(resolve_colab_ssh_identity("", home_dir=home))

            # RSA-only key must be rejected in both explicit and auto-probe
            rsa_priv, _rsa_pub = _write_key("id_rsa", "ssh-rsa")
            self.assertIsNone(resolve_colab_ssh_identity(str(rsa_priv), home_dir=home))
            self.assertIsNone(resolve_colab_ssh_identity("", home_dir=home))

            # Default ~/.ssh/id_ed25519 discovered automatically
            ed_priv, ed_pub = _write_key("id_ed25519", "ssh-ed25519")
            self.assertEqual(resolve_colab_ssh_identity("", home_dir=home), (str(ed_priv), str(ed_pub)))

            # Explicit RSA must NOT silently fall back to id_ed25519
            self.assertIsNone(resolve_colab_ssh_identity(str(rsa_priv), home_dir=home))
            # Explicit missing key must NOT silently fall back to id_ed25519
            self.assertIsNone(resolve_colab_ssh_identity(str(ssh_dir / "missing_key"), home_dir=home))

            # id_ed25519_colab takes precedence over id_ed25519
            colab_priv, colab_pub = _write_key("id_ed25519_colab", "ssh-ed25519")
            self.assertEqual(
                resolve_colab_ssh_identity("", home_dir=home),
                (str(colab_priv), str(colab_pub)),
            )

            # Passing .pub derives private key; ECDSA accepted
            ec_priv, ec_pub = _write_key("custom_ecdsa", "ecdsa-sha2-nistp256")
            self.assertEqual(
                resolve_colab_ssh_identity(str(ec_pub), home_dir=home),
                (str(ec_priv), str(ec_pub)),
            )

            # Target sanitization & ProxyCommand quoting + % escaping
            self.assertEqual(build_colab_ssh_target("colab-l4"), "root@colab-l4")
            proxy_cmd = build_colab_ssh_proxy_command(
                "/opt/my bin/colab",
                "sess%1",
                "/opt/my keys/id_ed25519_colab.pub",
                force=True,
            )
            self.assertIn("--proxy-mode", proxy_cmd)
            self.assertIn("--force", proxy_cmd)
            self.assertIn("sess%%1", proxy_cmd)
            self.assertIn("'/opt/my bin/colab'", proxy_cmd)
            self.assertIn("'/opt/my keys/id_ed25519_colab.pub'", proxy_cmd)

            opts = build_colab_ssh_options(
                "/usr/local/bin/colab",
                "colab-l4",
                str(colab_priv),
                str(colab_pub),
                force=True,
            )
            argv = build_ssh_base_argv(
                "root@colab-l4",
                control_dir=ctrl_dir,
                connect_timeout_sec=20,
                ssh_bin="/usr/bin/ssh",
                extra_ssh_options=opts,
            )
            self.assertEqual(stat.S_IMODE(ctrl_dir.stat().st_mode), 0o700)
            self.assertIn("ControlMaster=auto", argv)
            self.assertIn("ControlPersist=600", argv)
            self.assertIn(f"ControlPath={ctrl_dir}/%C", argv)
            self.assertIn("ConnectTimeout=20", argv)
            self.assertNotIn("ConnectTimeout=10", argv)
            self.assertIn("-i", argv)
            self.assertIn(str(colab_priv), argv)
            self.assertIn("IdentitiesOnly=yes", argv)
            self.assertIn("StrictHostKeyChecking=no", argv)
            self.assertIn("UserKnownHostsFile=/dev/null", argv)
            self.assertIn("LogLevel=ERROR", argv)
            proxy_entries = [a for a in argv if a.startswith("ProxyCommand=")]
            self.assertEqual(len(proxy_entries), 1)
            self.assertIn("--proxy-mode --force -s colab-l4 -i", proxy_entries[0])

    def test_colab_transport_auto_selection_and_rsa_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            ssh_dir = home / ".ssh"
            ssh_dir.mkdir(parents=True)

            rsa_priv = ssh_dir / "id_rsa"
            rsa_pub = ssh_dir / "id_rsa.pub"
            rsa_priv.write_text("RSA\n", encoding="utf-8")
            rsa_pub.write_text("ssh-rsa AAAARSA test@host\n", encoding="utf-8")

            ed_priv = ssh_dir / "id_ed25519_colab"
            ed_pub = ssh_dir / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "c-auto": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "auto-l4",
                        "colab_transport": "auto",
                    },
                    "c-rsa": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "rsa-l4",
                        "colab_transport": "auto",
                        "ssh_identity": str(rsa_priv),
                    },
                    "c-exec": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "exec-l4",
                        "colab_transport": "exec",
                    },
                    "c-ssh-bad": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "bad-l4",
                        "colab_transport": "ssh",
                        "ssh_identity": str(rsa_priv),
                    },
                },
            )
            with mock.patch.object(Path, "home", return_value=home):
                mgr = FleetManager(
                    config_path=cfg,
                    data_dir=root / "data",
                    colab_lock_dir=root / "gpu_locks",
                    ssh_control_dir=root / "ssh-ctrl",
                    colab_bin_resolver=lambda: "/usr/local/bin/colab",
                    register_colab_hook=False,
                )
                nodes = mgr.get_nodes_state(refresh_ssh=False)["nodes"]
                self.assertEqual(nodes["c-auto"]["effective_colab_transport"], "ssh")
                self.assertEqual(nodes["c-rsa"]["effective_colab_transport"], "exec")
                self.assertEqual(nodes["c-exec"]["effective_colab_transport"], "exec")
                self.assertEqual(nodes["c-ssh-bad"]["effective_colab_transport"], "error")

                # No Ed25519 key in auto mode -> falls back to exec
                ed_priv.unlink()
                ed_pub.unlink()
                nodes_no_key = mgr.get_nodes_state(refresh_ssh=False)["nodes"]
                self.assertEqual(nodes_no_key["c-auto"]["effective_colab_transport"], "exec")

                # Explicit colab_transport='ssh' with unsupported RSA key fails cleanly (rc=127)
                sub = mgr.submit_exec(node="c-ssh-bad", pool="cpu_build", cmd=["echo", "hi"])
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=3.0)
                self.assertEqual(fin["status"], "failed", fin)
                self.assertEqual(fin["exit_code"], 127)
                self.assertIn("ssh_identity", fin["error"])

    def test_warm_ssh_master_preserves_daemon_on_success_and_retries_stale_socket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_dir = root / "ctrl"
            daemon_pid_file = root / "daemon.pid"

            # 1) Real subprocess simulating OpenSSH ControlPersist daemon staying in parent PGID:
            #    must NOT be killed when warm_ssh_master succeeds!
            fake_ssh_ok = root / "fake_ssh_daemon.py"
            fake_ssh_ok.write_text(
                f"#!{sys.executable}\n"
                "import os, pathlib, subprocess, sys, time\n"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"pathlib.Path({str(daemon_pid_file)!r}).write_text(str(p.pid))\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_ssh_ok.chmod(0o755)
            daemon_pid: int | None = None
            try:
                with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_ok)):
                    ok = warm_ssh_master("root@colab-l4", control_dir=ctrl_dir, timeout_sec=5.0)
                self.assertTrue(ok)
                daemon_pid = int(daemon_pid_file.read_text(encoding="utf-8").strip())
                time.sleep(0.15)
                self.assertTrue(
                    _pid_is_alive_non_zombie(daemon_pid),
                    "warm_ssh_master killed its daemonized ControlMaster process group on exit 0!",
                )
            finally:
                if daemon_pid is not None and daemon_pid > 1:
                    try:
                        os.kill(daemon_pid, signal.SIGKILL)
                    except OSError:
                        pass

            # 2) First attempt fails with rc=255 -> closes stale socket and retries once
            calls_file = root / "warm_calls.txt"
            fake_ssh_retry = root / "fake_ssh_retry.py"
            fake_ssh_retry.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"cf = pathlib.Path({str(calls_file)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                "sys.exit(255 if n == 1 else 0)\n",
                encoding="utf-8",
            )
            fake_ssh_retry.chmod(0o755)
            closed_targets: list[str] = []
            with (
                mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_retry)),
                mock.patch(
                    "server.fleet_ssh.close_ssh_master",
                    side_effect=lambda tgt, **kw: (closed_targets.append(tgt) or True),
                ),
            ):
                ok_retry = warm_ssh_master("root@colab-l4", control_dir=ctrl_dir, timeout_sec=5.0)
            self.assertTrue(ok_retry)
            self.assertEqual(len(calls_file.read_text().splitlines()), 2)
            self.assertEqual(closed_targets, ["root@colab-l4"])

    def test_colab_ssh_flock_cpu_concurrency_stop_hook_and_remote_reap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock_dir = root / "gpu_locks"
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-ssh-n": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "ssh-l4",
                        "colab_transport": "auto",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                        "gpu_index": 0,
                    }
                },
            )
            reaped_calls: list[dict[str, Any]] = []
            warm_calls: list[dict[str, Any]] = []
            sync_calls: list[dict[str, Any]] = []
            master_state = {"val": "alive"}

            def fake_warmer(target: str, **kw: Any) -> bool:
                warm_calls.append({"target": target, **kw})
                time.sleep(0.08)
                return True

            def fake_reaper(target: str, job_id: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                reaped_calls.append({"target": target, "job_id": job_id, "remote_pgid": remote_pgid, **kw})
                return {"ok": True, "reaped": True}

            def fake_syncer(target: str, local_wt: str, remote_dest: str, **kw: Any) -> dict[str, Any]:
                sync_calls.append({"target": target, "local_wt": local_wt, "remote_dest": remote_dest, **kw})
                return {"ok": True, "method": "rsync", "dest": remote_dest}

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=lock_dir,
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_checker=lambda tgt, **kw: master_state["val"],
                ssh_master_warmer=fake_warmer,
                ssh_syncer=fake_syncer,
                remote_reaper=fake_reaper,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                colab_env_builder=lambda: {**os.environ, "RP_TEST_COLAB_ENV": "1"},
                watchdog_interval_sec=0.1,
                register_colab_hook=True,
            )
            mgr.start()
            try:
                # 1) Two cpu_build jobs overlap concurrently WITHOUT acquiring GPU flock
                #    or Jupyter kernel mutex, and cold warm_ssh_master runs only ONCE.
                barrier_dir = root / "cpu_barrier"
                barrier_dir.mkdir()
                fake_ssh_cpu = root / "fake_ssh_cpu.py"
                fake_ssh_cpu.write_text(
                    f"#!{sys.executable}\n"
                    "import pathlib, sys, time\n"
                    "script = sys.argv[-1]\n"
                    f"d = pathlib.Path({str(barrier_dir)!r})\n"
                    "tag = 'a' if 'TAG_A' in script else 'b'\n"
                    "other = 'b' if tag == 'a' else 'a'\n"
                    "(d / tag).write_text('1')\n"
                    "t0 = time.monotonic()\n"
                    "while not (d / other).exists() and time.monotonic() - t0 < 4.0:\n"
                    "    time.sleep(0.02)\n"
                    "assert (d / other).exists(), 'colab_ssh cpu_build did not run concurrently!'\n"
                    "print('__RP_PGID__=5151', flush=True)\n"
                    "print(f'cpu-{tag}-ok', flush=True)\n",
                    encoding="utf-8",
                )
                fake_ssh_cpu.chmod(0o755)
                kernel_lock = mgr._get_colab_kernel_lock("ssh-l4")
                kernel_lock.acquire()
                try:
                    with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_cpu)):
                        c1 = mgr.submit_exec(node="colab-ssh-n", pool="cpu_build", cmd=["echo", "TAG_A"])
                        c2 = mgr.submit_exec(node="colab-ssh-n", pool="cpu_build", cmd=["echo", "TAG_B"])
                        j1 = _wait_for_job(mgr, c1["job_id"], timeout_sec=6.0)
                        j2 = _wait_for_job(mgr, c2["job_id"], timeout_sec=6.0)
                finally:
                    kernel_lock.release()
                self.assertEqual(j1["status"], "succeeded", j1)
                self.assertEqual(j2["status"], "succeeded", j2)
                self.assertEqual(len(warm_calls), 1, f"expected single ControlMaster warm, got {len(warm_calls)}")
                self.assertEqual(warm_calls[0]["target"], "root@ssh-l4")
                self.assertTrue(warm_calls[0].get("extra_ssh_options"))
                self.assertEqual(warm_calls[0]["env"].get("RP_TEST_COLAB_ENV"), "1")
                self.assertFalse((lock_dir / "ssh-l4.lock").exists())

                # 2) sync_worktree routes colab_ssh through ssh_syncer with extra_ssh_options + env
                wt = root / "wt-src"
                wt.mkdir()
                (wt / "a.txt").write_text("hi", encoding="utf-8")
                sres = mgr.sync_worktree(worktree=str(wt), nodes=["colab-ssh-n"])
                self.assertTrue(sres["ok"], sres)
                self.assertEqual(len(sync_calls), 1)
                self.assertEqual(sync_calls[0]["target"], "root@ssh-l4")
                self.assertTrue(sync_calls[0].get("extra_ssh_options"))
                self.assertEqual(sync_calls[0]["env"].get("RP_TEST_COLAB_ENV"), "1")

                # 3) gpu_exec holds flock + .meta.json, strips __RP_PGID__, and cancel reaps remote PGID
                fake_ssh_gpu = root / "fake_ssh_gpu.py"
                fake_ssh_gpu.write_text(
                    f"#!{sys.executable}\n"
                    "import time\n"
                    "print('__RP_PGID__=8888', flush=True)\n"
                    "print('gpu-ssh-started', flush=True)\n"
                    "time.sleep(30)\n",
                    encoding="utf-8",
                )
                fake_ssh_gpu.chmod(0o755)
                with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_gpu)):
                    gsub = mgr.submit_exec(
                        node="colab-ssh-n",
                        pool="gpu_exec",
                        cmd=["python3", "bench.py"],
                        label="ssh-gpu-test",
                    )
                    gjid = gsub["job_id"]
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        jj = mgr.get_job(gjid)["job"]
                        if jj.get("remote_pgid") == 8888:
                            break
                        time.sleep(0.05)
                    jmid = mgr.get_job(gjid)["job"]
                    self.assertEqual(jmid["remote_pgid"], 8888)
                    self.assertNotIn("__RP_PGID__", jmid["log_chunk"])
                    self.assertIn("gpu-ssh-started", jmid["log_chunk"])
                    holder = _probe_colab_session_lock("ssh-l4", lock_dir=lock_dir, backend_session_map={})
                    self.assertIsNotNone(holder, "colab_ssh gpu_exec must hold default_gpu_lock_dir() flock")
                    # _get_session_lock must NOT be held while running (so stop_colab_session won't deadlock)
                    sess_lk = _get_session_lock("ssh-l4")
                    self.assertTrue(sess_lk.acquire(blocking=False))
                    sess_lk.release()

                    cres = mgr.cancel_job(gjid)
                    self.assertTrue(cres["ok"])
                    self.assertEqual(cres["status"], "cancelled")
                    self.assertEqual(len(reaped_calls), 1)
                    self.assertEqual(reaped_calls[0]["remote_pgid"], 8888)
                    self.assertEqual(reaped_calls[0].get("allow_cold_proxy"), False)
                    self.assertEqual(reaped_calls[0].get("connect_timeout_sec"), 20)
                    self.assertTrue(reaped_calls[0].get("extra_ssh_options"))
                    self.assertIsNone(
                        _probe_colab_session_lock("ssh-l4", lock_dir=lock_dir, backend_session_map={})
                    )

                    # 4) Dead owner_pid triggers watchdog cancel + remote PGID reap
                    reaped_calls.clear()
                    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
                    osub = mgr.submit_exec(
                        node="colab-ssh-n",
                        pool="cpu_build",
                        cmd=["sleep", "30"],
                        owner_pid=sleeper.pid,
                    )
                    ojid = osub["job_id"]
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if mgr.get_job(ojid)["job"].get("remote_pgid") == 8888:
                            break
                        time.sleep(0.05)
                    sleeper.kill()
                    sleeper.wait(timeout=2.0)
                    ofin = _wait_for_job(mgr, ojid, timeout_sec=5.0)
                    self.assertEqual(ofin["status"], "cancelled", ofin)
                    self.assertIn("owner_pid", ofin["error"])
                    self.assertTrue(any(c["remote_pgid"] == 8888 and c.get("allow_cold_proxy") is False for c in reaped_calls))

                    # 5) stop_colab_session() hook cancels cleanly and passes allow_cold_proxy=False
                    reaped_calls.clear()
                    master_state["val"] = "down"
                    ssub = mgr.submit_exec(node="colab-ssh-n", pool="gpu_exec", cmd=["sleep", "30"])
                    sjid = ssub["job_id"]
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if mgr.get_job(sjid)["job"].get("remote_pgid") == 8888:
                            break
                        time.sleep(0.05)
                    cancel_fleet_jobs_for_colab_session("ssh-l4")
                    sfin = _wait_for_job(mgr, sjid, timeout_sec=4.0)
                    self.assertEqual(sfin["status"], "cancelled", sfin)
                    self.assertTrue(
                        all(c.get("allow_cold_proxy") is False for c in reaped_calls),
                        f"stop hook must never allow cold proxy reap: {reaped_calls}",
                    )
            finally:
                mgr.stop()

    def test_reap_remote_pgid_guarded_no_cold_proxy_and_started_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_dir = root / "ctrl"

            # 1) allow_cold_proxy=False refuses to spawn ssh when master is down
            with (
                mock.patch("server.fleet_ssh.check_ssh_master", return_value="down"),
                mock.patch("server.fleet_ssh.subprocess.run") as mock_run,
            ):
                res = reap_remote_pgid(
                    "root@sess-a",
                    "job-1",
                    remote_pgid=1234,
                    control_dir=ctrl_dir,
                    connect_timeout_sec=20,
                    allow_cold_proxy=False,
                )
            self.assertFalse(res["ok"])
            self.assertFalse(res["reaped"])
            mock_run.assert_not_called()

            # 2) allow_cold_proxy=False pins ControlMaster=no, ProxyCommand=/bin/false, ConnectTimeout=20,
            #    and never retries on rc=255
            fake_proc = mock.Mock(returncode=255, stdout="", stderr="mux dead")
            with (
                mock.patch("server.fleet_ssh.check_ssh_master", return_value="alive"),
                mock.patch("server.fleet_ssh.subprocess.run", return_value=fake_proc) as mock_run,
                mock.patch("server.fleet_ssh.close_ssh_master") as mock_close,
            ):
                res2 = reap_remote_pgid(
                    "root@sess-a",
                    "job-2",
                    remote_pgid=1234,
                    control_dir=ctrl_dir,
                    connect_timeout_sec=20,
                    extra_ssh_options=["-o", "ProxyCommand=colab ssh --proxy-mode --force -s sess-a"],
                    allow_cold_proxy=False,
                )
            self.assertFalse(res2["ok"])
            self.assertEqual(mock_run.call_count, 1)
            mock_close.assert_not_called()
            argv = mock_run.call_args[0][0]
            self.assertIn("ControlMaster=no", argv)
            self.assertIn("ProxyCommand=/bin/false", argv)
            self.assertIn("ConnectTimeout=20", argv)
            self.assertNotIn("ProxyCommand=colab ssh --proxy-mode --force -s sess-a", argv)

            # 3) Atomic started_guard prevents double execution on retry under real /bin/sh
            run_count_file = root / "run_count.txt"
            pgid_path = str(root / "jobs" / "job-once.pgid")
            script = build_remote_pgid_launcher(
                "job-once",
                [
                    sys.executable,
                    "-c",
                    f"import pathlib; p=pathlib.Path({str(run_count_file)!r}); "
                    "p.write_text((p.read_text() if p.exists() else '') + 'x\\n'); print('ran-once')",
                ],
                pgid_file=pgid_path,
                started_guard=True,
            )
            p1 = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, start_new_session=True, timeout=10.0)
            self.assertEqual(p1.returncode, 0, f"stderr={p1.stderr} stdout={p1.stdout}")
            self.assertIn("ran-once", p1.stdout)
            p2 = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, start_new_session=True, timeout=10.0)
            self.assertEqual(p2.returncode, 1)
            self.assertIn("__RP_ALREADY_STARTED__", p2.stdout)
            self.assertEqual(len(run_count_file.read_text().splitlines()), 1, "started_guard must block double execution")

            # 4) sync_worktree_ssh threads connect_timeout_sec=20 into mkdir and rsync -e
            wt = root / "wt"
            wt.mkdir()
            (wt / "f.txt").write_text("ok", encoding="utf-8")
            seen_argvs: list[list[str]] = []

            class _FakeSyncP:
                def __init__(self, a: list[str], **kw: Any) -> None:
                    seen_argvs.append(list(a))
                    self.pid = 55555
                    self.returncode = 0
                    self.stdin = None
                    self.stdout = None
                    self.stderr = None

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with (
                mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value="/usr/bin/rsync"),
                mock.patch("server.fleet_ssh.subprocess.Popen", side_effect=_FakeSyncP),
            ):
                sres = sync_worktree_ssh(
                    "root@sess-a",
                    str(wt),
                    "/content/dest",
                    control_dir=ctrl_dir,
                    connect_timeout_sec=20,
                )
            self.assertTrue(sres["ok"])
            self.assertIn("ConnectTimeout=20", seen_argvs[0])
            rsync_e_idx = seen_argvs[1].index("-e") + 1
            self.assertIn("ConnectTimeout=20", seen_argvs[1][rsync_e_idx])

            # 5) Invalid colab_session name returns error instead of raising out of get_nodes_state()
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAATEST test@host\n", encoding="utf-8")
            bad_cfg = self._write_cfg(
                root / "bad_sess.json",
                {
                    "bad-name": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "...",
                        "colab_transport": "auto",
                        "ssh_identity": str(ed_priv),
                    }
                },
            )
            bad_mgr = FleetManager(
                config_path=bad_cfg,
                data_dir=root / "bad_data",
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            bad_nodes = bad_mgr.get_nodes_state(refresh_ssh=False)["nodes"]
            self.assertEqual(bad_nodes["bad-name"]["effective_colab_transport"], "error")

            # 6) Multi-node sync_worktree: stopping session A must NOT cancel session B's sync
            multi_cfg = self._write_cfg(
                root / "multi_sync.json",
                {
                    "sess-a": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "multi-a",
                        "colab_transport": "auto",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                    },
                    "sess-b": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "multi-b",
                        "colab_transport": "auto",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                    },
                },
            )
            a_started = threading.Event()
            b_cancel_seen = {"set": False}

            def _multi_syncer(target: str, local_wt: str, remote_dest: str, **kw: Any) -> dict[str, Any]:
                ev = kw.get("cancel_event")
                if target == "root@multi-a":
                    a_started.set()
                    if ev is not None:
                        ev.wait(timeout=3.0)
                    return {"ok": False, "method": "rsync", "error": "cancelled"}
                if not a_started.wait(timeout=3.0):
                    return {"ok": False, "method": "rsync", "error": "a never started"}
                time.sleep(0.2)
                b_cancel_seen["set"] = bool(ev is not None and ev.is_set())
                return {"ok": not b_cancel_seen["set"], "method": "rsync", "dest": remote_dest}

            multi_mgr = FleetManager(
                config_path=multi_cfg,
                data_dir=root / "multi_data",
                ssh_control_dir=ctrl_dir,
                ssh_master_warmer=lambda tgt, **kw: True,
                ssh_syncer=_multi_syncer,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            sync_out: dict[str, Any] = {}
            t_sync = threading.Thread(
                target=lambda: sync_out.update(multi_mgr.sync_worktree(worktree=str(wt), nodes=["sess-a", "sess-b"])),
                daemon=True,
            )
            t_sync.start()
            self.assertTrue(a_started.wait(timeout=3.0))
            multi_mgr.cancel_jobs_for_colab_session("multi-a")
            t_sync.join(timeout=5.0)
            self.assertFalse(b_cancel_seen["set"], "stopping multi-a leaked cancel into multi-b sync!")
            self.assertFalse(sync_out["results"]["sess-a"]["ok"])
            self.assertTrue(sync_out["results"]["sess-b"]["ok"])

            # 7) rc=255 after __RP_ALREADY_STARTED__ triggers guarded allow_cold_proxy=False reap
            drop_calls = root / "drop_calls.txt"
            fake_ssh_already = root / "fake_ssh_already.py"
            fake_ssh_already.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"cf = pathlib.Path({str(drop_calls)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                "if n == 1:\n"
                "    sys.exit(255)\n"
                "print('__RP_ALREADY_STARTED__', flush=True)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_ssh_already.chmod(0o755)
            already_reaps: list[dict[str, Any]] = []
            already_cfg = self._write_cfg(
                root / "already_cfg.json",
                {
                    "already-n": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "already-l4",
                        "colab_transport": "auto",
                        "ssh_identity": str(ed_priv),
                    }
                },
            )
            already_mgr = FleetManager(
                config_path=already_cfg,
                data_dir=root / "already_data",
                ssh_control_dir=ctrl_dir,
                ssh_master_warmer=lambda tgt, **kw: True,
                remote_reaper=lambda tgt, jid, **kw: (already_reaps.append({"tgt": tgt, "jid": jid, **kw}) or {"ok": True}),
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_already)):
                sub_a = already_mgr.submit_exec(node="already-n", pool="cpu_build", cmd=["echo", "once"])
                fin_a = _wait_for_job(already_mgr, sub_a["job_id"], timeout_sec=5.0)
            self.assertEqual(fin_a["status"], "failed", fin_a)
            self.assertIn("already started", fin_a["error"])
            self.assertEqual(len(already_reaps), 1, f"expected guarded reap on already_started: {already_reaps}")
            self.assertIs(already_reaps[0].get("allow_cold_proxy"), False)

    def test_colab_exec_short_timeout_startup_delay_hits_remote_timeout_issue_25(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Simulate measured ~2.7s colab exec startup latency before remote Python prints __RP_START__
            fake_colab = root / "fake_colab_slow_start.py"
            fake_colab.write_text(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "code = sys.stdin.read()\n"
                "time.sleep(2.7)\n"
                "ns = {'__name__': '__main__'}\n"
                "exec(compile(code, '<mock_colab_slow>', 'exec'), ns)\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-25": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "issue-25-l4",
                        "colab_transport": "exec",
                        "gpu_index": 0,
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab),
                colab_env_builder=lambda: dict(os.environ),
                watchdog_interval_sec=0.2,
                register_colab_hook=False,
            )
            mgr.start()
            try:
                sub = mgr.submit_exec(
                    node="colab-25",
                    pool="gpu_exec",
                    cmd=[sys.executable, "-c", "import time; time.sleep(60)"],
                    timeout_sec=10.0,
                )
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=18.0)
                self.assertEqual(fin["status"], "timeout", fin)
                self.assertEqual(fin["exit_code"], 124, fin)
                self.assertIn("colab_remote_timeout", fin["error"], fin)
                self.assertNotIn("colab_local_timeout", fin["error"], fin)
            finally:
                mgr.stop()

    def test_colab_ssh_timeout_dispatches_term_kill_pgid_nonblocking_and_logs_reap_failure_issue_32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_dir = root / "ctrl"
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-l4",
                        "colab_transport": "ssh",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                    }
                },
            )

            # 1) End-to-end colab_ssh timeout through real reap_remote_pgid script execution:
            #    verifies kill -TERM -$pgid -> grace -> kill -KILL -$pgid kills a SIGTERM-ignoring grandchild.
            remote_ready = root / "remote_ready.json"
            remote_launcher = root / "remote_proc.py"
            remote_launcher.write_text(
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
                f"tmp = pathlib.Path({str(remote_ready)!r} + '.tmp')\n"
                "tmp.write_text(json.dumps({'pgid': os.getpgrp(), 'pid': os.getpid(), 'grandchild': gc.pid}))\n"
                f"os.replace(tmp, {str(remote_ready)!r})\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            remote_proc = subprocess.Popen(
                [sys.executable, str(remote_launcher)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            captured_reap_scripts: list[str] = []
            reap_calls: list[dict[str, Any]] = []
            try:
                remote_info = self._wait_read_json(remote_ready, timeout_sec=5.0)
                remote_pgid = int(remote_info["pgid"])
                self.assertEqual(remote_pgid, remote_proc.pid)

                # Local ssh wrapper prints the real remote_pgid and blocks until killed.
                fake_ssh_wrap = root / "fake_ssh_wrap.py"
                fake_ssh_wrap.write_text(
                    f"#!{sys.executable}\n"
                    "import time\n"
                    f"print('__RP_PGID__={remote_pgid}', flush=True)\n"
                    "print('compiling...', flush=True)\n"
                    "time.sleep(30)\n",
                    encoding="utf-8",
                )
                fake_ssh_wrap.chmod(0o755)

                real_subprocess_run = subprocess.run

                def _exec_real_reap_argv(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
                    captured_reap_scripts.append(argv[-1])
                    return real_subprocess_run(["/bin/sh", "-c", argv[-1]], capture_output=True, text=True, timeout=10.0)

                def _real_reaper_proxy(target: str, jid: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                    reap_calls.append({"target": target, "job_id": jid, "remote_pgid": remote_pgid, **kw})
                    with (
                        mock.patch("server.fleet_ssh.check_ssh_master", return_value="alive"),
                        mock.patch("server.fleet_ssh.subprocess.run", side_effect=_exec_real_reap_argv),
                    ):
                        return reap_remote_pgid(target, jid, remote_pgid=remote_pgid, **kw)

                mgr = FleetManager(
                    config_path=cfg,
                    data_dir=root / "data1",
                    ssh_control_dir=ctrl_dir,
                    ssh_master_warmer=lambda tgt, **kw: True,
                    remote_reaper=_real_reaper_proxy,
                    colab_bin_resolver=lambda: "/usr/local/bin/colab",
                    watchdog_interval_sec=60.0,
                    reap_grace_sec=0.4,
                    register_colab_hook=False,
                )
                try:
                    with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_wrap)):
                        sub = mgr.submit_exec(
                            node="colab-l4",
                            pool="cpu_build",
                            cmd=["python3", "scripts/dev/build.py"],
                            timeout_sec=0.6,
                        )
                        jid = sub["job_id"]
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            if mgr.get_job(jid)["job"].get("remote_pgid") == remote_pgid:
                                break
                            time.sleep(0.03)
                        self.assertEqual(mgr.get_job(jid)["job"].get("remote_pgid"), remote_pgid)

                        # Backdate exec_started_at so timeout triggers deterministically
                        rec = mgr._jobs[jid]
                        with rec.updated_cond:
                            rec.exec_started_at = time.time() - 5.0
                            rec.started_at = rec.exec_started_at

                        tick_cancelled = mgr.run_watchdog_tick(async_cancel=False)
                        self.assertEqual(tick_cancelled, [jid])
                        fin = _wait_for_job(mgr, jid, timeout_sec=5.0)
                        self.assertEqual(fin["status"], "timeout", fin)
                        self.assertIn("timeout", fin["error"])

                    self.assertEqual(len(reap_calls), 1, reap_calls)
                    self.assertEqual(reap_calls[0]["remote_pgid"], remote_pgid)
                    self.assertIs(reap_calls[0].get("allow_cold_proxy"), False)
                    self.assertEqual(len(captured_reap_scripts), 1)
                    self.assertIn(f"PGID={remote_pgid}", captured_reap_scripts[0])
                    self.assertIn('kill -TERM "-$PGID"', captured_reap_scripts[0])
                    self.assertIn('kill -KILL "-$PGID"', captured_reap_scripts[0])
                    self._wait_pids_dead([remote_info["pid"], remote_info["grandchild"]], timeout_sec=3.0)
                finally:
                    mgr.stop()
            finally:
                try:
                    os.killpg(remote_proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    remote_proc.wait(timeout=2.0)
                except Exception:
                    pass
                self._force_kill_recorded(remote_ready)

            # 2) async_cancel=True does not block watchdog tick when remote_reaper is slow,
            #    and remote_reaper failure is logged cleanly instead of silently swallowed.
            slow_reap_started = threading.Event()
            slow_reap_release = threading.Event()
            slow_reap_calls: list[dict[str, Any]] = []

            def _slow_failing_reaper(target: str, jid: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                slow_reap_calls.append({"target": target, "job_id": jid, "remote_pgid": remote_pgid, **kw})
                slow_reap_started.set()
                slow_reap_release.wait(timeout=3.0)
                return {"ok": False, "returncode": -1, "output": "", "error": "ssh master not alive (cold proxy disabled)", "reaped": False}

            fake_ssh_slow = root / "fake_ssh_slow.py"
            fake_ssh_slow.write_text(
                f"#!{sys.executable}\n"
                "import time\n"
                "print('__RP_PGID__=9191', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_ssh_slow.chmod(0o755)
            mgr2 = FleetManager(
                config_path=cfg,
                data_dir=root / "data2",
                ssh_control_dir=ctrl_dir,
                ssh_master_warmer=lambda tgt, **kw: True,
                remote_reaper=_slow_failing_reaper,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.3,
                register_colab_hook=False,
            )
            try:
                with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_slow)):
                    sub2 = mgr2.submit_exec(node="colab-l4", pool="cpu_build", cmd=["sleep", "30"], timeout_sec=0.5)
                    jid2 = sub2["job_id"]
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if mgr2.get_job(jid2)["job"].get("remote_pgid") == 9191:
                            break
                        time.sleep(0.03)
                    rec2 = mgr2._jobs[jid2]
                    with rec2.updated_cond:
                        rec2.exec_started_at = time.time() - 5.0
                        rec2.started_at = rec2.exec_started_at
                    t0 = time.monotonic()
                    cancelled_ids = mgr2.run_watchdog_tick(async_cancel=True)
                    tick_elapsed = time.monotonic() - t0
                    self.assertEqual(cancelled_ids, [jid2])
                    self.assertTrue(slow_reap_started.wait(timeout=2.0))
                    # Watchdog tick must have returned well before the slow reaper was released (3s max wait)
                    self.assertLess(tick_elapsed, 1.5, f"watchdog tick blocked for {tick_elapsed:.2f}s")
                    self.assertFalse(slow_reap_release.is_set())
                    # Second tick must not double-spawn cancel
                    self.assertEqual(mgr2.run_watchdog_tick(async_cancel=True), [])
                    slow_reap_release.set()
                    fin2 = _wait_for_job(mgr2, jid2, timeout_sec=5.0)
                    self.assertEqual(fin2["status"], "timeout", fin2)
                    self.assertIn("remote PGID reap failed", fin2["log_chunk"])
                    self.assertIn("ssh master not alive", fin2["log_chunk"])
                    self.assertEqual(len(slow_reap_calls), 1)
                    self.assertEqual(slow_reap_calls[0]["remote_pgid"], 9191)
                    self.assertIs(slow_reap_calls[0].get("allow_cold_proxy"), False)
                    self.assertFalse(rec2.remote_reaped)
            finally:
                slow_reap_release.set()
                mgr2.stop()

            # 3) NO_PGID race recovery: if cancel_job ran before __RP_PGID__ arrived and received NO_PGID,
            #    _exec_colab_ssh re-dispatches remote reap once job.remote_pgid is captured.
            race_reap_calls: list[int | None] = []
            race_first_reap_done = threading.Event()

            def _race_reaper(target: str, jid: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                race_reap_calls.append(remote_pgid)
                if remote_pgid is None:
                    race_first_reap_done.set()
                    return {"ok": True, "returncode": 0, "output": "NO_PGID", "error": "", "reaped": False}
                return {"ok": True, "returncode": 0, "output": f"REAPED={remote_pgid}", "error": "", "reaped": True}

            fake_ssh_race = root / "fake_ssh_race.py"
            fake_ssh_race.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, signal, sys, time\n"
                "def _on_term(s, f):\n"
                "    print('__RP_PGID__=6262', flush=True)\n"
                "    sys.exit(143)\n"
                "signal.signal(signal.SIGTERM, _on_term)\n"
                f"pathlib.Path({str(root / 'race_ready')!r}).write_text('1')\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_ssh_race.chmod(0o755)
            mgr3 = FleetManager(
                config_path=cfg,
                data_dir=root / "data3",
                ssh_control_dir=ctrl_dir,
                ssh_master_warmer=lambda tgt, **kw: True,
                remote_reaper=_race_reaper,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.3,
                register_colab_hook=False,
            )
            try:
                with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_race)):
                    sub3 = mgr3.submit_exec(node="colab-l4", pool="cpu_build", cmd=["sleep", "30"], timeout_sec=10.0)
                    jid3 = sub3["job_id"]
                    deadline = time.monotonic() + 5.0
                    while not (root / "race_ready").exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue((root / "race_ready").exists())
                    cres3 = mgr3.cancel_job(jid3, reason="timeout after 10.0s")
                    self.assertTrue(cres3["ok"])
                    self.assertEqual(cres3["status"], "timeout")
                    self.assertTrue(race_first_reap_done.is_set())
                    self.assertEqual(race_reap_calls, [None, 6262], f"expected NO_PGID retry with 6262, got {race_reap_calls}")
                    self.assertTrue(mgr3._jobs[jid3].remote_reaped)

                    # 4) Residual NO_PGID race where remote_pgid stays None (marker never arrived):
                    #    _exec_colab_ssh must STILL retry once so remote .pgid fallback can reap.
                    no_marker_calls: list[int | None] = []

                    def _no_marker_reaper(target: str, jid: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                        no_marker_calls.append(remote_pgid)
                        if len(no_marker_calls) == 1:
                            return {"ok": True, "returncode": 0, "output": "NO_PGID", "error": "", "reaped": False}
                        return {"ok": True, "returncode": 0, "output": "REAPED=5555", "error": "", "reaped": True}

                    fake_ssh_nomarker = root / "fake_ssh_nomarker.py"
                    fake_ssh_nomarker.write_text(
                        f"#!{sys.executable}\n"
                        "import pathlib, signal, sys, time\n"
                        "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(143))\n"
                        f"pathlib.Path({str(root / 'nomarker_ready')!r}).write_text('1')\n"
                        "time.sleep(30)\n",
                        encoding="utf-8",
                    )
                    fake_ssh_nomarker.chmod(0o755)
                    mgr4 = FleetManager(
                        config_path=cfg,
                        data_dir=root / "data4",
                        ssh_control_dir=ctrl_dir,
                        ssh_master_warmer=lambda tgt, **kw: True,
                        remote_reaper=_no_marker_reaper,
                        colab_bin_resolver=lambda: "/usr/local/bin/colab",
                        watchdog_interval_sec=60.0,
                        reap_grace_sec=0.3,
                        register_colab_hook=False,
                    )
                    try:
                        with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_nomarker)):
                            sub4 = mgr4.submit_exec(node="colab-l4", pool="cpu_build", cmd=["sleep", "30"], timeout_sec=10.0)
                            jid4 = sub4["job_id"]
                            deadline = time.monotonic() + 5.0
                            while not (root / "nomarker_ready").exists() and time.monotonic() < deadline:
                                time.sleep(0.02)
                            self.assertTrue((root / "nomarker_ready").exists())
                            cres4 = mgr4.cancel_job(jid4, reason="timeout after 10.0s")
                            self.assertTrue(cres4["ok"])
                            self.assertEqual(no_marker_calls, [None, None], f"expected NO_PGID retry even with pgid=None: {no_marker_calls}")
                            self.assertTrue(mgr4._jobs[jid4].remote_reaped)
                    finally:
                        mgr4.stop()
            finally:
                mgr3.stop()

    def test_colab_exec_tracks_remote_pgid_and_reaps_on_cancel_and_local_timeout_issue_32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home_dir = root / "home"
            home_dir.mkdir()
            jobs_dir = home_dir / ".cache" / "review-pane" / "jobs"

            # 1) _build_colab_exec_python writes <job_id>.pgid, emits __RP_PGID__=<pid>, and removes .pgid on exit
            wrapper_py = _build_colab_exec_python(
                [sys.executable, "-c", "import time; print('child-ok', flush=True); time.sleep(0.1)"],
                job_id="job-exec-pgid-1",
                timeout_sec=10.0,
            )
            env_home = {**os.environ, "HOME": str(home_dir)}
            p_ok = subprocess.run(
                [sys.executable, "-"],
                input=wrapper_py,
                capture_output=True,
                text=True,
                env=env_home,
                timeout=10.0,
            )
            self.assertEqual(p_ok.returncode, 0, f"stderr={p_ok.stderr}")
            pgid_lines = [parse_pgid_marker(line) for line in p_ok.stdout.splitlines()]
            pgid_lines = [x for x in pgid_lines if x is not None]
            self.assertEqual(len(pgid_lines), 1, f"expected __RP_PGID__ marker in {p_ok.stdout!r}")
            self.assertIn("child-ok", p_ok.stdout)
            self.assertFalse((jobs_dir / "job-exec-pgid-1.pgid").exists(), ".pgid file must be removed on exit")

            # 1b) Symlinked .pgid entry and symlinked jobs dir must NOT be followed, truncated, or unlinked
            victim = root / "victim.txt"
            victim.write_text("KEEP-ME\n", encoding="utf-8")
            sym_pgid = jobs_dir / "job-exec-sym.pgid"
            sym_pgid.symlink_to(victim)
            wrapper_sym = _build_colab_exec_python(
                [sys.executable, "-c", "print('sym-safe', flush=True)"],
                job_id="job-exec-sym",
                timeout_sec=10.0,
            )
            p_sym = subprocess.run(
                [sys.executable, "-"],
                input=wrapper_sym,
                capture_output=True,
                text=True,
                env=env_home,
                timeout=10.0,
            )
            self.assertEqual(p_sym.returncode, 0, f"stderr={p_sym.stderr}")
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP-ME\n")
            self.assertTrue(sym_pgid.is_symlink(), "pre-existing symlink must not be unlinked")

            sym_home = root / "sym_home"
            sym_cache = sym_home / ".cache" / "review-pane"
            sym_cache.mkdir(parents=True)
            real_target_dir = root / "target_jobs"
            real_target_dir.mkdir()
            (sym_cache / "jobs").symlink_to(real_target_dir)
            wrapper_sdir = _build_colab_exec_python(
                [sys.executable, "-c", "print('dir-safe', flush=True)"],
                job_id="job-exec-sdir",
                timeout_sec=10.0,
            )
            p_sdir = subprocess.run(
                [sys.executable, "-"],
                input=wrapper_sdir,
                capture_output=True,
                text=True,
                env={**os.environ, "HOME": str(sym_home)},
                timeout=10.0,
            )
            self.assertEqual(p_sdir.returncode, 0, f"stderr={p_sdir.stderr}")
            self.assertEqual(list(real_target_dir.iterdir()), [], "symlinked jobs dir must not be written")

            # 1c) Self-timeout removes .pgid file after killing child PGID
            wrapper_to = _build_colab_exec_python(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                job_id="job-exec-to",
                timeout_sec=1.0,
                kill_grace_sec=0.2,
            )
            p_to = subprocess.run(
                [sys.executable, "-"],
                input=wrapper_to,
                capture_output=True,
                text=True,
                env=env_home,
                timeout=10.0,
            )
            self.assertEqual(p_to.returncode, 0, f"stderr={p_to.stderr}")
            self.assertIn("__RP_REMOTE_TIMEOUT__", p_to.stdout)
            self.assertFalse((jobs_dir / "job-exec-to.pgid").exists(), ".pgid file must be removed after timeout")

            # 2) colab_exec captures remote_pgid (stripped from logs) and dispatches real reap_remote_pgid
            #    (TERM -> grace -> KILL) on explicit cancel_job() AND on colab_local_timeout.
            reap_calls: list[dict[str, Any]] = []
            captured_scripts: list[str] = []
            real_subprocess_run = subprocess.run

            def _exec_real_reap_argv(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
                captured_scripts.append(argv[-1])
                return real_subprocess_run(["/bin/sh", "-c", argv[-1]], capture_output=True, text=True, timeout=10.0)

            def _real_reaper(target: str, jid: str, remote_pgid: int | None = None, **kw: Any) -> dict[str, Any]:
                reap_calls.append({"target": target, "job_id": jid, "remote_pgid": remote_pgid, **kw})
                with (
                    mock.patch("server.fleet_ssh.check_ssh_master", return_value="alive"),
                    mock.patch("server.fleet_ssh.subprocess.run", side_effect=_exec_real_reap_argv),
                ):
                    return reap_remote_pgid(target, jid, remote_pgid=remote_pgid, **kw)

            # Spawn a real separate process group ignoring SIGTERM to verify colab_exec reap kills it
            exec_ready = root / "exec_remote_ready.json"
            exec_remote_py = root / "exec_remote_proc.py"
            exec_remote_py.write_text(
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
                f"tmp = pathlib.Path({str(exec_ready)!r} + '.tmp')\n"
                "tmp.write_text(json.dumps({'pgid': os.getpgrp(), 'pid': os.getpid(), 'grandchild': gc.pid}))\n"
                f"os.replace(tmp, {str(exec_ready)!r})\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            exec_remote_proc = subprocess.Popen(
                [sys.executable, str(exec_remote_py)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            exec_info = self._wait_read_json(exec_ready, timeout_sec=5.0)
            exec_pgid = int(exec_info["pgid"])

            fake_colab_exec = root / "fake_colab_exec_pgid.py"
            fake_colab_exec.write_text(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "_ = sys.stdin.read()\n"
                "print('__RP_START__', flush=True)\n"
                f"print('__RP_PGID__={exec_pgid}', flush=True)\n"
                "print('exec-running', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            fake_colab_exec.chmod(0o755)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-exec-n": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "exec-l4",
                        "colab_transport": "exec",
                    }
                },
            )
            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_lock_dir=root / "gpu_locks",
                colab_bin_resolver=lambda: str(fake_colab_exec),
                colab_env_builder=lambda: dict(os.environ),
                remote_reaper=_real_reaper,
                watchdog_interval_sec=60.0,
                reap_grace_sec=0.4,
                register_colab_hook=False,
            )
            try:
                # Explicit cancel kills real remote process group + SIGTERM-ignoring grandchild
                sub_c = mgr.submit_exec(node="colab-exec-n", pool="cpu_build", cmd=["sleep", "30"], timeout_sec=30.0)
                jid_c = sub_c["job_id"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if mgr.get_job(jid_c)["job"].get("remote_pgid") == exec_pgid:
                        break
                    time.sleep(0.03)
                jmid_c = mgr.get_job(jid_c)["job"]
                self.assertEqual(jmid_c["remote_pgid"], exec_pgid)
                self.assertNotIn("__RP_PGID__", jmid_c["log_chunk"])
                self.assertIn("exec-running", jmid_c["log_chunk"])
                cres = mgr.cancel_job(jid_c)
                self.assertTrue(cres["ok"])
                self.assertTrue(cres["remote_reaped"])
                self.assertEqual(len(reap_calls), 1)
                self.assertEqual(reap_calls[0]["target"], "root@exec-l4")
                self.assertEqual(reap_calls[0]["remote_pgid"], exec_pgid)
                self.assertIs(reap_calls[0].get("allow_cold_proxy"), False)
                self.assertIn('kill -TERM "-$PGID"', captured_scripts[0])
                self.assertIn('kill -KILL "-$PGID"', captured_scripts[0])
                self._wait_pids_dead([exec_info["pid"], exec_info["grandchild"]], timeout_sec=3.0)

                # Local timeout (colab_local_timeout) also dispatches guarded remote reap
                reap_calls.clear()
                sub_t = mgr.submit_exec(node="colab-exec-n", pool="cpu_build", cmd=["sleep", "30"], timeout_sec=0.6)
                jid_t = sub_t["job_id"]
                fin_t = _wait_for_job(mgr, jid_t, timeout_sec=5.0)
                self.assertEqual(fin_t["status"], "timeout", fin_t)
                self.assertEqual(len(reap_calls), 1, reap_calls)
                self.assertEqual(reap_calls[0]["target"], "root@exec-l4")
                self.assertEqual(reap_calls[0]["remote_pgid"], exec_pgid)
                self.assertIs(reap_calls[0].get("allow_cold_proxy"), False)
            finally:
                mgr.stop()
                try:
                    os.killpg(exec_remote_proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    exec_remote_proc.wait(timeout=2.0)
                except Exception:
                    pass
                self._force_kill_recorded(exec_ready)


class _StatefulFakeGPUManager(_FakeGPUManager):
    def __init__(self, gpu_states: dict[int, dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.gpu_states: dict[int, dict[str, Any]] = dict(gpu_states or {})

    def get_state(self, force: bool = False) -> dict[str, Any]:
        with self.lock:
            gpus = []
            for idx in sorted(self.gpu_states):
                entry = dict(self.gpu_states[idx])
                entry["index"] = idx
                if idx in self.held_by_gpu:
                    entry["is_leased"] = True
                    entry["is_held"] = False
                gpus.append(entry)
            return {"ok": True, "available": True, "gpus": gpus, "visible_gpus": gpus}

    def acquire_lease(self, **kwargs: Any) -> dict[str, Any]:
        gpu_idx = kwargs.get("gpu_index")
        with self.lock:
            self.acquire_calls.append(dict(kwargs))
            if gpu_idx is not None:
                st = self.gpu_states.get(int(gpu_idx))
                if int(gpu_idx) in self.held_by_gpu or (st is not None and st.get("is_leased")):
                    return {"ok": False, "reason": "busy", "error": f"gpu {gpu_idx} busy"}
                if st is not None and not st.get("is_held") and kwargs.get("held_only", True):
                    return {"ok": False, "reason": "no_held_gpu", "error": f"gpu {gpu_idx} not held"}
            self._seq += 1
            lid = f"fake-lease-{self._seq}"
            self.active_leases[lid] = dict(kwargs)
            if gpu_idx is not None:
                self.held_by_gpu[int(gpu_idx)] = lid
            return {"ok": True, "lease_id": lid, "gpu_index": gpu_idx}


class TestFleetReloadAndMultiGPU(unittest.TestCase):
    def _write_cfg(self, path: Path, hosts: dict[str, Any]) -> Path:
        path.write_text(json.dumps({"hosts": hosts}), encoding="utf-8")
        return path

    def _bump_write(self, path: Path, text: str, prev_mtime_ns: int) -> int:
        path.write_text(text, encoding="utf-8")
        st = path.stat()
        if st.st_mtime_ns <= prev_mtime_ns:
            new_ns = prev_mtime_ns + 10_000_000
            os.utime(path, ns=(new_ns, new_ns))
            st = path.stat()
        return int(st.st_mtime_ns)

    def test_auto_reload_on_mtime_change_preserves_inflight_jobs_and_invalid_json_failsafe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt = root / "wt"
            wt.mkdir()
            release_flag = root / "release_alpha"
            started_flag = root / "alpha_started"
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "alpha": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                    "beta": {"enabled": False, "transport": "local", "gpu_mode": "dedicated"},
                },
            )
            last_ns = int(cfg.stat().st_mtime_ns)
            store = ReviewStateStore(root / "data")
            mgr = FleetManager(
                config_path=cfg,
                store=store,
                data_dir=root / "data",
                register_colab_hook=False,
            )
            secret = "reload-test-token"
            httpd = create_sidecar_server(port=0, ui_token=secret, fleet_manager=mgr)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # Start an in-flight job on alpha that waits for release_flag
                py_wait = (
                    "import pathlib, sys, time\n"
                    "pathlib.Path(sys.argv[1]).write_text('1')\n"
                    "rel = pathlib.Path(sys.argv[2])\n"
                    "t0 = time.monotonic()\n"
                    "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                    "    time.sleep(0.02)\n"
                    "assert rel.exists()\n"
                    "print('alpha-done')\n"
                )
                code, sub = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "alpha", "pool": "cpu_build", "cmd": [sys.executable, "-c", py_wait, str(started_flag), str(release_flag)]},
                )
                self.assertEqual(code, 202)
                alpha_id = sub["job_id"]
                deadline = time.monotonic() + 5.0
                while not started_flag.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(started_flag.exists())

                # Edit config on disk: enable beta and add gamma
                last_ns = self._bump_write(
                    cfg,
                    json.dumps(
                        {
                            "hosts": {
                                "alpha": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "beta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "gamma": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                            }
                        }
                    ),
                    last_ns,
                )
                # GET /fleet/nodes auto-reloads WITHOUT restarting or calling /fleet/reload
                code, nodes_resp = _http_json(f"{base}/fleet/nodes", token=secret)
                self.assertEqual(code, 200)
                self.assertTrue(nodes_resp["nodes"]["beta"]["enabled"])
                self.assertIn("gamma", nodes_resp["nodes"])
                alpha_jobs = [j["id"] for j in nodes_resp["nodes"]["alpha"]["active_jobs"]]
                self.assertIn(alpha_id, alpha_jobs)

                # Add delta and immediately hit POST /fleet/exec (before calling /fleet/nodes)
                last_ns = self._bump_write(
                    cfg,
                    json.dumps(
                        {
                            "hosts": {
                                "alpha": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "beta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "gamma": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "delta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                            }
                        }
                    ),
                    last_ns,
                )
                code, delta_exec = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "delta", "pool": "cpu_build", "cmd": [sys.executable, "-c", "print('delta-ok')"], "wait_sec": 5.0},
                )
                self.assertEqual(code, 200)
                self.assertEqual(delta_exec["status"], "succeeded")

                # Add epsilon and immediately hit POST /fleet/sync (before calling /fleet/nodes)
                last_ns = self._bump_write(
                    cfg,
                    json.dumps(
                        {
                            "hosts": {
                                "alpha": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "beta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "gamma": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "delta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "epsilon": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                            }
                        }
                    ),
                    last_ns,
                )
                code, sync_resp = _http_json(
                    f"{base}/fleet/sync",
                    method="POST",
                    token=secret,
                    body={"worktree": str(wt), "nodes": ["epsilon"]},
                )
                self.assertEqual(code, 200)
                self.assertTrue(sync_resp["ok"])

                # Temporarily write invalid JSON -> auto-reload keeps last-known-good; /fleet/reload returns 400
                last_ns = self._bump_write(cfg, "{broken-json", last_ns)
                stderr_buf: list[str] = []
                with mock.patch("sys.stderr.write", side_effect=stderr_buf.append):
                    code, safe_nodes = _http_json(f"{base}/fleet/nodes", token=secret)
                    # Second call with same broken mtime_ns should NOT spam stderr
                    code2, _ = _http_json(f"{base}/fleet/nodes", token=secret)
                self.assertEqual(code, 200)
                self.assertEqual(code2, 200)
                self.assertEqual(len(stderr_buf), 1, f"expected single warning, got {stderr_buf!r}")
                self.assertIn("epsilon", safe_nodes["nodes"])
                self.assertIn(alpha_id, [j["id"] for j in safe_nodes["nodes"]["alpha"]["active_jobs"]])

                code, bad_reload = _http_json(f"{base}/fleet/reload", method="POST", token=secret, body={})
                self.assertEqual(code, 400)
                self.assertEqual(bad_reload.get("reason"), "invalid_config")

                # Fix JSON and call POST /fleet/reload explicitly -> 200 reloaded=True, in-flight job preserved
                last_ns = self._bump_write(
                    cfg,
                    json.dumps(
                        {
                            "hosts": {
                                "alpha": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                                "beta": {"enabled": False, "transport": "local", "gpu_mode": "dedicated"},
                                "zeta": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"},
                            }
                        }
                    ),
                    last_ns,
                )
                code, ok_reload = _http_json(f"{base}/fleet/reload", method="POST", token=secret, body={})
                self.assertEqual(code, 200)
                self.assertTrue(ok_reload["ok"])
                self.assertTrue(ok_reload["reloaded"])
                self.assertFalse(ok_reload["nodes"]["beta"]["enabled"])
                self.assertIn("zeta", ok_reload["nodes"])
                self.assertIn(alpha_id, [j["id"] for j in ok_reload["nodes"]["alpha"]["active_jobs"]])

                # Release alpha and confirm it finishes cleanly
                release_flag.write_text("go")
                fin = _wait_for_job(mgr, alpha_id, timeout_sec=5.0)
                self.assertEqual(fin["status"], "succeeded", fin)
            finally:
                release_flag.write_text("go")
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=2.0)

    def test_auto_reload_when_config_appears_and_disappears(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            fake_home.mkdir()
            cfg = root / "hosts.json"
            with mock.patch.object(Path, "home", return_value=fake_home):
                with mock.patch.dict(
                    os.environ,
                    {"REVIEW_PANE_FLEET_CONFIG": "", "BRIDGEMOE_CROSS_HW_CONFIG": ""},
                    clear=False,
                ):
                    mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)
                    self.assertEqual(mgr.get_nodes_state()["nodes"], {})
                    cfg.write_text(json.dumps({"hosts": {"n1": {"enabled": True, "transport": "local"}}}), encoding="utf-8")
                    self.assertIn("n1", mgr.get_nodes_state()["nodes"])
                    cfg.unlink()
                    self.assertEqual(mgr.get_nodes_state()["nodes"], {})

    def test_multigpu_local_pool_parallel_auto_scheduling_and_queueing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "forbid_gpus": [3],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            fake_gpu = _StatefulFakeGPUManager(
                {
                    2: {"is_held": True, "is_leased": False, "is_pending_rehold": False, "is_idle": False},
                    7: {"is_held": True, "is_leased": False, "is_pending_rehold": False, "is_idle": False},
                }
            )
            store = ReviewStateStore(root / "data")
            mgr = FleetManager(
                config_path=cfg,
                store=store,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )

            secret = "multigpu-token"
            httpd = create_sidecar_server(port=0, ui_token=secret, fleet_manager=mgr)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                code, nodes_resp = _http_json(f"{base}/fleet/nodes", token=secret)
                self.assertEqual(code, 200)
                node_info = nodes_resp["nodes"]["local-4090"]
                self.assertEqual(node_info["gpu_indices"], [2, 7])
                self.assertEqual(node_info["pools"]["gpu_exec"]["limit"], 2)

                barrier_dir = root / "barrier"
                barrier_dir.mkdir()
                events_file = root / "events.jsonl"
                release_pair = root / "release_pair"

                # Jobs 1 & 2 both wait until both are inside the critical section, proving true parallelism
                py_pair = (
                    "import json, os, pathlib, sys, time\n"
                    "b = pathlib.Path(sys.argv[1]); ev = pathlib.Path(sys.argv[2]); rel = pathlib.Path(sys.argv[3]); tag = sys.argv[4]\n"
                    "cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')\n"
                    "with ev.open('a') as fh: fh.write(json.dumps({'ev':'start','tag':tag,'cvd':cvd}) + '\\n')\n"
                    "(b / tag).write_text(cvd)\n"
                    "t0 = time.monotonic()\n"
                    "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                    "    time.sleep(0.02)\n"
                    "with ev.open('a') as fh: fh.write(json.dumps({'ev':'end','tag':tag,'cvd':cvd}) + '\\n')\n"
                    "print(f'{tag}:{cvd}')\n"
                )
                code1, r1 = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "local-4090", "needs_gpu": True, "cmd": [sys.executable, "-c", py_pair, str(barrier_dir), str(events_file), str(release_pair), "j1"]},
                )
                code2, r2 = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "local-4090", "needs_gpu": True, "cmd": [sys.executable, "-c", py_pair, str(barrier_dir), str(events_file), str(release_pair), "j2"]},
                )
                self.assertEqual(code1, 202)
                self.assertEqual(code2, 202)

                # Wait until BOTH j1 and j2 are concurrently running on GPU 2 and GPU 7
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if (barrier_dir / "j1").exists() and (barrier_dir / "j2").exists():
                        break
                    time.sleep(0.02)
                self.assertTrue((barrier_dir / "j1").exists() and (barrier_dir / "j2").exists(), "j1 and j2 did not run in parallel!")

                # Submit 3rd auto job -> MUST queue behind the 2 running slots
                code3, r3 = _http_json(
                    f"{base}/fleet/exec",
                    method="POST",
                    token=secret,
                    body={"node": "local-4090", "needs_gpu": True, "cmd": [sys.executable, "-c", py_pair, str(barrier_dir), str(events_file), str(release_pair), "j3"]},
                )
                self.assertEqual(code3, 202)
                time.sleep(0.15)
                code, mid_nodes = _http_json(f"{base}/fleet/nodes", token=secret)
                self.assertEqual(code, 200)
                gpu_pool = mid_nodes["nodes"]["local-4090"]["pools"]["gpu_exec"]
                self.assertEqual(gpu_pool["running"], 2)
                self.assertEqual(gpu_pool["queued"], 1)
                self.assertEqual(set(gpu_pool["holders"].keys()), {"2", "7"})
                self.assertFalse((barrier_dir / "j3").exists(), "3rd job should be queued while 2 slots are busy")

                # Release j1 & j2 -> j3 runs next
                release_pair.write_text("go")
                j1 = _wait_for_job(mgr, r1["job_id"])
                j2 = _wait_for_job(mgr, r2["job_id"])
                j3 = _wait_for_job(mgr, r3["job_id"])
                self.assertEqual(j1["status"], "succeeded", j1)
                self.assertEqual(j2["status"], "succeeded", j2)
                self.assertEqual(j3["status"], "succeeded", j3)
                self.assertEqual({j1["gpu_index"], j2["gpu_index"]}, {2, 7})
                self.assertIn(j3["gpu_index"], {2, 7})
                self.assertEqual((barrier_dir / "j1").read_text(), str(j1["gpu_index"]))
                self.assertEqual((barrier_dir / "j2").read_text(), str(j2["gpu_index"]))
                self.assertEqual((barrier_dir / "j3").read_text(), str(j3["gpu_index"]))

                events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
                in_flight = 0
                max_in_flight = 0
                for rec in events:
                    in_flight += 1 if rec["ev"] == "start" else -1
                    max_in_flight = max(max_in_flight, in_flight)
                self.assertEqual(max_in_flight, 2)
                self.assertEqual(len(fake_gpu.acquire_calls), 3)
                self.assertEqual(len(fake_gpu.release_calls), 3)
                self.assertEqual(fake_gpu.held_by_gpu, {})
            finally:
                release_pair.write_text("go")
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=2.0)

    def test_multigpu_explicit_gpu_index_forbid_and_mutual_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "forbid_gpus": [3],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            fake_gpu = _FakeGPUManager()
            mgr = FleetManager(
                config_path=cfg,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )

            # Reject forbidden, disallowed, and negative gpu_index
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=3, cmd=[sys.executable, "-c", "pass"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_gpu")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=5, cmd=[sys.executable, "-c", "pass"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=-1, cmd=[sys.executable, "-c", "pass"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "invalid_gpu")

            # Explicit gpu_index=7 targets GPU 7 exclusively
            r7 = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                gpu_index=7,
                cmd=[sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"],
                wait_sec=5.0,
            )
            j7 = _wait_for_job(mgr, r7["job_id"])
            self.assertEqual(j7["status"], "succeeded", j7)
            self.assertEqual(j7["gpu_index"], 7)
            self.assertEqual(r7["gpu_index"], 7)
            self.assertEqual(j7["log_chunk"].strip(), "7")

            # Mix explicit gpu_index=2 (held open) + explicit gpu_index=2 (queued) + auto (runs immediately on GPU 7!)
            started2 = root / "started2"
            rel2 = root / "rel2"
            py_hold = (
                "import pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1]).write_text('1')\n"
                "rel = pathlib.Path(sys.argv[2])\n"
                "t0 = time.monotonic()\n"
                "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                "    time.sleep(0.02)\n"
            )
            e1 = mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=2, cmd=[sys.executable, "-c", py_hold, str(started2), str(rel2)])
            deadline = time.monotonic() + 5.0
            while not started2.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(started2.exists())

            e2 = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                gpu_index=2,
                cmd=[sys.executable, "-c", "import time; print('e2')"],
            )
            auto_job = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                cmd=[sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"],
                wait_sec=5.0,
            )
            # Auto job MUST finish on GPU 7 while e1 is still holding GPU 2 and e2 is still queued for GPU 2!
            auto_fin = _wait_for_job(mgr, auto_job["job_id"], timeout_sec=5.0)
            self.assertEqual(auto_fin["status"], "succeeded", auto_fin)
            self.assertEqual(auto_fin["gpu_index"], 7)
            self.assertEqual(auto_fin["log_chunk"].strip(), "7")
            self.assertEqual(mgr.get_job(e2["job_id"])["job"]["status"], "queued")

            rel2.write_text("go")
            self.assertEqual(_wait_for_job(mgr, e1["job_id"])["status"], "succeeded")
            e2_fin = _wait_for_job(mgr, e2["job_id"])
            self.assertEqual(e2_fin["status"], "succeeded")
            self.assertEqual(e2_fin["gpu_index"], 2)

    def test_multigpu_auto_prefers_idle_held_gpu_and_defers_gpu_template(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                        "env": {"MY_GPU": "{gpu}", "CUDA_VISIBLE_DEVICES": "{gpu}"},
                    }
                },
            )
            # GPU 2 is externally leased; GPU 7 is idle held -> auto job MUST pick GPU 7 immediately
            fake_gpu = _StatefulFakeGPUManager(
                {
                    2: {"is_held": False, "is_leased": True, "is_pending_rehold": False, "is_idle": False},
                    7: {"is_held": True, "is_leased": False, "is_pending_rehold": False, "is_idle": False},
                }
            )
            mgr = FleetManager(
                config_path=cfg,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )
            res = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                cmd=[sys.executable, "-c", "import os; print(os.environ['MY_GPU'] + ':' + os.environ['CUDA_VISIBLE_DEVICES'])"],
                wait_sec=5.0,
            )
            fin = _wait_for_job(mgr, res["job_id"])
            self.assertEqual(fin["status"], "succeeded", fin)
            self.assertEqual(fin["gpu_index"], 7)
            self.assertEqual(fin["log_chunk"].strip(), "7:7")
            self.assertEqual([c["gpu_index"] for c in fake_gpu.acquire_calls], [7])

            # Fallback test when GPUManager has no get_state() and GPU 2 returns busy from acquire_lease
            fallback_gpu = _FakeGPUManager()
            fallback_gpu.held_by_gpu[2] = "external-holder"
            mgr2 = FleetManager(
                config_path=cfg,
                gpu_manager=fallback_gpu,  # type: ignore[arg-type]
                data_dir=root / "data2",
                register_colab_hook=False,
            )
            res2 = mgr2.submit_exec(
                node="local-4090",
                needs_gpu=True,
                cmd=[sys.executable, "-c", "import os; print(os.environ['MY_GPU'] + ':' + os.environ['CUDA_VISIBLE_DEVICES'])"],
                wait_sec=5.0,
            )
            fin2 = _wait_for_job(mgr2, res2["job_id"])
            self.assertEqual(fin2["status"], "succeeded", fin2)
            self.assertEqual(fin2["gpu_index"], 7)
            self.assertEqual(fin2["log_chunk"].strip(), "7:7")

    def test_multigpu_all_configured_gpus_forbidden_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "locked": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_indices": [2, 7],
                        "forbid_gpus": [2, 7],
                        "gpu_mode": "dedicated",
                    }
                },
            )
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)
            self.assertEqual(mgr.get_nodes_state()["nodes"]["locked"]["pools"]["gpu_exec"]["limit"], 0)
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="locked", needs_gpu=True, cmd=[sys.executable, "-c", "pass"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_gpu")

    def test_reload_rejects_null_hosts_and_detects_same_size_preserved_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {"nodeA": {"enabled": True, "transport": "local", "gpu_index": 2}},
            )
            orig_st = cfg.stat()
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)
            self.assertEqual(mgr.get_nodes_state()["nodes"]["nodeA"]["gpu_index"], 2)

            # Same-size rewrite with mtime_ns restored to original value MUST still reload (ctime_ns/ino)
            same_size_text = json.dumps({"hosts": {"nodeA": {"enabled": True, "transport": "local", "gpu_index": 7}}})
            self.assertEqual(len(same_size_text), len(cfg.read_text(encoding="utf-8")))
            cfg.write_text(same_size_text, encoding="utf-8")
            os.utime(cfg, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            self.assertEqual(mgr.get_nodes_state()["nodes"]["nodeA"]["gpu_index"], 7)

            # {"hosts": null} and {"hosts": null, "nodes": ...} MUST fail-safe & raise on strict reload
            for bad_payload in ({"hosts": None}, {"nodes": None}, {"hosts": None, "nodes": {"x": {"transport": "local"}}}):
                cfg.write_text(json.dumps(bad_payload), encoding="utf-8")
                with mock.patch("sys.stderr.write"):
                    self.assertIn("nodeA", mgr.get_nodes_state()["nodes"])
                with self.assertRaises(FleetValidationError) as ctx:
                    mgr.reload_nodes()
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.reason, "invalid_config")

    def test_removed_node_keeps_active_job_visible_and_ssh_reap_uses_original_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            release_flag = root / "release_rem"
            started_flag = root / "started_rem"
            cfg = self._write_cfg(
                root / "hosts.json",
                {"temp-local": {"enabled": True, "transport": "local", "gpu_mode": "dedicated"}},
            )
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)
            py_wait = (
                "import pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1]).write_text('1')\n"
                "rel = pathlib.Path(sys.argv[2])\n"
                "t0 = time.monotonic()\n"
                "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                "    time.sleep(0.02)\n"
            )
            sub = mgr.submit_exec(node="temp-local", pool="cpu_build", cmd=[sys.executable, "-c", py_wait, str(started_flag), str(release_flag)])
            deadline = time.monotonic() + 5.0
            while not started_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(started_flag.exists())

            # Remove node from config while job is active -> still visible with removed=True
            self._write_cfg(root / "hosts.json", {"other": {"enabled": True, "transport": "local"}})
            nodes = mgr.get_nodes_state()["nodes"]
            self.assertIn("temp-local", nodes)
            self.assertTrue(nodes["temp-local"].get("removed"))
            self.assertIn(sub["job_id"], [j["id"] for j in nodes["temp-local"]["active_jobs"]])
            release_flag.write_text("go")
            self.assertEqual(_wait_for_job(mgr, sub["job_id"])["status"], "succeeded")
            self.assertNotIn("temp-local", mgr.get_nodes_state()["nodes"])

            # SSH job retarget/removal: cancel_job MUST reap the original ssh_target
            reaped_targets: list[str] = []
            ssh_cfg = self._write_cfg(
                root / "ssh_hosts.json",
                {"ssh-box": {"enabled": True, "transport": "ssh", "ssh_target": "orig-host"}},
            )
            ssh_mgr = FleetManager(
                config_path=ssh_cfg,
                data_dir=root / "ssh_data",
                ssh_master_warmer=lambda tgt, **kw: True,
                remote_reaper=lambda tgt, jid, **kw: (reaped_targets.append(tgt) or {"ok": True}),
                register_colab_hook=False,
            )
            with mock.patch("server.fleet.subprocess.Popen") as mock_popen:
                fake_proc = mock.MagicMock()
                fake_proc.pid = 424242
                fake_proc.stdout = mock.MagicMock()
                fake_proc.stdout.readline.side_effect = [b"", b""]
                fake_proc.poll.return_value = None
                fake_proc.wait.return_value = 0
                gate = threading.Event()
                started_ssh = threading.Event()

                def _block_readline() -> bytes:
                    started_ssh.set()
                    gate.wait(timeout=5.0)
                    return b""

                fake_proc.stdout.readline.side_effect = _block_readline
                mock_popen.return_value = fake_proc
                ssh_sub = ssh_mgr.submit_exec(node="ssh-box", pool="cpu_build", cmd=["sleep", "60"])
                self.assertTrue(started_ssh.wait(timeout=5.0))
                # Retarget node to a DIFFERENT host and reload
                self._write_cfg(
                    root / "ssh_hosts.json",
                    {"ssh-box": {"enabled": True, "transport": "ssh", "ssh_target": "new-host"}},
                )
                ssh_mgr.reload_config(strict=True)
                cancel_res = ssh_mgr.cancel_job(ssh_sub["job_id"])
                gate.set()
                self.assertTrue(cancel_res["ok"])
                self.assertEqual(reaped_targets, ["orig-host"])
                _wait_for_job(ssh_mgr, ssh_sub["job_id"])

    def test_multigpu_blocks_cmd_env_bypass_and_overrides_inherited_cvd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "forbid_gpus": [3],
                        "gpu_mode": "dedicated",
                    }
                },
            )
            mgr = FleetManager(config_path=cfg, data_dir=root / "data", register_colab_hook=False)

            # Out-of-pool GPU in env or cmd -> gpu_not_allowed
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    env={"CUDA_VISIBLE_DEVICES": "5"},
                    cmd=[sys.executable, "-c", "pass"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    cmd=[sys.executable, "train.py", "--gpu", "5"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            # Conflicting explicit gpu_index vs env/cmd -> gpu_conflict
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    gpu_index=2,
                    env={"CUDA_VISIBLE_DEVICES": "7"},
                    cmd=[sys.executable, "-c", "pass"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_conflict")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    gpu_index=2,
                    cmd=[sys.executable, "train.py", "--gpu=7"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_conflict")

            # Auto job with explicit allowed literal CUDA_VISIBLE_DEVICES="7" pins slot to 7
            pinned = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                env={"CUDA_VISIBLE_DEVICES": "7"},
                cmd=[sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"],
                wait_sec=5.0,
            )
            self.assertEqual(pinned["gpu_index"], 7)
            p_fin = _wait_for_job(mgr, pinned["job_id"])
            self.assertEqual(p_fin["log_chunk"].strip(), "7")

            # Auto job with multiple GPUs in cmd or CUDA_VISIBLE_DEVICES -> gpu_conflict
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    cmd=["env", "CUDA_VISIBLE_DEVICES=2,7", sys.executable, "-c", "pass"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_conflict")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    env={"CUDA_VISIBLE_DEVICES": "2,7"},
                    cmd=[sys.executable, "-c", "pass"],
                )
            self.assertEqual(ctx.exception.reason, "gpu_conflict")

            # Auto job with single allowed literal --gpu 7 in cmd pins slot to 7
            pinned_cmd = mgr.submit_exec(
                node="local-4090",
                needs_gpu=True,
                cmd=[sys.executable, "-c", "import os, sys; print(os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[2])", "--gpu", "7"],
                wait_sec=5.0,
            )
            self.assertEqual(pinned_cmd["gpu_index"], 7)
            pc_fin = _wait_for_job(mgr, pinned_cmd["job_id"])
            self.assertEqual(pc_fin["status"], "succeeded", pc_fin)
            self.assertEqual(pc_fin["log_chunk"].strip(), "7 7")

            # Inherited os.environ["CUDA_VISIBLE_DEVICES"]="5" on sidecar MUST be overwritten by allocated GPU
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5"}, clear=False):
                inh = mgr.submit_exec(
                    node="local-4090",
                    needs_gpu=True,
                    gpu_index=7,
                    cmd=[sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"],
                    wait_sec=5.0,
                )
                inh_fin = _wait_for_job(mgr, inh["job_id"])
            self.assertEqual(inh_fin["status"], "succeeded", inh_fin)
            self.assertEqual(inh_fin["log_chunk"].strip(), "7")

    def test_multigpu_queued_job_revalidates_after_reload_and_swap_respects_fifo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            fake_gpu = _FakeGPUManager()
            mgr = FleetManager(
                config_path=cfg,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )

            # 1) Queued explicit job for GPU 7 fails cleanly if reload forbids GPU 7 before it acquires
            hold7 = root / "hold7"
            rel7 = root / "rel7"
            py_hold = (
                "import pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1]).write_text('1')\n"
                "rel = pathlib.Path(sys.argv[2])\n"
                "t0 = time.monotonic()\n"
                "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                "    time.sleep(0.02)\n"
            )
            j_hold = mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=7, cmd=[sys.executable, "-c", py_hold, str(hold7), str(rel7)])
            deadline = time.monotonic() + 5.0
            while not hold7.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(hold7.exists())

            j_q7 = mgr.submit_exec(node="local-4090", needs_gpu=True, gpu_index=7, cmd=[sys.executable, "-c", "print('should-not-run')"])
            self.assertEqual(mgr.get_job(j_q7["job_id"])["job"]["status"], "queued")

            self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2],
                        "forbid_gpus": [7],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            mgr.reload_config(strict=True)
            rel7.write_text("go")
            self.assertEqual(_wait_for_job(mgr, j_hold["job_id"])["status"], "succeeded")
            q7_fin = _wait_for_job(mgr, j_q7["job_id"])
            self.assertEqual(q7_fin["status"], "cancelled", q7_fin)
            self.assertIn("no longer allowed", q7_fin["error"])

            # 2) _try_switch_auto_gpu_slot MUST NOT steal a GPU reserved by an earlier queued explicit job
            self._write_cfg(
                root / "hosts.json",
                {
                    "local-4090": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            mgr.reload_config(strict=True)
            cfg_obj = mgr._nodes["local-4090"]
            rt = mgr._get_node_runtime("local-4090")
            # Construct synthetic queue state under rt.cond
            from server.fleet import _FleetJobRecord
            rec_e = _FleetJobRecord(
                id="e-old", node="local-4090", pool="gpu_exec", status="queued",
                label="e-old", cmd=["true"], cwd="", env={}, worktree="", conversation_id="",
                gpu_index=2, owner_pid=None, timeout_sec=10.0, colab_session="",
                log_path=str(root / "e.log"), created_at=time.time(), queue_seq=1,
            )
            rec_j = _FleetJobRecord(
                id="j-new", node="local-4090", pool="gpu_exec", status="running",
                label="j-new", cmd=["true"], cwd="", env={}, worktree="", conversation_id="",
                gpu_index=7, owner_pid=None, timeout_sec=10.0, colab_session="",
                log_path=str(root / "j.log"), created_at=time.time(),
                auto_gpu=True, auto_gpu_candidates=(2, 7), queue_seq=2,
            )
            with mgr._lock:
                mgr._jobs["e-old"] = rec_e
                mgr._jobs["j-new"] = rec_j
            with rt.cond:
                rt.gpu_queue.append("e-old")
                rt.gpu_running_by_idx[7] = "j-new"
            self.assertIsNone(mgr._try_switch_auto_gpu_slot(cfg_obj, rec_j, exclude={7}))
            with rt.cond:
                rt.gpu_queue.remove("e-old")
                rt.gpu_running_by_idx.pop(7, None)

    def test_held_mode_rejects_allow_idle_and_out_of_pool_gpu_on_all_transports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "local-held": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "forbid_flags": ["--no-rehold"],
                        "forbid_gpus": [3],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--run", "--gpu", "{gpu}", "--"],
                    },
                    "ssh-held": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "forbid_gpus": [3],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--run", "--gpu", "{gpu}", "--"],
                    },
                    "held-empty-pool": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    },
                    "ssh-bad-prefix": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "fake-ssh",
                        "gpu_index": 1,
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["python3", "-m", "server.local_gpu", "--run", "--allow-idle", "--gpu", "{gpu}", "--"],
                    },
                },
            )
            fake_gpu = _FakeGPUManager()
            mgr = FleetManager(
                config_path=cfg,
                gpu_manager=fake_gpu,  # type: ignore[arg-type]
                data_dir=root / "data",
                register_colab_hook=False,
            )

            # Default forbid_flags automatically includes --allow-idle on all held nodes
            self.assertIn("--allow-idle", mgr._nodes["local-held"].forbid_flags)
            self.assertIn("--allow-idle", mgr._nodes["ssh-held"].forbid_flags)

            # Reject --allow-idle and --allow-idle=1 in cmd on held nodes (local & SSH)
            for nid in ("local-held", "ssh-held"):
                for bad_flag in ("--allow-idle", "--allow-idle=true"):
                    with self.assertRaises(FleetValidationError) as ctx:
                        mgr.submit_exec(
                            node=nid,
                            needs_gpu=True,
                            cmd=["python3", "-m", "server.local_gpu", "--run", bad_flag, "--", "true"],
                        )
                    self.assertEqual(ctx.exception.status_code, 400)
                    self.assertEqual(ctx.exception.reason, "forbidden_flag")

            # Reject --allow-idle inside gpu_lease_cmd
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="ssh-bad-prefix", needs_gpu=True, cmd=["true"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "forbidden_flag")

            # Reject out-of-pool gpu_index, --gpu, and CUDA_VISIBLE_DEVICES on SSH held node
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="ssh-held", needs_gpu=True, gpu_index=2, cmd=["true"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="ssh-held", needs_gpu=True, cmd=["python3", "train.py", "--gpu", "2"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="ssh-held",
                    needs_gpu=True,
                    env={"CUDA_VISIBLE_DEVICES": "4"},
                    cmd=["true"],
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            # Reject gpu_exec on held node with empty GPU pool
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="held-empty-pool", needs_gpu=True, cmd=["true"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            # Reject out-of-pool gpu_index on local held node
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(node="local-held", needs_gpu=True, gpu_index=1, cmd=["true"])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            # Reject abbreviated --a / --al / --allow-i (and case-insensitive --ALLOW-IDLE)
            for bad_abbrev in ("--a", "--al", "--allow-i", "--ALLOW-IDLE"):
                with self.assertRaises(FleetValidationError) as ctx:
                    mgr.submit_exec(
                        node="local-held",
                        needs_gpu=True,
                        cmd=["python3", "-m", "server.local_gpu", "--run", bad_abbrev, "--", "true"],
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.reason, "forbidden_flag")

            # Reject cpu_build targeting an out-of-pool GPU on a held node
            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-held",
                    pool="cpu_build",
                    cmd=["python3", "x.py", "--gpu", "1"],
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            with self.assertRaises(FleetValidationError) as ctx:
                mgr.submit_exec(
                    node="local-held",
                    pool="cpu_build",
                    env={"CUDA_VISIBLE_DEVICES": "1"},
                    cmd=["python3", "x.py"],
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.reason, "gpu_not_allowed")

            # Reloading held node to empty pool cancels queued explicit job (fail-closed!)
            hold7 = root / "hold7_empty"
            rel7 = root / "rel7_empty"
            py_hold = (
                "import pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1]).write_text('1')\n"
                "rel = pathlib.Path(sys.argv[2])\n"
                "t0 = time.monotonic()\n"
                "while not rel.exists() and time.monotonic() - t0 < 10.0:\n"
                "    time.sleep(0.02)\n"
            )
            j_hold = mgr.submit_exec(
                node="local-held",
                needs_gpu=True,
                gpu_index=7,
                cmd=[sys.executable, "-c", py_hold, str(hold7), str(rel7)],
            )
            deadline = time.monotonic() + 5.0
            while not hold7.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(hold7.exists())

            j_queued = mgr.submit_exec(
                node="local-held",
                needs_gpu=True,
                gpu_index=7,
                cmd=[sys.executable, "-c", "print('MUST-NOT-RUN')"],
            )
            self._write_cfg(
                root / "hosts.json",
                {
                    "local-held": {
                        "enabled": True,
                        "transport": "local",
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            mgr.reload_config(strict=True)
            rel7.write_text("go")
            self.assertEqual(_wait_for_job(mgr, j_hold["job_id"])["status"], "succeeded")
            q_fin = _wait_for_job(mgr, j_queued["job_id"])
            self.assertEqual(q_fin["status"], "cancelled", q_fin)
            self.assertIn("no longer allowed", q_fin["error"])

            # cpu_build job with CUDA_VISIBLE_DEVICES=2 is also cancelled after reload to empty held pool
            self._write_cfg(
                root / "hosts.json",
                {
                    "local-held": {
                        "enabled": True,
                        "transport": "local",
                        "cpu_build_limit": 1,
                        "gpu_index": 2,
                        "gpu_indices": [2, 7],
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            mgr.reload_config(strict=True)
            cpu_hold = root / "cpu_hold"
            cpu_rel = root / "cpu_rel"
            c_hold = mgr.submit_exec(
                node="local-held",
                pool="cpu_build",
                cmd=[sys.executable, "-c", py_hold, str(cpu_hold), str(cpu_rel)],
            )
            deadline = time.monotonic() + 5.0
            while not cpu_hold.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(cpu_hold.exists())
            c_queued = mgr.submit_exec(
                node="local-held",
                pool="cpu_build",
                env={"CUDA_VISIBLE_DEVICES": "2"},
                cmd=[sys.executable, "-c", "print('MUST-NOT-RUN-CPU')"],
            )
            self._write_cfg(
                root / "hosts.json",
                {
                    "local-held": {
                        "enabled": True,
                        "transport": "local",
                        "cpu_build_limit": 1,
                        "gpu_mode": "held",
                        "gpu_lease_cmd": ["placeholder"],
                    }
                },
            )
            mgr.reload_config(strict=True)
            cpu_rel.write_text("go")
            self.assertEqual(_wait_for_job(mgr, c_hold["job_id"])["status"], "succeeded")
            c_fin = _wait_for_job(mgr, c_queued["job_id"])
            self.assertEqual(c_fin["status"], "cancelled", c_fin)
            self.assertIn("no longer allowed", c_fin["error"])

    def test_colab_gpu_guard_refuses_missing_session_and_cpu_downgrade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            colab_cfg = root / "colab-cli"
            colab_cfg.mkdir(parents=True)
            sessions_path = colab_cfg / "sessions.json"
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")
            wt_dir = root / "wt"
            wt_dir.mkdir()

            # Pure guard helper coverage
            ok, reason, _err = evaluate_colab_gpu_session_guard(
                "colab-l4",
                expected_cuda_arch="",
                session_state={"exists": False, "found": False, "error": ""},
            )
            self.assertTrue(ok)
            self.assertEqual(reason, "")

            ok_corrupt, reason_corrupt, _ = evaluate_colab_gpu_session_guard(
                "colab-l4",
                expected_cuda_arch="8.9",
                session_state={"exists": True, "found": False, "error": "Expecting value"},
            )
            self.assertFalse(ok_corrupt)
            self.assertEqual(reason_corrupt, "colab_session_unavailable")

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-l4",
                        "colab_transport": "ssh",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                        "cuda_arch": "8.9",
                        "gpu_index": 0,
                    }
                },
            )
            warm_calls: list[str] = []
            sync_calls: list[str] = []

            def fake_warmer(target: str, **kw: Any) -> bool:
                warm_calls.append(target)
                return True

            def fake_syncer(target: str, local_wt: str, remote_dest: str, **kw: Any) -> dict[str, Any]:
                sync_calls.append(target)
                return {"ok": True, "method": "rsync", "dest": remote_dest}

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_config_dir=colab_cfg,
                colab_lock_dir=root / "gpu_locks",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_checker=lambda tgt, **kw: "alive",
                ssh_master_warmer=fake_warmer,
                ssh_syncer=fake_syncer,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )

            # 1) Missing sessions.json -> refuses auto-create & flags mismatch in /fleet/nodes
            nodes_missing = mgr.get_nodes_state(refresh_ssh=False)["nodes"]
            n_miss = nodes_missing["colab-l4"]
            self.assertEqual(n_miss["colab_session_status"], "missing")
            self.assertIsNone(n_miss["colab_accelerator"])
            self.assertIsNone(n_miss["colab_endpoint"])
            self.assertTrue(n_miss["colab_mismatch"])
            self.assertIn("colab_session_missing_or_no_gpu", n_miss["colab_warning"])
            self.assertEqual(n_miss["ssh_master"], "down")

            fake_ssh = root / "fake_ssh.py"
            fake_ssh.write_text(f"#!{sys.executable}\nimport sys; print('ok'); sys.exit(0)\n", encoding="utf-8")
            fake_ssh.chmod(0o755)
            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)):
                sub_miss = mgr.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin_miss = _wait_for_job(mgr, sub_miss["job_id"], timeout_sec=3.0)
                self.assertEqual(fin_miss["status"], "failed", fin_miss)
                self.assertEqual(fin_miss["exit_code"], 127)
                self.assertIn("colab_session_missing_or_no_gpu", fin_miss["error"])
                sync_miss = mgr.sync_worktree(worktree=str(wt_dir), nodes=["colab-l4"])["results"]["colab-l4"]
                self.assertFalse(sync_miss["ok"])
                self.assertEqual(sync_miss["reason"], "colab_session_missing_or_no_gpu")
            self.assertEqual(warm_calls, [])
            self.assertEqual(sync_calls, [])

            # 2) Corrupted sessions.json -> fails closed with colab_session_unavailable
            sessions_path.write_text("{not-json", encoding="utf-8")
            nodes_bad = mgr.get_nodes_state(refresh_ssh=False)["nodes"]["colab-l4"]
            self.assertEqual(nodes_bad["colab_session_status"], "error")
            self.assertTrue(nodes_bad["colab_mismatch"])
            self.assertIn("colab_session_unavailable", nodes_bad["colab_warning"])

            # 3) accelerator=NONE on cuda_arch=8.9 node -> refuses warm/Popen/sync & clears stale alive cache
            mgr._ssh_status_cache["root@colab-l4"] = (time.monotonic(), "alive")
            sessions_path.write_text(
                json.dumps(
                    {
                        "colab-l4": {
                            "name": "colab-l4",
                            "accelerator": "NONE",
                            "variant": "DEFAULT",
                            "endpoint": "m-s-use4a0-3smjwr7yd95ux",
                            "status": "active",
                        }
                    }
                ),
                encoding="utf-8",
            )
            closed_on_mismatch = threading.Event()
            mismatch_closed_targets: list[str] = []

            def _mock_close_mismatch(*a: Any, **kw: Any) -> bool:
                mismatch_closed_targets.append(str(kw.get("ssh_target") or (a[0] if a else "")))
                closed_on_mismatch.set()
                return True

            with mock.patch("server.fleet.close_ssh_master", side_effect=_mock_close_mismatch):
                nodes_cpu = mgr.get_nodes_state(refresh_ssh=False)["nodes"]["colab-l4"]
                self.assertTrue(closed_on_mismatch.wait(timeout=2.0), "stale alive master must be closed on mismatch")
                self.assertEqual(mismatch_closed_targets, ["root@colab-l4"])
            self.assertEqual(nodes_cpu["colab_accelerator"], "NONE")
            self.assertIsNone(nodes_cpu["colab_accelerator_sm"])
            self.assertEqual(nodes_cpu["colab_endpoint"], "m-s-use4a0-3smjwr7yd95ux")
            self.assertEqual(nodes_cpu["colab_session_status"], "cpu_downgraded")
            self.assertTrue(nodes_cpu["colab_mismatch"])
            self.assertIn("colab_session_downgraded_to_cpu", nodes_cpu["colab_warning"])
            self.assertEqual(nodes_cpu["ssh_master"], "down")

            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)):
                sub_cpu = mgr.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin_cpu = _wait_for_job(mgr, sub_cpu["job_id"], timeout_sec=3.0)
                self.assertEqual(fin_cpu["status"], "failed", fin_cpu)
                self.assertEqual(fin_cpu["exit_code"], 127)
                self.assertIn("colab_session_downgraded_to_cpu", fin_cpu["error"])
                sync_cpu = mgr.sync_worktree(worktree=str(wt_dir), nodes=["colab-l4"])["results"]["colab-l4"]
                self.assertFalse(sync_cpu["ok"])
                self.assertEqual(sync_cpu["reason"], "colab_session_downgraded_to_cpu")
            self.assertEqual(warm_calls, [])
            self.assertEqual(sync_calls, [])

            # 4) Valid L4 session -> works cleanly end-to-end and surfaces L4/sm89 metadata
            sessions_path.write_text(
                json.dumps(
                    {
                        "colab-l4": {
                            "name": "colab-l4",
                            "accelerator": "L4",
                            "variant": "GPU",
                            "endpoint": "gpu-l4-s-ut-ass1a1-lnbitvygfhcy",
                            "status": "active",
                        }
                    }
                ),
                encoding="utf-8",
            )
            nodes_ok = mgr.get_nodes_state(refresh_ssh=False)["nodes"]["colab-l4"]
            self.assertEqual(nodes_ok["colab_accelerator"], "L4")
            self.assertEqual(nodes_ok["colab_accelerator_sm"], "sm89")
            self.assertEqual(nodes_ok["colab_endpoint"], "gpu-l4-s-ut-ass1a1-lnbitvygfhcy")
            self.assertEqual(nodes_ok["colab_session_status"], "active")
            self.assertFalse(nodes_ok["colab_mismatch"])
            self.assertIsNone(nodes_ok["colab_warning"])

            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)):
                sub_ok = mgr.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin_ok = _wait_for_job(mgr, sub_ok["job_id"], timeout_sec=3.0)
                self.assertEqual(fin_ok["status"], "succeeded", fin_ok)
                sync_ok = mgr.sync_worktree(worktree=str(wt_dir), nodes=["colab-l4"])["results"]["colab-l4"]
                self.assertTrue(sync_ok["ok"], sync_ok)
            self.assertEqual(warm_calls, ["root@colab-l4"])
            self.assertEqual(sync_calls, ["root@colab-l4"])

            # Verify raw state helper exposes NONE verbatim while live sessions label remains CPU
            sessions_path.write_text(
                json.dumps({"colab-l4": {"name": "colab-l4", "accelerator": "NONE", "endpoint": "m-s-cpu"}}),
                encoding="utf-8",
            )
            raw_state = read_colab_session_raw_state("colab-l4", config_dir=colab_cfg)
            self.assertTrue(raw_state["found"])
            self.assertEqual(raw_state["raw_accelerator"], "NONE")
            self.assertEqual(raw_state["accelerator_label"], "CPU")
            self.assertEqual(raw_state["endpoint"], "m-s-cpu")

    def test_colab_gpu_guard_post_connect_and_telemetry_endpoint_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            colab_cfg = root / "colab-cli"
            colab_cfg.mkdir(parents=True)
            sessions_path = colab_cfg / "sessions.json"
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")
            wt_dir = root / "wt"
            wt_dir.mkdir()

            def write_session(accel: str, endpoint: str) -> None:
                sessions_path.write_text(
                    json.dumps(
                        {
                            "colab-l4": {
                                "name": "colab-l4",
                                "accelerator": accel,
                                "endpoint": endpoint,
                                "status": "active",
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            cfg = self._write_cfg(
                root / "hosts.json",
                {
                    "colab-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-l4",
                        "colab_transport": "ssh",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                        "cuda_arch": "8.9",
                    }
                },
            )
            closed_targets: list[str] = []
            downgrade_on_warm = {"enabled": True}

            def fake_warmer(target: str, **kw: Any) -> bool:
                if downgrade_on_warm["enabled"]:
                    write_session("NONE", "m-s-cpu-downgraded")
                return True

            mgr = FleetManager(
                config_path=cfg,
                data_dir=root / "data",
                colab_config_dir=colab_cfg,
                colab_lock_dir=root / "gpu_locks",
                ssh_control_dir=root / "ssh-ctrl",
                ssh_master_checker=lambda tgt, **kw: "alive",
                ssh_master_warmer=fake_warmer,
                ssh_syncer=lambda *a, **kw: {"ok": True, "method": "rsync"},
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )

            # 1) Silent CPU downgrade during warm_ssh_master -> closes master immediately & fails closed
            write_session("L4", "gpu-l4-original")
            fake_ssh_calls = root / "ssh_calls.txt"
            fake_ssh = root / "fake_ssh_post.py"
            fake_ssh.write_text(
                f"#!{sys.executable}\n"
                "import json, pathlib, sys\n"
                "if '-O' in sys.argv:\n"
                "    sys.exit(1)\n"
                f"cf = pathlib.Path({str(fake_ssh_calls)!r})\n"
                "n = len(cf.read_text().splitlines()) + 1 if cf.exists() else 1\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + f'{n}\\n')\n"
                f"pathlib.Path({str(sessions_path)!r}).write_text(json.dumps({{'colab-l4': {{'name': 'colab-l4', 'accelerator': 'NONE', 'endpoint': 'm-s-post-exec-cpu', 'status': 'active'}}}}))\n"
                "sys.exit(255)\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)

            with (
                mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)),
                mock.patch(
                    "server.fleet.close_ssh_master",
                    side_effect=lambda tgt, **kw: (closed_targets.append(tgt) or True),
                ),
            ):
                sub = mgr.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin = _wait_for_job(mgr, sub["job_id"], timeout_sec=3.0)
                self.assertEqual(fin["status"], "failed", fin)
                self.assertEqual(fin["exit_code"], 127)
                self.assertIn("colab_session_downgraded_to_cpu", fin["error"])
                self.assertIn("gpu-l4-original -> m-s-cpu-downgraded", fin["error"])
                self.assertIn("L4 -> NONE", fin["error"])
                self.assertEqual(closed_targets, ["root@colab-l4"])
                self.assertFalse(fake_ssh_calls.exists(), "SSH command must not run after post-connect downgrade")
                self.assertEqual(mgr._ssh_status_cache["root@colab-l4"][1], "down")

            # 2) Silent CPU downgrade during SSH subprocess (rc=255) -> closes master, NO retry, fails closed
            closed_targets.clear()
            downgrade_on_warm["enabled"] = False
            write_session("L4", "gpu-l4-before-exec")
            mgr._ssh_status_cache.clear()
            with (
                mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh)),
                mock.patch(
                    "server.fleet.close_ssh_master",
                    side_effect=lambda tgt, **kw: (closed_targets.append(tgt) or True),
                ),
            ):
                sub2 = mgr.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin2 = _wait_for_job(mgr, sub2["job_id"], timeout_sec=3.0)
                self.assertEqual(fin2["status"], "failed", fin2)
                self.assertEqual(fin2["exit_code"], 127)
                self.assertIn("colab_session_downgraded_to_cpu", fin2["error"])
                self.assertIn("gpu-l4-before-exec -> m-s-post-exec-cpu", fin2["error"])
                self.assertEqual(closed_targets, ["root@colab-l4"])
                self.assertEqual(len(fake_ssh_calls.read_text().splitlines()), 1, "must not retry after CPU downgrade")

            # 3) Silent CPU downgrade during sync_worktree -> closes master and returns ok=False
            closed_targets.clear()
            write_session("L4", "gpu-l4-before-sync")
            mgr._ssh_status_cache.clear()

            def downgrading_syncer(*a: Any, **kw: Any) -> dict[str, Any]:
                write_session("NONE", "m-s-during-sync")
                return {"ok": True, "method": "rsync"}

            mgr._ssh_syncer = downgrading_syncer
            with mock.patch(
                "server.fleet.close_ssh_master",
                side_effect=lambda tgt, **kw: (closed_targets.append(tgt) or True),
            ):
                sync_res = mgr.sync_worktree(worktree=str(wt_dir), nodes=["colab-l4"])["results"]["colab-l4"]
                self.assertFalse(sync_res["ok"])
                self.assertEqual(sync_res["reason"], "colab_session_downgraded_to_cpu")
                self.assertEqual(closed_targets, ["root@colab-l4"])

            # 4) Observed GPU downgrade even when cuda_arch is omitted, cleared on stop hook
            cfg_no_arch = self._write_cfg(
                root / "hosts_no_arch.json",
                {
                    "colab-obs": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-obs",
                        "colab_transport": "ssh",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                    }
                },
            )
            obs_sessions = root / "obs-colab"
            obs_sessions.mkdir()
            (obs_sessions / "sessions.json").write_text(
                json.dumps({"colab-obs": {"name": "colab-obs", "accelerator": "L4", "endpoint": "gpu-l4-obs"}}),
                encoding="utf-8",
            )
            mgr_obs = FleetManager(
                config_path=cfg_no_arch,
                data_dir=root / "data_obs",
                colab_config_dir=obs_sessions,
                colab_lock_dir=root / "gpu_locks_obs",
                ssh_control_dir=root / "ssh-ctrl-obs",
                ssh_master_checker=lambda tgt, **kw: "alive",
                ssh_master_warmer=lambda *a, **kw: True,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            self.assertFalse(mgr_obs.get_nodes_state(refresh_ssh=False)["nodes"]["colab-obs"]["colab_mismatch"])
            (obs_sessions / "sessions.json").write_text(
                json.dumps({"colab-obs": {"name": "colab-obs", "accelerator": "NONE", "endpoint": "m-s-obs-cpu"}}),
                encoding="utf-8",
            )
            obs_node = mgr_obs.get_nodes_state(refresh_ssh=False)["nodes"]["colab-obs"]
            self.assertTrue(obs_node["colab_mismatch"])
            self.assertEqual(obs_node["colab_session_status"], "cpu_downgraded")
            mgr_obs.cancel_jobs_for_colab_session("colab-obs")
            self.assertFalse(mgr_obs.get_nodes_state(refresh_ssh=False)["nodes"]["colab-obs"]["colab_mismatch"])

            # 5) Telemetry cache invalidates stale GPU usage when endpoint changes
            #    (including when cached endpoint is empty and current endpoint is non-empty)
            clear_colab_telemetry()
            try:
                record_colab_telemetry(
                    "colab-l4",
                    {
                        "gpu_memory_used_mib": 14000,
                        "gpu_memory_total_mib": 23034,
                        "gpu_utilization": 92,
                        "active_processes": 1,
                        "active_process_summary": "python train.py",
                    },
                    endpoint="gpu-l4-old",
                )
                self.assertIsNotNone(get_cached_colab_telemetry("colab-l4", endpoint="gpu-l4-old"))
                self.assertIsNone(get_cached_colab_telemetry("colab-l4", endpoint="m-s-new-cpu"))
                # Empty cached endpoint must also invalidate once a non-empty endpoint appears
                record_colab_telemetry("colab-l4", {"gpu_memory_used_mib": 9000, "gpu_utilization": 50}, endpoint="")
                self.assertIsNone(get_cached_colab_telemetry("colab-l4", endpoint="m-s-new-cpu"))

                write_session("NONE", "m-s-new-cpu")
                record_colab_telemetry(
                    "colab-l4",
                    {"gpu_memory_used_mib": 14000, "gpu_utilization": 92, "active_processes": 1},
                    endpoint="gpu-l4-old",
                )
                fake_cli_opts = {
                    "available": True,
                    "colab_bin": "/usr/local/bin/colab",
                    "gpus": ["T4", "L4", "A100"],
                    "tpus": [],
                    "supports_high_mem": True,
                    "supports_session": True,
                    "supports_gpu_flag": True,
                    "error": "",
                }
                with mock.patch("server.colab_info.get_colab_cli_options", return_value=fake_cli_opts):
                    live = get_live_colab_sessions(
                        config_dir=colab_cfg,
                        lock_dir=root / "gpu_locks",
                        backends_config=root / "no_backends.json",
                        use_live_probes=True,
                    )
                self.assertEqual(len(live["active_sessions"]), 1)
                sess = live["active_sessions"][0]
                self.assertEqual(sess["accelerator"], "CPU")
                self.assertEqual(sess["raw_accelerator"], "NONE")
                self.assertEqual(sess["endpoint"], "m-s-new-cpu")
                self.assertIsNone(sess.get("gpu_memory_used_mib"))
                self.assertIsNone(sess.get("gpu_utilization"))
            finally:
                clear_colab_telemetry()

    def test_colab_exec_keepalive_probe_and_warm_retry_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            colab_cfg = root / "colab-cli"
            colab_cfg.mkdir(parents=True)
            sessions_path = colab_cfg / "sessions.json"
            wt_dir = root / "wt"
            wt_dir.mkdir()
            (wt_dir / "a.txt").write_text("hello", encoding="utf-8")

            # 1) warm_ssh_master respects pre_retry_check and does not retry on rc=255
            warm_attempts = root / "warm_attempts.txt"
            fake_ssh_255 = root / "fake_ssh_255.py"
            fake_ssh_255.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"cf = pathlib.Path({str(warm_attempts)!r})\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + '1\\n')\n"
                "sys.exit(255)\n",
                encoding="utf-8",
            )
            fake_ssh_255.chmod(0o755)
            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_255)):
                ok = warm_ssh_master(
                    "root@colab-l4",
                    control_dir=root / "ctrl",
                    timeout_sec=5.0,
                    pre_retry_check=lambda: False,
                )
            self.assertFalse(ok)
            self.assertEqual(len(warm_attempts.read_text().splitlines()), 1)

            # 2) _exec_colab_ssh fails closed when warm_ssh_master returns False on GPU node
            ed_priv = root / "id_ed25519_colab"
            ed_pub = root / "id_ed25519_colab.pub"
            ed_priv.write_text("ED\n", encoding="utf-8")
            ed_pub.write_text("ssh-ed25519 AAAACOLAB test@host\n", encoding="utf-8")
            sessions_path.write_text(
                json.dumps({"colab-l4": {"name": "colab-l4", "accelerator": "L4", "endpoint": "gpu-l4-1"}}),
                encoding="utf-8",
            )
            cfg_ssh = self._write_cfg(
                root / "hosts_ssh.json",
                {
                    "colab-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-l4",
                        "colab_transport": "ssh",
                        "ssh_identity": str(ed_priv),
                        "worktree_root": "/content/wt",
                        "cuda_arch": "8.9",
                    }
                },
            )
            mgr_warm_fail = FleetManager(
                config_path=cfg_ssh,
                data_dir=root / "data_wf",
                colab_config_dir=colab_cfg,
                colab_lock_dir=root / "gpu_locks_wf",
                ssh_control_dir=root / "ctrl_wf",
                ssh_master_checker=lambda tgt, **kw: "down",
                ssh_master_warmer=lambda *a, **kw: False,
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            wf_calls = root / "wf_ssh_calls.txt"
            fake_ssh_wf = root / "fake_ssh_wf.py"
            fake_ssh_wf.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"pathlib.Path({str(wf_calls)!r}).write_text('called')\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_ssh_wf.chmod(0o755)
            with mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_wf)):
                sub_wf = mgr_warm_fail.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin_wf = _wait_for_job(mgr_warm_fail, sub_wf["job_id"], timeout_sec=3.0)
                self.assertEqual(fin_wf["status"], "failed", fin_wf)
                self.assertEqual(fin_wf["exit_code"], 127)
                self.assertIn("colab_ssh_warm_failed", fin_wf["error"])
                self.assertFalse(wf_calls.exists())

            # 3) Post-exec downgrade with remote_pgid reaps BEFORE closing ControlMaster
            event_order: list[str] = []
            fake_ssh_pgid = root / "fake_ssh_pgid.py"
            fake_ssh_pgid.write_text(
                f"#!{sys.executable}\n"
                "import json, pathlib, sys\n"
                "print('__RP_PGID__=42424', flush=True)\n"
                f"pathlib.Path({str(sessions_path)!r}).write_text(json.dumps({{'colab-l4': {{'name': 'colab-l4', 'accelerator': 'NONE', 'endpoint': 'm-s-down'}}}}))\n"
                "sys.exit(255)\n",
                encoding="utf-8",
            )
            fake_ssh_pgid.chmod(0o755)
            mgr_reap = FleetManager(
                config_path=cfg_ssh,
                data_dir=root / "data_rp",
                colab_config_dir=colab_cfg,
                colab_lock_dir=root / "gpu_locks_rp",
                ssh_control_dir=root / "ctrl_rp",
                ssh_master_checker=lambda tgt, **kw: "alive",
                ssh_master_warmer=lambda *a, **kw: True,
                remote_reaper=lambda *a, **kw: (event_order.append("reap") or {"ok": True, "reaped": True}),
                colab_bin_resolver=lambda: "/usr/local/bin/colab",
                register_colab_hook=False,
            )
            sessions_path.write_text(
                json.dumps({"colab-l4": {"name": "colab-l4", "accelerator": "L4", "endpoint": "gpu-l4-rp"}}),
                encoding="utf-8",
            )
            with (
                mock.patch("server.fleet_ssh.resolve_ssh_bin", return_value=str(fake_ssh_pgid)),
                mock.patch(
                    "server.fleet.close_ssh_master",
                    side_effect=lambda *a, **kw: (event_order.append("close") or True),
                ),
            ):
                sub_rp = mgr_reap.submit_exec(node="colab-l4", pool="cpu_build", cmd=["echo", "hi"])
                fin_rp = _wait_for_job(mgr_reap, sub_rp["job_id"], timeout_sec=3.0)
                self.assertEqual(fin_rp["status"], "failed", fin_rp)
                self.assertEqual(fin_rp["exit_code"], 127)
                self.assertIn("colab_session_downgraded_to_cpu", fin_rp["error"])
                self.assertEqual(event_order, ["reap", "close"])

            # 4) colab_exec transport (_exec_colab & _sync_colab_node) refuses missing / NONE sessions
            exec_calls = root / "colab_exec_calls.txt"
            fake_colab_exec = root / "fake_colab_exec.py"
            fake_colab_exec.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, sys\n"
                f"cf = pathlib.Path({str(exec_calls)!r})\n"
                "cf.write_text((cf.read_text() if cf.exists() else '') + ' '.join(sys.argv[1:]) + '\\n')\n"
                "print('HTTP 404 Not Found: /api/kernels', file=sys.stderr)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake_colab_exec.chmod(0o755)
            cfg_exec = self._write_cfg(
                root / "hosts_exec.json",
                {
                    "colab-exec-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-exec-l4",
                        "colab_transport": "exec",
                        "worktree_root": "/content/wt",
                        "cuda_arch": "8.9",
                    }
                },
            )
            mgr_exec = FleetManager(
                config_path=cfg_exec,
                data_dir=root / "data_ex",
                colab_config_dir=colab_cfg,
                colab_lock_dir=root / "gpu_locks_ex",
                ssh_control_dir=root / "ctrl_ex",
                colab_bin_resolver=lambda: str(fake_colab_exec),
                register_colab_hook=False,
            )
            sessions_path.write_text(
                json.dumps({"colab-exec-l4": {"name": "colab-exec-l4", "accelerator": "NONE", "endpoint": "m-s-ex-cpu"}}),
                encoding="utf-8",
            )
            sub_ex = mgr_exec.submit_exec(node="colab-exec-l4", pool="cpu_build", cmd=["echo", "hi"])
            fin_ex = _wait_for_job(mgr_exec, sub_ex["job_id"], timeout_sec=3.0)
            self.assertEqual(fin_ex["status"], "failed", fin_ex)
            self.assertEqual(fin_ex["exit_code"], 127)
            self.assertIn("colab_session_downgraded_to_cpu", fin_ex["error"])
            sync_ex = mgr_exec.sync_worktree(worktree=str(wt_dir), nodes=["colab-exec-l4"])["results"]["colab-exec-l4"]
            self.assertFalse(sync_ex["ok"])
            self.assertEqual(sync_ex["reason"], "colab_session_downgraded_to_cpu")
            self.assertFalse(exec_calls.exists(), "colab exec must not run on CPU-downgraded GPU node")

            # 5) Keepalive & telemetry probe mark 404 expired, clear telemetry, and reset on endpoint change
            clear_colab_telemetry()
            try:
                ka = ColabKeepaliveManager(
                    config_dir=colab_cfg,
                    lock_dir=root / "gpu_locks_ka",
                    backends_config=root / "no_backends.json",
                )
                sessions_path.write_text(
                    json.dumps({"colab-exec-l4": {"name": "colab-exec-l4", "accelerator": "L4", "endpoint": "gpu-l4-ka"}}),
                    encoding="utf-8",
                )
                record_colab_telemetry(
                    "colab-exec-l4",
                    {"gpu_memory_used_mib": 8000, "gpu_utilization": 50},
                    endpoint="gpu-l4-ka",
                )
                with (
                    mock.patch("server.colab_info.resolve_colab_bin", return_value=str(fake_colab_exec)),
                    mock.patch("server.colab_info.resolve_colab_ssh_identity", return_value=None),
                ):
                    st_404 = ka.tick_once()
                    self.assertEqual(st_404["sessions"]["colab-exec-l4"]["last_status"], "expired")
                    self.assertIn("404", st_404["sessions"]["colab-exec-l4"]["last_error"])
                    self.assertIsNone(get_cached_colab_telemetry("colab-exec-l4"))

                    # Endpoint change resets prior keepalive status and logs transition on next tick
                    sessions_path.write_text(
                        json.dumps({"colab-exec-l4": {"name": "colab-exec-l4", "accelerator": "NONE", "endpoint": "m-s-ka-cpu"}}),
                        encoding="utf-8",
                    )
                    st_reset = ka.tick_once()
                    self.assertTrue(any("检测到实例变更" in ln for ln in st_reset.get("logs") or []))
                    self.assertEqual(st_reset["sessions"]["colab-exec-l4"]["endpoint"], "m-s-ka-cpu")
                    self.assertEqual(st_reset["sessions"]["colab-exec-l4"]["raw_accelerator"], "NONE")
                    probe_res = probe_colab_sessions_telemetry(
                        "colab-exec-l4",
                        config_dir=colab_cfg,
                        lock_dir=root / "gpu_locks_ka",
                        backends_config=root / "no_backends.json",
                    )
                    self.assertFalse(probe_res["ok"])
                    self.assertIn("404", probe_res["errors"]["colab-exec-l4"])
                    # Missing session is skipped cleanly without calling colab exec
                    prev_count = len(exec_calls.read_text().splitlines()) if exec_calls.exists() else 0
                    res_miss = probe_colab_sessions_telemetry(
                        "nonexistent-sess",
                        config_dir=colab_cfg,
                        lock_dir=root / "gpu_locks_ka",
                        backends_config=root / "no_backends.json",
                    )
                    self.assertFalse(res_miss["ok"])
                    cur_count = len(exec_calls.read_text().splitlines()) if exec_calls.exists() else 0
                    self.assertEqual(cur_count, prev_count)
            finally:
                clear_colab_telemetry()

            # 6) Built UI bundle contains expired/mismatch labels
            dist_html = Path(__file__).resolve().parent.parent / "dist" / "sidecar.html"
            bundle_txt = dist_html.read_text(encoding="utf-8")
            self.assertIn("已过期 (404)", bundle_txt)
            self.assertIn("GPU 不匹配 / CPU 降级", bundle_txt)
            self.assertIn("(已过期)", bundle_txt)

    def test_remote_ssh_gpu_probe_filters_dead_pids_missing_and_malformed_json(self) -> None:
        import subprocess
        from server.fleet_ssh import _REMOTE_HOLDERS_PROBE_PY, probe_remote_ssh_gpu_holders

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.json"
            res_missing = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", _REMOTE_HOLDERS_PROBE_PY, str(missing)],
                    text=True,
                )
            )
            self.assertTrue(res_missing["ok"])
            self.assertFalse(res_missing["exists"])
            self.assertEqual(res_missing["holders"], {})
            self.assertEqual(res_missing["leases"], {})

            bad_json = root / "bad.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            res_bad = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", _REMOTE_HOLDERS_PROBE_PY, str(bad_json)],
                    text=True,
                )
            )
            self.assertFalse(res_bad["ok"])
            self.assertIn("malformed", res_bad["error"])

            non_obj = root / "non_obj.json"
            non_obj.write_text("[]", encoding="utf-8")
            res_non_obj = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", _REMOTE_HOLDERS_PROBE_PY, str(non_obj)],
                    text=True,
                )
            )
            self.assertFalse(res_non_obj["ok"])

            # Spawn a dead PID, an unrelated live PID, and a mock hold-worker PID.
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_pid = dead_proc.pid
            dead_proc.wait(timeout=5)
            live_pid = os.getpid()
            hold_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", "server.local_gpu", "--hold-worker"]
            )
            non_hold_lg_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", "server.local_gpu", "--run"]
            )
            try:
                holders_file = root / "local_gpu_holders.json"
                now_ts = time.time()
                holders_file.write_text(
                    json.dumps(
                        {
                            "holders": {
                                "0": {"gpu_index": 0, "pid": hold_proc.pid, "mib": 49152, "started_at": "2026-12-26T08:00:00Z"},
                                "1": {"gpu_index": 1, "pid": dead_pid, "mib": 2048, "started_at": "2026-12-26T07:00:00Z"},
                                "2": {"gpu_index": 2, "pid": live_pid, "mib": 4096, "started_at": "2026-12-26T07:30:00Z"},
                            },
                            "leases": {
                                "live-lease": {
                                    "lease_id": "live-lease",
                                    "gpu_index": 2,
                                    "owner_pid": live_pid,
                                    "label": "rc12 eval",
                                    "acquired_at": "2026-12-26T08:05:00Z",
                                },
                                "dead-lease": {
                                    "lease_id": "dead-lease",
                                    "gpu_index": 3,
                                    "owner_pid": dead_pid,
                                    "label": "stale job",
                                },
                                "sentinel-lease": {
                                    "lease_id": "sentinel-lease",
                                    "gpu_index": 4,
                                    "owner_pid": None,
                                    "handoff_sentinel_pid": hold_proc.pid,
                                    "label": "handoff job",
                                },
                                "non-hold-sentinel": {
                                    "lease_id": "non-hold-sentinel",
                                    "gpu_index": 5,
                                    "owner_pid": None,
                                    "handoff_sentinel_pid": non_hold_lg_proc.pid,
                                    "label": "reused non-holdworker pid",
                                },
                                "http-lease": {
                                    "lease_id": "http-lease",
                                    "gpu_index": 7,
                                    "owner_pid": None,
                                    "label": "manual http lease",
                                },
                            },
                            "pending_reholds": {
                                "5": {
                                    "gpu_index": 5,
                                    "owner_pid": dead_pid,
                                    "label": "rehold-dead-owner-valid",
                                    "deadline_epoch": now_ts + 60.0,
                                },
                                "6": {
                                    "gpu_index": 6,
                                    "owner_pid": live_pid,
                                    "label": "rehold-expired",
                                    "deadline_epoch": now_ts - 10.0,
                                },
                                "7": {
                                    "gpu_index": 7,
                                    "owner_pid": live_pid,
                                    "label": "rehold-missing-deadline",
                                },
                                "8": {
                                    "gpu_index": 8,
                                    "owner_pid": live_pid,
                                    "label": "rehold-bad-deadline",
                                    "deadline_epoch": "not-a-float",
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                res_live = json.loads(
                    subprocess.check_output(
                        [sys.executable, "-c", _REMOTE_HOLDERS_PROBE_PY, str(holders_file)],
                        text=True,
                    )
                )
                self.assertTrue(res_live["ok"])
                self.assertTrue(res_live["exists"])
                # Only hold_proc (with server.local_gpu --hold-worker) survives; unrelated live_pid is rejected.
                self.assertEqual(sorted(res_live["holders"].keys()), ["0"])
                self.assertEqual(res_live["holders"]["0"]["mib"], 49152)
                # Non-hold-worker local_gpu --run sentinel must be rejected.
                self.assertEqual(sorted(res_live["leases"].keys()), ["http-lease", "live-lease", "sentinel-lease"])
                self.assertEqual(res_live["leases"]["live-lease"]["label"], "rc12 eval")
                self.assertIsNotNone(res_live["leases"]["live-lease"]["owner_pgid"])
                self.assertFalse(res_live["leases"]["http-lease"]["pid_verified"])
                # Only valid future deadline survives; expired, missing, and invalid deadlines are dropped.
                self.assertEqual(sorted(res_live["pending_reholds"].keys()), ["5"])
                self.assertEqual(res_live["pending_reholds"]["5"]["label"], "rehold-dead-owner-valid")

                # Unreadable /proc/<pid>/cmdline must fail closed (return False).
                ns: dict[str, Any] = {}
                cmdline_fn_src = _REMOTE_HOLDERS_PROBE_PY.split("def _int_opt", 1)[0]
                def _raise_oserror(path: str, *a: Any, **kw: Any) -> Any:
                    raise PermissionError("hidepid")
                ns["open"] = _raise_oserror
                exec(cmdline_fn_src, ns)
                self.assertFalse(ns["_cmdline_matches"](os.getpid(), require_hold_worker=True))
            finally:
                hold_proc.terminate()
                hold_proc.wait(timeout=5)
                non_hold_lg_proc.terminate()
                non_hold_lg_proc.wait(timeout=5)

            # Error handling in probe_remote_ssh_gpu_holders wrapper
            with mock.patch("server.fleet_ssh.subprocess.run", side_effect=subprocess.TimeoutExpired("ssh", 5)):
                t_res = probe_remote_ssh_gpu_holders("a800-8", control_dir=root / "ctrl")
            self.assertFalse(t_res["ok"])
            self.assertIn("timed out", t_res["error"])

            bad_cp = subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="Connection refused\n")
            with mock.patch("server.fleet_ssh.subprocess.run", return_value=bad_cp):
                e_res = probe_remote_ssh_gpu_holders("a800-8", control_dir=root / "ctrl")
            self.assertFalse(e_res["ok"])
            self.assertIn("Connection refused", e_res["error"])

            garbled_cp = subprocess.CompletedProcess(["ssh"], 0, stdout="not-json", stderr="")
            with mock.patch("server.fleet_ssh.subprocess.run", return_value=garbled_cp):
                g_res = probe_remote_ssh_gpu_holders("a800-8", control_dir=root / "ctrl")
            self.assertFalse(g_res["ok"])
            self.assertIn("malformed probe output", g_res["error"])

            bad_ts_cp = subprocess.CompletedProcess(
                ["ssh"],
                0,
                stdout=json.dumps({"ok": True, "exists": True, "probed_at": "bad-ts", "holders": {}, "leases": {}, "pending_reholds": {}}),
                stderr="",
            )
            with mock.patch("server.fleet_ssh.subprocess.run", return_value=bad_ts_cp):
                bt_res = probe_remote_ssh_gpu_holders("a800-8", control_dir=root / "ctrl")
            self.assertTrue(bt_res["ok"])
            self.assertIsInstance(bt_res["probed_at"], float)

    def test_remote_ssh_gpu_async_probe_attribution_dedup_and_colab_isolation(self) -> None:
        from server.fleet import _FleetJobRecord

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = self._write_cfg(
                root / "hosts.json",
                {
                    "a800": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "a800-8",
                        "gpu_index": 0,
                        "cuda_arch": "8.0",
                    },
                    "a800-g1": {
                        "enabled": True,
                        "transport": "ssh",
                        "ssh_target": "a800-8",
                        "gpu_indices": [1, 2],
                        "cuda_arch": "8.0",
                    },
                    "ssh-disabled": {
                        "enabled": False,
                        "transport": "ssh",
                        "ssh_target": "disabled-host",
                        "gpu_index": 0,
                    },
                    "colab-l4": {
                        "enabled": True,
                        "transport": "colab",
                        "colab_session": "colab-l4",
                        "colab_transport": "ssh",
                        "cuda_arch": "8.9",
                    },
                },
            )
            probe_calls: list[str] = []
            probe_started = threading.Event()
            release_probe = threading.Event()
            change_events = threading.Event()
            probe_result: dict[str, Any] = {
                "ok": True,
                "exists": True,
                "probed_at": time.time(),
                "holders": {
                    "0": {
                        "gpu_index": 0,
                        "pid": 2355924,
                        "mib": 49152,
                        "started_at": "2026-12-26T08:15:53Z",
                    }
                },
                "leases": {
                    "ext-g1": {
                        "lease_id": "ext-g1",
                        "gpu_index": 1,
                        "owner_pid": 99911,
                        "label": "direct a800 eval",
                        "acquired_at": "2026-12-26T08:16:00Z",
                        "workload_class": "benchmark",
                        "was_held": True,
                        "rehold_on_release": True,
                    },
                    "ext-g7": {
                        "lease_id": "ext-g7",
                        "gpu_index": 7,
                        "owner_pid": 88888,
                        "label": "other user gpu",
                        "acquired_at": "2026-12-26T08:10:00Z",
                    },
                },
                "pending_reholds": {},
                "error": "",
            }

            def _fake_prober(target: str, **kw: Any) -> dict[str, Any]:
                probe_calls.append(target)
                probe_started.set()
                release_probe.wait(timeout=2.0)
                return dict(probe_result)

            mgr = FleetManager(
                config_path=cfg_path,
                data_dir=root / "data",
                colab_config_dir=root / "colab_cfg",
                colab_lock_dir=root / "gpu_locks",
                ssh_control_dir=root / "ctrl",
                ssh_master_checker=lambda tgt, **kw: "down",
                remote_gpu_prober=_fake_prober,
                remote_gpu_ttl_sec=60.0,
                on_change=change_events.set,
                register_colab_hook=False,
            )

            # First call with refresh_ssh=True must be strictly non-blocking and return unknown immediately.
            t0 = time.monotonic()
            snap0 = mgr.get_nodes_state(refresh_ssh=True)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)
            self.assertTrue(probe_started.wait(timeout=1.0))
            self.assertEqual(snap0["nodes"]["a800"]["remote_gpu_state"], "unknown")
            self.assertEqual(snap0["nodes"]["colab-l4"]["remote_gpu_state"], "n/a")
            release_probe.set()
            self.assertTrue(change_events.wait(timeout=2.0))

            # Second call within TTL uses cache without re-probing and attributes by gpu_index.
            snap1 = mgr.get_nodes_state(refresh_ssh=True)
            self.assertEqual(probe_calls, ["a800-8"])
            self.assertNotIn("disabled-host", probe_calls)

            n0 = snap1["nodes"]["a800"]
            self.assertEqual(n0["remote_gpu_state"], "held")
            self.assertEqual(n0["pools"]["gpu_exec"]["running"], 0)
            self.assertEqual(n0["external_gpu_holder_count"], 1)
            self.assertEqual(n0["external_gpu_lease_count"], 0)
            self.assertEqual(n0["external_gpu_occupied_count"], 1)
            self.assertEqual(n0["external_gpu_holders"][0]["mib"], 49152)

            n1 = snap1["nodes"]["a800-g1"]
            self.assertEqual(n1["remote_gpu_state"], "leased")
            self.assertEqual(n1["pools"]["gpu_exec"]["running"], 0)
            self.assertEqual(n1["external_gpu_lease_count"], 1)
            self.assertEqual(n1["external_gpu_leases"][0]["label"], "direct a800 eval")
            self.assertEqual(n1["external_gpu_leases"][0]["gpu_index"], 1)

            # Deduplicate active Fleet gpu_exec job occupying GPU 1 (no double-counting).
            # Also verify waiting_for_lock=True does NOT suppress external leases, and
            # owner_pgid matching remote_pgid dedups even when slot=-1 (multi-GPU/gpu_index=None).
            rec_wait = _FleetJobRecord(
                id="job-wait",
                node="a800-g1",
                pool="gpu_exec",
                status="running",
                label="fleet waiting",
                cmd=["python3", "eval.py"],
                cwd="/tmp",
                env={},
                worktree="",
                conversation_id="",
                gpu_index=1,
                owner_pid=99911,  # local PID happens to match remote owner_pid — must NOT false-dedup!
                timeout_sec=60.0,
                colab_session="",
                log_path=str(root / "job_wait.log"),
                created_at=time.time(),
                started_at=time.time(),
                waiting_for_lock=True,
            )
            with mgr._lock:
                mgr._jobs[rec_wait.id] = rec_wait
                mgr._node_runtimes["a800-g1"].gpu_running_by_idx[1] = rec_wait.id
            n1_wait = mgr.get_snapshot()["nodes"]["a800-g1"]
            self.assertEqual(n1_wait["external_gpu_lease_count"], 1)

            probe_result["leases"]["ext-g1"]["owner_pgid"] = 44556
            rec = _FleetJobRecord(
                id="job-g1",
                node="a800-g1",
                pool="gpu_exec",
                status="running",
                label="fleet eval",
                cmd=["python3", "eval.py"],
                cwd="/tmp",
                env={},
                worktree="",
                conversation_id="",
                gpu_index=None,
                owner_pid=12345,
                remote_pgid=44556,
                timeout_sec=60.0,
                colab_session="",
                log_path=str(root / "job.log"),
                created_at=time.time(),
                started_at=time.time(),
            )
            with mgr._lock:
                mgr._jobs[rec.id] = rec
                mgr._node_runtimes["a800-g1"].gpu_running_by_idx = {-1: rec.id}
            snap_dedup = mgr.get_snapshot()
            n1_dedup = snap_dedup["nodes"]["a800-g1"]
            self.assertEqual(n1_dedup["pools"]["gpu_exec"]["running"], 1)
            self.assertEqual(n1_dedup["external_gpu_lease_count"], 0)
            self.assertEqual(n1_dedup["remote_gpu_state"], "idle")

            # Missing remote holders file (exists=False) must report unknown, not idle.
            with mgr._lock:
                mgr._remote_gpu_cache["a800-8"] = (
                    time.monotonic(),
                    {"ok": True, "exists": False, "probed_at": time.time(), "holders": {}, "leases": {}, "pending_reholds": {}, "error": ""},
                )
            n0_miss = mgr.get_snapshot()["nodes"]["a800"]
            self.assertEqual(n0_miss["remote_gpu_state"], "unknown")
            self.assertFalse(n0_miss["remote_gpu_exists"])

            # Disabled SSH node reports n/a and reload prunes stale remote cache.
            self.assertEqual(mgr.get_snapshot()["nodes"]["ssh-disabled"]["remote_gpu_state"], "n/a")
            # An in-flight probe completing after target removal must NOT reinsert stale cache entry.
            late_started = threading.Event()
            late_release = threading.Event()
            def _late_prober(target: str, **kw: Any) -> dict[str, Any]:
                late_started.set()
                late_release.wait(timeout=2.0)
                return dict(probe_result)
            mgr._remote_gpu_prober = _late_prober
            mgr._probe_remote_gpu_async("a800-8")
            self.assertTrue(late_started.wait(timeout=1.0))
            self._write_cfg(
                cfg_path,
                {"colab-l4": {"enabled": True, "transport": "colab", "colab_session": "colab-l4", "colab_transport": "ssh"}},
            )
            mgr.reload_nodes(refresh_ssh=True)
            late_release.set()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with mgr._lock:
                    if "a800-8" not in mgr._remote_gpu_inflight:
                        break
                time.sleep(0.01)
            with mgr._lock:
                self.assertNotIn("a800-8", mgr._remote_gpu_cache)

            # Built UI bundle includes remote GPU status strings.
            dist_html = Path(__file__).resolve().parent.parent / "dist" / "sidecar.html"
            bundle_txt = dist_html.read_text(encoding="utf-8")
            self.assertIn("远端借用", bundle_txt)
            self.assertIn("远端占位", bundle_txt)
            self.assertIn("借用(leased)", bundle_txt)
            self.assertIn("占位(held)", bundle_txt)


if __name__ == "__main__":
    unittest.main()
