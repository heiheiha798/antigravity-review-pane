from __future__ import annotations

import json
import os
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
    _get_session_lock,
    _probe_colab_session_lock,
    cancel_fleet_jobs_for_colab_session,
    register_fleet_cancel_hook,
    stop_colab_session,
)
from server.fleet import (
    TERMINAL_STATUSES,
    FleetManager,
    FleetValidationError,
    load_fleet_config,
    resolve_fleet_config_path,
)
from server.fleet_ssh import (
    build_remote_pgid_launcher,
    build_remote_reap_cmd,
    build_ssh_base_argv,
    build_ssh_control_argv,
    control_socket_dir,
    parse_pgid_marker,
    sync_worktree_ssh,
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
        self.assertIn("setsid sh -c", script)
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

    def test_warm_ssh_master_uses_devnull_and_rsync_uses_secluded_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_dir = root / "ctrl"
            wt = root / "wt"
            wt.mkdir()
            (wt / "f.txt").write_text("x", encoding="utf-8")

            calls: list[dict[str, Any]] = []

            def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
                return subprocess.CompletedProcess(argv, 0, "", "")

            with mock.patch("server.fleet_ssh.subprocess.run", side_effect=fake_run):
                ok = warm_ssh_master("example-host", control_dir=ctrl_dir)
            self.assertTrue(ok)
            self.assertEqual(calls[0]["kwargs"].get("stdin"), subprocess.DEVNULL)
            self.assertEqual(calls[0]["kwargs"].get("stdout"), subprocess.DEVNULL)
            self.assertEqual(calls[0]["kwargs"].get("stderr"), subprocess.DEVNULL)
            self.assertEqual(calls[0]["argv"][-1], "true")

            rsync_calls: list[list[str]] = []

            def fake_sync_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                rsync_calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "", "")

            with (
                mock.patch("server.fleet_ssh.resolve_rsync_bin", return_value="/usr/bin/rsync"),
                mock.patch("server.fleet_ssh.subprocess.run", side_effect=fake_sync_run),
            ):
                res = sync_worktree_ssh("example-host", str(wt), "/tmp/dest dir", control_dir=ctrl_dir)
            self.assertTrue(res["ok"])
            self.assertEqual(res["method"], "rsync")
            self.assertIn("-azs", rsync_calls[1])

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


if __name__ == "__main__":
    unittest.main()
