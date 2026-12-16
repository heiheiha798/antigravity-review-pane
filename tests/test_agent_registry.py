from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import server.conversations as conversations
from server.agent_mcp import AgentRuntime, handle_rpc_request
from server.agent_registry import (
    BUILTIN_AGENTS_CONFIG,
    AdapterSpec,
    build_oneshot_command,
    load_adapters,
    parse_jsonl_output,
    probe_adapter,
)


def _write_exec_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestAgentRegistryConfig(unittest.TestCase):
    def test_builtin_agents_json_loads_used_adapters_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_user = Path(td) / "nonexistent_user_agents.json"
            adapters = load_adapters(builtin_path=BUILTIN_AGENTS_CONFIG, user_path=missing_user)

            self.assertEqual(
                list(adapters.keys()),
                ["qoderclicn", "dsh"],
            )
            for spec in adapters.values():
                self.assertEqual(spec.source, "builtin")

            qoder = adapters["qoderclicn"]
            self.assertEqual(qoder.label, "Qoder CLI CN")
            self.assertEqual(qoder.kind, "oneshot_cli")
            self.assertEqual(qoder.default_model, "DeepSeek-Flash")
            self.assertEqual(qoder.model_flag, "--model")
            self.assertEqual(qoder.cwd_flag, "-w")
            self.assertEqual(qoder.cwd_mode, "flag")
            self.assertEqual(qoder.prompt_mode, "stdin")
            self.assertEqual(qoder.output_format, "jsonl")
            self.assertIn("--context-window", qoder.default_args)
            self.assertIn("400000", qoder.default_args)
            self.assertIn("--reasoning-effort", qoder.default_args)
            self.assertIn("high", qoder.default_args)
            self.assertIn("stream-json", qoder.default_args)

            dsh = adapters["dsh"]
            self.assertEqual(dsh.kind, "dsh_sdk")

    def test_user_override_merge_addition_and_disable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            user_cfg = Path(td) / "agents.json"
            user_cfg.write_text(
                json.dumps(
                    {
                        "adapters": [
                            {
                                "id": "qoderclicn",
                                "default_model": "DeepSeek-Pro",
                                "env": {"CUSTOM_FLAG": "1"},
                            },
                            {
                                "id": "dsh",
                                "disabled": True,
                            },
                            {
                                "id": "my-echo",
                                "label": "My Echo CLI",
                                "kind": "oneshot_cli",
                                "binary": sys.executable,
                                "default_args": ["-c", "import sys; print(sys.stdin.read())"],
                                "prompt_mode": "stdin",
                                "timeout_ms": 15000,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            adapters = load_adapters(builtin_path=BUILTIN_AGENTS_CONFIG, user_path=user_cfg)
            self.assertNotIn("dsh", adapters)
            self.assertIn("my-echo", adapters)

            qoder = adapters["qoderclicn"]
            self.assertEqual(qoder.source, "user")
            self.assertEqual(qoder.default_model, "DeepSeek-Pro")
            self.assertEqual(qoder.env, {"CUSTOM_FLAG": "1"})
            # Un-overridden built-in fields are preserved
            self.assertEqual(qoder.cwd_flag, "-w")
            self.assertEqual(qoder.label, "Qoder CLI CN")

            custom = adapters["my-echo"]
            self.assertEqual(custom.source, "user")
            self.assertEqual(custom.label, "My Echo CLI")
            self.assertEqual(custom.timeout_ms, 15000)

            # Fast probe checks executable resolution without spawning subprocesses
            probe_ok = probe_adapter(custom)
            self.assertTrue(probe_ok["installed"])
            self.assertEqual(probe_ok["resolved_binary"], sys.executable)
            self.assertEqual(probe_ok["source"], "user")

            missing_spec = AdapterSpec.from_raw(
                {
                    "id": "missing-cli",
                    "binary": "definitely_nonexistent_binary_xyz_987654",
                    "binary_candidates": [str(Path(td) / "also_missing")],
                },
                source="user",
            )
            probe_missing = probe_adapter(missing_spec)
            self.assertFalse(probe_missing["installed"])
            self.assertEqual(probe_missing["resolved_binary"], "")

    def test_build_oneshot_command_prompt_and_cwd_modes(self) -> None:
        spec_stdin = AdapterSpec.from_raw(
            {
                "id": "a1",
                "binary": "tool",
                "default_args": ["--fast"],
                "model_flag": "--model",
                "default_model": "m-default",
                "cwd_flag": "-w",
                "prompt_mode": "stdin",
            }
        )
        cmd, stdin_data = build_oneshot_command(
            spec_stdin,
            resolved_binary="/bin/tool",
            prompt="hello world",
            model="m-override",
            cwd="/tmp/proj",
            extra_args=["--verbose"],
        )
        self.assertEqual(cmd, ["/bin/tool", "--fast", "--model", "m-override", "-w", "/tmp/proj", "--verbose"])
        self.assertEqual(stdin_data, "hello world")

        spec_arg = AdapterSpec.from_raw(
            {
                "id": "a2",
                "binary": "tool",
                "prompt_mode": "arg",
                "cwd_mode": "subprocess_cwd",
            }
        )
        cmd2, stdin2 = build_oneshot_command(
            spec_arg,
            resolved_binary="/bin/tool",
            prompt="run check",
            cwd="/tmp/proj",
        )
        self.assertEqual(cmd2, ["/bin/tool", "run check"])
        self.assertIsNone(stdin2)

        spec_flag = AdapterSpec.from_raw(
            {
                "id": "a3",
                "binary": "tool",
                "prompt_mode": "flag",
                "prompt_flag": "-p",
            }
        )
        cmd3, stdin3 = build_oneshot_command(
            spec_flag,
            resolved_binary="/bin/tool",
            prompt="flag prompt",
        )
        self.assertEqual(cmd3, ["/bin/tool", "-p", "flag prompt"])
        self.assertIsNone(stdin3)

    def test_parse_jsonl_output_extracts_text_and_tools(self) -> None:
        raw = "\n".join(
            [
                "non-json banner line",
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {"type": "tool_use", "name": "bash", "input": {"command": "pytest -q"}},
                                {"type": "text", "text": "Running tests now."},
                            ]
                        },
                    }
                ),
                json.dumps({"type": "result", "result": "All 42 tests passed."}),
            ]
        )
        parsed = parse_jsonl_output(raw)
        self.assertEqual(parsed["text"], "All 42 tests passed.")
        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertEqual(parsed["tool_calls"][0]["tool"], "bash")
        self.assertEqual(parsed["tool_calls"][0]["summary"], "pytest -q")
        self.assertGreaterEqual(len(parsed["events"]), 2)


class TestAgentRuntimeAndMCP(unittest.TestCase):
    def _make_config(self, root: Path, adapters: list[dict]) -> tuple[Path, Path]:
        builtin_cfg = root / "builtin_agents.json"
        user_cfg = root / "user_agents.json"
        builtin_cfg.write_text(json.dumps({"adapters": adapters}), encoding="utf-8")
        return builtin_cfg, user_cfg

    def test_oneshot_cli_run_spawn_wait_multiline_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem_dir = root / "telemetry"
            work_dir = root / "workdir"
            work_dir.mkdir()

            echo_code = (
                "import json, os, sys; "
                "data = sys.stdin.read(); "
                "sys.stderr.write('diag-line-1\\ndiag-line-2\\n'); "
                "print(json.dumps({"
                "'cwd': os.getcwd(), "
                "'argv': sys.argv[1:], "
                "'prompt': data, "
                "'env_marker': os.environ.get('TEST_ADAPTER_ENV', '')"
                "}))"
            )
            jsonl_code = (
                "import json, sys; "
                "prompt = sys.argv[-1]; "
                "print(json.dumps({'type': 'tool_call', 'name': 'grep', 'arguments': {'pattern': 'TODO'}})); "
                "print(json.dumps({'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'Checked: ' + prompt}]}})); "
                "print(json.dumps({'type': 'result', 'result': 'FINAL:' + prompt}))"
            )
            fail_code = "import sys; sys.stderr.write('boom failure\\n'); sys.exit(2)"

            builtin_cfg, user_cfg = self._make_config(
                root,
                [
                    {
                        "id": "py-echo",
                        "label": "Python Echo CLI",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", echo_code],
                        "model_flag": "--model",
                        "default_model": "echo-v1",
                        "cwd_mode": "subprocess_cwd",
                        "prompt_mode": "stdin",
                        "output_format": "text",
                        "env": {"TEST_ADAPTER_ENV": "ok-env"},
                        "timeout_ms": 15000,
                    },
                    {
                        "id": "py-jsonl",
                        "label": "Python JSONL CLI",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", jsonl_code],
                        "prompt_mode": "arg",
                        "output_format": "jsonl",
                        "timeout_ms": 15000,
                    },
                    {
                        "id": "py-fail",
                        "label": "Python Fail CLI",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", fail_code],
                        "prompt_mode": "stdin",
                        "timeout_ms": 15000,
                    },
                ],
            )

            rt = AgentRuntime(
                builtin_config_path=builtin_cfg,
                user_config_path=user_cfg,
                telemetry_dir=telem_dir,
                default_cwd=str(root),
            )
            try:
                multiline_prompt = "Line 1: review diff\nLine 2: check 'quotes' & \"double\"\nLine 3: done"
                res = rt.run_session(
                    adapter="py-echo",
                    prompt=multiline_prompt,
                    model="echo-v2",
                    cwd=str(work_dir),
                    role="Multiline Echo Check",
                    extra_args=["--extra", "val"],
                )
                self.assertEqual(res["status"], "completed")
                self.assertEqual(res["exit_code"], 0)
                self.assertEqual(res["adapter"], "py-echo")
                self.assertEqual(res["adapter_label"], "Python Echo CLI")
                self.assertEqual(res["model"], "echo-v2")
                self.assertIn("diag-line-2", res["stderr_tail"])

                parsed_out = json.loads(res["text"])
                self.assertEqual(Path(parsed_out["cwd"]).resolve(), work_dir.resolve())
                self.assertEqual(parsed_out["prompt"], multiline_prompt)
                self.assertEqual(parsed_out["env_marker"], "ok-env")
                self.assertEqual(parsed_out["argv"], ["--model", "echo-v2", "--extra", "val"])

                # Async spawn + wait with jsonl adapter
                spawned = rt.spawn_session(adapter="py-jsonl", prompt="scan repo", cwd=str(work_dir))
                self.assertEqual(spawned["status"], "running")
                waited = rt.wait_session(session_id=spawned["session_id"])
                self.assertEqual(waited["status"], "completed")
                self.assertEqual(waited["text"], "FINAL:scan repo")
                self.assertEqual(waited["tool_calls"][0]["tool"], "grep")

                # Error exit code handling
                failed = rt.run_session(adapter="py-fail", prompt="trigger error", cwd=str(work_dir))
                self.assertEqual(failed["status"], "error")
                self.assertEqual(failed["exit_code"], 2)
                self.assertIn("boom failure", failed["stderr_tail"])

                sessions_info = rt.list_sessions()
                self.assertEqual(len(sessions_info["sessions"]), 3)
            finally:
                rt.shutdown()
                self.assertFalse(rt.telemetry_file.exists())

    def test_oneshot_cli_flag_prompt_and_cwd_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem_dir = root / "telemetry"
            work_dir = root / "proj"
            work_dir.mkdir()

            flag_code = "import json, os, sys; print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}))"
            builtin_cfg, user_cfg = self._make_config(
                root,
                [
                    {
                        "id": "py-flag",
                        "label": "Python Flag CLI",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", flag_code],
                        "cwd_flag": "-w",
                        "prompt_mode": "flag",
                        "prompt_flag": "-p",
                        "timeout_ms": 15000,
                    }
                ],
            )
            rt = AgentRuntime(
                builtin_config_path=builtin_cfg,
                user_config_path=user_cfg,
                telemetry_dir=telem_dir,
                default_cwd=str(root),
            )
            try:
                res = rt.run_session(adapter="py-flag", prompt="check flag mode", cwd=str(work_dir))
                self.assertEqual(res["status"], "completed")
                out = json.loads(res["text"])
                self.assertEqual(out["argv"], ["-w", str(work_dir.resolve()), "-p", "check flag mode"])
                self.assertEqual(Path(out["cwd"]).resolve(), work_dir.resolve())
            finally:
                rt.shutdown()

    def test_timeout_handling_run_and_wait(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem_dir = root / "telemetry"
            sleep_code = "import sys, time; print('starting', flush=True); time.sleep(15)"
            builtin_cfg, user_cfg = self._make_config(
                root,
                [
                    {
                        "id": "py-slow",
                        "label": "Slow CLI",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", sleep_code],
                        "prompt_mode": "stdin",
                        "timeout_ms": 15000,
                    }
                ],
            )
            rt = AgentRuntime(
                builtin_config_path=builtin_cfg,
                user_config_path=user_cfg,
                telemetry_dir=telem_dir,
                default_cwd=str(root),
            )
            try:
                t0 = time.monotonic()
                res = rt.run_session(adapter="py-slow", prompt="wait forever", timeout_ms=250)
                dt = time.monotonic() - t0
                self.assertEqual(res["status"], "timeout")
                self.assertLess(dt, 4.0)

                # Also verify agent_wait timeout terminates cleanly
                spawned = rt.spawn_session(adapter="py-slow", prompt="wait in wait()", timeout_ms=10000)
                t1 = time.monotonic()
                res2 = rt.wait_session(session_id=spawned["session_id"], timeout_ms=250)
                dt2 = time.monotonic() - t1
                self.assertEqual(res2["status"], "timeout")
                self.assertLess(dt2, 4.0)
            finally:
                rt.shutdown()

    def test_live_telemetry_emission_and_conversations_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem_dir = root / "telemetry"
            telem_dir.mkdir(parents=True, exist_ok=True)
            gate_file = root / "release_gate"

            # Real CLI process that prints progress and waits until gate_file appears
            gated_code = (
                "import os, sys, time\n"
                f"gate = {str(gate_file)!r}\n"
                "print('Step 1: analyzing codebase...', flush=True)\n"
                "deadline = time.time() + 10.0\n"
                "while not os.path.exists(gate) and time.time() < deadline:\n"
                "    time.sleep(0.05)\n"
                "print('Step 2: finished cleanly', flush=True)\n"
            )
            builtin_cfg, user_cfg = self._make_config(
                root,
                [
                    {
                        "id": "qoderclicn",
                        "label": "Qoder CLI CN",
                        "kind": "oneshot_cli",
                        "binary": sys.executable,
                        "default_args": ["-c", gated_code],
                        "default_model": "DeepSeek-Flash",
                        "prompt_mode": "stdin",
                        "timeout_ms": 15000,
                    }
                ],
            )

            # Also seed a live DSH file and a dead-PID CLI telemetry file to verify coexistence & pruning
            now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            live_dsh_file = telem_dir / f"dsh_subagents_{os.getpid()}.json"
            live_dsh_file.write_text(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "updated_at": now_iso,
                        "model": "deepseek-flash",
                        "sessions": [
                            {
                                "session_id": "dsh-sess-1",
                                "role": "DSH Reviewer",
                                "status": "running",
                                "steps": 2,
                                "updated_at": now_iso,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            dead_cli_file = telem_dir / "agent_subagents_999999999.json"
            dead_cli_file.write_text(
                json.dumps(
                    {
                        "pid": 999_999_999,
                        "source": "cli",
                        "updated_at": now_iso,
                        "sessions": [
                            {
                                "session_id": "ghost-cli-1",
                                "adapter": "qoderclicn",
                                "adapter_label": "Qoder CLI CN",
                                "status": "running",
                                "updated_at": now_iso,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            rt = AgentRuntime(
                builtin_config_path=builtin_cfg,
                user_config_path=user_cfg,
                telemetry_dir=telem_dir,
                default_cwd=str(root),
            )
            try:
                spawned = rt.spawn_session(
                    adapter="qoderclicn",
                    prompt="Review auth module",
                    role="Auth Audit",
                    session_id="qoder-live-42",
                )
                self.assertEqual(spawned["session_id"], "qoder-live-42")

                # Wait briefly for first stdout line to flush into telemetry
                deadline = time.monotonic() + 3.0
                cli_item = None
                while time.monotonic() < deadline:
                    running = conversations.list_running_dsh_subagents(telemetry_dir=telem_dir)
                    cli_item = next((x for x in running if x["id"] == "cli:qoder-live-42"), None)
                    if cli_item and "Step 1" in cli_item.get("latest_output", ""):
                        break
                    time.sleep(0.05)

                # Dead CLI telemetry file was pruned
                self.assertFalse(dead_cli_file.exists())

                fp = conversations.dsh_telemetry_fingerprint(telemetry_dir=telem_dir)
                fp_names = {Path(p).name for p, _, _ in fp}
                self.assertIn(f"agent_subagents_{os.getpid()}.json", fp_names)
                self.assertIn(f"dsh_subagents_{os.getpid()}.json", fp_names)

                running = conversations.list_running_dsh_subagents(telemetry_dir=telem_dir)
                by_id = {x["id"]: x for x in running}
                self.assertIn("dsh:dsh-sess-1", by_id)
                self.assertIn("cli:qoder-live-42", by_id)
                self.assertEqual(by_id["dsh:dsh-sess-1"]["source"], "dsh")

                item = by_id["cli:qoder-live-42"]
                self.assertEqual(item["source"], "cli")
                self.assertEqual(item["adapter"], "qoderclicn")
                self.assertEqual(item["adapter_label"], "Qoder CLI CN")
                self.assertEqual(item["role"], "Auth Audit")
                self.assertEqual(item["model"], "DeepSeek-Flash")
                self.assertIn("Step 1", item["latest_output"])

                detail = conversations.get_subagent_detail("cli:qoder-live-42", telemetry_dir=telem_dir)
                self.assertEqual(detail["meta"]["id"], "cli:qoder-live-42")
                self.assertEqual(detail["meta"]["source"], "cli")
                self.assertEqual(detail["meta"]["adapter"], "qoderclicn")
                self.assertEqual(detail["meta"]["adapter_label"], "Qoder CLI CN")
                self.assertEqual(detail["meta"]["run_state"], "RUN_STATE_RUNNING")
                self.assertTrue(detail["events"])

                # Release gate and finish
                gate_file.write_text("go", encoding="utf-8")
                done = rt.wait_session(session_id="qoder-live-42", timeout_ms=5000)
                self.assertEqual(done["status"], "completed")
                self.assertIn("Step 2: finished cleanly", done["text"])

                # Completed session no longer appears as running
                after = conversations.list_running_dsh_subagents(telemetry_dir=telem_dir)
                self.assertNotIn("cli:qoder-live-42", [x["id"] for x in after])
                self.assertIn("dsh:dsh-sess-1", [x["id"] for x in after])
            finally:
                rt.shutdown()
                self.assertFalse(rt.telemetry_file.exists())

    def test_mcp_jsonrpc_dispatch_in_process_and_stdio_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telem_dir = root / "telemetry"
            user_cfg = root / "user_agents.json"
            user_cfg.write_text(
                json.dumps(
                    {
                        "adapters": [
                            {
                                "id": "local-py",
                                "label": "Local Python Echo",
                                "kind": "oneshot_cli",
                                "binary": sys.executable,
                                "default_args": [
                                    "-c",
                                    "import sys; print('ECHO:' + sys.stdin.read().strip())",
                                ],
                                "prompt_mode": "stdin",
                                "timeout_ms": 15000,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 1) In-process dispatch check
            rt = AgentRuntime(user_config_path=user_cfg, telemetry_dir=telem_dir, default_cwd=str(root))
            try:
                init = handle_rpc_request(rt, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                assert init is not None
                self.assertEqual(init["result"]["serverInfo"]["name"], "review-pane-cli-agents")

                ping = handle_rpc_request(rt, {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
                assert ping is not None
                self.assertEqual(ping["result"], {})

                unknown = handle_rpc_request(
                    rt,
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
                )
                assert unknown is not None
                self.assertEqual(unknown["error"]["code"], -32602)
            finally:
                rt.shutdown()

            # 2) Full stdio subprocess via bin/review-pane-agent-mcp (runs with python3 -S -B)
            env = dict(os.environ)
            env["REVIEW_PANE_AGENTS_CONFIG"] = str(user_cfg)
            env["AGENT_TELEMETRY_DIR"] = str(telem_dir)
            env["AGENT_DEFAULT_CWD"] = str(root)

            proc = subprocess.Popen(
                ["bash", str(ROOT_DIR / "bin" / "review-pane-agent-mcp")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None

                def rpc(req: dict) -> dict:
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    self.assertTrue(line, "agent-mcp closed stdout unexpectedly")
                    return json.loads(line)

                init_resp = rpc({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}})
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "review-pane-cli-agents")

                list_resp = rpc({"jsonrpc": "2.0", "id": 11, "method": "tools/list", "params": {}})
                tool_names = [t["name"] for t in list_resp["result"]["tools"]]
                self.assertEqual(
                    tool_names,
                    ["agent_list_adapters", "agent_run", "agent_spawn", "agent_wait", "agent_sessions"],
                )

                adapters_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": "agent_list_adapters", "arguments": {}},
                    }
                )
                adapters_payload = json.loads(adapters_resp["result"]["content"][0]["text"])
                ids = {a["id"]: a for a in adapters_payload["adapters"]}
                self.assertIn("qoderclicn", ids)
                self.assertIn("dsh", ids)
                self.assertIn("local-py", ids)
                self.assertTrue(ids["local-py"]["installed"])
                self.assertEqual(ids["local-py"]["source"], "user")

                run_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {
                            "name": "agent_run",
                            "arguments": {"adapter": "local-py", "prompt": "hello stdio"},
                        },
                    }
                )
                self.assertFalse(run_resp["result"].get("isError", False))
                run_payload = json.loads(run_resp["result"]["content"][0]["text"])
                self.assertEqual(run_payload["status"], "completed")
                self.assertEqual(run_payload["exit_code"], 0)
                self.assertEqual(run_payload["text"], "ECHO:hello stdio")

                spawn_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {
                            "name": "agent_spawn",
                            "arguments": {"adapter": "local-py", "prompt": "async hello"},
                        },
                    }
                )
                spawn_payload = json.loads(spawn_resp["result"]["content"][0]["text"])
                sid = spawn_payload["session_id"]

                wait_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 15,
                        "method": "tools/call",
                        "params": {"name": "agent_wait", "arguments": {"session_id": sid}},
                    }
                )
                wait_payload = json.loads(wait_resp["result"]["content"][0]["text"])
                self.assertEqual(wait_payload["text"], "ECHO:async hello")

                sess_resp = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 16,
                        "method": "tools/call",
                        "params": {"name": "agent_sessions", "arguments": {}},
                    }
                )
                sess_payload = json.loads(sess_resp["result"]["content"][0]["text"])
                self.assertEqual(len(sess_payload["sessions"]), 2)
            finally:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

            # Telemetry file cleaned up on MCP server exit
            self.assertEqual(list(telem_dir.glob("agent_subagents_*.json")), [])

    def test_dsh_sdk_adapter_delegation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime_dir = root / "dsh-runtime"
            dsh_home = root / ".dsh"
            telem_dir = root / "telemetry"
            dsh_home.mkdir(parents=True, exist_ok=True)
            (dsh_home / "cordis.patch.yml").write_text(
                "- id: agent-default-model\n"
                "  config:\n"
                "    provider: test-prov\n"
                "    model: deepseek/test-flash\n"
                "    reasoningEffort: high\n",
                encoding="utf-8",
            )
            (runtime_dir / "node" / "bin").mkdir(parents=True, exist_ok=True)
            (runtime_dir / "bin").mkdir(parents=True, exist_ok=True)
            stub_node = _write_exec_script(
                runtime_dir / "node" / "bin" / "node",
                "#!/usr/bin/env bash\necho v24.24.0\n",
            )
            stub_dsh = _write_exec_script(
                runtime_dir / "bin" / "dsh",
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if not line:\n"
                "        continue\n"
                "    msg = json.loads(line)\n"
                "    if 'method' not in msg:\n"
                "        continue\n"
                "    mid, m, p = msg.get('id'), msg['method'], msg.get('params') or {}\n"
                "    if m == 'initialize':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'serverInfo': {}}}), flush=True)\n"
                "    elif m == 'session/working-directory/set':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'cwd': p.get('path')}}), flush=True)\n"
                "    elif m == 'session/prompt':\n"
                "        sid = p['sessionId']\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'messageId': 'm1'}}), flush=True)\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'assistant/message', 'data': {'message': {'content': [{'type': 'text', 'text': 'delegated dsh ok'}]}}}}}), flush=True)\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session.event', 'params': {'sessionId': sid, 'event': {'type': 'turn/end', 'data': {'reason': {'kind': 'completed'}}}}}), flush=True)\n"
                "    elif m == 'session/wait':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}), flush=True)\n"
                "    elif m == 'shutdown':\n"
                "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}), flush=True)\n"
                "        break\n",
            )

            old_env = {k: os.environ.get(k) for k in ("DSH_BIN", "DSH_NODE_BIN", "DSH_PROVIDER", "DSH_MODEL")}
            try:
                os.environ["DSH_BIN"] = str(stub_dsh)
                os.environ["DSH_NODE_BIN"] = str(stub_node)
                os.environ.pop("DSH_PROVIDER", None)
                os.environ.pop("DSH_MODEL", None)

                rt = AgentRuntime(
                    builtin_config_path=BUILTIN_AGENTS_CONFIG,
                    user_config_path=root / "no_user.json",
                    telemetry_dir=telem_dir,
                    default_cwd=str(root),
                    dsh_runtime_dir=runtime_dir,
                    dsh_home=dsh_home,
                )
                try:
                    res = rt.run_session(adapter="dsh", prompt="ping dsh", cwd=str(root))
                    self.assertEqual(res["adapter"], "dsh")
                    self.assertEqual(res["adapter_label"], "DeepSeek Harness")
                    self.assertEqual(res["status"], "completed")
                    self.assertEqual(res["exit_code"], 0)
                    self.assertEqual(res["text"], "delegated dsh ok")
                    self.assertEqual(res["model"], "deepseek/test-flash")
                finally:
                    rt.shutdown()
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_engine_snapshot_exposes_cli_adapters(self) -> None:
        import server.engine as engine

        snap = engine.build_local_snapshot()
        adapters = snap.get("cli_adapters")
        self.assertIsInstance(adapters, list)
        ids = [a["id"] for a in adapters]
        self.assertIn("qoderclicn", ids)
        self.assertIn("dsh", ids)
        self.assertNotIn("claude", ids)
        self.assertNotIn("codex", ids)
        self.assertNotIn("gemini", ids)
        fp = engine._snapshot_fingerprint(snap)
        self.assertEqual(len(fp), 16)


if __name__ == "__main__":
    unittest.main()
