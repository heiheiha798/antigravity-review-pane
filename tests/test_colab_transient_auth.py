"""Unit tests for Colab transient SSL/network refresh error handling (#42)."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from server import colab_info
from server.colab_auth import (
    classify_colab_error,
    get_colab_log_size,
    has_valid_colab_token,
    is_transient_refresh_error,
    read_colab_log_tail,
)


_INCIDENT_SSL_LOG_LINE = (
    "2026-12-27 00:13:17,923 - colab_cli.auth - WARNING - Failed to refresh token: "
    "HTTPSConnectionPool(host='oauth2.googleapis.com', port=443): Max retries exceeded "
    "with url: /token (Caused by SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] "
    "EOF occurred in violation of protocol (_ssl.c:1032)')))\n"
    "2026-12-27 00:13:17,924 - requests_oauthlib.oauth2_session - DEBUG - "
    "Generated new state eaTqsCG6gaRJvelg36sKjlaBsIpoMi.\n"
)
_OAUTH_PROMPT_STDERR = (
    "\nTo authorize colab-cli, visit this URL in any browser:\n"
    "  https://accounts.google.com/o/oauth2/auth?foo=bar\n\n"
    "After approving, Google will display an authorization code.\n"
    "Aborted.\n"
)
_OAUTH_PROMPT_STDOUT = "[colab] Creating session 'colab-l4'...\nEnter the authorization code: "


class TestColabTransientAuthErrors(unittest.TestCase):
    def test_transient_refresh_error_helper(self) -> None:
        for snippet in (
            "SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING]')",
            "SSLError: EOF occurred in violation of protocol",
            "ConnectionError: Connection aborted",
            "ReadTimeout: Read timed out",
            "ConnectTimeout: connect timed out",
            "ProxyError: Cannot connect to proxy",
            "Max retries exceeded with url: /token",
            "502 Bad Gateway",
            "503 Service Unavailable",
            "504 Gateway Timeout",
        ):
            with self.subTest(snippet=snippet):
                self.assertTrue(is_transient_refresh_error(snippet))

        for permanent in (
            "invalid_grant: Token has been expired or revoked",
            "invalid_client: The OAuth client was not found",
            "unauthorized_client: Unauthorized",
            "401 Unauthorized",
            "Invalid Credentials",
            "Max retries exceeded invalid_grant",
            "SSLError invalid_grant: Token has been expired or revoked",
        ):
            with self.subTest(permanent=permanent):
                self.assertFalse(is_transient_refresh_error(permanent))

    def test_log_tail_incremental_rotation_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "colab.log"
            self.assertEqual(get_colab_log_size(log_path=log_path), 0)
            self.assertEqual(read_colab_log_tail(offset=0, log_path=log_path), ("", 0))

            log_path.write_text("old-line-1\nold-line-2\n", encoding="utf-8")
            off0 = get_colab_log_size(log_path=log_path)
            self.assertGreater(off0, 0)
            tail_empty, off_same = read_colab_log_tail(offset=off0, log_path=log_path)
            self.assertEqual(tail_empty, "")
            self.assertEqual(off_same, off0)

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(_INCIDENT_SSL_LOG_LINE)
            tail_new, off1 = read_colab_log_tail(offset=off0, log_path=log_path)
            self.assertIn("SSLEOFError", tail_new)
            self.assertNotIn("old-line-1", tail_new)
            self.assertGreater(off1, off0)

            # Truncation / rotation (file smaller than offset) reads from new file
            log_path.write_text("rotated\n", encoding="utf-8")
            tail_rot, off_rot = read_colab_log_tail(offset=off1, log_path=log_path)
            self.assertEqual(tail_rot, "rotated\n")
            self.assertEqual(off_rot, len("rotated\n"))

            # max_bytes caps read length
            log_path.write_text("A" * 100 + "TAIL", encoding="utf-8")
            tail_cap, _ = read_colab_log_tail(offset=0, log_path=log_path, max_bytes=10)
            self.assertEqual(len(tail_cap), 10)
            self.assertTrue(tail_cap.endswith("TAIL"))

    def test_has_valid_colab_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            self.assertFalse(has_valid_colab_token(config_dir=cfg))
            tok = cfg / "token.json"
            tok.write_text("{corrupt", encoding="utf-8")
            self.assertFalse(has_valid_colab_token(config_dir=cfg))
            tok.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
            self.assertFalse(has_valid_colab_token(config_dir=cfg))
            tok.write_text(json.dumps({"token": "ya29.only-access-token"}), encoding="utf-8")
            self.assertFalse(has_valid_colab_token(config_dir=cfg))
            tok.write_text(json.dumps({"refresh_token": "1//valid-refresh"}), encoding="utf-8")
            self.assertTrue(has_valid_colab_token(config_dir=cfg))

    def test_classify_colab_error_transient_vs_permanent(self) -> None:
        # 1. Exact incident log line + valid token -> transient_network (NOT auth!)
        res = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            _OAUTH_PROMPT_STDERR,
            1,
            log_tail=_INCIDENT_SSL_LOG_LINE,
            has_valid_token=True,
        )
        self.assertEqual(res["kind"], "transient_network")
        self.assertIn("临时网络/SSL", res["summary"])
        self.assertIn("SSLEOFError", res["detail"])

        # 2. Missing/corrupt token.json -> MUST fail closed to auth even if log has SSLEOFError
        res_no_tok = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            _OAUTH_PROMPT_STDERR,
            1,
            log_tail=_INCIDENT_SSL_LOG_LINE,
            has_valid_token=False,
        )
        self.assertEqual(res_no_tok["kind"], "auth")

        # 3. Direct transient refresh error in stderr -> transient_network
        res_direct = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            "Failed to refresh token: ProxyError('Cannot connect to proxy')\n" + _OAUTH_PROMPT_STDERR,
            1,
        )
        self.assertEqual(res_direct["kind"], "transient_network")

        # 4. Direct transient refresh error with explicit has_valid_token=False -> fails closed to auth
        res_direct_no_tok = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            "Failed to refresh token: ConnectionError('reset by peer')\n" + _OAUTH_PROMPT_STDERR,
            1,
            has_valid_token=False,
        )
        self.assertEqual(res_direct_no_tok["kind"], "auth")

        # 5. Real invalid_grant in log_tail ALWAYS fails closed to auth (even with valid token.json)
        res_revoked = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            _OAUTH_PROMPT_STDERR,
            1,
            log_tail=(
                "2026-12-27 00:13:17,923 - colab_cli.auth - WARNING - "
                "Failed to refresh token: ('invalid_grant: Token has been expired or revoked.', {})\n"
            ),
            has_valid_token=True,
        )
        self.assertEqual(res_revoked["kind"], "auth")

        # 6. Mixed SSLEOFError + invalid_grant ALWAYS fails closed to auth
        res_mixed = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            _OAUTH_PROMPT_STDERR,
            1,
            log_tail=(
                _INCIDENT_SSL_LOG_LINE
                + "2026-12-27 00:13:18,000 - colab_cli.auth - WARNING - "
                "Failed to refresh token: ('invalid_grant: Token has been expired or revoked.', {})\n"
            ),
            has_valid_token=True,
        )
        self.assertEqual(res_mixed["kind"], "auth")

        # 7. invalid_client / unauthorized_client / 401 -> always auth
        for perm in (
            "Failed to refresh token: invalid_client",
            "Failed to refresh token: unauthorized_client",
            "401 Unauthorized",
        ):
            with self.subTest(perm=perm):
                r = classify_colab_error(
                    _OAUTH_PROMPT_STDOUT,
                    _OAUTH_PROMPT_STDERR,
                    1,
                    log_tail=perm + "\n",
                    has_valid_token=True,
                )
                self.assertEqual(r["kind"], "auth")

        # 8. Locked keyring warning + valid token + SSLEOFError in log_tail -> transient_network
        res_kr_ssl = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            "Warning: Keyring 'Login' is locked; waiting on unlock prompt for 30s.\n"
            + _OAUTH_PROMPT_STDERR,
            1,
            log_tail=_INCIDENT_SSL_LOG_LINE,
            has_valid_token=True,
        )
        self.assertEqual(res_kr_ssl["kind"], "transient_network")
        self.assertEqual(res_kr_ssl["keyring_locked"], "1")

        # 9. Non-transient direct refresh error must NOT fall through to shared colab.log transient error
        res_no_fallthrough = classify_colab_error(
            _OAUTH_PROMPT_STDOUT,
            "Failed to refresh token: some_unrecognized_oauth_error\n" + _OAUTH_PROMPT_STDERR,
            1,
            log_tail=_INCIDENT_SSL_LOG_LINE,
            has_valid_token=True,
        )
        self.assertEqual(res_no_fallthrough["kind"], "auth")

    def _run_poller_case(
        self,
        *,
        log_snippet: str,
        write_valid_token: bool,
        expected_status: str,
        expected_error_kind: str,
        expect_mark_auth: bool,
    ) -> dict:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / ".config" / "colab-cli"
            cfg.mkdir(parents=True, exist_ok=True)
            if write_valid_token:
                (cfg / "token.json").write_text(
                    json.dumps({"refresh_token": "1//valid-refresh-token"}),
                    encoding="utf-8",
                )
            log_file = cfg / "colab.log"
            log_file.write_text("2026-12-27 00:12:16,309 - POST /token 200\n", encoding="utf-8")

            fake_colab = root / "colab"
            fake_colab.write_text(
                "#!/usr/bin/env bash\n"
                f"cat >> '{log_file}' <<'LOGEOF'\n"
                f"{log_snippet}"
                "LOGEOF\n"
                "echo \"[colab] Creating session 'colab-l4'...\"\n"
                "echo \"To authorize colab-cli, visit this URL in any browser:\" >&2\n"
                "printf 'Enter the authorization code: '\n"
                "echo \"Aborted.\" >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(fake_colab, 0o755)

            poller = colab_info.ColabPollerManager()
            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info,
                "get_colab_cli_options",
                return_value={
                    "available": True,
                    "colab_bin": str(fake_colab),
                    "gpu_candidates": ["L4", "A100"],
                    "gpu_sm_map": {"L4": "sm89", "A100": "sm80"},
                    "tpu_candidates": [],
                    "supports_high_mem": False,
                    "error": "",
                },
            ), mock.patch.object(colab_info.COLAB_AUTH_MANAGER, "mark_auth_error") as mock_mark:
                res = poller.start(gpu="L4", session_name="colab-l4", interval_sec=60.0)
                self.assertTrue(res["ok"])
                deadline = time.monotonic() + 5.0
                snap = poller.get_state()
                while time.monotonic() < deadline:
                    snap = poller.get_state()
                    if expected_status == "running":
                        if snap.get("error_kind") == expected_error_kind and snap.get("attempt", 0) >= 1:
                            break
                    elif snap["status"] != "running":
                        break
                    time.sleep(0.05)
                try:
                    self.assertEqual(snap["status"], expected_status, snap)
                    self.assertEqual(snap["error_kind"], expected_error_kind, snap)
                    if expect_mark_auth:
                        mock_mark.assert_called_once()
                    else:
                        mock_mark.assert_not_called()
                finally:
                    poller.stop()
                return snap

    def test_poller_does_not_drop_auth_on_transient_ssl_error(self) -> None:
        snap = self._run_poller_case(
            log_snippet=_INCIDENT_SSL_LOG_LINE,
            write_valid_token=True,
            expected_status="running",
            expected_error_kind="transient_network",
            expect_mark_auth=False,
        )
        self.assertGreater(snap["next_attempt_at"], 0.0)
        self.assertTrue(any("临时网络/SSL" in ln for ln in snap["logs"]), snap["logs"])

    def test_poller_fails_closed_on_real_invalid_grant(self) -> None:
        self._run_poller_case(
            log_snippet=(
                "2026-12-27 00:13:17,923 - colab_cli.auth - WARNING - "
                "Failed to refresh token: ('invalid_grant: Token has been expired or revoked.', {})\n"
            ),
            write_valid_token=True,
            expected_status="error",
            expected_error_kind="auth",
            expect_mark_auth=True,
        )

    def test_poller_fails_closed_when_token_missing(self) -> None:
        self._run_poller_case(
            log_snippet=_INCIDENT_SSL_LOG_LINE,
            write_valid_token=False,
            expected_status="error",
            expected_error_kind="auth",
            expect_mark_auth=True,
        )

    def test_keepalive_does_not_mark_auth_error_on_transient_ssl_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / ".config" / "colab-cli"
            cfg.mkdir(parents=True, exist_ok=True)
            (cfg / "token.json").write_text(
                json.dumps({"refresh_token": "1//valid-refresh-token"}),
                encoding="utf-8",
            )
            log_file = cfg / "colab.log"
            log_file.write_text("", encoding="utf-8")
            (cfg / "sessions.json").write_text(
                json.dumps(
                    {
                        "colab-l4": {
                            "name": "colab-l4",
                            "endpoint": "m-s-test",
                            "status": "active",
                            "accelerator": "L4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_colab = root / "colab"
            fake_colab.write_text(
                "#!/usr/bin/env bash\n"
                f"cat >> '{log_file}' <<'LOGEOF'\n"
                f"{_INCIDENT_SSL_LOG_LINE}"
                "LOGEOF\n"
                "echo \"To authorize colab-cli, visit this URL in any browser:\" >&2\n"
                "echo \"Aborted.\" >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(fake_colab, 0o755)

            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info, "resolve_colab_bin", return_value=str(fake_colab)
            ), mock.patch.object(
                colab_info, "resolve_colab_ssh_identity", return_value=None
            ), mock.patch.object(colab_info.COLAB_AUTH_MANAGER, "mark_auth_error") as mock_mark:
                ka.tick_once()
                mock_mark.assert_not_called()
                st = ka.get_state()
                sess = st["sessions"].get("colab-l4") or {}
                self.assertEqual(sess.get("last_status"), "error", st)
                self.assertIn("临时网络/SSL", sess.get("last_error") or "")

    def test_stop_colab_session_returns_transient_network_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / ".config" / "colab-cli"
            cfg.mkdir(parents=True, exist_ok=True)
            (cfg / "token.json").write_text(
                json.dumps({"refresh_token": "1//valid-refresh-token"}),
                encoding="utf-8",
            )
            log_file = cfg / "colab.log"
            log_file.write_text("", encoding="utf-8")
            fake_colab = root / "colab"
            fake_colab.write_text(
                "#!/usr/bin/env bash\n"
                f"cat >> '{log_file}' <<'LOGEOF'\n"
                f"{_INCIDENT_SSL_LOG_LINE}"
                "LOGEOF\n"
                "echo \"To authorize colab-cli, visit this URL in any browser:\" >&2\n"
                "echo \"Aborted.\" >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            os.chmod(fake_colab, 0o755)

            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info, "resolve_colab_bin", return_value=str(fake_colab)
            ), mock.patch.object(colab_info.COLAB_AUTH_MANAGER, "mark_auth_error") as mock_mark:
                res = colab_info.stop_colab_session("colab-l4", config_dir=cfg)
                self.assertFalse(res["ok"])
                self.assertEqual(res["error_kind"], "transient_network")
                self.assertIn("临时网络/SSL", res["error"])
                self.assertNotIn("To authorize colab-cli", res["error"])
                mock_mark.assert_not_called()

    def test_is_colab_missing_or_unassign_404_rejects_transport_errors(self) -> None:
        transport_with_404 = (
            "ProxyError: Cannot connect to proxy (404 Not Found)",
            "HTTPSConnectionPool(host='colab.research.google.com', port=443): "
            "Max retries exceeded with url: /api/kernels/abc (Caused by ProxyError('404 not found'))",
            "SSLError: EOF occurred while reading (resource not found)",
            "SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING]') 404",
            "ConnectionError: tunnel returned 404 Not Found",
            "ConnectionResetError: [Errno 104] Connection reset by peer (404)",
            "ConnectionAbortedError: Software caused connection abort (not found)",
            "ConnectionRefusedError: [Errno 111] Connection refused (404)",
            "NewConnectionError: Failed to establish a new connection (not found)",
            "RemoteDisconnected: Remote end closed connection without response (404)",
            "ProtocolError: ('Connection aborted.', 404)",
            "ChunkedEncodingError: Response ended prematurely (404 not found)",
            "ReadTimeout: Read timed out (404)",
            "ConnectTimeout: connect timed out (not found)",
            "TimeoutError: timed out (404)",
            "NameResolutionError: Failed to resolve proxy (not found)",
            "Temporary failure in name resolution (404)",
            "TransportError: backend proxy returned 404 Not Found",
            "Connection reset by peer (404)",
            "WebSocket closed unexpectedly (404)",
            "Connection was lost (404 Not Found)",
            "Broken pipe (404)",
            "kex_exchange_identification: Connection closed (404)",
            # Permanent auth errors containing "not found" / "404" must never be treated as expired runtime.
            "invalid_client: The OAuth client was not found (404)",
            "Client OAuth config not found",
            # Unanchored "404" substrings must never false-positive as HTTP 404.
            "HTTP 500 Internal Server Error at /api/kernels/404abc",
            "RuntimeError: line 404",
            "request_id=abc404def failed",
        )
        for msg in transport_with_404:
            with self.subTest(msg=msg):
                self.assertFalse(colab_info._is_colab_missing_or_unassign_404(msg))

        genuine_404 = (
            "HTTP 404 Not Found: /api/kernels",
            "HTTP/1.1 404",
            "404 Client Error: Not Found for url: https://colab.research.google.com/tun/m/unassign",
            "ColabRequestError: Failed to issue request GET https://colab.research.google.com/tun/m/unassign/gpu-t4: Not Found",
            "ColabRequestError: 404",
            "status=404",
            "RuntimeError: Session 'colab-l4' not found",
            "No active sessions found",
            "Runtime already terminated",
            "[colab keepalive] 404 Not Found: /api/kernels",
        )
        for msg in genuine_404:
            with self.subTest(msg=msg):
                self.assertTrue(colab_info._is_colab_missing_or_unassign_404(msg))

    def test_is_transient_colab_exec_error_handles_proxy_404_and_auth(self) -> None:
        for msg in (
            "ProxyError: Cannot connect to proxy (404 Not Found)",
            "HTTPSConnectionPool(host='x', port=443): Max retries exceeded with url: /k/1 "
            "(Caused by ProxyError('not found'))",
            "SSLError: unexpected EOF (404)",
            "ConnectionError: 404 tunnel error",
            "NameResolutionError: Temporary failure in name resolution (not found)",
            "TransportError: proxy unavailable (404)",
            "Connection was lost",
            "Connection was lost (404 Not Found)",
            "Connection reset by peer (404)",
            "WebSocket closed unexpectedly (404)",
            "Broken pipe (404)",
            "kex_exchange_identification: Connection closed (404)",
            "keepalive timeout (404)",
            "websocket closed unexpectedly",
        ):
            with self.subTest(msg=msg):
                self.assertTrue(colab_info._is_transient_colab_exec_error(msg))

        for msg in (
            "HTTP 404 Not Found: /api/kernels",
            "404 Client Error: Not Found for url: https://colab.research.google.com/tun/m/unassign",
            "No active sessions found",
            "Runtime already terminated",
            "[colab keepalive] 404 Not Found: /api/kernels",
            "invalid_grant: Token has been expired or revoked",
            "invalid_client: The OAuth client was not found",
            "unauthorized_client: Unauthorized",
            "401 Unauthorized",
            "ProxyError: invalid_grant: Token has been expired or revoked",
            "SSLError invalid_client: The OAuth client was not found",
            "SyntaxError: invalid syntax",
            "",
        ):
            with self.subTest(msg=msg):
                self.assertFalse(colab_info._is_transient_colab_exec_error(msg))

    def _make_keepalive_fixture(self, root: Path, script_body: str) -> tuple[Path, Path]:
        cfg = root / ".config" / "colab-cli"
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "token.json").write_text(
            json.dumps({"refresh_token": "1//valid-refresh-token"}),
            encoding="utf-8",
        )
        (cfg / "colab.log").write_text("", encoding="utf-8")
        (cfg / "sessions.json").write_text(
            json.dumps(
                {
                    "colab-l4": {
                        "name": "colab-l4",
                        "endpoint": "m-s-proxy-test",
                        "status": "active",
                        "accelerator": "L4",
                    }
                }
            ),
            encoding="utf-8",
        )
        fake_colab = root / "colab"
        fake_colab.write_text("#!/usr/bin/env bash\n" + script_body, encoding="utf-8")
        os.chmod(fake_colab, 0o755)
        return cfg, fake_colab

    def test_keepalive_proxy_error_with_404_preserves_telemetry_and_uses_short_backoff(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                "echo \"ProxyError: HTTPSConnectionPool(host='colab.research.google.com', port=443): "
                "Max retries exceeded with url: /api/kernels/abc (Caused by ProxyError('404 Not Found'))\" >&2\n"
                "exit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 1024, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            now_ts = 1_700_000_000.0
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ), mock.patch.object(
                    colab_info.COLAB_AUTH_MANAGER, "mark_auth_error"
                ) as mock_mark:
                    st = ka.tick_once(now=now_ts)
                    mock_mark.assert_not_called()
                    sess = st["sessions"][session_name]
                    self.assertEqual(sess["last_status"], "error", st)
                    self.assertNotIn("已过期", sess["last_error"])
                    self.assertTrue(any("保活临时断连" in ln for ln in st["logs"]), st["logs"])
                    self.assertFalse(any("已过期" in ln for ln in st["logs"]), st["logs"])
                    retry_delay = ka._retry_after[session_name] - now_ts
                    self.assertGreater(retry_delay, 0.0)
                    self.assertLessEqual(retry_delay, 60.0)
                    tel = colab_info.get_cached_colab_telemetry(session_name)
                    self.assertIsNotNone(tel)
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_keepalive_genuine_404_clears_telemetry_and_marks_expired(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                "echo \"HTTP 404 Not Found: /api/kernels/abc\" >&2\nexit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 1024, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            now_ts = 1_700_000_000.0
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ):
                    st = ka.tick_once(now=now_ts)
                    sess = st["sessions"][session_name]
                    self.assertEqual(sess["last_status"], "expired", st)
                    self.assertIn("404", sess["last_error"])
                    self.assertTrue(any("保活检测到实例已过期" in ln for ln in st["logs"]), st["logs"])
                    self.assertGreaterEqual(ka._retry_after[session_name] - now_ts, 300.0)
                    self.assertIsNone(colab_info.get_cached_colab_telemetry(session_name))
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_keepalive_auth_error_containing_404_does_not_fall_through_to_expired(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                "echo \"invalid_client: The OAuth client was not found (404)\" >&2\nexit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 1024, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            now_ts = 1_700_000_000.0
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ), mock.patch.object(
                    colab_info.COLAB_AUTH_MANAGER, "mark_auth_error"
                ) as mock_mark:
                    st = ka.tick_once(now=now_ts)
                    mock_mark.assert_called_once()
                    sess = st["sessions"][session_name]
                    self.assertEqual(sess["last_status"], "error", st)
                    self.assertFalse(any("已过期" in ln for ln in st["logs"]), st["logs"])
                    self.assertLessEqual(ka._retry_after[session_name] - now_ts, 60.0)
                    self.assertIsNotNone(colab_info.get_cached_colab_telemetry(session_name))
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_probe_colab_sessions_retries_on_proxy_404_and_succeeds(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            counter_file = root / "attempt_count"
            payload = json.dumps(
                {
                    "gpu_name": "L4",
                    "gpu_memory_used_mib": 512,
                    "gpu_memory_total_mib": 23034,
                    "gpu_utilization": 10,
                }
            )
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                f"n=0\n"
                f"if [ -f '{counter_file}' ]; then n=$(cat '{counter_file}'); fi\n"
                f"n=$((n + 1))\n"
                f"echo $n > '{counter_file}'\n"
                f"if [ \"$n\" -eq 1 ]; then\n"
                f"  echo \"ProxyError: Max retries exceeded (404 Not Found)\" >&2\n"
                f"  exit 1\n"
                f"fi\n"
                f"echo '__RP_COLAB_TEL__:{payload}'\n"
                f"exit 0\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 256, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ), mock.patch.object(
                    colab_info, "_COLAB_EXEC_TRANSIENT_RETRY_DELAY_SEC", 0.0
                ):
                    res = colab_info.probe_colab_sessions_telemetry(
                        session_name=session_name,
                        config_dir=cfg,
                    )
                    self.assertTrue(res["ok"], res)
                    self.assertEqual(res["probed"], [session_name], res)
                    self.assertEqual(res["errors"], {}, res)
                    self.assertEqual(counter_file.read_text(encoding="utf-8").strip(), "2")
                    tel = colab_info.get_cached_colab_telemetry(session_name)
                    self.assertIsNotNone(tel)
                    self.assertEqual(tel["gpu_memory_used_mib"], 512)
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_probe_colab_sessions_does_not_clear_telemetry_when_proxy_404_persists(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                "echo \"ProxyError: Max retries exceeded (404 Not Found)\" >&2\nexit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 256, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ), mock.patch.object(
                    colab_info, "_COLAB_EXEC_TRANSIENT_RETRY_DELAY_SEC", 0.0
                ):
                    res = colab_info.probe_colab_sessions_telemetry(
                        session_name=session_name,
                        config_dir=cfg,
                    )
                    self.assertFalse(res["ok"], res)
                    self.assertEqual(res["probed"], [], res)
                    self.assertNotIn("已过期", res["errors"][session_name])
                    self.assertIsNotNone(colab_info.get_cached_colab_telemetry(session_name))
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_stop_colab_session_skips_sessions_sync_on_proxy_404(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls_file = root / "calls"
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                f"echo \"$*\" >> '{calls_file}'\n"
                "echo \"ProxyError: Cannot connect to proxy (404 Not Found)\" >&2\n"
                "exit 1\n",
            )
            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info, "resolve_colab_bin", return_value=str(fake_colab)
            ):
                res = colab_info.stop_colab_session("colab-l4", config_dir=cfg)
                self.assertFalse(res["ok"])
                self.assertEqual(res["error_kind"], "transient_network", res)
                calls = calls_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(calls), 1, calls)
                self.assertIn("stop", calls[0])

    def test_stop_colab_session_auth_error_containing_not_found_does_not_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls_file = root / "calls"
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                f"echo \"$*\" >> '{calls_file}'\n"
                "if [ \"$1\" = \"sessions\" ] || [ \"$3\" = \"sessions\" ]; then\n"
                f"  echo '{{}}' > '{root / '.config' / 'colab-cli' / 'sessions.json'}'\n"
                "  exit 0\n"
                "fi\n"
                "echo \"invalid_client: The OAuth client was not found (404)\" >&2\n"
                "exit 1\n",
            )
            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info, "resolve_colab_bin", return_value=str(fake_colab)
            ), mock.patch.object(
                colab_info.COLAB_AUTH_MANAGER, "mark_auth_error"
            ) as mock_mark:
                res = colab_info.stop_colab_session("colab-l4", config_dir=cfg)
                self.assertFalse(res["ok"], res)
                self.assertNotIn("pruned", res)
                self.assertEqual(res["error_kind"], "auth", res)
                mock_mark.assert_called_once()
                calls = calls_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(calls), 1, calls)
                self.assertIn("stop", calls[0])

    def test_keepalive_genuine_404_not_masked_by_transient_log_tail(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                f"cat >> '{root / '.config' / 'colab-cli' / 'colab.log'}' <<'LOGEOF'\n"
                f"{_INCIDENT_SSL_LOG_LINE}"
                "LOGEOF\n"
                "echo \"HTTP 404 Not Found: /api/kernels/abc\" >&2\n"
                "exit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 1024, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            now_ts = 1_700_000_000.0
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ):
                    st = ka.tick_once(now=now_ts)
                    sess = st["sessions"][session_name]
                    self.assertEqual(sess["last_status"], "expired", st)
                    self.assertIn("404", sess["last_error"])
                    self.assertIsNone(colab_info.get_cached_colab_telemetry(session_name))
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_probe_genuine_404_not_masked_by_transient_log_tail(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                f"cat >> '{root / '.config' / 'colab-cli' / 'colab.log'}' <<'LOGEOF'\n"
                f"{_INCIDENT_SSL_LOG_LINE}"
                "LOGEOF\n"
                "echo \"HTTP 404 Not Found: /api/kernels/abc\" >&2\n"
                "exit 1\n",
            )
            colab_info.record_colab_telemetry(
                session_name,
                {"gpu_name": "L4", "gpu_memory_used_mib": 256, "gpu_memory_total_mib": 23034},
                endpoint="m-s-proxy-test",
            )
            try:
                with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                    colab_info, "resolve_colab_bin", return_value=str(fake_colab)
                ), mock.patch.object(
                    colab_info, "resolve_colab_ssh_identity", return_value=None
                ), mock.patch.object(
                    colab_info, "_COLAB_EXEC_TRANSIENT_RETRY_DELAY_SEC", 0.0
                ):
                    res = colab_info.probe_colab_sessions_telemetry(
                        session_name=session_name,
                        config_dir=cfg,
                    )
                    self.assertFalse(res["ok"], res)
                    self.assertIn("已过期或已被释放 (404)", res["errors"][session_name])
                    self.assertIsNone(colab_info.get_cached_colab_telemetry(session_name))
            finally:
                colab_info.clear_colab_telemetry(session_name)

    def test_keepalive_transient_backoff_accumulates_across_ticks(self) -> None:
        session_name = "colab-l4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg, fake_colab = self._make_keepalive_fixture(
                root,
                "echo \"ProxyError: Max retries exceeded (404 Not Found)\" >&2\nexit 1\n",
            )
            ka = colab_info.ColabKeepaliveManager(config_dir=cfg)
            t0 = 1_700_000_000.0
            with mock.patch("pathlib.Path.home", return_value=root), mock.patch.object(
                colab_info, "resolve_colab_bin", return_value=str(fake_colab)
            ), mock.patch.object(
                colab_info, "resolve_colab_ssh_identity", return_value=None
            ):
                ka.tick_once(now=t0)
                fails1 = ka._transient_failures[session_name]
                backoff1 = ka._retry_after[session_name] - t0
                self.assertEqual(fails1, 1)
                self.assertEqual(backoff1, 15.0)

                t1 = t0 + backoff1 + 1.0
                ka.tick_once(now=t1)
                fails2 = ka._transient_failures[session_name]
                backoff2 = ka._retry_after[session_name] - t1
                self.assertEqual(fails2, 2)
                self.assertEqual(backoff2, 30.0)
                self.assertGreater(backoff2, backoff1)

                t2 = t1 + backoff2 + 1.0
                ka.tick_once(now=t2)
                fails3 = ka._transient_failures[session_name]
                backoff3 = ka._retry_after[session_name] - t2
                self.assertEqual(fails3, 3)
                self.assertEqual(backoff3, 60.0)
                self.assertGreater(backoff3, backoff2)


if __name__ == "__main__":
    unittest.main()
