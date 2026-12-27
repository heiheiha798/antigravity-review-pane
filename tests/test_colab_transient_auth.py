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


if __name__ == "__main__":
    unittest.main()
