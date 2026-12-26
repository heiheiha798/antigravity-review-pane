"""Google Colab CLI authentication detection, interactive Pane OAuth2 flow, and error classification."""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from server.colab_setup import (
    COLAB_WRAPPER_MARKER,
    find_colab_binary,
    get_colab_config_dir,
    get_colab_runtime_dir,
    unwrap_colab_wrapper_target,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_AUTH_PROBE_CACHE_TTL_SEC = 30.0
_AUTH_FLOW_TIMEOUT_SEC = 600.0
_AUTH_URL_WAIT_SEC = 5.0

_KEYRING_LOCKED_RE = re.compile(
    r"Failed to unlock the collection|Keyring ['\"]?[^'\"]*['\"]? is locked",
    re.I,
)
_AUTH_DEFINITE_PATTERNS = (
    re.compile(r"To authorize colab-cli", re.I),
    re.compile(r"Enter the authorization code", re.I),
    re.compile(r"No valid default credentials found", re.I),
    re.compile(r"\binvalid_grant\b", re.I),
    re.compile(r"\binvalid_client\b", re.I),
    re.compile(r"\bunauthorized_client\b", re.I),
    re.compile(r"Token has been expired or revoked", re.I),
    re.compile(r"Reauthentication is needed", re.I),
    re.compile(r"RefreshError", re.I),
    re.compile(r"Client OAuth config not found", re.I),
    re.compile(
        r"(?:401\s+(?:Unauthorized|Unauthenticated)|(?:Unauthorized|Unauthenticated)\s*\(?401\)?|Invalid Credentials)",
        re.I,
    ),
)
_EXPIRED_TOKEN_RE = re.compile(
    r"\binvalid_grant\b|\binvalid_client\b|\bunauthorized_client\b|Token has been expired or revoked|Reauthentication is needed|RefreshError",
    re.I,
)
_PERMANENT_AUTH_ERROR_RE = re.compile(
    r"\binvalid_grant\b|\binvalid_client\b|\bunauthorized_client\b|"
    r"Token has been expired or revoked|Reauthentication is needed|"
    r"Client OAuth config not found|No valid default credentials found|"
    r"(?:401\s+(?:Unauthorized|Unauthenticated)|(?:Unauthorized|Unauthenticated)\s*\(?401\)?|Invalid Credentials)",
    re.I,
)
_TRANSIENT_NETWORK_RE = re.compile(
    r"SSLEOFError|SSLError|UNEXPECTED_EOF_WHILE_READING|"
    r"ConnectionError|ConnectionResetError|ConnectionAbortedError|ConnectionRefusedError|"
    r"RemoteDisconnected|NewConnectionError|ProtocolError|ChunkedEncodingError|"
    r"ReadTimeout|ConnectTimeout|TimeoutError|timed out|ProxyError|"
    r"Max retries exceeded|NameResolutionError|Temporary failure in name resolution|"
    r"TransportError|"
    r"(?:HTTP/\S+\s+|status(?:\s+code)?[:=\s]+|\bError\s+)(?:502|503|504)\b|"
    r"\b(?:502|503|504)\s+(?:Bad Gateway|Service Unavailable|Gateway Timeout)\b",
    re.I,
)
_TOKEN_REFRESH_FAIL_RE = re.compile(r"Failed to refresh token:\s*(.+)", re.I)
_NOISE_LINE_PATTERNS = (
    re.compile(r"^\[colab\]\s*Creating session\b", re.I),
    re.compile(r"^Warning:\s*Keyring\b", re.I),
    re.compile(r"^Warning:\s*Could not (?:read|save) the OAuth token from the OS keyring\b", re.I),
    re.compile(r"^Aborted\.?$", re.I),
)
_CAPACITY_MARKER_RE = re.compile(
    r"Allocation refused|Backend rejected|quota|entitlement|capacity|timed out|precondition failed|\b429\b|\b503\b|\b502\b|\b504\b",
    re.I,
)
_PRIORITY_ERROR_RE = re.compile(
    r"\[colab\]|Allocation refused|Backend rejected|quota|entitlement|capacity|timed out|precondition failed|\b429\b|\b503\b|\b502\b|\b504\b|Error:",
    re.I,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_colab_token_path(
    config_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> Path:
    """Return path to the fallback OAuth2 token file.

    Note: upstream `colab_cli.auth.LEGACY_TOKEN_PATH` always resolves
    `~/.config/colab-cli/token.json` regardless of `COLAB_CLI_CONFIG_DIR`.
    When `config_dir` is omitted we match `LEGACY_TOKEN_PATH` directly so
    fallback credentials written here are always picked up by `colab`.
    """
    if config_dir is not None:
        return Path(config_dir).expanduser() / "token.json"
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    return home / ".config" / "colab-cli" / "token.json"


def get_colab_log_path(
    config_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> Path:
    """Return path to `colab.log` (upstream `colab_cli.common.setup_logging` always uses `~/.config/colab-cli/colab.log`)."""
    del config_dir
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    return home / ".config" / "colab-cli" / "colab.log"


def get_colab_log_size(
    config_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
    log_path: Path | None = None,
) -> int:
    """Return current byte size of `colab.log`, or 0 if missing/unreadable."""
    target = Path(log_path).expanduser() if log_path is not None else get_colab_log_path(config_dir, home_dir=home_dir)
    try:
        return int(target.stat().st_size)
    except OSError:
        return 0


def read_colab_log_tail(
    offset: int | None = None,
    *,
    config_dir: Path | None = None,
    home_dir: Path | None = None,
    log_path: Path | None = None,
    max_bytes: int = 32768,
) -> tuple[str, int]:
    """Read newly appended text from `colab.log` since `offset`.

    Handles missing files, log truncation/rotation (`size < offset`), and caps read size.
    Returns `(text, new_offset)`.
    """
    target = Path(log_path).expanduser() if log_path is not None else get_colab_log_path(config_dir, home_dir=home_dir)
    try:
        size = int(target.stat().st_size)
    except OSError:
        return ("", 0)
    if size <= 0:
        return ("", 0)
    cap = max(1, int(max_bytes))
    if offset is None or offset < 0 or size < offset:
        start = max(0, size - cap)
    else:
        start = max(int(offset), size - cap)
    if start >= size:
        return ("", size)
    try:
        with target.open("rb") as fh:
            fh.seek(start)
            data = fh.read(size - start)
        return (data.decode("utf-8", errors="replace"), size)
    except OSError:
        return ("", size)


def has_valid_colab_token(
    config_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> bool:
    """Return True if `token.json` exists and contains a non-empty `refresh_token`."""
    ok, _ = _read_token_file_info(
        get_colab_token_path(config_dir, home_dir=home_dir),
        require_refresh_token=True,
    )
    return ok


def is_transient_refresh_error(text: str) -> bool:
    """Return True when a token-refresh error is a transient TLS/network/proxy glitch."""
    cleaned = _ANSI_RE.sub("", text or "").strip()
    if not cleaned:
        return False
    if _PERMANENT_AUTH_ERROR_RE.search(cleaned):
        return False
    return bool(_TRANSIENT_NETWORK_RE.search(cleaned))


def _extract_last_token_refresh_failure(text: str) -> str:
    matches = _TOKEN_REFRESH_FAIL_RE.findall(_ANSI_RE.sub("", text or ""))
    if not matches:
        return ""
    return str(matches[-1]).strip()


def _read_token_file_info(
    token_path: Path,
    *,
    require_refresh_token: bool = False,
) -> tuple[bool, str]:
    """Inspect a Colab OAuth2 token file and return (is_valid_shape, account_hint)."""
    if not token_path.is_file():
        return (False, "")
    try:
        raw = json.loads(token_path.read_text(encoding="utf-8", errors="ignore") or "{}")
    except Exception:
        return (False, "")
    if not isinstance(raw, dict):
        return (False, "")
    has_refresh = bool(str(raw.get("refresh_token") or "").strip())
    has_access = bool(str(raw.get("token") or "").strip())
    has_creds = has_refresh if require_refresh_token else (has_refresh or has_access)
    if not has_creds:
        return (False, "")
    account = str(raw.get("account") or raw.get("email") or "").strip()
    return (True, account)


def resolve_colab_python(colab_bin: str | None = None) -> str:
    """Resolve the Python interpreter backing the installed `colab` CLI entrypoint."""
    if colab_bin:
        cpath = unwrap_colab_wrapper_target(Path(colab_bin).expanduser())
        try:
            with cpath.open("r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
            if first_line.startswith("#!"):
                shebang = first_line[2:].strip()
                parts = shebang.split()
                if parts:
                    if Path(parts[0]).name == "env" and len(parts) >= 2:
                        cand = Path(parts[1])
                    else:
                        cand = Path(parts[0])
                    if cand.is_file() and os.access(str(cand), os.X_OK):
                        return str(cand)
        except OSError:
            pass
        try:
            resolved = cpath.resolve()
            for sibling in ("python", "python3"):
                cand = resolved.parent / sibling
                if cand.is_file() and os.access(str(cand), os.X_OK):
                    return str(cand)
        except OSError:
            pass

    rdir = get_colab_runtime_dir()
    for cand in (rdir / "venv" / "bin" / "python", rdir / "venv" / "bin" / "python3"):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return ""


_NULL_KEYRING_BACKENDS = frozenset(
    {
        "keyring.backends.null.keyring",
        "keyring.backends.null",
        "null.keyring",
        "null",
    }
)


def _is_null_keyring_backend(value: str | None) -> bool:
    return (value or "").strip().lower() in _NULL_KEYRING_BACKENDS


def _render_colab_wrapper(target_bin: Path) -> str:
    quoted = shlex.quote(str(target_bin))
    if not (quoted.startswith("'") and quoted.endswith("'")):
        quoted = "'" + str(target_bin).replace("'", "'\\''") + "'"
    return (
        "#!/usr/bin/env bash\n"
        f"# Managed by Antigravity Review Pane ({COLAB_WRAPPER_MARKER})\n"
        "# Guards ~/.config/colab-cli/token.json against silent deletion by keyring.backends.null.Keyring\n"
        "# and avoids 30s locked-keyring D-Bus waits when token.json fallback is active.\n"
        f"TARGET_BIN={quoted}\n"
        'TOKEN_FILE="${HOME}/.config/colab-cli/token.json"\n'
        'if [ -f "$TOKEN_FILE" ]; then\n'
        '  case "${PYTHON_KEYRING_BACKEND:-}" in\n'
        '    ""|keyring.backends.null.Keyring|keyring.backends.null.keyring|keyring.backends.null|null.Keyring|null.keyring|null)\n'
        '      export PYTHON_KEYRING_BACKEND="keyring.backends.fail.Keyring"\n'
        "      ;;\n"
        "  esac\n"
        "fi\n"
        'exec "$TARGET_BIN" "$@"\n'
    )


def ensure_colab_bin_wrapper(runtime_dir: Path | None = None) -> bool:
    """Upgrade a bare symlink (or older managed wrapper) at <runtime_dir>/bin/colab into our guarded wrapper.

    Returns True if the wrapper is present/upgraded, False if no safe target was found.
    Never overwrites a non-symlink unmanaged executable file.
    """
    rdir = get_colab_runtime_dir(runtime_dir)
    wrapper_path = rdir / "bin" / "colab"
    if not wrapper_path.exists() and not wrapper_path.is_symlink():
        return False

    is_symlink = wrapper_path.is_symlink()
    is_managed_wrapper = False
    if not is_symlink and wrapper_path.is_file():
        try:
            head = wrapper_path.read_bytes()[:2048].decode("utf-8", errors="ignore")
            is_managed_wrapper = COLAB_WRAPPER_MARKER in head
        except OSError:
            return False
        if not is_managed_wrapper:
            return False

    target = unwrap_colab_wrapper_target(wrapper_path)
    if not target.is_file() or not os.access(str(target), os.X_OK):
        return False
    try:
        if not is_symlink and target.resolve() == wrapper_path.resolve():
            return False
    except OSError:
        return False
    if str(target) == str(wrapper_path):
        return False

    desired = _render_colab_wrapper(target)
    if is_managed_wrapper:
        try:
            if wrapper_path.read_text(encoding="utf-8", errors="ignore") == desired:
                return True
        except OSError:
            pass

    wrapper_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = wrapper_path.parent / f".colab.wrapper.{os.getpid()}.tmp"
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o755)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(desired)
        except Exception:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass
            raise
        os.chmod(str(tmp_path), 0o755)
        os.replace(str(tmp_path), str(wrapper_path))
        return True
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return False


def build_colab_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    config_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, str]:
    """Build subprocess env for `colab` CLI calls.

    When ~/.config/colab-cli/token.json exists (headless Linux fallback where GNOME Keyring
    is locked), pin PYTHON_KEYRING_BACKEND to keyring.backends.fail.Keyring whenever it is
    unset or set to `null.Keyring` (whose silent no-op `set_password()` causes colab_cli to
    delete token.json!).
    """
    env = dict(os.environ if base_env is None else base_env)
    env["NO_COLOR"] = "1"
    cur_backend = env.get("PYTHON_KEYRING_BACKEND", "")
    if not cur_backend or _is_null_keyring_backend(cur_backend):
        token_path = get_colab_token_path(config_dir, home_dir=home_dir)
        # Gate on mere existence (not valid JSON) so even a corrupt/partial token.json
        # avoids a 30s D-Bus keyring unlock hang before colab_cli cleans it up.
        if token_path.is_file():
            env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
    return env


def classify_colab_error(
    stdout: str,
    stderr: str,
    rc: int,
    *,
    log_tail: str = "",
    has_valid_token: bool | None = None,
) -> dict[str, str]:
    """Classify a failed `colab` CLI invocation into `auth`, `transient_network`, or `capacity`."""
    clean_err = _ANSI_RE.sub("", stderr or "")
    clean_out = _ANSI_RE.sub("", stdout or "")
    clean_log = _ANSI_RE.sub("", log_tail or "")
    combined = (clean_err + "\n" + clean_out).strip()
    combined_with_log = (combined + "\n" + clean_log).strip() if clean_log else combined

    is_keyring_locked = bool(_KEYRING_LOCKED_RE.search(combined))
    # Genuine revocation / permanent OAuth errors ALWAYS fail closed to `auth`,
    # even if a transient network glitch also appeared in stdout/stderr/log_tail.
    is_permanent_auth = bool(_PERMANENT_AUTH_ERROR_RE.search(combined_with_log))

    if not is_permanent_auth:
        direct_refresh_err = _extract_last_token_refresh_failure(combined)
        log_refresh_err = _extract_last_token_refresh_failure(clean_log) if clean_log else ""

        # Direct stderr/stdout refresh error only occurs when colab_cli already loaded a
        # token with a refresh_token; respect explicit has_valid_token=False to fail closed.
        transient_reason = ""
        if direct_refresh_err:
            # Never fall back to shared colab.log when this invocation directly printed
            # its own non-transient refresh error.
            if is_transient_refresh_error(direct_refresh_err) and has_valid_token is not False:
                transient_reason = direct_refresh_err
        elif log_refresh_err and is_transient_refresh_error(log_refresh_err) and has_valid_token is True:
            transient_reason = log_refresh_err

        if transient_reason:
            detail_src = (f"Failed to refresh token: {transient_reason}\n" + combined).strip()
            return {
                "kind": "transient_network",
                "summary": (
                    "Colab Token 刷新时遇到临时网络/SSL 错误（本地凭据仍有效）："
                    f"{transient_reason[:140]}"
                ),
                "detail": detail_src[:400],
                "keyring_locked": "1" if is_keyring_locked else "",
            }

    is_auth_fail = any(pat.search(combined) for pat in _AUTH_DEFINITE_PATTERNS) or is_permanent_auth
    has_capacity_marker = bool(_CAPACITY_MARKER_RE.search(combined))

    # Standalone keyring-locked failure without any allocation/capacity signal is an auth failure.
    if is_auth_fail or (is_keyring_locked and not has_capacity_marker):
        if _EXPIRED_TOKEN_RE.search(combined_with_log):
            summary = "Colab 登录凭据已失效或被撤销，请点击「重新授权」完成认证"
        elif re.search(r"No valid default credentials found", combined_with_log, re.I):
            summary = "未检测到有效的 Colab ADC 凭据，请先完成授权登录"
        elif is_keyring_locked:
            summary = "Colab 尚未完成授权（且系统 Keyring 已锁定），请点击「Colab 授权登录」完成认证"
        else:
            summary = "Colab 尚未完成 Google OAuth2 授权，请点击「Colab 授权登录」完成认证"
        return {
            "kind": "auth",
            "summary": summary,
            "detail": combined[:400],
            "keyring_locked": "1" if is_keyring_locked else "",
        }

    # Capacity / quota / transient runtime error: pick the most meaningful error line
    err_lines = [ln.strip() for ln in clean_err.splitlines() if ln.strip()]
    out_lines = [ln.strip() for ln in clean_out.splitlines() if ln.strip()]
    all_lines = err_lines + out_lines
    filtered = [
        ln for ln in all_lines if not any(pat.search(ln) for pat in _NOISE_LINE_PATTERNS)
    ]

    summary = ""
    for ln in reversed(filtered):
        if _PRIORITY_ERROR_RE.search(ln):
            summary = ln
            break
    if not summary and filtered:
        summary = filtered[-1]
    if not summary and all_lines:
        summary = all_lines[-1]
    if not summary:
        summary = f"exit={rc}"

    return {
        "kind": "capacity",
        "summary": summary[:220],
        "detail": combined[:400],
        "keyring_locked": "1" if is_keyring_locked else "",
    }


_KEYRING_PROBE_SCRIPT = r"""
import json, sys

out = {"keyring_locked": False, "keyring_has_token": False, "error": ""}
try:
    import keyring
    from keyring.backends import chainer

    kr = keyring.get_keyring()
    primary = kr.backends[0] if isinstance(kr, chainer.ChainerBackend) and kr.backends else kr
    if sys.platform == "linux":
        try:
            from contextlib import closing
            from keyring.backends import SecretService
            import secretstorage

            if isinstance(primary, SecretService.Keyring):
                with closing(secretstorage.dbus_init()) as bus:
                    cpath = getattr(primary, "preferred_collection", None)
                    col = secretstorage.Collection(bus, cpath) if cpath else secretstorage.Collection(bus)
                    if col.is_locked():
                        out["keyring_locked"] = True
                        print(json.dumps(out))
                        sys.exit(0)
        except Exception:
            pass

    val = keyring.get_password("google-colab-cli", "oauth_token")
    out["keyring_has_token"] = bool(val)
except Exception as exc:
    out["error"] = str(exc)[:200]
print(json.dumps(out))
"""


_OAUTH_HELPER_SCRIPT = r"""
import json, os, sys
from importlib import resources
from pathlib import Path

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

def is_linux_keyring_locked():
    if sys.platform != "linux":
        return False
    try:
        from contextlib import closing
        import keyring
        from keyring.backends import SecretService, chainer
        import secretstorage

        kr = keyring.get_keyring()
        primary = kr.backends[0] if isinstance(kr, chainer.ChainerBackend) and kr.backends else kr
        if not isinstance(primary, SecretService.Keyring):
            return False
        with closing(secretstorage.dbus_init()) as bus:
            cpath = getattr(primary, "preferred_collection", None)
            col = secretstorage.Collection(bus, cpath) if cpath else secretstorage.Collection(bus)
            return bool(col.is_locked())
    except Exception:
        return False

def save_token_file(token_path: Path, payload: str):
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = token_path.parent / (token_path.name + f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.chmod(str(tmp), 0o600)
        os.replace(str(tmp), str(token_path))
    except Exception:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise

try:
    from colab_cli import auth as colab_auth
    from google_auth_oauthlib.flow import InstalledAppFlow

    config_path = os.path.expanduser(os.environ.get("COLAB_CLIENT_OAUTH_CONFIG", "~/.colab-cli-oauth-config.json"))
    client_config = None
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            client_config = json.load(f)
    else:
        cfg_res = resources.files("colab_cli").joinpath("oauth_config.json")
        if cfg_res.is_file():
            client_config = json.loads(cfg_res.read_text(encoding="utf-8"))

    if not client_config:
        emit({"event": "error", "error": "未找到 Colab OAuth client config"})
        sys.exit(1)

    flow = InstalledAppFlow.from_client_config(client_config, colab_auth.PUBLIC_SCOPES)
    flow.redirect_uri = colab_auth.REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    emit({"event": "auth_url", "url": auth_url})

    code_line = sys.stdin.readline()
    code = (code_line or "").strip()
    if not code:
        emit({"event": "cancelled"})
        sys.exit(0)

    flow.oauth2session.scope = None
    token = flow.fetch_token(code=code)
    flow.oauth2session.scope = token.get("scope")
    creds = flow.credentials
    token_json = creds.to_json()

    def is_null_or_fail_keyring():
        try:
            import keyring
            from keyring.backends import chainer, fail, null
            kr = keyring.get_keyring()
            primary = kr.backends[0] if isinstance(kr, chainer.ChainerBackend) and kr.backends else kr
            return isinstance(primary, (null.Keyring, fail.Keyring))
        except Exception:
            return False

    token_path = Path(os.environ.get("COLAB_TOKEN_PATH", colab_auth.LEGACY_TOKEN_PATH)).expanduser()
    storage = ""
    warning = ""
    keyring_locked = is_linux_keyring_locked()
    keyring_unusable = is_null_or_fail_keyring()

    if not keyring_locked and not keyring_unusable:
        try:
            colab_auth._save_token_to_keyring(token_json)
            storage = "keyring"
            try:
                if token_path.exists():
                    token_path.unlink()
            except OSError as rm_exc:
                warning = f"凭据已写入系统 Keyring，但清理旧文件 {token_path} 失败（{rm_exc}）"
        except Exception as exc:
            warning = f"系统 Keyring 写入失败（{exc}），已自动回退至本地凭据文件"
    elif keyring_locked:
        warning = "系统 Keyring 已锁定（无桌面/SSH 环境常见），已自动保存至本机 0600 凭据文件"
    else:
        warning = "当前 Keyring 后端不可持久化，已自动保存至本机 0600 凭据文件"

    if not storage:
        save_token_file(token_path, token_json)
        storage = "token_file"

    account = ""
    try:
        from google.auth.transport.requests import AuthorizedSession
        sess = AuthorizedSession(creds)
        resp = sess.get("https://www.googleapis.com/oauth2/v3/userinfo", timeout=8)
        if resp.status_code == 200:
            info = resp.json()
            account = str(info.get("email") or "").strip()
    except Exception:
        pass

    emit({
        "event": "ok",
        "storage": storage,
        "token_path": str(token_path) if storage == "token_file" else "",
        "keyring_locked": keyring_locked,
        "account": account,
        "warning": warning,
    })
except Exception as exc:
    emit({"event": "error", "error": str(exc)[:300] or exc.__class__.__name__})
    sys.exit(1)
"""


def _probe_keyring_via_python(python_bin: str) -> dict[str, Any]:
    if not python_bin:
        return {"keyring_locked": False, "keyring_has_token": False, "error": ""}
    try:
        proc = subprocess.run(
            [python_bin, "-c", _KEYRING_PROBE_SCRIPT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3.5,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        if raw:
            last = raw.splitlines()[-1]
            parsed = json.loads(last)
            if isinstance(parsed, dict):
                return {
                    "keyring_locked": bool(parsed.get("keyring_locked")),
                    "keyring_has_token": bool(parsed.get("keyring_has_token")),
                    "error": str(parsed.get("error") or ""),
                }
    except Exception as exc:
        return {"keyring_locked": False, "keyring_has_token": False, "error": str(exc)[:160]}
    return {"keyring_locked": False, "keyring_has_token": False, "error": ""}


def detect_colab_auth_status(
    *,
    runtime_dir: Path | None = None,
    config_dir: Path | None = None,
    home_dir: Path | None = None,
    probe_keyring: bool = True,
) -> dict[str, Any]:
    """Detect whether Google Colab CLI has usable saved credentials."""
    rdir = get_colab_runtime_dir(runtime_dir)
    colab_bin, _ = find_colab_binary(rdir, home_dir=home_dir)
    installed = bool(colab_bin)
    token_path = get_colab_token_path(config_dir, home_dir=home_dir)

    token_file_valid, file_account = _read_token_file_info(token_path)

    adc_env = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    adc_default = home / ".config" / "gcloud" / "application_default_credentials.json"
    has_adc = bool((adc_env and Path(adc_env).expanduser().is_file()) or adc_default.is_file())

    keyring_locked = False
    keyring_has_token = False
    if installed and not token_file_valid and probe_keyring:
        py_bin = resolve_colab_python(colab_bin)
        kr = _probe_keyring_via_python(py_bin)
        keyring_locked = bool(kr.get("keyring_locked"))
        keyring_has_token = bool(kr.get("keyring_has_token"))

    authenticated = token_file_valid or keyring_has_token
    if token_file_valid:
        storage = "token_file"
    elif keyring_has_token:
        storage = "keyring"
    else:
        storage = ""

    return {
        "installed": installed,
        "authenticated": authenticated,
        "storage": storage,
        "token_path": str(token_path) if token_file_valid else "",
        "keyring_locked": keyring_locked,
        "has_adc": has_adc,
        "account": file_account,
    }


class ColabAuthManager:
    """Thread-safe controller for detecting and running interactive in-Pane Google Colab OAuth2."""

    def __init__(
        self,
        *,
        runtime_dir: Path | None = None,
        config_dir: Path | None = None,
        home_dir: Path | None = None,
        auth_timeout_sec: float = _AUTH_FLOW_TIMEOUT_SEC,
        exchange_wait_sec: float = 15.0,
    ) -> None:
        self._lock = threading.Lock()
        self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self._config_dir = Path(config_dir) if config_dir is not None else None
        self._home_dir = Path(home_dir) if home_dir is not None else None
        self._auth_timeout_sec = max(0.5, float(auth_timeout_sec))
        self._exchange_wait_sec = max(0.2, float(exchange_wait_sec))
        self._proc: subprocess.Popen[str] | None = None
        self._timer: threading.Timer | None = None
        self._thread: threading.Thread | None = None
        self._url_ready_event = threading.Event()
        self._cached_probe: tuple[float, dict[str, Any]] | None = None
        self._probing_bg = False

        self._auth_state = "idle"  # idle | starting | waiting_code | exchanging | authenticated | error
        self._auth_url = ""
        self._auth_message = ""
        self._auth_error = ""
        self._auth_warning = ""
        self._account = ""
        self._usage_summary = ""
        self._updated_at = ""

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_probe = None

    def _fast_probe(self) -> dict[str, Any]:
        return detect_colab_auth_status(
            runtime_dir=self._runtime_dir,
            config_dir=self._config_dir,
            home_dir=self._home_dir,
            probe_keyring=False,
        )

    def _probe(
        self,
        *,
        force: bool = False,
        blocking: bool = False,
        on_ready: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            cached = self._cached_probe
        if not force and cached is not None and (now - cached[0]) < _AUTH_PROBE_CACHE_TTL_SEC:
            # Re-verify token_path existence outside the lock so manual edits reflect immediately
            snap = dict(cached[1])
            token_path = get_colab_token_path(self._config_dir, home_dir=self._home_dir)
            file_ok, file_acct = _read_token_file_info(token_path)
            if file_ok and snap.get("storage") != "token_file":
                snap["authenticated"] = True
                snap["storage"] = "token_file"
                snap["token_path"] = str(token_path)
                if file_acct:
                    snap["account"] = file_acct
            elif not file_ok and snap.get("storage") == "token_file":
                snap["authenticated"] = False
                snap["storage"] = ""
                snap["token_path"] = ""
            return snap

        if not blocking:
            fast = self._fast_probe()
            if fast["authenticated"] or not fast["installed"]:
                with self._lock:
                    self._cached_probe = (time.monotonic(), dict(fast))
                return fast
            should_spawn = False
            with self._lock:
                if not self._probing_bg:
                    self._probing_bg = True
                    should_spawn = True
                latest_cached = self._cached_probe
            if should_spawn:

                def _bg() -> None:
                    try:
                        full = detect_colab_auth_status(
                            runtime_dir=self._runtime_dir,
                            config_dir=self._config_dir,
                            home_dir=self._home_dir,
                            probe_keyring=True,
                        )
                        with self._lock:
                            self._cached_probe = (time.monotonic(), dict(full))
                    finally:
                        with self._lock:
                            self._probing_bg = False
                        if on_ready:
                            on_ready()

                threading.Thread(target=_bg, name="review-pane-colab-auth-probe", daemon=True).start()
            return dict(latest_cached[1]) if latest_cached is not None else fast

        full = detect_colab_auth_status(
            runtime_dir=self._runtime_dir,
            config_dir=self._config_dir,
            home_dir=self._home_dir,
            probe_keyring=True,
        )
        with self._lock:
            self._cached_probe = (time.monotonic(), dict(full))
        return full

    def get_state(
        self,
        *,
        force: bool = False,
        blocking: bool = False,
        on_ready: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        probed = self._probe(force=force, blocking=blocking, on_ready=on_ready)
        with self._lock:
            probed.update(
                {
                    "auth_state": self._auth_state,
                    "auth_url": self._auth_url,
                    "auth_message": self._auth_message,
                    "auth_error": self._auth_error,
                    "auth_warning": self._auth_warning,
                    "account": self._account or probed.get("account") or "",
                    "usage_summary": self._usage_summary,
                    "updated_at": self._updated_at,
                }
            )
        return probed

    def mark_auth_error(
        self,
        message: str,
        *,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        with self._lock:
            self._cached_probe = None
            if self._auth_state not in ("starting", "waiting_code", "exchanging"):
                self._auth_state = "error"
                self._auth_error = message
                self._auth_message = message
                self._updated_at = _utc_now_iso()
        if on_change:
            on_change()

    def _cancel_timer_locked(self) -> None:
        timer = self._timer
        self._timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _terminate_proc(self, proc: subprocess.Popen[str] | None) -> None:
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
            else:
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        except OSError:
            pass

    def _on_auth_timeout(
        self,
        proc: subprocess.Popen[str],
        url_ready: threading.Event,
        on_change: Callable[[], None] | None,
    ) -> None:
        timed_out = False
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._cancel_timer_locked()
                if self._auth_state in ("starting", "waiting_code", "exchanging"):
                    self._auth_state = "error"
                    self._auth_url = ""
                    self._auth_error = f"授权流程超时（>{int(self._auth_timeout_sec)}s），请重新获取授权链接"
                    self._auth_message = self._auth_error
                    self._updated_at = _utc_now_iso()
                    timed_out = True
        if timed_out:
            self._terminate_proc(proc)
            url_ready.set()
            if on_change:
                on_change()

    def start_auth(self, *, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        rdir = get_colab_runtime_dir(self._runtime_dir)
        colab_bin, _ = find_colab_binary(rdir, home_dir=self._home_dir)
        if not colab_bin:
            err = "尚未安装 Google Colab CLI，请先完成第 1 步「安装 Colab CLI」"
            with self._lock:
                self._auth_state = "error"
                self._auth_error = err
                self._auth_message = err
                self._auth_url = ""
                self._updated_at = _utc_now_iso()
            if on_change:
                on_change()
            return {"ok": False, "error": err, "state": self.get_state(force=False)}

        py_bin = resolve_colab_python(colab_bin)
        if not py_bin:
            err = f"未找到 Colab CLI 对应的 Python 解释器（{colab_bin}），请尝试重装 Colab CLI"
            with self._lock:
                self._auth_state = "error"
                self._auth_error = err
                self._auth_message = err
                self._auth_url = ""
                self._updated_at = _utc_now_iso()
            if on_change:
                on_change()
            return {"ok": False, "error": err, "state": self.get_state(force=False)}

        old_proc: subprocess.Popen[str] | None = None
        url_ready = threading.Event()
        with self._lock:
            old_proc = self._proc
            self._proc = None
            self._cancel_timer_locked()
            self._url_ready_event = url_ready
            self._auth_state = "starting"
            self._auth_url = ""
            self._auth_error = ""
            self._auth_warning = ""
            self._auth_message = "正在生成 Google OAuth2 授权链接..."
            self._updated_at = _utc_now_iso()

        self._terminate_proc(old_proc)
        if on_change:
            on_change()

        env = dict(os.environ)
        env["NO_COLOR"] = "1"
        env["COLAB_TOKEN_PATH"] = str(get_colab_token_path(self._config_dir, home_dir=self._home_dir))
        if _is_null_keyring_backend(env.get("PYTHON_KEYRING_BACKEND")):
            env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
        if self._home_dir is not None:
            env["HOME"] = str(self._home_dir)

        try:
            proc = subprocess.Popen(
                [py_bin, "-u", "-c", _OAUTH_HELPER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
        except Exception as exc:
            err = f"启动授权进程失败：{exc}"
            with self._lock:
                self._auth_state = "error"
                self._auth_error = err
                self._auth_message = err
                self._updated_at = _utc_now_iso()
            if on_change:
                on_change()
            return {"ok": False, "error": err, "state": self.get_state(force=False)}

        timer = threading.Timer(
            self._auth_timeout_sec,
            self._on_auth_timeout,
            args=(proc, url_ready, on_change),
        )
        timer.daemon = True

        with self._lock:
            self._proc = proc
            self._timer = timer
            t = threading.Thread(
                target=self._watch_auth_proc,
                args=(proc, colab_bin, url_ready, on_change),
                name="review-pane-colab-auth-flow",
                daemon=True,
            )
            self._thread = t
            timer.start()
            t.start()

        # Wait briefly so the initial HTTP response already carries auth_url
        url_ready.wait(timeout=min(_AUTH_URL_WAIT_SEC, self._auth_timeout_sec))
        st = self.get_state(force=False)
        if st.get("auth_state") == "error":
            return {"ok": False, "error": st.get("auth_error") or "生成授权链接失败", "state": st}
        if st.get("auth_state") == "starting" and not st.get("auth_url"):
            return {"ok": True, "pending": True, "state": st}
        return {"ok": True, "pending": False, "state": st}

    def _watch_auth_proc(
        self,
        proc: subprocess.Popen[str],
        colab_bin: str,
        url_ready: threading.Event,
        on_change: Callable[[], None] | None,
    ) -> None:
        assert proc.stdout is not None
        final_seen = False
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if not isinstance(ev, dict):
                    continue
                kind = str(ev.get("event") or "")
                if kind == "auth_url":
                    url = str(ev.get("url") or "").strip()
                    with self._lock:
                        if self._proc is not proc:
                            return
                        self._auth_url = url
                        self._auth_state = "waiting_code"
                        self._auth_message = "请复制下方链接到浏览器登录 Google 账号，授权后将授权码粘贴回此处提交"
                        self._auth_error = ""
                        self._updated_at = _utc_now_iso()
                    url_ready.set()
                    if on_change:
                        on_change()
                elif kind == "ok":
                    final_seen = True
                    storage = str(ev.get("storage") or "")
                    account = str(ev.get("account") or "")
                    warning = str(ev.get("warning") or "")
                    if storage == "token_file":
                        try:
                            ensure_colab_bin_wrapper(self._runtime_dir)
                        except Exception:
                            pass
                    usage_summary = self._probe_usage_summary(colab_bin)
                    with self._lock:
                        if self._proc is not proc:
                            return
                        self._proc = None
                        self._cancel_timer_locked()
                        self._auth_state = "authenticated"
                        self._auth_url = ""
                        self._auth_error = ""
                        self._auth_warning = warning
                        self._account = account
                        self._usage_summary = usage_summary
                        self._auth_message = (
                            f"Colab 授权完成{f'（{account}）' if account else ''}"
                            + (" · 已保存至本地 0600 凭据文件" if storage == "token_file" else " · 已保存至系统 Keyring")
                        )
                        self._updated_at = _utc_now_iso()
                        self._cached_probe = None
                    url_ready.set()
                    if on_change:
                        on_change()
                elif kind == "cancelled":
                    final_seen = True
                    with self._lock:
                        if self._proc is not proc:
                            return
                        self._proc = None
                        self._cancel_timer_locked()
                        self._auth_state = "idle"
                        self._auth_url = ""
                        self._auth_message = "已取消授权流程"
                        self._updated_at = _utc_now_iso()
                    url_ready.set()
                    if on_change:
                        on_change()
                elif kind == "error":
                    final_seen = True
                    err = str(ev.get("error") or "授权失败").strip()
                    with self._lock:
                        if self._proc is not proc:
                            return
                        self._proc = None
                        self._cancel_timer_locked()
                        self._auth_state = "error"
                        self._auth_url = ""
                        self._auth_error = err
                        self._auth_message = f"授权失败：{err}"
                        self._updated_at = _utc_now_iso()
                    url_ready.set()
                    if on_change:
                        on_change()
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            # Ensure the child process is bounded and reaped before draining stderr so cleanup never hangs.
            try:
                rc = proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._terminate_proc(proc)
                rc = proc.returncode if proc.returncode is not None else -1
            except Exception:
                rc = -1
            stderr_text = ""
            try:
                if proc.stderr:
                    stderr_text = proc.stderr.read() or ""
                    proc.stderr.close()
            except Exception:
                pass

            changed = False
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._cancel_timer_locked()
                    if not final_seen and self._auth_state in ("starting", "waiting_code", "exchanging"):
                        clean_err = _ANSI_RE.sub("", stderr_text).strip()
                        msg = clean_err.splitlines()[-1][:240] if clean_err else f"授权进程异常退出 (exit={rc})"
                        self._auth_state = "error"
                        self._auth_url = ""
                        self._auth_error = msg
                        self._auth_message = f"授权失败：{msg}"
                        self._updated_at = _utc_now_iso()
                        changed = True
            url_ready.set()
            if changed and on_change:
                on_change()

    def _probe_usage_summary(self, colab_bin: str) -> str:
        try:
            env = build_colab_subprocess_env(config_dir=self._config_dir, home_dir=self._home_dir)
            if self._home_dir is not None:
                env["HOME"] = str(self._home_dir)
            proc = subprocess.run(
                [colab_bin, "usage"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                timeout=15.0,
                check=False,
            )
            if proc.returncode == 0:
                out = _ANSI_RE.sub("", (proc.stdout or "").strip())
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                return " · ".join(lines[:3])[:200]
        except Exception:
            pass
        return ""

    def submit_code(self, code: str, *, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        cleaned = (code or "").strip()
        if not cleaned:
            return {"ok": False, "error": "请先粘贴浏览器返回的授权码"}

        invalid_flow = False
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or self._auth_state != "waiting_code":
                invalid_flow = True
            else:
                self._auth_state = "exchanging"
                self._auth_message = "正在验证授权码并保存凭据..."
                self._auth_error = ""
                self._updated_at = _utc_now_iso()

        if invalid_flow:
            return {
                "ok": False,
                "error": "当前没有等待中的授权流程，请先点击「Colab 授权登录」获取链接",
                "state": self.get_state(force=False),
            }

        if on_change:
            on_change()

        try:
            assert proc.stdin is not None
            proc.stdin.write(cleaned + "\n")
            proc.stdin.flush()
            proc.stdin.close()
        except Exception as exc:
            err = f"提交授权码失败：{exc}"
            self._terminate_proc(proc)
            changed = False
            with self._lock:
                if self._proc is proc:
                    self._auth_state = "error"
                    self._auth_error = err
                    self._auth_message = err
                    self._proc = None
                    self._cancel_timer_locked()
                    self._updated_at = _utc_now_iso()
                    changed = True
            if changed and on_change:
                on_change()
            return {"ok": False, "error": err, "state": self.get_state(force=False)}

        # Wait briefly for token exchange to finish so UI gets direct feedback
        deadline = time.monotonic() + self._exchange_wait_sec
        while time.monotonic() < deadline:
            with self._lock:
                st_name = self._auth_state
            if st_name != "exchanging":
                break
            time.sleep(0.1)

        st = self.get_state(force=True, blocking=True)
        if st.get("auth_state") == "error":
            return {"ok": False, "error": st.get("auth_error") or "授权码验证失败", "state": st}
        if st.get("auth_state") == "exchanging":
            return {"ok": True, "pending": True, "state": st}
        if st.get("auth_state") != "authenticated" and not st.get("authenticated"):
            return {"ok": False, "error": st.get("auth_error") or "授权流程已中断，请重试", "state": st}
        return {"ok": True, "pending": False, "state": st}

    def cancel_auth(self, *, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._cancel_timer_locked()
            self._auth_state = "idle"
            self._auth_url = ""
            self._auth_error = ""
            self._auth_message = ""
            self._updated_at = _utc_now_iso()
        self._terminate_proc(proc)
        if on_change:
            on_change()
        return {"ok": True, "state": self.get_state(force=False)}

    def logout(self, *, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._cancel_timer_locked()
        self._terminate_proc(proc)

        token_path = get_colab_token_path(self._config_dir, home_dir=self._home_dir)
        removed_file = False
        try:
            if token_path.exists():
                token_path.unlink()
                removed_file = True
        except OSError:
            pass

        # Also attempt to clear OS keyring if unlocked; warn explicitly if locked.
        keyring_warning = ""
        rdir = get_colab_runtime_dir(self._runtime_dir)
        colab_bin, _ = find_colab_binary(rdir, home_dir=self._home_dir)
        if colab_bin:
            py_bin = resolve_colab_python(colab_bin)
            kr = _probe_keyring_via_python(py_bin)
            if kr.get("keyring_locked"):
                keyring_warning = (
                    "系统 Keyring 当前已锁定，无法检查或清理其中的旧凭据；"
                    "若解锁后仍残留旧凭据，可在终端执行 colab logout。"
                )
            elif kr.get("keyring_has_token"):
                try:
                    env = dict(os.environ)
                    env["NO_COLOR"] = "1"
                    if self._home_dir is not None:
                        env["HOME"] = str(self._home_dir)
                    subprocess.run(
                        [colab_bin, "logout"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=10.0,
                        check=False,
                    )
                except Exception:
                    pass

        with self._lock:
            self._auth_state = "idle"
            self._auth_url = ""
            self._auth_error = ""
            self._auth_warning = keyring_warning
            self._account = ""
            self._usage_summary = ""
            self._auth_message = "已清除 Colab 授权凭据" if removed_file else "已退出 Colab 登录"
            self._updated_at = _utc_now_iso()
            self._cached_probe = None

        if on_change:
            on_change()
        return {"ok": True, "warning": keyring_warning, "state": self.get_state(force=True, blocking=True)}


COLAB_AUTH_MANAGER = ColabAuthManager()
