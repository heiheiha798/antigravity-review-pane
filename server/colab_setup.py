"""Google Colab CLI (google-colab-cli) runtime detection and background one-click setup."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SETUP_SCRIPT = ROOT_DIR / "bin" / "setup-colab"

_COLAB_VERSION_CACHE: dict[tuple[str, int], str] = {}
_COLAB_VERSION_CACHE_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_colab_runtime_dir(runtime_dir: Path | None = None) -> Path:
    if runtime_dir is not None:
        return Path(runtime_dir).expanduser()
    override = os.environ.get("COLAB_RUNTIME_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir).expanduser() / "colab-runtime"
    app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
    base = Path(app_data).expanduser() if app_data else (Path.home() / ".gemini" / "antigravity")
    return base / "plugin_data" / "review-pane" / "colab-runtime"


def get_colab_config_dir(config_dir: Path | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir).expanduser()
    override = os.environ.get("COLAB_CLI_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "colab-cli"


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(str(path), os.X_OK)
    except OSError:
        return False


COLAB_WRAPPER_MARKER = "colab-wrapper-v1"


def unwrap_colab_wrapper_target(colab_path: Path) -> Path:
    """If colab_path is our managed shell wrapper, return its underlying TARGET_BIN path."""
    try:
        resolved = colab_path.resolve()
        if not resolved.is_file():
            return resolved
        head = resolved.read_bytes()[:2048].decode("utf-8", errors="ignore")
        if COLAB_WRAPPER_MARKER not in head:
            return resolved
        for line in head.splitlines():
            stripped = line.strip()
            if stripped.startswith("TARGET_BIN="):
                raw_val = stripped[len("TARGET_BIN=") :].strip()
                parts = shlex.split(raw_val)
                if parts:
                    target = Path(parts[0]).expanduser()
                    if target.is_file() and target.resolve() != resolved:
                        return target.resolve()
                break
        return resolved
    except Exception:
        try:
            return colab_path.resolve()
        except Exception:
            return colab_path


def _read_version_from_venv_metadata(colab_path: Path) -> str:
    """Fast stdlib-only check for google_colab_cli dist-info METADATA inside the same venv."""
    try:
        resolved = unwrap_colab_wrapper_target(colab_path)
        venv_root = resolved.parent.parent
        lib_dir = venv_root / "lib"
        if not lib_dir.is_dir():
            return ""
        for meta in lib_dir.glob("python*/site-packages/google_colab_cli-*.dist-info/METADATA"):
            text = meta.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^Version:\s*([^\r\n]+)$", text, re.MULTILINE)
            if m:
                return m.group(1).strip()
    except Exception:
        pass
    return ""


def _probe_colab_version(colab_path: Path) -> str:
    try:
        resolved = str(colab_path.resolve())
        mtime_ns = colab_path.stat().st_mtime_ns
    except OSError:
        return ""

    cache_key = (resolved, mtime_ns)
    with _COLAB_VERSION_CACHE_LOCK:
        cached = _COLAB_VERSION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    version = _read_version_from_venv_metadata(colab_path)
    if not version:
        try:
            env = dict(os.environ)
            env["NO_COLOR"] = "1"
            proc = subprocess.run(
                [str(colab_path), "version"],
                capture_output=True,
                text=True,
                env=env,
                timeout=4.0,
                check=False,
            )
            if proc.returncode == 0:
                out = (proc.stdout or proc.stderr or "").strip()
                m = re.search(r"(\d+\.\d+\.\d+(?:[a-zA-Z0-9._-]+)?)", out)
                version = m.group(1) if m else (out.splitlines()[0].strip() if out else "")
        except Exception:
            version = ""

    with _COLAB_VERSION_CACHE_LOCK:
        if len(_COLAB_VERSION_CACHE) > 32:
            _COLAB_VERSION_CACHE.clear()
        _COLAB_VERSION_CACHE[cache_key] = version
    return version


def find_colab_binary(
    runtime_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> tuple[str, str]:
    """Locate the colab executable and return (path, version)."""
    rdir = get_colab_runtime_dir(runtime_dir)
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()

    candidates: list[Path] = []
    env_bin = os.environ.get("COLAB_CLI_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin).expanduser())

    candidates.append(rdir / "bin" / "colab")
    candidates.append(rdir / "venv" / "bin" / "colab")
    candidates.append(home / ".local" / "bin" / "colab")
    candidates.append(home / ".local" / "colab-cli-venv" / "bin" / "colab")

    which_colab = shutil.which("colab")
    if which_colab:
        candidates.append(Path(which_colab))

    for cand in candidates:
        if _is_executable_file(cand):
            return (str(cand), _probe_colab_version(cand))
    return ("", "")


def find_uv_binary(
    runtime_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> str:
    rdir = get_colab_runtime_dir(runtime_dir)
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()

    candidates: list[Path] = []
    env_uv = os.environ.get("UV_BIN", "").strip()
    if env_uv:
        candidates.append(Path(env_uv).expanduser())

    candidates.append(rdir / "uv" / "uv")
    candidates.append(home / ".local" / "bin" / "uv")
    candidates.append(home / ".cargo" / "bin" / "uv")

    which_uv = shutil.which("uv")
    if which_uv:
        candidates.append(Path(which_uv))

    for cand in candidates:
        if _is_executable_file(cand):
            return str(cand)
    return ""


def detect_colab_status(
    *,
    runtime_dir: Path | None = None,
    config_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Return fast read-only status of Google Colab CLI installation."""
    rdir = get_colab_runtime_dir(runtime_dir)
    cdir = get_colab_config_dir(config_dir)
    colab_bin, colab_ver = find_colab_binary(rdir, home_dir=home_dir)
    uv_bin = find_uv_binary(rdir, home_dir=home_dir)

    installed = bool(colab_bin)
    return {
        "installed": installed,
        "ready": installed,
        "colab_bin": colab_bin,
        "colab_version": colab_ver,
        "uv_bin": uv_bin,
        "runtime_dir": str(rdir),
        "config_dir": str(cdir),
        "sessions_exists": (cdir / "sessions.json").is_file(),
    }


class ColabSetupManager:
    """Thread-safe controller for detecting and running one-click Google Colab CLI installation."""

    def __init__(
        self,
        *,
        setup_script: Path | None = None,
        runtime_dir: Path | None = None,
        config_dir: Path | None = None,
        home_dir: Path | None = None,
        on_installed: Callable[[], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._setup_script = Path(setup_script) if setup_script is not None else DEFAULT_SETUP_SCRIPT
        self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self._config_dir = Path(config_dir) if config_dir is not None else None
        self._home_dir = Path(home_dir) if home_dir is not None else None
        self._on_installed = on_installed
        self._install_state = "idle"  # idle | running | succeeded | failed
        self._install_step = ""
        self._install_message = ""
        self._install_error = ""
        self._install_log: list[str] = []
        self._started_at: str = ""
        self._updated_at: str = ""
        self._cached_probe: tuple[float, dict[str, Any]] | None = None
        self._thread: threading.Thread | None = None

    def set_on_installed(self, cb: Callable[[], None] | None) -> None:
        with self._lock:
            self._on_installed = cb

    def _probe(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and self._cached_probe is not None and (now - self._cached_probe[0]) < 2.0:
                return dict(self._cached_probe[1])
        probed = detect_colab_status(
            runtime_dir=self._runtime_dir,
            config_dir=self._config_dir,
            home_dir=self._home_dir,
        )
        with self._lock:
            self._cached_probe = (now, dict(probed))
        return probed

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_probe = None

    def get_state(self, *, force: bool = False) -> dict[str, Any]:
        probed = self._probe(force=force)
        with self._lock:
            probed.update(
                {
                    "install_state": self._install_state,
                    "install_step": self._install_step,
                    "install_message": self._install_message,
                    "install_error": self._install_error,
                    "install_log": list(self._install_log),
                    "started_at": self._started_at,
                    "updated_at": self._updated_at,
                }
            )
        return probed

    def dismiss_banner(self, *, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._install_state in ("succeeded", "failed"):
                self._install_state = "idle"
                self._install_step = ""
                self._install_message = ""
                self._install_error = ""
                self._install_log = []
                self._updated_at = _utc_now_iso()
        if on_change:
            on_change()
        return self.get_state(force=True)

    def start_install(
        self,
        *,
        force: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._install_state == "running":
                return {"ok": True, "already_running": True, "state": self._snapshot_locked()}
            self._install_state = "running"
            self._install_step = "准备安装环境"
            self._install_message = "正在检测 Python (>=3.12) / uv 并安装 google-colab-cli..."
            self._install_error = ""
            self._install_log = []
            self._started_at = _utc_now_iso()
            self._updated_at = self._started_at
            self._cached_probe = None

        if on_change:
            on_change()

        thread = threading.Thread(
            target=self._run_worker,
            kwargs={"force": force, "on_change": on_change},
            name="review-pane-colab-setup",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return {"ok": True, "started": True, "state": self.get_state(force=False)}

    def _snapshot_locked(self) -> dict[str, Any]:
        base = (
            dict(self._cached_probe[1])
            if self._cached_probe
            else detect_colab_status(
                runtime_dir=self._runtime_dir,
                config_dir=self._config_dir,
                home_dir=self._home_dir,
            )
        )
        base.update(
            {
                "install_state": self._install_state,
                "install_step": self._install_step,
                "install_message": self._install_message,
                "install_error": self._install_error,
                "install_log": list(self._install_log),
                "started_at": self._started_at,
                "updated_at": self._updated_at,
            }
        )
        return base

    def _append_log(self, line: str, *, on_change: Callable[[], None] | None = None) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        changed_step = False
        with self._lock:
            if clean.startswith("[step]"):
                step_text = clean[len("[step]") :].strip()
                if step_text:
                    self._install_step = step_text
                    self._install_message = step_text
                    changed_step = True
            self._install_log.append(clean)
            if len(self._install_log) > 30:
                self._install_log = self._install_log[-30:]
            self._updated_at = _utc_now_iso()
        if on_change and (changed_step or len(self._install_log) % 3 == 1):
            on_change()

    def _run_worker(
        self,
        *,
        force: bool,
        on_change: Callable[[], None] | None,
    ) -> None:
        try:
            script = self._setup_script
            if not script.is_file():
                raise FileNotFoundError(f"未找到安装脚本：{script}")

            cmd = ["bash", str(script)]
            if force:
                cmd.append("--force")

            env = dict(os.environ)
            env["COLAB_RUNTIME_DIR"] = str(get_colab_runtime_dir(self._runtime_dir))
            env["COLAB_CLI_CONFIG_DIR"] = str(get_colab_config_dir(self._config_dir))
            if self._home_dir is not None:
                env["HOME"] = str(self._home_dir)

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    self._append_log(line, on_change=on_change)
            finally:
                proc.stdout.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"安装脚本退出码 {rc}")

            probed = detect_colab_status(
                runtime_dir=self._runtime_dir,
                config_dir=self._config_dir,
                home_dir=self._home_dir,
            )
            ver = probed.get("colab_version") or "latest"
            msg = f"Google Colab CLI ({ver}) 安装完成"
            on_installed = None
            with self._lock:
                self._install_state = "succeeded"
                self._install_step = "安装完成"
                self._install_message = msg
                self._install_error = ""
                self._updated_at = _utc_now_iso()
                self._cached_probe = (time.monotonic(), dict(probed))
                on_installed = self._on_installed
            if on_installed:
                try:
                    on_installed()
                except Exception:
                    pass
        except Exception as exc:
            with self._lock:
                self._install_state = "failed"
                self._install_step = "安装失败"
                self._install_error = str(exc)
                self._install_message = f"安装失败：{exc}"
                self._updated_at = _utc_now_iso()
                self._cached_probe = None
        finally:
            if on_change:
                on_change()


COLAB_SETUP_MANAGER = ColabSetupManager()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--status" in args:
        st = detect_colab_status()
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0
    print("Usage: python3 -m server.colab_setup [--status]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
