"""Bare DeepSeek Harness (dsh) runtime detection, generic config patching, and background setup."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SETUP_SCRIPT = ROOT_DIR / "bin" / "setup-dsh"

# Matches @deepseek-ai/dsh engines.node: "^24.22.3 || >=26.13.1"
MIN_NODE24 = (24, 22, 3)
MIN_NODE26 = (26, 13, 1)

GENERIC_APPROVAL_BLOCK = """- id: approval
  config:
    policy: never
"""

GENERIC_PERMISSION_BLOCK = """- id: permission
  config:
    presets:
      read-only:
        sandbox: read-only
        approval: never
      workspace-write:
        sandbox: workspace-write
        approval: never
      danger-full-access:
        sandbox: danger-full-access
        approval: never
"""

_NODE_VERSION_CACHE: dict[tuple[str, int], str] = {}
_NODE_VERSION_CACHE_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_dsh_home(dsh_home: Path | None = None) -> Path:
    if dsh_home is not None:
        return Path(dsh_home).expanduser()
    override = os.environ.get("DSH_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".dsh"


def get_dsh_runtime_dir(runtime_dir: Path | None = None) -> Path:
    if runtime_dir is not None:
        return Path(runtime_dir).expanduser()
    override = os.environ.get("DSH_RUNTIME_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    data_dir = os.environ.get("REVIEW_PANE_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir).expanduser() / "dsh-runtime"
    app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
    base = Path(app_data).expanduser() if app_data else (Path.home() / ".gemini" / "antigravity")
    return base / "plugin_data" / "review-pane" / "dsh-runtime"


def parse_semver(raw: str) -> tuple[int, int, int] | None:
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", raw or "")
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def is_node_version_supported(version_str: str) -> bool:
    parsed = parse_semver(version_str)
    if parsed is None:
        return False
    major = parsed[0]
    if major == 24:
        return parsed >= MIN_NODE24
    if major >= 26:
        return parsed >= MIN_NODE26
    return False


def _probe_node_version(node_path: Path) -> str:
    try:
        resolved = str(node_path.resolve())
        mtime_ns = node_path.stat().st_mtime_ns
    except OSError:
        return ""

    cache_key = (resolved, mtime_ns)
    with _NODE_VERSION_CACHE_LOCK:
        cached = _NODE_VERSION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    version = ""
    try:
        proc = subprocess.run(
            [str(node_path), "-v"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            version = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
    except Exception:
        version = ""

    with _NODE_VERSION_CACHE_LOCK:
        if len(_NODE_VERSION_CACHE) > 32:
            _NODE_VERSION_CACHE.clear()
        _NODE_VERSION_CACHE[cache_key] = version
    return version


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(str(path), os.X_OK)
    except OSError:
        return False


def find_node_binary(
    runtime_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> tuple[str, str, bool]:
    """Locate the best Node binary and report (path, version, is_supported)."""
    rdir = get_dsh_runtime_dir(runtime_dir)
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()

    candidates: list[Path] = []
    env_node = os.environ.get("DSH_NODE_BIN", "").strip()
    if env_node:
        candidates.append(Path(env_node).expanduser())

    candidates.append(rdir / "node" / "bin" / "node")
    candidates.append(home / ".local" / "bin" / "node")

    local_dir = home / ".local"
    try:
        if local_dir.is_dir():
            for p in sorted(local_dir.glob("node-v2*/bin/node"), reverse=True):
                candidates.append(p)
    except OSError:
        pass

    which_node = shutil.which("node")
    if which_node:
        candidates.append(Path(which_node))

    seen: set[str] = set()
    fallback: tuple[str, str, bool] = ("", "", False)
    for cand in candidates:
        if not _is_executable_file(cand):
            continue
        try:
            key = str(cand.resolve())
        except OSError:
            key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        ver = _probe_node_version(cand)
        if is_node_version_supported(ver):
            return (str(cand), ver, True)
        if not fallback[0] and ver:
            fallback = (str(cand), ver, False)

    return fallback


def _read_dsh_version_from_bin(dsh_path: Path) -> str:
    try:
        resolved = dsh_path.resolve()
        # Typical npm layout: .../node_modules/@deepseek-ai/dsh/lib/bin.js -> ../package.json
        for parent in (resolved.parent.parent, resolved.parent):
            pkg = parent / "package.json"
            if pkg.is_file():
                data = json.loads(pkg.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict) and data.get("version"):
                    return str(data["version"]).strip()
    except Exception:
        pass
    return ""


def find_dsh_binary(
    runtime_dir: Path | None = None,
    *,
    home_dir: Path | None = None,
) -> tuple[str, str]:
    """Locate the dsh executable and return (path, version)."""
    rdir = get_dsh_runtime_dir(runtime_dir)
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()

    candidates: list[Path] = []
    env_dsh = os.environ.get("DSH_BIN", "").strip()
    if env_dsh:
        candidates.append(Path(env_dsh).expanduser())

    candidates.append(rdir / "bin" / "dsh")
    candidates.append(rdir / "node" / "bin" / "dsh")
    candidates.append(rdir / "npm-global" / "bin" / "dsh")
    candidates.append(home / ".local" / "bin" / "dsh")

    which_dsh = shutil.which("dsh")
    if which_dsh:
        candidates.append(Path(which_dsh))

    for cand in candidates:
        if _is_executable_file(cand):
            return (str(cand), _read_dsh_version_from_bin(cand))
    return ("", "")


def _split_top_level_yaml_items(text: str) -> list[str]:
    """Split a top-level YAML sequence (lines starting with '- ') into raw blocks."""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines(keepends=True):
        if re.match(r"^-\s+", line):
            if current:
                blocks.append("".join(current))
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append("".join(current))
    return blocks


def _extract_yaml_block_id(block: str) -> str:
    m = re.search(r"(?:^|\n)(?:-\s+|\s+)id:\s*['\"]?([A-Za-z0-9._-]+)['\"]?", block)
    return m.group(1).strip() if m else ""


def _extract_yaml_scalar(block: str, key: str) -> str:
    m = re.search(rf"(?:^|\n)\s+{re.escape(key)}:\s*['\"]?([^'\"#\r\n]+)['\"]?", block)
    return m.group(1).strip() if m else ""


def inspect_cordis_patch(patch_path: Path) -> dict[str, Any]:
    """Inspect ~/.dsh/cordis.patch.yml without third-party YAML deps or reading secrets."""
    info: dict[str, Any] = {
        "exists": False,
        "approval_never": False,
        "permission_presets": False,
        "configured_provider": "",
        "configured_model": "",
        "configured_reasoning_effort": "",
        "has_custom_provider": False,
        "entry_ids": [],
    }
    try:
        if not patch_path.is_file():
            return info
        text = patch_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return info

    info["exists"] = True
    blocks = _split_top_level_yaml_items(text)
    entry_ids: list[str] = []

    for block in blocks:
        eid = _extract_yaml_block_id(block)
        if not eid:
            continue
        entry_ids.append(eid)
        if eid == "approval":
            if _extract_yaml_scalar(block, "policy").lower() == "never":
                info["approval_never"] = True
        elif eid == "permission":
            has_ro = bool(re.search(r"\n\s+read-only:", block))
            has_ww = bool(re.search(r"\n\s+workspace-write:", block))
            has_dfa = bool(re.search(r"\n\s+danger-full-access:", block))
            never_count = len(re.findall(r"\n\s+approval:\s*['\"]?never['\"]?", block))
            if has_ro and has_ww and has_dfa and never_count >= 3:
                info["permission_presets"] = True
        elif eid == "agent-default-model":
            info["configured_provider"] = _extract_yaml_scalar(block, "provider")
            info["configured_model"] = _extract_yaml_scalar(block, "model")
            info["configured_reasoning_effort"] = _extract_yaml_scalar(block, "reasoningEffort")
        elif eid == "llm-pi-ai":
            if re.search(r"\n\s+providers:\s*(?:#.*)?\n\s+[A-Za-z0-9._-]+:", block):
                info["has_custom_provider"] = True

    info["entry_ids"] = entry_ids
    return info


def apply_generic_dsh_config(dsh_home: Path | None = None) -> dict[str, Any]:
    """Idempotently ensure generic non-interactive subagent settings in ~/.dsh/cordis.patch.yml.

    Preserves all existing user entries (custom providers, default models, etc.) and never
    writes any private provider or credential into the file.
    """
    home = get_dsh_home(dsh_home)
    home.mkdir(parents=True, exist_ok=True)
    patch_path = home / "cordis.patch.yml"

    existing = ""
    if patch_path.is_file():
        existing = patch_path.read_text(encoding="utf-8", errors="ignore")

    inspected = inspect_cordis_patch(patch_path)
    existing_ids = set(inspected["entry_ids"])

    # If file only has comments and/or an empty YAML sequence '[]', strip the '[]' before appending list items.
    stripped_non_comments = "\n".join(
        line for line in existing.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ).strip()

    to_append: list[str] = []
    added_ids: list[str] = []

    if "approval" not in existing_ids:
        to_append.append(GENERIC_APPROVAL_BLOCK.strip())
        added_ids.append("approval")
    if "permission" not in existing_ids:
        to_append.append(GENERIC_PERMISSION_BLOCK.strip())
        added_ids.append("permission")

    if to_append:
        if not stripped_non_comments or stripped_non_comments == "[]":
            comment_lines = [
                line for line in existing.splitlines() if line.lstrip().startswith("#")
            ]
            header = (
                "\n".join(comment_lines).rstrip()
                if comment_lines
                else "# Home-level DeepSeek Harness overrides (applies across headless, sdk, web, tui profiles)"
            )
            new_text = header + "\n" + "\n\n".join(to_append) + "\n"
        else:
            base = existing.rstrip()
            new_text = base + "\n\n" + "\n\n".join(to_append) + "\n"

        tmp = patch_path.with_name(f".{patch_path.name}.{os.getpid()}.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(str(tmp), str(patch_path))

    after = inspect_cordis_patch(patch_path)
    return {
        "ok": True,
        "patch_path": str(patch_path),
        "added_ids": added_ids,
        "approval_never": after["approval_never"],
        "permission_presets": after["permission_presets"],
        "configured_provider": after["configured_provider"],
        "configured_model": after["configured_model"],
        "has_custom_provider": after["has_custom_provider"],
    }


def detect_dsh_status(
    *,
    runtime_dir: Path | None = None,
    dsh_home: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Return fast read-only status of bare DeepSeek Harness installation & generic config."""
    rdir = get_dsh_runtime_dir(runtime_dir)
    dhome = get_dsh_home(dsh_home)
    node_bin, node_ver, node_ok = find_node_binary(rdir, home_dir=home_dir)
    dsh_bin, dsh_ver = find_dsh_binary(rdir, home_dir=home_dir)
    patch_path = dhome / "cordis.patch.yml"
    patch_info = inspect_cordis_patch(patch_path)

    installed = bool(dsh_bin and node_ok)
    configured = bool(patch_info["approval_never"] and patch_info["permission_presets"])
    return {
        "installed": installed,
        "configured": configured,
        "ready": installed and configured,
        "dsh_bin": dsh_bin,
        "dsh_version": dsh_ver,
        "node_bin": node_bin,
        "node_version": node_ver,
        "node_ok": node_ok,
        "runtime_dir": str(rdir),
        "dsh_home": str(dhome),
        "patch_path": str(patch_path),
        "approval_never": patch_info["approval_never"],
        "permission_presets": patch_info["permission_presets"],
        "configured_provider": patch_info["configured_provider"],
        "configured_model": patch_info["configured_model"],
        "configured_reasoning_effort": patch_info["configured_reasoning_effort"],
        "has_custom_provider": patch_info["has_custom_provider"],
    }


class DshSetupManager:
    """Thread-safe controller for detecting and running bare DeepSeek Harness installation."""

    def __init__(
        self,
        *,
        setup_script: Path | None = None,
        runtime_dir: Path | None = None,
        dsh_home: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._setup_script = Path(setup_script) if setup_script is not None else DEFAULT_SETUP_SCRIPT
        self._runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self._dsh_home = Path(dsh_home) if dsh_home is not None else None
        self._install_state = "idle"  # idle | running | succeeded | failed
        self._install_step = ""
        self._install_message = ""
        self._install_error = ""
        self._install_log: list[str] = []
        self._started_at: str = ""
        self._updated_at: str = ""
        self._cached_probe: tuple[float, dict[str, Any]] | None = None
        self._thread: threading.Thread | None = None

    def _probe(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and self._cached_probe is not None and (now - self._cached_probe[0]) < 2.0:
                return dict(self._cached_probe[1])
        probed = detect_dsh_status(
            runtime_dir=self._runtime_dir,
            dsh_home=self._dsh_home,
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
        config_only: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._install_state == "running":
                return {"ok": True, "already_running": True, "state": self._snapshot_locked()}
            self._install_state = "running"
            self._install_step = "应用通用配置" if config_only else "准备安装环境"
            self._install_message = "正在写入 DeepSeek Harness 通用配置..." if config_only else "正在检测 Node 24 与 DeepSeek Harness..."
            self._install_error = ""
            self._install_log = []
            self._started_at = _utc_now_iso()
            self._updated_at = self._started_at
            self._cached_probe = None

        if on_change:
            on_change()

        thread = threading.Thread(
            target=self._run_worker,
            kwargs={"force": force, "config_only": config_only, "on_change": on_change},
            name="review-pane-dsh-setup",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return {"ok": True, "started": True, "state": self.get_state(force=False)}

    def _snapshot_locked(self) -> dict[str, Any]:
        base = dict(self._cached_probe[1]) if self._cached_probe else detect_dsh_status(
            runtime_dir=self._runtime_dir,
            dsh_home=self._dsh_home,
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
                step_text = clean[len("[step]"):].strip()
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
        config_only: bool,
        on_change: Callable[[], None] | None,
    ) -> None:
        try:
            if config_only:
                self._append_log("[step] 写入通用配置 (~/.dsh/cordis.patch.yml)", on_change=on_change)
                res = apply_generic_dsh_config(dsh_home=self._dsh_home)
                added = res.get("added_ids") or []
                summary = (
                    f"已补齐通用配置 ({', '.join(added)})"
                    if added
                    else "通用配置 (approval: never / permission presets) 已存在，未覆盖现有配置"
                )
                self._append_log(summary, on_change=on_change)
                with self._lock:
                    self._install_state = "succeeded"
                    self._install_step = "配置完成"
                    self._install_message = summary
                    self._install_error = ""
                    self._updated_at = _utc_now_iso()
                    self._cached_probe = None
                if on_change:
                    on_change()
                return

            script = self._setup_script
            if not script.is_file():
                raise FileNotFoundError(f"未找到安装脚本：{script}")

            cmd = ["bash", str(script)]
            if force:
                cmd.append("--force")

            env = dict(os.environ)
            env["DSH_RUNTIME_DIR"] = str(get_dsh_runtime_dir(self._runtime_dir))
            env["DSH_HOME"] = str(get_dsh_home(self._dsh_home))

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

            probed = detect_dsh_status(runtime_dir=self._runtime_dir, dsh_home=self._dsh_home)
            ver = probed.get("dsh_version") or "latest"
            msg = f"裸版 DeepSeek Harness ({ver}) 安装完成，已应用默认 approval: never 配置"
            with self._lock:
                self._install_state = "succeeded"
                self._install_step = "安装完成"
                self._install_message = msg
                self._install_error = ""
                self._updated_at = _utc_now_iso()
                self._cached_probe = (time.monotonic(), dict(probed))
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


DSH_SETUP_MANAGER = DshSetupManager()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--apply-config" in args:
        res = apply_generic_dsh_config()
        print(json.dumps(res, ensure_ascii=False))
        return 0
    if "--status" in args:
        st = detect_dsh_status()
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0
    print("Usage: python3 -m server.dsh_setup [--status | --apply-config]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
