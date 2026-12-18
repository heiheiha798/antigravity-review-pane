from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from server import __version__
from server.git_info import _read_git_meta_fast, parse_github_slug


CHECK_INTERVAL_SECONDS = 86_400.0  # Check remote release at most once per day
RETRY_BACKOFF_SECONDS = 3_600.0    # Retry after 1h if remote check failed

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")
_DEFAULT_GH_CANDIDATES = (
    Path.home() / ".local" / "bin" / "gh",
    Path("/usr/local/bin/gh"),
    Path("/usr/bin/gh"),
    Path("/opt/homebrew/bin/gh"),
)


def parse_semver(version: str) -> tuple[int, int, int, int, str] | None:
    """Parse SemVer tag/version into a comparable tuple (release > prerelease)."""
    s = (version or "").strip()
    m = _SEMVER_RE.match(s)
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4) or ""
    # Final releases (1) sort newer than pre-releases (0) for the same major.minor.patch
    return (major, minor, patch, 0 if pre else 1, pre)


def is_newer_version(remote_tag: str, local_version: str) -> bool:
    rem = parse_semver(remote_tag)
    loc = parse_semver(local_version)
    if rem is None or loc is None:
        return False
    return rem > loc


def _resolve_gh_bin() -> str | None:
    found = shutil.which("gh")
    if found:
        return found
    for cand in _DEFAULT_GH_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return None


def _read_local_version(root_dir: Path) -> str:
    plugin_json = root_dir / "plugin.json"
    if plugin_json.is_file():
        try:
            ver = str(json.loads(plugin_json.read_text(encoding="utf-8")).get("version") or "").strip()
            if ver:
                return ver
        except Exception:
            pass
    return __version__


def _detect_repo_slug(root_dir: Path) -> str:
    # 1. Prefer plugin.json repository field
    plugin_json = root_dir / "plugin.json"
    if plugin_json.is_file():
        try:
            repo_url = str(json.loads(plugin_json.read_text(encoding="utf-8")).get("repository") or "").strip()
            slug = parse_github_slug(repo_url)
            if slug:
                return slug
        except Exception:
            pass
    # 2. Fallback to .git/config origin remote
    meta = _read_git_meta_fast(root_dir)
    if meta and meta[1]:
        return parse_github_slug(meta[1])
    return ""


def _fetch_latest_release(repo_slug: str, timeout: float = 8.0) -> tuple[str, str, str]:
    """Fetch (latest_tag, release_url, error) from GitHub Releases (urllib first, gh CLI fallback)."""
    if not repo_slug:
        return "", "", "未检测到插件 GitHub 仓库地址"

    api_url = f"https://api.github.com/repos/{repo_slug}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "antigravity-review-pane",
        },
    )
    err_msg = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        tag = str(data.get("tag_name") or "").strip()
        html_url = str(data.get("html_url") or f"https://github.com/{repo_slug}/releases/tag/{tag}").strip()
        if tag:
            return tag, html_url, ""
    except urllib.error.HTTPError as exc:
        err_msg = f"HTTP {exc.code}"
    except Exception as exc:
        err_msg = str(exc)

    gh_bin = _resolve_gh_bin()
    if gh_bin:
        try:
            proc = subprocess.run(
                [gh_bin, "release", "list", "--repo", repo_slug, "--limit", "1", "--json", "tagName,url"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                items = json.loads(proc.stdout)
                if isinstance(items, list) and items:
                    tag = str(items[0].get("tagName") or "").strip()
                    url = str(items[0].get("url") or f"https://github.com/{repo_slug}/releases/tag/{tag}").strip()
                    if tag:
                        return tag, url, ""
        except Exception as exc:
            err_msg = err_msg or str(exc)

    return "", "", err_msg or "无法获取远端 Release 信息"


def _run_git(root_dir: Path, args: list[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root_dir), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode, out
    except Exception as exc:
        return 1, str(exc)


class SelfUpdateManager:
    """Ultra-low-overhead daily release checker (backed by a local .txt cache) and 1-click updater."""

    def __init__(
        self,
        root_dir: Path,
        data_dir: Path,
        *,
        check_interval_sec: float = CHECK_INTERVAL_SECONDS,
        fetcher: Callable[[str], tuple[str, str, str]] | None = None,
        restart_fn: Callable[[], None] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.data_dir = Path(data_dir).expanduser()
        self.cache_file = self.data_dir / "latest_release.txt"
        self.check_interval_sec = float(check_interval_sec)
        self._fetcher = fetcher or _fetch_latest_release
        self._restart_fn = restart_fn or self._default_schedule_restart
        self._lock = threading.Lock()
        self._loaded = False
        self._checking = False
        self._updating = False
        self._checked_at: float = 0.0
        self._latest_tag: str = ""
        self._release_url: str = ""
        self._last_error: str = ""

    @staticmethod
    def _default_schedule_restart() -> None:
        def _exit_soon() -> None:
            time.sleep(0.6)
            os._exit(0)

        threading.Thread(target=_exit_soon, name="review-pane-self-restart", daemon=True).start()

    def _load_cache_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.cache_file.is_file():
            return
        try:
            for line in self.cache_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k == "checked_at":
                    try:
                        self._checked_at = float(v)
                    except ValueError:
                        pass
                elif k == "latest_tag":
                    self._latest_tag = v
                elif k == "release_url":
                    self._release_url = v
        except OSError:
            pass

    def _write_cache_locked(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            lines = [
                f"checked_at={int(self._checked_at)}",
                f"latest_tag={self._latest_tag}",
                f"release_url={self._release_url}",
            ]
            tmp = self.cache_file.with_suffix(".txt.tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(tmp, self.cache_file)
        except OSError:
            pass

    def _trigger_check_async(self, on_change: Callable[[], None] | None = None) -> None:
        with self._lock:
            if self._checking:
                return
            self._checking = True

        def _worker() -> None:
            slug = _detect_repo_slug(self.root_dir)
            tag, url, err = self._fetcher(slug)
            now = time.time()
            changed = False
            with self._lock:
                self._checking = False
                if tag:
                    if tag != self._latest_tag or url != self._release_url:
                        changed = True
                    self._latest_tag = tag
                    self._release_url = url
                    self._checked_at = now
                    self._last_error = ""
                else:
                    # Back off so offline nodes don't re-check on every poll
                    self._checked_at = max(0.0, now - self.check_interval_sec + RETRY_BACKOFF_SECONDS)
                    self._last_error = err
                self._write_cache_locked()
            if changed and on_change:
                on_change()

        threading.Thread(target=_worker, name="review-pane-release-check", daemon=True).start()

    def get_state(
        self,
        *,
        force_check: bool = False,
        on_change: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        should_check = False
        with self._lock:
            self._load_cache_locked()
            if force_check or self._checked_at <= 0.0 or (now - self._checked_at) >= self.check_interval_sec:
                should_check = not self._checking
            latest_tag = self._latest_tag
            release_url = self._release_url
            checked_at = self._checked_at
            updating = self._updating
            last_error = self._last_error

        if should_check:
            self._trigger_check_async(on_change=on_change)

        current_version = _read_local_version(self.root_dir)
        update_available = bool(latest_tag and is_newer_version(latest_tag, current_version))
        return {
            "current_version": current_version,
            "latest_tag": latest_tag,
            "release_url": release_url,
            "update_available": update_available,
            "updating": updating,
            "checked_at": int(checked_at) if checked_at > 0 else 0,
            "error": last_error if update_available else "",
        }

    def apply_update(self, on_change: Callable[[], None] | None = None) -> dict[str, Any]:
        """Fast-forward plugin git checkout to the latest remote release tag and restart Sidecar."""
        with self._lock:
            if self._updating:
                return {"ok": False, "error": "正在更新中，请稍候"}
            self._load_cache_locked()
            self._updating = True
            cached_tag = self._latest_tag
        if on_change:
            on_change()

        try:
            if not (self.root_dir / ".git").exists():
                return {"ok": False, "error": "当前插件目录非 Git 仓库，请手动拉取更新"}

            rc_st, st_out = _run_git(self.root_dir, ["status", "--porcelain"], timeout=10.0)
            if rc_st != 0:
                return {"ok": False, "error": f"检查仓库状态失败：{st_out}"}
            if st_out.strip():
                return {"ok": False, "error": "插件目录存在未提交的本地修改，已取消自动更新以免覆盖代码"}

            prev_version = _read_local_version(self.root_dir)
            target_tag = cached_tag
            if not target_tag or not is_newer_version(target_tag, prev_version):
                slug = _detect_repo_slug(self.root_dir)
                fetched_tag, fetched_url, err = self._fetcher(slug)
                if fetched_tag:
                    target_tag = fetched_tag
                    with self._lock:
                        self._latest_tag = fetched_tag
                        self._release_url = fetched_url
                        self._checked_at = time.time()
                        self._write_cache_locked()
                elif not target_tag:
                    return {"ok": False, "error": err or "未能获取最新 Release 版本"}

            if not is_newer_version(target_tag, prev_version):
                return {
                    "ok": True,
                    "already_latest": True,
                    "current_version": prev_version,
                    "latest_tag": target_tag,
                    "restarting": False,
                }

            rc_fetch, fetch_out = _run_git(self.root_dir, ["fetch", "--tags", "origin"], timeout=45.0)
            if rc_fetch != 0:
                return {"ok": False, "error": f"拉取远端版本失败：{fetch_out[:240]}"}

            # Verify tag exists locally after fetch
            rc_rev, _ = _run_git(self.root_dir, ["rev-parse", "--verify", f"refs/tags/{target_tag}"], timeout=10.0)
            if rc_rev != 0:
                return {"ok": False, "error": f"远端未找到标签 {target_tag}"}

            rc_br, branch = _run_git(self.root_dir, ["symbolic-ref", "--short", "HEAD"], timeout=5.0)
            if rc_br == 0 and branch.strip():
                rc_ff, ff_out = _run_git(self.root_dir, ["merge", "--ff-only", f"refs/tags/{target_tag}"], timeout=30.0)
                if rc_ff != 0:
                    return {
                        "ok": False,
                        "error": f"无法快进分支 {branch.strip()} 至 {target_tag}（可能存在本地分叉提交）：{ff_out[:200]}",
                    }
            else:
                rc_co, co_out = _run_git(self.root_dir, ["checkout", f"refs/tags/{target_tag}"], timeout=30.0)
                if rc_co != 0:
                    return {"ok": False, "error": f"切换到 {target_tag} 失败：{co_out[:200]}"}

            new_version = _read_local_version(self.root_dir)
            with self._lock:
                self._checked_at = time.time()
                self._last_error = ""
                self._write_cache_locked()

            if on_change:
                on_change()
            self._restart_fn()
            return {
                "ok": True,
                "previous_version": prev_version,
                "updated_to": target_tag,
                "current_version": new_version,
                "restarting": True,
            }
        finally:
            with self._lock:
                self._updating = False
            if on_change:
                on_change()
