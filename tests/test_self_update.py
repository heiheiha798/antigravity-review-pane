from __future__ import annotations

import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from server.self_update import SelfUpdateManager, is_newer_version, parse_semver


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class TestSelfUpdate(unittest.TestCase):
    def test_semver_comparison(self) -> None:
        self.assertIsNotNone(parse_semver("v0.1.2"))
        self.assertTrue(is_newer_version("v0.1.10", "0.1.2"))
        self.assertTrue(is_newer_version("v0.2.0", "0.1.9"))
        self.assertTrue(is_newer_version("v0.2.0", "0.2.0-rc.1"))
        self.assertFalse(is_newer_version("v0.1.2", "0.1.2"))
        self.assertFalse(is_newer_version("v0.1.1", "0.1.2"))
        self.assertFalse(is_newer_version("not-a-ver", "0.1.2"))

    def test_daily_txt_cache_avoids_redundant_fetches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            data_dir = Path(td) / "data"
            root.mkdir()
            (root / "plugin.json").write_text(
                json.dumps({"version": "0.1.2", "repository": "https://github.com/org/repo"}),
                encoding="utf-8",
            )

            calls: list[str] = []

            def fake_fetch(slug: str) -> tuple[str, str, str]:
                calls.append(slug)
                return "v0.1.3", "https://github.com/org/repo/releases/tag/v0.1.3", ""

            mgr = SelfUpdateManager(root, data_dir, check_interval_sec=86400.0, fetcher=fake_fetch)
            mgr.get_state()
            for _ in range(40):
                if calls:
                    break
                time.sleep(0.02)
            # Wait briefly for cache file write
            for _ in range(40):
                if (data_dir / "latest_release.txt").is_file():
                    break
                time.sleep(0.02)

            st = mgr.get_state()
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], "org/repo")
            self.assertTrue(st["update_available"])
            self.assertEqual(st["latest_tag"], "v0.1.3")

            # New manager instance reading the local .txt cache must NOT re-fetch within 1 day
            calls2: list[str] = []
            mgr2 = SelfUpdateManager(
                root,
                data_dir,
                check_interval_sec=86400.0,
                fetcher=lambda s: (calls2.append(s) or "", "", ""),
            )
            st2 = mgr2.get_state()
            time.sleep(0.08)
            self.assertEqual(calls2, [])
            self.assertTrue(st2["update_available"])
            self.assertEqual(st2["latest_tag"], "v0.1.3")

            # Backdating checked_at in latest_release.txt past 24h triggers a new fetch
            old_ts = int(time.time()) - 90_000
            (data_dir / "latest_release.txt").write_text(
                f"checked_at={old_ts}\nlatest_tag=v0.1.3\nrelease_url=https://example.com\n",
                encoding="utf-8",
            )
            calls3: list[str] = []
            mgr3 = SelfUpdateManager(
                root,
                data_dir,
                check_interval_sec=86400.0,
                fetcher=lambda s: (calls3.append(s) or "v0.1.4", "https://example.com/v0.1.4", ""),
            )
            mgr3.get_state()
            for _ in range(40):
                if calls3:
                    break
                time.sleep(0.02)
            self.assertEqual(len(calls3), 1)

    def test_apply_update_fast_forwards_clean_git_repo_and_blocks_dirty_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            origin = base / "origin.git"
            seed = base / "seed"
            local_clone = base / "local"
            data_dir = base / "data"

            subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(origin), str(seed)], check=True, capture_output=True)
            _git(seed, "config", "user.name", "Test")
            _git(seed, "config", "user.email", "test@example.com")
            _git(seed, "checkout", "-b", "main")
            (seed / "plugin.json").write_text(
                json.dumps({"version": "0.1.0", "repository": "https://github.com/org/repo"}),
                encoding="utf-8",
            )
            _git(seed, "add", "plugin.json")
            _git(seed, "commit", "-m", "v0.1.0")
            _git(seed, "tag", "-a", "v0.1.0", "-m", "v0.1.0")
            _git(seed, "push", "-u", "origin", "main", "--tags")
            subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)

            subprocess.run(["git", "clone", str(origin), str(local_clone)], check=True, capture_output=True)

            # Publish v0.2.0 on origin
            (seed / "plugin.json").write_text(
                json.dumps({"version": "0.2.0", "repository": "https://github.com/org/repo"}),
                encoding="utf-8",
            )
            _git(seed, "add", "plugin.json")
            _git(seed, "commit", "-m", "v0.2.0")
            _git(seed, "tag", "-a", "v0.2.0", "-m", "v0.2.0")
            _git(seed, "push", "origin", "main", "--tags")

            restarted = []
            mgr = SelfUpdateManager(
                local_clone,
                data_dir,
                fetcher=lambda _slug: ("v0.2.0", "https://github.com/org/repo/releases/tag/v0.2.0", ""),
                restart_fn=lambda: restarted.append(True),
            )

            # Dirty working tree must refuse safely
            (local_clone / "untracked.tmp").write_text("dirty", encoding="utf-8")
            bad = mgr.apply_update()
            self.assertFalse(bad["ok"])
            self.assertIn("未提交", bad["error"])
            self.assertEqual(restarted, [])

            # Clean tree fast-forwards cleanly to v0.2.0
            (local_clone / "untracked.tmp").unlink()
            ok = mgr.apply_update()
            self.assertTrue(ok["ok"], ok)
            self.assertEqual(ok["updated_to"], "v0.2.0")
            self.assertEqual(ok["current_version"], "0.2.0")
            self.assertTrue(ok["restarting"])
            self.assertEqual(len(restarted), 1)
            self.assertFalse(mgr.get_state()["update_available"])

    def test_sync_origin_pulls_untagged_main_commits_and_reports_already_latest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            origin = base / "origin.git"
            seed = base / "seed"
            local_clone = base / "local"
            data_dir = base / "data"

            subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(origin), str(seed)], check=True, capture_output=True)
            _git(seed, "config", "user.name", "Test")
            _git(seed, "config", "user.email", "test@example.com")
            _git(seed, "checkout", "-b", "main")
            (seed / "plugin.json").write_text(
                json.dumps({"version": "0.1.15", "repository": "https://github.com/org/repo"}),
                encoding="utf-8",
            )
            _git(seed, "add", "plugin.json")
            _git(seed, "commit", "-m", "v0.1.15")
            _git(seed, "tag", "-a", "v0.1.15", "-m", "v0.1.15")
            _git(seed, "push", "-u", "origin", "main", "--tags")
            subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)

            subprocess.run(["git", "clone", str(origin), str(local_clone)], check=True, capture_output=True)

            # Push an untagged commit to origin/main (same version string, newer commit)
            (seed / "README.md").write_text("updated\n", encoding="utf-8")
            _git(seed, "add", "README.md")
            _git(seed, "commit", "-m", "style: follow-up polish")
            _git(seed, "push", "origin", "main")

            restarted: list[bool] = []
            mgr = SelfUpdateManager(
                local_clone,
                data_dir,
                fetcher=lambda _slug: ("v0.1.15", "https://github.com/org/repo/releases/tag/v0.1.15", ""),
                restart_fn=lambda: restarted.append(True),
            )

            # 1. sync_origin=True fast-forwards even when version tag hasn't changed
            res = mgr.apply_update(sync_origin=True)
            self.assertTrue(res["ok"], res)
            self.assertFalse(res.get("already_latest"))
            self.assertTrue(res["restarting"])
            self.assertEqual(res["current_version"], "0.1.15")
            self.assertNotEqual(res["previous_commit"], res["current_commit"])
            self.assertGreater(int(res.get("previous_pid") or 0), 0)
            self.assertEqual(len(restarted), 1)
            self.assertTrue((local_clone / "README.md").is_file())

            # 2. Second sync_origin=True reports already_latest without restarting
            res2 = mgr.apply_update(sync_origin=True)
            self.assertTrue(res2["ok"], res2)
            self.assertTrue(res2["already_latest"])
            self.assertFalse(res2["restarting"])
            self.assertEqual(len(restarted), 1)

            # 3. Local ahead commit does not fail or discard unpushed work
            _git(local_clone, "config", "user.name", "Test")
            _git(local_clone, "config", "user.email", "test@example.com")
            (local_clone / "local_only.txt").write_text("wip\n", encoding="utf-8")
            _git(local_clone, "add", "local_only.txt")
            _git(local_clone, "commit", "-m", "local ahead")
            res3 = mgr.apply_update(sync_origin=True)
            self.assertTrue(res3["ok"], res3)
            self.assertTrue(res3["already_latest"])
            self.assertTrue(res3.get("local_ahead"))
            self.assertFalse(res3["restarting"])
            self.assertEqual(len(restarted), 1)


if __name__ == "__main__":
    unittest.main()
