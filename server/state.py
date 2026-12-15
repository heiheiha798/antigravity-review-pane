from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ReviewStateStore:
    """Fast WAL-backed SQLite store with thread-local persistent connections."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "review_pane.db"
        self._local = threading.local()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(str(self.db_path), timeout=3.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=3000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        self._local.conn = conn
        return conn

    def _init_db(self) -> None:
        wal_path = Path(f"{self.db_path}-wal")
        conn = self._conn()
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            try:
                row = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='github_cache'"
                ).fetchone()
                if row is not None:
                    if wal_path.exists() and wal_path.stat().st_size > 1_000_000:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    if self.db_path.stat().st_size > 512_000:
                        conn.execute("VACUUM")
                    return
            except Exception:
                pass

        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS session_watermarks (
                session_id TEXT PRIMARY KEY,
                last_reviewed_at TEXT NOT NULL,
                last_reviewed_step INTEGER NOT NULL DEFAULT -1,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshot_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS github_cache (
                repo_path TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )

    def get_watermark(self, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        row = self._conn().execute(
            "SELECT session_id, last_reviewed_at, last_reviewed_step, updated_at "
            "FROM session_watermarks WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def set_watermark(
        self,
        session_id: str,
        last_reviewed_step: int,
        last_reviewed_at: str | None = None,
    ) -> dict[str, Any]:
        ts = last_reviewed_at or utc_now_iso()
        now = utc_now_iso()
        self._conn().execute(
            """
            INSERT INTO session_watermarks (session_id, last_reviewed_at, last_reviewed_step, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                last_reviewed_at = excluded.last_reviewed_at,
                last_reviewed_step = excluded.last_reviewed_step,
                updated_at = excluded.updated_at
            """,
            (session_id, ts, int(last_reviewed_step), now),
        )
        return {
            "session_id": session_id,
            "last_reviewed_at": ts,
            "last_reviewed_step": int(last_reviewed_step),
            "updated_at": now,
        }

    def clear_watermark(self, session_id: str) -> None:
        self._conn().execute(
            "DELETE FROM session_watermarks WHERE session_id = ?",
            (session_id,),
        )

    def get_pref(self, key: str, default: str | None = None) -> str | None:
        row = self._conn().execute(
            "SELECT value FROM preferences WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row["value"]) if row else default

    def set_pref(self, key: str, value: str) -> None:
        self._conn().execute(
            """
            INSERT INTO preferences (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def get_cached_snapshot(self, cache_key: str) -> tuple[dict[str, Any], float] | None:
        try:
            row = self._conn().execute(
                "SELECT payload_json, updated_at FROM snapshot_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["payload_json"]), float(row["updated_at"])
        except Exception:
            return None

    def save_cached_snapshot(self, cache_key: str, payload: dict[str, Any]) -> None:
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            conn = self._conn()
            conn.execute(
                """
                INSERT INTO snapshot_cache (cache_key, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (cache_key, raw, time.time()),
            )
            # Keep table bounded to the 8 most recent snapshot cache keys
            conn.execute(
                """
                DELETE FROM snapshot_cache
                WHERE cache_key NOT IN (
                    SELECT cache_key FROM snapshot_cache ORDER BY updated_at DESC LIMIT 8
                )
                """
            )
        except Exception:
            pass

    def get_cached_github(self, repo_path: str) -> tuple[dict[str, Any], float] | None:
        if not repo_path:
            return None
        try:
            row = self._conn().execute(
                "SELECT payload_json, updated_at FROM github_cache WHERE repo_path = ?",
                (repo_path,),
            ).fetchone()
            if not row:
                return None
            return json.loads(row["payload_json"]), float(row["updated_at"])
        except Exception:
            return None

    def save_cached_github(self, repo_path: str, payload: dict[str, Any]) -> None:
        if not repo_path:
            return
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            self._conn().execute(
                """
                INSERT INTO github_cache (repo_path, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(repo_path) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (repo_path, raw, time.time()),
            )
        except Exception:
            pass
