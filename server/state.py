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
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('pr_state', 'fleet_jobs')"
                ).fetchall()
                existing_tables = {str(r["name"]) for r in rows}
                if "pr_state" in existing_tables and "fleet_jobs" in existing_tables:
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
            CREATE TABLE IF NOT EXISTS pr_state (
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                state_version INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (repo, pr_number)
            );
            CREATE TABLE IF NOT EXISTS fleet_jobs (
                id TEXT PRIMARY KEY,
                node TEXT NOT NULL,
                pool TEXT NOT NULL,
                status TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                cmd_json TEXT NOT NULL DEFAULT '[]',
                cwd TEXT NOT NULL DEFAULT '',
                worktree TEXT NOT NULL DEFAULT '',
                conversation_id TEXT NOT NULL DEFAULT '',
                gpu_index INTEGER,
                owner_pid INTEGER,
                local_pid INTEGER,
                remote_pgid INTEGER,
                lease_id TEXT NOT NULL DEFAULT '',
                colab_session TEXT NOT NULL DEFAULT '',
                exit_code INTEGER,
                error TEXT NOT NULL DEFAULT '',
                log_path TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fleet_jobs_status ON fleet_jobs (status);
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

    def load_pr_states(self) -> list[dict[str, Any]]:
        try:
            rows = self._conn().execute(
                "SELECT repo, pr_number, payload_json, state_version, updated_at "
                "FROM pr_state ORDER BY repo, pr_number"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                try:
                    payload = json.loads(row["payload_json"])
                    if isinstance(payload, dict):
                        payload.setdefault("repo", row["repo"])
                        payload.setdefault("number", int(row["pr_number"]))
                        payload.setdefault("state_version", int(row["state_version"]))
                        out.append(payload)
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def save_pr_state(
        self,
        repo: str,
        pr_number: int,
        payload: dict[str, Any],
        state_version: int,
    ) -> None:
        if not repo or not pr_number:
            return
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            self._conn().execute(
                """
                INSERT INTO pr_state (repo, pr_number, payload_json, state_version, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(repo, pr_number) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    state_version = excluded.state_version,
                    updated_at = excluded.updated_at
                """,
                (repo, int(pr_number), raw, int(state_version), time.time()),
            )
        except Exception:
            pass

    def delete_pr_state(self, repo: str, pr_number: int) -> None:
        if not repo or not pr_number:
            return
        try:
            self._conn().execute(
                "DELETE FROM pr_state WHERE repo = ? AND pr_number = ?",
                (repo, int(pr_number)),
            )
        except Exception:
            pass

    def upsert_fleet_job(self, job: dict[str, Any]) -> None:
        job_id = str(job.get("id") or "").strip()
        if not job_id:
            return
        now = time.time()
        cmd = job.get("cmd")
        cmd_json = (
            json.dumps(cmd, ensure_ascii=False, separators=(",", ":"))
            if isinstance(cmd, list)
            else str(job.get("cmd_json") or "[]")
        )
        try:
            conn = self._conn()
            conn.execute(
                """
                INSERT INTO fleet_jobs (
                    id, node, pool, status, label, cmd_json, cwd, worktree,
                    conversation_id, gpu_index, owner_pid, local_pid, remote_pgid,
                    lease_id, colab_session, exit_code, error, log_path,
                    created_at, started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    label = excluded.label,
                    gpu_index = excluded.gpu_index,
                    owner_pid = excluded.owner_pid,
                    local_pid = excluded.local_pid,
                    remote_pgid = excluded.remote_pgid,
                    lease_id = excluded.lease_id,
                    colab_session = excluded.colab_session,
                    exit_code = excluded.exit_code,
                    error = excluded.error,
                    log_path = excluded.log_path,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    str(job.get("node") or ""),
                    str(job.get("pool") or ""),
                    str(job.get("status") or ""),
                    str(job.get("label") or ""),
                    cmd_json,
                    str(job.get("cwd") or ""),
                    str(job.get("worktree") or ""),
                    str(job.get("conversation_id") or ""),
                    job.get("gpu_index"),
                    job.get("owner_pid"),
                    job.get("local_pid"),
                    job.get("remote_pgid"),
                    str(job.get("lease_id") or ""),
                    str(job.get("colab_session") or ""),
                    job.get("exit_code"),
                    str(job.get("error") or ""),
                    str(job.get("log_path") or ""),
                    float(job.get("created_at") or now),
                    float(job["started_at"]) if job.get("started_at") is not None else None,
                    float(job["finished_at"]) if job.get("finished_at") is not None else None,
                    now,
                ),
            )
        except Exception:
            pass

    @staticmethod
    def _row_to_fleet_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_cmd = d.pop("cmd_json", "[]")
        try:
            cmd = json.loads(raw_cmd)
            d["cmd"] = cmd if isinstance(cmd, list) else []
        except Exception:
            d["cmd"] = []
        return d

    def get_fleet_job(self, job_id: str) -> dict[str, Any] | None:
        if not job_id:
            return None
        try:
            row = self._conn().execute(
                "SELECT * FROM fleet_jobs WHERE id = ?",
                (str(job_id),),
            ).fetchone()
            return self._row_to_fleet_job(row) if row else None
        except Exception:
            return None

    def list_fleet_jobs(
        self,
        statuses: tuple[str, ...] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        try:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = self._conn().execute(
                    f"SELECT * FROM fleet_jobs WHERE status IN ({placeholders}) "
                    "ORDER BY created_at DESC LIMIT ?",
                    (*statuses, max(1, int(limit))),
                ).fetchall()
            else:
                rows = self._conn().execute(
                    "SELECT * FROM fleet_jobs ORDER BY created_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            return [self._row_to_fleet_job(r) for r in rows]
        except Exception:
            return []

    def list_active_fleet_jobs(self) -> list[dict[str, Any]]:
        return self.list_fleet_jobs(
            statuses=("queued", "running", "orphaned_reaping"),
            limit=500,
        )

    def prune_fleet_jobs(self, keep: int = 500) -> None:
        try:
            self._conn().execute(
                """
                DELETE FROM fleet_jobs
                WHERE status NOT IN ('queued', 'running', 'orphaned_reaping')
                  AND id NOT IN (
                      SELECT id FROM fleet_jobs ORDER BY created_at DESC LIMIT ?
                  )
                """,
                (max(10, int(keep)),),
            )
        except Exception:
            pass
