"""Небольшое SQLite-хранилище для сдач, заданий и отчётов."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional


def now_text():
    return datetime.now().astimezone().isoformat()


class IdempotencyConflict(Exception):
    pass


class SQLiteStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(str(self.path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _create_tables(self):
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS submissions (
                    submission_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    assignment_id TEXT NOT NULL,
                    code TEXT NOT NULL,
                    submission_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    submission_id TEXT NOT NULL REFERENCES submissions(submission_id),
                    submission_hash TEXT NOT NULL,
                    analyzer_id TEXT NOT NULL,
                    analyzer_version TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    mlflow_run_id TEXT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    error_code TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE TABLE IF NOT EXISTS reports (
                    report_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL UNIQUE REFERENCES jobs(job_id),
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    def create_submission(self, submission_id, owner_id, assignment_id, code, submission_hash):
        with self._connection() as db:
            db.execute(
                "INSERT INTO submissions VALUES (?, ?, ?, ?, ?, ?)",
                (submission_id, owner_id, assignment_id, code, submission_hash, now_text()),
            )

    def get_submission(self, submission_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM submissions WHERE submission_id = ?", (submission_id,)).fetchone()
        return dict(row) if row else None

    def get_job_by_key(self, idempotency_key):
        with self._connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        return dict(row) if row else None

    def create_job(self, job):
        with self._connection() as db:
            db.execute(
                """INSERT INTO jobs (
                    job_id, submission_id, submission_hash, analyzer_id, analyzer_version,
                    config_hash, mlflow_run_id, idempotency_key, status, attempt_no,
                    error_code, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, NULL, ?, NULL, NULL)""",
                (job["job_id"], job["submission_id"], job["submission_hash"], job["analyzer_id"],
                 job["analyzer_version"], job["config_hash"], job.get("mlflow_run_id"),
                 job["idempotency_key"], job.get("attempt_no", 1), now_text()),
            )
        return self.get_job(job["job_id"])

    def next_attempt_no(self, submission_id, analyzer_id, config_digest):
        with self._connection() as db:
            row = db.execute(
                "SELECT COALESCE(MAX(attempt_no), 0) + 1 AS next_no FROM jobs "
                "WHERE submission_id=? AND analyzer_id=? AND config_hash=?",
                (submission_id, analyzer_id, config_digest),
            ).fetchone()
        return int(row["next_no"])

    def get_job(self, job_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            result = dict(row)
            report = db.execute("SELECT payload_json FROM reports WHERE job_id = ?", (job_id,)).fetchone()
        result["report"] = json.loads(report["payload_json"]) if report else None
        return result

    def list_reports(self, submission_id):
        with self._connection() as db:
            rows = db.execute(
                """SELECT reports.payload_json FROM reports
                   JOIN jobs ON jobs.job_id = reports.job_id
                   WHERE jobs.submission_id = ? ORDER BY reports.created_at""",
                (submission_id,),
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def mark_running(self, job_id):
        with self._connection() as db:
            db.execute("UPDATE jobs SET status='running', started_at=? WHERE job_id=? AND status='queued'",
                       (now_text(), job_id))

    def finish_success(self, job_id, report, report_id):
        """Сохраняет report и succeeded одним SQLite-транзакционным блоком."""
        with self._connection() as db:
            row = db.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row or row["status"] != "running":
                raise ValueError("Задание уже не выполняется")
            db.execute("INSERT INTO reports VALUES (?, ?, ?, ?)",
                       (report_id, job_id, json.dumps(report, ensure_ascii=False), now_text()))
            db.execute("UPDATE jobs SET status='succeeded', finished_at=? WHERE job_id=?",
                       (now_text(), job_id))

    def finish_failed(self, job_id, error_code):
        with self._connection() as db:
            db.execute("UPDATE jobs SET status='failed', error_code=?, finished_at=? "
                       "WHERE job_id=? AND status IN ('queued','running')",
                       (error_code, now_text(), job_id))

    def cancel_queued(self, job_id):
        with self._connection() as db:
            db.execute("UPDATE jobs SET status='cancelled', finished_at=? "
                       "WHERE job_id=? AND status='queued'", (now_text(), job_id))

    def mark_cancelled(self, job_id):
        with self._connection() as db:
            db.execute("UPDATE jobs SET status='cancelled', finished_at=? "
                       "WHERE job_id=? AND status IN ('queued','running')", (now_text(), job_id))

    def recover_unfinished(self):
        """Не запускает самовольно старые задания после рестарта: помечает их interrupted."""
        with self._connection() as db:
            cursor = db.execute(
                "UPDATE jobs SET status='failed', error_code='interrupted', finished_at=? "
                "WHERE status IN ('queued','running')", (now_text(),),
            )
        return cursor.rowcount
