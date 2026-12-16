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
                    created_at TEXT NOT NULL,
                    ai_declaration TEXT NOT NULL DEFAULT ''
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
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(job_id),
                    attempt_no INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms REAL NOT NULL DEFAULT 0,
                    error_code TEXT,
                    analyzer_version TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(job_id, attempt_no)
                );
                CREATE TABLE IF NOT EXISTS teacher_decisions (
                    decision_id TEXT PRIMARY KEY,
                    report_id TEXT NOT NULL REFERENCES reports(report_id),
                    teacher_id TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK(outcome IN
                        ('no_issue','needs_clarification','policy_violation')),
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(submissions)")}
            if "ai_declaration" not in columns:
                db.execute("ALTER TABLE submissions ADD COLUMN ai_declaration TEXT NOT NULL DEFAULT ''")

    def create_submission(self, submission_id, owner_id, assignment_id, code, submission_hash,
                          ai_declaration=""):
        with self._connection() as db:
            db.execute(
                """INSERT INTO submissions
                   (submission_id, owner_id, assignment_id, code, submission_hash, created_at, ai_declaration)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (submission_id, owner_id, assignment_id, code, submission_hash, now_text(), ai_declaration),
            )

    def get_submission(self, submission_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM submissions WHERE submission_id = ?", (submission_id,)).fetchone()
        return dict(row) if row else None

    def get_job_by_key(self, idempotency_key):
        with self._connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        return self.get_job(row["job_id"]) if row else None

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

    def next_job_attempt_no(self, job_id):
        with self._connection() as db:
            row = db.execute(
                "SELECT COALESCE(MAX(attempt_no), 0) + 1 AS next_no FROM attempts WHERE job_id=?",
                (job_id,),
            ).fetchone()
        return int(row["next_no"])

    def get_job(self, job_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            result = dict(row)
            report = db.execute("SELECT report_id, payload_json FROM reports WHERE job_id = ?", (job_id,)).fetchone()
        result["report"] = json.loads(report["payload_json"]) if report else None
        result["report_id"] = report["report_id"] if report else None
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
            if not row:
                raise ValueError("Задание не найдено")
            if row["status"] == "succeeded":
                existing = db.execute("SELECT report_id FROM reports WHERE job_id=?", (job_id,)).fetchone()
                return existing["report_id"]
            if row["status"] != "running":
                raise ValueError("Задание уже не выполняется")
            db.execute("INSERT INTO reports VALUES (?, ?, ?, ?)",
                       (report_id, job_id, json.dumps(report, ensure_ascii=False), now_text()))
            db.execute("UPDATE jobs SET status='succeeded', error_code=?, finished_at=? WHERE job_id=?",
                       (report.get("processing_error"), now_text(), job_id))
        return report_id

    def add_attempt(self, job_id, attempt_no, status, duration_ms, error_code,
                    analyzer_version, correlation_id):
        with self._connection() as db:
            db.execute("""INSERT OR REPLACE INTO attempts
                (job_id, attempt_no, status, duration_ms, error_code,
                 analyzer_version, correlation_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (job_id, attempt_no, status, duration_ms, error_code,
                 analyzer_version, correlation_id, now_text()))

    def list_attempts(self, job_id):
        with self._connection() as db:
            rows = db.execute("SELECT * FROM attempts WHERE job_id=? ORDER BY attempt_no",
                              (job_id,)).fetchall()
        return [dict(row) for row in rows]

    def record_decision(self, report_id, teacher_id, outcome, rationale):
        if outcome not in {"no_issue", "needs_clarification", "policy_violation"}:
            raise ValueError("Недопустимый вариант решения")
        if outcome == "policy_violation" and not rationale.strip():
            raise ValueError("Для policy_violation нужно пояснение")
        import uuid
        decision_id = str(uuid.uuid4())
        with self._connection() as db:
            db.execute("INSERT INTO teacher_decisions VALUES (?, ?, ?, ?, ?, ?)",
                       (decision_id, report_id, teacher_id, outcome, rationale.strip(), now_text()))
        return self.get_decision(decision_id)

    def get_decision(self, decision_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM teacher_decisions WHERE decision_id=?",
                             (decision_id,)).fetchone()
        return dict(row) if row else None

    def list_decisions(self, report_id):
        with self._connection() as db:
            rows = db.execute("SELECT * FROM teacher_decisions WHERE report_id=? ORDER BY created_at, decision_id",
                              (report_id,)).fetchall()
        return [dict(row) for row in rows]

    def decisions_for_submission(self, submission_id):
        with self._connection() as db:
            rows = db.execute("""SELECT d.* FROM teacher_decisions d
                JOIN reports r ON r.report_id=d.report_id
                JOIN jobs j ON j.job_id=r.job_id
                WHERE j.submission_id=? ORDER BY d.created_at, d.decision_id""",
                (submission_id,)).fetchall()
        return [dict(row) for row in rows]

    def report_owner_context(self, report_id):
        with self._connection() as db:
            row = db.execute("""SELECT s.owner_id, s.assignment_id, j.job_id
                FROM reports r JOIN jobs j ON j.job_id=r.job_id
                JOIN submissions s ON s.submission_id=j.submission_id
                WHERE r.report_id=?""", (report_id,)).fetchone()
        return dict(row) if row else None

    def ping(self):
        with self._connection() as db:
            db.execute("SELECT 1").fetchone()
        return True

    def diagnostic_summary(self):
        with self._connection() as db:
            status_rows = db.execute("SELECT status, COUNT(*) AS count FROM jobs GROUP BY status").fetchall()
            attempt_row = db.execute("SELECT COUNT(*) AS count, COALESCE(SUM(duration_ms), 0) AS duration_ms FROM attempts").fetchone()
            retry_row = db.execute("SELECT COUNT(*) AS count FROM attempts WHERE attempt_no > 1").fetchone()
        return {"jobs_by_status": {r["status"]: r["count"] for r in status_rows},
                "attempt_count": attempt_row["count"],
                "duration_ms": round(attempt_row["duration_ms"], 2),
                "retry_count": retry_row["count"]}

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

    def recover_unfinished(self, retry=False):
        """На старте можно безопасно вернуть незавершённые задания в очередь."""
        with self._connection() as db:
            if retry:
                rows = db.execute("SELECT job_id FROM jobs WHERE status IN ('queued','running')").fetchall()
                db.execute("UPDATE jobs SET status='queued', error_code='interrupted_requeued', "
                           "started_at=NULL, finished_at=NULL WHERE status IN ('queued','running')")
                return [row["job_id"] for row in rows]
            cursor = db.execute(
                "UPDATE jobs SET status='failed', error_code='interrupted', finished_at=? "
                "WHERE status IN ('queued','running')", (now_text(),),
            )
        return cursor.rowcount
