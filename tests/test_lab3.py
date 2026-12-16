"""Проверки SQLite, очереди и учебного HTTP API для ЛР3."""

import asyncio
import hashlib
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from lab1.api import create_app
from lab1.jobs import (AnalyzerUnavailable, JobExecutor, QueueFull,
                       valid_report)
from lab1.storage import IdempotencyConflict, SQLiteStore


def make_submission(store, submission_id="s-1", code="def solve(): return 1"):
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    store.create_submission(submission_id, "student-1", "assignment-1", code, digest)
    return store.get_submission(submission_id)


class GateAnalyzer:
    analyzer_id = "gate"
    version = "1"

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.active = 0
        self.max_active = 0

    async def analyze(self, submission):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            await self.release.wait()
            return {"summary": "Готово", "review_required": False,
                    "analyzer_version": self.version}
        finally:
            self.active -= 1


class FailingAnalyzer:
    analyzer_id = "offline"
    version = "1"

    async def analyze(self, submission):
        raise AnalyzerUnavailable()


class InvalidAnalyzer:
    analyzer_id = "invalid"
    version = "1"

    async def analyze(self, submission):
        return {"secret": "unexpected"}


class StorageTests(unittest.TestCase):
    def test_success_and_report_roll_back_together(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "test.sqlite")
            submission = make_submission(store)
            executor = JobExecutor(store)
            job, _ = executor.enqueue(submission, "student-1", "baseline", "key-1")
            store.mark_running(job["job_id"])
            with store._connection() as db:
                db.execute("""CREATE TRIGGER reject_success BEFORE UPDATE OF status ON jobs
                              WHEN NEW.status='succeeded' BEGIN SELECT RAISE(ABORT, 'test'); END""")
            with self.assertRaises(Exception):
                store.finish_success(job["job_id"], {"summary": "ok"}, "r-1")
            saved = store.get_job(job["job_id"])
            self.assertEqual(saved["status"], "running")
            self.assertIsNone(saved["report"])

    def test_history_is_available_after_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite"
            store = SQLiteStore(path)
            submission = make_submission(store)
            executor = JobExecutor(store)
            job, _ = executor.enqueue(submission, "student-1", "baseline", "key-1")
            store.mark_running(job["job_id"])
            store.finish_success(job["job_id"], {
                "summary": "ok", "review_required": False, "analyzer_version": "1"
            }, "r-1")
            reopened = SQLiteStore(path)
            self.assertEqual(reopened.get_job(job["job_id"])["status"], "succeeded")
            self.assertEqual(len(reopened.list_reports("s-1")), 1)

    def test_unfinished_job_is_requeued_after_restart(self):
        async def scenario(path):
            store = SQLiteStore(path)
            submission = make_submission(store)
            executor = JobExecutor(store)
            job, _ = executor.enqueue(submission, "student-1", "baseline", "key-1")
            restarted = JobExecutor(SQLiteStore(path))
            await restarted.start()
            await asyncio.wait_for(restarted.wait_idle(), timeout=2)
            result = restarted.store.get_job(job["job_id"])
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(len(restarted.store.list_reports("s-1")), 1)
            await restarted.stop()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(scenario(Path(folder) / "test.sqlite"))


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def test_twenty_jobs_respect_limit_three(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "jobs.sqlite")
            adapter = GateAnalyzer()
            executor = JobExecutor(store, {"gate": adapter}, concurrency_limit=3,
                                   queue_limit=20, timeout_seconds=3)
            await executor.start()
            for index in range(20):
                submission = make_submission(store, f"s-{index}")
                executor.enqueue(submission, "student-1", "gate", f"key-{index}")
            while adapter.active < 3:
                await asyncio.wait_for(adapter.started.wait(), timeout=1)
                await asyncio.sleep(0)
            self.assertLessEqual(adapter.max_active, 3)
            adapter.release.set()
            await asyncio.wait_for(executor.wait_idle(), timeout=3)
            self.assertEqual(executor.max_active_count, 3)
            self.assertTrue(all(store.get_job_by_key(f"key-{i}")["status"] == "succeeded"
                                for i in range(20)))
            await executor.stop()

    async def test_queue_full_is_explicit_and_does_not_drop_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "jobs.sqlite")
            adapter = GateAnalyzer()
            executor = JobExecutor(store, {"gate": adapter}, concurrency_limit=1,
                                   queue_limit=1, timeout_seconds=3)
            await executor.start()
            first = make_submission(store, "s-1")
            executor.enqueue(first, "student-1", "gate", "key-1")
            await asyncio.wait_for(adapter.started.wait(), timeout=1)
            second = make_submission(store, "s-2")
            executor.enqueue(second, "student-1", "gate", "key-2")
            third = make_submission(store, "s-3")
            with self.assertRaises(QueueFull):
                executor.enqueue(third, "student-1", "gate", "key-3")
            self.assertIsNotNone(store.get_submission("s-3"))
            adapter.release.set()
            await asyncio.wait_for(executor.wait_idle(), timeout=3)
            await executor.stop()

    async def test_cancel_before_start_and_during_run(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "jobs.sqlite")
            adapter = GateAnalyzer()
            executor = JobExecutor(store, {"gate": adapter}, concurrency_limit=1,
                                   queue_limit=3, timeout_seconds=3)
            await executor.start()
            executor.enqueue(make_submission(store, "s-1"), "student-1", "gate", "key-1")
            await asyncio.wait_for(adapter.started.wait(), timeout=1)
            queued, _ = executor.enqueue(make_submission(store, "s-2"), "student-1", "gate", "key-2")
            cancelled = await executor.cancel(queued["job_id"])
            self.assertEqual(cancelled["status"], "cancelled")
            running = await executor.cancel(store.get_job_by_key("key-1")["job_id"])
            self.assertEqual(running["status"], "cancelled")
            adapter.release.set()
            await asyncio.wait_for(executor.wait_idle(), timeout=2)
            await executor.stop()

    async def test_timeout_unavailable_and_bad_response_have_separate_codes(self):
        class Slow(GateAnalyzer):
            async def analyze(self, submission):
                await asyncio.Event().wait()

        for analyzer_id, adapter, timeout, expected in (
            ("slow", Slow(), 0.02, "timeout"),
            ("offline", FailingAnalyzer(), 1, "unavailable"),
            ("invalid", InvalidAnalyzer(), 1, "invalid_response"),
        ):
            with self.subTest(analyzer=analyzer_id), tempfile.TemporaryDirectory() as folder:
                store = SQLiteStore(Path(folder) / "jobs.sqlite")
                executor = JobExecutor(store, {analyzer_id: adapter}, timeout_seconds=timeout)
                await executor.start()
                executor.enqueue(make_submission(store), "student-1", analyzer_id, "key")
                await asyncio.wait_for(executor.wait_idle(), timeout=2)
                job = store.get_job_by_key("key")
                self.assertEqual(job["status"], "succeeded")
                self.assertEqual(job["error_code"], expected)
                self.assertEqual(job["report"]["processing_error"], expected)
                await executor.stop()

    async def test_idempotency_replay_conflict_and_attempt_number(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "jobs.sqlite")
            executor = JobExecutor(store)
            submission = make_submission(store)
            first, replayed = executor.enqueue(submission, "student-1", "baseline", "same-key")
            replay, was_replayed = executor.enqueue(submission, "student-1", "baseline", "same-key")
            self.assertFalse(replayed)
            self.assertTrue(was_replayed)
            self.assertEqual(first["job_id"], replay["job_id"])
            changed = dict(submission, submission_hash="different")
            with self.assertRaises(IdempotencyConflict):
                executor.enqueue(changed, "student-1", "baseline", "same-key")
            store.finish_failed(first["job_id"], "timeout")
            retry, _ = executor.enqueue(submission, "student-1", "baseline", "retry-key")
            self.assertEqual(retry["attempt_no"], 2)


class ApiTests(unittest.TestCase):
    def test_api_creation_status_reports_and_access_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(Path(folder) / "api.sqlite")
            with TestClient(app) as client:
                student = {"Authorization": "Bearer student-demo-token"}
                created = client.post("/submissions", headers=student, json={
                    "submission_id": "api-s1", "assignment_id": "assignment-1",
                    "code": "def solve(): return 1",
                })
                self.assertEqual(created.status_code, 201)
                started = client.post("/submissions/api-s1/analysis", headers={
                    **student, "Idempotency-Key": "api-key-1",
                }, json={"analyzer_id": "baseline"})
                self.assertEqual(started.status_code, 202)
                job_id = started.json()["job_id"]
                replay = client.post("/submissions/api-s1/analysis", headers={
                    **student, "Idempotency-Key": "api-key-1",
                }, json={"analyzer_id": "baseline"})
                self.assertEqual(replay.json()["job_id"], job_id)
                for _ in range(50):
                    result = client.get(f"/jobs/{job_id}", headers=student)
                    if result.json()["status"] == "succeeded":
                        break
                    time.sleep(0.01)
                self.assertEqual(result.json()["status"], "succeeded")
                self.assertEqual(len(client.get("/submissions/api-s1/reports",
                                                headers=student).json()["reports"]), 1)
                stranger = {"Authorization": "Bearer other-student-token"}
                self.assertEqual(client.get(f"/jobs/{job_id}", headers=stranger).status_code, 404)
                other_teacher = {"Authorization": "Bearer other-teacher-token"}
                self.assertEqual(client.get(f"/jobs/{job_id}", headers=other_teacher).status_code, 404)
                self.assertEqual(client.get(f"/jobs/{job_id}").status_code, 401)
                self.assertEqual(client.post("/submissions", headers=student, json={
                    "submission_id": "not-assigned", "assignment_id": "other-assignment",
                    "code": "x = 1",
                }).status_code, 404)

    def test_teacher_can_read_only_own_assignment_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(Path(folder) / "api.sqlite")
            with TestClient(app) as client:
                student = {"Authorization": "Bearer student-demo-token"}
                client.post("/submissions", headers=student, json={
                    "submission_id": "api-s1", "assignment_id": "assignment-1", "code": "x=1"
                })
                self.assertEqual(client.get("/submissions/api-s1/reports", headers={
                    "Authorization": "Bearer teacher-demo-token"
                }).status_code, 200)
                self.assertEqual(client.get("/submissions/api-s1/reports", headers={
                    "Authorization": "Bearer other-teacher-token"
                }).status_code, 404)


if __name__ == "__main__":
    unittest.main()
