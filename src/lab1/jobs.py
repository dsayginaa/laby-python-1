"""Ограниченная очередь заданий и одинаковый контракт для анализаторов."""

import asyncio
import hashlib
import json
import logging
import random
import time
import uuid

from lab1.storage import IdempotencyConflict

logger = logging.getLogger("lab1.jobs")


class QueueFull(Exception):
    pass


class AnalyzerUnavailable(Exception):
    pass


class InvalidAnalyzerResponse(Exception):
    pass


def config_hash(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def valid_report(report, submission=None):
    if not isinstance(report, dict):
        return False
    required = {"summary", "review_required", "analyzer_version"}
    allowed = required | {"analyzer_id", "processing_error", "fallback_from",
                          "criterion_status", "evidence"}
    return (required <= set(report) <= allowed
            and isinstance(report["summary"], str)
            and bool(report["summary"].strip())
            and isinstance(report["review_required"], bool)
            and isinstance(report["analyzer_version"], str)
            and ("criterion_status" not in report or report["criterion_status"] in
                 {"supported", "insufficient_evidence"})
            and ("evidence" not in report or isinstance(report["evidence"], list))
            and _valid_evidence(report.get("evidence", []), submission))


def _valid_evidence(evidence, submission):
    if not isinstance(evidence, list):
        return False
    lines = (submission or {}).get("code", "").splitlines()
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"line", "quote"}:
            return False
        line = item["line"]
        quote = item["quote"]
        if not isinstance(line, int) or isinstance(line, bool) or not 1 <= line <= len(lines):
            return False
        if not isinstance(quote, str) or not quote.strip() or quote not in lines[line - 1]:
            return False
    return True


class DemoAnalyzer:
    """Локальный baseline. Для настоящего AI-адаптера меняется только этот класс."""

    analyzer_id = "baseline"
    version = "1"

    async def analyze(self, submission):
        code = submission["code"]
        await asyncio.to_thread(self._check_code, code)
        has_function = "def " in code
        return {
            "summary": "В коде есть объявление функции." if has_function else "В коде не найдено объявление функции.",
            "review_required": not has_function,
            "analyzer_version": self.version,
        }

    @staticmethod
    def _check_code(code):
        # Имитация короткого синхронного CPU-проверочного шага.
        return sum(ord(char) for char in code)


class ModelStubAnalyzer:
    """Заглушка модели: работает локально и не вызывает внешние сервисы."""

    analyzer_id = "model-stub"
    version = "1"

    async def analyze(self, submission):
        await asyncio.sleep(0)
        return {
            "summary": "Это фиксированный ответ локальной заглушки.",
            "review_required": False,
            "analyzer_version": self.version,
        }


class JobExecutor:
    def __init__(self, store, adapters=None, concurrency_limit=3, queue_limit=16,
                 timeout_seconds=5.0, batch_size=5, mlflow_run_id=None,
                 max_attempts=3, backoff_base=0.1, backoff_cap=2.0,
                 random_fn=None, sleep_fn=None):
        if concurrency_limit < 1 or queue_limit < 1 or timeout_seconds <= 0 or batch_size < 1:
            raise ValueError("Лимиты должны быть положительными")
        self.store = store
        self.adapters = adapters or {"baseline": DemoAnalyzer(), "model-stub": ModelStubAnalyzer()}
        self.concurrency_limit = concurrency_limit
        self.queue_limit = queue_limit
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size
        self.mlflow_run_id = mlflow_run_id
        if max_attempts < 1 or backoff_base < 0 or backoff_cap < 0:
            raise ValueError("Параметры повторов должны быть неотрицательными")
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.random_fn = random_fn or random.random
        self.sleep_fn = sleep_fn or asyncio.sleep
        self.queue = asyncio.Queue(maxsize=queue_limit)
        self._workers = []
        self._running = {}
        self._closing = False
        self.active_count = 0
        self.max_active_count = 0

    async def start(self):
        restored = self.store.recover_unfinished(retry=True)
        self._closing = False
        self._workers = [asyncio.create_task(self._worker())
                         for _ in range(self.concurrency_limit)]
        for job_id in restored:
            if not self.queue.full():
                self.queue.put_nowait(job_id)
            else:
                self.store.finish_failed(job_id, "recovery_queue_full")

    async def stop(self):
        self._closing = True
        for task in list(self._running.values()):
            task.cancel()
        if self._running:
            await asyncio.gather(*list(self._running.values()), return_exceptions=True)
        # Остаток ограниченной очереди не теряем: сохраняем в базе как отменённый.
        while not self.queue.empty():
            job_id = self.queue.get_nowait()
            self.store.cancel_queued(job_id)
            self.queue.task_done()
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    def enqueue(self, submission, owner_id, analyzer_id, idempotency_key):
        adapter = self.adapters.get(analyzer_id)
        if adapter is None:
            raise ValueError("Неизвестный analyzer_id")
        submission_hash = submission["submission_hash"]
        settings = {"timeout_seconds": self.timeout_seconds, "batch_size": self.batch_size,
                    "analyzer_version": adapter.version, "max_attempts": self.max_attempts,
                    "backoff_base": self.backoff_base, "backoff_cap": self.backoff_cap}
        digest = config_hash(settings)
        prior = self.store.get_job_by_key(idempotency_key)
        if prior:
            same = (prior["submission_hash"] == submission_hash
                    and prior["analyzer_id"] == analyzer_id
                    and prior["config_hash"] == digest)
            if same:
                return prior, True
            raise IdempotencyConflict("Этот ключ уже использован для другого запроса")
        if self.queue.full():
            raise QueueFull("Очередь заполнена")
        job = {
            "job_id": str(uuid.uuid4()),
            "submission_id": submission["submission_id"],
            "submission_hash": submission_hash,
            "analyzer_id": analyzer_id,
            "analyzer_version": adapter.version,
            "config_hash": digest,
            "attempt_no": self.store.next_attempt_no(
                submission["submission_id"], analyzer_id, digest),
            "mlflow_run_id": self.mlflow_run_id,
            "idempotency_key": idempotency_key,
        }
        saved = self.store.create_job(job)
        self.queue.put_nowait(saved["job_id"])
        return saved, False

    async def cancel(self, job_id):
        job = self.store.get_job(job_id)
        if job is None:
            return None
        if job["status"] == "queued":
            self.store.cancel_queued(job_id)
            # Free the reserved queue slot immediately when the worker has not
            # picked this job up yet. The same event loop owns both operations.
            try:
                self.queue._queue.remove(job_id)
            except ValueError:
                pass
            else:
                self.queue.task_done()
        elif job["status"] == "running":
            task = self._running.get(job_id)
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return self.store.get_job(job_id)

    async def wait_idle(self):
        await self.queue.join()

    async def _worker(self):
        while True:
            job_id = await self.queue.get()
            try:
                job = self.store.get_job(job_id)
                if not job or job["status"] != "queued":
                    continue
                self.store.mark_running(job_id)
                task = asyncio.create_task(self._run_one(job_id))
                self._running[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    # Отмена самого job не должна убивать worker. При stop
                    # worker отдельно отменяется после очистки очереди.
                    pass
                finally:
                    self._running.pop(job_id, None)
            finally:
                self.queue.task_done()

    async def _run_one(self, job_id):
        job = self.store.get_job(job_id)
        submission = self.store.get_submission(job["submission_id"])
        adapter = self.adapters[job["analyzer_id"]]
        self.active_count += 1
        self.max_active_count = max(self.max_active_count, self.active_count)
        try:
            code = submission.get("code", "")
            if len(code) > 100_000:
                started = time.perf_counter()
                correlation_id = str(uuid.uuid4())
                self.store.finish_failed(job_id, "input_too_long")
                self.store.add_attempt(job_id, 1, "failed", 0, "input_too_long",
                                       adapter.version, correlation_id)
                self._log_attempt(job_id, 1, "input_too_long", started,
                                  adapter.version, correlation_id)
                return
            first_attempt = self.store.next_job_attempt_no(job_id)
            last_error = None
            for attempt_no in range(first_attempt, self.max_attempts + 1):
                correlation_id = str(uuid.uuid4())
                started = time.perf_counter()
                outcome = "failed"
                error_code = None
                try:
                    report = await asyncio.wait_for(adapter.analyze(submission), timeout=self.timeout_seconds)
                    if not valid_report(report, submission):
                        raise InvalidAnalyzerResponse("invalid_response")
                    report.setdefault("analyzer_id", adapter.analyzer_id)
                    outcome = "succeeded"
                    self.store.add_attempt(job_id, attempt_no, outcome,
                                           (time.perf_counter() - started) * 1000, None,
                                           adapter.version, correlation_id)
                    self.store.finish_success(job_id, report, str(uuid.uuid4()))
                    logger.info(json.dumps({"correlation_id": correlation_id, "job_id": job_id,
                        "attempt_no": attempt_no, "status": outcome,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        "error_code": None, "analyzer_version": adapter.version}))
                    return
                except asyncio.TimeoutError:
                    error_code = "timeout"
                except AnalyzerUnavailable:
                    error_code = "unavailable"
                except InvalidAnalyzerResponse:
                    error_code = "invalid_response"
                    # Malformed model output is permanent: do not retry it.
                    self.store.add_attempt(job_id, attempt_no, "failed",
                        (time.perf_counter() - started) * 1000, error_code,
                        adapter.version, correlation_id)
                    report = await self._fallback(adapter, error_code, submission)
                    self.store.finish_success(job_id, report, str(uuid.uuid4()))
                    self._log_attempt(job_id, attempt_no, error_code, started, adapter.version, correlation_id)
                    return
                except asyncio.CancelledError:
                    self.store.mark_cancelled(job_id)
                    raise
                except Exception:
                    error_code = "internal_error"
                    self.store.add_attempt(job_id, attempt_no, "failed",
                        (time.perf_counter() - started) * 1000, error_code,
                        adapter.version, correlation_id)
                    self.store.finish_failed(job_id, error_code)
                    self._log_attempt(job_id, attempt_no, error_code, started, adapter.version, correlation_id)
                    return

                self.store.add_attempt(job_id, attempt_no, "failed",
                    (time.perf_counter() - started) * 1000, error_code,
                    adapter.version, correlation_id)
                self._log_attempt(job_id, attempt_no, error_code, started, adapter.version, correlation_id)
                last_error = error_code
                if attempt_no < self.max_attempts:
                    # Equal jitter: half the capped exponential delay plus a random half.
                    ceiling = min(self.backoff_cap, self.backoff_base * (2 ** (attempt_no - 1)))
                    delay = ceiling * (0.5 + 0.5 * self.random_fn())
                    await self.sleep_fn(delay)
                    continue
                report = await self._fallback(adapter, error_code, submission)
                self.store.finish_success(job_id, report, str(uuid.uuid4()))
            else:
                # Recovery found that this job already used its retry budget.
                report = await self._fallback(adapter, last_error or "attempts_exhausted", submission)
                self.store.finish_success(job_id, report, str(uuid.uuid4()))
        except asyncio.CancelledError:
            # Cancellation from a shutdown/crash is recovered from the SQLite journal.
            raise
        finally:
            self.active_count -= 1

    async def _fallback(self, adapter, error_code, submission):
        baseline = self.adapters.get("baseline")
        if baseline is None or baseline is adapter:
            return {"summary": "Нужна ручная проверка: анализатор недоступен.",
                    "review_required": True, "analyzer_version": adapter.version,
                    "analyzer_id": "none", "processing_error": error_code,
                    "criterion_status": "insufficient_evidence", "evidence": []}
        # Fallback is deliberately identified; it never claims to be the original model.
        try:
            report = await asyncio.wait_for(baseline.analyze(submission), timeout=self.timeout_seconds)
        except Exception:
            report = {"summary": "Нужна ручная проверка: fallback не дал результата.",
                      "review_required": True, "analyzer_version": baseline.version}
        if not valid_report(report, submission):
            report = {"summary": "Нужна ручная проверка: ответ fallback не прошёл проверку.",
                      "review_required": True, "analyzer_version": baseline.version}
        report["analyzer_id"] = baseline.analyzer_id
        report["fallback_from"] = adapter.analyzer_id
        report["processing_error"] = error_code
        report["review_required"] = True
        report["criterion_status"] = "insufficient_evidence"
        report["evidence"] = []
        return report

    @staticmethod
    def _log_attempt(job_id, attempt_no, error_code, started, analyzer_version, correlation_id):
        logger.info(json.dumps({"correlation_id": correlation_id, "job_id": job_id,
            "attempt_no": attempt_no, "status": "failed",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "error_code": error_code, "analyzer_version": analyzer_version}))


class DelayedAnalyzer:
    """Адаптер для измерений: задержка имитирует I/O к внешней модели."""
    analyzer_id = "delayed-demo"
    version = "1"

    def __init__(self, delay_seconds=0.01):
        self.delay_seconds = delay_seconds
        self.active_count = 0
        self.max_active_count = 0

    async def analyze(self, submission):
        self.active_count += 1
        self.max_active_count = max(self.max_active_count, self.active_count)
        try:
            await asyncio.sleep(self.delay_seconds)
            return {"summary": "Учебный ответ.", "review_required": False,
                    "analyzer_version": self.version}
        finally:
            self.active_count -= 1


def run_benchmark(job_count=20, delay_seconds=0.01):
    """Сравнивает последовательную обработку и ограниченное число параллельных задач."""
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from lab1.storage import SQLiteStore

    async def measure(limit):
        with TemporaryDirectory() as folder:
            store = SQLiteStore(Path(folder) / "bench.sqlite")
            adapter = DelayedAnalyzer(delay_seconds)
            executor = JobExecutor(store, {"delayed-demo": adapter}, limit, job_count,
                                   timeout_seconds=2.0, batch_size=job_count)
            await executor.start()
            started = time.perf_counter()
            for index in range(job_count):
                submission_id = "bench-%02d" % index
                code = "def solve(value): return value + %d" % index
                digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
                store.create_submission(submission_id, "benchmark", "bench", code, digest)
                executor.enqueue(store.get_submission(submission_id), "benchmark", "delayed-demo",
                                 "bench-key-%02d" % index)
            await executor.wait_idle()
            elapsed = time.perf_counter() - started
            statuses = [store.get_job_by_key("bench-key-%02d" % index)["status"]
                        for index in range(job_count)]
            await executor.stop()
            return {"concurrency_limit": limit, "jobs": job_count,
                    "seconds": elapsed, "throughput_per_second": job_count / elapsed,
                    "errors": sum(status != "succeeded" for status in statuses),
                    "max_active": executor.max_active_count}

    async def both():
        sequential = await measure(1)
        concurrent = await measure(3)
        return {"workload": {"jobs": job_count, "delay_seconds": delay_seconds,
                             "kind": "искусственная I/O-задержка"},
                "sequential": sequential, "concurrent": concurrent}

    return asyncio.run(both())
