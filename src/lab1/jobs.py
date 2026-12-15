"""Ограниченная очередь заданий и одинаковый контракт для анализаторов."""

import asyncio
import hashlib
import json
import time
import uuid

from lab1.storage import IdempotencyConflict


class QueueFull(Exception):
    pass


class AnalyzerUnavailable(Exception):
    pass


class InvalidAnalyzerResponse(Exception):
    pass


def config_hash(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def valid_report(report):
    if not isinstance(report, dict):
        return False
    return (set(report) == {"summary", "review_required", "analyzer_version"}
            and isinstance(report["summary"], str)
            and bool(report["summary"].strip())
            and isinstance(report["review_required"], bool)
            and isinstance(report["analyzer_version"], str))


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
                 timeout_seconds=5.0, batch_size=5, mlflow_run_id=None):
        if concurrency_limit < 1 or queue_limit < 1 or timeout_seconds <= 0 or batch_size < 1:
            raise ValueError("Лимиты должны быть положительными")
        self.store = store
        self.adapters = adapters or {"baseline": DemoAnalyzer(), "model-stub": ModelStubAnalyzer()}
        self.concurrency_limit = concurrency_limit
        self.queue_limit = queue_limit
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size
        self.mlflow_run_id = mlflow_run_id
        self.queue = asyncio.Queue(maxsize=queue_limit)
        self._workers = []
        self._running = {}
        self._closing = False
        self.active_count = 0
        self.max_active_count = 0

    async def start(self):
        self.store.recover_unfinished()
        self._closing = False
        self._workers = [asyncio.create_task(self._worker())
                         for _ in range(self.concurrency_limit)]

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
                    "analyzer_version": adapter.version}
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
            report = await asyncio.wait_for(adapter.analyze(submission), timeout=self.timeout_seconds)
            if not valid_report(report):
                raise InvalidAnalyzerResponse("Анализатор вернул ответ неправильной формы")
            self.store.finish_success(job_id, report, str(uuid.uuid4()))
        except asyncio.TimeoutError:
            self.store.finish_failed(job_id, "timeout")
        except AnalyzerUnavailable:
            self.store.finish_failed(job_id, "unavailable")
        except InvalidAnalyzerResponse:
            self.store.finish_failed(job_id, "invalid_response")
        except asyncio.CancelledError:
            self.store.mark_cancelled(job_id)
            raise
        except Exception:
            self.store.finish_failed(job_id, "internal_error")
        finally:
            self.active_count -= 1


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
