"""Повторяемый замер конечных повторов на локальном model stub."""

import asyncio
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from lab1.jobs import AnalyzerUnavailable, JobExecutor
from lab1.storage import SQLiteStore


class TwoFailuresThenSuccess:
    analyzer_id = "model-stub"
    version = "stub-1"

    def __init__(self):
        self.calls = {}

    async def analyze(self, submission):
        number = self.calls.get(submission["submission_id"], 0) + 1
        self.calls[submission["submission_id"]] = number
        if number <= 2:
            raise AnalyzerUnavailable("simulated temporary failure")
        return {"summary": "Stub completed the example.",
                "review_required": False, "analyzer_version": self.version}


async def measure(job_count=20, seed=42):
    with TemporaryDirectory() as folder:
        store = SQLiteStore(Path(folder) / "benchmark.sqlite")
        adapter = TwoFailuresThenSuccess()
        rng = random.Random(seed)
        executor = JobExecutor(store, {"model-stub": adapter}, concurrency_limit=3,
            queue_limit=job_count, max_attempts=3, backoff_base=0.001,
            backoff_cap=0.005, random_fn=rng.random)
        await executor.start()
        started = time.perf_counter()
        for index in range(job_count):
            submission_id = f"retry-{index:03d}"
            code = f"def solve_{index}(): return {index}"
            digest = hashlib.sha256(code.encode()).hexdigest()
            store.create_submission(submission_id, "benchmark", "synthetic", code, digest)
            executor.enqueue(store.get_submission(submission_id), "benchmark", "model-stub",
                             f"lab4-key-{index}")
        await executor.wait_idle()
        elapsed = time.perf_counter() - started
        jobs = [store.get_job_by_key(f"lab4-key-{index}") for index in range(job_count)]
        attempts = [store.list_attempts(job["job_id"]) for job in jobs]
        result = {
            "experiment": "lab4-transient-retry",
            "seed": seed,
            "jobs": job_count,
            "max_attempts": 3,
            "backoff_base_seconds": 0.001,
            "backoff_cap_seconds": 0.005,
            "seconds": round(elapsed, 6),
            "jobs_per_second": round(job_count / elapsed, 2),
            "total_attempts": sum(map(len, attempts)),
            "retries": sum(max(0, len(items) - 1) for items in attempts),
            "succeeded": sum(job["status"] == "succeeded" for job in jobs),
            "failed": sum(job["status"] == "failed" for job in jobs),
            "fallback_count": sum(bool(job["report"] and job["report"].get("fallback_from"))
                                  for job in jobs),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
        await executor.stop()
        return result


if __name__ == "__main__":
    output = asyncio.run(measure())
    Path("experiment_lab4.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
