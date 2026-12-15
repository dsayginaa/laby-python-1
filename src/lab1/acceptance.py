from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

from lab1.models import Submission
from lab1.validation import SubmissionError, parse_submission


def stable_hash(value: object) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def submission_hash(value: Submission) -> str:
    return stable_hash(value.to_dict())


class Repository(Protocol):
    def get(self, submission_id: str) -> Submission | None: ...
    def add(self, submission: Submission) -> None: ...


class MemoryRepository:
    def __init__(self):
        self.items: dict[str, Submission] = {}

    def get(self, submission_id: str) -> Submission | None:
        return self.items.get(submission_id)

    def add(self, submission: Submission) -> None:
        self.items[submission.submission_id] = submission


@dataclass(frozen=True)
class Acceptance:
    status: str
    submission_id: str
    content_hash: str


class SubmissionService:
    def __init__(self, repository: Repository):
        self.repository = repository

    def accept(self, raw: object) -> Acceptance:
        value = parse_submission(raw)
        digest = submission_hash(value)
        old = self.repository.get(value.submission_id)
        if old is not None:
            if submission_hash(old) == digest:
                return Acceptance("duplicate", value.submission_id, digest)
            raise SubmissionError("conflict", "submission_id", "Для другой версии нужен новый ID")
        self.repository.add(value)
        return Acceptance("accepted", value.submission_id, digest)
