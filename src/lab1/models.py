from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class AIDeclaration:
    used: bool
    tool: str | None
    purpose: str | None
    verified_by_student: bool


@dataclass(frozen=True)
class Submission:
    schema_version: int
    submission_id: str
    student_id: str
    assignment_id: str
    submitted_at: str
    text: str
    code: str
    template_id: str | None
    ai_declaration: AIDeclaration

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Assignment:
    assignment_id: str
    allowed_template: str
    requirements: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    submission_id: str
    field: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Finding:
    kind: str
    score: float | None
    evidence: tuple[Evidence, ...]
    explanation: str


@dataclass(frozen=True)
class AnalysisContext:
    assignment: Assignment
    mode: str = "baseline"
    version: str = "1"


@dataclass(frozen=True)
class AnalysisReport:
    submission_id: str
    submission_hash: str
    analyzer_id: str
    analyzer_version: str
    config_hash: str
    findings: tuple[Finding, ...]
    review_required: bool
    created_at: str


def now_text() -> str:
    return datetime.now().astimezone().isoformat()
