import hashlib
import json
from dataclasses import asdict
from typing import Protocol

from school_lab.models import AnalysisContext, AnalysisReport, Evidence, Finding, Submission, now_text
from school_lab.acceptance import submission_hash


def config_hash(context: AnalysisContext) -> str:
    value = {
        "assignment": asdict(context.assignment),
        "mode": context.mode,
        "version": context.version,
    }
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_report(submission: Submission, context: AnalysisContext, analyzer_id: str,
                version: str, finding: Finding) -> AnalysisReport:
    return AnalysisReport(
        submission_id=submission.submission_id,
        submission_hash=submission_hash(submission),
        analyzer_id=analyzer_id,
        analyzer_version=version,
        config_hash=config_hash(context),
        findings=(finding,),
        review_required=False,
        created_at=now_text(),
    )


class Analyzer(Protocol):
    analyzer_id: str
    analyzer_version: str
    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport: ...


class BaselineAnalyzer:
    analyzer_id = "baseline"
    analyzer_version = "1.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        found = "solve" in submission.code
        explanation = "В коде есть слово solve." if found else "Слово solve не найдено."
        explanation += " Одна проверка текста не доказывает правильность решения."
        evidence = ()
        if found:
            line = next(i for i, text in enumerate(submission.code.splitlines(), 1) if "solve" in text)
            evidence = (Evidence(submission.submission_id, "code", line, line),)
        return make_report(submission, context, self.analyzer_id, self.analyzer_version,
                           Finding("rubric_feedback", None, evidence, explanation))


class StubAnalyzer:
    analyzer_id = "model-stub"
    analyzer_version = "1.0"

    def analyze(self, submission: Submission, context: AnalysisContext) -> AnalysisReport:
        finding = Finding(
            "rubric_feedback", None, (),
            "Это локальный учебный stub. Он не проверял смысл и правильность решения.",
        )
        return make_report(submission, context, self.analyzer_id, self.analyzer_version, finding)


class AnalyzerRegistry:
    def __init__(self):
        self.factories: dict[str, type] = {}

    def register(self, name: str, factory: type) -> None:
        if name in self.factories:
            raise ValueError("Такой анализатор уже добавлен")
        self.factories[name] = factory

    def create(self, name: str) -> Analyzer:
        if name not in self.factories:
            raise ValueError("Неизвестный анализатор: " + name)
        return self.factories[name]()


class AnalysisService:
    def __init__(self, repository, registry: AnalyzerRegistry):
        self.repository = repository
        self.registry = registry

    def run(self, submission_id: str, name: str, context: AnalysisContext) -> AnalysisReport:
        submission = self.repository.get(submission_id)
        if submission is None:
            raise ValueError("Сначала нужно импортировать сдачу")
        analyzer = self.registry.create(name)
        report = analyzer.analyze(submission, context)
        if report.submission_hash != submission_hash(submission):
            raise ValueError("Анализатор вернул отчёт не для этой сдачи")
        if report.config_hash != config_hash(context):
            raise ValueError("Хеш конфигурации не совпадает")
        if not report.findings or not report.findings[0].explanation.strip():
            raise ValueError("В отчёте обязательно нужно объяснение")
        return report
