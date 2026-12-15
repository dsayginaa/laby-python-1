import json
from datetime import datetime

from school_lab.models import AIDeclaration, Submission


class SubmissionError(Exception):
    def __init__(self, code: str, field: str, message: str):
        super().__init__(message)
        self.code = code
        self.field = field
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "field": self.field, "message": self.message}


FIELDS = {
    "schema_version", "submission_id", "student_id", "assignment_id",
    "submitted_at", "text", "code", "template_id", "ai_declaration",
}
AI_FIELDS = {"used", "tool", "purpose", "verified_by_student"}


def decode_json(line: str) -> object:
    try:
        return json.loads(line)
    except json.JSONDecodeError as error:
        raise SubmissionError("invalid_json", "json", f"JSON не читается, столбец {error.colno}") from error


def parse_submission(raw: object) -> Submission:
    if not isinstance(raw, dict):
        raise SubmissionError("schema_error", "submission", "Ожидается JSON-объект")
    unknown = set(raw) - FIELDS
    if unknown:
        name = sorted(unknown)[0]
        raise SubmissionError("schema_error", name, "Неизвестное поле")
    missing = FIELDS - set(raw)
    if missing:
        name = sorted(missing)[0]
        raise SubmissionError("schema_error", name, "Не хватает обязательного поля")

    version = raw["schema_version"]
    if type(version) is not int or version != 1:
        raise SubmissionError("schema_error", "schema_version", "Поддерживается целое значение 1")

    def required_text(name: str) -> str:
        value = raw[name]
        if not isinstance(value, str) or not value.strip():
            raise SubmissionError("schema_error", name, "Нужно непустое текстовое значение")
        return value

    submitted_at = required_text("submitted_at")
    try:
        moment = datetime.fromisoformat(submitted_at)
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError
    except ValueError as error:
        raise SubmissionError("schema_error", "submitted_at", "Укажи дату и часовой пояс") from error

    for name in ("text", "code"):
        if not isinstance(raw[name], str):
            raise SubmissionError("schema_error", name, "Ожидается текст")
    if not raw["text"].strip() and not raw["code"].strip():
        raise SubmissionError("schema_error", "text/code", "Текст и код не должны быть пустыми одновременно")

    template_id = raw["template_id"]
    if template_id is not None and (not isinstance(template_id, str) or not template_id.strip()):
        raise SubmissionError("schema_error", "template_id", "Нужна непустая строка или null")

    declaration = raw["ai_declaration"]
    if not isinstance(declaration, dict):
        raise SubmissionError("schema_error", "ai_declaration", "Ожидается объект")
    if set(declaration) != AI_FIELDS:
        raise SubmissionError("schema_error", "ai_declaration", "Проверь поля декларации")
    if type(declaration["used"]) is not bool or type(declaration["verified_by_student"]) is not bool:
        raise SubmissionError("schema_error", "ai_declaration", "used и verified_by_student должны быть true/false")
    for name in ("tool", "purpose"):
        if declaration[name] is not None and not isinstance(declaration[name], str):
            raise SubmissionError("schema_error", f"ai_declaration.{name}", "Ожидается текст или null")
    if declaration["used"] and not all((declaration["tool"] or "").strip() and (declaration["purpose"] or "").strip()):
        raise SubmissionError("schema_error", "ai_declaration", "Если used=true, заполни tool и purpose")

    return Submission(
        schema_version=1,
        submission_id=required_text("submission_id"),
        student_id=required_text("student_id"),
        assignment_id=required_text("assignment_id"),
        submitted_at=submitted_at,
        text=raw["text"],
        code=raw["code"],
        template_id=template_id,
        ai_declaration=AIDeclaration(**declaration),
    )
