import json
from pathlib import Path

from school_lab.acceptance import SubmissionService
from school_lab.validation import SubmissionError, decode_json


def import_jsonl(path: Path, service: SubmissionService) -> dict:
    result = {"accepted": [], "duplicate": [], "errors": []}
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            try:
                raw = decode_json(line)
                accepted = service.accept(raw)
                result[accepted.status].append(accepted.submission_id)
            except SubmissionError as error:
                result["errors"].append({"line_no": line_no, **error.to_dict()})
    return result


def write_manifest(path: Path, submissions: list) -> None:
    from school_lab.acceptance import submission_hash

    rows = [
        {
            "submission_id": item.submission_id,
            "assignment_id": item.assignment_id,
            "submission_hash": submission_hash(item),
        }
        for item in sorted(submissions, key=lambda row: row.submission_id)
    ]
    manifest = {"processing_version": "import-1", "items": rows}
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
