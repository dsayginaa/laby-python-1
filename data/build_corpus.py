"""Создаёт маленький корпус только из выдуманных примеров."""

import hashlib
import json
from itertools import combinations
from pathlib import Path


DATA = Path(__file__).resolve().parent
TEMPLATE = "from typing import Iterable"

SOLUTIONS = [
    "def solve(values):\n    total = 0\n    for number in values:\n        if number >= 0:\n            total += number * number\n    return total\n",
    "def solve(values):\n    return sum(number * number for number in values if number >= 0)\n",
    "def solve(values):\n    good = filter(lambda number: number >= 0, values)\n    squares = map(lambda number: number ** 2, good)\n    return sum(squares)\n",
    "def solve(values):\n    total = 0\n    index = 0\n    while index < len(values):\n        number = values[index]\n        if number >= 0:\n            total += number ** 2\n        index += 1\n    return total\n",
    "def square_if_positive(number):\n    if number < 0:\n        return 0\n    return number ** 2\n\ndef solve(values):\n    return sum(square_if_positive(number) for number in values)\n",
    "def solve(values):\n    squares = [number ** 2 for number in values if number >= 0]\n    return sum(squares)\n",
    "import math\n\ndef solve(values):\n    total = 0\n    for number in values:\n        if number >= 0:\n            total += math.pow(number, 2)\n    return int(total)\n",
    "def positive_squares(values):\n    for number in values:\n        if number >= 0:\n            yield number * number\n\ndef solve(values):\n    return sum(positive_squares(values))\n",
    "def solve(values):\n    total = 0\n    for number in values:\n        if number < 0:\n            continue\n        total = total + number ** 2\n    return total\n",
    "def solve(values):\n    result = sum(map(lambda item: item * item, (item for item in values if item >= 0)))\n    return result\n",
]


def make_variants(source, family):
    renamed = source.replace("values", "numbers").replace("number", "item")
    commented = "# Учебный вариант семейства %02d\n" % family + source.replace("total = 0", "total=0")
    return [source, commented, renamed]


def stable_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    submissions = []
    family_members = {}
    for family, source in enumerate(SOLUTIONS):
        family_id = "family-%02d" % family
        ids = []
        for variant, code in enumerate(make_variants(source, family)):
            submission_id = "lab2-%02d-%d" % (family, variant)
            student_id = "student-%02d-%d" % (family, variant)
            if family == 0 and variant == 1:
                # Вторая версия того же студента: такие пары в сравнении пропускаются.
                student_id = "student-00-0"
            row = {
                "schema_version": 1,
                "submission_id": submission_id,
                "student_id": student_id,
                "assignment_id": "assignment-squares",
                "submitted_at": "2026-10-%02dT10:00:00+03:00" % (family + 1),
                "text": "Синтетический учебный пример. Семейство и вариант заданы создателем корпуса.",
                "code": TEMPLATE + "\n\n" + code,
                "template_id": "template-import",
                "ai_declaration": {
                    "used": False, "tool": None, "purpose": None,
                    "verified_by_student": True,
                },
                "family_id": family_id,
                "origin": ["base", "formatting", "renamed"][variant],
            }
            submissions.append(row)
            ids.append(submission_id)
        family_members[family_id] = ids

    with (DATA / "lab2_submissions.jsonl").open("w", encoding="utf-8") as file:
        for row in submissions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    pairs = []
    split_for = {}
    for family in range(10):
        split_for["family-%02d" % family] = "train" if family < 4 else "validation" if family < 7 else "test"
    for split in ("train", "validation", "test"):
        families = [family for family, value in split_for.items() if value == split]
        candidates = []
        for left_family, right_family in combinations(families, 2):
            for left_id in family_members[left_family]:
                for right_id in family_members[right_family]:
                    left = next(row for row in submissions if row["submission_id"] == left_id)
                    right = next(row for row in submissions if row["submission_id"] == right_id)
                    if left["student_id"] != right["student_id"]:
                        candidates.append((left_id, right_id, False, left_family, right_family))
        # Отдельно добавляем пары одной исходной работы и её преобразований.
        for family in families:
            ids = family_members[family]
            for left_id, right_id in combinations(ids, 2):
                left = next(row for row in submissions if row["submission_id"] == left_id)
                right = next(row for row in submissions if row["submission_id"] == right_id)
                if left["student_id"] != right["student_id"]:
                    candidates.append((left_id, right_id, True, family, family))

        for left_id, right_id, related, left_family, right_family in candidates:
            pairs.append({
                "pair_id": "pair-%04d" % (len(pairs) + 1),
                "left_id": left_id,
                "right_id": right_id,
                "derivation_relation": related,
                "template_only": False,
                "split": split,
                "origin": "derived_from_same_source" if related else "independent_solution_families",
                "label_note": "Происхождение примера; это не решение о нарушении.",
            })

    # Пять отрицательных примеров также имеют разрешённый общий блок.
    # Этот блок должен быть исключён при подсчёте сходства.
    added = {"train": 0, "validation": 0, "test": 0}
    target_counts = {"train": 2, "validation": 2, "test": 1}
    for pair in pairs:
        split = pair["split"]
        if not pair["derivation_relation"] and added[split] < target_counts[split]:
            pair["template_only"] = True
            added[split] += 1

    with (DATA / "pairs.jsonl").open("w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")

    manifest = {
        "processing_version": "corpus-1",
        "description": "Выдуманные данные, созданные для проверки лабораторной работы.",
        "items": [
            {"submission_id": row["submission_id"], "assignment_id": row["assignment_id"],
             "family_id": row["family_id"], "origin": row["origin"],
             "submission_hash": stable_hash(row)}
            for row in sorted(submissions, key=lambda value: value["submission_id"])
        ],
    }
    (DATA / "lab2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    config = {
        "config_version": "token-tfidf-1",
        "token_n": 3,
        "template_id": "template-import",
        "allowed_templates": {"template-import": TEMPLATE},
        "split_by": "family_id",
        "train_families": sorted(f for f, v in split_for.items() if v == "train"),
        "validation_families": sorted(f for f, v in split_for.items() if v == "validation"),
        "test_families": sorted(f for f, v in split_for.items() if v == "test"),
        "processing_version": "corpus-1",
    }
    (DATA / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    split_manifest = {
        "split_version": "family-split-1",
        "split_by": "family_id",
        "seed": 42,
        "families": {key: value for key, value in sorted(split_for.items())},
        "submission_ids": {
            name: sorted(row["submission_id"] for row in submissions if split_for[row["family_id"]] == name)
            for name in ("train", "validation", "test")
        },
    }
    (DATA / "split_manifest.json").write_text(
        json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for size in (100, 1000, 5000):
        path = DATA / ("load-%d.jsonl" % size)
        with path.open("w", encoding="utf-8") as file:
            for index in range(size):
                row = {"submission_id": "load-%d" % index,
                       "student_id": "load-student-%d" % index,
                       "assignment_id": "load-only", "family_id": "load-family",
                       "code": "def solve(value):\n    return value + %d\n" % (index % 17)}
                file.write(json.dumps(row) + "\n")

    print("Записей ЛР2:", len(submissions))
    print("Размеченных пар:", len(pairs))
    print("template_only:", sum(pair["template_only"] for pair in pairs))


if __name__ == "__main__":
    main()
