"""Небольшие проверки для лабораторной 2. Запуск: python -m unittest."""

import json
import unittest
from pathlib import Path

from lab1.experiment import make_pairs, run
from lab1.similarity import evidence, get_ngrams, jaccard, safe_ngrams


ROOT = Path(__file__).resolve().parents[1]


class SimilarityTests(unittest.TestCase):
    def test_same_code_has_score_one(self):
        code = "def solve(items):\n    return sum(items)\n"
        features = set(get_ngrams(code))
        self.assertEqual(jaccard(features, features), 1.0)

    def test_comment_does_not_change_features(self):
        first = set(get_ngrams("value = 4\n"))
        second = set(get_ngrams("value = 4  # note\n"))
        self.assertEqual(first, second)

    def test_allowed_template_is_removed(self):
        code = "from typing import Iterable\n"
        features, reason = safe_ngrams(code, template=code.strip())
        self.assertEqual(features, {})
        self.assertEqual(reason, "insufficient_data")
        self.assertIsNone(jaccard(set(), set()))

    def test_syntax_error_is_marked_as_unknown(self):
        features, reason = safe_ngrams("def broken(:\n")
        self.assertEqual(features, {})
        self.assertTrue(reason.startswith("syntax_error:"))

    def test_evidence_has_original_line_numbers(self):
        template = "from typing import Iterable"
        code = template + "\n\ndef solve(values):\n    return sum(values)\n"
        found = evidence(code, code, template)
        self.assertTrue(found)
        self.assertGreaterEqual(found[0]["left_lines"][0], 3)


class PairRulesTests(unittest.TestCase):
    def test_corpus_pairs_use_different_students_and_same_assignment(self):
        with (ROOT / "data" / "submissions.jsonl").open(encoding="utf-8") as file:
            submissions = [json.loads(line) for line in file]
        with (ROOT / "data" / "pairs.jsonl").open(encoding="utf-8") as file:
            labels = [json.loads(line) for line in file]
        pairs = make_pairs(submissions, labels)
        self.assertGreaterEqual(len(pairs), 40)
        for pair in pairs:
            self.assertNotEqual(pair["left"]["student_id"], pair["right"]["student_id"])
            self.assertEqual(pair["left"]["assignment_id"], pair["right"]["assignment_id"])

    def test_family_splits_do_not_overlap(self):
        split = json.loads((ROOT / "data" / "split_manifest.json").read_text(encoding="utf-8"))
        groups = [set(split["submission_ids"][name]) for name in ("train", "validation", "test")]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])


class ReproducibilityTests(unittest.TestCase):
    def test_second_run_has_same_metrics_and_thresholds(self):
        first = run()
        second = run()
        self.assertEqual(first["metrics"], second["metrics"])
        self.assertEqual(first["thresholds_chosen_on_validation"],
                         second["thresholds_chosen_on_validation"])
        self.assertEqual(first["split_family_ids"], second["split_family_ids"])


if __name__ == "__main__":
    unittest.main()
