"""Запускает учебное сравнение token, TF-IDF и простого ML."""

from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from itertools import combinations
from pathlib import Path

from lab1.similarity import evidence, jaccard, safe_ngram_counts, safe_ngrams


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def read_corpus(path: Path):
    """Читает по одной строке, а не загружает весь JSONL сразу."""
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("строка должна быть объектом")
                yield row
            except (json.JSONDecodeError, ValueError) as error:
                yield {"line_no": line_no, "error": str(error)}


def load_data():
    submissions = list(read_corpus(DATA / "submissions.jsonl"))
    if any("error" in row for row in submissions):
        raise ValueError("В submissions.jsonl есть испорченная строка")
    pairs = list(read_corpus(DATA / "pairs.jsonl"))
    config = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((DATA / "split_manifest.json").read_text(encoding="utf-8"))
    if split_manifest["split_by"] != "family_id":
        raise ValueError("Разбиение должно учитывать family_id")
    families = split_manifest["families"]
    if len(set(families.values())) < 3:
        raise ValueError("Нужны train, validation и test")
    return submissions, pairs, config, split_manifest, families


def score_token(left, right, template, n):
    a, left_error = safe_ngrams(left["code"], n=n, template=template)
    b, right_error = safe_ngrams(right["code"], n=n, template=template)
    if left_error or right_error:
        return None
    return jaccard(set(a), set(b))


class SimpleTfidf:
    """Небольшой TF-IDF. Словарь считается только по train."""
    def fit(self, train_codes, n, template):
        self.n = n
        self.template = template
        docs = [Counter(safe_ngram_counts(code, n=n, template=template)[0]) for code in train_codes]
        self.idf = {}
        for feature in set().union(*(set(doc) for doc in docs)):
            count = sum(feature in doc for doc in docs)
            self.idf[feature] = math.log((1 + len(docs)) / (1 + count)) + 1
        return self

    def transform(self, code):
        counts = Counter(safe_ngram_counts(code, n=self.n, template=self.template)[0])
        values = {key: count * self.idf[key] for key, count in counts.items() if key in self.idf}
        length = math.sqrt(sum(value * value for value in values.values()))
        return {key: value / length for key, value in values.items()} if length else {}


def cosine(left, right):
    if not left or not right:
        return None
    return sum(value * right.get(key, 0.0) for key, value in left.items())


def ratio(left, right):
    long = max(len(left), len(right), 1)
    return min(len(left), len(right)) / long


def make_pairs(submissions, pair_rows):
    by_id = {row["submission_id"]: row for row in submissions}
    result = []
    for labels in pair_rows:
        left, right = by_id[labels["left_id"]], by_id[labels["right_id"]]
        if left["assignment_id"] != right["assignment_id"]:
            raise ValueError("Пара относится к разным заданиям")
        if left["student_id"] == right["student_id"]:
            raise ValueError("В паре должны быть разные студенты")
        result.append({"left": left, "right": right, **labels})
    return result


def metrics(rows, threshold):
    tp = fp = fn = tn = unknown = 0
    for label, score in rows:
        if score is None:
            unknown += 1
        elif score >= threshold and label:
            tp += 1
        elif score >= threshold:
            fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall
          else 0.0 if precision is not None and recall is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "unknown": unknown,
            "unknown_rate": unknown / len(rows) if rows else 0.0}


def choose_threshold(rows):
    options = sorted({0.0, 1.01} | {score for _, score in rows if score is not None})
    return max(options, key=lambda value: (
        metrics(rows, value)["f1"] if metrics(rows, value)["f1"] is not None else -1,
        value,
    ))


class TinyLogisticRegression:
    """Маленькая логистическая регрессия без дополнительных библиотек."""
    def fit(self, rows, labels):
        self.weights = [0.0] * len(rows[0])
        self.bias = 0.0
        step = 0.1
        for _ in range(1200):
            errors = []
            for row, label in zip(rows, labels):
                value = self.bias + sum(w * x for w, x in zip(self.weights, row))
                value = max(-30.0, min(30.0, value))
                errors.append(1.0 / (1.0 + math.exp(-value)) - label)
            count = max(1, len(rows))
            for i in range(len(self.weights)):
                grad = sum(error * row[i] for error, row in zip(errors, rows)) / count
                self.weights[i] -= step * grad
            self.bias -= step * sum(errors) / count
        return self

    def predict_score(self, row):
        value = self.bias + sum(w * x for w, x in zip(self.weights, row))
        value = max(-30.0, min(30.0, value))
        return 1.0 / (1.0 + math.exp(-value))


def benchmark(path: Path):
    result = []
    for size in (100, 1000, 5000):
        load_path = DATA / ("load-%d.jsonl" % size)
        times = []
        peaks = []
        for repeat in range(3):
            started = time.perf_counter()
            count = sum(1 for _ in read_corpus(load_path))
            times.append(time.perf_counter() - started)
            tracemalloc.start()
            count_again = sum(1 for _ in read_corpus(load_path))
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
            assert count == count_again == size
        result.append({"records": size, "repeats": 3,
                       "seconds_median": statistics.median(times),
                       "python_peak_bytes_median": statistics.median(peaks),
                       "seconds_runs": times, "peak_runs": peaks})
    return result


def diagnostics(pairs, template, n):
    """Сохраняет по одному примеру каждого типа для обсуждения на защите."""
    chosen = []
    for pair in pairs:
        kind = ("template_only" if pair.get("template_only") else
                "derived" if pair["derivation_relation"] else "independent")
        if kind in ("template_only", "derived", "independent") and kind not in [row["case"] for row in chosen]:
            token = score_token(pair["left"], pair["right"], template, n)
            chosen.append({
                "case": kind,
                "pair_id": pair["pair_id"],
                "expected_derivation_relation": bool(pair["derivation_relation"]),
                "token_score": token,
                "shared_evidence": evidence(pair["left"]["code"], pair["right"]["code"], template, n=n),
                "comment": {
                    "template_only": "Обе работы содержат разрешённый блок; он исключён из признаков.",
                    "derived": "Работы созданы из одного семейства; это учебная метка происхождения.",
                    "independent": "Работы из разных семейств всё равно могут иметь общие конструкции Python.",
                }[kind],
            })
    return chosen


def error_analysis(evaluated, thresholds, template, n):
    """Добавляет конкретные ошибки на test, не подбирая их по train/validation."""
    errors = []
    for method, rows in evaluated.items():
        for pair, label, score in rows["test"]:
            if score is None:
                category, predicted = "unknown", None
            else:
                predicted = score >= thresholds[method]
                category = "false_positive" if predicted and not label else (
                    "false_negative" if not predicted and label else None)
            if category:
                errors.append({
                    "method": method,
                    "category": category,
                    "pair_id": pair["pair_id"],
                    "expected_derivation_relation": label,
                    "predicted_derivation_relation": predicted,
                    "score": score,
                    "template_only": bool(pair.get("template_only")),
                    "shared_evidence": evidence(pair["left"]["code"], pair["right"]["code"],
                                                template, n=n),
                })
    template_error = next((row for row in errors
                           if row["template_only"] and row["category"] == "false_positive"), None)
    false_positive = next((row for row in errors if row["category"] == "false_positive"
                           and row is not template_error), None)
    false_negative = next((row for row in errors if row["category"] == "false_negative"), None)
    selected = [row for row in (template_error, false_positive, false_negative) if row]
    for row in errors:
        if len(selected) >= 3:
            break
        if row not in selected:
            selected.append(row)
    return selected[:3]


def run(output: Path | None = None):
    submissions, labels, config, split_manifest, split_for = load_data()
    n = int(config["token_n"])
    template = config["allowed_templates"][config["template_id"]]
    pairs = make_pairs(submissions, labels)
    for pair in pairs:
        left_family = pair["left"]["family_id"]
        right_family = pair["right"]["family_id"]
        if split_for[left_family] != split_for[right_family] or split_for[left_family] != pair["split"]:
            raise ValueError("В паре смешаны семейства разных частей данных")
    docs_by_split = {name: [row for row in submissions if split_for[row["family_id"]] == name]
                     for name in ("train", "validation", "test")}
    tfidf = SimpleTfidf().fit([row["code"] for row in docs_by_split["train"]], n, template)
    vectors = {row["submission_id"]: tfidf.transform(row["code"]) for row in submissions}

    scored = {}
    evaluated = {}
    for method in ("token", "tfidf", "ml"):
        scored[method] = {"train": [], "validation": [], "test": []}
        evaluated[method] = {"train": [], "validation": [], "test": []}

    def features(pair):
        left, right = pair["left"], pair["right"]
        token = score_token(left, right, template, n)
        vector = cosine(vectors[left["submission_id"]], vectors[right["submission_id"]])
        length = ratio(left["code"], right["code"])
        return [token or 0.0, vector or 0.0, length,
                float(token is None), float(vector is None)], token, vector

    vectors_by_split = {key: [] for key in ("train", "validation", "test")}
    pairs_by_split = {key: [] for key in ("train", "validation", "test")}
    for pair in pairs:
        split = split_for[pair["left"]["family_id"]]
        row, token, vector = features(pair)
        label = bool(pair["derivation_relation"])
        vectors_by_split[split].append((row, label))
        pairs_by_split[split].append(pair)
        scored["token"][split].append((label, token))
        scored["tfidf"][split].append((label, vector))
        evaluated["token"][split].append((pair, label, token))
        evaluated["tfidf"][split].append((pair, label, vector))

    classifier = TinyLogisticRegression().fit(
        [row for row, _ in vectors_by_split["train"]],
        [int(label) for _, label in vectors_by_split["train"]],
    )
    for split in ("validation", "test"):
        for row, label in vectors_by_split[split]:
            missing_all_features = bool(row[3] and row[4])
            score = None if missing_all_features else classifier.predict_score(row)
            scored["ml"][split].append((label, score))
            evaluated["ml"][split].append((pairs_by_split[split][len(evaluated["ml"][split])], label, score))

    thresholds = {}
    report_metrics = {}
    for method in scored:
        thresholds[method] = choose_threshold(scored[method]["validation"])
        report_metrics[method] = {
            "validation": metrics(scored[method]["validation"], thresholds[method]),
            "test": metrics(scored[method]["test"], thresholds[method]),
        }

    report = {
        "report_version": "lab2-experiment-1",
        "seed": 42,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "corpus_submissions": len(submissions),
        "labelled_pairs": len(pairs),
        "split_family_ids": {
            key: sorted(family for family, value in split_for.items() if value == key)
            for key in ("train", "validation", "test")
        },
        "thresholds_chosen_on_validation": thresholds,
        "metrics": report_metrics,
        "template_only_pairs": sum(bool(pair.get("template_only")) for pair in pairs),
        "diagnostic_examples": diagnostics(pairs, template, n),
        "test_error_analysis": error_analysis(evaluated, thresholds, template, n),
        "config": config,
        "corpus_manifest": "data/manifest.json",
        "split_manifest": "data/split_manifest.json",
        "benchmark": benchmark(DATA),
        "limitations": ["Корпус учебный и синтетический", "Результат означает только повод для ручного просмотра",
                        "tracemalloc измеряет Python-память, а не полную память процесса"],
    }
    target = output or (ROOT / "experiment.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        import mlflow
    except ImportError:
        report["mlflow"] = "Пакет mlflow не установлен; отчёт experiment.json создан локально."
    else:
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("python-lab-2")
        with mlflow.start_run(run_name="similarity-baselines"):
            mlflow.log_param("seed", 42)
            mlflow.log_param("token_n", 3)
            mlflow.log_param("split_by", "family_id")
            mlflow.log_artifact(str(target))
            mlflow.log_artifact(str(DATA / "manifest.json"))
            mlflow.log_artifact(str(DATA / "config.json"))
            mlflow.log_artifact(str(DATA / "split_manifest.json"))
            for method, methods in report_metrics.items():
                for split, values in methods.items():
                    for name in ("precision", "recall", "f1"):
                        if values[name] is not None:
                            mlflow.log_metric("%s_%s_%s" % (method, split, name), values[name])
        report["mlflow"] = "Результат записан в локальную папку mlruns."
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
