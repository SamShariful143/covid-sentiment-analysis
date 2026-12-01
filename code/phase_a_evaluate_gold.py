#!/usr/bin/env python3
"""Evaluate fixed model predictions on the frozen 1,000-row gold set.

The script does not fit, tune, resample, or modify the gold set. It checks the
expected file hash and reports accuracy, macro-F1, per-class metrics, and a
confusion matrix for each prediction column.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

EXPECTED_GOLD_LABELS_SHA256 = "c929f42853178da93d5adb2f590ee34211af65624072252131d859a4caf26046"
EXPECTED_MASTER_FILE_SHA256 = "afe1c5150b45f8cee66a6f370d4bf1ff2dc473381c02811972f38e055c9ded3e"
REFERENCE_COLUMN = "Final_Label_MajorityVote"
DEFAULT_PREDICTION_COLUMNS = ["TextBlob_Label", "TFIDF_LR_Label", "LLM_Sentiment"]
LABELS = ["Negative", "Neutral", "Positive"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _confusion_matrix(y_true: list[str], y_pred: list[str]) -> list[list[int]]:
    matrix = [[0] * len(LABELS) for _ in range(len(LABELS))]
    for truth, prediction in zip(y_true, y_pred):
        matrix[LABELS.index(truth)][LABELS.index(prediction)] += 1
    return matrix


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    matrix = _confusion_matrix(y_true, y_pred)
    per_class = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for index, label in enumerate(LABELS):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(len(LABELS)) if row != index)
        fn = sum(matrix[index][col] for col in range(len(LABELS)) if col != index)
        support = sum(matrix[index])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "n": len(y_true),
        "accuracy": sum(1 for truth, prediction in zip(y_true, y_pred) if truth == prediction) / len(y_true),
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix_rows_true_columns_pred": matrix,
    }


def bootstrap_confidence_intervals(
    y_true: list[str], y_pred: list[str], seed: int = 12345, n_bootstraps: int = 2000
) -> dict:
    """Deterministic bootstrap 95% CIs for accuracy, macro-F1, and per-class F1."""
    import random

    rng = random.Random(seed)
    n = len(y_true)
    indices = list(range(n))
    acc_samples: list[float] = []
    macro_samples: list[float] = []
    per_class_samples: dict[str, list[float]] = {label: [] for label in LABELS}
    for _ in range(n_bootstraps):
        sample = [rng.choice(indices) for _ in range(n)]
        sample_true = [y_true[i] for i in sample]
        sample_pred = [y_pred[i] for i in sample]
        acc = sum(1 for truth, prediction in zip(sample_true, sample_pred) if truth == prediction) / n
        acc_samples.append(acc)
        matrix = _confusion_matrix(sample_true, sample_pred)
        f1s: list[float] = []
        for index, label in enumerate(LABELS):
            tp = matrix[index][index]
            fp = sum(matrix[row][index] for row in range(len(LABELS)) if row != index)
            fn = sum(matrix[index][col] for col in range(len(LABELS)) if col != index)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            per_class_samples[label].append(f1)
            f1s.append(f1)
        macro_samples.append(sum(f1s) / len(f1s))

    def interval(samples: list[float]) -> list[float]:
        ordered = sorted(samples)
        lower = ordered[int(0.025 * len(ordered))]
        upper = ordered[int(0.975 * len(ordered))]
        if lower > upper:
            raise SystemExit("Invalid interval: lower bound exceeds upper bound")
        if lower < 0.0 or upper > 1.0:
            raise SystemExit("Invalid interval: bounds outside [0, 1]")
        return [round(lower, 4), round(upper, 4)]

    return {
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "accuracy_95_ci": interval(acc_samples),
        "macro_f1_95_ci": interval(macro_samples),
        "per_class_f1_95_ci": {label: interval(values) for label, values in per_class_samples.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="gold_test_1000.csv or gold_sentiment_master.csv")
    parser.add_argument("--output", type=Path, required=True, help="JSON results path")
    args = parser.parse_args()

    observed_hash = sha256(args.input)
    expected_hash = EXPECTED_GOLD_LABELS_SHA256 if args.input.name == "gold_test_1000.csv" else EXPECTED_MASTER_FILE_SHA256
    if observed_hash != expected_hash:
        raise SystemExit(
            "Refusing to evaluate: gold-set SHA-256 does not match the frozen manifest. "
            f"Expected {expected_hash}; got {observed_hash}."
        )

    rows = read_rows(args.input)
    if len(rows) != 1000:
        raise SystemExit(f"Refusing to evaluate: expected 1,000 rows, got {len(rows)}.")
    if len({(row["UserName"], row["Tweet"]) for row in rows}) != 1000:
        raise SystemExit("Refusing to evaluate: duplicate user/tweet pairs found.")

    columns = [column for column in DEFAULT_PREDICTION_COLUMNS if column in rows[0]]
    if len(columns) != len(DEFAULT_PREDICTION_COLUMNS):
        missing = sorted(set(DEFAULT_PREDICTION_COLUMNS) - set(columns))
        raise SystemExit(f"Missing prediction columns: {missing}")

    y_true = [row[REFERENCE_COLUMN].strip() for row in rows]
    if set(y_true) != set(LABELS):
        raise SystemExit(f"Unexpected reference labels: {sorted(set(y_true))}")

    results = {
        "metadata": {
            "input_file": args.input.name,
            "gold_sha256": observed_hash,
        "comparison_set": args.input.name,
            "reference_column": REFERENCE_COLUMN,
            "labels_order": LABELS,
            "n_rows": len(rows),
            "test_only": True,
            "bootstrap": False,
        },
        "models": {},
        "bootstrap": {
            "n_bootstraps": 2000,
            "seed": 12345,
            "interval": "percentile",
            "level": 0.95,
        },
    }
    for column in columns:
        y_pred = [row[column].strip() for row in rows]
        unexpected = sorted(set(y_pred) - set(LABELS))
        if unexpected or any(value == "" for value in y_pred):
            raise SystemExit(f"Invalid labels in {column}: {unexpected}")
        results["models"][column] = {
            "point_estimate": evaluate(y_true, y_pred),
            "bootstrap_confidence_intervals": bootstrap_confidence_intervals(y_true, y_pred),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
