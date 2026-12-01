#!/usr/bin/env python3
"""Reproducible 5-fold out-of-fold TF-IDF + Logistic Regression benchmark.

The 1,000-tweet human-labelled file is used for stratified cross-validation:
each tweet is predicted by a model fitted without that tweet. This is not an
external held-out test. Use gold_test_1000.csv, not the prediction-augmented
master file, as the canonical input.

Example:
  python run_tfidf_lr_baseline.py gold_test_1000.csv --out-dir tfidf_lr_run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

LABELS = ["Negative", "Neutral", "Positive"]
SEED = 42
FOLDS = 5
FROZEN_GOLD_SHA256 = "c929f42853178da93d5adb2f590ee34211af65624072252131d859a4caf26046"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "confusion_matrix_rows_true_columns_pred": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
    }


def bootstrap(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    samples = {"accuracy": [], "macro_f1": [], **{f"{label}_f1": [] for label in LABELS}}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        result = metrics(y_true[idx], y_pred[idx])
        samples["accuracy"].append(result["accuracy"])
        samples["macro_f1"].append(result["macro_f1"])
        for label in LABELS:
            samples[f"{label}_f1"].append(result["per_class"][label]["f1"])

    def ci(values: list[float]) -> list[float]:
        return [round(float(x), 4) for x in np.quantile(values, [0.025, 0.975])]

    return {
        "n_bootstraps": n_boot,
        "seed": seed,
        "interval": "percentile",
        "accuracy_95_ci": ci(samples["accuracy"]),
        "macro_f1_95_ci": ci(samples["macro_f1"]),
        "per_class_f1_95_ci": {label: ci(samples[f"{label}_f1"]) for label in LABELS},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path, help="frozen gold_test_1000.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("tfidf_lr_run"))
    parser.add_argument("--bootstraps", type=int, default=5000)
    args = parser.parse_args()

    observed_hash = sha256(args.csv_path)
    if observed_hash != FROZEN_GOLD_SHA256:
        raise SystemExit(
            "Refusing to run: input hash does not match frozen gold_test_1000.csv. "
            f"Expected {FROZEN_GOLD_SHA256}; got {observed_hash}."
        )

    gold = pd.read_csv(args.csv_path, encoding="utf-8-sig")
    required = {"Tweet", "Final_Label_MajorityVote"}
    if missing := required - set(gold.columns):
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    if len(gold) != 1000 or gold["Tweet"].isna().any():
        raise SystemExit("Expected exactly 1,000 non-empty tweets in frozen gold data.")
    texts = gold["Tweet"].astype(str).to_numpy()
    y_true = gold["Final_Label_MajorityVote"].astype(str).to_numpy()
    if set(y_true) != set(LABELS):
        raise SystemExit(f"Unexpected labels: {sorted(set(y_true))}")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000, ngram_range=(1, 2), min_df=2, stop_words="english"
        )),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    y_pred = cross_val_predict(pipeline, texts, y_true, cv=folds, method="predict", n_jobs=1)
    result = metrics(y_true, y_pred)
    result["bootstrap_confidence_intervals"] = bootstrap(y_true, y_pred, args.bootstraps, 20261124)
    result["metadata"] = {
        "input_file": args.csv_path.name,
        "input_sha256": observed_hash,
        "evaluation_protocol": "stratified_5_fold_out_of_fold_cross_validation",
        "labels_order": LABELS,
        "folds": FOLDS,
        "split_seed": SEED,
        "tfidf": {"max_features": 5000, "ngram_range": [1, 2], "min_df": 2, "stop_words": "english"},
        "logistic_regression": {"max_iter": 1000, "class_weight": "balanced", "random_state": SEED},
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = gold[["Tweet", "Final_Label_MajorityVote"]].copy()
    output["TFIDF_LR_OOF_Label"] = y_pred
    output.to_csv(args.out_dir / "tfidf_lr_oof_predictions.csv", index=False, encoding="utf-8")
    (args.out_dir / "tfidf_lr_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(
        result["confusion_matrix_rows_true_columns_pred"],
        index=[f"true_{label}" for label in LABELS],
        columns=[f"pred_{label}" for label in LABELS],
    ).to_csv(args.out_dir / "tfidf_lr_confusion_matrix.csv")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
