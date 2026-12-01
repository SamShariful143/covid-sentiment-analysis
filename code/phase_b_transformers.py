#!/usr/bin/env python3
"""Phase B: transformer baselines on the frozen gold set.

Run on a GPU machine (Colab / Kaggle / cluster). Not runnable offline.

  python phase_b_transformers.py zero-shot  --test gold_sentiment_master.csv --out zs.json
  python phase_b_transformers.py finetune   --train extension_350.csv --test gold_sentiment_master.csv --out ft.json

Guards: the test file hash must match the frozen gold set. Tweets in --test are
never used for training or threshold selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

LABELS = ["Negative", "Neutral", "Positive"]
GOLD_LABELS_SHA256 = "c929f42853178da93d5adb2f590ee34211af65624072252131d859a4caf26046"
GOLD_MASTER_SHA256 = "afe1c5150b45f8cee66a6f370d4bf1ff2dc473381c02811972f38e055c9ded3e"
REF = "Final_Label_MajorityVote"
TEXT = "Tweet"
SEEDS = [13, 42, 2024]
MODELS = ["bert-base-uncased", "roberta-base", "digitalepidemiologylab/covid-twitter-bert-v2"]
# Twitter-trained sentiment head; cardiffnlp labels are already negative/neutral/positive.
TWITTER_SENTIMENT = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_LEN = 128
CV_FOLDS = 5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path: Path, need_label: bool = True) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get(TEXT, "").strip()]
    if need_label:
        missing = [r for r in rows if r.get(REF, "").strip() not in LABELS]
        if missing:
            raise SystemExit(f"{path.name}: {len(missing)} rows without a valid {REF}")
    return rows


def check_test_set(path: Path) -> None:
    expected = GOLD_LABELS_SHA256 if path.name == "gold_test_1000.csv" else GOLD_MASTER_SHA256
    observed = sha256(path)
    if observed != expected:
        raise SystemExit(f"Test file hash mismatch. Expected {expected}, got {observed}.")


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    idx = {label: i for i, label in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    f1s, per_class = [], {}
    for i, label in enumerate(LABELS):
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(3) if r != i)
        fn = sum(m[i][c] for c in range(3) if c != i)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_class[label] = {"precision": prec, "recall": rec, "f1": f1, "support": sum(m[i])}
    return {
        "n": len(y_true),
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true),
        "macro_f1": sum(f1s) / 3,
        "per_class": per_class,
        "confusion_matrix": m,
    }


def bootstrap(y_true: list[str], y_pred: list[str], seed: int = 12345, n_boot: int = 2000) -> dict:
    import random

    rng = random.Random(seed)
    n = len(y_true)
    acc_s, macro_s = [], []
    class_s = {label: [] for label in LABELS}
    for _ in range(n_boot):
        pick = [rng.randrange(n) for _ in range(n)]
        r = evaluate([y_true[i] for i in pick], [y_pred[i] for i in pick])
        acc_s.append(r["accuracy"])
        macro_s.append(r["macro_f1"])
        for label in LABELS:
            class_s[label].append(r["per_class"][label]["f1"])

    def ci(vals: list[float]) -> list[float]:
        s = sorted(vals)
        return [round(s[int(0.025 * len(s))], 4), round(s[int(0.975 * len(s)) - 1], 4)]

    return {
        "accuracy_95_ci": ci(acc_s),
        "macro_f1_95_ci": ci(macro_s),
        "per_class_f1_95_ci": {k: ci(v) for k, v in class_s.items()},
    }


def mcnemar(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> dict:
    """Exact McNemar on discordant pairs (binomial test, two-sided)."""
    from math import comb

    b = sum(a == t != c for t, a, c in zip(y_true, pred_a, pred_b))
    c = sum(c_ == t != a for t, a, c_ in zip(y_true, pred_a, pred_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return {"b": b, "c": c, "p_value": min(1.0, p)}


def zero_shot(test_path: Path, out: Path) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    check_test_set(test_path)
    rows = read_rows(test_path)
    tok = AutoTokenizer.from_pretrained(TWITTER_SENTIMENT)
    mdl = AutoModelForSequenceClassification.from_pretrained(TWITTER_SENTIMENT)
    mdl.eval()
    y_true = [r[REF].strip() for r in rows]
    y_pred = []
    # cardiffnlp/twitter-roberta-base-sentiment-latest uses id2label: {0: 'negative', 1: 'neutral', 2: 'positive'}
    label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            batch = [r[TEXT] for r in rows[start:start + 32]]
            enc = tok(batch, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            logits = mdl(**enc).logits
            preds = logits.argmax(dim=-1).tolist()
            y_pred.extend(label_map.get(i, "Neutral") for i in preds)
    result = {"model": TWITTER_SENTIMENT, "point_estimate": evaluate(y_true, y_pred),
              "bootstrap": bootstrap(y_true, y_pred), "predictions": y_pred}
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{result['point_estimate']['accuracy']:.3f} acc | {result['point_estimate']['macro_f1']:.3f} macro-F1")


def finetune(train_path: Path, test_path: Path, out: Path, epochs: int = 3) -> None:
    import numpy as np
    import torch
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    check_test_set(test_path)
    train_rows, test_rows = read_rows(train_path), read_rows(test_path)
    train_texts = {r[TEXT] for r in train_rows}
    overlap = train_texts & {r[TEXT] for r in test_rows}
    if overlap:
        raise SystemExit(f"Leakage: {len(overlap)} test tweets appear in the training file.")

    y_test = [r[REF].strip() for r in test_rows]
    test_texts = [r[TEXT] for r in test_rows]
    train_y = np.array([LABELS.index(r[REF].strip()) for r in train_rows])
    train_x = [r[TEXT] for r in train_rows]

    class _DS(Dataset):
        def __init__(self, texts, labels, tok):
            self.enc = tok(texts, truncation=True, max_length=MAX_LEN, padding=True)
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[i])
            return item

    results = {}
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        per_seed = []
        for seed in SEEDS:
            # Class weights from the training fold only; seeds fix split and init.
            torch.manual_seed(seed)
            np.random.seed(seed)
            skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
            fold_scores = []
            for tr_idx, va_idx in skf.split(train_x, train_y):
                counts = np.bincount(train_y[tr_idx], minlength=3).clip(min=1)
                weights = torch.tensor(len(tr_idx) / (3 * counts), dtype=torch.float)
                model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
                loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
                loader = DataLoader(_DS([train_x[i] for i in tr_idx], train_y[tr_idx], tok),
                                    batch_size=16, shuffle=True)
                model.train()
                for _ in range(epochs):
                    for batch in loader:
                        opt.zero_grad()
                        loss_fn(model(**batch).logits, batch["labels"]).backward()
                        opt.step()
                val_loader = DataLoader(_DS([train_x[i] for i in va_idx], train_y[va_idx], tok),
                                        batch_size=32)
                model.eval()
                preds = []
                with torch.no_grad():
                    for batch in val_loader:
                        preds.extend(model(**batch).logits.argmax(-1).tolist())
                fold_scores.append(evaluate([LABELS[i] for i in train_y[va_idx]],
                                            [LABELS[i] for i in preds])["macro_f1"])
            # Train once on all training data and evaluate on the frozen test set.
            counts = np.bincount(train_y, minlength=3).clip(min=1)
            weights = torch.tensor(len(train_y) / (3 * counts), dtype=torch.float)
            model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
            loader = DataLoader(_DS(train_x, train_y, tok), batch_size=16, shuffle=True)
            model.train()
            for _ in range(epochs):
                for batch in loader:
                    opt.zero_grad()
                    loss_fn(model(**batch).logits, batch["labels"]).backward()
                    opt.step()
            test_loader = DataLoader(_DS(test_texts, [0] * len(test_texts), tok), batch_size=32)
            model.eval()
            preds = []
            with torch.no_grad():
                for batch in test_loader:
                    preds.extend(model(**batch).logits.argmax(-1).tolist())
            y_pred = [LABELS[i] for i in preds]
            per_seed.append({
                "seed": seed,
                "cv_macro_f1_mean": float(np.mean(fold_scores)),
                "cv_macro_f1_sd": float(np.std(fold_scores)),
                "test": evaluate(y_test, y_pred),
                "bootstrap": bootstrap(y_test, y_pred, seed=seed),
                "predictions": y_pred,
            })
        accs = [s["test"]["accuracy"] for s in per_seed]
        results[name] = {
            "runs": per_seed,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_sd": float(np.std(accs)),
        }
        print(f"{name}: acc {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zero-shot")
    z.add_argument("--test", type=Path, required=True)
    z.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("finetune")
    f.add_argument("--train", type=Path, required=True)
    f.add_argument("--test", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    if a.cmd == "zero-shot":
        zero_shot(a.test, a.out)
    else:
        finetune(a.train, a.test, a.out, a.epochs)


if __name__ == "__main__":
    main()
