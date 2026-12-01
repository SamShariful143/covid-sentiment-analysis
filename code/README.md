# Code Directory

This directory contains all Python scripts used in the COVID-19 Sentiment Analysis project.

## Files

| File | Description |
|------|-------------|
| `run_tfidf_lr_baseline.py` | TF-IDF + Logistic Regression baseline with 5-fold cross-validation and bootstrap confidence intervals |

## Usage

### TF-IDF + Logistic Regression Baseline

```bash
cd code
python run_tfidf_lr_baseline.py ../data/gold_test_1000.csv --out-dir ../results/tfidf_lr_run
```

**Requirements:**
- Python 3.8+
- pandas, numpy, scikit-learn

**Output:**
- `tfidf_lr_oof_predictions.csv` — Out-of-fold predictions for each tweet
- `tfidf_lr_metrics.json` — Accuracy, macro-F1, per-class metrics, and 95% CIs
- `tfidf_lr_confusion_matrix.csv` — Confusion matrix (rows=true, columns=pred)

**Reproducibility:**
- Input file hash-verified against frozen gold standard
- All random seeds fixed (split seed: 42, bootstrap seed: 20261124)
- 5-fold stratified cross-validation ensures no data leakage

## Adding New Scripts

When adding new experiment scripts, follow these conventions:
1. Use `argparse` for command-line arguments
2. Save outputs to `results/` directory
3. Include `--seed` parameter for reproducibility
4. Document dependencies in project `requirements.txt`
