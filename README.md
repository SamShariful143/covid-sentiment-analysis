# COVID-19 Quarantine Sentiment Analysis

A comprehensive methodological comparison of sentiment analysis approaches applied to U.S. Twitter discourse during the COVID-19 quarantine period (September 2021 – May 2022).

## Overview

This repository contains code, data, and documentation for the research project:

**"Evaluating Lexicon, Machine Learning, Transformer, and Pretrained Classifier Methods for Pandemic Sentiment Analysis: A Longitudinal Study of COVID-19 Quarantine Discourse (2021–2022)"**

The study benchmarks five sentiment analysis paradigms against a human-annotated gold standard:

1. **Lexicon-based**: TextBlob
2. **Classical ML**: TF-IDF + Logistic Regression
3. **Fine-tuned Transformers**: BERT, RoBERTa, COVID-Twitter-BERT
4. **Pretrained Classifier**: CardiffNLP Twitter sentiment model

## Key Findings

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| TF-IDF + Logistic Regression | 64.4% | 0.493 |
| RoBERTa-base (fine-tuned) | 47.3% ± 5.5% | — |
| CardiffNLP (pretrained) | 46.2% | — |
| TextBlob | 31.5% | — |

**Main result**: A well-calibrated supervised baseline (TF-IDF + LR) significantly outperformed fine-tuned transformers and pretrained models on pandemic-specific Twitter sentiment classification.

## Repository Structure

```
covid-sentiment-github/
├── README.md                 # Project overview (this file)
├── requirements.txt          # Python dependencies
├── .gitignore               # Files to exclude from git
├── LICENSE                  # MIT License
├── code/                    # Scripts and source code
│   ├── run_tfidf_lr_baseline.py
│   ├── evaluate_models.py
│   └── statistical_tests.py
├── notebooks/               # Jupyter notebooks
│   ├── BERT_Sentiment_Analysis.ipynb
│   ├── TextBlob_Analysis.ipynb
│   └── Exploratory_Analysis.ipynb
├── data/                    # Data files and schemas
│   ├── raw/                 # Original tweet data (not shared due to Twitter ToS)
│   ├── processed/           # Cleaned datasets
│   └── annotations/         # Human annotation guidelines
├── results/                 # Model outputs and metrics
│   ├── metrics/
│   ├── figures/
│   └── tables/
└── docs/                    # Documentation
    ├── ANNOTATION_GUIDELINES.md
    ├── DATA_SCHEMA.md
    └── REPRODUCIBILITY.md
```

## Data

### Dataset Summary

| Metric | Count |
|--------|-------|
| Raw tweets collected | 58,141 |
| After cleaning | 52,280 |
| Human-annotated gold standard | 1,000 |
| Coping/context corpus | 1,999 |
| Validation sample | 300 |

### Gold Standard Distribution

| Sentiment | Count | Percentage |
|-----------|-------|------------|
| Negative | 596 | 59.6% |
| Neutral | 337 | 33.7% |
| Positive | 67 | 6.7% |

### Data Availability

Due to Twitter's Terms of Service, raw tweet text cannot be shared directly. However, we provide:

- Tweet IDs for reproducibility (see `data/tweet_ids/`)
- Processed feature matrices (de-identified)
- Annotation schemas and guidelines

## Installation

### Requirements

- Python 3.8+
- See `requirements.txt` for full dependencies

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/covid-sentiment-analysis.git
cd covid-sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run TF-IDF + Logistic Regression Baseline

```bash
python code/run_tfidf_lr_baseline.py \
    --data data/processed/gold_standard.csv \
    --output results/metrics/
```

### Reproduce Statistical Tests

```bash
python code/statistical_tests.py \
    --predictions results/predictions/ \
    --output results/statistical_tests.json
```

## Methods

### Sentiment Analysis Pipeline

1. **Data Collection**: Twitter API with quarantine-related keywords
2. **Preprocessing**: Cleaning, deduplication, tokenization
3. **Annotation**: Three independent annotators, Fleiss' κ = 0.612
4. **Model Training**: Stratified 5-fold cross-validation for LR; separate train/test for transformers
5. **Evaluation**: McNemar tests, bootstrap 95% CI (5,000 resamples)

### Statistical Validation

- **Inter-annotator agreement**: Fleiss' κ = 0.612 (substantial)
- **Paired comparisons**: Exact McNemar tests
- **Confidence intervals**: Bootstrap with seed 20261124

## Citation

If you use this code or data, please cite:

```bibtex
@article{islam2026covid_sentiment,
  title={Evaluating Lexicon, Machine Learning, Transformer, and Pretrained Classifier Methods for Pandemic Sentiment Analysis: A Longitudinal Study of COVID-19 Quarantine Discourse (2021–2022)},
  author={Islam, Md Shariful and Abu Hasnat, Md},
  journal={To be submitted},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Md Shariful Islam**  
Email: Shariful.ict.cs.iium@gmail.com

**Dr. Md. Abu Hasnat**  
Assistant Professor & Additional Director of Research and Collaboration  
Department of Business Administration

## Acknowledgments

- University of Malaya (Master's in Data Science)
- International Islamic University Malaysia (Bachelor's in Computer Science)
