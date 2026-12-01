# Annotation Guidelines for COVID-19 Twitter Sentiment Data

## Overview
This document describes the annotation process used to create the gold-standard dataset for evaluating sentiment analysis methods on COVID-19 quarantine-related tweets.

## Dataset Description
- **Total tweets annotated:** 1,000
- **Time period:** September 2021 – May 2022
- **Inter-annotator agreement:** Fleiss' κ = 0.612 (substantial agreement)

## Sentiment Categories

### Primary Sentiment Labels
1. **Positive** – Tweets expressing optimism, gratitude, hope, or helpful information
2. **Negative** – Tweets expressing fear, anxiety, anger, frustration, or distress
3. **Neutral** – Tweets that are informational, factual, or don't express clear sentiment

### Coping Mechanism Categories (Secondary)
Based on Lazarus and Folkman's Transactional Model of Stress and Coping:

1. **Problem-Focused Coping** – Active attempts to solve the problem or change the situation
2. **Emotion-Focused Coping** – Attempts to manage emotional response (seeking support, acceptance, positive reframing)
3. **Avoidance** – Passive responses, denial, or avoidance of the situation
4. **No Coping Mention** – Coping mechanisms not discussed

## Annotation Process

### Step 1: Initial Labeling
- Each tweet was independently labeled by 2 annotators
- Annotators had backgrounds in NLP and social media analysis
- Training session provided before annotation began

### Step 2: Resolution
- Disagreements resolved through discussion
- Third annotator consulted if consensus not reached
- Final labels determined by majority vote

### Step 3: Quality Control
- Weekly inter-annotator checks
- Random sample re-annotation to monitor consistency
- Guidelines clarification as needed during annotation

## Example Annotations

### Positive Example
```
Tweet: "Finally got my vaccination appointment! So grateful to the healthcare workers."
Label: Positive
Coping: Problem-Focused (seeking solution)
```

### Negative Example
```
Tweet: "Anxiety is through the roof today. Can't sleep, can't focus. This pandemic never ends."
Label: Negative
Coping: Emotion-Focused (expressing distress)
```

### Neutral Example
```
Tweet: "New COVID-19 guidelines released by WHO today. Here's what you need to know..."
Label: Neutral
Coping: No Coping Mention
```

## Important Notes

- **Sarcasm/Irony:** When detected, annotate the intended meaning (not literal)
- **Mixed Sentiment:** Choose the dominant sentiment
- **Non-English Tweets:** Use transliteration if available; otherwise mark as "unsure"
- **Health Misinformation:** Do NOT flag as negative sentiment; mark for review separately

## Citation
If using this dataset, please cite:
```
Islam, M.S., & Hasnat, M.A. (2026). Evaluating Lexicon, Machine Learning, 
Transformer, and Pretrained Classifier Methods for Pandemic Sentiment 
Analysis: A Longitudinal Study of COVID-19 Quarantine Discourse (2021–2022).
```
