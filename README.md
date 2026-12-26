---
language:
- id
license: cc-by-sa-4.0
library_name: transformers
pipeline_tag: text-classification
tags:
- indonesian-nlp
- sarcasm-detection
- cross-platform
- robustness-eval
- reimplementation
model-index:
- name: indobert-base-p1-sarcasm-id-baseline
  results:
  - task:
      type: text-classification
      name: Sarcasm Detection
    dataset:
      name: w11wo/id_sarcasm (Twitter)
      type: hf-datasets
    metrics:
    - type: f1
      value: 0.710
      name: Sarcasm F1
    - type: f1
      value: 0.811
      name: Macro F1
    - type: accuracy
      value: 0.866
      name: Accuracy
    - type: auc
      value: 0.889
      name: ROC-AUC
- name: indobert-base-p1-sarcasm-id-balanced-groq
  results:
  - task:
      type: text-classification
      name: Sarcasm Detection
    dataset:
      name: w11wo/id_sarcasm (Twitter)
      type: hf-datasets
    metrics:
    - type: f1
      value: 0.727
      name: Sarcasm F1
    - type: f1
      value: 0.812
      name: Macro F1
    - type: accuracy
      value: 0.849
      name: Accuracy
    - type: auc
      value: 0.931
      name: ROC-AUC
---

# Indonesian Sarcasm Cross-Platform Re-Implementation

Re-implementation and cross-domain robustness benchmark inspired by **Maulana & Agastya (2026)**, *Mitigating Class Imbalance in Indonesian Sarcasm Detection: A Cross-Platform Transformer Study* (*Edumatic*, Vol. 10, No. 1, pp. 60–69; DOI: `10.29408/edumatic.v10i1.33724`).

Evaluates `indobenchmark/indobert-base-p1` for Indonesian sarcasm detection across Twitter and Reddit, comparing a `baseline` scenario against `balanced_groq` (Groq Qwen-3.8B synthetic augmentation applied to training split only).

---

## Table of Contents

1. [Key Results](#key-results)
2. [Published Models](#published-models)
3. [Dataset & Scope](#dataset--scope)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Reproduction](#reproduction)
7. [Citation](#citation)
8. [Commercial Inquiries](#commercial-inquiries)

---

## Key Results

Fine-tuned on `w11wo/id_sarcasm` community splits (`twitter_indonesia_sarcastic`, `reddit_indonesia_sarcastic`), audited for schema, duplicates, and license terms.

### Validation

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------|----------|----------|---------|----------------|
| baseline | 0.758 | 0.839 | 0.881 | 0.897 | 0.746 |
| balanced_groq | 0.770 | 0.841 | 0.873 | 0.936 | 0.851 |

### Test — Twitter (in-domain)

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------|----------|----------|---------|----------------|
| baseline | 0.710 | 0.811 | 0.866 | 0.889 | 0.657 |
| balanced_groq | 0.727 | 0.812 | 0.849 | 0.931 | 0.806 |

### Test — Reddit (cross-platform zero-shot)

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------|----------|----------|---------|----------------|
| baseline | 0.277 | 0.543 | 0.698 | 0.570 | 0.231 |
| balanced_groq | 0.319 | 0.435 | 0.459 | 0.497 | 0.506 |

> **Scope note:** Metrics here are cross-platform reproduction/adaptation rather than an exact 1:1 claim against all paper tables. The published study reports results on IdSarcasm Twitter splits plus Reddit and a manually labeled TikTok test set. Generative balancing (if enabled) is applied strictly to the training split with manual review.

---

## Published Models

| Model | HF Repo | Description |
|-------|---------|-------------|
| IndoBERT Sarcasm Baseline | [`artha-agastya/indobert-base-p1-sarcasm-id-baseline`](https://huggingface.co/artha-agastya/indobert-base-p1-sarcasm-id-baseline) | Standard fine-tune on Twitter+Reddit train splits |
| IndoBERT Sarcasm Balanced Groq | [`artha-agastya/indobert-base-p1-sarcasm-id-balanced-groq`](https://huggingface.co/artha-agastya/indobert-base-p1-sarcasm-id-balanced-groq) | Fine-tune with Groq Qwen-3.8B train-only augmentation |
| Reproducibility Artifacts | [`artha-agastya/indobert-sarcasm-id-repro-artifacts`](https://huggingface.co/artha-agastya/indobert-sarcasm-id-repro-artifacts`) | Run manifests, split definitions, and results JSON |

---

## Dataset & Scope

* **Source datasets:** Community splits from [`w11wo/id_sarcasm`](https://huggingface.co/w11wo/id_sarcasm) (`twitter_indonesia_sarcastic` and `reddit_indonesia_sarcastic`).
* **Licenses:** Audited for schema, duplicates, and license terms before training. Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets.
* **Leakage control:** Generative balancing applied strictly to the training split with manual review.

---

## Installation

```bash
git clone https://github.com/arthaAgastya/Indonesian-Sarcasm-Cross-Platform.git
cd Indonesian-Sarcasm-Cross-Platform

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or: pip install torch transformers datasets scikit-learn pandas tqdm
```

> No `requirements.txt` is tracked yet — install `torch`, `transformers`, `datasets`, `scikit-learn`, `pandas`, and `tqdm` manually if missing.

---

## Usage

### Inference (PyTorch)

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

LABELS = ["not_sarcastic", "sarcastic"]

model = AutoModelForSequenceClassification.from_pretrained(
    "artha-agastya/indobert-base-p1-sarcasm-id-baseline",
    num_labels=2,
)
tokenizer = AutoTokenizer.from_pretrained(
    "artha-agastya/indobert-base-p1-sarcasm-id-baseline",
)

text = "Wah, lagu ini bagus banget, nggak bosan-bosan deh!"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
pred = int(torch.argmax(logits, dim=-1).item())
print(f"Label: {LABELS[pred]}")
```

### Training

```bash
python -m src.train_eval \
  --model indobenchmark/indobert-base-p1 \
  --scenario baseline \
  --train-jsonl artifacts/train.jsonl \
  --val-jsonl artifacts/val.jsonl \
  --twitter-test artifacts/twitter_test.jsonl \
  --reddit-test artifacts/reddit_test.jsonl \
  --out-dir artifacts/runs \
  --epochs 12 \
  --batch-size 16 \
  --lr 2e-5
```

For Groq augmentation scenario:

```bash
python -m src.augment_groq \
  --input artifacts/train.jsonl \
  --output artifacts/train_balanced_groq.jsonl \
  --model qwen/qwen3.8-27b

python -m src.train_eval \
  --model indobenchmark/indobert-base-p1 \
  --scenario balanced_groq \
  --train-jsonl artifacts/train_balanced_groq.jsonl \
  --val-jsonl artifacts/val.jsonl \
  --twitter-test artifacts/twitter_test.jsonl \
  --reddit-test artifacts/reddit_test.jsonl \
  --out-dir artifacts/runs
```

### Data Audit

```bash
python -m src.data_audit \
  --input artifacts/train.jsonl \
  --report artifacts/audit_report.json
```

---

## Reproduction

Run artifacts are stored under `artifacts/runs/<model>_<scenario>/`:

- `results.json` — validation and per-domain test metrics
- `repro_manifest.json` — run configuration, seed, and environment snapshot

Example paths:

```
artifacts/runs/indobenchmark_indobert-base-p1_baseline/results.json
artifacts/runs/indobenchmark_indobert-base-p1_balanced_groq/results.json
```

Notebooks for interactive exploration:

- `notebooks/train_transformers.ipynb` — end-to-end training walkthrough
- `notebooks/smoke_test.ipynb` — quick inference smoke test

---

## Citation

```bibtex
@misc{agastya2026indonesiansarcasm,
  title={Indonesian Sarcasm Cross-Platform Re-Implementation},
  author={Agastya, I Made Artha},
  year={2026},
  url={https://github.com/arthaAgastya/Indonesian-Sarcasm-Cross-Platform}
}
```

Original study:

```bibtex
@article{maulana2026mitigating,
  title={Mitigating Class Imbalance in Indonesian Sarcasm Detection: A Cross-Platform Transformer Study},
  author={Maulana and Agastya},
  journal={Edumatic},
  volume={10},
  number={1},
  pages={60--69},
  year={2026},
  doi={10.29408/edumatic.v10i1.33724}
}
```

---

## Commercial Inquiries

For custom evaluation rubrics, red-teaming, or production NLP pipelines, see [SleepyNeuron](https://github.com/SleepyNeuron) (operated by PT. Artha Mandiri Sejahtera).

---
*Scope: Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets.*
