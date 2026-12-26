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
---

<h1 align="center">🎭 Indonesian Sarcasm Cross-Platform Re-Implementation</h1>

<p align="center">
  A reproducible cross-domain robustness benchmark for Indonesian sarcasm detection, evaluating <code>indobenchmark/indobert-base-p1</code> across Twitter and Reddit with a <code>baseline</code> vs. <code>balanced_groq</code> (Groq Qwen-3.8B train-only augmentation) comparison.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Transformers" src="https://img.shields.io/badge/🤗%20Transformers-ffcf4b?logo=huggingface&logoColor=black">
  <img alt="License" src="https://img.shields.io/badge/License-CC_BY--SA-4.0-lightgrey">
  <img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models-ffcf4b">
</p>

---

> Inspired by **Maulana & Agastya (2026)**, *Mitigating Class Imbalance in Indonesian Sarcasm Detection: A Cross-Platform Transformer Study* (*Edumatic*, Vol. 10, No. 1, pp. 60–69; DOI: `10.29408/edumatic.v10i1.33724`).

## 📊 Key Results

Fine-tuned on `w11wo/id_sarcasm` community splits (`twitter_indonesia_sarcastic`, `reddit_indonesia_sarcastic`), audited for schema, duplicates, and license terms.

### Validation

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------:|---------:|---------:|--------:|---------------:|
| `baseline` | 0.758 | 0.839 | 0.881 | 0.897 | 0.746 |
| `balanced_groq` | 0.770 | 0.841 | 0.873 | 0.936 | 0.851 |

### 🧪 Test — Twitter (in-domain)

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------:|---------:|---------:|--------:|---------------:|
| `baseline` | 0.710 | 0.811 | 0.866 | 0.889 | 0.657 |
| `balanced_groq` | 0.727 | 0.812 | 0.849 | 0.931 | 0.806 |

### 🌐 Test — Reddit (cross-platform zero-shot)

| Scenario | Sarcasm F1 | Macro F1 | Accuracy | ROC-AUC | Sarcasm Recall |
|----------|-----------:|---------:|---------:|--------:|---------------:|
| `baseline` | 0.277 | 0.543 | 0.698 | 0.570 | 0.231 |
| `balanced_groq` | 0.319 | 0.435 | 0.459 | 0.497 | 0.506 |

> **Scope note:** Metrics are cross-platform reproduction/adaptation rather than an exact 1:1 claim against all paper tables. The published study reports results on IdSarcasm Twitter splits plus Reddit and a manually labeled TikTok test set. Generative balancing (if enabled) is applied strictly to the training split with manual review.

## 🤖 Published Models

| Model | HF Repo | Description |
|-------|---------|-------------|
| IndoBERT Sarcasm Baseline | [`artha-agastya/indobert-base-p1-sarcasm-id-baseline`](https://huggingface.co/artha-agastya/indobert-base-p1-sarcasm-id-baseline) | Standard fine-tune on Twitter+Reddit train splits |
| IndoBERT Sarcasm Balanced Groq | [`artha-agastya/indobert-base-p1-sarcasm-id-balanced-groq`](https://huggingface.co/artha-agastya/indobert-base-p1-sarcasm-id-balanced-groq) | Fine-tune with Groq Qwen-3.8B train-only augmentation |
| Reproducibility Artifacts | [`artha-agastya/indobert-sarcasm-id-repro-artifacts`](https://huggingface.co/artha-agastya/indobert-sarcasm-id-repro-artifacts) | Run manifests, split definitions, and results JSON |

## 📚 Dataset & Scope

- **Source datasets:** Community splits from [`w11wo/id_sarcasm`](https://huggingface.co/w11wo/id_sarcasm) (`twitter_indonesia_sarcastic` and `reddit_indonesia_sarcastic`).
- **Licenses:** Audited for schema, duplicates, and license terms before training. Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets.
- **Leakage control:** Generative balancing applied strictly to the training split with manual review.

## 🛠 Installation

```bash
git clone https://github.com/arthaAgastya/Indonesian-Sarcasm-Cross-Platform.git
cd Indonesian-Sarcasm-Cross-Platform

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## ⚡ Usage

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

For the Groq augmentation scenario:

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

## 🔁 Reproduction

Run artifacts are stored under `artifacts/runs/<model>_<scenario>/`:

- `results.json` — validation and per-domain test metrics
- `repro_manifest.json` — run configuration, seed, and environment snapshot

Example paths:

```
artifacts/runs/indobenchmark_indobert-base-p1_baseline/results.json
artifacts/runs/indobenchmark_indobert-base-p1_balanced_groq/results.json
```

Interactive notebooks:

- `notebooks/train_transformers.ipynb` — end-to-end training walkthrough
- `notebooks/smoke_test.ipynb` — quick inference smoke test

## 📄 Citation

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

## 🤝 Commercial Inquiries

For custom evaluation rubrics, red-teaming, or production NLP pipelines, see [SleepyNeuron](https://github.com/SleepyNeuron) (operated by PT. Artha Mandiri Sejahtera).

---

<p align="center">
  Built with 🇮🇩 by <a href="https://github.com/arthaAgastya">I Made Artha Agastya</a> · CC-BY-SA-4.0
</p>
