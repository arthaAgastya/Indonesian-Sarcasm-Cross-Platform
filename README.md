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

# Indonesian Sarcasm Cross-Platform Re-Implementation

Re-implementation and cross-domain robustness benchmark inspired by **Maulana & Agastya (2026)**, *Mitigating Class Imbalance in Indonesian Sarcasm Detection: A Cross-Platform Transformer Study* (*Edumatic*, Vol. 10, No. 1, pp. 60–69; DOI: `10.29408/edumatic.v10i1.33724`).

## Dataset & Scope Note
* **Source datasets in this repo:** Community splits from `w11wo/id_sarcasm` (`twitter_indonesia_sarcastic` and `reddit_indonesia_sarcastic`), audited for schema, duplicates, and license terms before training.
* **Difference from paper:** The published study reports results on IdSarcasm Twitter splits plus Reddit and a manually labeled TikTok test set; therefore, metrics here are for cross-platform reproduction/adaptation rather than an exact 1:1 claim against all paper tables.
* **Leakage control:** Generative balancing (if enabled) is applied strictly to the training split with manual review.

## Models & Metrics to Track
* Architectures: `indobert-base`, `indobert-large`, `xlm-roberta-base`, `xlm-roberta-large`.
* Primary reporting: Sarcasm-class F1, Macro-F1, minority recall, confusion matrices, and ROC-AUC under zero-shot transfer.

## Commercial Inquiries
For custom evaluation rubrics, red-teaming, or production NLP pipelines, see [SleepyNeuron](https://github.com/SleepyNeuron) (operated by PT. Artha Mandiri Sejahtera).
