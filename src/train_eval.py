from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    preds = np.argmax(logits, axis=-1)

    prec, rec, f1_cls, _ = precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    acc = accuracy_score(labels, preds)
    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "sarcasm_f1": float(f1_cls[1]) if len(f1_cls) > 1 else 0.0,
        "sarcasm_precision": float(prec[1]) if len(prec) > 1 else 0.0,
        "sarcasm_recall": float(rec[1]) if len(rec) > 1 else 0.0,
        "roc_auc": auc,
    }


def run_experiment(
    model_name: str,
    scenario: str,
    train_jsonl: Path,
    val_jsonl: Path,
    test_files: dict[str, Path],
    output_dir: Path,
    max_length: int = 128,
    lr: float = 2e-5,
    batch_size: int = 16,
    epochs: int = 12,
    patience: int = 4,
    seed: int = 42,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def load_hf(path: Path) -> Dataset:
        df = pd.read_json(path, lines=True)[["text", "label"]]
        ds = Dataset.from_pandas(df, preserve_index=False)
        return ds.map(lambda x: tokenizer(x["text"], truncation=True, max_length=max_length), batched=True)

    train_ds = load_hf(train_jsonl)
    val_ds = load_hf(val_jsonl)

    run_dir = output_dir / f"{model_name.replace('/', '_')}_{scenario}"
    args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()

    results = {"model": model_name, "scenario": scenario, "val": trainer.evaluate(val_ds), "tests": {}}
    for domain, path in test_files.items():
        test_ds = load_hf(path)
        results["tests"][domain] = trainer.evaluate(test_ds)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--scenario", default="baseline")
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--val-jsonl", required=True, type=Path)
    parser.add_argument("--twitter-test", required=True, type=Path)
    parser.add_argument("--reddit-test", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("artifacts/runs"), type=Path)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    res = run_experiment(
        model_name=args.model,
        scenario=args.scenario,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        test_files={"twitter": args.twitter_test, "reddit": args.reddit_test},
        output_dir=args.out_dir,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    print(json.dumps(res, indent=2))