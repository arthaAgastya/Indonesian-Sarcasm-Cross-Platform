from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported format: {path}")


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def audit_and_prepare(
    input_path: Path,
    text_col: str,
    label_col: str,
    out_dir: Path,
    platform: str,
    test_size: float = 0.15,
    val_size: float = 0.10,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(input_path)

    for col in (text_col, label_col):
        if col not in df.columns:
            raise KeyError(f"Missing column '{col}'. Available: {list(df.columns)}")

    df = df[[text_col, label_col]].dropna().copy()
    df["text"] = df[text_col].map(normalize_text)
    df["label"] = df[label_col].astype(int)
    df["platform"] = platform
    df["text_hash"] = df["text"].map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())

    raw_rows = len(df)
    df = df.drop_duplicates(subset=["text_hash"]).reset_index(drop=True)

    train_val_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    rel_val = val_size / max(1e-9, (1.0 - test_size))
    train_df, val_df = train_test_split(
        train_val_df, test_size=rel_val, stratify=train_val_df["label"], random_state=seed
    )

    train_df[["text", "label", "platform", "text_hash"]].to_json(
        out_dir / f"{platform}_train.jsonl", orient="records", lines=True, force_ascii=False
    )
    val_df[["text", "label", "platform", "text_hash"]].to_json(
        out_dir / f"{platform}_val.jsonl", orient="records", lines=True, force_ascii=False
    )
    test_df[["text", "label", "platform", "text_hash"]].to_json(
        out_dir / f"{platform}_test.jsonl", orient="records", lines=True, force_ascii=False
    )

    summary = {
        "platform": platform,
        "raw_non_null_rows": raw_rows,
        "dedup_rows": len(df),
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "train_label_dist": train_df["label"].value_counts().to_dict(),
        "test_label_dist": test_df["label"].value_counts().to_dict(),
    }
    (out_dir / f"{platform}_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--platform", required=True, choices=["twitter", "reddit"])
    parser.add_argument("--out-dir", default=Path("artifacts/splits"), type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_and_prepare(args.input, args.text_col, args.label_col, args.out_dir, args.platform), indent=2))