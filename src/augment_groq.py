import argparse
import json
import os
import random
import re
import time
from pathlib import Path
import pandas as pd
from groq import Groq

PROMPT_TEMPLATE = """Kamu adalah asisten augmentasi data NLP untuk deteksi sarkasme Bahasa Indonesia gaya Twitter.
Tugas: hasilkan {n} kalimat sarkasme baru (label=1) yang bervariasi, alami, dan menyerupai contoh di bawah.
Aturan:
- Pertahankan token <username>, <link>, atau <hashtag> bila relevan dengan gaya Twitter.
- Jangan beri awalan nomor, bullet, atau label [SYNTH_DRY_RUN].
- Hindari menyalin kata demi kata dari contoh.
- Keluarkan HANYA JSON array berisi tepat {n} string (tanpa markdown fence jika memungkinkan).

Contoh sarkasme:
{examples}
"""

def extract_json_list(raw: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        arr = json.loads(text[start : end + 1])
        return [x.strip() for x in arr if isinstance(x, str) and x.strip()]
    except json.JSONDecodeError:
        return []

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--model", type=str, default="qwen/qwen3.8-27b")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY belum di-set di environment.")

    rng = random.Random(args.seed)
    train_df = pd.read_json(args.train_jsonl, lines=True)
    counts = train_df["label"].value_counts().to_dict()
    maj_label = max(counts, key=counts.get)
    min_label = min(counts, key=counts.get)
    deficit = int(counts[maj_label] - counts[min_label])

    pos_texts = train_df[train_df["label"] == min_label]["text"].astype(str).tolist()
    if deficit <= 0:
        print("Dataset sudah seimbang, tidak ada baris yang perlu digenerasi.")
        return

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    synth_path = args.out_jsonl.with_suffix(".synth_only.jsonl")

    seen: set[str] = set(train_df["text"].astype(str).str.lower().str.strip())
    synth_rows: list[dict] = []

    if synth_path.exists():
        existing = pd.read_json(synth_path, lines=True)
        for rec in existing.to_dict(orient="records"):
            t = str(rec.get("text", "")).strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                synth_rows.append(rec)
        print(f"Resume dari {synth_path}: {len(synth_rows)}/{deficit} baris sintetis.")

    client = Groq()

    while len(synth_rows) < deficit:
        n_req = min(args.batch_size, deficit - len(synth_rows))
        seeds = rng.sample(pos_texts, k=min(8, len(pos_texts)))
        examples = "\n".join(f"- {s}" for s in seeds)
        prompt = PROMPT_TEMPLATE.format(n=n_req, examples=examples)

        chunks: list[str] = []
        for attempt in range(args.max_retries):
            try:
                completion = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.6,
                    max_completion_tokens=2048,
                    top_p=0.95,
                    reasoning_effort="default",
                    stream=True,
                    stop=None,
                )
                chunks = []
                for chunk in completion:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        chunks.append(delta)
                break
            except Exception as exc:
                wait = min(60.0, args.sleep * (2 ** attempt))
                print(f"[warn] attempt {attempt+1}/{args.max_retries}: {exc} -> sleep {wait:.1f}s")
                time.sleep(wait)
        else:
            raise RuntimeError("Gagal mendapat respons Groq setelah batas retry.")

        raw_out = "".join(chunks)
        candidates = extract_json_list(raw_out)
        added = 0
        for text in candidates:
            key = text.lower()
            if key not in seen:
                seen.add(key)
                synth_rows.append({
                    "text": text,
                    "label": int(min_label),
                    "platform": "twitter",
                    "is_synthetic": True,
                    "source": f"groq:{args.model}",
                })
                added += 1
                if len(synth_rows) >= deficit:
                    break

        pd.DataFrame(synth_rows).to_json(synth_path, orient="records", lines=True, force_ascii=False)
        print(f"Progress: {len(synth_rows)}/{deficit} (+{added} unique)")
        time.sleep(args.sleep)

    orig_df = train_df.copy()
    orig_df["is_synthetic"] = False
    orig_df["source"] = "original"

    final_df = pd.concat([orig_df, pd.DataFrame(synth_rows)], ignore_index=True)
    final_df.to_json(args.out_jsonl, orient="records", lines=True, force_ascii=False)
    print(f"Selesai -> {args.out_jsonl} | total={len(final_df)} | dist={final_df['label'].value_counts().to_dict()}")

if __name__ == "__main__":
    main()