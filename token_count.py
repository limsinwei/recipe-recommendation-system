"""
Count how many recipe_text entries exceed the model's max_seq_length
(inputs longer than this are silently truncated by sentence-transformers).

Run from the same folder as your other scripts:
    python token_count.py

Output: printed summary + ./evaluation_results/token_length_stats.json
"""
import json
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RECIPES_PATH = "./processed_data/recipes_processed.parquet"
MODEL_NAME = "all-mpnet-base-v2"
OUT_DIR = "./evaluation_results"
CHUNK = 10_000


def main():
    print("Loading recipe_text ...")
    texts = pd.read_parquet(RECIPES_PATH, columns=["recipe_text"])["recipe_text"].fillna("").tolist()
    print(f"  {len(texts):,} recipes")

    print(f"Loading tokenizer from {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    tok = model.tokenizer
    max_len = model.max_seq_length
    print(f"  max_seq_length = {max_len}")

    lengths = np.empty(len(texts), dtype=np.int32)
    for start in range(0, len(texts), CHUNK):
        batch = texts[start:start + CHUNK]
        # add_special_tokens=True matches what SentenceTransformer.encode() feeds the model
        ids = tok(batch, add_special_tokens=True, truncation=False,
                  return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lengths[start:start + len(batch)] = [len(x) for x in ids]
        print(f"  tokenized {min(start + CHUNK, len(texts)):,}/{len(texts):,}", end="\r")
    print()

    over = lengths > max_len
    n_over = int(over.sum())
    cut_tokens = (lengths[over] - max_len) if n_over else np.array([0])

    stats = {
        "model": MODEL_NAME,
        "max_seq_length": int(max_len),
        "n_recipes": int(len(texts)),
        "n_exceeding": n_over,
        "pct_exceeding": round(100 * n_over / len(texts), 2),
        "mean_tokens": round(float(lengths.mean()), 1),
        "median_tokens": float(np.median(lengths)),
        "p95_tokens": float(np.percentile(lengths, 95)),
        "p99_tokens": float(np.percentile(lengths, 99)),
        "max_tokens": int(lengths.max()),
        "mean_tokens_cut_among_exceeding": round(float(cut_tokens.mean()), 1),
        "median_tokens_cut_among_exceeding": float(np.median(cut_tokens)),
    }

    print("\n" + "=" * 60)
    print("TOKEN LENGTH SUMMARY")
    print("=" * 60)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("\nSuggested sentence for the paper:")
    print(f"  \"{n_over:,} of {len(texts):,} recipe texts ({stats['pct_exceeding']}%) exceed the "
          f"{max_len}-token limit and are truncated; instructions come last in the text, so "
          f"the truncated part is the end of the instructions "
          f"(median {int(stats['median_tokens_cut_among_exceeding'])} tokens cut).\"")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "token_length_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n✓ Saved {os.path.join(OUT_DIR, 'token_length_stats.json')}")


if __name__ == "__main__":
    main()
