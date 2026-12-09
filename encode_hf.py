"""
Samme som encode_data.py, men med tokenizeren fra en færdigtrænet Hugging Face model.

En færdigtrænet model kan kun forstå sine EGNE token-id'er (se snakken om at man ikke
bare kan skifte tokenizer), så corpus.txt skal tokenizes igen med dens tokenizer.
Train/val opdelingen er den samme som Magis, via data_split.py.

Kør:  python encode_hf.py --model HuggingFaceTB/SmolLM2-135M
Output: data/hf/SmolLM2-135M/{train.npy, val.npy, meta.json}
"""

import argparse
import json
import os
import time

import numpy as np
from transformers import AutoTokenizer

from data_split import count_bytes, load_docs, split_docs


def model_dirname(model):
    # "HuggingFaceTB/SmolLM2-135M" -> "SmolLM2-135M"
    return os.path.basename(model.rstrip("/\\"))


def encode(tok, docs, batch_size=1000):
    """Tokenizer alle dokumenter i batches (meget hurtigere end ét ad gangen) og sæt eos efter hvert."""
    chunks = []
    t0 = time.time()
    for i in range(0, len(docs), batch_size):
        batch = tok(docs[i:i + batch_size], add_special_tokens=False)["input_ids"]
        for ids in batch:
            chunks.append(np.array(ids + [tok.eos_token_id], dtype=np.int64))
        print(f"{min(i + batch_size, len(docs)):,}/{len(docs):,} dokumenter ({time.time() - t0:.0f}s)", end="\r")
    print()
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M", help="HF model-id eller lokal mappe")
    ap.add_argument("--input", default="data/corpus.txt")
    ap.add_argument("--out-dir", default=None, help="standard: data/hf/<modelnavn>")
    ap.add_argument("--val-frac", type=float, default=0.05)  # SKAL være den samme som til Magi
    ap.add_argument("--seed", type=int, default=1337)        # ligeså
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join("data", "hf", model_dirname(args.model))
    os.makedirs(out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    assert tok.eos_token_id is not None, "tokenizeren har ingen eos token"
    tok.model_max_length = 10**9  # ellers brokker den sig over lange dokumenter. vi deler selv op i vinduer
    print(f"tokenizer: {args.model}, vocab {len(tok):,}")

    docs = load_docs(args.input)
    train_docs, val_docs = split_docs(docs, args.val_frac, args.seed)
    print(f"{len(docs):,} dokumenter ({len(train_docs):,} train, {len(val_docs):,} val)")

    # uint16 hvis vocab kan være der (halv plads), ellers uint32 (fx Qwen har ~150k tokens)
    dtype = np.uint16 if len(tok) < 2**16 else np.uint32

    meta = {"model": args.model, "vocab_size": len(tok), "eos_id": tok.eos_token_id, "dtype": np.dtype(dtype).name}
    for name, split in (("train", train_docs), ("val", val_docs)):
        print(f"{name}:")
        ids = encode(tok, split)
        np.save(os.path.join(out_dir, f"{name}.npy"), ids.astype(dtype))
        meta[f"{name}_tokens"] = int(len(ids))
        meta[f"{name}_bytes"] = count_bytes(split)
        # bytes pr token siger noget om hvor god tokenizeren er til dansk. højere = færre tokens = bedre
        print(f"  {len(ids):,} tokens, {meta[f'{name}_bytes'] / max(1, len(ids)):.2f} bytes/token")

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"gemt i {out_dir}")


if __name__ == "__main__":
    main()
