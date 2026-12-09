"""
Laver hele corpus.txt om til token-id'er én gang for alle, og gemmer dem som
to lange arrays: train.npy og val.npy.

Under træning skal teksten så ikke tokenizes igen og igen, modellen tager bare
tilfældige vinduer ud af det lange array.

Kør:  python encode_data.py
"""

import argparse
import random
import time
from array import array

import numpy as np

from tokenizer import EOT, BPETokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-frac", type=float, default=0.05, help="andel dokumenter til validering")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    # uint16 kan max holde 65535, så vocab må ikke være større
    assert tok.vocab_size < 2**16, "vocab for stort til uint16"

    with open(args.input, encoding="utf-8") as f:
        docs = [d for d in f.read().split(EOT) if d.strip()]
    print(f"{len(docs):,} dokumenter")

    # array('H') = unsigned 16 bit, bruger 2 bytes pr token.
    # en almindelig python liste med ints ville bruge ~28+8 bytes pr token -> RAM løber tør
    train, val = array("H"), array("H")
    rng = random.Random(args.seed)
    t0 = time.time()
    for i, d in enumerate(docs):
        ids = tok.encode(d, allow_special=False)
        ids.append(tok.eot_id)  # så modellen lærer hvornår en tekst slutter
        # hele dokumenter går enten i train eller val, aldrig halvt i hver
        (val if rng.random() < args.val_frac else train).extend(ids)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1:,}/{len(docs):,} dokumenter, {len(train) + len(val):,} tokens "
                  f"({time.time() - t0:.0f}s)", end="\r")

    for name, arr in (("train", train), ("val", val)):
        path = f"{args.out_dir}/{name}.npy"
        np.save(path, np.frombuffer(arr, dtype=np.uint16))
        print(f"\n{name}: {len(arr):,} tokens -> {path}", end="")
    print()


if __name__ == "__main__":
    main()
