"""
Laver hele corpus.txt om til token-id'er én gang for alle, og gemmer dem som
to lange arrays: train.npy og val.npy.

Under træning skal teksten så ikke tokenizes igen og igen, modellen tager bare
tilfældige vinduer ud af det lange array.

Kør:  python encode_data.py
"""

import argparse
import time
from array import array

import numpy as np

from data_split import load_docs, split_docs
from tokenizer import BPETokenizer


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

    docs = load_docs(args.input)
    # opdelingen ligger i data_split.py, så encode_hf.py bruger præcis de samme val-dokumenter
    train_docs, val_docs = split_docs(docs, args.val_frac, args.seed)
    print(f"{len(docs):,} dokumenter ({len(train_docs):,} train, {len(val_docs):,} val)")

    # array('H') = unsigned 16 bit, bruger 2 bytes pr token.
    # en almindelig python liste med ints ville bruge ~28+8 bytes pr token -> RAM løber tør
    train, val = array("H"), array("H")
    t0 = time.time()
    for split_name, split_docs_, arr in (("train", train_docs, train), ("val", val_docs, val)):
        for i, d in enumerate(split_docs_):
            ids = tok.encode(d, allow_special=False)
            ids.append(tok.eot_id)  # så modellen lærer hvornår en tekst slutter
            arr.extend(ids)
            if (i + 1) % 1000 == 0:
                print(f"{split_name}: {i + 1:,}/{len(split_docs_):,} dokumenter, {len(arr):,} tokens "
                      f"({time.time() - t0:.0f}s)", end="\r")

    for name, arr in (("train", train), ("val", val)):
        path = f"{args.out_dir}/{name}.npy"
        np.save(path, np.frombuffer(arr, dtype=np.uint16))
        print(f"\n{name}: {len(arr):,} tokens -> {path}", end="")
    print()


if __name__ == "__main__":
    main()
