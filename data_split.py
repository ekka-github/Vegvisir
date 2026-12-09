"""
Fælles opdeling af corpus.txt i train/val dokumenter.

Bruges af både encode_data.py (Magi) og encode_hf.py (færdigtrænede modeller),
så begge modeller bliver testet på PRÆCIS de samme val-dokumenter.
Ellers er sammenligningen ikke fair.
"""

import random

from tokenizer import EOT


def load_docs(path):
    with open(path, encoding="utf-8") as f:
        return [d for d in f.read().split(EOT) if d.strip()]


def split_docs(docs, val_frac=0.05, seed=1337):
    """Returnerer (train_docs, val_docs). Hele dokumenter, aldrig halvt i hver."""
    rng = random.Random(seed)
    train, val = [], []
    for d in docs:
        (val if rng.random() < val_frac else train).append(d)
    return train, val


def count_bytes(docs):
    # bruges til bits-per-byte: hvor mange bytes tekst er der i alt
    return sum(len(d.encode("utf-8")) for d in docs)
