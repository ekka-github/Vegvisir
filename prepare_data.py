"""
Henter dansk tekst fra Hugging Face og gemmer et udsnit som én tekstfil.

Standard er Danish Dynaword: kun åbent licenserede kilder (bøger, lovtekst,
debatter, nyheder osv). Datasættet er ~4 mia tokens, så det streames og jeg
stopper bare når jeg har nok.

Kør:  python prepare_data.py --mb 200
Output: data/corpus.txt  (dokumenter adskilt af <|endoftext|>)
"""

import argparse
import os

from datasets import load_dataset

from tokenizer import EOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="danish-foundation-models/danish-dynaword")
    ap.add_argument("--config", default=None, help="evt. kun ét under-datasæt")
    ap.add_argument("--mb", type=float, default=200, help="hvor mange MB tekst der skal hentes")
    ap.add_argument("--min-chars", type=int, default=200, help="spring meget korte dokumenter over")
    ap.add_argument("--out", default="data/corpus.txt")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # streaming=True -> intet bliver downloadet på forhånd, det hentes mens jeg læser
    ds = load_dataset(args.dataset, args.config, split="train", streaming=True)
    # uden shuffle får jeg bare de første kilder i rækkefølge (fx kun lovtekst).
    # shuffle på en stream blander rækkefølgen af filerne + en buffer af dokumenter
    ds = ds.shuffle(seed=args.seed, buffer_size=10_000)

    target = int(args.mb * 1024 * 1024)
    written = 0
    n_docs = 0
    sources = {}

    with open(args.out, "w", encoding="utf-8") as f:
        for doc in ds:
            text = doc["text"].strip()
            if len(text) < args.min_chars:
                continue
            # hvis teksten selv indeholder vores special token så fjern det
            text = text.replace(EOT, "")
            f.write(text)
            f.write(EOT)

            written += len(text.encode("utf-8"))
            n_docs += 1
            src = doc.get("source", "?")
            sources[src] = sources.get(src, 0) + 1

            if n_docs % 1000 == 0:
                print(f"{n_docs:,} dokumenter, {written / 1e6:.0f} MB", end="\r")
            if written >= target:
                break

    print(f"\nfærdig: {n_docs:,} dokumenter, {written / 1e6:.1f} MB -> {args.out}")
    # godt at se hvor teksten kommer fra, så jeg ved om fx gammel retskrivning fylder for meget
    print("kilder:")
    for src, n in sorted(sources.items(), key=lambda kv: -kv[1]):
        print(f"  {src:<30} {n:>7,}")


if __name__ == "__main__":
    main()
