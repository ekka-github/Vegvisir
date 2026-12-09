"""
Vegvísir tokenizer - byte-level BPE (byte pair encoding) lavet fra bunden.

Idéen kort:
  1. al tekst laves om til UTF-8 bytes -> start-vokabularet er de 256 mulige bytes
  2. find det par af tokens der står ved siden af hinanden oftest
  3. lav et nyt token for det par, og erstat parret overalt
  4. gentag indtil vokabularet har den størrelse man vil have

Kør:  python tokenizer.py --input data/corpus.txt --vocab-size 8192
"""

import argparse
import json
import time
from collections import Counter, defaultdict

import regex as re  # almindelig 're' kender ikke \p{L}, derfor 'regex' pakken

# Teksten deles op i stykker ("chunks") før BPE, så et merge aldrig går hen over
# en ordgrænse. Ellers lærer den tokens som "en og" eller "e. D" som er spild.
#   \p{L}  = alle bogstaver, også æ ø å
#   \p{N}  = tal (max 3 cifre ad gangen så tal ikke fylder hele vokabularet)
#   mellemrummet hører til ordet EFTER, ligesom GPT-2 gør (" hund" ikke "hund ")
SPLIT_PATTERN = r""" ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

EOT = "<|endoftext|>"  # markerer hvor ét dokument slutter og det næste starter


def merge(ids, pair, new_id):
    """Erstat alle forekomster af `pair` i listen med `new_id`."""
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def split_on_specials(text, special_tokens):
    """Del teksten ved special tokens. Returnerer både tekststykker og selve tokens."""
    if not special_tokens:
        return [text]
    pattern = "(" + "|".join(re.escape(s) for s in special_tokens) + ")"
    return [p for p in re.split(pattern, text) if p]


class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (id_a, id_b) -> nyt id. lavere id = lært tidligere
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.special_tokens = {}  # "<|endoftext|>" -> id
        self.pattern = re.compile(SPLIT_PATTERN)
        self._cache = {}  # de samme ord går igen hele tiden, så gem resultatet

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self):
        return self.special_tokens[EOT]

    # ------------------------------------------------------------------ træning

    def train(self, text, vocab_size, special_tokens=(EOT,), verbose=True):
        num_merges = vocab_size - 256 - len(special_tokens)
        assert num_merges > 0, "vocab_size skal være større end 256 + antal special tokens"

        # Trick der gør det MEGET hurtigere: i stedet for at gå hele teksten igennem
        # ved hvert merge, tæller jeg hvert unikke ord én gang og husker hvor tit det
        # forekommer. " og" står måske 2 mio gange, men skal kun merges én gang.
        counts = Counter()
        for part in split_on_specials(text, special_tokens):
            if part in special_tokens:
                continue  # special tokens må ikke indgå i træningen
            counts.update(self.pattern.findall(part))

        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        if verbose:
            print(f"{len(words):,} unikke chunks, {sum(freqs):,} i alt")

        # pair_counts: hvor mange gange hvert par findes i hele teksten
        # where: hvilke ord et par findes i -> så skal kun de ord opdateres efter et merge
        pair_counts = defaultdict(int)
        where = defaultdict(set)
        for i, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(i)

        t0 = time.time()
        for k in range(num_merges):
            if not pair_counts:
                break
            pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[pair] < 2:
                break  # par der kun findes én gang er ikke værd at lave et token til

            new_id = 256 + k
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            # opdater kun de ord hvor parret faktisk forekommer
            for i in list(where[pair]):
                w, f = words[i], freqs[i]
                old_pairs = Counter(zip(w, w[1:]))
                w = merge(w, pair, new_id)
                words[i] = w
                new_pairs = Counter(zip(w, w[1:]))

                for p, c in old_pairs.items():
                    pair_counts[p] -= c * f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    if p not in new_pairs:
                        where[p].discard(i)
                for p, c in new_pairs.items():
                    pair_counts[p] += c * f
                    where[p].add(i)
            where.pop(pair, None)

            if verbose and (k % 500 == 0 or k == num_merges - 1):
                tok = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"merge {k + 1:>5}/{num_merges}  {pair} -> {new_id}  {tok!r}  ({time.time() - t0:.0f}s)")

        # special tokens får id'erne lige efter de lærte merges
        for j, s in enumerate(special_tokens):
            self.special_tokens[s] = 256 + len(self.merges) + j
        self._cache.clear()

    # ---------------------------------------------------------- encode / decode

    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # vigtigt: merges skal laves i den rækkefølge de blev lært,
            # så find det par med LAVEST merge-id, ikke det mest almindelige
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # ingen flere par vi kender
            ids = merge(ids, pair, self.merges[pair])
        if len(self._cache) < 500_000:  # så cachen ikke æder al RAM
            self._cache[chunk] = ids
        return ids

    def encode(self, text, allow_special=True):
        ids = []
        specials = list(self.special_tokens) if allow_special else []
        for part in split_on_specials(text, specials):
            if part in self.special_tokens and allow_special:
                ids.append(self.special_tokens[part])
                continue
            for chunk in self.pattern.findall(part):
                ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        inverse_special = {v: k.encode("utf-8") for k, v in self.special_tokens.items()}
        data = b"".join(inverse_special[i] if i in inverse_special else self.vocab[i] for i in ids)
        # errors="replace": hvis modellen spytter et halvt æ ud (1 af 2 bytes) crasher det ikke
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- gem / hent

    def save(self, path):
        # merges gemmes i rækkefølge, så kan hele vokabularet bygges op igen
        merges = [list(p) for p, _ in sorted(self.merges.items(), key=lambda kv: kv[1])]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"pattern": SPLIT_PATTERN, "merges": merges, "special_tokens": self.special_tokens}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        tok = cls()
        for k, (a, b) in enumerate(d["merges"]):
            new_id = 256 + k
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = d["special_tokens"]
        return tok


# ---------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description="Træn en BPE tokenizer på dansk tekst")
    ap.add_argument("--input", default="data/corpus.txt")
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-mb", type=float, default=100, help="brug kun de første N MB af teksten")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        text = f.read(int(args.max_mb * 1024 * 1024))
    print(f"træner på {len(text):,} tegn")

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(text, args.vocab_size)
    print(f"færdig på {time.time() - t0:.0f}s, vocab_size = {tok.vocab_size}")
    tok.save(args.out)
    print(f"gemt i {args.out}")

    # hurtig sanity check: kan den lave teksten om og tilbage igen uden tab?
    test = "Blåbærgrøden på Ærø smagte af sødt æblemost og hjemmelavet rugbrød."
    ids = tok.encode(test)
    assert tok.decode(ids) == test, "encode/decode giver ikke den samme tekst tilbage!"
    print(f"\n{test}\n-> {len(ids)} tokens: {[tok.decode([i]) for i in ids]}")

    # tokens pr. ord - jo lavere jo bedre forstår tokenizeren sproget
    sample = text[:1_000_000]
    n_words = len(sample.split())
    print(f"tokens pr. ord på træningsdata: {len(tok.encode(sample)) / n_words:.2f}")


if __name__ == "__main__":
    main()
