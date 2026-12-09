"""
Lad Magi skrive videre på en prompt.

Kør:  python sample.py --prompt "I dag skal jeg" --tokens 200
"""

import argparse

import torch

from model import Magi, MagiConfig
from tokenizer import BPETokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--prompt", default="Der var engang")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8, help="lav = mere forudsigelig, høj = mere vild")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n", type=int, default=3, help="antal forskellige bud")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    model = Magi(MagiConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.load(args.tokenizer)
    print(f"checkpoint fra iter {ckpt['iter']}, val loss {ckpt['best_val']:.3f}\n")

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    for i in range(args.n):
        out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k, stop_id=tok.eot_id)
        print(f"--- {i + 1} ---\n{tok.decode(out[0].tolist())}\n")


if __name__ == "__main__":
    main()
