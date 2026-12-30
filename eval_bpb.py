"""
Sammenligner Magi og færdigtrænede modeller på PRÆCIS samme val-tekst.

Hvorfor ikke bare loss? Loss er "nats pr. token", og modellerne har forskellige tokenizers.
SmolLM2s tokens er (sikkert) kortere på dansk end Magis, så hver token er nemmere at gætte
-> lavere loss uden at modellen nødvendigvis er bedre. Bits per byte (bpb) måler i stedet
hvor mange bits modellen skal bruge pr. byte tekst. Samme tekst = samme antal bytes = fair.

  bpb = loss pr. token * (antal tokens / antal bytes) / ln(2)

Lavere er bedre.

Kør:  python eval_bpb.py --magi out/ckpt.pt --hf HuggingFaceTB/SmolLM2-135M out_ft/SmolLM2-135M
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from data_split import count_bytes, load_docs, split_docs
from encode_hf import model_dirname


def windows(n_tokens, block_size, n_windows):
    # faste, jævnt fordelte vinduer (ikke tilfældige), så hver model ser præcis de samme steder
    starts = np.linspace(0, n_tokens - block_size - 1, n_windows).astype(np.int64)
    return starts


@torch.no_grad()
def mean_loss(forward, data, block_size, n_windows, batch_size, device):
    starts = windows(len(data), block_size, n_windows)
    total, count = 0.0, 0
    for i in range(0, len(starts), batch_size):
        s = starts[i:i + batch_size]
        x = torch.stack([torch.from_numpy(data[j:j + block_size].astype(np.int64)) for j in s]).to(device)
        y = torch.stack([torch.from_numpy(data[j + 1:j + 1 + block_size].astype(np.int64)) for j in s]).to(device)
        logits = forward(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum")
        total += loss.item()
        count += y.numel()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--magi", default=None, help="sti til Magis ckpt.pt")
    ap.add_argument("--magi-data", default="data", help="mappe med Magis val.npy")
    ap.add_argument("--hf", nargs="*", default=[], help="HF model-id'er eller mapper (fx out_ft/SmolLM2-135M)")
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    # 256 fordi det er det længste Magi kan se. samme kontekst til alle = fair
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # kun ægte bf16 (RTX 30xx+). GTX 1060 kan kun emulere det, se train.py
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8

    # antal bytes i val-teksten - det samme tal for alle modeller
    _, val_docs = split_docs(load_docs(args.corpus), args.val_frac, args.seed)
    val_bytes = count_bytes(val_docs)
    print(f"val-tekst: {len(val_docs):,} dokumenter, {val_bytes / 1e6:.1f} MB, "
          f"{args.windows} vinduer á {args.block_size} tokens\n")

    results = []

    if args.magi:
        from model import Magi, MagiConfig
        ckpt = torch.load(args.magi, map_location=device)
        model = Magi(MagiConfig(**ckpt["config"])).to(device).eval()
        model.load_state_dict(ckpt["model"])
        data = np.load(os.path.join(args.magi_data, "val.npy"), mmap_mode="r")

        def fwd(x):
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                return model(x)[0]

        loss = mean_loss(fwd, data, args.block_size, args.windows, args.batch_size, device)
        results.append(("Magi (fra bunden)", model.num_params(), len(data), loss))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    for name in args.hf:
        from transformers import AutoModelForCausalLM
        data_dir = os.path.join("data", "hf", model_dirname(name))
        with open(os.path.join(data_dir, "meta.json")) as f:
            meta = json.load(f)
        # tjek at val-teksten er den samme som Magis, ellers er sammenligningen ugyldig
        assert meta["val_bytes"] == val_bytes, f"{data_dir} er lavet ud fra en anden corpus.txt / split"
        model = AutoModelForCausalLM.from_pretrained(name).float().to(device).eval()
        data = np.load(os.path.join(data_dir, "val.npy"), mmap_mode="r")

        def fwd(x):
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                return model(input_ids=x).logits

        loss = mean_loss(fwd, data, args.block_size, args.windows, args.batch_size, device)
        results.append((name, sum(p.numel() for p in model.parameters()), len(data), loss))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"{'model':<40} {'params':>8} {'bytes/token':>11} {'val loss':>9} {'bits/byte':>10}")
    for name, n_params, n_tokens, loss in results:
        bpb = loss * n_tokens / val_bytes / math.log(2)
        print(f"{name:<40} {n_params / 1e6:>7.1f}M {val_bytes / n_tokens:>11.2f} {loss:>9.3f} {bpb:>10.3f}")
    print("\nval loss kan IKKE sammenlignes på tværs af tokenizers. bits/byte kan. lavere = bedre")


if __name__ == "__main__":
    main()
