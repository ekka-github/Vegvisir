"""
Træner Magi på data/train.npy.

Kør:  python train.py
      python train.py --max-iters 200 --batch-size 8   (hurtig test)
      python train.py --resume                         (fortsæt fra out/ckpt.pt)

Hvordan en batch laves:
  tag et tilfældigt vindue på block_size+1 tokens fra det lange array
  x = vinduet uden det sidste token
  y = vinduet uden det første token  (altså x forskudt én plads)
  -> for HVER position i x skal modellen gætte tokenet i y på samme plads
"""

import argparse
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch

from model import Magi, MagiConfig
from tokenizer import BPETokenizer


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--resume", action="store_true")
    # model - standard er ~14M parametre, passer fint på 6GB
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    # træning
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1, help="saml gradienter over flere batches hvis RAM er for lille")
    ap.add_argument("--max-iters", type=int, default=20_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-iters", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--eval-iters", type=int, default=100)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--prompt", default="Der var engang")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args()


def get_lr(it, args):
    # warmup: start med lille lr ellers kan træningen eksplodere i starten
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    # derefter cosinus ned til min_lr
    progress = min(1.0, (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = device.startswith("cuda")

    # bf16 virker på RTX 30xx (3050) og nyere -> næsten dobbelt så hurtigt og halvt så meget RAM.
    # GTX 1060 (Pascal) har ikke bf16, og fp16 er meget langsomt på den -> fp32 der
    # is_bf16_supported() siger True på GTX 1060 (Pascal) fordi bf16 kan EMULERES -> meget langsomt.
    # Ægte bf16 kræver Ampere (RTX 30xx) eller nyere = compute capability 8.0+
    use_bf16 = is_cuda and torch.cuda.get_device_capability(device)[0] >= 8
    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True  # gratis speedup på Ampere
        print(f"GPU: {torch.cuda.get_device_name()}  bf16: {use_bf16}")
    else:
        print("ingen GPU fundet, kører på CPU (langsomt)")

    # mmap_mode="r": filen læses ikke ind i RAM, den læses fra disken når der skal bruges noget
    train_data = np.load(os.path.join(args.data_dir, "train.npy"), mmap_mode="r")
    val_data = np.load(os.path.join(args.data_dir, "val.npy"), mmap_mode="r")
    print(f"train: {len(train_data):,} tokens   val: {len(val_data):,} tokens")

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = np.random.randint(0, len(data) - args.block_size - 1, size=args.batch_size)
        # int64 fordi nn.Embedding og cross_entropy vil have long
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        if is_cuda:
            # pin_memory + non_blocking = kopien til GPU'en kan ske mens den regner
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    start_iter, best_val = 0, float("inf")
    if args.resume:
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = MagiConfig(**ckpt["config"])
        model = Magi(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        print(f"fortsætter fra iter {start_iter}")
    else:
        cfg = MagiConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                         n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
        model = Magi(cfg).to(device)
    print(f"Magi: {model.num_params() / 1e6:.1f}M parametre")

    # weight decay kun på 2D vægte (matricer), ikke bias og layernorm - det er standard
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=is_cuda,
    )
    if args.resume and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    @torch.no_grad()
    def estimate_loss():
        # én batch er meget støjende, så tag gennemsnittet af mange
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                with autocast():
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def sample_text():
        model.eval()
        idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
        with autocast():
            out = model.generate(idx, max_new_tokens=60, stop_id=tok.eot_id)
        model.train()
        return tok.decode(out[0].tolist())

    x, y = get_batch("train")
    t0 = time.time()
    for it in range(start_iter, args.max_iters):
        lr = get_lr(it, args)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss()
            # tommelfingerregel: hvis val loss stiger mens train falder -> overfitting
            print(f"\n[iter {it}] train loss {losses['train']:.3f}  val loss {losses['val']:.3f}")
            print(f"  sample: {sample_text()!r}\n")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "config": asdict(cfg), "iter": it, "best_val": best_val}, ckpt_path)
                print(f"  gemt checkpoint -> {ckpt_path}")

        # gradient accumulation: flere små batches = én stor, hvis den store ikke kan være i RAM
        for _ in range(args.grad_accum):
            with autocast():
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            x, y = get_batch("train")  # hent næste batch mens GPU'en regner
            loss.backward()

        # clip: hvis gradienterne bliver enorme, skaler dem ned så et dårligt step ikke ødelægger alt
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if it % args.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(f"iter {it:>6}  loss {loss.item() * args.grad_accum:.3f}  lr {lr:.2e}  "
                  f"{dt * 1000 / args.log_interval:.0f}ms/iter")


if __name__ == "__main__":
    main()
