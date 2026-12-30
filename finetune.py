"""
Videretræning (continued pretraining) af en færdigtrænet model på dansk - med et TIDSBUDGET.

Formålet er en fair sammenligning med Magi: samme GPU, samme data, samme tid
(~2 timer på RTX 3050) -> samme pris. Spørgsmålet er så: hvad får man mest ud af,
en model fra bunden eller en engelsk model der lærer dansk?

Kør:  python encode_hf.py --model HuggingFaceTB/SmolLM2-135M     (først, én gang)
      python finetune.py --model HuggingFaceTB/SmolLM2-135M --minutes 120
      python finetune.py --model HuggingFaceTB/SmolLM2-135M --resume   (efter strømsvigt)

Forskelle fra train.py:
  - modellen starter fra færdige vægte i stedet for tilfældige tal
  - træningen stopper når tiden er gået, ikke efter et antal steps
  - learning rate følger TIDEN (cosinus over hele budgettet), ikke antal steps
  - loss kan ikke sammenlignes direkte med Magi (andre tokens), derfor bits per byte
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from encode_hf import model_dirname


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--data-dir", default=None, help="standard: data/hf/<modelnavn>")
    ap.add_argument("--out-dir", default=None, help="standard: out_ft/<modelnavn>")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=120, help="tidsbudget i minutter (inkl. eval)")
    # 6GB: små batches + gradient accumulation. 4*8*512 = 16k tokens pr. step
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=512)
    # lavere lr end fra bunden - modellen kan allerede noget, og det skal ikke smadres
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-checkpointing", action="store_true", help="sparer RAM, koster ~30%% fart")
    ap.add_argument("--eval-every", type=float, default=10, help="minutter mellem evals")
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--prompt", default="Der var engang")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    return ap.parse_args()


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    name = model_dirname(args.model)
    data_dir = args.data_dir or os.path.join("data", "hf", name)
    out_dir = args.out_dir or os.path.join("out_ft", name)
    os.makedirs(out_dir, exist_ok=True)

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.startswith("cuda")
    use_bf16 = is_cuda and torch.cuda.get_device_capability(device)[0] >= 8  # samme logik som train.py

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name()}  bf16: {use_bf16}")
    else:
        print("ingen GPU fundet, kører på CPU (langsomt)")

    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    train_data = np.load(os.path.join(data_dir, "train.npy"), mmap_mode="r")
    val_data = np.load(os.path.join(data_dir, "val.npy"), mmap_mode="r")
    print(f"train: {len(train_data):,} tokens   val: {len(val_data):,} tokens")
    # omregning fra loss pr. token til bits pr. byte (samme tal kan beregnes for Magi)
    nats_to_bpb = meta["val_tokens"] / meta["val_bytes"] / math.log(2)

    # ---------------------------------------------------------------- model
    state_path = os.path.join(out_dir, "train_state.pt")
    load_from = out_dir if args.resume else args.model
    # vægtene holdes i fp32 og regnes i bf16 (autocast). bf16-vægte direkte er for upræcist til AdamW.
    # .float() i stedet for dtype-argumentet, fordi det hedder noget forskelligt i forskellige transformers-versioner
    model = AutoModelForCausalLM.from_pretrained(load_from).float().to(device)
    tok = AutoTokenizer.from_pretrained(load_from)
    model.config.use_cache = False  # cache bruges kun til generering, ikke træning
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.1f}M parametre (fra {load_from})")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=is_cuda,
    )

    step, elapsed_before, best_val = 0, 0.0, float("inf")
    if args.resume:
        state = torch.load(state_path, map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        step, elapsed_before, best_val = state["step"], state["elapsed"], state["best_val"]
        print(f"fortsætter fra step {step}, {elapsed_before / 60:.1f} min allerede brugt")

    budget = args.minutes * 60
    tokens_per_step = args.batch_size * args.grad_accum * args.block_size

    # ----------------------------------------------------------------- hjælpere
    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = np.random.randint(0, len(data) - args.block_size - 1, size=args.batch_size)
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        if is_cuda:
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y

    def compute_loss(x, y):
        # y er allerede forskudt én plads, så jeg regner loss selv i stedet for at give labels=
        # (HF ville forskyde én gang til). .float() fordi cross_entropy i bf16 er upræcis
        logits = model(input_ids=x).logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                with autocast():
                    losses[k] = compute_loss(*get_batch(split)).item()
            out[split] = losses.mean().item()
        model.train()
        return out

    @torch.no_grad()
    def sample_text():
        model.eval()
        ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
        with autocast():
            out = model.generate(ids, max_new_tokens=60, do_sample=True, temperature=0.8, top_k=50,
                                 pad_token_id=tok.eos_token_id, use_cache=True)
        model.train()
        return tok.decode(out[0], skip_special_tokens=True)

    def get_lr(progress):
        # warmup over de første steps, derefter cosinus over TIDEN der er gået
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        return args.min_lr + 0.5 * (1 + math.cos(math.pi * min(1.0, progress))) * (args.lr - args.min_lr)

    def evaluate_and_save(elapsed):
        nonlocal best_val
        losses = estimate_loss()
        bpb = losses["val"] * nats_to_bpb
        print(f"\n[{elapsed / 60:6.1f} min | step {step}] train loss {losses['train']:.3f}  "
              f"val loss {losses['val']:.3f}  val bits/byte {bpb:.3f}  "
              f"({step * tokens_per_step / 1e6:.1f}M tokens set)")
        print(f"  sample: {sample_text()!r}")
        if losses["val"] < best_val:
            best_val = losses["val"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            torch.save({"optimizer": optimizer.state_dict(), "step": step, "elapsed": elapsed,
                        "best_val": best_val}, state_path)
            print(f"  gemt -> {out_dir}")
        print()

    # ------------------------------------------------------------------- loop
    print(f"tidsbudget: {args.minutes:.0f} min, {tokens_per_step:,} tokens pr. step\n")
    t_start = time.time()
    # første eval sker med det samme: viser hvor god den ENGELSKE model er til dansk før træning
    next_eval = elapsed_before if not args.resume else elapsed_before + args.eval_every * 60
    t_log = time.time()

    while True:
        elapsed = elapsed_before + (time.time() - t_start)
        if elapsed >= budget:
            break
        if elapsed >= next_eval:
            evaluate_and_save(elapsed)
            next_eval += args.eval_every * 60
            t_log = time.time()  # eval-tiden skal ikke tælle med i tokens/s

        lr = get_lr(elapsed / budget)
        for g in optimizer.param_groups:
            g["lr"] = lr

        for _ in range(args.grad_accum):
            x, y = get_batch("train")
            with autocast():
                loss = compute_loss(x, y) / args.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0:
            dt = time.time() - t_log
            t_log = time.time()
            print(f"step {step:>6}  loss {loss.item() * args.grad_accum:.3f}  lr {lr:.2e}  "
                  f"{args.log_every * tokens_per_step / dt:,.0f} tokens/s  [{elapsed / 60:.1f}/{args.minutes:.0f} min]")

    # sidste eval når tiden er gået
    elapsed = elapsed_before + (time.time() - t_start)
    evaluate_and_save(elapsed)
    print(f"færdig: {step} steps, {step * tokens_per_step / 1e6:.1f}M tokens på {elapsed / 60:.1f} min. "
          f"bedste val loss {best_val:.3f} = {best_val * nats_to_bpb:.3f} bits/byte")


if __name__ == "__main__":
    main()
