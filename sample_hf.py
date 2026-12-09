"""
Ligesom sample.py, men for færdigtrænede/videretrænede Hugging Face modeller.

Kør:  python sample_hf.py --model out_ft/SmolLM2-135M --prompt "Der var engang"
      python sample_hf.py --model HuggingFaceTB/SmolLM2-135M   (den engelske original, til sammenligning)
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out_ft/SmolLM2-135M")
    ap.add_argument("--prompt", default="Der var engang")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()

    ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
    for i in range(args.n):
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.tokens, do_sample=True, temperature=args.temperature,
                                 top_k=args.top_k, pad_token_id=tok.eos_token_id)
        print(f"--- {i + 1} ---\n{tok.decode(out[0], skip_special_tokens=True)}\n")


if __name__ == "__main__":
    main()
