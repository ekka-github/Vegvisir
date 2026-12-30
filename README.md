# Vegvísir
Customized transformer model for use with my, in development, LLM 'Magi'.

Intended to be trained on different sources of danish literatture, interpersonal interactions and job postings.

To reduce cost of renting datacenter tier GPUs for training, I intend to only deploy such servers when I am confident in the procedure and model, for that reason I have setup a secondary desktop running ProxMox, which allows me to deploy VMs where I can directly allocate a full GTX 1060 each for accelerated compute compared to my laptops. These comparatively powerful and effecient GPUs will allow me to test models with fewer tokens, before training a larger model on enterprise gear.

PyTorch takes advantage of the CUDA cores of the GTX cards, and I expect orders of magnitude faster PoCs.

https://github.com/users/ekka-github/projects/2 Progress on Vegvísir can be found here, in leau of a journal.

When the finished LLM, Magi, is completed - it can be found on my website ekka.dk Inquieries can be submitted to kontakt@ekka.dk


Development restarted in 2026 - External AI (Claude) used for finding and preparing datasets, code review, and writing the v0.0.3 pipeline (tokenizer, data scripts, model and training loop) and the v0.0.5 fine-tuning comparison scripts.

## How to run

```
pip install -r requirements-gtx1060.txt   # KUN på GTX 1060 (Pascal): torch 2.14 + CUDA 12.6
pip install -r requirements.txt
python prepare_data.py --mb 200          # stream ~200 MB of Danish Dynaword -> data/corpus.txt
python tokenizer.py --vocab-size 8192    # train byte-level BPE -> data/tokenizer.json
python encode_data.py                    # tokenize corpus -> data/train.npy, data/val.npy
python train.py                          # train Magi (~14M params), checkpoints in out/
python sample.py --prompt "Der var engang"
```

| File | What it does |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer written from scratch |
| `prepare_data.py` | Streams Danish text from Hugging Face into one text file |
| `encode_data.py` | Turns the text into token IDs once, split into train/val |
| `model.py` | Magi: small decoder-only (GPT-style) transformer |
| `train.py` | Training loop with bf16 on RTX 30xx, fp32 on GTX 1060 |
| `sample.py` | Generates text from a checkpoint |
| `data_split.py` | Shared train/val split, so every model is evaluated on the same documents |

## Comparison: from scratch vs. continued training of a pretrained model

Same GPU, same Danish data, same time budget (~2 hours on an RTX 3050) - so the same cost.
Default model is SmolLM2-135M (Apache 2.0, trained on English), which fits full training on 6 GB.

```
python encode_hf.py --model HuggingFaceTB/SmolLM2-135M     # re-tokenize corpus.txt with its tokenizer
python finetune.py --model HuggingFaceTB/SmolLM2-135M --minutes 120
python eval_bpb.py --magi out/ckpt.pt --hf HuggingFaceTB/SmolLM2-135M out_ft/SmolLM2-135M
python sample_hf.py --model out_ft/SmolLM2-135M --prompt "Der var engang"
```

The models use different tokenizers, so their loss values can't be compared directly.
`eval_bpb.py` reports **bits per byte** on the same validation text, which can.

| File | What it does |
|---|---|
| `encode_hf.py` | Tokenizes the corpus with a pretrained model's tokenizer, same train/val split as Magi |
| `finetune.py` | Time-boxed continued pretraining (stops after `--minutes`, LR schedule follows time) |
| `eval_bpb.py` | Compares models in bits per byte on identical validation text |
| `sample_hf.py` | Generates text from a Hugging Face model or fine-tuned checkpoint |

C. Pedersen.
