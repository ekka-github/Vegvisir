# Vegvísir
Customized transformer model for use with my, in development, LLM 'Magi'.

Intended to be trained on different sources of danish literatture, interpersonal interactions and job postings.

To reduce cost of renting datacenter tier GPUs for training, I intend to only deploy such servers when I am confident in the procedure and model, for that reason I have setup a secondary desktop running ProxMox, which allows me to deploy VMs where I can directly allocate a full GTX 1060 each for accelerated compute compared to my laptops. These comparatively powerful and effecient GPUs will allow me to test models with fewer tokens, before training a larger model on enterprise gear.

PyTorch takes advantage of the CUDA cores of the GTX cards, and I expect orders of magnitude faster PoCs.

https://github.com/users/ekka-github/projects/2 Progress on Vegvísir can be found here, in leau of a journal.

When the finished LLM, Magi, is completed - it can be found on my website ekka.dk Inquieries can be submitted to kontakt@ekka.dk


Development restarted in 2026 - External AI (Claude) used for finding and preparing datasets, code review, and writing the v0.0.3 pipeline (tokenizer, data scripts, model and training loop).

## How to run

```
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

C. Pedersen.
