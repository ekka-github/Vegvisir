"""
Magi - en lille GPT-agtig sprogmodel (decoder-only transformer).

Forskellen fra min første version (encoder + classifier):
  - output er et gæt på NÆSTE token for hver position, ikke én klasse for hele teksten
  - causal mask: position t må kun kigge på token 0..t, ellers kan den bare snyde
    og læse svaret
  - ingen mean-pooling, hver position har sin egen forudsigelse
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MagiConfig:
    vocab_size: int = 8192
    block_size: int = 256  # max antal tokens modellen kan se på én gang (context length)
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384      # skal kunne deles med n_head
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        # q, k og v laves i ét lag og deles bagefter - samme resultat, bare hurtigere
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape  # batch, tid (antal tokens), kanaler (n_embd)
        q, k, v = self.qkv(x).split(C, dim=2)
        # del op i hoveder: (B, T, C) -> (B, n_head, T, C/n_head)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # is_causal=True laver masken for mig (trekant, så man ikke kan se fremtiden).
        # pytorch vælger selv den hurtigste implementering (flash attention på nyere GPU'er)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # sæt hovederne sammen igen
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Én transformer blok: attention (tokens snakker sammen) + MLP (hver token 'tænker')."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # "pre-norm": LayerNorm FØR hvert lag, og x + ... er residual forbindelsen.
        # det gør dybe netværk meget nemmere at træne
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Magi(nn.Module):
    def __init__(self, cfg: MagiConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # lærte positioner
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # weight tying: input-embedding og output-laget deler vægte.
        # sparer vocab_size * n_embd parametre (3M her) og virker ofte bedre
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 trick: skaler de lag der lægges til residual-strømmen lidt ned
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        # pos_emb tælles ikke med, det plejer man ikke
        return sum(p.numel() for p in self.parameters()) - self.pos_emb.weight.numel()

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sekvens på {T} er længere end block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)

        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, vocab_size): et gæt pr. position

        loss = None
        if targets is not None:
            # cross_entropy vil have (N, klasser) og (N,), så flad batch og tid ud
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, stop_id=None):
        """Generér tekst ét token ad gangen. idx er (B, T) med prompten."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # modellen kan kun se block_size tilbage
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # kun det sidste gæt er interessant
            if top_k is not None:
                # smid alt væk undtagen de top_k mest sandsynlige, så den ikke vælger noget vildt
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_id is not None and (next_id == stop_id).all():
                break
        return idx
