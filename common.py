"""Shared pieces: config, tokenizer, transformer trunk, training loop."""
import json, math, random
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

PAD, BOS, SEP, EOS = 0, 1, 2, 3

@dataclass
class Config:
    vocab: int = 8000
    d: int = 512
    heads: int = 8
    layers: int = 8
    ffn: int = 1408
    max_len: int = 2048
    dropout: float = 0.1

def build_tokenizer(rows, path="tokenizer.json", vocab=8000):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<pad>", "<bos>", "<sep>", "<eos>", "<unk>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((r[k] for r in rows for k in ("instruction", "input", "output")), trainer)
    tok.save(path)
    return tok

def load_rows(path):
    """Reads JSONL (one object per line) or a single JSON array."""
    text = open(path, encoding="utf-8-sig").read().strip()
    return json.loads(text) if text[0] == "[" else [json.loads(l) for l in text.splitlines() if l]

def rope(x):
    T, h = x.shape[-2], x.shape[-1] // 2
    freq = 1.0 / (10000 ** (torch.arange(h, device=x.device) / h))
    ang = torch.outer(torch.arange(T, device=x.device).float(), freq)
    cos, sin = ang.cos(), ang.sin()
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

class Block(nn.Module):
    """Pre-norm, RoPE attention, SwiGLU feed-forward."""
    def __init__(self, c):
        super().__init__()
        self.heads, self.p = c.heads, c.dropout
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.out = nn.Linear(c.d, c.d, bias=False)
        self.w1 = nn.Linear(c.d, c.ffn, bias=False)
        self.w2 = nn.Linear(c.d, c.ffn, bias=False)
        self.w3 = nn.Linear(c.ffn, c.d, bias=False)

    def forward(self, x, keep, causal):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        mask = keep[:, None, None, :].expand(B, 1, T, T)          # True = may attend
        if causal:
            mask = mask & torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, attn_mask=mask,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, d))
        h = self.n2(x)
        return x + self.w3(F.dropout(F.silu(self.w1(h)) * self.w2(h), self.p, self.training))

class Trunk(nn.Module):
    """Input (B,T,d) -> output (B,T,d). This is the part all four modules will share."""
    def __init__(self, c):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.d)
        self.apply(init_weights)

    def forward(self, x, keep, causal=False):
        for b in self.blocks:
            x = b(x, keep, causal)
        return self.norm(x)

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, std=0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)

def pad(seqs, value=PAD):
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs])

def train(module, trunk, rows, epochs=1, batch=8, lr=3e-4, ckpt=None):
    """Trains ONE module alone with its own trunk."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(dev).train(); trunk.to(dev).train()
    data = [module.encode(r) for r in rows]
    params = list(module.parameters()) + list(trunk.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    for ep in range(epochs):
        random.shuffle(data)
        total, n = 0.0, 0
        for i in range(0, len(data), batch):
            b = {k: v.to(dev) for k, v in module.collate(data[i:i + batch]).items()}
            loss = module.loss(trunk, b)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += loss.item(); n += 1
            print(f"batch {n}/{math.ceil(len(data)/batch)}: loss {total/n:.4f}")
        print(f"epoch {ep + 1}: loss {total / n:.4f}")
    if ckpt:
        torch.save({"module": module.state_dict(), "trunk": trunk.state_dict()}, ckpt)
