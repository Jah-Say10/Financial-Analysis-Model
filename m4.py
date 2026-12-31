"""Module 4: causal language model that writes the analysis."""
import sys
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer
from common import *

class Module4(nn.Module):
    def __init__(self, c, tok):
        super().__init__()
        self.tok, self.max_len = tok, c.max_len
        self.words = nn.Embedding(c.vocab, c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.apply(init_weights)
        self.head.weight = self.words.weight            # weight tying saves 4M parameters

    def prompt(self, row):
        return [BOS] + self.tok.encode(row["instruction"] + "\n" + row["input"]).ids + [SEP]

    def encode(self, row):
        p, a = self.prompt(row), self.tok.encode(row["output"]).ids + [EOS]
        if len(p) + len(a) > self.max_len:
            raise ValueError(f"{row['id']}: {len(p) + len(a)} tokens > max_len")
        return {"ids": p + a, "lab": [-100] * len(p) + a}   # loss on the answer only

    def collate(self, items):
        return {"ids": pad([i["ids"] for i in items]), "lab": pad([i["lab"] for i in items], -100)}

    def forward(self, trunk, ids):
        return self.head(trunk(self.words(ids), ids != PAD, causal=True))

    def loss(self, trunk, b):
        logits = self(trunk, b["ids"][:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), b["lab"][:, 1:].flatten(), ignore_index=-100)

    @torch.no_grad()
    def generate(self, trunk, row, max_new=600):
        self.eval(); trunk.eval()
        ids = self.prompt(row); start = len(ids)
        for _ in range(min(max_new, self.max_len - start)):
            x = torch.tensor([ids], device=self.words.weight.device)
            nxt = int(self(trunk, x)[0, -1].argmax())       # greedy: stable numbers
            if nxt == EOS: break
            ids.append(nxt)
        return self.tok.decode(ids[start:])

if __name__ == "__main__":
    rows = load_rows(sys.argv[1]); c = Config()
    train(Module4(c, Tokenizer.from_file("tokenizer.json")), Trunk(c),
          [r for r in rows if r["module"] == 4], batch=16, ckpt="m4.pt")
