"""Module 1: classify analysis types and variables. JSON is built by code."""
import json, sys
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer
from common import *
from schema import TYPES, VARS

class Module1(nn.Module):
    def __init__(self, c, tok):
        super().__init__()
        self.tok = tok
        self.words = nn.Embedding(c.vocab, c.d)                  # instruction tokens
        self.labels = nn.Embedding(len(TYPES) + len(VARS), c.d)  # M1 own tokens
        self.present = nn.Embedding(2, c.d)                      # is the variable in the statement?
        self.head = nn.Linear(c.d, 1)
        self.apply(init_weights)

    def encode(self, row):
        fs = json.loads(row["input"])["financial_statement"]
        item = {"ids": self.tok.encode(row["instruction"]).ids,
                "present": [int(fs.get(v) is not None) for v in VARS]}
        if "output" in row:
            o = json.loads(row["output"])
            wanted = set(o["variables"]) | set(o["missing_variables"])
            item["target"] = [float(t in o["analysis_types"]) for t in TYPES] + [float(v in wanted) for v in VARS]
        return item

    def collate(self, items):
        b = {"ids": pad([i["ids"] for i in items]), "present": torch.tensor([i["present"] for i in items])}
        if "target" in items[0]:
            b["target"] = torch.tensor([i["target"] for i in items])
        return b

    def forward(self, trunk, b):
        B, n = b["ids"].shape[0], self.labels.num_embeddings
        lab = self.labels.weight.expand(B, -1, -1)
        flags = F.pad(self.present(b["present"]), (0, 0, len(TYPES), 0))   # zeros on the type slots
        x = torch.cat([self.words(b["ids"]), lab + flags], 1)
        keep = torch.cat([b["ids"] != PAD, torch.ones(B, n, dtype=torch.bool, device=x.device)], 1)
        return self.head(trunk(x, keep)[:, -n:]).squeeze(-1)     # (B, 32) logits

    def loss(self, trunk, b):
        return F.binary_cross_entropy_with_logits(self(trunk, b), b["target"])

    @torch.no_grad()
    def predict(self, trunk, row):
        self.eval(); trunk.eval()
        dev = self.head.weight.device
        b = {k: v.to(dev) for k, v in self.collate([self.encode({k: row[k] for k in ("instruction", "input")})]).items()}
        on = (self(trunk, b)[0] > 0).tolist()
        src = json.loads(row["input"]); fs = src["financial_statement"]
        wanted = [v for v, f in zip(VARS, on[len(TYPES):]) if f]
        found = {v: fs[v] for v in wanted if fs.get(v) is not None}   # values are copied, never generated
        missing = [v for v in wanted if v not in found]
        status = "invalid" if not found else "partial" if missing else "valid"
        year = str(src["year"])
        return {"module": 1, "analysis_types": [t for t, f in zip(TYPES, on) if f], "variables": found,
                "missing_variables": missing, "data_period": {"start": year, "end": year},
                "validation_status": status}

if __name__ == "__main__":
    rows = load_rows(sys.argv[1]); c = Config()
    train(Module1(c, Tokenizer.from_file("tokenizer.json")), Trunk(c),
          [r for r in rows if r["module"] == 1], ckpt="m1.pt")
