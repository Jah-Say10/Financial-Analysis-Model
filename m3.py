"""Module 3: interpret ratios. Learns 3 labels per ratio; text is rendered from them."""
import json, math, re, sys
import torch, torch.nn as nn, torch.nn.functional as F
from common import *
from schema import S, FAMILY, NAMES, ASSESS, CONF, BANDS
from build_schema import side

class Module3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.names = nn.Embedding(len(NAMES), c.d)     # M3 own tokens: one per ratio
        self.value = nn.Sequential(nn.Linear(3, c.d), nn.GELU(), nn.Linear(c.d, c.d))
        self.fin = nn.Embedding(2, c.d)                # financial company or not
        self.assess = nn.Linear(c.d, len(ASSESS))
        self.band = nn.Linear(c.d, len(BANDS))
        self.conf = nn.Linear(c.d, len(CONF))
        self.apply(init_weights)

    @staticmethod
    def features(x):
        return [math.copysign(math.log1p(abs(x)), x) / 5, math.tanh(x), math.tanh(x / 100)]

    def encode(self, row):
        inp = json.loads(row["input"])
        rs = [(n, r["value"]) for n, r in inp["ratios"].items() if r["value"] is not None]
        item = {"name": [NAMES.index(n) for n, _ in rs], "value": [self.features(v) for _, v in rs],
                "fin": int(inp.get("financial_company", False))}
        if "output" in row:
            o = json.loads(row["output"])["interpretations"]
            item["assess"] = [ASSESS.index(o[n]["assessment"]) for n, _ in rs]
            item["band"] = [next((i for i, s in enumerate(BANDS) if s in o[n]["explanation"]), -100) for n, _ in rs]
            item["conf"] = [CONF.index(o[n]["confidence"]) for n, _ in rs]
        return item

    def collate(self, items):
        T = max(len(i["name"]) for i in items)
        ext = lambda s, v: s + [v] * (T - len(s))
        b = {"name": torch.tensor([ext(i["name"], 0) for i in items]),
             "value": torch.tensor([ext(i["value"], [0.0] * 3) for i in items]),
             "keep": torch.tensor([ext([True] * len(i["name"]), False) for i in items]),
             "fin": torch.tensor([i["fin"] for i in items])}
        for k in ("assess", "band", "conf"):
            if k in items[0]:
                b[k] = torch.tensor([ext(i[k], -100) for i in items])
        return b

    def forward(self, trunk, b):
        x = self.names(b["name"]) + self.value(b["value"]) + self.fin(b["fin"])[:, None]
        h = trunk(x, b["keep"])
        return self.assess(h), self.band(h), self.conf(h)

    def loss(self, trunk, b):
        out = self(trunk, b)
        losses = [F.cross_entropy(o.transpose(1, 2), b[k], ignore_index=-100)
                  for o, k in zip(out, ("assess", "band", "conf")) if (b[k] != -100).any()]   # avoids nan
        return sum(losses) / len(losses)

    @torch.no_grad()
    def predict(self, trunk, m2, financial_company=False):
        self.eval(); trunk.eval()
        row = {"input": json.dumps({**m2, "financial_company": financial_company})}
        item = self.encode(row)
        if not item["name"]:
            return {"module": 3, "interpretations": {}}
        dev = self.fin.weight.device
        a, q, c = (o[0].argmax(-1).tolist() for o in self(trunk, {k: v.to(dev) for k, v in self.collate([item]).items()}))
        res, fin = {}, int(financial_company)
        for i, idx in enumerate(item["name"]):
            n, label, conf = NAMES[idx], ASSESS[a[i]], CONF[c[i]]
            v = m2["ratios"][n]["value"]
            pick = lambda table, *keys: next((S[table][k] for k in keys if k in S.get(table, {})), "")
            keys = [f"{n}|{fin}|{q[i]}|{side(v)}", f"{n}|{fin}|{q[i]}", f"{n}|{fin}|None", n]
            res[n] = {"value": v, "assessment": label,
                      "risk_level": pick("risk", f"{n}|{label}", label),
                      "what_it_measures": pick("measures", n),
                      "explanation": pick("explanation", *keys).replace("{v}", f"{v:.2f}"),
                      "financial_implication": pick("implication", f"{n}|{label}", label),
                      "strength": pick("strength", f"{n}|{label}", label),
                      "limitation": pick("limitation", n) + (S["outlier"] if conf == "Low" else ""),
                      "confidence": conf}
        return {"module": 3, "interpretations": res}

if __name__ == "__main__":
    rows = load_rows(sys.argv[1]); c = Config()
    train(Module3(c), Trunk(c), [r for r in rows if r["module"] == 3], ckpt="m3.pt")
