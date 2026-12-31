"""Scans the training file and writes schema.json. Also checks the m2 formulas.
   Usage: python build_schema.py data/train.jsonl"""
import json, sys
from collections import Counter, defaultdict
from common import load_rows
from m2 import RATIOS, calculate

BANDS = ["below the lower quartile", "between the lower quartile and the median",
         "between the median and the upper quartile", "above the upper quartile"]
OUTLIER = " The value is an extreme outlier and should be verified."

def side(v):
    return "neg" if v < 0 else "below1" if v < 1 else "over100" if v > 100 else "normal"

def main(path):
    types, variables, assess, conf = {}, {}, {}, {}            # dicts keep first-seen order
    cands, task_family = {}, {}
    texts = defaultdict(Counter)                               # (table, key) -> sentence counts
    bad, unknown, no_band = Counter(), Counter(), Counter()
    example = {}

    for row in load_rows(path):
        if row["module"] == 4:
            continue
        inp, out = json.loads(row["input"]), json.loads(row["output"])
        if row["module"] == 1:
            types.update(dict.fromkeys(out["analysis_types"]))
            variables.update(dict.fromkeys([*out["variables"], *out["missing_variables"]]))
        elif row["module"] == 2:
            types.update(dict.fromkeys(inp["analysis_types"]))
            variables.update(dict.fromkeys(inp["variables"]))
            mine = calculate(inp)["ratios"]
            for n, gold in out["ratios"].items():
                fam = set(inp["analysis_types"])
                cands[n] = cands[n] & fam if n in cands else fam
                got = mine.get(n)
                if got is None:
                    unknown[n] += 1
                elif got["status"] != gold["status"] or (gold["value"] is not None
                        and abs(got["value"] - gold["value"]) > 0.011 + 1e-4 * abs(gold["value"])):
                    bad[n] += 1
                    example.setdefault(n, f"{row['id']}: data={gold['value']} ({gold['status']}), m2={got['value']} ({got['status']})")
        elif row["module"] == 3:
            fin = int(inp.get("financial_company", False))
            for n, o in out["interpretations"].items():
                task_family.setdefault(n, row["task"])
                a, v = o["assessment"], o["value"]
                assess[a] = conf[o["confidence"]] = None
                band = next((i for i, s in enumerate(BANDS) if s in o["explanation"]), None)
                if band is None:
                    no_band[n] += 1
                t = o["explanation"].replace(f"{v:.2f}", "{v}")
                for key in (f"{n}|{fin}|{band}|{side(v)}", f"{n}|{fin}|{band}", n):
                    texts["explanation", key][t] += 1
                for key in (f"{n}|{a}", a):
                    texts["implication", key][o["financial_implication"]] += 1
                    texts["risk", key][o["risk_level"]] += 1
                    texts["strength", key][o["strength"]] += 1
                texts["measures", n][o["what_it_measures"]] += 1
                texts["limitation", n][o["limitation"].replace(OUTLIER, "")] += 1

    ratios = {}
    for n in dict.fromkeys([*cands, *task_family]):
        fam = cands.get(n, set())
        ratios[n] = next(iter(fam)) if len(fam) == 1 else task_family.get(n, "other")

    schema = {"types": list(types), "vars": list(variables), "ratios": ratios, "bands": BANDS,
              "assess": list(dict.fromkeys(k for k in assess if k in
                             {key for (t, key) in texts if t == "implication"})),
              "conf": [c for c in ("High", "Medium", "Low") if c in conf] or list(conf),
              "outlier": OUTLIER}
    for (table, key), counts in texts.items():
        schema.setdefault(table, {})[key] = counts.most_common(1)[0][0]
    json.dump(schema, open("schema.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"{len(types)} types, {len(variables)} variables, {len(ratios)} ratios, assessments: {schema['assess']}")
    print("ratios with no formula in m2.py:", dict(unknown) or "none")
    print("ratios where m2.py disagrees with the data:", dict(bad) or "none")
    for e in example.items():
        print("  ", *e)
    print("explanations without a quartile band:", dict(no_band) or "none")

if __name__ == "__main__":
    main(sys.argv[1])
