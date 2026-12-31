#!/usr/bin/env python3
"""LSEG African panel -> 4-module English instruction dataset (JSONL.gz).
Usage: python build_dataset.py Panel_LSEG_Afrique_2011-2025.xlsx --out dataset [--limit N]
"""
import argparse, gzip, hashlib, json, os, random, re
from collections import Counter
import numpy as np
import openpyxl

# ---------- variables: code -> English name ----------
VARS = dict(CR01="revenue", CR02="cost_of_sales", CR03="gross_profit", CR06="ebitda",
    CR07="operating_income", CR09="interest_expense", CR10="pretax_income", CR11="income_tax",
    CR12="net_income", CR13="net_income_to_common", CR14R="staff_costs", BL01="total_assets",
    BL02="non_current_assets", BL05="current_assets", BL06="inventory", BL07="trade_receivables",
    BL09="cash_and_short_term_investments", BL10="total_equity", BL11="common_equity",
    BL13="non_current_liabilities", BL14="long_term_debt", BL15="total_debt", BL16="net_debt",
    BL17="current_liabilities", BL18="trade_payables", BL19="total_liabilities",
    FT01="operating_cash_flow", FT04="capital_expenditure", FT05="dividends_paid",
    MK01="market_capitalization", MK02="enterprise_value")

# id: (key, area, unit, direction, denominator, formula, what it measures)
# direction: +1 higher is better, -1 lower is better, 0 context dependent
P, X, D = "percentage", "times", "days"
def v(c): return lambda a, p: a[c]
def div(n, d): return lambda a, p: a[n] / a[d]
def growth(c): return lambda a, p: (a[c] - p[c]) / p[c]
R = {
 "A1": ("revenue_growth","growth",P,1,"p.CR01",growth("CR01"),"Change in revenue from the previous year"),
 "A2": ("ebitda_growth","growth",P,1,"p.CR06",growth("CR06"),"Change in operating performance (EBITDA)"),
 "A3": ("net_income_growth","growth",P,1,"p.CR12",growth("CR12"),"Change in net income"),
 "A4": ("asset_growth","growth",P,1,"p.BL01",growth("BL01"),"Expansion of the balance sheet"),
 "A5": ("value_added_ratio","profitability",P,1,"CR01",lambda a,p:(a["CR06"]+a["CR14R"])/a["CR01"],"Share of revenue turned into value added (approximation)"),
 "A6": ("staff_cost_ratio","profitability",P,-1,"CR01",div("CR14R","CR01"),"Labour intensity of the activity"),
 "B1": ("gross_margin","profitability",P,1,"CR01",div("CR03","CR01"),"Margin left after cost of sales"),
 "B2": ("ebitda_margin","profitability",P,1,"CR01",div("CR06","CR01"),"Operating performance before depreciation and financing"),
 "B3": ("operating_margin","profitability",P,1,"CR01",div("CR07","CR01"),"Operating performance after depreciation"),
 "B4": ("net_profit_margin","profitability",P,1,"CR01",div("CR12","CR01"),"Share of revenue retained as net income"),
 "B5": ("effective_tax_rate","profitability",P,0,"CR10",div("CR11","CR10"),"Tax charge relative to pre-tax income"),
 "C1": ("return_on_assets","profitability",P,1,"BL01",div("CR12","BL01"),"Net income generated per unit of assets"),
 "C2": ("return_on_capital_employed","profitability",P,1,"BL10+BL15",lambda a,p:a["CR07"]/(a["BL10"]+a["BL15"]),"Pre-tax return on invested capital"),
 "C3": ("return_on_equity","profitability",P,1,"BL10",div("CR12","BL10"),"Return earned for shareholders"),
 "C4": ("asset_turnover","efficiency",X,1,"BL01",div("CR01","BL01"),"Revenue generated per unit of assets"),
 "C5": ("equity_multiplier","solvency",X,-1,"BL10",div("BL01","BL10"),"Assets financed per unit of equity"),
 "C6": ("cost_of_debt","solvency",P,-1,"BL15",lambda a,p:abs(a["CR09"])/a["BL15"],"Interest charge relative to financial debt"),
 "D1": ("current_ratio","liquidity",X,1,"BL17",div("BL05","BL17"),"Short-term liquidity"),
 "D2": ("quick_ratio","liquidity",X,1,"BL17",lambda a,p:(a["BL05"]-a["BL06"])/a["BL17"],"Short-term liquidity excluding inventory"),
 "D3": ("cash_ratio","liquidity",X,1,"BL17",div("BL09","BL17"),"Coverage of current liabilities by cash"),
 "D4": ("working_capital_to_assets","liquidity",P,1,"BL01",lambda a,p:(a["BL05"]-a["BL17"])/a["BL01"],"Safety margin in short-term financing"),
 "E1": ("equity_ratio","solvency",P,1,"BL01",div("BL10","BL01"),"Share of assets financed by equity"),
 "E2": ("debt_ratio","solvency",P,-1,"BL01",div("BL19","BL01"),"Share of assets financed by liabilities"),
 "E3": ("debt_to_equity","solvency",X,-1,"BL10",div("BL15","BL10"),"Financial debt relative to equity"),
 "E4": ("net_debt_to_equity","solvency",X,-1,"BL10",div("BL16","BL10"),"Net debt relative to equity"),
 "E5": ("net_debt_to_ebitda","solvency",X,-1,"CR06",div("BL16","CR06"),"Years of EBITDA needed to repay net debt"),
 "E6": ("interest_coverage","solvency",X,1,"|CR09|",lambda a,p:a["CR07"]/abs(a["CR09"]),"Number of times operating income covers interest"),
 "E7": ("short_term_debt_share","solvency",P,-1,"BL15",lambda a,p:(a["BL15"]-a["BL14"])/a["BL15"],"Exposure to refinancing risk"),
 "E8": ("stable_funding_coverage","solvency",X,1,"BL02",lambda a,p:(a["BL10"]+a["BL13"])/a["BL02"],"Funding of non-current assets by stable resources"),
 "F1": ("inventory_days","efficiency",D,-1,"|CR02|",lambda a,p:a["BL06"]/abs(a["CR02"])*365,"Average inventory holding period"),
 "F2": ("receivable_days","efficiency",D,-1,"CR01",lambda a,p:a["BL07"]/a["CR01"]*365,"Average credit period granted to customers"),
 "F3": ("payable_days","efficiency",D,0,"|CR02|",lambda a,p:a["BL18"]/abs(a["CR02"])*365,"Average credit period obtained from suppliers"),
 "F4": ("cash_conversion_cycle","efficiency",D,-1,"CR01",lambda a,p:a["BL06"]/abs(a["CR02"])*365+a["BL07"]/a["CR01"]*365-a["BL18"]/abs(a["CR02"])*365,"Length of the operating financing need"),
 "F5": ("operating_working_capital_days","efficiency",D,-1,"CR01",lambda a,p:(a["BL06"]+a["BL07"]-a["BL18"])/a["CR01"]*365,"Weight of operating working capital"),
 "G1": ("operating_cash_flow_margin","cash_flow",P,1,"CR01",div("FT01","CR01"),"Operating cash generated per unit of revenue"),
 "G2": ("cash_conversion","cash_flow",P,1,"CR06",div("FT01","CR06"),"Share of EBITDA turned into operating cash"),
 "G3": ("free_cash_flow_margin","cash_flow",P,1,"CR01",lambda a,p:(a["FT01"]-abs(a["FT04"]))/a["CR01"],"Cash left after investment, relative to revenue"),
 "G4": ("capex_intensity","cash_flow",P,0,"CR01",lambda a,p:abs(a["FT04"])/a["CR01"],"Investment effort relative to activity"),
 "G5": ("cash_flow_to_debt","cash_flow",P,1,"BL15",div("FT01","BL15"),"Ability to service debt from operations"),
 "G6": ("payout_ratio","cash_flow",P,0,"CR12",lambda a,p:abs(a["FT05"])/a["CR12"],"Share of net income paid as dividends"),
 "G7": ("accruals_to_assets","cash_flow",P,-1,"BL01",lambda a,p:(a["CR12"]-a["FT01"])/a["BL01"],"Gap between earnings and operating cash (earnings quality)"),
 "H1": ("price_earnings","market",X,0,"CR13",div("MK01","CR13"),"Price paid per unit of earnings"),
 "H2": ("price_to_book","market",X,0,"BL11",div("MK01","BL11"),"Market value of book equity"),
 "H3": ("ev_to_ebitda","market",X,0,"CR06",div("MK02","CR06"),"Valuation multiple of the enterprise"),
 "H4": ("ev_to_sales","market",X,0,"CR01",div("MK02","CR01"),"Valuation multiple of activity"),
 "H5": ("dividend_yield","market",P,0,"MK01",lambda a,p:abs(a["FT05"])/a["MK01"],"Dividends relative to market value"),
 "H6": ("tobins_q","market",X,0,"BL01",lambda a,p:(a["MK01"]+a["BL19"])/a["BL01"],"Market value of assets relative to book value"),
}
NEEDS = {
 "A1":"CR01 p.CR01","A2":"CR06 p.CR06","A3":"CR12 p.CR12","A4":"BL01 p.BL01","A5":"CR06 CR14R CR01","A6":"CR14R CR01",
 "B1":"CR03 CR01","B2":"CR06 CR01","B3":"CR07 CR01","B4":"CR12 CR01","B5":"CR11 CR10","C1":"CR12 BL01","C2":"CR07 BL10 BL15",
 "C3":"CR12 BL10","C4":"CR01 BL01","C5":"BL01 BL10","C6":"CR09 BL15","D1":"BL05 BL17","D2":"BL05 BL06 BL17","D3":"BL09 BL17",
 "D4":"BL05 BL17 BL01","E1":"BL10 BL01","E2":"BL19 BL01","E3":"BL15 BL10","E4":"BL16 BL10","E5":"BL16 CR06","E6":"CR07 CR09",
 "E7":"BL15 BL14","E8":"BL10 BL13 BL02","F1":"BL06 CR02","F2":"BL07 CR01","F3":"BL18 CR02","F4":"BL06 CR02 BL07 CR01 BL18",
 "F5":"BL06 BL07 BL18 CR01","G1":"FT01 CR01","G2":"FT01 CR06","G3":"FT01 FT04 CR01","G4":"FT04 CR01","G5":"FT01 BL15",
 "G6":"FT05 CR12","G7":"CR12 FT01 BL01","H1":"MK01 CR13","H2":"MK01 BL11","H3":"MK02 CR06","H4":"MK02 CR01","H5":"FT05 MK01","H6":"MK01 BL19 BL01"}
AREAS = ["growth","profitability","liquidity","solvency","efficiency","cash_flow","market"]
NAMES = {a: a.replace("_", " ") for a in AREAS}

LIMITS = {"growth":"A single-year change may reflect inflation, currency effects or one-off events.",
 "profitability":"One year of results may include non-recurring items.",
 "liquidity":"A year-end balance does not show the timing of cash flows during the year.",
 "solvency":"Book values do not show debt maturities in detail or off-balance-sheet commitments.",
 "efficiency":"Year-end balances can be affected by seasonality.",
 "cash_flow":"Cash flows can be volatile from one year to the next.",
 "market":"Market multiples depend on share price and liquidity on the local exchange."}
ADVICE = {"growth":"Identify the drivers of activity (price, volume, currency) and build a plan to restore profitable growth.",
 "profitability":"Review pricing, cost of sales and overheads to rebuild margins and returns.",
 "liquidity":"Strengthen short-term liquidity: tighten cash forecasting, secure credit lines and lengthen debt maturities.",
 "solvency":"Reduce leverage, refinance short-term debt and protect interest coverage before new borrowing.",
 "efficiency":"Shorten the operating cycle through faster collection, leaner inventory and balanced supplier terms.",
 "cash_flow":"Improve cash conversion, prioritise capital expenditure and align dividends with available cash.",
 "market":"Investigate what the valuation implies and communicate clearly with investors."}
RISK = {"growth":"Growth pressure","profitability":"Profitability pressure","liquidity":"Liquidity risk",
 "solvency":"Debt exposure","efficiency":"Operational weakness","cash_flow":"Cash generation risk","market":"Valuation risk"}

def rnd(x, n=2): return round(float(x), n) + 0.0
def fmt(val, unit): return f"{val:,.2f}" + {P:"%", X:"x", D:" days"}[unit]
def label(k):
    s = k.replace("_", " ").replace("tobins q", "Tobin's Q")
    return re.sub(r"\b(ebitda|ev|capex)\b", lambda m: m[1].upper(), s)
def cap(s): return s[:1].upper() + s[1:]
def js(o): return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

# ---------- calculation ----------
def compute(rid, a, p, fin, applicable):
    key, area, unit, _, den, f, _ = R[rid]
    if fin and not applicable[rid]:
        return None
    need = NEEDS[rid].split()
    missing = [n for n in need if (p.get(n[2:]) if n.startswith("p.") else a.get(n)) is None]
    if missing:
        return {"value": None, "unit": unit, "status": "missing_variable"}
    # denominator must be strictly positive
    if den.startswith("p."): d = p[den[2:]]
    elif den.startswith("|"): d = abs(a[den.strip("|")])
    else: d = sum(a[c] for c in den.split("+"))
    if d <= 0 or (rid in ("F1","F3","F4") and a["CR02"] == 0) or (rid in ("F4","F5") and a["CR01"] <= 0):
        return {"value": None, "unit": unit, "status": "not_meaningful_denominator"}
    val = f(a, p) * (100 if unit == P else 1)
    return {"value": rnd(val), "unit": unit, "status": "calculated"}

# ---------- interpretation ----------
def assess(rid, val, q):
    """Return (assessment, risk_level, position text) using peer quartiles + absolute rules."""
    _, area, unit, direction, *_ = R[rid]
    q1, med, q3 = q
    pos = ("below the lower quartile" if val < q1 else "between the lower quartile and the median" if val < med
           else "between the median and the upper quartile" if val <= q3 else "above the upper quartile")
    if direction == 0:
        lab, risk = "Neutral", "Moderate"
        if val < q1 or val > q3: lab = "Watch"
    else:
        score = sum(val > t for t in q)
        if direction < 0: score = 3 - score
        lab, risk = [("Weak","High"),("Neutral","Moderate"),("Positive","Low"),("Strong","Low")][score]
    # absolute rules override the peer position
    if rid in ("A1","A2","A3") and val < 0: lab, risk = "Weak", "High" if val < -20 else "Moderate"
    elif rid in ("B2","B3","B4","C1","C2","C3","G1") and val < 0: lab, risk = "Critical", "High"
    elif rid == "D1" and val < 1: lab, risk = "Weak", "High"
    elif rid == "D4" and val < 0: lab, risk = "Weak", "High"
    elif rid == "E6" and val < 1: lab, risk = "Critical", "High"
    elif rid == "E8" and val < 1: lab, risk = "Weak", "High"
    elif rid in ("E4","E5") and val < 0: lab, risk = "Strong", "Low"
    elif rid == "G6" and val > 100: lab, risk = "Weak", "High"
    elif rid == "G3" and val < 0: lab, risk = "Weak", "Moderate"
    elif rid == "E2" and val > 100: lab, risk = "Critical", "High"
    return lab, risk, pos

def meaning(rid, val):
    special = {
     "D1": "Current assets exceed current liabilities." if val >= 1 else "Current liabilities exceed current assets.",
     "E6": "Operating income covers the interest charge." if val >= 1 else "Operating income does not cover the interest charge.",
     "E4": "The company holds more cash than financial debt." if val < 0 else "Financial debt exceeds cash holdings.",
     "E5": "The company is in a net cash position." if val < 0 else f"Net debt equals {val:,.2f} years of EBITDA.",
     "E8": "Stable resources cover non-current assets." if val >= 1 else "Part of non-current assets is financed by short-term resources.",
     "G3": "Operating cash flow covers capital expenditure." if val >= 0 else "Capital expenditure exceeds operating cash flow.",
     "G6": "Dividends exceed the year's net income." if val > 100 else "Dividends are within the year's net income."}
    if rid in special: return special[rid]
    key, _, unit, *_ = R[rid]
    if rid[0] == "A":
        return f"The measure {'rose' if val > 0 else 'fell' if val < 0 else 'was flat'} by {fmt(abs(val),unit)} over the year."
    return f"The {label(key)} stands at {fmt(val, unit)}."

IMPL = {"Strong":["a clear strength relative to peers","a distinct advantage for the company"],
 "Positive":["a supportive factor for financial health","a reasonably sound position"],
 "Neutral":["a position in line with the lower half of peers or without a clear signal","no strong signal in either direction"],
 "Weak":["a weakness that deserves management attention","a pressure point for the company"],
 "Critical":["a serious warning sign","an urgent issue for management"],
 "Watch":["an unusual level that needs to be explained by the business context","a level to examine with sector and strategy information"]}

def interpret(rid, val, q, rng, fin, gap):
    key, area, unit, direction, *_, what = R[rid]
    lab, risk, pos = assess(rid, val, q)
    peers = "financial companies" if fin else "non-financial companies"
    iqr = max(q[2] - q[0], 1e-9)
    extreme = val < q[0] - 5 * iqr or val > q[2] + 5 * iqr
    conf = "Low" if extreme else "Medium" if (gap or rid in ("A5","H6","C6") or area == "market") else "High"
    lim = LIMITS[area] + (" The value is an extreme outlier and should be verified." if extreme else "")
    impl = rng.choice(IMPL[lab])
    return {"value": val, "assessment": lab, "risk_level": risk, "what_it_measures": what,
        "explanation": f"{meaning(rid,val)} " + rng.choice([f"It is {pos} of listed African {peers}.",
                        f"Among listed African {peers}, this is {pos}."]),
        "financial_implication": rng.choice([f"This indicates {impl}.", f"This represents {impl}."]),
        "strength": lab in ("Strong","Positive"), "limitation": lim, "confidence": conf}

# ---------- Module 4 text ----------
def section(area, items, rng):
    good = [k for k,i in items.items() if i["strength"]]
    bad = [k for k,i in items.items() if i["assessment"] in ("Weak","Critical")]
    head = f"## {NAMES[area].title()} analysis\n"
    if area == "market": verdict = "Valuation indicators are descriptive and do not by themselves show whether the shares are cheap or expensive."
    elif len(bad) > len(good): verdict = f"Overall {NAMES[area]} is a concern."
    elif len(good) > len(bad): verdict = f"Overall {NAMES[area]} is a relative strength."
    else: verdict = f"Overall {NAMES[area]} is mixed."
    lines = [f"- {cap(label(k))} of {fmt(i['value'], UNIT[k])}: {i['assessment'].lower()}. {re.sub(r'^The .*? stands at [^ ]+(?: days)?[.] ', '', i['explanation'])}" for k,i in items.items()]
    return head + verdict + "\n" + "\n".join(lines)

def synthesis(results, rng):
    """results: area -> {ratio_key: interpretation}"""
    flat = [(a,k,i) for a,d in results.items() for k,i in d.items()]
    good = [x for x in flat if x[2]["assessment"] == "Strong"] or [x for x in flat if x[2]["strength"]]
    bad = sorted([x for x in flat if x[2]["assessment"] in ("Weak","Critical")], key=lambda x: x[2]["assessment"] != "Critical")
    scored = [x for x in flat if x[0] != "market"]
    share = sum(x[2]["strength"] for x in scored) / max(len(scored), 1)
    crit = sum(x[2]["assessment"] == "Critical" for x in flat)
    state = "weak" if share < 0.35 or crit >= 3 else "sound" if share >= 0.6 and crit == 0 else "mixed"
    say = lambda xs: "; ".join(f"{label(k)} ({fmt(i['value'],UNIT[k])})" for _,k,i in xs[:3]) or "none identified"
    areas_bad = Counter(a for a,_,_ in bad if a != "market")
    out = ["## Executive summary",
      f"{rng.choice(['The overall financial condition is','On the indicators available, the company appears'])} {state}. Main strengths: {say(good)}. Main weaknesses: {say(bad)}.",
      "## Risk identification"]
    out += [f"- {RISK[a]}: {say([x for x in bad if x[0]==a])}." for a,_ in areas_bad.most_common()] or ["- No major risk is signalled by the calculated ratios."]
    out.append("## Strategic recommendations")
    out += [f"{n}. {ADVICE[a]} (linked to {say([x for x in bad if x[0]==a][:2])})" for n,(a,_) in enumerate(areas_bad.most_common(3),1)] or ["1. Maintain current financial discipline and monitor the ratios each year."]
    out += ["## Final diagnosis",
      f"The financial position is {state}, based on {len(scored)} assessed indicators. This conclusion should be confirmed with several years of accounts, sector context and the notes to the financial statements."]
    return "\n".join(out)

UNIT = {r[0]: r[2] for r in R.values()}

# ---------- prompts ----------
VERBS = ["Analyze","Assess","Evaluate","Review","Examine","Diagnose","Study","Give me an analysis of","I need an assessment of",
 "Please analyze","Can you evaluate","Carry out an analysis of","Check","Investigate","Provide a review of","Measure","Look into",
 "Help me understand","Report on","Perform a diagnostic of"]
def request(areas, full, rng):
    if full: what = rng.choice(["the full financial position of this company","the company's overall financial health","everything in these financial statements"])
    else:
        n = [NAMES[a] for a in areas]
        what = "the " + (n[0] if len(n)==1 else ", ".join(n[:-1]) + " and " + n[-1]) + " of this company"
    return f"{rng.choice(VERBS)} {what}."

SYS = {1:"Module 1: identify the analysis types and variables. Return JSON only.",
       2:"Module 2: calculate the ratios. Return JSON only.",
       3:"Module 3: interpret the calculated ratios. Return JSON only.",
       4:"Module 4: write the financial analysis in clear English."}

def load(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    def table(name, skip):
        it = wb[name].iter_rows(values_only=True); head = next(it)
        for _ in range(skip): next(it)
        return [dict(zip(head, r)) for r in it]
    panel, ratios = table("PANEL", 1), table("RATIOS", 1)
    defs = {r["Identifiant"]: r for r in table("DEFINITIONS", 0) if r["Identifiant"] in R}
    return panel, ratios, defs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx"); ap.add_argument("--out", default="dataset"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a_ = ap.parse_args(); os.makedirs(a_.out, exist_ok=True)
    panel, sheet, defs = load(a_.xlsx)
    assert len(defs) == 47
    applicable = {k: d["Applicable aux sociétés financières"] == "Oui" for k,d in defs.items()}
    rows = []
    for r, s in zip(panel, sheet):
        rows.append((r, s, {c: (rnd(r[c],6) if isinstance(r.get(c),(int,float)) else None) for c in VARS}))
    pit = openpyxl.load_workbook(a_.xlsx, read_only=True, data_only=True)["PANEL"].iter_rows(min_row=3, values_only=True)
    meta = [dict(ric=x[0], country=x[2], sector=x[4], fin=x[5]=="Oui", year=int(x[7]), window=x[8]=="Oui", currency=x[9]) for x in pit]
    assert len(meta) == len(rows)
    rs = openpyxl.load_workbook(a_.xlsx, read_only=True, data_only=True)["RATIOS"].iter_rows(min_row=3, values_only=True)
    assert all((x[0], int(x[7])) == (m["ric"], m["year"]) for x, m in zip(rs, meta)), "PANEL and RATIOS rows differ"
    by_key = {(m["ric"], m["year"]): rows[i][2] for i,m in enumerate(meta)}

    # compute all ratios once
    calc, fin_vals, mismatch, checked = [], {k:[] for k in R}, Counter(), Counter()
    for i,m in enumerate(meta):
        if not m["window"]: calc.append(None); continue
        _, s, vals = rows[i]; prev = by_key.get((m["ric"], m["year"]-1), {})
        res = {k: compute(k, vals, prev, m["fin"], applicable) for k in R}
        calc.append(res)
        for k,c in res.items():
            if c and c["value"] is not None:
                if m["fin"]: fin_vals[k].append(c["value"])
                ref = s.get(k)
                if isinstance(ref,(int,float)):
                    ref *= 100 if R[k][2]==P else 1
                    checked[k] += 1
                    if abs(c["value"]-ref) > max(0.05, 0.01*abs(ref)): mismatch[k] += 1
    q_non = {k: tuple(float(d[c])*(100 if R[k][2]==P else 1) for c in ("Premier quartile","Médiane","Troisième quartile")) for k,d in defs.items()}
    q_fin = {k: tuple(np.percentile(x,[25,50,75])) if len(x)>=30 else q_non[k] for k,x in fin_vals.items()}

    files = {s: gzip.open(f"{a_.out}/{s}.jsonl.gz","wt",encoding="utf-8",compresslevel=6) for s in ("train","validation","test")}
    stats, chars, done = Counter(), Counter(), 0
    samples = []
    for i,m in enumerate(meta):
        if not m["window"]: continue
        if a_.limit and done >= a_.limit: break
        vals = rows[i][2]; prev = by_key.get((m["ric"], m["year"]-1), {}); res = calc[i]
        rng = random.Random(f"{a_.seed}|{m['ric']}|{m['year']}")
        avail = [a for a in AREAS if any(c and c["status"]=="calculated" for k,c in res.items() if R[k][1]==a)]
        if not avail: continue
        done += 1
        h = int(hashlib.md5(m["ric"].encode()).hexdigest(),16) % 100
        split = "train" if h < 90 else "validation" if h < 95 else "test"
        ctx = {"country": m["country"], "sector": m["sector"], "financial_company": m["fin"],
               "year": m["year"], "currency": m["currency"], "unit": "millions"}
        gap = None not in (vals["BL01"],vals["BL10"],vals["BL19"]) and abs(vals["BL01"]-vals["BL19"]-vals["BL10"]) > 0.001*abs(vals["BL01"])

        def emit(module, task, instruction, inp, output):
            out = output if isinstance(output,str) else js(output)
            rec = {"id": f"{m['ric']}_{m['year']}_m{module}_{task}", "module": module, "task": task,
                   "instruction": SYS[module] + (" " + instruction if instruction else ""), "input": js(inp), "output": out}
            line = js(rec); files[split].write(line+"\n")
            stats[(split,module)] += 1; chars[split] += len(rec["instruction"])+len(rec["input"])+len(out)
            if done == 1: samples.append(rec)

        def variables_for(areas):
            need = []
            for k,c in res.items():
                if c and R[k][1] in areas:
                    need += [n for n in NEEDS[k].split() if n not in need]
            cur = {VARS[n]: vals[n] for n in need if not n.startswith("p.") and vals[n] is not None}
            cur.update({"previous_"+VARS[n[2:]]: prev[n[2:]] for n in need if n.startswith("p.") and prev.get(n[2:]) is not None})
            miss = [("previous_"+VARS[n[2:]] if n.startswith("p.") else VARS[n]) for n in need
                    if (prev.get(n[2:]) if n.startswith("p.") else vals[n]) is None]
            return cur, miss

        # Module 1: one single, one multiple, one full request
        picks = [("single",[rng.choice(avail)],False)]
        if len(avail) > 2: picks.append(("multi", sorted(rng.sample(avail, rng.randint(2,min(4,len(avail)-1))), key=AREAS.index), False))
        picks.append(("full", avail, True))
        statement = {VARS[c]: x for c,x in vals.items() if x is not None}
        statement.update({"previous_"+VARS[c]: prev[c] for c in ("CR01","CR06","CR12","BL01") if prev.get(c) is not None})
        for name, areas, full in picks:
            cur, miss = variables_for(areas)
            status = "warning_balance_sheet_gap" if gap else "partial" if miss else "valid"
            emit(1, name, request(areas,full,rng), {**ctx,"financial_statement":statement},
                 {"module":1,"analysis_types":areas,"variables":cur,"missing_variables":miss,
                  "data_period":{"start":str(m["year"]),"end":str(m["year"])},"validation_status":status})

        # Modules 2, 3, 4: one call per analysis type (merged by code at inference)
        results = {}
        for area in avail:
            cur, miss = variables_for([area])
            ratios = {R[k][0]: c for k,c in res.items() if c and R[k][1]==area}
            emit(2, area, "", {"module":1,"analysis_types":[area],"variables":cur,"missing_variables":miss},
                 {"module":2,"ratios":ratios})
            items = {R[k][0]: interpret(k, c["value"], (q_fin if m["fin"] else q_non)[k], rng, m["fin"], gap)
                     for k,c in res.items() if c and R[k][1]==area and c["status"]=="calculated"}
            results[area] = items
            calculated = {k:c for k,c in ratios.items() if c["status"]=="calculated"}
            emit(3, area, "", {"financial_company":m["fin"],"module":2,"ratios":calculated},
                 {"module":3,"interpretations":items})
            emit(4, "section_"+area, f"Write the {NAMES[area]} section.",
                 {**ctx,"interpretations":{k:{f:x[f] for f in ("value","assessment","explanation")} for k,x in items.items()}},
                 section(area, items, rng))
        emit(4, "synthesis", "Write the executive summary, risks, recommendations and final diagnosis.",
             {**ctx,"assessments":{a:{k:[x["value"],x["assessment"]] for k,x in d.items()} for a,d in results.items()}},
             synthesis(results, rng))
    for f in files.values(): f.close()

    report = {"company_years_used": done,
        "examples": {s:{f"module_{k}": stats[(s,k)] for k in (1,2,3,4)} for s in files},
        "total_examples": sum(stats.values()),
        "approx_tokens_chars_div_4": {s: chars[s]//4 for s in files},
        "ratio_check_against_RATIOS_sheet": {"compared": sum(checked.values()), "mismatches": sum(mismatch.values()),
            "mismatches_by_ratio": dict(mismatch)}}
    json.dump(report, open(f"{a_.out}/report.json","w"), indent=2)
    with open(f"{a_.out}/sample_one_company_year.json","w") as f: json.dump(samples,f,indent=2,ensure_ascii=False)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
