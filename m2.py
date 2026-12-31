"""Module 2: deterministic ratio engine. No parameters, no learning."""
P, X, D = "percentage", "times", "days"

def add(*a): return None if None in a else sum(a)
def sub(a, b): return None if None in (a, b) else a - b

# name: (unit, [variables], numerator(v), denominator(v))
RATIOS = {
 "profitability": {
  # CHECK these two definitions against your generator (they are null in the sample)
  "value_added_ratio": (P, ["ebitda", "staff_costs", "revenue"], lambda v: add(v["ebitda"], v["staff_costs"]), "revenue"),
  "staff_cost_ratio": (P, ["staff_costs", "revenue"], "staff_costs", "revenue"),
  "gross_margin": (P, [], "gross_profit", "revenue"),
  "ebitda_margin": (P, [], "ebitda", "revenue"),
  "operating_margin": (P, [], "operating_income", "revenue"),
  "net_profit_margin": (P, [], "net_income", "revenue"),
  "effective_tax_rate": (P, [], "income_tax", "pretax_income"),
  "return_on_assets": (P, [], "net_income", "total_assets"),
  "return_on_capital_employed": (P, [], "operating_income", lambda v: add(v["total_equity"], v["total_debt"])),
  "return_on_equity": (P, [], "net_income", "total_equity")},
 "liquidity": {
  "current_ratio": (X, [], "current_assets", "current_liabilities"),
  "quick_ratio": (X, [], lambda v: sub(v["current_assets"], v["inventory"]), "current_liabilities"),
  "cash_ratio": (X, [], "cash_and_short_term_investments", "current_liabilities"),
  "working_capital_to_assets": (P, [], lambda v: sub(v["current_assets"], v["current_liabilities"]), "total_assets")},
 "solvency": {
  "equity_multiplier": (X, [], "total_assets", "total_equity"),
  "cost_of_debt": (P, [], "interest_expense", "total_debt"),
  "equity_ratio": (P, [], "total_equity", "total_assets"),
  "debt_ratio": (P, [], "total_liabilities", "total_assets"),
  "debt_to_equity": (X, [], "total_debt", "total_equity"),
  "net_debt_to_equity": (X, [], "net_debt", "total_equity"),
  "net_debt_to_ebitda": (X, [], "net_debt", "ebitda"),
  "interest_coverage": (X, [], "operating_income", "interest_expense"),
  "short_term_debt_share": (P, [], lambda v: sub(v["total_debt"], v["long_term_debt"]), "total_debt"),
  "stable_funding_coverage": (X, [], lambda v: add(v["total_equity"], v["non_current_liabilities"]), "non_current_assets")},
 "efficiency": {
  "asset_turnover": (X, [], "revenue", "total_assets"),
  "inventory_days": (D, [], "inventory", "cost_of_sales"),
  "receivable_days": (D, [], "trade_receivables", "revenue"),
  "payable_days": (D, [], "trade_payables", "cost_of_sales"),
  # CHECK these two as well
  "cash_conversion_cycle": (D, [], None, None),
  "operating_working_capital_days": (D, [], lambda v: sub(add(v["inventory"], v["trade_receivables"]), v["trade_payables"]), "revenue")},
 "cash_flow": {
  "operating_cash_flow_margin": (P, [], "operating_cash_flow", "revenue"),
  "cash_conversion": (P, [], "operating_cash_flow", "ebitda"),
  "free_cash_flow_margin": (P, [], lambda v: sub(v["operating_cash_flow"], v["capital_expenditure"]), "revenue"),
  "capex_intensity": (P, [], "capital_expenditure", "revenue"),
  "cash_flow_to_debt": (P, [], "operating_cash_flow", "total_debt"),
  "payout_ratio": (P, [], "dividends_paid", "net_income"),
  "accruals_to_assets": (P, [], lambda v: sub(v["net_income"], v["operating_cash_flow"]), "total_assets")},
}
SCALE = {P: 100.0, X: 1.0, D: 365.0}

class Vars(dict):
    def __missing__(self, key): return None

def raw(v, spec):
    unit, _, num, den = spec
    n = num(v) if callable(num) else v[num]
    d = den(v) if callable(den) else v[den]
    if n is None or d is None: return None, "missing_variable"
    if d <= 0: return None, "not_meaningful_denominator"
    return n / d * SCALE[unit], "calculated"

def calculate(m1):
    v, out = Vars(m1["variables"]), {}
    for family in m1["analysis_types"]:
        for name, spec in RATIOS.get(family, {}).items():
            if name == "cash_conversion_cycle":
                parts = [raw(v, RATIOS["efficiency"][k]) for k in ("inventory_days", "receivable_days", "payable_days")]
                bad = [s for _, s in parts if s != "calculated"]
                val, status = (None, bad[0]) if bad else (parts[0][0] + parts[1][0] - parts[2][0], "calculated")
            else:
                val, status = raw(v, spec)
            out[name] = {"value": None if val is None else round(val, 2), "unit": spec[0], "status": status}
    return {"module": 2, "ratios": out}
