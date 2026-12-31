
"""Complete inference: Module 1 -> Module 2 -> Module 3 -> Module 4"""

import json
import torch

from tokenizers import Tokenizer

from common import Config, Trunk
from m1 import Module1
from m3 import Module3
from m4 import Module4
from m2 import calculate


# ==========================================
# LOAD MODULE 1
# ==========================================

def load_m1(checkpoint="m1.pt"):

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    c = Config()
    tok = Tokenizer.from_file("tokenizer.json")

    module = Module1(c, tok)
    trunk = Trunk(c)

    state = torch.load(checkpoint, map_location=dev)

    module.load_state_dict(state["module"])
    trunk.load_state_dict(state["trunk"])

    module.to(dev).eval()
    trunk.to(dev).eval()

    print("[OK] Module 1 loaded")

    return module, trunk, dev


# ==========================================
# LOAD MODULE 3
# ==========================================

def load_m3(checkpoint="m3.pt"):

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    c = Config()

    module = Module3(c)
    trunk = Trunk(c)

    state = torch.load(checkpoint, map_location=dev)

    module.load_state_dict(state["module"])
    trunk.load_state_dict(state["trunk"])

    module.to(dev).eval()
    trunk.to(dev).eval()

    print("[OK] Module 3 loaded")

    return module, trunk, dev


# ==========================================
# LOAD MODULE 4
# ==========================================

def load_m4(checkpoint="m4.pt"):

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    c = Config()
    tok = Tokenizer.from_file("tokenizer.json")

    module = Module4(c, tok)
    trunk = Trunk(c)

    state = torch.load(checkpoint, map_location=dev)

    module.load_state_dict(state["module"])
    trunk.load_state_dict(state["trunk"])

    module.to(dev).eval()
    trunk.to(dev).eval()

    print("[OK] Module 4 loaded")

    return module, trunk, dev


# ==========================================
# MODULE 4 INFERENCE
# ==========================================

@torch.no_grad()
def run_m4(module, trunk, row, m1_output, m2_output,
            m3_output, max_new=600):

    source = json.loads(row["input"])

    instruction = (
        "Module 4: write a comprehensive financial analysis. "
        "Analyze the company using the financial statement, "
        "calculated ratios and Module 3 interpretations. "
        "Discuss the financial position, financial strengths, "
        "weaknesses, risks and implications. "
        "Provide a clear overall conclusion. "
        "Use only the supplied financial information. "
        "Do not invent figures or unsupported facts. "
        "Write in professional financial language."
    )

    # Complete information passed to Module 4
    module4_input = {

        "company_information": {
            "country": source.get("country"),
            "sector": source.get("sector"),
            "financial_company": source.get("financial_company", False),
            "year": source.get("year"),
            "currency": source.get("currency"),
            "unit": source.get("unit")
        },

        "financial_statement": source.get(
            "financial_statement", {}
        ),

        "module_1": m1_output,

        "module_2": m2_output,

        "module_3": m3_output
    }

    m4_row = {
        "instruction": instruction,
        "input": json.dumps(
            module4_input,
            ensure_ascii=False
        )
    }

    analysis = module.generate(
        trunk,
        m4_row,
        max_new=max_new
    )

    return {
        "module": 4,
        "analysis": analysis.strip()
    }


# ==========================================
# COMPLETE INFERENCE PIPELINE
# ==========================================

def inference_pipeline(row, max_new=600):

    # --------------------------------------
    # MODULE 1
    # --------------------------------------

    m1, trunk1, dev1 = load_m1("m1.pt")

    m1_output = m1.predict(trunk1, row)

    print("\n========== MODULE 1 ==========")
    print(json.dumps(m1_output, indent=4))

    # --------------------------------------
    # MODULE 2
    # --------------------------------------

    m2_output = calculate(m1_output)

    print("\n========== MODULE 2 ==========")
    print(json.dumps(m2_output, indent=4))

    # --------------------------------------
    # MODULE 3
    # --------------------------------------

    m3, trunk3, dev3 = load_m3("m3.pt")

    source = json.loads(row["input"])

    financial_company = source.get(
        "financial_company", False
    )

    m3_output = m3.predict(
        trunk3,
        m2_output,
        financial_company=financial_company
    )

    print("\n========== MODULE 3 ==========")
    print(json.dumps(m3_output, indent=4, ensure_ascii=False))

    # --------------------------------------
    # MODULE 4
    # --------------------------------------

    m4, trunk4, dev4 = load_m4("m4.pt")

    m4_output = run_m4(
        m4,
        trunk4,
        row,
        m1_output,
        m2_output,
        m3_output,
        max_new=max_new
    )

    print("\n========== MODULE 4 ==========")
    print(json.dumps(m4_output, indent=4, ensure_ascii=False))

    # --------------------------------------
    # FINAL OUTPUT
    # --------------------------------------

    result = {

        "module_1": m1_output,

        "module_2": m2_output,

        "module_3": m3_output,

        "module_4": m4_output
    }

    return result


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    row = {
        "instruction": (
            "Module 1: identify the analysis types and variables. "
            "Return JSON only. Analyze the solvency of this company."
        ),

        "input": json.dumps({

            "country": "South Africa",
            "sector": "Technology",
            "financial_company": False,
            "year": 2014,
            "currency": "ZAR",
            "unit": "millions",

            "financial_statement": {

                "revenue": 195.267953,
                "cost_of_sales": 82.539364,
                "gross_profit": 112.728589,
                "ebitda": 46.609091,
                "operating_income": 32.622798,
                "interest_expense": 2.209318,
                "pretax_income": 30.521579,
                "income_tax": 3.798194,
                "net_income": 26.723385,

                "total_assets": 260.010712,
                "non_current_assets": 16.601154,
                "current_assets": 243.409558,
                "trade_receivables": 189.273692,
                "cash_and_short_term_investments": 54.135866,

                "total_equity": 111.117199,
                "non_current_liabilities": 42.378772,
                "long_term_debt": 0.0,
                "total_debt": 0.0,
                "net_debt": -54.135866,
                "current_liabilities": 106.514741,
                "trade_payables": 77.084406,
                "total_liabilities": 148.893513,

                "operating_cash_flow": 17.043785,
                "capital_expenditure": 7.747606,
                "dividends_paid": 1.407685
            }
        })
    }

    # Run complete pipeline
    result = inference_pipeline(
        row,
        max_new=600
    )

    # Save complete output
    with open(
        "inference_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n[OK] Complete results saved to inference_results.json")
