"""Loads schema.json (made by build_schema.py)."""
import json
S = json.load(open("schema.json", encoding="utf-8"))
TYPES, VARS, FAMILY = S["types"], S["vars"], S["ratios"]
NAMES = list(FAMILY)
ASSESS, CONF, BANDS = S["assess"], S["conf"], S["bands"]
