"""Writes regression/cumulative3/combine3.py as a copy of regression/cumulative2/combine2.py with CUM3 sources."""
from pathlib import Path
R = Path.home() / "fable-upb-staging/regression"
t = (R / "cumulative2/combine2.py").read_text()
reps = [
('"""CUM2 COPY of regression/cumulative/combine.py',
 '"""CUM3 COPY of regression/cumulative2/combine2.py (untouched). CUM3 sources (fixed by run/cum_tk3/selection.json, env\n'
 'CUM3_SELECTION): base = Mixed23 from the joint run if present, else Tamil items from PX-ta-eval and Kabyle + replay items from\n'
 'PX-kab-eval; ta_orig = the Tamil checkpoint selected on the extended gate (lora4000 or lora4000eh) from PX-ta-eval, Tamil\n'
 'items; kab_orig = the selected Kabyle checkpoint (t4000 or k2c4000) from PX-kab-eval, non-Tamil items; ARM from the arm run.\n'
 'Parity: Mixed23 joint run vs PX runs; merged B11 (base of a sequential arm run) vs delta-applied B11 (PX-ta-eval lora4000).\n'
 '----- CUM2 docstring -----\nCUM2 COPY of regression/cumulative/combine.py'),
('sel = json.load(open(os.environ.get("CUM2_SELECTION", S / "run/cum_tk2/selection.json")))',
 'sel = json.load(open(os.environ.get("CUM3_SELECTION", S / "run/cum_tk3/selection.json")))'),
('plan = json.load(open(S / f"run/cum_tk2/{ARM}/plan.json"))', 'plan = json.load(open(S / f"run/cum_tk3/{ARM}/plan.json"))'),
('for k, q in (("b11", "B11-ta3-eval"), ("k2", "K2-kab1c-eval"), ("joint", "CUM2-joint-eval"), ("seqR", "CUM2-seqR-eval"), ("seqN", "CUM2-seqN-eval")):\n    d = latest(q)',
 'for k, q in (("b11", "PX-ta-eval"), ("k2", "PX-kab-eval"), ("joint", "CUM3-joint-eval"), ("seqR", "CUM3-seqR-eval"), ("seqN", "CUM3-seqN-eval")):\n'
 '    d = sel["px_ta_eval"] if k == "b11" else (sel["px_kab_eval"] if k == "k2" else latest(q))'),
('ta_sel = sel["selected"]  # name of the Tamil checkpoint in B11-ta3-eval', 'ta_sel = sel["ta_model"]  # lora4000 or lora4000eh, in PX-ta-eval'),
('if ARM in ("seqR", "seqN"):\n    plan_take += [("ta_orig", "arm", "base", anyrow)]\nelse:\n    alt = "seqR" if "seqR" in src else ("seqN" if "seqN" in src else None)\n'
 '    plan_take += [("ta_orig", alt, "base", anyrow)] if alt else [("ta_orig", "b11", ta_sel, is_ta)]\n'
 'plan_take += [("kab_orig", "k2", sel.get("kab_orig_model", "c4000"), not_ta), (ARM, "arm", ARM, anyrow)]',
 'plan_take += [("ta_orig", "b11", ta_sel, is_ta)]  # CUM3: always the gated original (delta-applied; + refitted head if selected)\n'
 'plan_take += [("kab_orig", "k2", sel["kab_model"], not_ta), (ARM, "arm", ARM, anyrow)]'),
('("ta_orig merged vs delta-applied (B11-ta3-eval)", ("arm" if ARM in ("seqR", "seqN") else ("seqR" if "seqR" in src else "seqN"), "base", is_ta), ("b11", ta_sel, is_ta))',
 '("B11 merged (sequential-arm base) vs delta-applied (PX-ta-eval lora4000)", ("arm" if ARM in ("seqR", "seqN") else ("seqR" if "seqR" in src else "seqN"), "base", is_ta), ("b11", "lora4000", is_ta))'),
('"source": "combined (regression/cumulative2/combine2.py)"', '"source": "combined (regression/cumulative3/combine3.py)"'),
]
for a, b in reps:
    assert t.count(a) == 1, a[:70]
    t = t.replace(a, b)
(R / "cumulative3/combine3.py").write_text(t)
print("COMBINE3_WRITTEN")
