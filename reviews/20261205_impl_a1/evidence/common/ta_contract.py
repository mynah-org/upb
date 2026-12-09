"""Tamil expected-token contract (weekend 2, worker A; written for the LM2 scorer correction, 2026-12-05).
For an IPA string: every token of a probed Tamil pair (ssl_probe_v2 pairs ɻ|r, ɖ|d, ʈ|t, ɭ|l, ɳ|n) as ssl_probe_score.py indexes it
(tok = index in upb_iface.ipa.phone_string(ipa)), with its word position (initial / medial / final within the word, phone_string
per word; the per-word concatenation must equal the utterance phone_string, else the item is flagged and excluded up front) and
the calibration status of its (pair, position) cell from the STIT registry of worker B (calibration_cases_registry.json, v2_L12):
VALIDATED cells only are scored: ɻ|r medial, ɖ|d medial, ʈ|t medial, ɭ|l final; pooled cells are not used (they mix untested
positions); ɳ|n rejected. The contract is built from text only, before generation.
usage (as a script): ta_contract.py ITEMS.json OUT.json   (ITEMS: a JSON list or {"items": [...]} with fields id|filename, ipa)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/fable-experiments"))
from upb_iface.ipa import phone_string  # noqa: E402

PAIRS = {"ɻ": "ɻ|r", "r": "ɻ|r", "ɖ": "ɖ|d", "d": "ɖ|d", "ʈ": "ʈ|t", "t": "ʈ|t", "ɭ": "ɭ|l", "l": "ɭ|l", "ɳ": "ɳ|n", "n": "ɳ|n"}
MARKED = {"ɻ", "ɖ", "ʈ", "ɭ", "ɳ"}
VALID = {("ɻ|r", "medial"), ("ɖ|d", "medial"), ("ʈ|t", "medial"), ("ɭ|l", "final")}
REGISTRY = "worker B regression/stit_integration/calibration_cases_registry.json (v2_L12 cells, read 2026-12-05)"


def contract(ipa: str) -> dict:
    full = phone_string(ipa)
    per, pos = [], []
    for w in ipa.split():
        ph = phone_string(w)
        for j, p in enumerate(ph):
            per.append(p)
            pos.append("initial" if j == 0 else ("final" if j == len(ph) - 1 else "medial"))
    if per != list(full):
        return {"ok": False, "reason": "per-word phone_string does not concatenate to the utterance phone_string", "tokens": []}
    toks = []
    for i, p in enumerate(full):
        if p in PAIRS:
            pair = PAIRS[p]
            toks.append({"tok": i, "phone": p, "pair": pair, "member": "marked" if p in MARKED else "plain", "position": pos[i],
                         "validated": (pair, pos[i]) in VALID})
    return {"ok": True, "tokens": toks}


if __name__ == "__main__":
    src = json.load(open(sys.argv[1], encoding="utf-8"))
    items = src["items"] if isinstance(src, dict) else src
    out = {}
    for it in items:
        if it.get("language", "ta") != "ta":
            continue
        out[it.get("id") or it["filename"]] = {"ipa": it["ipa"], "speaker": it.get("speaker"), **contract(it["ipa"])}
    n = sum(len([t for t in v["tokens"] if t["validated"]]) for v in out.values())
    json.dump({"schema": "ta-contract/1", "registry": REGISTRY, "valid_cells": sorted(map(list, VALID)), "items": out},
              open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    bad = [k for k, v in out.items() if not v["ok"]]
    print(len(out), "items;", n, "validated-cell tokens;", len(bad), "excluded (segmentation mismatch)")
