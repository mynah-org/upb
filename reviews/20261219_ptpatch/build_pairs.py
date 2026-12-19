#!/usr/bin/env python3
"""Build PT nasal/oral minimal-pair panel for activation capture (SUPERVISED_TRACK §57).
From pt_dose eval_manifest rows containing ɐ̃: emit host (__base, ɐ̃->ɐ) and
mod (__replace_nasal) rows, all other fields identical. Fail-closed unless
exactly one ɐ̃ segment per selected row. Selection: manifest order, first 15.
Then verifies with activation_capture.select_pairs (imported, pure).
usage: build_pairs.py EVAL_MANIFEST OUT_PANEL [N_PAIRS]
"""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
outp = Path(sys.argv[2])
n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 15

rows = [json.loads(l) for l in open(src, encoding="utf-8")]
sel = []
for r in rows:
    if r["ipa"].count("ɐ̃") == 1:
        sel.append(r)
    if len(sel) >= n_pairs:
        break
if len(sel) < n_pairs:
    print(f"only {len(sel)} single-ɐ̃ rows, need {n_pairs}"); sys.exit(2)

out = []
for r in sel:
    ipa_mod = r["ipa"]
    host_ipa = ipa_mod.replace("ɐ̃", "ɐ")
    h = dict(r); h["filename"] = r["filename"] + "__base"; h["ipa"] = host_ipa
    m = dict(r); m["filename"] = r["filename"] + "__replace_nasal"; m["ipa"] = ipa_mod
    out += [h, m]
outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")

sys.path.insert(0, str(Path.home() / "upb/experiments/prosody"))
import activation_capture as ac  # noqa: E402
pairs, unpaired = ac.select_pairs(out)
print(f"wrote {outp} rows={len(out)} pairs={len(pairs)} unpaired={unpaired}")
for p in pairs[:3]:
    print("pair:", p["host"]["filename"], "->", p["mod"]["filename"], "prompt_unverified=", p["prompt_unverified"])
assert len(pairs) == n_pairs and not unpaired
print("SELECT_PAIRS_OK")
