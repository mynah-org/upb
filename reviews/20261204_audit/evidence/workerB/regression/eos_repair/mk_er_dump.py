"""Builds regression/eos_repair/er_dump.py from regression/ta_eos/refit/eos_dump_ta.py (read only): replaces the item block."""
from pathlib import Path
src = Path("../ta_eos/refit/eos_dump_ta.py").read_text()
a = src.index('R = S / "run"; items = []')
b = src.index("import os as _os")
new_items = r'''R = S / "run"; items = []
# ARM R item set (eos_repair, PREREG_20261204.md section 3): REGIME-MATCHED to the gate's generator. Every item uses
# the serving prompt path (tts.voice_latents: first voice_sec = 5 s of the prompt assigned by assign_prompts over the
# ta3 training manifest, seed 20261201, exactly as generate_acquisition.py does over the eval manifest). No playbook
# items (they use a 10 s prepared voice prefix, a different regime). Rows: up to 8 TRAIN_REPLAY rows per non-Tamil
# language (no length cap) + the same 100 Tamil training rows as TAE (identical selection code and seed). Every
# evaluation row of run/ta3 and run/ta3_x is excluded. Split fit / eval by item hash (1 in 4 = eval).
import random as _rnd, collections as _co
from upb_iface.data import assign_prompts as _ap, read_manifest as _rm
PLAN = json.load(open(R / "ta3/plan.json")); PX = json.load(open(R / "ta3_x/plan.json"))
EVALF = {x["filename"] for P_ in (PLAN, PX) for k, v in P_["roles"].items() if k.startswith("eval") for x in v}
REPL = {x["filename"] for x in PLAN["roles"]["train_replay"]}
_tr = _rm(R / "ta3/train.jsonl", 0, []); _tr, _ = _ap(_tr, _tr, 20261201)
_by = _co.defaultdict(list)
for r in _tr:
    if r["filename"] in REPL and r["filename"] not in EVALF and r["language"] != "ta": _by[r["language"]].append(r)
_g2 = _rnd.Random(20261205)
for lg in sorted(_by):
    for r in _g2.sample(_by[lg], min(8, len(_by[lg]))):
        items.append({"id": "rp_" + r["filename"], "kind": "replay_sentence", "language": lg, "ipa": r["ipa"], "voice": str(r["prompt_audio"]), "tts_voice": True})
_ta = [r for r in _tr if r["language"] == "ta" and r["filename"] not in {x["filename"] for k, v in PLAN["roles"].items() if k.startswith("eval") for x in v}]
_g = _rnd.Random(20261204); _sh = [r for r in _ta if len(r["ipa"].split()) <= 3]; _lo = [r for r in _ta if len(r["ipa"].split()) >= 6]
for r in _g.sample(_sh, 60) + _g.sample(_lo, 40):
    items.append({"id": "ta_" + r["filename"], "kind": "ta_short" if len(r["ipa"].split()) <= 3 else "ta_sentence", "language": "ta", "ipa": r["ipa"], "voice": str(r["prompt_audio"]), "tts_voice": True})
assert not any(it["id"].split("_", 1)[1] in EVALF for it in items), "an evaluation row leaked into the dump"
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
for it in items: it["split"] = "eval" if h(it["id"]) % 4 == 0 else "fit"
'''
hdr = ("# ARM R COPY (regression/eos_repair) of regression/ta_eos/refit/eos_dump_ta.py (untouched): only the item block is\n"
       "# replaced (regime-matched rows, see the comment there). Model, delta merge, cfg 2, recording and labelling code unchanged.\n")
Path("er_dump.py").write_text(hdr + src[:a] + new_items + src[b:])
