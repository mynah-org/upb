"""B20M: the 107 ta3_x evaluation items of B20A (b20_access.py selection: roles seen / novel / twin, first 40 each, rows with a
same-speaker prompt by assign_prompts(rows, rows, 20261201)), text only, for the expected-token contract. usage: mk_b20m_items.py OUT.json"""
import json, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "fable-experiments"))
from upb_iface.data import assign_prompts, read_manifest
XF = S / "weekend/b20/from_B/run_ta3_x"; plan = json.load(open(XF / "plan.json"))
rows = [r for r in read_manifest(XF / "eval.jsonl", 0, []) if r["language"] == "ta"]; rows, _ = assign_prompts(rows, rows, 20261201)
by = {r["filename"]: r for r in rows}
items = [{"filename": it["filename"], "speaker": it["speaker"], "language": "ta", "ipa": it["text"], "role": role}
         for role in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][role][:40] if it["filename"] in by]
assert len(items) == 107
json.dump({"items": items}, open(sys.argv[1], "w"), ensure_ascii=False, indent=1); print(len(items))
