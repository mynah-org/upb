#!/usr/bin/env python3
"""C-MERGE item sets for u7_gen.py (CPU, deterministic). The items are the PX evaluation items, built EXACTLY as
p4_acquisition/generate_acquisition.py builds them (same plan roles, same manifest reader, assign_prompts(rows, rows,
20261201), same target fields), so generation of the merged delta is paired item-for-item and seed-for-seed with the
PX-ta-eval / PX-kab-eval outputs of base and the single-donor checkpoints:
  Tamil  run/ta3_x   roles eval_seen_word, eval_novel_word, eval_twin          (PX-ta-eval: base, lora4000 = B11)
  Kabyle run/kab1c_x roles eval_seen_word, eval_novel_word, eval_twin, eval_replay (PX-kab-eval: base, t4000 = KC)
The frozen preservation panel = kab1c_x eval_replay (202 rows; identical filenames in ta3_x, prompts may differ there).
usage: cmerge_items.py full OUT.json
       cmerge_items.py parity OUT_TA.json OUT_KAB.json N    (first N items of eval_twin + eval_seen_word per language)"""
import json, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments")]
from upb_iface import edits  # noqa: E402
from upb_iface.data import assign_prompts, read_manifest  # noqa: E402

SETS = (("ta", S / "run/ta3_x", ("eval_seen_word", "eval_novel_word", "eval_twin")),
        ("kab", S / "run/kab1c_x", ("eval_seen_word", "eval_novel_word", "eval_twin", "eval_replay")))
ORDER = ("eval_seen_word", "eval_novel_word", "eval_twin", "eval_transfer_target", "eval_transfer_twin", "eval_replay")


def build(tag, d, roles, max_items=2000):
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    rows = read_manifest(d / "eval.jsonl", 0, [])
    rows, _ = assign_prompts(rows, rows, 20261201)
    by = {r["filename"]: r for r in rows}
    out = []
    for role in ORDER:
        if role not in roles:
            continue
        for it in plan["roles"].get(role, [])[:max_items]:
            row = by.get(it["filename"])
            if row is None:
                continue
            item = {"id": f"{tag}__{role}__{it['filename']}", "filename": it["filename"], "role": role, "language": it["language"],
                    "speaker": it["speaker"], "ipa": it["text"], "audio": row["audio"], "voices": {"host": row["prompt_audio"]}, "plan": str(d)}
            if role != "eval_replay" and it.get("phone_index") is not None:
                want = edits.base_phone(it["true_symbol"])
                other = plan["spec"]["twin"] if it["true_symbol"] == plan["spec"]["target"] else plan["spec"]["target"]
                avoid = edits.base_phone(other)
                if want and avoid and want != avoid:
                    item["target"] = {"ref_index": it["phone_index"], "want": want, "avoid": avoid}
            out.append(item)
    return out


def main():
    if sys.argv[1] == "full":
        items = [i for tag, d, roles in SETS for i in build(tag, d, roles)]
        assert len({i["id"] for i in items}) == len(items)
        Path(sys.argv[2]).write_text(json.dumps({"schema": "cmerge-items/1", "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        import collections
        print(dict(collections.Counter((i["id"].split("__")[0], i["role"]) for i in items)))
    else:
        n = int(sys.argv[4])
        for (tag, d, roles), o in zip(SETS, sys.argv[2:4]):
            its = build(tag, d, roles)
            pick = [i for i in its if i["role"] == "eval_twin"][:n] + [i for i in its if i["role"] == "eval_seen_word"][:n]
            Path(o).write_text(json.dumps({"schema": "cmerge-items/1", "items": pick}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(tag, len(pick))


if __name__ == "__main__":
    main()
