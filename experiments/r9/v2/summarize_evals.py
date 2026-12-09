#!/usr/bin/env python3
"""One table over evaluation directories (each with gen/results.json + recognition.json).

usage: summarize_evals.py OUT_PREFIX [--flags heldout_sentence_flags.json] LABEL=DIR [LABEL=DIR ...]
With --flags, `unseen` is the same mean restricted to test rows whose SENTENCE does not occur in the base
training manifest (read-speech corpora repeat sentences across speakers; 2026-12-09 audit).
Writes OUT_PREFIX.json and OUT_PREFIX.md. PER is reported only for languages whose real-speech floor passed
(`valid`); the mean is over the languages valid in every listed evaluation, so rows are comparable.
"""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
flags = None
if "--flags" in args:
    i = args.index("--flags")
    flags = {k: v for part in json.loads(Path(args[i + 1]).read_text()).values() for k, v in part.items()}
    del args[i:i + 2]
out, specs = args[0], [s.split("=", 1) for s in args[1:]]
table, valid_sets = [], []
for label, d in specs:
    d = Path(d)
    if not (d / "recognition.json").exists():
        table.append({"label": label, "missing": True})
        continue
    gen = json.loads((d / "gen" / "results.json").read_text())
    rec = json.loads((d / "recognition.json").read_text())
    valid = {lg for lg, ok in rec["valid_languages"].items() if ok}
    valid_sets.append(valid)
    for cond, summ in gen["summary"].items():
        per = {}
        for key, v in rec["by_condition_language"].items():
            c, lg = key.rsplit("|", 1)
            if c == cond:
                per[lg] = {"per": v["per"], "n": v["utterances"], "valid": bool(v.get("valid"))}
        unseen = {}
        if flags:
            acc = {}
            for it in rec.get("items", []):
                f = flags.get(it["filename"])
                if it["condition"] == cond and f is not None and not f["sentence_in_base_train"]:
                    a = acc.setdefault(it["language"], [0, 0, 0])
                    a[0] += it["edits"]; a[1] += it["ref_len"]; a[2] += 1
            unseen = {lg: {"per": a[0] / max(a[1], 1), "n": a[2]} for lg, a in acc.items()}
        table.append({"label": label, "condition": cond, "arm": gen["arm"], "step": gen["checkpoint_step"],
                      "weights": gen["contract"]["checkpoint"].get("weights", "raw"), "n": summ["n"],
                      "cap": summ["cap_rate"], "empty": summ["empty_rate"], "short": summ["short_rate"],
                      "long": summ["long_rate"], "dur_ratio": summ["median_duration_ratio"], "per": per, "unseen": unseen,
                      "floor": rec["real_speech_floor"]})
common = sorted(set.intersection(*valid_sets)) if valid_sets else []
for row in table:
    if row.get("missing"):
        continue
    vals = [row["per"][lg]["per"] for lg in common if lg in row["per"]]
    row["mean_valid_per"] = sum(vals) / len(vals) if len(vals) == len(common) and vals else None
    row["valid_languages"] = common
    u = [row["unseen"][lg]["per"] for lg in common if lg in row.get("unseen", {})]
    row["mean_valid_per_unseen_sentences"] = sum(u) / len(u) if len(u) == len(common) and u else None
Path(out + ".json").write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n")
langs = sorted({lg for r in table if not r.get("missing") for lg in r["per"]})
lines = ["| run | condition | n | mean PER (" + ",".join(common) + ") | unseen | " + " | ".join(langs) + " | cap | empty | short | long | dur |",
         "|---|---|---:|---:|---:|" + "---:|" * (len(langs) + 5)]
for r in table:
    if r.get("missing"):
        lines.append(f"| {r['label']} | MISSING |")
        continue
    cells = [(f"{r['per'][lg]['per']:.3f}" + ("" if r["per"][lg]["valid"] else "*")) if lg in r["per"] else "" for lg in langs]
    mean = "" if r["mean_valid_per"] is None else f"{r['mean_valid_per']:.3f}"
    un = "" if r.get("mean_valid_per_unseen_sentences") is None else f"{r['mean_valid_per_unseen_sentences']:.3f}"
    lines.append(f"| {r['label']} | {r['condition']} | {r['n']} | {mean} | {un} | " + " | ".join(cells)
                 + f" | {r['cap']:.3f} | {r['empty']:.3f} | {r['short']:.3f} | {r['long']:.3f} | {r['dur_ratio']:.2f} |")
lines.append("")
lines.append("`*` = the recogniser's real-speech floor failed for that language: exploratory, never decides.")
Path(out + ".md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
