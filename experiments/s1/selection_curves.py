#!/usr/bin/env python3
"""CPU comparison of STIT's selection profiles on a prepared pool (no audio is read, nothing is trained).

Pool = the rows of SOURCE whose path holds SUBSTRING, minus the evaluation readers and texts recorded in the dose
build's REPORT.json. For each budget: the matched random baseline (mean over seeds) and each profile, with phones
and contexts by number of examples. Corpus statistics only: which of them predicts acquisition is what the trained
arms are for (docs/DATA_OUTCOMES.md).
usage: selection_curves.py SOURCE.jsonl SUBSTRING DOSE_REPORT.json OUT.json [--budgets-min 20,60,180] [--cap-s 150]"""
import argparse
import json
import os

from stit import select as S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("substring"); ap.add_argument("report"); ap.add_argument("out")
    ap.add_argument("--budgets-min", default="20,60,180"); ap.add_argument("--cap-s", type=float, default=150.0)
    a = ap.parse_args()
    rep = json.load(open(a.report, encoding="utf-8"))
    rows = []
    for x in open(a.source, encoding="utf-8"):
        if a.substring in x:
            r = json.loads(x)
            if a.substring not in r["path"] or not os.path.exists(r["path"]):      # the PATH is tested; rows without audio are not candidates
                continue
            name = os.path.splitext(os.path.basename(r["path"]))[0]
            rows.append({"id": name, "ipa": r["transcript"], "duration": float(r["duration"]), "speaker": name.split("_")[0]})
    if "eval_texts" not in rep:
        raise SystemExit("the dose report holds no eval_texts: rebuild it with the current build_dose.py (held-out texts must be excluded here too)")
    exclude = {"speakers": rep["eval_readers"], "texts": rep["eval_texts"]}
    budgets = [float(m) * 60 for m in a.budgets_min.split(",")]
    lim = rep["limits"]
    out = S.curves(rows, budgets, profiles=("breadth", "depth", "balanced", "rare_floor"), seeds=(1, 2, 3, 4, 5), speaker_cap_s=a.cap_s,
                   exclude=exclude, min_s=lim["min_s"], max_s=lim["max_s"])
    out.update({"source": a.source, "substring": a.substring, "eval_readers_excluded": len(rep["eval_readers"]), "speaker_cap_s": a.cap_s,
                "selector": {"name": S.NAME, "version": S.VERSION}, "profiles": {k: S.PROFILES[k] for k in ("breadth", "depth", "balanced", "rare_floor")}})
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for b in out["budgets_s"]:
        print(f"--- {b / 60:.0f} min")
        for m, v in out["methods"].items():
            r = v[str(b)]
            print(f"{m:11} rows {r['rows']:>6} spk {r['speakers']:>5} phones {r['phones']:>4} ph>=20 {r['phones_at_least']['20']:>5} ctx {r['contexts']:>6} ctx>=2 {r['contexts_at_least']['2']:>6} "
                  f">=5 {r['contexts_at_least']['5']:>6} >=10 {r['contexts_at_least']['10']:>6} tok {r['token_share']} med {r['median_row_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
