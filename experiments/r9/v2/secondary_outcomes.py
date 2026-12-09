#!/usr/bin/env python3
"""Secondary outcomes of matched free-running readouts (CPU, stdlib + STIT's pure phonetics module).

The primary criterion of a comparison (mean phone error rate, fixed before the run) is not touched here. This
reads what the aggregate can hide, on the SAME generations:

  errors      substitution / deletion / insertion rates per reference phone, and where deletions sit in the
              utterance (head / middle / tail fifth): a tail excess is early stopping, not phone quality;
  duration    duration ratio, early-stop pressure of the EOS logit, cap rate;
  held-out    sentences absent from training; phone tokens in a diphone context absent from the training
              manifest of that language (compositional generalisation at the phone level);
  contrasts   `stit.phonetics.compare`: only (language, feature) cells where the recogniser kept the feature on
              REAL speech (`calibrate` on real_rows.jsonl) are scored; the rest is NOT_MEASURED with its reason;
  phones      per-phone recall differences (exploratory).

Every pair is baseline vs candidate on matched (file, seed) items of one condition. Tests are exact McNemar on
matched tokens or a paired bootstrap over utterances. Many cells are tested: a single small p value is a
follow-up hypothesis, not a result.

usage: secondary_outcomes.py OUT.json --stit STIT_SRC --real real_rows.jsonl --train train.jsonl
           [--flags heldout_sentence_flags.json] [--condition upb_true_cfg2 ...] LABEL=EVAL_DIR [LABEL=EVAL_DIR ...]
       pairs: every later label against every earlier one (list the baseline first).
       LABEL=EVAL_DIR@RAW.jsonl uses the recogniser's own tokens (raw_recognise.py --eval-dir) instead of the
       scorer's re-segmented lists; required for the feature contrasts (affricate, length) to be measurable.
"""
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def take(args, flag, many=False):
    vals = []
    while flag in args:
        i = args.index(flag)
        vals.append(args[i + 1])
        del args[i:i + 2]
    return vals if many else (vals[-1] if vals else None)


def tail_position(i, n):
    return "head" if i < 0.2 * n else ("tail" if i >= 0.8 * n else "middle")


def boot_ci(deltas, n_boot=2000, seed=0):
    if len(deltas) < 8:
        return None
    rng, k = random.Random(seed), len(deltas)
    means = sorted(sum(deltas[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)]


def main():
    args = sys.argv[1:]
    stit_src, real, train = take(args, "--stit"), take(args, "--real"), take(args, "--train")
    flags_path, conditions = take(args, "--flags"), take(args, "--condition", many=True) or ["upb_true_cfg2", "upb_true_cfg1"]
    out_path, runs = Path(args[0]), [a.split("=", 1) for a in args[1:]]
    sys.path.insert(0, stit_src)
    from stit import phonetics as P
    from stit.recurrence import mcnemar_exact

    real_rows = [json.loads(x) for x in Path(real).read_text(encoding="utf-8").splitlines()]
    for r in real_rows:                      # raw_recognise.py rows carry the IPA string; STIT segments it itself
        r["ref"] = r.get("ipa", r.get("ref"))
    calibration = P.calibrate(real_rows)
    usable = sorted(k for k, v in calibration["cells"].items() if v["status"] == "USABLE")
    flags = {}
    if flags_path:
        flags = {k: v for part in json.loads(Path(flags_path).read_text()).values() for k, v in part.items()}
    diphones = defaultdict(set)
    for line in Path(train).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        seq = ["#"] + P.segment(row["ipa"])
        diphones[row["language"]].update(zip(seq, seq[1:]))

    data, valid = {}, None
    for label, d in runs:
        d, _, raw_path = d.partition("@")
        d = Path(d)
        raw = {}
        if raw_path:
            for line in Path(raw_path).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                raw[r["key"]] = r
        rec = json.loads((d / "recognition.json").read_text())
        gen = json.loads((d / "gen" / "results.json").read_text())
        ratio = {(r["condition"], r["filename"], r["seed"]): r.get("duration_ratio")
                 for r in json.loads((d / "recognition_input.json").read_text())["records"]}
        eos = {}
        trace = d / "gen" / "eos_traces.jsonl"
        if trace.is_file():
            for line in trace.read_text().splitlines():
                t = json.loads(line)
                eos[(t["condition"], t["filename"], t["seed"])] = t["eos"]
        if valid is None:
            valid = sorted(lg for lg, ok in rec["valid_languages"].items() if ok)
        items = {}
        for it in rec["items"]:
            key = (it["condition"], it["filename"], it["seed"])
            if raw_path:                     # recogniser vocabulary tokens + IPA string: STIT's own segmentation
                r = raw["|".join(map(str, key))]
                ref, hyp = P.segment(r["ipa"]), r["hyp"]
            else:                            # the scorer's lists (affricates and length marks already split)
                ref, hyp = P.segment(it["ref"]), it["hyp"]
            pairs = P.align(ref, P.segment(hyp))
            items[key] = {"lang": it["language"], "ref": ref, "hyp": hyp, "pairs": pairs, "ratio": ratio.get(key),
                          "eos": eos.get(key), "cap": bool(it.get("hit_max_frames")), "frames": it.get("frames")}
        data[label] = {"items": items, "summary": gen.get("summary", {}), "dir": str(d), "raw_tokens": raw_path or None,
                       "checkpoint_step": gen.get("checkpoint_step")}

    def describe(items):
        """items: list of item dicts of one language group."""
        pairs = [p for it in items for p in it["pairs"]]
        er = P.error_rates(pairs)
        n = max(er["n"], 1)
        where = Counter()
        tok = {"seen": [0, 0], "unseen": [0, 0]}
        for it in items:
            i, m, prev = 0, len(it["ref"]), "#"
            for r, h in it["pairs"]:
                if r is None:
                    continue
                if h is None:
                    where[tail_position(i, m)] += 1
                kind = "seen" if (prev, r) in diphones[it["lang"]] else "unseen"
                tok[kind][0] += int(h == r)
                tok[kind][1] += 1
                prev, i = r, i + 1
        ratios = [it["ratio"] for it in items if it["ratio"] is not None]
        early = [max(it["eos"][:max(1, int(0.7 * len(it["eos"])))]) for it in items if it["eos"]]
        dels = max(er["del"], 1)
        return {"utterances": len(items), "ref_phones": er["n"], "per": er["per"], "sub_rate": round(er["sub"] / n, 4),
                "del_rate": round(er["del"] / n, 4), "ins_rate": round(er["ins"] / n, 4),
                "del_share_head_middle_tail": [round(where[k] / dels, 3) for k in ("head", "middle", "tail")],
                "median_duration_ratio": round(statistics.median(ratios), 3) if ratios else None,
                "short_rate_lt_0.8": round(sum(r < 0.8 for r in ratios) / len(ratios), 3) if ratios else None,
                "long_rate_gt_1.25": round(sum(r > 1.25 for r in ratios) / len(ratios), 3) if ratios else None,
                "cap_rate": round(sum(it["cap"] for it in items) / max(len(items), 1), 3),
                "median_early_eos_logit": round(statistics.median(early), 2) if early else None,
                "token_recall_seen_diphone": round(tok["seen"][0] / tok["seen"][1], 4) if tok["seen"][1] else None,
                "token_recall_unseen_diphone": round(tok["unseen"][0] / tok["unseen"][1], 4) if tok["unseen"][1] else None,
                "unseen_diphone_tokens": tok["unseen"][1]}

    def utt_per(it):
        er = P.error_rates(it["pairs"])
        return (er["sub"] + er["del"] + er["ins"]) / max(er["n"], 1)

    out = {"schema": "upb-secondary-outcomes/1", "status": "COMPLETE", "valid_languages": valid, "conditions": conditions,
           "runs": {k: {"dir": v["dir"], "raw_tokens": v["raw_tokens"], "checkpoint_step": v["checkpoint_step"]} for k, v in data.items()},
           "calibration": {"real_rows": len(real_rows), "usable_cells": usable,
                           "cells": {k: v for k, v in calibration["cells"].items() if v["lang"] in (valid or [])}},
           "note": "secondary / exploratory; the primary criterion of each comparison is fixed elsewhere",
           "by_run": {}, "pairs": {}}
    for label, run in data.items():
        for cond in conditions:
            sel = [it for (c, _, _), it in run["items"].items() if c == cond and it["lang"] in valid]
            if not sel:
                continue
            block = {"all_valid": describe(sel)}
            for lg in valid:
                block[lg] = describe([it for it in sel if it["lang"] == lg])
            if flags:
                for name, want in (("unseen_sentences", False), ("seen_sentences", True)):
                    part = [it for (c, fn, _), it in run["items"].items() if c == cond and it["lang"] in valid
                            and fn in flags and bool(flags[fn]["sentence_in_base_train"]) == want]
                    if part:
                        block[name] = describe(part)
            out["by_run"][f"{label}|{cond}"] = block

    labels = [r[0] for r in runs]
    for j, cand in enumerate(labels):
        for base in labels[:j]:
            for cond in conditions:
                A, B = data[base]["items"], data[cand]["items"]
                keys = sorted(k for k in A if k[0] == cond and k in B and A[k]["lang"] in valid)
                if not keys:
                    continue
                res = {"matched_utterances": len(keys)}
                for group in ["all_valid"] + valid:
                    ks = [k for k in keys if group == "all_valid" or A[k]["lang"] == group]
                    deltas = [utt_per(B[k]) - utt_per(A[k]) for k in ks]
                    a, b = describe([A[k] for k in ks]), describe([B[k] for k in ks])
                    row = {"utterances": len(ks), "mean_utterance_per_delta": round(sum(deltas) / max(len(deltas), 1), 4),
                           "ci95": boot_ci(deltas)}
                    for f in ("per", "sub_rate", "del_rate", "ins_rate", "median_duration_ratio", "cap_rate",
                              "token_recall_unseen_diphone", "token_recall_seen_diphone"):
                        if a[f] is not None and b[f] is not None:
                            row[f"{f}_base_cand"] = [a[f], b[f]]
                    res[group] = row
                # matched tokens: reference position -> recognised as itself, in each system
                phone, unseen = defaultdict(lambda: [0, 0, 0, 0]), [0, 0, 0, 0]
                for k in keys:
                    hits = []
                    for it in (A[k], B[k]):
                        hits.append([h == r for r, h in it["pairs"] if r is not None])
                    prev = "#"
                    for i, r in enumerate(A[k]["ref"]):
                        x, y = hits[0][i], hits[1][i]
                        cell = 0 if (x and y) else (1 if x else (2 if y else 3))
                        phone[r][cell] += 1
                        if (prev, r) not in diphones[A[k]["lang"]]:
                            unseen[cell] += 1
                        prev = r
                rows = []
                for p, (both, only_a, only_b, neither) in phone.items():
                    n = both + only_a + only_b + neither
                    if n >= 40:
                        rows.append({"phone": p, "n": n, "recall_base": round((both + only_a) / n, 3),
                                     "recall_cand": round((both + only_b) / n, 3), "only_base": only_a, "only_cand": only_b,
                                     "p_mcnemar": float(f"{mcnemar_exact(only_a, only_b):.3g}")})
                rows.sort(key=lambda r: r["recall_cand"] - r["recall_base"])
                res["phones_tested"] = len(rows)
                res["phones_largest_loss"], res["phones_largest_gain"] = rows[:8], rows[::-1][:8]
                n_un = sum(unseen)
                res["unseen_diphone_tokens"] = {"n": n_un, "only_base": unseen[1], "only_cand": unseen[2],
                                                "recall_base": round((unseen[0] + unseen[1]) / n_un, 4) if n_un else None,
                                                "recall_cand": round((unseen[0] + unseen[2]) / n_un, 4) if n_un else None,
                                                "p_mcnemar": float(f"{mcnemar_exact(unseen[1], unseen[2]):.3g}") if n_un else None}
                mk = lambda items: [{"key": "|".join(map(str, k)), "lang": items[k]["lang"], "ref": items[k]["ref"],
                                     "hyp": items[k]["hyp"]} for k in keys]
                cmp_ = P.compare(mk(A), mk(B), calibration)
                res["contrasts"] = {k: v for k, v in cmp_["cells"].items() if v.get("status") not in ("NOT_MEASURED",)
                                    and not k.endswith("|PER")}
                res["contrasts_not_measured"] = sum(v.get("status") == "NOT_MEASURED" for v in cmp_["cells"].values())
                out["pairs"][f"{cand}-vs-{base}|{cond}"] = res
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    brief = {k: {"per_delta": v["all_valid"]["mean_utterance_per_delta"], "ci95": v["all_valid"]["ci95"],
                 "sub": v["all_valid"].get("sub_rate_base_cand"), "del": v["all_valid"].get("del_rate_base_cand"),
                 "ins": v["all_valid"].get("ins_rate_base_cand"), "unseen_diphone": v["unseen_diphone_tokens"],
                 "contrasts": v["contrasts"]} for k, v in out["pairs"].items()}
    print(json.dumps({"usable_cells": usable, "pairs": brief}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
