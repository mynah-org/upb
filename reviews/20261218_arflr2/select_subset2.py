#!/usr/bin/env python3
"""Select the Arabic recogniser-floor subset from CV17-ar ar_heldout_all (g2p v2).

Full-written-pool expansion of reviews/20261218_arflr (which used ar_eval only,
n=60 primary). Tier definitions are EXACTLY arflr's (ar_g2p_v2.py:333-336):
  vowels=="written"  <=>  no vowel_guess and no mater_guess flag (guessed==0).
  n_vowel_guess counts vowel_guess+mater_guess flags.
  article_guess / article_unresolved are NOT counted in vowels (the definite
  article al- read without marks; its vowel/l are flagged, lines 12-14,40).

Primary gate subset P : vowels=="written" (equivalently n_vowel_guess==0,
  no vowel_guess/mater_guess flag). Manifest's own completeness field.
Strict sensitivity S : P and no flag containing "guess" (incl. article_guess).
Expanded sensitivity E: no vowel_guess flag (adds mater_guess-only rows).

Differences from arflr's select_subset.py (declared, minimal):
  - Source manifest is ar_heldout_all.jsonl (2,900 rows, split=="heldout")
    instead of ar_eval.jsonl (split=="eval"); both split values accepted and
    counted. ar_eval is loaded only for overlap context (membership sidecar).
  - NO cap of 100 (the point of this expansion is the full written pool).
Other hard filters identical: language==ar, evaluator duration window
[1.5, 14] s (eval_upb_native defaults), audio file exists, speaker disjoint
from ar_train_full and ar_train_k1match speaker sets. Manifest order.

Scoring union = E (superset of S and P); tier aggregates computed afterwards
from one hypothesis set. No vowel is invented: guessed rows are excluded
from P/S and only enter E as a labelled sensitivity.
Outputs: selected_union.jsonl/csv (rows verbatim), subset_membership.csv
(filename -> in ar_eval primary/expanded, for the incremental-row
sensitivity), selection_summary.json.
"""
import collections
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

BASE = Path.home() / "disk/ft-audio/ar_donor_20261204"
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/arflr2_screen")


def load(p):
    return [json.loads(l) for l in (BASE / p).read_text(encoding="utf-8").splitlines() if l.strip()]


def flat_flags(r):
    out = []
    for w in (r.get("ipa_flags") or []):
        out.extend(w if isinstance(w, list) else [w])
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ev = load("manifests_g2p_v2/ar_heldout_all.jsonl")
    eval_rows = load("manifests_g2p_v2/ar_eval.jsonl")
    train_full = load("manifests_g2p_v2/ar_train_full.jsonl")
    k1 = load("manifests_g2p_v2/ar_train_k1match.jsonl")
    spk_train = {r["speaker"] for r in train_full}
    spk_k1 = {r["speaker"] for r in k1}

    def is_written(r):
        fl = flat_flags(r)
        return (r.get("vowels") == "written" and r.get("n_vowel_guess") == 0
                and "vowel_guess" not in fl and "mater_guess" not in fl)

    def is_strict(r):
        return is_written(r) and not any("guess" in f for f in flat_flags(r))

    def is_expanded(r):
        return "vowel_guess" not in flat_flags(r)

    # equivalence checks of the written definition (must hold for every row)
    mism = sum(is_written(r) != (r.get("vowels") == "written") for r in ev)
    mism2 = sum(is_written(r) != (r.get("n_vowel_guess") == 0) for r in ev)

    ev_primary_files = {r["filename"] for r in eval_rows if is_written(r)}
    ev_expanded_files = {r["filename"] for r in eval_rows if is_expanded(r)}

    counts = {"ar_heldout_all_total": len(ev), "ar_eval_total": len(eval_rows),
              "splits_in_heldout_all": dict(collections.Counter(r.get("split") for r in ev)),
              "definition_mismatch_vowels_field": mism,
              "definition_mismatch_nvg_field": mism2,
              "heldout_speakers": len({r["speaker"] for r in ev}),
              "eval_speakers": len({r["speaker"] for r in eval_rows}),
              "heldout_speaker_overlap_train_full": len({r["speaker"] for r in ev} & spk_train),
              "heldout_speaker_overlap_k1match": len({r["speaker"] for r in ev} & spk_k1),
              "eval_rows_in_heldout_all": sum(1 for r in eval_rows if r["filename"] in {x["filename"] for x in ev})}
    tiers = {}
    for name, fn in (("primary_written", is_written), ("strict_no_any_guess", is_strict),
                     ("expanded_no_vowel_guess", is_expanded)):
        rows = [r for r in ev if fn(r)]
        tiers[name] = rows
        counts[name] = {
            "n": len(rows), "coverage_of_heldout_all": len(rows) / len(ev),
            "speakers": len({r["speaker"] for r in rows}),
            "duration_s_min": min(r["duration"] for r in rows),
            "duration_s_median": statistics.median(r["duration"] for r in rows),
            "duration_s_max": max(r["duration"] for r in rows),
            "duration_in_1.5_14": sum(1.5 <= r["duration"] <= 14.0 for r in rows),
            "spk_overlap_train_full": len({r["speaker"] for r in rows} & spk_train),
            "spk_overlap_k1match": len({r["speaker"] for r in rows} & spk_k1),
            "audio_exists": sum(os.path.exists(r["audio"]) for r in rows),
            "article_unresolved_gt0": sum((r.get("article_unresolved") or 0) > 0 for r in rows),
            "in_ar_eval_primary_n": sum(r["filename"] in ev_primary_files for r in rows),
            "in_ar_eval_expanded_n": sum(r["filename"] in ev_expanded_files for r in rows),
        }

    # per-speaker written-row concentration (subset-bias characterisation)
    by_spk_total = collections.Counter(r["speaker"] for r in ev)
    by_spk_written = collections.Counter(r["speaker"] for r in tiers["primary_written"])
    written_spks = sorted(by_spk_written)
    fracs = sorted(by_spk_written[s] / by_spk_total[s] for s in written_spks)
    counts["written_speaker_concentration"] = {
        "speakers_with_ge1_written": len(written_spks),
        "speakers_with_0_written": len(by_spk_total) - len(written_spks),
        "written_rows_per_speaker_min_median_max": [min(by_spk_written.values()),
                                                    statistics.median(by_spk_written.values()),
                                                    max(by_spk_written.values())],
        "written_fraction_of_speakers_rows_median": statistics.median(fracs),
        "written_fraction_min_max": [fracs[0], fracs[-1]],
        "speakers_all_rows_written": sum(1 for s in written_spks if by_spk_written[s] == by_spk_total[s]),
        "heldout_rows_from_written_speakers": sum(by_spk_total[s] for s in written_spks),
        "heldout_rows_from_written_speakers_that_are_written": sum(by_spk_written.values()),
    }

    # union to score = expanded; apply hard filters, NO cap, manifest order
    union, dropped = [], collections.Counter()
    for r in tiers["expanded_no_vowel_guess"]:
        if r.get("language") != "ar" or r.get("split") not in ("heldout", "eval"):
            dropped["split_language"] += 1; continue
        if not (1.5 <= float(r["duration"]) <= 14.0):
            dropped["duration_window"] += 1; continue
        if not os.path.exists(r["audio"]):
            dropped["audio_missing"] += 1; continue
        if r["speaker"] in spk_train or r["speaker"] in spk_k1:
            dropped["speaker_overlap_train"] += 1; continue
        union.append(r)

    tier_of = {}
    for r in union:
        tier_of[r["filename"]] = ("strict" if is_strict(r) else
                                  "primary_article_guess" if is_written(r) else "expanded_mater_only")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with open(OUTDIR / "selected_union.jsonl", "w", encoding="utf-8") as f:
        for r in union:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUTDIR / "selected_union.csv", "w", encoding="utf-8") as f:
        f.write("idx,filename,speaker,duration_s,vowels,n_vowel_guess,article_unresolved,tier,in_ar_eval_primary,in_ar_eval_expanded,split,ipa\n")
        for i, r in enumerate(union):
            ipa = r["ipa"].replace(",", ";")
            f.write(f"{i},{r['filename']},{r['speaker']},{r['duration']},{r['vowels']},"
                    f"{r['n_vowel_guess']},{r.get('article_unresolved')},{tier_of[r['filename']]},"
                    f"{int(r['filename'] in ev_primary_files)},{int(r['filename'] in ev_expanded_files)},"
                    f"{r.get('split')},{ipa}\n")
    with open(OUTDIR / "subset_membership.csv", "w", encoding="utf-8") as f:
        f.write("filename,in_ar_eval_primary,in_ar_eval_expanded\n")
        for r in union:
            f.write(f"{r['filename']},{int(r['filename'] in ev_primary_files)},"
                    f"{int(r['filename'] in ev_expanded_files)}\n")

    prompt_counts = collections.Counter(r.get("prompt_relation") for r in union)
    summary = {
        "manifest_heldout_all": str(BASE / "manifests_g2p_v2/ar_heldout_all.jsonl"),
        "manifest_heldout_all_sha256": sha(BASE / "manifests_g2p_v2/ar_heldout_all.jsonl"),
        "manifest_ar_eval_sha256": sha(BASE / "manifests_g2p_v2/ar_eval.jsonl"),
        "manifest_train_full_sha256": sha(BASE / "manifests_g2p_v2/ar_train_full.jsonl"),
        "manifest_k1match_sha256": sha(BASE / "manifests_g2p_v2/ar_train_k1match.jsonl"),
        "train_full_speakers": len(spk_train), "k1match_speakers": len(spk_k1),
        "counts": counts,
        "scored_union_n": len(union), "scored_union_speakers": len({r["speaker"] for r in union}),
        "tier_assignment_in_union": dict(collections.Counter(tier_of.values())),
        "prompt_relation_in_union": dict(prompt_counts),
        "prompt_audio_exists": sum(os.path.exists(r.get("prompt_audio") or "") for r in union),
        "dropped_by_hard_filters": dict(dropped),
        "cap": None, "order": "manifest order",
    }
    (OUTDIR / "selection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
