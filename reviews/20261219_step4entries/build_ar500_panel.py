#!/usr/bin/env python3
"""Build the AR500 eval panel (dgx2 staging-step4) from CV17-ar ar_eval g2p-v2.

Selection semantics reused exactly from reviews/20261218_arflr/select_subset.py:
  primary (written) tier: vowels=="written" and n_vowel_guess==0 and no
  vowel_guess/mater_guess flag (flat_flags over ipa_flags).
  Hard filters (all counted): split==eval, language==ar, duration in the
  evaluator window [1.5, 14] s, audio exists, speaker disjoint from
  ar_train_full and ar_train_k1match speaker sets. Manifest order.

This builder additionally fails closed unless:
  - the primary tier is exactly 60 rows (the arflr/arflr2 floor subset size);
  - no primary row is dropped by a hard filter;
  - panel speakers are disjoint from the donor-train written subset
    (staging-step4/ar_donor/R1.jsonl speakers), from ar_train_full speakers
    and from ar_train_k1match speakers;
  - the R1 donor speaker set equals the ar_train_full written-primary
    speaker set recomputed here, and every R1 row is written-primary;
  - every selected row has an existing prompt_audio that is a different
    recording (and, where present, a different prompt_filename/prompt_text
    and the same prompt_speaker);
  - duplicate filenames: 0; all audio and prompt files exist;
  - output keys exactly equal the de_dose eval_manifest first-row keys.

Output schema (de_dose eval_manifest format, in order):
  filename, audio, ipa, language, duration, speaker, split,
  prompt_audio, prompt_policy
prompt_policy is set to "explicit_independent" (the pinned evaluator's
select_prompt verdict for an own prompt that is a different recording;
see eval_upb_native.py select_prompt in the e58f996 pinned bundle).

Stdlib only. Run on the worker via $STAGE/cpu.sh.
"""
import argparse
import collections
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def flat_flags(r):
    out = []
    for w in (r.get("ipa_flags") or []):
        out.extend(w if isinstance(w, list) else [w])
    return out


def is_written(r):
    fl = flat_flags(r)
    return (r.get("vowels") == "written" and r.get("n_vowel_guess") == 0
            and "vowel_guess" not in fl and "mater_guess" not in fl)


def is_strict(r):
    return is_written(r) and not any("guess" in f for f in flat_flags(r))


def is_expanded(r):
    return "vowel_guess" not in flat_flags(r)


def fail(msg):
    print(f"BUILD_AR500_FAIL: {msg}", file=sys.stderr)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ar-eval", required=True)
    ap.add_argument("--ar-train-full", required=True)
    ap.add_argument("--ar-k1match", required=True)
    ap.add_argument("--donor-manifest", required=True,
                    help="staging-step4/ar_donor/R1.jsonl (donor train written subset)")
    ap.add_argument("--schema-reference", required=True,
                    help="de_dose eval_manifest.jsonl whose first-row keys define the output schema")
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", required=True)
    a = ap.parse_args()

    for p in (a.ar_eval, a.ar_train_full, a.ar_k1match, a.donor_manifest, a.schema_reference):
        if not Path(p).is_file():
            fail(f"input missing: {p}")

    ev = load(a.ar_eval)
    train_full = load(a.ar_train_full)
    k1 = load(a.ar_k1match)
    donor = load(a.donor_manifest)
    ref_rows = load(a.schema_reference)
    if not ref_rows:
        fail("schema reference is empty")
    ref_keys = list(ref_rows[0].keys())
    ref_keysets = {tuple(r.keys()) for r in ref_rows}

    # written-definition equivalence over ar_eval (must be exact, as in arflr)
    mism_vowels = sum(is_written(r) != (r.get("vowels") == "written") for r in ev)
    mism_nvg = sum(is_written(r) != (r.get("n_vowel_guess") == 0) for r in ev)
    if mism_vowels or mism_nvg:
        fail(f"written-definition mismatches: vowels_field={mism_vowels} nvg_field={mism_nvg}")

    primary = [r for r in ev if is_written(r)]
    counts = {
        "ar_eval_v2_total": len(ev),
        "primary_written": len(primary),
        "strict_no_any_guess": sum(is_strict(r) for r in ev),
        "expanded_no_vowel_guess": sum(is_expanded(r) for r in ev),
        "definition_mismatch_vowels_field": mism_vowels,
        "definition_mismatch_nvg_field": mism_nvg,
    }
    if counts["primary_written"] != 60:
        fail(f"primary written tier is {counts['primary_written']} rows, expected exactly 60")

    # donor train written subset: R1 rows, cross-checked against train_full written
    donor_bad = sum(not is_written(r) for r in donor)
    if donor_bad:
        fail(f"donor manifest has {donor_bad} non-written-primary rows")
    tf_written = [r for r in train_full if is_written(r)]
    spk_donor = {r["speaker"] for r in donor}
    spk_tf_written = {r["speaker"] for r in tf_written}
    if spk_donor != spk_tf_written:
        fail(f"donor/R1 speaker set ({len(spk_donor)}) != train_full written speaker set "
             f"({len(spk_tf_written)}); symdiff={len(spk_donor ^ spk_tf_written)}")
    spk_train = {r["speaker"] for r in train_full}
    spk_k1 = {r["speaker"] for r in k1}

    # hard filters on the primary tier (select_subset semantics, counted)
    dropped = collections.Counter()
    selected = []
    for r in primary:
        if r.get("split") != "eval" or r.get("language") != "ar":
            dropped["split_language"] += 1
            continue
        if not (1.5 <= float(r["duration"]) <= 14.0):
            dropped["duration_window"] += 1
            continue
        if not os.path.exists(r["audio"]):
            dropped["audio_missing"] += 1
            continue
        if r["speaker"] in spk_train or r["speaker"] in spk_k1:
            dropped["speaker_overlap_train"] += 1
            continue
        if r["speaker"] in spk_donor:
            dropped["speaker_overlap_donor_written"] += 1
            continue
        selected.append(r)
    if dropped:
        fail(f"hard filters dropped primary rows: {dict(dropped)}")
    if len(selected) != 60:
        fail(f"selected {len(selected)} rows, expected 60")

    # speaker-disjointness, fail closed (set intersections, not just counters)
    spk_panel = {r["speaker"] for r in selected}
    overlaps = {
        "donor_R1_written": len(spk_panel & spk_donor),
        "train_full_all": len(spk_panel & spk_train),
        "k1match_all": len(spk_panel & spk_k1),
        "train_full_written": len(spk_panel & spk_tf_written),
    }
    if any(overlaps.values()):
        fail(f"panel speaker overlap non-zero: {overlaps}")

    if len({r["filename"] for r in selected}) != len(selected):
        fail("duplicate filenames in selected panel")

    out_rows = []
    prompt_checks = collections.Counter()
    for r in selected:
        prompt = r.get("prompt_audio")
        if not prompt:
            fail(f"{r['filename']}: no prompt_audio")
        if os.path.realpath(prompt) == os.path.realpath(r["audio"]):
            fail(f"{r['filename']}: prompt_audio is the target recording")
        if not os.path.exists(prompt):
            fail(f"{r['filename']}: prompt_audio missing on disk: {prompt}")
        if r.get("prompt_filename") is not None and r["prompt_filename"] == r["filename"]:
            fail(f"{r['filename']}: prompt_filename == filename")
        if r.get("prompt_text") is not None and r.get("text") is not None \
                and str(r["prompt_text"]).strip() == str(r["text"]).strip():
            fail(f"{r['filename']}: prompt_text == target text")
        if r.get("prompt_speaker") is not None and r["prompt_speaker"] != r["speaker"]:
            fail(f"{r['filename']}: prompt_speaker != speaker")
        prompt_checks["explicit_independent_ok"] += 1
        row = {
            "filename": r["filename"],
            "audio": r["audio"],
            "ipa": r["ipa"],
            "language": r["language"],
            "duration": r["duration"],
            "speaker": r["speaker"],
            "split": r["split"],
            "prompt_audio": prompt,
            "prompt_policy": "explicit_independent",
        }
        if list(row.keys()) != ref_keys:
            fail(f"output keys {list(row.keys())} != schema-reference keys {ref_keys}")
        out_rows.append(row)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    durs = [float(r["duration"]) for r in out_rows]
    summary = {
        "panel": str(out),
        "panel_sha256": sha(out),
        "panel_rows": len(out_rows),
        "panel_speakers": len(spk_panel),
        "duration_s": {
            "min": min(durs), "median": statistics.median(durs),
            "max": max(durs), "sum": sum(durs),
        },
        "schema_keys": ref_keys,
        "schema_reference": str(a.schema_reference),
        "schema_reference_sha256": sha(a.schema_reference),
        "schema_reference_rows": len(ref_rows),
        "schema_reference_distinct_key_orders": len(ref_keysets),
        "selection_rule": (
            "primary written tier of manifests_g2p_v2/ar_eval.jsonl "
            "(vowels==written and n_vowel_guess==0 and no vowel_guess/mater_guess flag; "
            "select_subset.py semantics), then hard filters split==eval, language==ar, "
            "1.5<=duration<=14, audio exists, speaker disjoint from train_full/k1match/donor-R1; "
            "manifest order; no cap (tier size 60)"),
        "counts": counts,
        "dropped_by_hard_filters": dict(dropped),
        "speaker_overlap_panel_vs": overlaps,
        "speaker_counts": {
            "panel": len(spk_panel), "donor_R1": len(spk_donor),
            "train_full_all": len(spk_train), "train_full_written": len(spk_tf_written),
            "k1match_all": len(spk_k1),
        },
        "donor_rows": len(donor),
        "train_full_written_rows": len(tf_written),
        "audio_exists": sum(os.path.exists(r["audio"]) for r in out_rows),
        "prompt_exists_and_checks": dict(prompt_checks),
        "prompt_policy_counts": dict(collections.Counter(r["prompt_policy"] for r in out_rows)),
        "sources": {
            "ar_eval_v2": {"path": a.ar_eval, "sha256": sha(a.ar_eval), "rows": len(ev)},
            "ar_train_full_v2": {"path": a.ar_train_full, "sha256": sha(a.ar_train_full),
                                 "rows": len(train_full)},
            "ar_k1match_v2": {"path": a.ar_k1match, "sha256": sha(a.ar_k1match), "rows": len(k1)},
            "donor_R1": {"path": a.donor_manifest, "sha256": sha(a.donor_manifest),
                         "rows": len(donor)},
        },
        "builder": str(Path(__file__).resolve()),
        "builder_sha256": sha(Path(__file__).resolve()),
        "status": "BUILT_FAIL_CLOSED_CHECKS_PASS",
    }
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    summary["receipt"] = str(a.receipt)
    summary["receipt_sha256"] = sha(a.receipt)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
