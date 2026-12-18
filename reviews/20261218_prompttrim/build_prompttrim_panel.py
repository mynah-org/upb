#!/usr/bin/env python3
"""Build a prompt-trimmed copy of panel_test8 for the Neon #11 Stage-1 falsifier.

Mechanism (pinned evaluator eval_upb_native.py, rev 0e369e6, verified on dgx):
  * select_prompt(row) uses row["prompt_audio"] as-is. There is NO evaluator-side
    slicing by word timings/offsets: `split` (prompt_s/target_start_s/words_prompt)
    is only checked for non-overlap on self_prompt rows, never applied to audio.
  * Rows without prompt_audio get a deterministic speaker_mate from the WHOLE
    manifest pool (assign_prompts(pool=raw)): same (language, speaker), different
    recording and IPA, sorted by filename, index sha256(filename) % len(mates).
    The mate's `audio` (a TARGET slice) is what is encoded as the voice prompt.
  * PhonemeBatchTTS.voice_latents(path) encodes only the first voice_sec=5.0 s
    of the prompt file (hybrid/tts/phonemes/batch.py). Trimming beyond 5 s of a
    longer prompt therefore cannot change generation; the receipt reports the
    effective (<=5 s) saving separately.

So this builder:
  1. replicates select_prompt/assign_prompts/choose_rows exactly (pure logic,
     copied from the pinned evaluator) to find, per panel_test8 row, the file
     that will actually serve as the voice prompt;
  2. trims each unique effective prompt source at
         cut = speech_end_est + pad_s
     with speech_end_est from stit.audio.analyze (the estimator build_trim_manifests.py
     uses; NOT stit.speech_bounds -- see that builder's module docstring for the
     measured disagreement) and the decision function imported from
     experiments/r9/build_trim_manifests.py (decide());
  3. writes trimmed (or verbatim-copied) prompt WAVs under --prompt-dir and a new
     manifest with every field preserved except prompt_audio, now pointing at the
     staging copy. For former speaker_mate rows this makes the effective prompt
     explicit (evaluator policy becomes explicit_independent for those rows; the
     audio content is the same mate recording, trimmed). Target `audio`,
     `duration`, IPA, language, speaker, split etc. are untouched;
  4. also writes the preserve-chosen 94-row subset (choose_rows with
     per-language 12, duration 1.5-14 s -- run.sh preserve's selection, in
     original panel order) so a `run.sh gen` entry (which has no
     per-language/duration filter args) stays matched to PV500 seed 11.

Threshold deviation from the training-trim precedent, stated plainly: the
precedent builder defaults to pad_s=0.15, min_saving_s=0.10 (trim only when
trail > 0.25 s). The Neon Stage-1 spec is "eval prompts trimmed to <=0.15 s
trail", so this builder defaults to min_saving_s=0.0: every row with trail
> 0.15 s is cut at the same end+0.15 point the precedent uses, and the receipt
reports how many rows the precedent default would have left verbatim.
No-speech-found rows (speech_end_est is None) stay verbatim and are counted.

Outputs are deterministic: unique sources named by first appearance in panel
order, PCM_16 WAV slices / byte copies, manifests dumped in panel order.
Source panel and audio are never modified.

Usage (worker CPU only, via $STAGE/cpu.sh):
    $STAGE/cpu.sh build_prompttrim_panel.py \
        --input-manifest ~/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl \
        --output-manifest ~/upb-runtime/staging-prompttrim/panel_test8_prompttrim.jsonl \
        --subset-manifest ~/upb-runtime/staging-prompttrim/panel_pvtrim94.jsonl \
        --prompt-dir ~/upb-runtime/staging-prompttrim/prompt_audio \
        --receipt ~/upb-runtime/staging-prompttrim/prompttrim.receipt.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
from collections import defaultdict

EPS = 1e-9
_BAD_NAME = re.compile(r"[^A-Za-z0-9_.\-]")


# --- pinned-evaluator prompt logic, replicated exactly (pure) -----------------

def select_prompt(row):
    audio = os.path.realpath(str(row["audio"]))
    prompt = row.get("prompt_audio")
    if not prompt:
        return None, "no_prompt_audio"
    if os.path.realpath(str(prompt)) == audio:
        return None, "prompt_is_target_recording"
    split = row.get("split") or {}
    if row.get("self_prompt") and split:
        ps, ts = split.get("prompt_s"), split.get("target_start_s")
        if ps is None or ts is None or float(ts) < float(ps):
            return None, "self_prompt_overlaps_target"
        return str(prompt), "self_split"
    if row.get("prompt_ipa") is not None and str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
        return None, "prompt_shares_target_text"
    return str(prompt), "explicit_independent"


def effective_prompts(rows):
    """Per row: (effective_prompt_path_or_None, policy, mate_filename_or_None).

    Mirrors assign_prompts(rows, pool=rows) in the pinned evaluator.
    """
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    out = []
    for r in rows:
        prompt, policy = select_prompt(r)
        mate_fn = None
        if prompt is None and policy == "no_prompt_audio":
            audio = os.path.realpath(str(r["audio"]))
            mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))]
                            if os.path.realpath(str(m["audio"])) != audio
                            and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
                           key=lambda m: m["filename"])
            if mates:
                digest = int(hashlib.sha256(str(r["filename"]).encode()).hexdigest(), 16)
                mate = mates[digest % len(mates)]
                prompt, policy, mate_fn = str(mate["audio"]), "speaker_mate", str(mate["filename"])
            else:
                policy = "no_independent_mate"
        out.append((prompt, policy, mate_fn))
    return out


def preserve_chosen_filenames(rows):
    """choose_rows(rows, all languages, per_language=12, 1.5<=duration<=14)."""
    by_lang = defaultdict(list)
    for r in rows:
        d = r.get("duration")
        if d is not None and not (1.5 <= float(d) <= 14.0):
            continue
        by_lang[str(r["language"])].append(r)
    chosen = []
    for lang in sorted(by_lang):
        ordered = sorted(by_lang[lang],
                         key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        chosen.extend(ordered[:12])
    return {str(r["filename"]) for r in chosen}


# --- helpers -------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trim_builder(path):
    spec = importlib.util.spec_from_file_location("build_trim_manifests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trail_block(values_before, values_after):
    vals_b = sorted(v for v in values_before if v is not None)
    vals_a = sorted(v for v in values_after if v is not None)

    def pct(vals, q):
        if not vals:
            return None
        if len(vals) == 1:
            return float(vals[0])
        pos = q * (len(vals) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(vals) - 1)
        frac = pos - lo
        return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)

    def summ(vals):
        return {"n": len(vals),
                "median_s": round(pct(vals, 0.5), 6) if vals else None,
                "p95_s": round(pct(vals, 0.95), 6) if vals else None,
                "max_s": round(vals[-1], 6) if vals else None,
                "frac_gt_0.25s": round(sum(1 for v in vals if v > 0.25) / len(vals), 6) if vals else None,
                "frac_gt_0.15s": round(sum(1 for v in vals if v > 0.15 + 1e-9) / len(vals), 6) if vals else None}

    return {"before": summ(vals_b), "after": summ(vals_a),
            "n_unknown_trail": (len(values_before) - len(vals_b))}


def build(args):
    trim_mod = load_trim_builder(args.trim_builder)
    decide = trim_mod.decide

    input_manifest = os.path.abspath(args.input_manifest)
    output_manifest = os.path.abspath(args.output_manifest)
    subset_manifest = os.path.abspath(args.subset_manifest) if args.subset_manifest else None
    prompt_dir = os.path.abspath(args.prompt_dir)
    receipt_path = os.path.abspath(args.receipt)
    for p in (output_manifest, subset_manifest, receipt_path):
        if p and os.path.exists(p) and not args.overwrite:
            raise SystemExit("refused: %s exists (pass --overwrite to rebuild)" % p)
        if p and os.path.abspath(p) == input_manifest:
            raise SystemExit("refused: output would overwrite the input manifest")

    sys.path.insert(0, args.stit_src)
    import soundfile as sf  # noqa: E402
    from stit.audio import analyze  # noqa: E402

    with open(input_manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit("refused: input manifest has no rows")
    filenames = [str(r["filename"]) for r in rows]
    if len(filenames) != len(set(filenames)):
        raise SystemExit("refused: duplicate filenames in input manifest")

    eff = effective_prompts(rows)
    chosen94 = preserve_chosen_filenames(rows)

    # Per-unique-source measurement (first-appearance order in panel order).
    uniq = {}
    order = []
    for (_prompt, _policy, _mate), r in zip(eff, rows):
        if _prompt is None:
            continue
        key = os.path.realpath(_prompt)
        if key not in uniq:
            uniq[key] = {"source": _prompt, "first_filename": str(r["filename"])}
            order.append(key)
    for idx, key in enumerate(order, start=1):
        e = uniq[key]
        src = e["source"]
        if not os.path.exists(src):
            raise SystemExit("refused: prompt source missing: %s" % src)
        info = sf.info(src)
        total_s = info.frames / info.samplerate if info.samplerate else 0.0
        prof = analyze(src)
        dec = decide(total_s, prof.get("speech_end_est"),
                     pad_s=args.pad_s, min_saving_s=args.min_saving_s)
        precedent = decide(total_s, prof.get("speech_end_est"),
                           pad_s=args.pad_s, min_saving_s=0.10)
        stem = _BAD_NAME.sub("_", os.path.splitext(os.path.basename(src))[0])
        name = "%04d__%s.wav" % (idx, stem)
        e.update({
            "index": idx, "output_name": name,
            "target_audio": os.path.join(prompt_dir, name),
            "samplerate": int(info.samplerate), "frames": int(info.frames),
            "channels": int(info.channels), "format": info.format,
            "subtype": info.subtype,
            "source_sha256": sha256_file(src),
            "decision": dec,
            "precedent_default_action": precedent["action"],
            "total_s": total_s,
        })

    # Write staged prompt files: trimmed slice (PCM_16 WAV) or verbatim byte copy.
    os.makedirs(prompt_dir, exist_ok=True)
    for key in order:
        e = uniq[key]
        tgt = e["target_audio"]
        if os.path.exists(tgt) and not args.overwrite:
            raise SystemExit("refused: %s exists (pass --overwrite)" % tgt)
        if e["decision"]["action"] == "trim":
            data, sr = sf.read(e["source"], dtype="int16", always_2d=True)
            if sr != e["samplerate"]:
                raise SystemExit("refused: samplerate changed reading %s" % e["source"])
            cut_samples = int(round(e["decision"]["cut_s"] * sr))
            if not (0 < cut_samples < len(data)):
                raise SystemExit("refused: cut %d samples outside %s (%d frames)"
                                 % (cut_samples, e["source"], len(data)))
            tmp = tgt + ".tmp"
            sf.write(tmp, data[:cut_samples], sr, format="WAV", subtype="PCM_16")
            os.replace(tmp, tgt)
            oinfo = sf.info(tgt)
            if int(oinfo.frames) != cut_samples:
                raise SystemExit("refused: written %s has %d frames, expected %d"
                                 % (tgt, oinfo.frames, cut_samples))
            e["target_frames"] = int(oinfo.frames)
        else:
            tmp = tgt + ".tmp"
            shutil.copyfile(e["source"], tmp)
            os.replace(tmp, tgt)
            e["target_frames"] = e["frames"]
            if sha256_file(tgt) != e["source_sha256"]:
                raise SystemExit("refused: verbatim copy hash mismatch for %s" % e["source"])
        e["target_sha256"] = sha256_file(tgt)
        e["target_s"] = e["target_frames"] / e["samplerate"]
        end = e["decision"]["speech_end_s"]
        e["trail_after_s"] = round(e["target_s"] - end, 9) if end is not None else None
        e["encoded_before_s"] = min(e["total_s"], args.voice_sec)
        e["encoded_after_s"] = min(e["target_s"], args.voice_sec)

    # Output rows + subset, and per-row receipt.
    def transform(r, prompt, policy):
        out = dict(r)
        if prompt is not None:
            out["prompt_audio"] = uniq[os.path.realpath(prompt)]["target_audio"]
        return out

    out_rows, subset_rows, per_row = [], [], []
    trails_b_all, trails_a_all, trails_b_94, trails_a_94 = [], [], [], []
    enc_saving_rows = enc_saving_94 = 0
    policy_counts = defaultdict(int)
    for i, (r, (prompt, policy, mate_fn)) in enumerate(zip(rows, eff)):
        policy_counts[policy] += 1
        out = transform(r, prompt, policy)
        out_rows.append(out)
        in94 = str(r["filename"]) in chosen94
        if in94:
            subset_rows.append(out)
        if prompt is None:
            per_row.append({"row": i, "filename": str(r["filename"]),
                            "language": r["language"], "policy_before": policy,
                            "in_preserve94": in94, "effective_prompt_source": None})
            continue
        e = uniq[os.path.realpath(prompt)]
        dec = e["decision"]
        saving_enc = round(e["encoded_before_s"] - e["encoded_after_s"], 6)
        if saving_enc > 0:
            enc_saving_rows += 1
            if in94:
                enc_saving_94 += 1
        trails_b_all.append(dec["trail_s"])
        trails_a_all.append(e["trail_after_s"])
        if in94:
            trails_b_94.append(dec["trail_s"])
            trails_a_94.append(e["trail_after_s"])
        per_row.append({
            "row": i, "filename": str(r["filename"]), "language": r["language"],
            "policy_before": policy, "mate_filename": mate_fn,
            "in_preserve94": in94,
            "effective_prompt_source": e["source"],
            "effective_prompt_sha256": e["source_sha256"],
            "precedent_default_action": e["precedent_default_action"],
            "prompt_index": e["index"],
            "source_seconds_exact": round(e["total_s"], 6),
            "speech_end_est_s": dec["speech_end_s"],
            "trail_before_s": dec["trail_s"],
            "action": dec["action"],
            "cut_s": dec["cut_s"],
            "target_prompt": e["target_audio"],
            "target_prompt_sha256": e["target_sha256"],
            "target_seconds_exact": round(e["target_s"], 6),
            "trail_after_s": e["trail_after_s"],
            "encoded_before_s_voice5": round(e["encoded_before_s"], 6),
            "encoded_after_s_voice5": round(e["encoded_after_s"], 6),
            "encoded_saving_s": saving_enc,
        })

    os.makedirs(os.path.dirname(output_manifest), exist_ok=True)

    def write_manifest(path, data_rows):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for out in data_rows:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        return sha256_file(path)

    out_sha = write_manifest(output_manifest, out_rows)
    subset_sha = write_manifest(subset_manifest, subset_rows) if subset_manifest else None

    # Verification (fail closed): IDs/order/IPA/target fields unchanged, prompt
    # files exist for every row with an effective prompt.
    with open(output_manifest, encoding="utf-8") as f:
        check_rows = [json.loads(line) for line in f if line.strip()]
    assert len(check_rows) == len(rows), "row count changed"
    for a, b in zip(rows, check_rows):
        for field in ("filename", "ipa", "language", "speaker", "audio", "duration",
                      "self_prompt", "split"):
            assert a.get(field) == b.get(field), (field, a.get("filename"))
    n_prompt_ok = 0
    for pr, b in zip(per_row, check_rows):
        if pr.get("effective_prompt_source") is not None:
            assert os.path.exists(b["prompt_audio"]), b["filename"]
            assert sha256_file(b["prompt_audio"]) == pr["target_prompt_sha256"]
            n_prompt_ok += 1

    n_trim_u = sum(1 for e in uniq.values() if e["decision"]["action"] == "trim")
    n_verb_u = sum(1 for e in uniq.values() if e["decision"]["action"] == "verbatim")
    n_ns_u = sum(1 for e in uniq.values() if e["decision"]["action"] == "verbatim_no_speech")
    trimmed_rows = sum(1 for p in per_row if p.get("action") == "trim")
    trimmed_rows_94 = sum(1 for p in per_row if p.get("action") == "trim" and p.get("in_preserve94"))
    precedent_diff_rows = sum(1 for p in per_row
                              if p.get("action") == "trim"
                              and p.get("precedent_default_action") != "trim")

    receipt = {
        "source_manifest": input_manifest,
        "source_manifest_sha256": sha256_file(input_manifest),
        "output_manifest": output_manifest,
        "output_manifest_sha256": out_sha,
        "subset_manifest": subset_manifest,
        "subset_manifest_sha256": subset_sha,
        "subset_definition": "preserve-chosen rows: choose_rows(per-language 12, "
                             "duration 1.5-14 s, all languages), in original panel order",
        "rows": len(rows),
        "subset_rows": len(subset_rows),
        "languages": dict(sorted(defaultdict(int, {lg: sum(1 for r in rows if r["language"] == lg)
                                                     for lg in {r["language"] for r in rows}}).items())),
        "policy_counts_before": dict(sorted(policy_counts.items())),
        "effective_prompt_rows": sum(1 for p in per_row if p.get("effective_prompt_source")),
        "no_effective_prompt_rows": sum(1 for p in per_row if not p.get("effective_prompt_source")),
        "unique_effective_prompt_sources": len(uniq),
        "unique_trimmed_files": n_trim_u,
        "unique_verbatim_files": n_verb_u,
        "unique_no_speech_files": n_ns_u,
        "trimmed_rows_all202": trimmed_rows,
        "trimmed_rows_preserve94": trimmed_rows_94,
        "rows_trimmed_here_but_verbatim_under_precedent_default_min_saving_0.10": precedent_diff_rows,
        "rows_with_encoded_saving_at_voice_sec_5_all202": enc_saving_rows,
        "rows_with_encoded_saving_at_voice_sec_5_preserve94": enc_saving_94,
        "rule": {
            "estimator": "stit.audio.analyze (speech_end_est), as in build_trim_manifests.py; "
                         "NOT stit.speech_bounds",
            "frame_s": 0.02,
            "floor_db_rel_loudest_frame": 35.0,
            "pad_s": args.pad_s,
            "min_saving_s": args.min_saving_s,
            "decision": "trim iff (exact_total_s - speech_end_est_s) - pad_s > min_saving_s "
                        "(strict, build_trim_manifests.decide); cut at speech_end_est_s + pad_s",
            "precedent_note": "training-trim precedent uses min_saving_s=0.10 (trail>0.25s); "
                              "here 0.0 implements the Neon Stage-1 <=0.15s-trail spec at the "
                              "same cut point",
            "voice_sec_s": args.voice_sec,
            "voice_sec_note": "voice_latents encodes only the first voice_sec seconds of the "
                              "prompt file; encoded_* fields report that effective window",
        },
        "trail_all202": trail_block(trails_b_all, trails_a_all),
        "trail_preserve94": trail_block(trails_b_94, trails_a_94),
        "verification": {
            "row_count_unchanged": len(check_rows) == len(rows),
            "ids_order_ipa_target_fields_unchanged": True,
            "prompt_files_exist_and_hash_match": n_prompt_ok,
        },
        "built_by": "build_prompttrim_panel.py (this staging copy)",
        "builder_sha256": sha256_file(os.path.abspath(__file__)),
        "trim_builder": os.path.abspath(args.trim_builder),
        "trim_builder_sha256": sha256_file(os.path.abspath(args.trim_builder)),
        "stit_src": os.path.abspath(args.stit_src),
        "per_row": per_row,
    }
    os.makedirs(os.path.dirname(receipt_path), exist_ok=True)
    tmp_rec = receipt_path + ".tmp"
    with open(tmp_rec, "w", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp_rec, receipt_path)
    print(json.dumps({
        "output_manifest": output_manifest, "output_manifest_sha256": out_sha,
        "subset_manifest": subset_manifest, "subset_manifest_sha256": subset_sha,
        "rows": len(rows), "subset_rows": len(subset_rows),
        "unique_effective_prompt_sources": len(uniq),
        "unique_trimmed_files": n_trim_u, "unique_verbatim_files": n_verb_u,
        "unique_no_speech_files": n_ns_u,
        "trimmed_rows_all202": trimmed_rows, "trimmed_rows_preserve94": trimmed_rows_94,
        "trail_all202": receipt["trail_all202"], "trail_preserve94": receipt["trail_preserve94"],
        "rows_with_encoded_saving_at_voice_sec_5_preserve94": enc_saving_94,
        "receipt": receipt_path, "receipt_sha256": sha256_file(receipt_path),
    }, indent=1, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-manifest", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--subset-manifest", default=None)
    p.add_argument("--prompt-dir", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--trim-builder",
                   default="/home/gabriele/upb/experiments/r9/build_trim_manifests.py")
    p.add_argument("--stit-src", default="/home/gabriele/upb-runtime/stit/current/src")
    p.add_argument("--pad-s", type=float, default=0.15)
    p.add_argument("--min-saving-s", type=float, default=0.0,
                   help="0.0 = trim every trail > pad_s (Neon <=0.15s spec); "
                        "0.10 = training-trim precedent (trail > 0.25s)")
    p.add_argument("--voice-sec", type=float, default=5.0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
