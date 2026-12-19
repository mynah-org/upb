#!/usr/bin/env python3
"""Merge fixture key + boundary_gaps proxy/forced provisional passes into CSVs.

Pure stdlib. Usage (worker, via cpu.sh, or anywhere with the JSONs):
  merge_fixture_labels.py --key fixture_key.json --proxy fixture_proxy.json \
      --forced fixture_forced.json --outdir OUTDIR

Outputs:
  fixture_manifest.csv   coordinator key: provenance, stratum (PROVISIONAL selection),
                         original + fixture wav paths, sha256, frames/cap, PER, and
                         PROVISIONAL machine columns (speech_bounds span from proxy,
                         forced last-word end + coverage where measured).
  labelling_sheet.csv    owner-facing: item_id, wav file, duration, language, requested
                         IPA, the same PROVISIONAL machine columns (prefixed, for later
                         comparison -- mark by ear first, see README), and BLANK human
                         columns: human_speech_end_s, human_class, human_pause_positions_s,
                         human_notes. No stratum/synthetic information in this file.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", required=True)
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--forced", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    key = load(a.key)["items"]
    proxy = {r["filename"]: r for r in load(a.proxy)["items"]}
    forced = {r["filename"]: r for r in load(a.forced)["items"]}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    # shorten worker home for the public manifest (paths stay resolvable on the worker)
    def short(p):
        return str(p).replace("/home/gabriele/", "~/", 1) if p else p

    mrows, srows = [], []
    for k in key:
        iid = k["item_id"]
        pr = proxy.get(iid, {})
        span = pr.get("speech_span_s") or [None, None]
        fo = forced.get(iid)  # synthetics were not force-aligned (requested IPA invalid there)
        fo_end = None
        fo_cov = None
        fo_status = "not_run_synthetic" if fo is None and k["source_kind"].startswith("synthetic") else None
        if fo is not None:
            fo_cov = fo.get("coverage")
            fo_status = fo.get("status") + (f":{fo.get('reason')}" if fo.get("reason") else "")
            ends = [w["end_s"] for w in fo.get("words", []) if w.get("end_s") is not None]
            fo_end = max(ends) if ends else None
        mrow = {
            "item_id": iid,
            "stratum_provisional_selection_only": k["stratum_provisional"],
            "source_kind": k["source_kind"],
            "synthetic_kind": k.get("synthetic_kind", ""),
            "language": k["language"], "speaker": k.get("speaker", ""),
            "seed": k.get("seed") if k.get("seed") is not None else "",
            "original_filename": k["filename"],
            "requested_ipa": k["requested_ipa"],
            "original_wav_worker_path": short(k["original_wav"]),
            "fixture_wav_worker_path": short(k["fixture_wav"]),
            "fixture_wav_sha256": k["sha256"],
            "duration_s": k["duration_s"],
            "sample_rate": k["sample_rate"],
            "frames": k["frames"] if k.get("frames") is not None else "",
            "cap_flag_hit_max_frames": k["cap_flag_hit_max_frames"],
            "target_duration_s_manifest": k.get("target_duration_s_manifest", ""),
            "duration_ratio": k.get("duration_ratio", ""),
            "PROVISIONAL_recogniser_PER": k.get("PROVISIONAL_recogniser_PER", ""),
            "PROVISIONAL_recogniser_edits": k.get("PROVISIONAL_recogniser_edits", ""),
            "PROVISIONAL_speech_bounds_start_s": span[0] if span[0] is not None else "",
            "PROVISIONAL_speech_bounds_end_s": span[1] if span[1] is not None else "",
            "PROVISIONAL_speech_bounds_trailing_s":
                round(k["duration_s"] - span[1], 4) if span[1] is not None else "",
            "PROVISIONAL_forced_status": fo_status or "",
            "PROVISIONAL_forced_coverage": fo_cov if fo_cov is not None else "",
            "PROVISIONAL_forced_last_word_end_s": fo_end if fo_end is not None else "",
            "splice_partner_filename": k.get("splice_partner_filename", ""),
            "splice_at_s": k.get("splice_at_s", ""),
            "cut_at_s": k.get("cut_at_s", ""),
        }
        mrows.append(mrow)
        srows.append({
            "item_id": iid,
            "wav_file": k["fixture_wav_basename"],
            "duration_s": k["duration_s"],
            "language": k["language"],
            "requested_ipa": k["requested_ipa"],
            "PROVISIONAL_speech_bounds_start_s": span[0] if span[0] is not None else "",
            "PROVISIONAL_speech_bounds_end_s": span[1] if span[1] is not None else "",
            "PROVISIONAL_frames": k["frames"] if k.get("frames") is not None else "",
            "PROVISIONAL_cap_flag_hit_max_frames": k["cap_flag_hit_max_frames"],
            "PROVISIONAL_forced_last_word_end_s": fo_end if fo_end is not None else "",
            "human_speech_end_s": "",
            "human_class": "",
            "human_pause_positions_s": "",
            "human_notes": "",
        })
    with open(out / "fixture_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
        w.writeheader(); w.writerows(mrows)
    with open(out / "labelling_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0].keys()))
        w.writeheader(); w.writerows(srows)
    print(f"wrote {out}/fixture_manifest.csv and labelling_sheet.csv ({len(mrows)} items)")


if __name__ == "__main__":
    main()
