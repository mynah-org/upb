#!/usr/bin/env python3
"""Build the Rule-0 deterministic 100-utterance in-pool DE sample (CPU, dgx).

Source: DE slice of ~/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl
(sha ebbbd45f...). Selection rule (no RNG, no seed beyond the hash):

  eligible(row)  <=>  all of:
    - language == "de"; filename/audio/ipa/speaker present and non-empty
    - duration present and 0 <= duration <= 30   (run_generate.sh passes
      --min-seconds 0 --max-seconds 30; the evaluator drops rows outside)
    - audio file exists on the worker
    - filename not seen earlier in the DE slice (first occurrence in file
      order kept; duplicates counted in the receipt)
    - at least one speaker mate inside the FULL DE slice: same speaker,
      different audio (realpath), different ipa (strip), mate audio exists.
      (The evaluator's assign_prompts rule with pool = the passed manifest;
      replay DE rows carry no prompt_audio, so the builder resolves the
      mate from the 724-row slice pool exactly as eval_manifest.jsonl was
      built for the DE500 panel: another utterance of the same reader.)
  order eligible rows by sha256(filename UTF-8) hex ascending (the same key
  the trainer's order_key and the evaluator's choose_rows use), tie-break
  filename; take the first 100.

Each output row is the replay row verbatim plus one added field:
prompt_audio = the deterministic mate's audio (mates sorted by filename,
index = int(sha256(filename),16) % len(mates) -- the evaluator's own rule).
Refuses to overwrite either output. Writes:
  OUT.jsonl   the 100-row generation panel manifest
  OUT.receipt.json  rule, counts excluded per reason, hashes, sample stats
Usage: build_rule0_sample.py OUT.jsonl   (run via $UPB_STAGE/cpu.sh on dgx)
"""
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict

REPLAY = "/home/gabriele/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"
N = 100


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out_path = argv[1]
    receipt_path = out_path + ".receipt.json"
    for p in (out_path, receipt_path):
        if os.path.exists(p):
            print(f"refusing to overwrite {p}", file=sys.stderr)
            return 6
    with open(REPLAY, encoding="utf-8") as f:
        replay = [json.loads(x) for x in f if x.strip()]
    de = [r for r in replay if str(r.get("language")) == "de"]

    # mate pool: full DE slice, existing audio only
    by_spk = defaultdict(list)
    for r in de:
        if r.get("audio") and os.path.isfile(str(r["audio"])):
            by_spk[str(r.get("speaker"))].append(r)

    excluded = defaultdict(int)
    seen_fn = set()
    first_by_fn = {}
    dup_identical = dup_differing = 0
    eligible = []
    for r in de:  # file order: first occurrence of a filename wins
        fn = str(r.get("filename") or "")
        if not fn or not str(r.get("audio") or "") or not str(r.get("ipa") or "").strip() \
                or not str(r.get("speaker") or ""):
            excluded["missing_required_field"] += 1
            continue
        if fn in seen_fn:
            excluded["duplicate_filename"] += 1
            if r == first_by_fn[fn]:
                dup_identical += 1
            else:
                dup_differing += 1
            continue
        seen_fn.add(fn)
        first_by_fn[fn] = r
        d = r.get("duration")
        if not isinstance(d, (int, float)) or not (0 <= float(d) <= 30):
            excluded["duration_outside_0_30_or_missing"] += 1
            continue
        if not os.path.isfile(str(r["audio"])):
            excluded["audio_missing"] += 1
            continue
        mates = sorted(
            (m for m in by_spk[str(r["speaker"])]
             if os.path.realpath(str(m["audio"])) != os.path.realpath(str(r["audio"]))
             and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
            key=lambda m: str(m["filename"]))
        if not mates:
            excluded["no_speaker_mate_in_de_slice"] += 1
            continue
        digest = int(hashlib.sha256(fn.encode()).hexdigest(), 16)
        mate = mates[digest % len(mates)]
        row = dict(r)
        row["prompt_audio"] = str(mate["audio"])
        eligible.append(row)

    eligible.sort(key=lambda r: (hashlib.sha256(str(r["filename"]).encode()).hexdigest(),
                                 str(r["filename"])))
    sample = eligible[:N]
    if len(sample) < N:
        print(f"only {len(sample)} eligible rows, need {N}", file=sys.stderr)
        return 3
    with open(out_path, "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    durs = [float(r["duration"]) for r in sample]
    r1_path = "/home/gabriele/upb-runtime/exp/s1/de_dose/R1.jsonl"
    with open(r1_path, encoding="utf-8") as f:
        r1_fn = {str(json.loads(x)["filename"]) for x in f if x.strip()}
    receipt = {
        "schema": "upb-rule0-sample/1",
        "source_manifest": REPLAY,
        "source_sha256": sha256_file(REPLAY),
        "source_rows_total": len(replay),
        "source_rows_de": len(de),
        "selection_rule": "eligible DE rows sorted by sha256(filename) hex ascending "
                          "(tie-break filename), first 100; eligibility and mate rule in "
                          "build_rule0_sample.py docstring; no RNG",
        "eligible_rows": len(eligible),
        "excluded_by_reason": dict(sorted(excluded.items())),
        "sample_rows": len(sample),
        "sample_speakers": len({str(r["speaker"]) for r in sample}),
        "sample_duration_s": {"min": min(durs), "max": max(durs),
                              "mean": round(statistics.fmean(durs), 3),
                              "median": statistics.median(durs),
                              "total": round(sum(durs), 1)},
        "first_filename_by_hash": str(sample[0]["filename"]),
        "last_filename_by_hash": str(sample[-1]["filename"]),
        "output_manifest": out_path,
        "output_sha256": sha256_file(out_path),
        "added_field": "prompt_audio only (deterministic speaker mate from the full DE slice)",
        "duplicate_filename_rows_identical_to_first": dup_identical,
        "duplicate_filename_rows_differing_from_first": dup_differing,
        "parent_donor_R1_overlap": {
            "R1_rows": len(r1_fn),
            "eligible_in_R1": sum(1 for r in eligible if str(r["filename"]) in r1_fn),
            "sample_in_R1_parent_trained": sum(1 for r in sample if str(r["filename"]) in r1_fn),
            "sample_not_in_R1": sum(1 for r in sample if str(r["filename"]) not in r1_fn),
            "note": "DEACQ-S11 donor manifest was de_dose/R1.jsonl (240 rows, train config); "
                    "rows outside R1 are DE-slice rows the parent did not train on as donor",
        },
    }
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
