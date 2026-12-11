#!/usr/bin/env python3
"""Check of ONE end-to-end generation of the pinned evaluator against the training record of its checkpoint
(2026-12-11: evaluation of revision-5 atomic checkpoints through an import root that holds the revision-5 `upbn`
package; the evaluator and the checkpoints are unchanged). Pure reading. Every check is listed with its values; any
failure -> status FAILED, exit 4.

Checked: the evaluator's own contract checks (all PASS, none NOT_RECORDED); the `upbn` sources it imported against the
hashes the TRAINING run recorded and against the files of the expected package; checkpoint identity (index file,
evaluator, file hash before and after the run: the checkpoint was not written); arm, vocabulary size, language schema
and feature version against the training configuration; backbone tensors identical to the checkpoint; the inference
configuration against a reference evaluation of the standard readout; the generated recordings (one per admissible
row, non-empty); and the vocabulary in use (an arm that added a segment realises it from its own row; an arm that
held a segment out leaves it on the unknown row). The vocabulary checks read the per-recording count of unknown
segments that the evaluator wrote; the stronger cross-arm form (the count of the held-out arm minus the count of the
seen arm equals the number of held-out tokens, row by row) is `cross_arm_unknown`, used on the pair of smokes and on
the full readouts.
usage: eval_contract_check.py GEN_RESULTS.json TRAIN_CONFIG.json CKPT_INDEX.json UPBN_DIR REFERENCE_GEN_RESULTS.json SHA_BEFORE SHA_AFTER OUT.json"""
import hashlib
import json
import os
import sys

IGNORED = {"checkpoint", "out", "cpe_root", "manifest", "per_language", "languages", "weights", "expect_arm", "expect_step"}
UPBN = ("upbn/encoder.py", "upbn/schema_v3.py", "upbn/phonetics_v2.py")
EVALUATOR_CHECKS = ("parent_identity", "training_source_identity", "encoder_identity", "prompt_contract", "backbone_identity", "generation_parity")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(gen, cfg, index, upbn_hashes, ref, sha_before, sha_after, wav_ok):
    """-> list of (name, ok, detail). `upbn_hashes`: {name: sha256} of the expected package; `wav_ok(record)` -> bool."""
    c, out = gen.get("contract") or {}, []
    add = lambda name, ok, detail: out.append((name, bool(ok), detail))                     # noqa: E731
    checks = c.get("checks") or {}
    add("evaluator_status", gen.get("status") == "COMPLETE", gen.get("status"))
    add("evaluator_checks_all_pass", all(checks.get(k) == "PASS" for k in EVALUATOR_CHECKS) and all(v == "PASS" for v in checks.values()), checks)
    src, rec = c.get("sources") or {}, cfg.get("sources") or {}
    add("sources_recorded_by_training", all(rec.get(n) for n in UPBN), {n: rec.get(n) for n in UPBN})
    add("imported_sources_equal_training_record", all(src.get(n) and src.get(n) == rec.get(n) for n in UPBN), {n: src.get(n) for n in UPBN})
    add("imported_sources_equal_expected_package", all(src.get(n) == upbn_hashes.get(n) for n in UPBN), upbn_hashes)
    ev = [src.get("eval_upb_native.py"), ((ref.get("contract") or {}).get("sources") or {}).get("eval_upb_native.py")]
    add("evaluator_file_equals_reference", ev[0] and ev[0] == ev[1], ev)
    ck = c.get("checkpoint") or {}
    ids = {"index": index.get("full_sha256"), "evaluator": ck.get("sha256"), "before": sha_before, "after": sha_after}
    add("checkpoint_identity_and_unchanged", len(set(ids.values())) == 1 and all(ids.values()), ids)
    add("checkpoint_step", ck.get("step") is not None and ck.get("step") == index.get("step") == gen.get("checkpoint_step"), [ck.get("step"), index.get("step")])
    add("weights_recorded", ck.get("weights") in ("raw", "ema"), ck.get("weights"))
    enc = c.get("encoder") or {}
    arm = (index.get("parent") or {}).get("arm")
    add("arm", arm and enc.get("arm") == ck.get("arm") == gen.get("arm") == arm, [enc.get("arm"), ck.get("arm"), arm])
    if arm == "atomic_fixed" or "atomic_vocab_size" in cfg:                                  # an atomic arm without the recorded size fails, it is not skipped
        add("vocabulary_size", cfg.get("atomic_vocab_size") is not None and enc.get("atomic_vocab") == cfg.get("atomic_vocab_size"), [enc.get("atomic_vocab"), cfg.get("atomic_vocab_size")])
    add("language_schema", list(enc.get("languages") or []) == list(cfg.get("languages") or [None]), [enc.get("languages"), cfg.get("languages")])
    add("feature_version", enc.get("feature_version") is not None and enc.get("feature_version") == cfg.get("feature_version"), [enc.get("feature_version"), cfg.get("feature_version")])
    bb = c.get("backbone") or {}
    add("backbone_equals_checkpoint", bb.get("differing_from_checkpoint") == 0 and (bb.get("tensors") or 0) > 0, bb)
    eff, reff = gen.get("effective_config") or {}, ref.get("effective_config") or {}
    diff = {k: [eff.get(k), reff.get(k)] for k in sorted(set(eff) | set(reff)) if k not in IGNORED and eff.get(k) != reff.get(k)}
    add("inference_configuration_equals_reference", bool(eff) and not diff, diff)
    recs = gen.get("records") or []
    rows = (c.get("rows") or {}).get("admissible")
    add("one_recording_per_admissible_row", rows and len(recs) == rows and len({(r["filename"], r["seed"], r["condition"]) for r in recs}) == rows, [len(recs), rows])
    bad = [r["filename"] for r in recs if not (r.get("frames", 0) > 0 and wav_ok(r))]
    add("recordings_exist_and_non_empty", recs and not bad, bad[:5])
    added, held = set(cfg.get("atomic_segments_added") or []), list(cfg.get("excluded_segments") or [])
    if arm == "atomic_fixed":
        ipa = lambda r: str(r["ipa"])                                                        # noqa: E731
        for seg in held:
            hit = [r for r in recs if seg in ipa(r)]
            add(f"held_out_{seg}_not_in_vocabulary", seg not in added, sorted(added))
            add(f"held_out_{seg}_on_unknown_row", hit and all(r.get("unknown_atomic_segments", 0) >= ipa(r).count(seg) for r in hit), len(hit))
        seen = [r for r in recs if any(s in ipa(r) for s in added) and not any(s in ipa(r) for s in held)]
        add("added_segments_use_their_own_rows", seen and all(r.get("unknown_atomic_segments") == 0 for r in seen),      # ALL rows of the fixed smoke slice: one broken row fails
            {"records_with_an_added_segment": len(seen), "of_them_without_unknown": sum(r.get("unknown_atomic_segments") == 0 for r in seen),
             "unknown_segments_total": sum(r.get("unknown_atomic_segments", 0) for r in recs)})
    return out


def cross_arm_unknown(seen_gen, held_gen, segment):
    """Row by row on the common recordings: unknown(held-out arm) - unknown(seen arm) == occurrences of the segment.
    -> (ok, rows compared, rows holding the segment, mismatching filenames)."""
    a = {(r["filename"], r["seed"], r["condition"]): r for r in seen_gen.get("records") or []}
    n = hit = 0; bad = []
    for r in held_gen.get("records") or []:
        k = (r["filename"], r["seed"], r["condition"])
        if k not in a:
            continue
        n += 1; c = str(r["ipa"]).count(segment); hit += c > 0
        if r.get("unknown_atomic_segments") is None or a[k].get("unknown_atomic_segments") is None or r["unknown_atomic_segments"] - a[k]["unknown_atomic_segments"] != c:
            bad.append(r["filename"])
    return (n > 0 and hit > 0 and not bad), n, hit, bad


def main(argv):
    if argv and argv[0] == "cross":                 # cross SEEN_GEN.json HELD_GEN.json SEGMENT OUT.json
        ok, n, hit, bad = cross_arm_unknown(json.load(open(argv[1], encoding="utf-8")), json.load(open(argv[2], encoding="utf-8")), argv[3])
        body = {"schema": "upb-eval-contract-cross/1", "status": "COMPLETE" if ok else "FAILED", "segment": argv[3], "rows_compared": n, "rows_holding_segment": hit, "mismatching": bad[:20],
                "seen": argv[1], "held_out": argv[2]}
        with open(argv[4] + ".tmp", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(argv[4] + ".tmp", argv[4]); print(json.dumps(body, ensure_ascii=False))
        return 0 if ok else 4
    gen_p, cfg_p, idx_p, upbn_dir, ref_p, before, after, out_p = argv[:8]
    gen, cfg, index, ref = (json.load(open(p, encoding="utf-8")) for p in (gen_p, cfg_p, idx_p, ref_p))
    base = os.path.dirname(gen_p)
    hashes = {n: sha(os.path.join(upbn_dir, os.path.basename(n))) for n in UPBN}
    res = check(gen, cfg, index, hashes, ref, before, after,
                lambda r: os.path.isfile(os.path.join(base, r["wav_file"])) and os.path.getsize(os.path.join(base, r["wav_file"])) > 1000)
    ok = all(o for _, o, _ in res)
    body = {"schema": "upb-eval-contract-check/1", "status": "COMPLETE" if ok else "FAILED", "generation": gen_p, "training_config": cfg_p,
            "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in res]}
    tmp = out_p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out_p)
    for n, o, d in res:
        print("PASS" if o else "FAIL", n, json.dumps(d, ensure_ascii=False)[:300])
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
