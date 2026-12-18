#!/usr/bin/env python3
"""Read-only panel/selection/caps probe for multi-seed PV preparation.

Replicates eval_upb_native.choose_rows exactly (hashlib.sha256(filename)
ordering per language, duration window, first-N) -- no RNG anywhere in
selection. --seed in the evaluator is consumed only by generate()
(torch.manual_seed per row/condition/seed).

Run on dgx via $STAGE/cpu.sh. Writes only its JSON output argument.
Pure stdlib.
"""
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
PANEL = HOME / "fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl"
X = HOME / "upb-runtime/exp/nc1"
ARMS = {
    "S11": ("SEQSTEP3TRIM2-S11", "SEQSTEP3TRIM2-S11PV500-EMA"),
    "S23": ("SEQSTEP3TRIM2-S23", "SEQSTEP3TRIM2-S23PV500-EMA"),
}
CANDIDATE_VALID = {"cs", "en", "it", "sw", "xh"}  # to be CONFIRMED from recognition.json below


def choose_rows(rows, languages, per_language, min_s, max_s):
    """Verbatim replication of scripts/eval_upb_native.py:149-162 (pinned rev same logic)."""
    out = []
    by_lang = defaultdict(list)
    for r in rows:
        if languages and str(r["language"]) not in languages:
            continue
        d = r.get("duration")
        if d is not None and not (min_s <= float(d) <= max_s):
            continue
        by_lang[str(r["language"])].append(r)
    for lang in sorted(by_lang):
        ordered = sorted(by_lang[lang], key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        out.extend(ordered[:per_language] if per_language else ordered)
    return out


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def main():
    out_path = sys.argv[1]
    raw = [json.loads(x) for x in PANEL.read_text(encoding="utf-8").splitlines() if x.strip()]
    report = {"panel_path": str(PANEL), "panel_sha256": sha(PANEL), "panel_rows": len(raw),
              "panel_per_language": dict(sorted(Counter(r["language"] for r in raw).items())),
              "panel_filenames_unique": len({r["filename"] for r in raw}) == len(raw),
              "panel_keys_sample": sorted(raw[0].keys())}
    # duration eligibility per route
    for name, (mn, mx) in {"preserve_[1.5,14]": (1.5, 14.0), "gen_[0,30]": (0.0, 30.0)}.items():
        elig = [r for r in raw if r.get("duration") is None or mn <= float(r["duration"]) <= mx]
        report[f"eligible_{name}"] = {"n": len(elig),
                                      "per_language": dict(sorted(Counter(r["language"] for r in elig).items()))}
    report["rows_without_duration"] = sum(1 for r in raw if r.get("duration") is None)
    # preserve selection replication
    preserve_rows = choose_rows(raw, set(), 12, 1.5, 14.0)
    report["preserve_selection"] = {
        "n": len(preserve_rows),
        "per_language": dict(sorted(Counter(r["language"] for r in preserve_rows).items())),
        "filenames_sha256_of_sorted_list": hashlib.sha256(
            "\n".join(sorted(r["filename"] for r in preserve_rows)).encode()).hexdigest()}
    # gen-route selection on the full panel (all languages, no per-lang cap, 0-30s)
    gen_rows = choose_rows(raw, set(), 100000, 0.0, 30.0)
    report["gen_route_full_panel"] = {
        "n": len(gen_rows),
        "per_language": dict(sorted(Counter(r["language"] for r in gen_rows).items())),
        "extra_vs_preserve_n": len(set(r["filename"] for r in gen_rows) - set(r["filename"] for r in preserve_rows)),
        "missing_vs_preserve_n": len(set(r["filename"] for r in preserve_rows) - set(r["filename"] for r in gen_rows))}
    # what run.sh gen would do with default UPB_GENERATE_LANGUAGES unset (kab):
    report["gen_route_default_kab_n"] = len(choose_rows(raw, {"kab"}, 100000, 0.0, 30.0))
    # seed-independence of selection, demonstrated: choose_rows takes no seed at all.
    report["selection_uses_seed"] = False

    report["arms"] = {}
    for tag, (train_arm, pv_arm) in ARMS.items():
        a = {}
        gen_dir = X / pv_arm / "gen_pv"
        res = json.loads((gen_dir / "results.json").read_text(encoding="utf-8"))
        a["gen_results_keys"] = sorted(res.keys())
        a["effective_config"] = res.get("effective_config")
        a["checkpoint_contract"] = {k: (res.get("contract") or {}).get("checkpoint", {}).get(k)
                                    for k in ("path", "sha256", "step", "arm", "weights")}
        a["contract_rows"] = (res.get("contract") or {}).get("rows")
        a["n_records"] = len(res.get("records", []))
        a["records_per_seed"] = dict(sorted(Counter(r["seed"] for r in res["records"]).items(), key=lambda kv: str(kv[0])))
        a["records_per_condition"] = dict(sorted(Counter(r["condition"] for r in res["records"]).items()))
        a["gen_pv_wav_count"] = len(list((gen_dir / "wav").glob("*.wav")))
        eval_man = [json.loads(x) for x in (gen_dir / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        a["eval_manifest_n"] = len(eval_man)
        a["eval_manifest_per_language"] = dict(sorted(Counter(r["language"] for r in eval_man).items()))
        a["eval_manifest_equals_preserve_replication"] = (
            [r["filename"] for r in eval_man] == [r["filename"] for r in preserve_rows])
        a["eval_manifest_filename_set_equals_replication"] = (
            {r["filename"] for r in eval_man} == {r["filename"] for r in preserve_rows})
        # recognition artifacts
        pres = X / pv_arm / f"{pv_arm}_preserve"
        rec = json.loads((pres / "recognition.json").read_text(encoding="utf-8"))
        a["recognition_top_keys"] = sorted(rec.keys()) if isinstance(rec, dict) else type(rec).__name__
        bcl = rec.get("by_condition_language", {})
        a["by_condition_language"] = {k: v for k, v in sorted(bcl.items())}
        a["real_speech_floor"] = rec.get("real_speech_floor")
        inp = json.loads((pres / "recognition_input.json").read_text(encoding="utf-8"))
        irecs = inp.get("records", [])
        a["recognition_input_n"] = len(irecs)
        a["recognition_input_record_keys"] = sorted(irecs[0].keys()) if irecs else []
        # caps by (seed, language) from recognition_input records (hit_max_frames); field names probed defensively
        caps = defaultdict(lambda: [0, 0])
        for r in irecs:
            key = (r.get("seed"), r.get("language"), r.get("condition"))
            caps[key][1] += 1
            caps[key][0] += bool(r.get("hit_max_frames"))
        a["caps_by_seed_lang_cond"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(caps.items(), key=lambda kv: str(kv[0]))}
        recs = res["records"]
        caps2 = defaultdict(lambda: [0, 0])
        for r in recs:
            key = (r.get("seed"), r.get("language"), r.get("condition"))
            caps2[key][1] += 1
            caps2[key][0] += bool(r.get("hit_max_frames"))
        a["gen_caps_by_seed_lang_cond"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(caps2.items(), key=lambda kv: str(kv[0]))}
        report["arms"][tag] = a
    Path(out_path).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"panel_rows": report["panel_rows"], "preserve_n": report["preserve_selection"]["n"],
                      "eval_manifest_equals_replication": {t: report["arms"][t]["eval_manifest_equals_preserve_replication"] for t in ARMS},
                      "valid_candidate_check": report["arms"]["S11"]["by_condition_language"]}, indent=1))


if __name__ == "__main__":
    main()
