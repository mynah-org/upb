"""U7 arm builder (CPU). From a frozen selection (u7_select.py, status PASS) writes, per arm, a NEW directory
run/u7_<arm>/ with
  train.jsonl  the arm's target rows (Kabyle rows as in kab1b; Arabic rows with text = IPA, Arabic-script text kept in
               'orth') + the kab1b corrected replay rows, unchanged; every target row gets prompt_audio = another selected
               row of the same speaker (upb_iface.data.assign_prompts, seed 20261201 = what train_r1.py would do), so
               STIT training-contract sees exactly what the trainer uses
  plan.json    copy of run/kab1b/plan.json (schema / status / eval roles / novel words / replay unchanged) with
               roles.train_target = the arm's rows, train_twin = [], train_donor = [], spec.name = u7_<arm>, and a 'u7' block
  build.json   counts, hours, speakers, tokens per phone and language, length quantiles
Refuses to write into an existing directory. usage: u7_build.py SELECTION.json OUT_ROOT SUMMARY.json"""
import collections
import copy
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u7_common as U  # noqa: E402

sys.path.insert(0, str(U.S / "fable-experiments"))
from upb_iface.data import assign_prompts  # noqa: E402

NAMES = {"a": "u7_a_kab40", "b": "u7_b_kabar40", "c": "u7_c_kab120", "d": "u7_d_kabar40_arq0"}
KEEP = ("filename", "audio", "ipa", "language", "speaker", "duration", "ipa_g2p", "spelling", "ipa_flags", "sample_rate", "source")


def q(xs, ps=(.1, .25, .5, .75, .9)):
    xs = sorted(xs)
    return {str(p): round(xs[min(len(xs) - 1, int(p * len(xs)))], 2) for p in ps}


def main():
    sel = json.load(open(sys.argv[1], encoding="utf-8"))
    root = Path(sys.argv[2])
    assert sel["status"] == "PASS" and sel.get("schema") == "u7-selection/2", "selection did not pass its matching check"
    kab, _ = U.kab_pool()
    ar, _ = U.ar_pool()
    by = {r["filename"]: r for r in kab + ar}
    plan0 = json.load(open(U.KAB_PLAN, encoding="utf-8"))
    replay_names = [it["filename"] for it in plan0["roles"]["train_replay"]]
    full = {json.loads(l)["filename"]: json.loads(l) for l in open(U.KAB_FULL, encoding="utf-8")}
    replay_rows = [full[n] for n in dict.fromkeys(replay_names)]
    assert all(r["language"] != "kab" for r in replay_rows)
    summary = {}
    for arm, a in sel["arms"].items():
        out = root / f"u7_{arm}"
        if out.exists():
            sys.exit(f"refusing to overwrite {out}")
        rows = []
        core = set(sel["core"]["filenames"])
        for fn in sel["core"]["filenames"] + a["half"]["filenames"]:
            r = by[fn]
            row = {k: r[k] for k in KEEP if k in r}
            if r["language"] == "ar":
                row["orth"] = r["text"]
                row["text"] = r["ipa"]
                row["vowels"] = r["vowels"]
            row["u7_part"] = "core" if fn in core else "half"
            rows.append(row)
        rows, dropped = assign_prompts(rows, rows, 20261201)
        assert not dropped, f"rows without a same-speaker prompt: {dropped[:5]}"
        for r in rows:
            r["prompt_relation"] = "independent_same_speaker"
            r["prompt_speaker"] = r["speaker"]
        out.mkdir(parents=True)
        with open(out / "train.jsonl", "w", encoding="utf-8") as f:
            for r in rows + replay_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out / "target_only.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        plan = copy.deepcopy(plan0)
        plan["spec"] = {**plan["spec"], "name": NAMES[arm]}
        plan["roles"]["train_target"] = [{"filename": r["filename"], "language": r["language"], "speaker": r["speaker"], "text": r["ipa"]}
                                         for r in sorted(rows, key=lambda r: r["filename"])]
        plan["roles"]["train_twin"] = []
        plan["roles"]["train_donor"] = []
        rr = [{**r, "_c": U.counts(r["ipa"])} for r in rows]
        sm = U.summarise(rr)
        sm["hours_by_language"] = {lg: round(sum(r["duration"] for r in rows if r["language"] == lg) / 3600, 3) for lg in ("kab", "ar")}
        sm["speakers_by_language"] = {lg: len({r["speaker"] for r in rows if r["language"] == lg}) for lg in ("kab", "ar")}
        sm["tokens_by_language"] = {lg: {f: sum(r["_c"][f] for r in rr if r["language"] == lg) for f in U.FEATS} for lg in ("kab", "ar")}
        sm["length_quantiles_s"] = q([r["duration"] for r in rows])
        sm["length_quantiles_by_language"] = {lg: q([r["duration"] for r in rows if r["language"] == lg]) for lg in ("kab", "ar") if any(r["language"] == lg for r in rows)}
        spk = collections.Counter()
        for r in rows:
            spk[r["speaker"]] += r["duration"]
        sm["speaker_seconds"] = {"min": round(min(spk.values())), "median": round(statistics.median(spk.values())), "max": round(max(spk.values()))}
        sm["half_tokens"] = {f: sum(r["_c"][f] for r in rr if r["u7_part"] == "half") for f in U.FEATS}
        sm["core_rows"] = sum(r["u7_part"] == "core" for r in rows)
        sm["replay_rows"] = len(replay_rows)
        sm["replay_sha256"] = hashlib.sha256("\n".join(replay_names).encode()).hexdigest()
        plan["u7"] = {"arm": arm, "selection": str(Path(sys.argv[1]).resolve()), "selection_sha256": hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
                      "segmentation": U.contract_header(U.EQUIV), **{k: v for k, v in sm.items() if k != "langs"}}
        plan["audit"] = {**plan["audit"], "u7_note": "train_target/train_twin replaced by the U7 arm rows; eval roles, novel words and replay are those of kab1b"}
        (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (out / "build.json").write_text(json.dumps(plan["u7"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        summary[arm] = plan["u7"]
        print(arm, sm["rows"], sm["hours"], sm["speakers"], sm["hours_by_language"], sm["speaker_seconds"], sm["length_quantiles_s"])
        print("   tokens", sm["tokens"])
    Path(sys.argv[3]).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
