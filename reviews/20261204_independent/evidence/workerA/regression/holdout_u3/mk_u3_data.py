"""U3 (= Q5) realignment data (CPU, seconds). Mirrors data/kab_realign (KR2) exactly except the Kabyle rows:
  ho/  every Kabyle row whose IPA carries a segment containing "ðˤ" (ðˤ, ðˤː) removed; the remaining KR2 Kabyle rows
       are kept and refilled to the KR2 Kabyle row count (2,296) from the other adapter-fed rows (plan roles
       train_target + train_twin) without ðˤ, in the same hash order, with the same filters (no dev speaker, no KR4
       readout row, speaker has a mate for an independent prompt). Replay rows (2,300) and dev rows identical to KR2.
  ne/  (secondary control) the same with EVERY pharyngealised segment removed (any segment containing "ˤ"): the
       `pharyngealized` column then stays untrained, as in the released encoder.
Writes regression/holdout_u3/data/{ho,ne}/{train,dev}.jsonl + audit.json; refuses to overwrite.
usage: mk_u3_data.py [OUT_DIR]   (default regression/holdout_u3/data)"""
import json, hashlib, collections, os, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"
O = Path(sys.argv[1]) if len(sys.argv) > 1 else S / "regression/holdout_u3/data"
sys.path.insert(0, str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
from neon_cpe.phonetics import SegmenterConfig, segment_utterance, base_segment_key
if O.exists():
    raise SystemExit(f"{O} exists: refusing to overwrite")
cfg = SegmenterConfig()  # feature_version 1, stress attach = the realignment recipe
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
segs = lambda r: {base_segment_key(t.text) for t in segment_utterance(r["ipa"], cfg)}
KR = S / "data/kab_realign"
kr_tr, kr_dev = rd(KR / "train.jsonl"), rd(KR / "dev.jsonl")
kr_kab = [r for r in kr_tr if r["language"] == "kab"]
rep = [r for r in kr_tr if r["language"] != "kab"]
kr_files = {r["filename"] for r in kr_kab}
plan = json.load(open(S / "run/kab1b/plan.json"))
fed = {it["filename"] for k in ("train_target", "train_twin") for it in plan["roles"][k]}
ev_files = {it["filename"] for k in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][k]}
kt = {r["filename"]: r for r in rd(S / "run/kab1b/kab_train.jsonl")}
pool = sorted((kt[f] for f in fed if f in kt), key=lambda r: h(r["filename"]))
dev_spk = {(r["language"], r["speaker"]) for r in kr_dev}
spk_n = collections.Counter(r["speaker"] for r in pool)
ARMS = {"ho": lambda s: any("ðˤ" in x for x in s), "ne": lambda s: any("ˤ" in x for x in s)}
audit = {"kr2_kab_rows": len(kr_kab), "replay_rows": len(rep), "dev_rows": len(kr_dev), "arms": {}}
O.mkdir(parents=True)
for arm, bad in ARMS.items():
    keep = [r for r in kr_kab if not bad(segs(r))]
    fill = [r for r in pool if r["filename"] not in kr_files and not bad(segs(r)) and (r["language"], r["speaker"]) not in dev_spk
            and r["filename"] not in ev_files and (spk_n[r["speaker"]] >= 2 or r.get("prompt_audio"))]
    kab = keep + fill[: len(kr_kab) - len(keep)]
    assert len(kab) == len(kr_kab), (arm, len(kab), len(kr_kab), "not enough rows to match")
    assert not any(bad(segs(r)) for r in kab)
    tr = kab + rep
    assert not ({r["filename"] for r in tr} & {r["filename"] for r in kr_dev})
    assert not ({(r["language"], r["speaker"]) for r in tr} & dev_spk)
    assert not (ev_files & {r["filename"] for r in tr}), "readout rows leaked into train"
    assert not any(r.get("prompt_audio") == r["audio"] for r in tr)
    miss = sum(not os.path.isfile(p) for r in tr for p in (r["audio"], r.get("prompt_audio") or r["audio"]))
    d = O / arm
    d.mkdir()
    open(d / "train.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr))
    open(d / "dev.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kr_dev))
    rows_seg = collections.Counter(x for r in kab for x in {y for y in segs(r) if "ˤ" in y})
    audit["arms"][arm] = {"kab_rows": len(kab), "kept_from_kr2": len(keep), "removed_from_kr2": len(kr_kab) - len(keep),
                          "refilled": len(kab) - len(keep), "kab_speakers": len({r["speaker"] for r in kab}),
                          "rows_with_pharyngealised_segment": dict(rows_seg), "missing_audio": miss,
                          "kab_seconds": round(sum(float(r.get("duration") or 0) for r in kab), 1),
                          "kr2_kab_seconds": round(sum(float(r.get("duration") or 0) for r in kr_kab), 1)}
json.dump(audit, open(O / "audit.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(audit, ensure_ascii=False, indent=1))
