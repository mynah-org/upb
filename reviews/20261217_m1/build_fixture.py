#!/usr/bin/env python3
"""Build the M1 human-labelling fixture (24 items) from EXISTING generations + constructed negatives.

Runs on a DGX worker via $STAGE/cpu.sh (soundfile needed for the synthetic splices).
Writes ONLY under ~/night5/m1/ (fixture_wav/ + work/). No generation, no GPU, no queue,
no deployed-tree modification. Provenance/selection is by machine metadata only
(frames/cap flag, boundary_gaps proxy trailing silence, preserve-recogniser PER);
no human label is fabricated here. The owner-facing labelling sheet is produced by
merge_fixture_labels.py after the proxy/forced provisional passes.

Selection strata (fixed in this script before any listening; seed 11 throughout):
  A b3_cap        6  B3@500 PV500 seed11 hit_max_frames records, sorted by PER asc,
                     positions [0,2,4,5,7,8] of 9 (PER spread).
  B b3_late_stop  4  B3 seed11 non-cap, proxy trailing >= 3.0 s AND PER <= 0.20
                     (recognisable content, long silent tail by proxy). Assert ==4.
  C b3_normal     6  B3 seed11 non-cap, proxy trailing <= 1.0 s, PER <= 0.25,
                     duration_ratio in [0.75,1.25]; sorted by total duration ->
                     systematic indices round(i*(n-1)/5), i=0..5 (duration stratification).
  D fr_gen        4  ANCHORXL2K FR500 seed11: 2 caps (PER-sorted positions [0,2] of 3),
                     1 late-stop (non-cap, trailing >= 2.0, PER <= 0.15, max trailing),
                     1 normal (non-cap, trailing <= 0.5, PER <= 0.15, median total duration).
  E synthetic     4  From real FR eval references (mls_frv flac + data_N words[]):
                     2 truncated (first 50% of samples; cut inside speech, >=3 words
                     fully before and >=3 words starting after the cut),
                     2 wrong-final (first 80% of A + last 20% of B, same speaker per
                     eval-manifest speaker field; splice points inside speech).
                     Splices/cuts written with soundfile, labelled synthetic everywhere.

Pool proxy trailing values come from boundary_gaps.py proxy runs recorded in
~/night5/m1/work/b3_s11_proxy.json / fr_s11_proxy.json (recomputed here if absent,
via subprocess with this interpreter -- run this script itself under cpu.sh).

Outputs:
  ~/night5/m1/fixture_wav/M1-NN.wav          copies (gens) / new wavs (synthetics)
  ~/night5/m1/work/fixture_key.json          coordinator key: item_id -> provenance,
                                             stratum, original paths, sha256, PER, frames
  ~/night5/m1/work/fixture_all_manifest.jsonl  all 24 for boundary_gaps proxy
  ~/night5/m1/work/fixture_gen_manifest.jsonl  20 gens for boundary_gaps forced
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
WORK = HOME / "night5/m1/work"
FIXWAV = HOME / "night5/m1/fixture_wav"
BG = WORK / "boundary_gaps.py"          # worker copy of experiments/prosody/boundary_gaps.py
STIT_SRC = str(HOME / "upb-runtime/stit/8b9631f/src")
DATA_N = HOME / "fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl"
B3_GEN = HOME / "upb-runtime/exp/nc1/B3DONOR25PV500-EMA/gen_pv"
B3_PRES = HOME / "upb-runtime/exp/nc1/B3DONOR25PV500-EMA/B3DONOR25PV500-EMA_preserve/recognition.json"
FR_GEN = HOME / "upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e"
FR_PRES = HOME / "upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/ANCHORXL2KFR500-EMA_preserve/recognition.json"
SHUFFLE_SEED = 20261217


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recog_map(path):
    return {(r["filename"], r["seed"]): r for r in load_json(path)["items"]}


def per_of(recog, fn, seed):
    g = recog.get((fn, seed))
    if not g:
        return None, None
    return round(g["edits"] / max(1, g["ref_len"]), 4), g["edits"]


def ensure_pool_proxy(gen_dir, manifest_name, proxy_name):
    """boundary_gaps proxy output for the seed-11 pool; recompute only if absent."""
    proxy_path = WORK / proxy_name
    if proxy_path.exists():
        return {r["filename"]: r for r in load_json(proxy_path)["items"]}
    man_path = WORK / manifest_name
    if not man_path.exists():
        rows = []
        for r in load_json(Path(gen_dir) / "results.json")["records"]:
            if r["seed"] != 11:
                continue
            rows.append({"filename": r["filename"], "language": r["language"],
                         "speaker": r.get("speaker"), "seed": 11, "ipa": r["ipa"],
                         "audio": str(Path(gen_dir) / r["wav_file"])})
        man_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                            encoding="utf-8")
    out = WORK / (proxy_name.replace(".json", "_new.json"))
    subprocess.run([sys.executable, str(BG), "generate", str(man_path), "--out", str(out),
                    "--mode", "proxy", "--stit-src", STIT_SRC], check=True)
    out.replace(proxy_path)
    return {r["filename"]: r for r in load_json(proxy_path)["items"]}


def trailing(proxy_rec):
    span = proxy_rec.get("speech_span_s")
    total = proxy_rec.get("total_s")
    if not span or total is None:
        return None
    return round(total - span[1], 4)


def extract_data_n_rows(wanted_paths):
    """Stream data_N once, keep rows whose path is in wanted_paths (exact match)."""
    wanted = {str(p) for p in wanted_paths}
    found = {}
    with open(DATA_N, encoding="utf-8") as fh:
        for line in fh:
            if '"path": "' not in line:
                continue
            path = line.split('"path": "', 1)[1].split('"', 1)[0]
            if path in wanted and path not in found:
                found[path] = json.loads(line)
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"data_N rows missing for {len(missing)} paths: {sorted(missing)[:5]}")
    return found


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    FIXWAV.mkdir(parents=True, exist_ok=True)
    b3_proxy = ensure_pool_proxy(B3_GEN, "b3_s11_manifest.jsonl", "b3_s11_proxy.json")
    fr_proxy = ensure_pool_proxy(FR_GEN, "fr_s11_manifest.jsonl", "fr_s11_proxy.json")
    b3_res = load_json(B3_GEN / "results.json")["records"]
    b3_man = {r["filename"]: r for r in load_jsonl(B3_GEN / "eval_manifest.jsonl")}
    b3_rec = recog_map(B3_PRES)
    fr_res = load_json(FR_GEN / "results.json")["records"]
    fr_man_rows = load_jsonl(FR_GEN / "eval_manifest.jsonl")
    fr_man = {r["filename"]: r for r in fr_man_rows}
    fr_rec = recog_map(FR_PRES)

    def b3_row(r):
        fn = r["filename"]
        per, edits = per_of(b3_rec, fn, 11)
        return {"r": r, "fn": fn, "per": per, "edits": edits,
                "trail": trailing(b3_proxy.get(fn, {})),
                "total": (b3_proxy.get(fn, {}) or {}).get("total_s"),
                "target_dur": b3_man.get(fn, {}).get("duration")}

    b3_s11 = [b3_row(r) for r in b3_res if r["seed"] == 11]

    # --- A: B3 caps -------------------------------------------------------
    caps = sorted([x for x in b3_s11 if x["r"]["hit_max_frames"]], key=lambda x: (x["per"], x["fn"]))
    assert len(caps) == 9, f"B3 seed11 caps {len(caps)} != 9"
    stratum_a = [caps[i] for i in (0, 2, 4, 5, 7, 8)]

    # --- B: B3 late-stop provisional --------------------------------------
    late_b = [x for x in b3_s11 if not x["r"]["hit_max_frames"]
              and x["trail"] is not None and x["trail"] >= 3.0
              and x["per"] is not None and x["per"] <= 0.20]
    late_b.sort(key=lambda x: x["fn"])
    assert len(late_b) == 4, f"B3 late-stop eligible {len(late_b)} != 4: {[x['fn'] for x in late_b]}"

    # --- C: B3 normals, duration-stratified --------------------------------
    normals = [x for x in b3_s11 if not x["r"]["hit_max_frames"]
               and x["trail"] is not None and x["trail"] <= 1.0
               and x["per"] is not None and x["per"] <= 0.25
               and 0.75 <= x["r"]["duration_ratio"] <= 1.25]
    normals.sort(key=lambda x: (x["total"], x["fn"]))
    n = len(normals)
    idx = sorted({round(i * (n - 1) / 5) for i in range(6)})
    assert len(idx) == 6, f"normal stratification collapsed: n={n} idx={idx}"
    stratum_c = [normals[i] for i in idx]

    # --- D: FR gens ---------------------------------------------------------
    def fr_row(r):
        fn = r["filename"]
        per, edits = per_of(fr_rec, fn, 11)
        return {"r": r, "fn": fn, "per": per, "edits": edits,
                "trail": trailing(fr_proxy.get(fn, {})),
                "total": (fr_proxy.get(fn, {}) or {}).get("total_s"),
                "target_dur": fr_man.get(fn, {}).get("duration")}

    fr_s11 = [fr_row(r) for r in fr_res if r["seed"] == 11]
    fr_caps = sorted([x for x in fr_s11 if x["r"]["hit_max_frames"]], key=lambda x: (x["per"], x["fn"]))
    assert len(fr_caps) == 3, f"FR caps {len(fr_caps)} != 3"
    fr_cap_pick = [fr_caps[0], fr_caps[2]]
    fr_late = [x for x in fr_s11 if not x["r"]["hit_max_frames"] and x["trail"] is not None
               and x["trail"] >= 2.0 and x["per"] is not None and x["per"] <= 0.15]
    fr_late.sort(key=lambda x: (-x["trail"], x["fn"]))
    assert fr_late, "no FR late-stop eligible"
    fr_norm = [x for x in fr_s11 if not x["r"]["hit_max_frames"] and x["trail"] is not None
               and x["trail"] <= 0.5 and x["per"] is not None and x["per"] <= 0.15]
    fr_norm.sort(key=lambda x: (x["total"], x["fn"]))
    assert fr_norm, "no FR normal eligible"
    fr_norm_pick = fr_norm[len(fr_norm) // 2]
    stratum_d = [(x, "fr_cap") for x in fr_cap_pick] + [(fr_late[0], "fr_late_stop"), (fr_norm_pick, "fr_normal")]

    # --- E: synthetics from FR real references ------------------------------
    import soundfile as sf
    dn = extract_data_n_rows([r["audio"] for r in fr_man_rows])

    def words_of(mrow):
        return dn[mrow["audio"]]["words"]

    def speech_bounds_words(mrow):
        w = words_of(mrow)
        return w[0]["start"], w[-1]["end"]

    def eligible_ref(mrow):
        w = words_of(mrow)
        dur = dn[mrow["audio"]]["duration"]
        return dur >= 6.0 and len(w) >= 10

    # truncated: cut at 50% of samples inside speech
    trunc_elig = []
    for mrow in fr_man_rows:
        if not eligible_ref(mrow):
            continue
        dur = dn[mrow["audio"]]["duration"]
        t50 = 0.5 * dur
        w = words_of(mrow)
        before = sum(1 for x in w if x["end"] <= t50)
        after = sum(1 for x in w if x["start"] >= t50)
        fs, le = speech_bounds_words(mrow)
        if before >= 3 and after >= 3 and fs + 0.5 < t50 < le - 1.0:
            trunc_elig.append((dur, mrow["filename"], mrow))
    trunc_elig.sort(key=lambda x: (x[0], x[1]))
    assert len(trunc_elig) >= 3, f"truncated eligible {len(trunc_elig)}"
    trunc_pick = [trunc_elig[len(trunc_elig) // 3][2], trunc_elig[(2 * len(trunc_elig)) // 3][2]]

    # wrong-final: same-speaker pairs
    by_speaker = {}
    for mrow in fr_man_rows:
        if eligible_ref(mrow):
            by_speaker.setdefault(str(mrow.get("speaker")), []).append(mrow)
    pair_pick = []
    used = set()
    for spk in sorted(by_speaker):
        items = sorted(by_speaker[spk], key=lambda r: r["filename"])
        done = False
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                a, b = items[i], items[j]
                if a["filename"] in used or b["filename"] in used:
                    continue
                # splice points inside speech, >=70% of words before each point
                wa, wb = words_of(a), words_of(b)
                ta = 0.8 * dn[a["audio"]]["duration"]
                tb = 0.8 * dn[b["audio"]]["duration"]
                fa, la = speech_bounds_words(a)
                fb, lb = speech_bounds_words(b)
                if not (fa < ta < la and fb < tb < lb):
                    continue
                if sum(1 for x in wa if x["end"] <= ta) < 0.7 * len(wa):
                    continue
                if sum(1 for x in wb if x["end"] <= tb) < 0.7 * len(wb):
                    continue
                pair_pick.append((a, b))
                used.add(a["filename"]); used.add(b["filename"])
                done = True
                break
            if done:
                break
        if len(pair_pick) == 2:
            break
    assert len(pair_pick) == 2, f"wrong-final pairs found {len(pair_pick)}"

    # --- assemble 24, shuffle, assign IDs ------------------------------------
    items = []  # dicts with provenance; id assigned after shuffle
    for x in stratum_a:
        items.append({"stratum": "b3_cap", "gen": "B3DONOR25PV500", "pool_row": x})
    for x in late_b:
        items.append({"stratum": "b3_late_stop_provisional", "gen": "B3DONOR25PV500", "pool_row": x})
    for x in stratum_c:
        items.append({"stratum": "b3_normal_provisional", "gen": "B3DONOR25PV500", "pool_row": x})
    for x, sub in stratum_d:
        items.append({"stratum": sub, "gen": "ANCHORXL2KFR500", "pool_row": x})
    for k, mrow in enumerate(trunc_pick):
        items.append({"stratum": "synthetic_truncated_50",
                      "synthetic": {"kind": "truncated", "source": mrow,
                                    "part": "first_50pct_samples"}})
    for k, (a, b) in enumerate(pair_pick):
        items.append({"stratum": "synthetic_wrong_final",
                      "synthetic": {"kind": "wrong_final", "source_a": a, "source_b": b,
                                    "part_a": "first_80pct", "part_b": "last_20pct",
                                    "same_speaker": str(a.get("speaker"))}})
    assert len(items) == 24, len(items)
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(items)

    # --- materialise wavs ------------------------------------------------------
    gen_dir_of = {"B3DONOR25PV500": B3_GEN, "ANCHORXL2KFR500": FR_GEN}
    key = []
    all_manifest, gen_manifest = [], []
    for ii, it in enumerate(items, 1):
        iid = f"M1-{ii:02d}"
        dst = FIXWAV / f"{iid}.wav"
        rec = {"item_id": iid, "stratum_provisional": it["stratum"]}
        if "pool_row" in it:
            x = it["pool_row"]; r = x["r"]
            src = Path(gen_dir_of[it["gen"]]) / r["wav_file"]
            shutil.copyfile(src, dst)
            rec.update({
                "source_kind": "generation_existing",
                "gen_arm": it["gen"], "filename": x["fn"], "language": r["language"],
                "speaker": r.get("speaker"), "seed": 11, "requested_ipa": r["ipa"],
                "original_wav": str(src), "frames": r["frames"],
                "cap_flag_hit_max_frames": bool(r["hit_max_frames"]),
                "duration_ratio": r["duration_ratio"],
                "target_duration_s_manifest": x["target_dur"],
                "PROVISIONAL_recogniser_PER": x["per"],
                "PROVISIONAL_recogniser_edits": x["edits"],
                "selection_proxy_trailing_s": x["trail"],
            })
            all_manifest.append({"filename": iid, "language": r["language"],
                                 "speaker": r.get("speaker"), "seed": 11, "ipa": r["ipa"],
                                 "audio": str(dst)})
            gen_manifest.append({"filename": iid, "language": r["language"],
                                 "speaker": r.get("speaker"), "seed": 11, "ipa": r["ipa"],
                                 "audio": str(dst)})
        else:
            s = it["synthetic"]
            if s["kind"] == "truncated":
                mrow = s["source"]
                x, sr = sf.read(mrow["audio"], dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                cut = int(0.5 * len(x))
                sf.write(str(dst), x[:cut], sr, subtype="PCM_16")
                rec.update({
                    "source_kind": "synthetic_from_real_reference",
                    "synthetic_kind": "truncated_first_50pct_samples",
                    "filename": mrow["filename"], "language": mrow["language"],
                    "speaker": mrow.get("speaker"), "seed": None,
                    "requested_ipa": mrow["ipa"],
                    "original_wav": mrow["audio"],
                    "cut_at_s": round(cut / sr, 4), "source_duration_s": round(len(x) / sr, 4),
                })
                all_manifest.append({"filename": iid, "language": mrow["language"],
                                     "speaker": mrow.get("speaker"), "seed": None,
                                     "ipa": mrow["ipa"], "audio": str(dst)})
            else:
                a, b = s["source_a"], s["source_b"]
                xa, sra = sf.read(a["audio"], dtype="float32", always_2d=True)
                xb, srb = sf.read(b["audio"], dtype="float32", always_2d=True)
                assert sra == srb, (sra, srb)
                xa = xa.mean(axis=1); xb = xb.mean(axis=1)
                na = int(0.8 * len(xa)); nb = int(0.8 * len(xb))
                y = __import__("numpy").concatenate([xa[:na], xb[nb:]])
                sf.write(str(dst), y, sra, subtype="PCM_16")
                rec.update({
                    "source_kind": "synthetic_from_real_reference",
                    "synthetic_kind": "wrong_final_first80pct_A_plus_last20pct_B_same_speaker",
                    "filename": a["filename"], "language": a["language"],
                    "speaker": a.get("speaker"), "seed": None,
                    "requested_ipa": a["ipa"],
                    "original_wav": a["audio"],
                    "splice_partner_filename": b["filename"],
                    "splice_partner_wav": b["audio"],
                    "splice_at_s": round(na / sra, 4),
                    "partner_tail_start_s_in_B": round(nb / srb, 4),
                    "same_speaker": s["same_speaker"],
                })
                all_manifest.append({"filename": iid, "language": a["language"],
                                     "speaker": a.get("speaker"), "seed": None,
                                     "ipa": a["ipa"], "audio": str(dst)})
        info = sf.info(str(dst))
        rec["fixture_wav"] = str(dst)
        rec["fixture_wav_basename"] = dst.name
        rec["duration_s"] = round(info.frames / info.samplerate, 4)
        rec["sample_rate"] = info.samplerate
        rec["sha256"] = sha256_file(dst)
        if "frames" not in rec:
            rec["frames"] = None
            rec["cap_flag_hit_max_frames"] = False
            rec["PROVISIONAL_frames_synthesised_from_duration"] = round(info.frames / info.samplerate / 0.08)
        key.append(rec)

    (WORK / "fixture_key.json").write_text(json.dumps(
        {"shuffle_seed": SHUFFLE_SEED, "items": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / "fixture_all_manifest.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_manifest), encoding="utf-8")
    (WORK / "fixture_gen_manifest.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gen_manifest), encoding="utf-8")
    from collections import Counter
    print("strata:", dict(Counter(k["stratum_provisional"] for k in key)))
    for k in key:
        print(k["item_id"], k["stratum_provisional"], k["language"], k["duration_s"],
              k["filename"], "cap=", k["cap_flag_hit_max_frames"])


if __name__ == "__main__":
    main()
