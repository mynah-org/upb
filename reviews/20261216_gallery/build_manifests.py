#!/usr/bin/env python3
"""Build Pack A / Pack B candidate-pool manifests + identity files (v2).

Worker-side builder (dgx paths are machine-local configuration, recorded
here as constants, not published host data). Pure JSON joins over existing
generation directories; copies no audio.

v2 changes (2026-12-16 owner finding, sw_36003676): the reference audio is
the pool **target segment** wav, never the full source recording of a
self-split pool row (the v1 gallery builder pointed MIT-row references at
the full recording while the used IPA is target-only — extra prompt
sentence in the reference). Orthographic text is recovered wherever the
source allows (data_N/recipe transcript indexes joined by source path;
target/prompt portions derived from split word counts and word timings),
fields distinguish reference transcript vs target text, and recognised
IPA/PER from existing preserve-score recognition.json files is merged
where present (calibration flag from the scorer's valid_languages).

Category rule (recorded per row): boundary-annotated rows with a typed
event -> prosody; else by used-IPA token count (<=3 isolated_word,
<=8 short_sentence, else natural_sentence).
"""
from __future__ import annotations

import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

COMPAT = Path("/home/gabriele/upb-runtime/audit/g11-mit-compat-20261215-r1")
MIT_GEN = Path("/home/gabriele/upb-runtime/exp/gallery/packA-mit-gen")
A0_MATCHED = Path("/home/gabriele/upb-runtime/exp/prosody/A0-ema-matched-20261214")
PV500 = Path("/home/gabriele/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/gen_pv")
FR500 = Path("/home/gabriele/upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e")
OUT = Path("/home/gabriele/upb-runtime/exp/gallery")
SEED = 20261216

HOME = "/home/gabriele"
POOL_INDEX_FILES = [
    f"{HOME}/fable-upb-staging/data/mls23clean/train.jsonl",
    f"{HOME}/fable-upb-staging/prosody/g1-a01-5229415/attached/a0/dev.jsonl",
    f"{HOME}/fable-upb-staging/data/r9pool7/train.jsonl",
]
TRANSCRIPT_GLOBS = [
    f"{HOME}/fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl",
    f"{HOME}/frankenstein-lab/phon/recipe_eu/data/*/*ipa*.jsonl",
    f"{HOME}/frankenstein-lab/phon/recipe_africa/data/*/*.jsonl",
    f"{HOME}/frankenstein-lab/phon/recipe_africa/data/*/*/*.jsonl",
    f"{HOME}/frankenstein-lab/phon/mls_frv/train.jsonl",
    f"{HOME}/frankenstein-lab/phon/mls_frv/valid.jsonl",
]


def rows(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def licence_for(*texts: str):
    # Corpus by path/name convention, per the release DATA_LICENCES.md row
    # check (2026-12-13): data/<lang>/ = FLEURS, *.cv/ + common_voice
    # filenames = Common Voice 17, mls_* audio trees = MLS.
    # mls23clean is the processed target/prompt tree for the whole pool,
    # not the MLS corpus: strip it before corpus matching.
    s = " ".join(texts).lower().replace("mls23clean", "poolwav")
    if "common_voice" in s or ".cv/" in s:
        return {"dataset": "Common Voice 17", "license": "CC0-1.0",
                "attribution": "Common Voice 17 (CC0) via the G1 pool"}
    if "mls" in s or "libri" in s:
        return {"dataset": "Multilingual LibriSpeech", "license": "CC-BY-4.0",
                "attribution": "Multilingual LibriSpeech (CC BY 4.0) via the G1 pool"}
    if "/data/cs/" in s or "/data/en/" in s or "/data/hi/" in s or "/data/it/" in s \
            or "/data/sw/" in s or "/data/xh/" in s or "/data/yo/" in s or "fleurs" in s:
        return {"dataset": "FLEURS", "license": "CC-BY-4.0",
                "attribution": "FLEURS (CC BY 4.0) via the G1 pool"}
    return {"dataset": "unknown", "license": "unknown",
            "attribution": "corpus not identifiable from provenance paths"}


def category(ipa: str, boundary_annotated: bool) -> str:
    n = len((ipa or "").split())
    if boundary_annotated and n > 3:
        return "prosody"
    if n <= 3:
        return "isolated_word"
    if n <= 8:
        return "short_sentence"
    return "natural_sentence"


def records_by_filename(gen_dir: Path):
    res = json.loads((gen_dir / "results.json").read_text(encoding="utf-8"))
    recs = {}
    for r in res.get("records", []):
        fn = r.get("filename") or r.get("id")
        if fn:
            recs[fn] = r
    return res, recs


def hit_cap_of(rec: dict) -> bool:
    if rec.get("hit_max_frames") or rec.get("hit_cap"):
        return True
    return int(rec.get("frames") or 0) >= 240


def wav_of(gen_dir: Path, rec: dict, filename: str) -> str:
    wf = rec.get("wav_file") or rec.get("wav") or rec.get("audio")
    if wf:
        p = Path(wf)
        return str(p if p.is_absolute() else gen_dir / p)
    return str(gen_dir / "wav" / f"upb_true_cfg2__{filename}__s11.wav")


# ------------------------------------------------------------ transcript joins
def build_pool_index() -> dict[str, dict]:
    idx: dict[str, dict] = {}
    for p in POOL_INDEX_FILES:
        if Path(p).is_file():
            for r in rows(Path(p)):
                idx.setdefault(r["filename"], r)
    return idx


def build_transcript_index(needed_paths: set[str]) -> dict[str, dict]:
    """Stream candidate transcript indexes, keep only needed source paths."""
    needed_stems = {Path(p).stem for p in needed_paths if p}
    out: dict[str, dict] = {}
    files: set[str] = set()
    for pat in TRANSCRIPT_GLOBS:
        files.update(glob.glob(pat))
    for f in sorted(files):
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    p = r.get("path") or r.get("audio") or ""
                    if p in needed_paths:
                        out[p] = r
                    elif p and Path(p).stem in needed_stems and "transcript_orig" in r:
                        out.setdefault(p, r)
        except Exception:
            continue
    return out


def transcript_for(transcripts: dict[str, dict], *paths: str) -> dict | None:
    for p in paths:
        if p and p in transcripts:
            return transcripts[p]
    stems = {Path(p).stem for p in paths if p}
    for p, r in transcripts.items():
        if Path(p).stem in stems:
            return r
    return None


def portions(pool_row: dict, tr: dict | None) -> tuple[str | None, str | None, str | None, str]:
    """(prompt_text, target_text, derivation_note) from transcript + split."""
    if not tr or not (tr.get("transcript_orig") or tr.get("transcript")):
        return None, None, None, "transcript_not_recovered"
    orig = (tr.get("transcript_orig") or tr.get("transcript") or "").split()
    split = pool_row.get("split") if isinstance(pool_row.get("split"), dict) else {}
    wp, wt = split.get("words_prompt"), split.get("words_target")
    words = tr.get("words") or []
    ts = split.get("target_start_s", split.get("prompt_s"))
    if words and len(words) == len(orig) and ts is not None:
        target = [orig[i] for i, w in enumerate(words) if float(w.get("start", 0)) >= float(ts) - 0.05]
        prompt = [orig[i] for i, w in enumerate(words) if float(w.get("start", 0)) < float(ts) - 0.05]
        if target:
            return " ".join(prompt) or None, " ".join(target), None, "word_timings_vs_split_target_start"
    if wp and wt and len(orig) == int(wp) + int(wt):
        return " ".join(orig[:int(wp)]) or None, " ".join(orig[int(wp):]), None, "split_word_counts"
    if wt and len(orig) >= int(wt):
        return (" ".join(orig[:-int(wt)]) or None), " ".join(orig[-int(wt):]), None, "last_words_target_tokens"
    return None, " ".join(orig), None, "full_transcript_no_split"


def recognised_map(recognition_json: Path) -> dict[str, dict]:
    """filename -> {recognised_ipa, recognised_per, calibrated} from a
    preserve-score recognition.json (calibration = scorer valid_languages)."""
    if not recognition_json.is_file():
        return {}
    d = json.loads(recognition_json.read_text(encoding="utf-8"))
    valid = d.get("valid_languages") or {}
    out = {}
    for it in d.get("items", []):
        fn = it.get("filename")
        if not fn:
            continue
        hyp = it.get("hyp")
        rec_ipa = "".join(hyp) if isinstance(hyp, list) else (str(hyp) if hyp else None)
        rl = it.get("ref_len") or 0
        per = (it.get("edits") / rl) if rl else None
        out[fn] = {"recognised_ipa": rec_ipa, "recognised_per": per,
                   "calibrated": bool(valid.get(it.get("language"))),
                   "source": f"preserve_score recognition.json ({d.get('recogniser')})"}
    return out


# ------------------------------------------------------------------- pack A
def build_pack_a(pool_idx, transcripts) -> tuple[list[dict], dict]:
    pool: list[dict] = []
    res, recs = records_by_filename(A0_MATCHED)
    for r in rows(A0_MATCHED / "eval_manifest.jsonl"):
        lang = r["language"]
        if lang not in ("cs", "en", "hi", "it"):
            continue
        rec = recs.get(r["filename"], {})
        events = [e for e in (r.get("boundary_events") or []) if e]
        prow = pool_idx.get(r["filename"], r)
        tr = transcript_for(transcripts, str((r.get("split") or {}).get("source_audio", "")), r["audio"])
        ptxt, ttxt, _, deriv = portions(prow, tr)
        pool.append({
            "id": f"A0-{r['filename']}", "language": lang,
            "category": category(r["ipa"], bool(events)),
            "held_out": True, "text": ttxt,
            "reference_transcript": ttxt, "target_text": ttxt,
            "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
            "ipa_route": "historical_espeak_route_retained_by_G1.1",
            "ipa_route_status": "NO_MIT_TABLE_HISTORICAL_ROUTE",
            "frontend_id": "G1.1-main historical route (frontend 2 / eSpeak-ng 1.51 lineage)",
            "seed": rec.get("seed", 11), "speaker": r.get("speaker"),
            "reference_wav": r["audio"], "generated_wav": wav_of(A0_MATCHED, rec, r["filename"]),
            "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
            "prompt_text": ptxt, "prompt_ipa": None,
            "hit_cap": hit_cap_of(rec),
            "reference_source": {**licence_for(r["audio"], str((r.get("split") or {}).get("source_audio", "")), r["filename"]),
                                 "source_path_note": "G1 pool row; see DATA_LICENCES.md in the release"},
            "selection_note": f"A0 EMA matched dev panel (seed 11, cfg 2); dev split held out; transcript {deriv}",
        })
    panel = {json.loads(x)["filename"]: json.loads(x)
             for x in (COMPAT / "panel-r3/PANEL.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    mit_records = rows(MIT_GEN / "records.jsonl") if (MIT_GEN / "records.jsonl").is_file() else []
    for rec in mit_records:
        assert rec["status"] == "PASS", rec
    compat_recs = [json.loads(x) for x in
                   (COMPAT / "inference-r2/records.jsonl").read_text(encoding="utf-8").splitlines()
                   if x.strip() and json.loads(x).get("model") == "A0" and json.loads(x).get("frontend") == "MIT"]

    def mit_row(fn, gen_wav, expected, used, route_status, hit_cap, note):
        prow = pool_idx.get(fn, {})
        ref_wav = prow.get("audio") or panel.get(fn, {}).get("source_path", "")
        prompt_wav = prow.get("prompt_audio") or panel.get(fn, {}).get("voice")
        tr = transcript_for(transcripts, str((prow.get("split") or {}).get("source_audio", "")), ref_wav)
        ptxt, ttxt, _, deriv = portions(prow, tr)
        pool.append({
            "id": f"A0MIT-{fn}", "language": fn.split("__")[0],
            "category": category(used, False), "held_out": None, "text": ttxt,
            "reference_transcript": ttxt, "target_text": ttxt,
            "expected_ipa": expected, "used_ipa": used,
            "ipa_route": "MIT_rule_table_G1.1", "ipa_route_status": route_status,
            "frontend_id": "G1.1-main MIT tables sw/xh/yo (hashes in frontend/PROVENANCE.md)",
            "seed": 11, "speaker": prow.get("speaker"),
            "reference_wav": ref_wav, "generated_wav": gen_wav,
            "prompt_wav": prompt_wav, "prompt_rights": "corpus_not_public",
            "prompt_text": ptxt, "prompt_ipa": None,
            "hit_cap": bool(hit_cap),
            "reference_source": {**licence_for(ref_wav, fn, str((prow.get("split") or {}).get("source_audio", "")),
                                               str(panel.get(fn, {}).get("source_path", ""))),
                                 "source_path_note": "G1 train-pool target segment via sidecar-v2 (NOT full source recording)"},
            "selection_note": f"MIT-route {note}; reference is pool target segment, transcript {deriv}",
        })

    for rec in compat_recs:
        fn = rec["filename"]
        prow = panel[fn]
        mit_row(fn, rec["out"], prow["historical_ipa"], prow["mit_ipa"],
                prow["route_status"], rec.get("hit_max_frames"),
                "pre-existing G1.1 MIT compat CPU render (inference-r2, seed 11 cfg2 temp0.3)")
    for rec in mit_records:
        mit_row(rec["filename"], rec["out"], rec["expected_ipa"], rec["used_ipa"],
                rec["route_status"], rec.get("hit_max_frames"),
                "gallery CPU MIT render (gen_mit_panel.py, seed 11 cfg2 temp0.3 strict IPA)")
    identity = {
        "name": "G1.1-main A0 (public release; v0.2.0-preview.2-rev3 weights unchanged)",
        "checkpoint_sha256": "e6732da1dcbc9cced79d04ceb319c8db5ef8d07efbf0a8e600fa7c520775d94d",
        "export_sha256": "213c5def51f039d5dd851452d88357b0d973238c7073f29099f84bce60f6ca0a",
        "checkpoint_file": "model.safetensors (release root)",
        "weights": "ema (export verified equal to EMA in RELEASE.json)",
        "step": 8000,
        "frontend_id": "G1.1-main: MIT sw/xh/yo + historical eSpeak routes cs/en/hi/it",
        "generation_config": {"cfg": 2.0, "temperature": 0.3, "seed": 11, "max_frames": 240,
                              "eos_threshold": -1.0,
                              "note": "matched panel for cs/en/hi/it; release CPU inference for sw/xh/yo MIT"},
        "licences": {"weights": "CC BY 4.0 (release DATA_LICENCES.md)",
                     "frontend_tables": "MIT (frontend/PROVENANCE.md)"},
        "routes": {"cs": "historical retained", "en": "historical retained",
                   "hi": "historical retained", "it": "historical retained",
                   "sw": "MIT sw.csv+rewrites", "xh": "MIT xh.csv", "yo": "MIT yo.csv+pre"},
    }
    return pool, identity


# ------------------------------------------------------------------- pack B
def build_pack_b(pool_idx, transcripts) -> tuple[list[dict], dict]:
    pool: list[dict] = []
    fr_res, fr_recs = records_by_filename(FR500)
    fr_recog = recognised_map(FR500.parent / "ANCHORXL2KFR500-EMA_preserve/recognition.json")
    for r in rows(FR500 / "eval_manifest.jsonl"):
        rec = fr_recs.get(r["filename"], {})
        tr = transcript_for(transcripts, r["audio"])
        ttxt = (tr or {}).get("transcript") or (tr or {}).get("transcript_orig")
        ptr = transcript_for(transcripts, str(r.get("prompt_audio") or ""))
        ptxt = (ptr or {}).get("transcript") or (ptr or {}).get("transcript_orig")
        row = {
            "id": f"XL2KFR-{r['filename']}", "language": "fr",
            "category": category(r["ipa"], False), "held_out": True,
            "text": ttxt, "reference_transcript": ttxt, "target_text": ttxt,
            "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
            "ipa_route": "donor_eval_ipa", "ipa_route_status": "EVAL_SPLIT",
            "frontend_id": "ANCHORXL2K-11 training frontend (French donor eval manifest)",
            "seed": rec.get("seed", 11), "speaker": r.get("speaker"),
            "reference_wav": r["audio"], "generated_wav": wav_of(FR500, rec, r["filename"]),
            "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
            "prompt_text": ptxt, "prompt_ipa": None,
            "hit_cap": hit_cap_of(rec),
            "reference_source": {"dataset": "MLS French (fr donor pool)", "license": "CC-BY-4.0",
                                 "attribution": "Multilingual LibriSpeech French (CC BY 4.0), donor receipt on worker"},
            "selection_note": "French donor eval split (held out); gallery quota applied by listening_gallery",
        }
        if r["filename"] in fr_recog:
            m = fr_recog[r["filename"]]
            row.update({"recognised_ipa": m["recognised_ipa"], "recognised_per": m["recognised_per"],
                        "recognised_source": m["source"], "tts_calibrated": m["calibrated"],
                        "content_calibrated": m["calibrated"]})
        pool.append(row)
    pv_res, pv_recs = records_by_filename(PV500)
    pv_recog = recognised_map(PV500.parent / "ANCHORXL2KPV500-EMA_preserve/recognition.json")
    by_lang: dict[str, list[dict]] = {}
    for r in rows(PV500 / "eval_manifest.jsonl"):
        by_lang.setdefault(r["language"], []).append(r)
    for lang, lang_rows in sorted(by_lang.items()):
        lang_rows.sort(key=lambda r: hashlib.sha256(f"{SEED}\x00{r['filename']}".encode()).hexdigest())
        for r in lang_rows[:5]:  # recorded parent-panel trim: 5/language here
            rec = pv_recs.get(r["filename"], {})
            prow = pool_idx.get(r["filename"], r)
            tr = transcript_for(transcripts, str((r.get("split") or {}).get("source_audio", "")), r["audio"])
            ptxt, ttxt, _, deriv = portions(prow, tr)
            row = {
                "id": f"XL2KPV-{r['filename']}", "language": lang,
                "category": category(r["ipa"], False), "held_out": None,
                "text": ttxt, "reference_transcript": ttxt, "target_text": ttxt,
                "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
                "ipa_route": "parent_panel_ipa", "ipa_route_status": "PRESERVE_PANEL",
                "frontend_id": "ANCHORXL2K-11 parent-panel frontend",
                "seed": rec.get("seed"), "speaker": r.get("speaker"),
                "reference_wav": r["audio"], "generated_wav": wav_of(PV500, rec, r["filename"]),
                "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
                "prompt_text": ptxt, "prompt_ipa": None,
                "hit_cap": hit_cap_of(rec),
                "reference_source": {**licence_for(r["audio"], str((r.get("split") or {}).get("source_audio", "")), r["filename"]),
                                     "source_path_note": "parent preservation panel row (panel_test8)"},
                "selection_note": f"parent-pool trim 5/language deterministic sha256(seed) in this builder; transcript {deriv}",
            }
            if r["filename"] in pv_recog:
                m = pv_recog[r["filename"]]
                row.update({"recognised_ipa": m["recognised_ipa"], "recognised_per": m["recognised_per"],
                            "recognised_source": m["source"], "tts_calibrated": m["calibrated"],
                            "content_calibrated": m["calibrated"]})
            pool.append(row)
    ckpt_sha = fr_res["contract"]["checkpoint"]["sha256"]
    assert ckpt_sha == pv_res["contract"]["checkpoint"]["sha256"], "FR/PV checkpoint mismatch"
    assert ckpt_sha == "0ee1781ed2b63d50fbb196118b21261c2ef7032e66f972b22a08cc6ecfd1d312", ckpt_sha
    identity = {
        "name": "ANCHORXL2K-11 checkpoint_000500 (EMA) — French acquisition arm",
        "label": "EXPERIMENTAL research checkpoint (section 28 lambda=0.03 arm); not a release, not promoted",
        "checkpoint_sha256": ckpt_sha, "weights": "ema", "step": 500,
        "frontend_id": "ANCHORXL2K-11 training frontend (encoder pin per checkpoint contract)",
        "generation_config": {"cfg": 2.0, "temperature": 0.3,
                              "note": "per-directory results.json effective_config is authoritative; FR seed from gen contract, PV preserve seed 29"},
        "licences": {"weights": "experimental checkpoint, not released",
                     "anchor_eos": "section 28 lambda=0.03 (training-side EOS anchoring)"},
    }
    return pool, identity


def write_pack(name: str, pool: list[dict], identity: dict) -> None:
    (OUT / f"{name}_pool.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in pool), encoding="utf-8")
    (OUT / f"{name}_identity.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    counts = Counter(r["language"] for r in pool)
    with_text = sum(1 for r in pool if r.get("target_text"))
    print(name, "pool rows:", len(pool), dict(sorted(counts.items())), "| with target_text:", with_text)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pool_idx = build_pool_index()
    needed: set[str] = set()
    for r in pool_idx.values():
        sp = r.get("split") if isinstance(r.get("split"), dict) else {}
        for p in (r.get("audio"), (sp or {}).get("source_audio"), r.get("prompt_audio")):
            if p:
                needed.add(str(p))
    for gen_dir in (A0_MATCHED, PV500, FR500):
        for r in rows(gen_dir / "eval_manifest.jsonl"):
            sp = r.get("split") if isinstance(r.get("split"), dict) else {}
            for p in (r.get("audio"), (sp or {}).get("source_audio"), r.get("prompt_audio")):
                if p:
                    needed.add(str(p))
    transcripts = build_transcript_index(needed)
    print("pool index:", len(pool_idx), "| transcripts recovered:", len(transcripts), "of", len(needed), "paths")
    write_pack("packA", *build_pack_a(pool_idx, transcripts))
    write_pack("packB", *build_pack_b(pool_idx, transcripts))
    print("OK")
