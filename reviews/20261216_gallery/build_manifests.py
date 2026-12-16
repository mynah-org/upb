#!/usr/bin/env python3
"""Build Pack A / Pack B candidate-pool manifests + identity files.

Worker-side builder (dgx paths are machine-local configuration, recorded
here as constants, not published host data). Pure JSON joins over existing
generation directories; copies no audio. Run after (a) the FR500 queue
entry and (b) gen_mit_panel.py complete. Selection inside
listening_gallery.py does the per-language demonstration quota; this
builder only assembles the honestly-labelled candidate pool:

Pack A (public G1.1 A0, weights of v0.2.0-preview.2-rev3):
  cs/en/hi/it from the A0 EMA matched panel (historical route retained by
  G1.1 for these languages); sw/xh/yo MIT-route rows only (2/language
  pre-existing compat renders + 8/language CPU renders from
  gen_mit_panel.py). sw/xh/yo historical matched rows are NOT included.

Pack B (EXPERIMENTAL ANCHORXL2K-11 @500 EMA):
  FR from gen_fr500e (full 100-row eval pool) + parent PV panel trimmed
  deterministically to 5/language here (recorded below); the gallery tool
  then applies its per-language quota (10) on top, so parents stay small.

Category rule (recorded per row): boundary-annotated rows with a typed
event -> prosody; else by used-IPA token count (<=3 isolated_word,
<=8 short_sentence, else natural_sentence).
"""
from __future__ import annotations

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


def build_pack_a() -> tuple[list[dict], dict]:
    pool: list[dict] = []
    res, recs = records_by_filename(A0_MATCHED)
    dev_manifest = res["contract"]["rows"]["manifest"]
    text_by_fn = {}
    try:
        for r in rows(Path(dev_manifest)):
            txt = r.get("text") or r.get("transcript") or r.get("orthography")
            if txt:
                text_by_fn[r["filename"]] = txt
    except Exception:
        text_by_fn = {}
    for r in rows(A0_MATCHED / "eval_manifest.jsonl"):
        lang = r["language"]
        if lang not in ("cs", "en", "hi", "it"):
            continue  # sw/xh/yo enter Pack A only as MIT-route rows below
        rec = recs.get(r["filename"], {})
        events = [e for e in (r.get("boundary_events") or []) if e]
        pool.append({
            "id": f"A0-{r['filename']}", "language": lang,
            "category": category(r["ipa"], bool(events)),
            "held_out": True, "text": text_by_fn.get(r["filename"]),
            "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
            "ipa_route": "historical_espeak_route_retained_by_G1.1",
            "ipa_route_status": "NO_MIT_TABLE_HISTORICAL_ROUTE",
            "frontend_id": "G1.1-main historical route (frontend 2 / eSpeak-ng 1.51 lineage)",
            "seed": 11, "speaker": r.get("speaker"),
            "reference_wav": r["audio"], "generated_wav": wav_of(A0_MATCHED, rec, r["filename"]),
            "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
            "prompt_text": None, "prompt_ipa": None,
            "hit_cap": hit_cap_of(rec),
            "reference_source": {**licence_for(r["audio"], str((r.get("split") or {}).get("source_audio", "")), r["filename"]),
                                 "source_path_note": "G1 pool row; see DATA_LICENCES.md in the release"},
            "selection_note": "A0 EMA matched dev panel (seed 11, cfg 2); dev split held out from training",
        })
    # Pre-existing MIT compat renders (2/language) + CPU MIT panel (8/language).
    panel = {json.loads(x)["filename"]: json.loads(x)
             for x in (COMPAT / "panel-r3/PANEL.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    mit_records = rows(MIT_GEN / "records.jsonl") if (MIT_GEN / "records.jsonl").is_file() else []
    for rec in mit_records:
        assert rec["status"] == "PASS", rec
    compat_recs = [json.loads(x) for x in
                   (COMPAT / "inference-r2/records.jsonl").read_text(encoding="utf-8").splitlines()
                   if x.strip() and json.loads(x).get("model") == "A0" and json.loads(x).get("frontend") == "MIT"]
    pack_r1 = COMPAT / "listening-pack-r1/audio"
    def mit_row(prefix, fn, gen_wav, expected, used, route_status, ref_wav, prompt_wav, note, hit_cap=False):
        pool.append({
            "id": f"A0MIT-{fn}", "language": fn.split("__")[0],
            "category": category(used, False), "held_out": None, "text": None,
            "expected_ipa": expected, "used_ipa": used,
            "ipa_route": "MIT_rule_table_G1.1", "ipa_route_status": route_status,
            "frontend_id": "G1.1-main MIT tables sw/xh/yo (hashes in frontend/PROVENANCE.md)",
            "seed": 11, "speaker": None,
            "reference_wav": ref_wav, "generated_wav": gen_wav,
            "prompt_wav": prompt_wav, "prompt_rights": "corpus_not_public",
            "hit_cap": bool(hit_cap),
            "reference_source": {**licence_for(ref_wav, fn, str(panel.get(fn, {}).get("source_path", ""))),
                                 "source_path_note": "G1 train-pool row via sidecar-v2"},
            "selection_note": note,
        })
    for rec in compat_recs:
        fn = rec["filename"]
        prow = panel[fn]
        mit_row("compat", fn, rec["out"], prow["historical_ipa"], prow["mit_ipa"],
                prow["route_status"],
                str(pack_r1 / f"{fn}__reference.wav") if (pack_r1 / f"{fn}__reference.wav").is_file() else prow["source_path"],
                prow.get("voice"),
                "pre-existing G1.1 MIT compat CPU render (inference-r2, seed 11 cfg2 temp0.3)",
                hit_cap=rec.get("hit_max_frames"))
    for rec in mit_records:
        fn = rec["filename"]
        mit_row("gen", fn, rec["out"], rec["expected_ipa"], rec["used_ipa"],
                rec["route_status"], rec["source_path"], rec["voice_path"],
                "gallery CPU MIT render (gen_mit_panel.py, seed 11 cfg2 temp0.3 strict IPA)",
                hit_cap=rec.get("hit_max_frames"))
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


def build_pack_b() -> tuple[list[dict], dict]:
    pool: list[dict] = []
    fr_res, fr_recs = records_by_filename(FR500)
    for r in rows(FR500 / "eval_manifest.jsonl"):
        rec = fr_recs.get(r["filename"], {})
        pool.append({
            "id": f"XL2KFR-{r['filename']}", "language": "fr",
            "category": category(r["ipa"], False), "held_out": True,
            "text": r.get("text"), "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
            "ipa_route": "donor_eval_ipa", "ipa_route_status": "EVAL_SPLIT",
            "frontend_id": "ANCHORXL2K-11 training frontend (French donor eval manifest)",
            "seed": rec.get("seed", 11), "speaker": r.get("speaker"),
            "reference_wav": r["audio"], "generated_wav": wav_of(FR500, rec, r["filename"]),
            "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
            "hit_cap": hit_cap_of(rec),
            "reference_source": {"dataset": "MLS French (fr donor pool)", "license": "CC-BY-4.0",
                                 "attribution": "Multilingual LibriSpeech French (CC BY 4.0), donor receipt on worker"},
            "selection_note": "French donor eval split (held out); gallery quota applied by listening_gallery",
        })
    pv_res, pv_recs = records_by_filename(PV500)
    by_lang: dict[str, list[dict]] = {}
    for r in rows(PV500 / "eval_manifest.jsonl"):
        by_lang.setdefault(r["language"], []).append(r)
    for lang, lang_rows in sorted(by_lang.items()):
        lang_rows.sort(key=lambda r: hashlib.sha256(f"{SEED}\x00{r['filename']}".encode()).hexdigest())
        for r in lang_rows[:5]:  # recorded parent-panel trim: 5/language here
            rec = pv_recs.get(r["filename"], {})
            pool.append({
                "id": f"XL2KPV-{r['filename']}", "language": lang,
                "category": category(r["ipa"], False), "held_out": None,
                "text": r.get("text"), "expected_ipa": r["ipa"], "used_ipa": r["ipa"],
                "ipa_route": "parent_panel_ipa", "ipa_route_status": "PRESERVE_PANEL",
                "frontend_id": "ANCHORXL2K-11 parent-panel frontend",
                "seed": rec.get("seed"), "speaker": r.get("speaker"),
                "reference_wav": r["audio"], "generated_wav": wav_of(PV500, rec, r["filename"]),
                "prompt_wav": r.get("prompt_audio"), "prompt_rights": "corpus_not_public",
                "hit_cap": hit_cap_of(rec),
                "reference_source": {**licence_for(r["audio"], str((r.get("split") or {}).get("source_audio", "")), r["filename"]),
                                     "source_path_note": "parent preservation panel row (panel_test8)"},
                "selection_note": "parent-pool trim 5/language deterministic sha256(seed) in this builder",
            })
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
    print(name, "pool rows:", len(pool), dict(sorted(counts.items())))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write_pack("packA", *build_pack_a())
    write_pack("packB", *build_pack_b())
    print("OK")
