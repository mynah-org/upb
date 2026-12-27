#!/usr/bin/env python3
"""Gallery27 new-row pool builder (run AFTER Batch A generations land).

Reads staging-gallery27/panels/selection.json + gen_<lang>/results.json +
panels/gal27_<lang>.jsonl and emits pool rows (same schema as
pool_base78.jsonl) for the 18 SW/XH/YO rows with worker wav paths.
Text convention matches the base pool: text/target_text/reference_transcript
= exact target-segment (tail) text; full FLEURS sentence recorded in
selection_note. frontend_id/ipa_route stay null (sent IPA taken verbatim
from the mls23clean manifest row; no route inferred). held_out=True only
for test-split base rows (all XH/YO + SW ordinary); train rows False.
Prompt players cropped to first 5.0 s when longer (voice window).

usage: scripts_newrows.py -> staging-gallery27/pool_new18.jsonl
Worker CPU only (run via $STAGE/cpu.sh).
"""
import hashlib
import json
import pathlib

HOME = pathlib.Path.home()
STAGE = HOME / "upb-runtime/staging-gallery27"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CAT = {"short": ("generalization", "New sentence"),
       "ordinary": ("cloning", "Same text, different voices"),
       "long": ("prosody_completion", "Prosody, pauses and completion")}
# xh short row carries clicks -> phonetic_contrast demo (listening only)
CAT_OVERRIDE = {"xh__1408102477260549636": ("phonetic_contrast", "Clicks — listen")} 


def main():
    sel_all = json.loads((STAGE / "panels/selection.json").read_text())
    crops = STAGE / "prompts5"
    crops.mkdir(parents=True, exist_ok=True)
    out = []
    for lang in ("sw", "xh", "yo"):
        panel = [json.loads(l) for l in (STAGE / f"panels/gal27_{lang}.jsonl").open() if l.strip()]
        by_file = {r["filename"]: r for r in panel}
        results = json.loads((STAGE / f"gen_{lang}" / "results.json").read_text())
        recs = {r["filename"]: r for r in results["records"]}
        sel = sel_all[lang]["rows"]
        for fn, prow in by_file.items():
            s = sel[fn]
            base = s["base_filename"]
            demo = prow.get("gallery_demo")
            if demo == "clone":
                cap, cat, title = "cloning", "natural_sentence", "Same text, different voices"
            elif demo == "prosody":
                cap, cat, title = "prosody_completion", "prosody", "Prosody, pauses and completion"
            elif base in CAT_OVERRIDE:
                cap, cat, title = "generalization", CAT_OVERRIDE[base][0], CAT_OVERRIDE[base][1]
            else:
                cap, cat, title = "generalization", "natural_sentence", "New sentence"
            if "_svB" in fn:
                title = "Same voice, new sentence"
            rec = recs.get(fn) or {}
            gen_wav = STAGE / f"gen_{lang}" / rec.get("wav_file", "")
            # prompt crop to 5.0 s
            pw = prow.get("prompt_audio")
            prompt_note = ""
            try:
                import soundfile as sf
                info = sf.info(pw)
                if info.frames / info.samplerate > 5.0:
                    data, sr = sf.read(pw, always_2d=False)
                    dest = crops / f"{lang}__{fn}__prompt5.wav"
                    sf.write(str(dest), data[: int(5.0 * sr)], sr)
                    prompt_note = (f"prompt player cropped to conditioned first 5.0s "
                                   f"(full sha256 {sha256(pw)}, segment sha256 {sha256(dest)})")
                    pw = str(dest)
            except Exception as e:
                prompt_note = f"prompt crop failed: {e}"
            held = None
            # split_source recorded in selection: test rows held, train not
            src_split = s.get("split_source")
            # base row split: infer from mls membership is done at build time
            # via selection.json split_source of the base pick (test/train).
            held = True if src_split == "test" else (False if src_split == "train" else None)
            row = {
                "id": f"{lang}__{fn}",
                "language": lang,
                "category": cat,
                "demo_group": base,
                "demo_title": title,
                "capability": cap,
                "generation_era": "current",
                "voice_label": "UPB voice — original prompt" if not prow.get("prompt_speaker") else "UPB voice — donor prompt",
                "variant_label": fn,
                "used_ipa": prow.get("ipa"),
                "seed": 11,
                "speaker": prow.get("speaker"),
                "generated_wav": str(gen_wav),
                "measures": {
                    "duration_ratio": rec.get("duration_ratio"),
                    "frames": rec.get("frames"),
                    "hit_max_frames": rec.get("hit_max_frames"),
                    "duration_s": rec.get("duration_s"),
                    "reference_duration_s": prow.get("duration"),
                },
                "reference_source": {
                    "dataset": "FLEURS via mls23clean (worker path)",
                    "license": "CC BY 4.0",
                    "attribution": ("google/fleurs CC BY 4.0 (reference + prompt segments "
                                    "via mls23clean; registry g1_original_pool_r9pool7s)"),
                },
                "selection_note": (
                    f"Gallery27 new row; base={base}; split_source={src_split}; "
                    f"full sentence: {s.get('text_full')!r}; reference is the mls23clean "
                    f"target segment (source {s.get('source_audio')}, target_start_s "
                    f"{s.get('target_start_s')}); sent IPA verbatim from mls23clean manifest "
                    f"row (frontend/route not recorded); {prompt_note}"),
                "text": s.get("text_tail"),
                "target_text": s.get("text_tail"),
                "reference_transcript": s.get("text_tail") if s.get("tail_wordcount_ok") else None,
                "prompt_wav": pw,
                "prompt_text": (
                    " ".join(str(s.get("text_full") or "").split()[: int((prow.get("split") or {}).get("words_prompt") or 0)])
                    if prow.get("prompt_policy") == "row_prompt" and (prow.get("split") or {}).get("words_prompt") is not None
                    else None),
                "prompt_ipa": None,
                "prompt_speaker": prow.get("prompt_speaker"),
                "prompt_policy": "self_split" if prow.get("prompt_policy") == "row_prompt" else "explicit_independent",
                "prompt_rights": "redistributable",
                "prompt_licence": "CC BY 4.0",
                "prompt_attribution": "google/fleurs CC BY 4.0 via mls23clean",
                "reference_wav": prow.get("audio"),
                "held_out": held,
                "frontend_id": None,
                "ipa_route": None,
                "ipa_route_status": None,
            }
            out.append(row)
    # Renderer grouping contract (fail-closed): one demo_group carries one
    # capability. The ordinary base row shares its group with the clone
    # altA/altB rows but is not itself gallery_demo=clone; unify the group
    # to cloning. svB (shared donor prompt, own text generation) gets its
    # own generalization group instead of sharing the short row's group.
    from collections import defaultdict
    groups = defaultdict(list)
    for r in out:
        groups[(r["language"], r["demo_group"])].append(r)
    for rows_g in groups.values():
        if any(r["capability"] == "cloning" for r in rows_g):
            for r in rows_g:
                if r["capability"] != "prosody_completion":
                    r["capability"] = "cloning"
    for r in out:
        if r["id"].endswith("_svB"):
            r["demo_group"] = r["id"]
    dest = STAGE / "pool_new18.jsonl"
    with dest.open("w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(out), "new rows ->", dest)


if __name__ == "__main__":
    main()
