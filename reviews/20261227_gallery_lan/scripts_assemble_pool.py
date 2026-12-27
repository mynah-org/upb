#!/usr/bin/env python3
"""Assemble Gallery27 base pool (78 reused rows) on the worker.

Joins inputs2/pool_licensed.jsonl (Mac handoff metadata) with the worker
GALLERY20261224 manifest/eval_manifest (audio paths, splits), patches the
7 cs texts from recipe_eu cs.cv train.jsonl, computes exact target-tail
texts for split-segment references, recovers prompt texts where recorded,
corrects held_out flags against mls23clean split membership, and crops
prompt players longer than the 5.0 s voice-conditioning window to the
conditioned segment (first 5.0 s; inference/upb_tts.py voice()).

Outputs: staging-gallery27/pool_base78.jsonl + assemble_audit.json.
Worker CPU only (run via $STAGE/cpu.sh). Never invents text/frontend.
"""
import hashlib
import json
import pathlib

HOME = pathlib.Path.home()
STAGE = HOME / "upb-runtime/staging-gallery27"
GALLERY = HOME / "upb-runtime/exp/nc1/GALLERY20261224"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stem(p):
    return pathlib.Path(str(p or "")).stem


def main():
    pool = [json.loads(l) for l in (STAGE / "pool_licensed.jsonl").open() if l.strip()]
    gman = {}
    for ln in (GALLERY / "manifest.jsonl").open(errors="ignore"):
        r = json.loads(ln)
        gman[r.get("filename")] = r
    # full transcripts by audio stem (recipe_eu aligned + cs.cv patch + ar donor)
    full_text = {}
    for lang in ("en", "de", "es", "it", "fr", "cs", "hi", "pt"):
        for sub in (lang,):
            for fn in ("train_aligned.jsonl", "valid_aligned.jsonl",
                       "train.jsonl", "valid.jsonl"):
                p = HOME / f"frankenstein-lab/phon/recipe_eu/data/{sub}/{fn}"
                if not p.exists():
                    continue
                for ln in p.open(errors="ignore"):
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    t = r.get("transcript") or r.get("text")
                    if t:
                        full_text[stem(r.get("path") or r.get("audio"))] = t
    # cs.cv patch (texts.py only looked at recipe_eu/data/cs, missing cs.cv)
    cscv_seen = {}
    for fn in ("train.jsonl", "valid.jsonl", "train_aligned.jsonl"):
        p = HOME / f"frankenstein-lab/phon/recipe_eu/data/cs.cv/{fn}"
        if not p.exists():
            continue
        for ln in p.open(errors="ignore"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            t = r.get("transcript")
            if t:
                full_text[stem(r.get("path"))] = t
                cscv_seen[stem(r.get("path"))] = t
    # ar donor transcripts
    arp = HOME / "disk/ft-audio/ar_donor_20261204/pool_all.jsonl"
    if arp.exists():
        for ln in arp.open(errors="ignore"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            t = r.get("transcript") or r.get("text")
            if t:
                key = stem(r.get("path") or r.get("audio") or r.get("filename"))
                if key:
                    full_text[key] = t
    # mls23clean split membership (held_out audit)
    mls = HOME / "fable-upb-staging/data/mls23clean"
    members = {}
    for name in ("train", "dev", "test"):
        s = set()
        p = mls / f"{name}.jsonl"
        if p.exists():
            for ln in p.open(errors="ignore"):
                if ln.strip():
                    s.add(json.loads(ln).get("filename"))
        members[name] = s

    crops_dir = STAGE / "prompts5"
    crops_dir.mkdir(parents=True, exist_ok=True)
    audit = {"cs_texts_recovered": cscv_seen, "rows": [], "counts": {}}
    out_rows = []
    for row in pool:
        r = dict(row)
        vl = r.get("variant_label")
        g = gman.get(vl) or {}
        # worker audio paths (eval manifest is authoritative on worker)
        gen_name = pathlib.Path(str(r.get("generated_wav") or "")).name
        gen_worker = GALLERY / "gen" / "wav" / gen_name
        if gen_worker.exists():
            r["generated_wav"] = str(gen_worker)
        if g.get("audio") and pathlib.Path(str(g["audio"])).exists():
            r["reference_wav"] = g["audio"]
        if g.get("prompt_audio") and pathlib.Path(str(g["prompt_audio"])).exists():
            r["prompt_wav"] = g["prompt_audio"]
        if g.get("prompt_speaker") and not r.get("prompt_speaker"):
            r["prompt_speaker"] = g["prompt_speaker"]
        if g.get("prompt_ipa") and not r.get("prompt_ipa"):
            r["prompt_ipa"] = g["prompt_ipa"]
        # full transcript recovery (by reference source stem)
        split = g.get("split") if isinstance(g.get("split"), dict) else {}
        full = None
        for cand in (stem(r.get("reference_wav")), stem(split.get("source_audio")), vl):
            if cand and cand in full_text:
                full = full_text[cand]
                break
        entry = {"id": r.get("id")}
        if full:
            r["text"] = full
            r["target_text"] = full
            entry["full_text_source"] = "recipe_eu/ar_donor aligned transcript by stem"
        # split-segment reference -> exact tail text/IPA association
        wp, wt = split.get("words_prompt"), split.get("words_target")
        is_split_ref = bool(split.get("source_audio")) and wp is not None and wt is not None \
            and g.get("audio") and "mls23clean/wav/target" in str(g["audio"])
        if is_split_ref and full:
            words = full.split(" ")
            if len(words) == wp + wt and len(str(r.get("used_ipa") or "").split()) == wt:
                tail = " ".join(words[wp:])
                head = " ".join(words[:wp])
                r["target_text"] = tail
                r["text"] = tail
                r["reference_transcript"] = tail
                entry["tail_text_ok"] = True
                # self-head prompt transcript when prompt is the same source head
                if g.get("self_prompt") and stem(g.get("prompt_audio")) == stem(r.get("reference_wav")):
                    r["prompt_text"] = head
                    entry["prompt_text_head"] = True
            else:
                entry["tail_text_ok"] = False
                r["reference_transcript"] = None
        elif full and not is_split_ref:
            # independent reference speaks the whole utterance == text
            r["reference_transcript"] = full
            entry["ref_transcript_whole"] = True
        # prompt text for independent prompts by prompt stem
        if not r.get("prompt_text"):
            ps = stem(r.get("prompt_wav"))
            if ps in full_text:
                r["prompt_text"] = full_text[ps]
                entry["prompt_text_stem"] = True
        if g.get("prompt_filename") and stem(g["prompt_filename"]) in full_text and not r.get("prompt_text"):
            r["prompt_text"] = full_text[stem(g["prompt_filename"])]
            entry["prompt_text_filename"] = True
        # held_out correction: True only when base item not in mls train
        base_fn = vl
        if base_fn in members["train"]:
            r["held_out"] = False
        elif base_fn in members["dev"] or base_fn in members["test"]:
            r["held_out"] = True
        else:
            r["held_out"] = None
        entry["held_out"] = r["held_out"]
        # prompt crop to conditioned 5.0 s segment
        pw = r.get("prompt_wav")
        if pw and pathlib.Path(pw).exists():
            try:
                import soundfile as sf
                info = sf.info(pw)
                dur = info.frames / info.samplerate
                entry["prompt_dur_s"] = round(dur, 3)
                entry["prompt_sha256_full"] = sha256(pw)
                if dur > 5.0:
                    import soundfile as sf
                    data, sr = sf.read(pw, always_2d=False)
                    seg = data[: int(5.0 * sr)]
                    dest = crops_dir / f"{r.get('id')}__prompt5.wav"
                    sf.write(str(dest), seg, sr)
                    entry["prompt_cropped_sha256"] = sha256(dest)
                    entry["prompt_crop"] = "first 5.0s (voice conditioning window)"
                    r["prompt_wav"] = str(dest)
            except Exception as e:  # noqa: BLE001
                entry["prompt_crop_error"] = str(e)
        # provenance note (append, never overwrite generator fields)
        note = (f"source gallery_demo={g.get('gallery_demo')}; "
                f"prompt_policy={r.get('prompt_policy')}; worker paths via GALLERY20261224 manifest")
        if is_split_ref:
            note += (f"; reference is split target segment (source={split.get('source_audio')}, "
                     f"prompt_s={split.get('prompt_s')}, target_start_s={split.get('target_start_s')}, "
                     f"words {wp}+{wt}); full sentence in assemble audit")
        r["selection_note"] = note
        audit["rows"].append(entry)
        out_rows.append(r)
    dest = STAGE / "pool_base78.jsonl"
    with dest.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    audit["counts"] = {
        "rows": len(out_rows),
        "tail_ok": sum(1 for e in audit["rows"] if e.get("tail_text_ok")),
        "prompt_text_rows": sum(1 for e in audit["rows"] if e.get("prompt_text_head") or e.get("prompt_text_stem") or e.get("prompt_text_filename")),
        "cropped": sum(1 for e in audit["rows"] if e.get("prompt_cropped_sha256")),
        "held_true": sum(1 for e in audit["rows"] if e.get("held_out") is True),
        "held_false": sum(1 for e in audit["rows"] if e.get("held_out") is False),
        "held_null": sum(1 for e in audit["rows"] if e.get("held_out") is None),
    }
    (STAGE / "assemble_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps(audit["counts"], indent=1))
    print("cs recovered:", cscv_seen)


if __name__ == "__main__":
    main()
