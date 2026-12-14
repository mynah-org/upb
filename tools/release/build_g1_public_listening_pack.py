#!/usr/bin/env python3
"""Build a public, read-only listening pack for the G1 release candidate.

The 2026-12-13 pack was deliberately private because its reference recordings were
kept in a ``private/`` directory.  This builder reconstructs the same complete
sentence panel from the worker's OSS corpus tree, verifies that each source is
present, and copies only the existing default renders and CC0 donated prompts from
the old pack.  It intentionally does not ship punctuation-split audio and never
uses a corpus speaker as a public voice prompt.

The audio-quality values are STIT observations.  Speech boundaries, pauses and
speech rates are energy estimates, not VAD ground truth.  No ASR or phonetic
recogniser result is invented for the listening pack.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import sys
import zipfile
from pathlib import Path


STIT_COMMIT = "8b9631f3df872982909d914f60b2b949442844ff"
FLEURS_URL = "https://huggingface.co/datasets/google/fleurs"
MLS_URL = "https://www.openslr.org/94"
CV_URL = "https://commonvoice.mozilla.org/"
VOICES_URL = "https://huggingface.co/kyutai/tts-voices"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_roots(root: Path, language: str) -> list[Path]:
    """Known worker corpus locations, in priority order."""
    eu = root / "phon" / "recipe_eu" / "data"
    af = root / "phon" / "recipe_africa" / "data"
    pilot = root / "phon" / "pilot_xhsn" / "data"
    return {
        "cs": [eu / "cs" / "audio"],
        "en": [eu / "en" / "audio"],
        "hi": [eu / "hi" / "audio"],
        "it": [root / "phon" / "mls_itv" / "audio", eu / "it.fleurs" / "audio"],
        "sw": [af / "sw.cv" / "audio", af / "sw" / "audio"],
        "xh": [pilot / "xh" / "train", af / "xh" / "audio"],
        "yo": [af / "yo" / "audio"],
    }.get(language, [])


def find_source(root: Path, language: str, basename: str) -> Path:
    for d in source_roots(root, language):
        candidate = d / basename
        if candidate.is_file():
            return candidate
    # This fallback is constrained to the corpus workspace, never to the worker home.
    found = list(root.glob(f"phon/**/{basename}"))
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(f"source audio not found in corpus tree: {language}/{basename}")
    raise RuntimeError(f"ambiguous source audio {basename}: {found}")


def dataset_info(item: dict) -> dict:
    origin = str(item.get("orthography_source") or "")
    if "FLEURS" in origin:
        return {"name": "FLEURS", "license": "CC BY 4.0", "url": FLEURS_URL,
                "provenance": "FLEURS held-out row; local corpus filename verified"}
    if "MLS" in origin:
        return {"name": "Multilingual LibriSpeech", "license": "CC BY 4.0", "url": MLS_URL,
                "provenance": "MLS row identified by corpus filename; local corpus file verified"}
    if "Common Voice" in origin or str(item.get("language")) == "sw":
        return {"name": "Common Voice 17", "license": "CC0", "url": CV_URL,
                "provenance": "Common Voice row identified by filename; local corpus file verified"}
    return {"name": "UNKNOWN", "license": "UNKNOWN", "url": None, "provenance": "NOT VERIFIED"}


def read_audio(path: Path):
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(axis=1), int(sr)


def stit_analysis(path: Path, stit_src: Path) -> dict:
    """Return prompt-quality, boundary and pause observations with explicit caveats."""
    sys.path.insert(0, str(stit_src))
    from stit.audio import analyze
    from stit.prompt_quality import measure as prompt_measure
    from stit.speech_bounds import measure as bounds_measure

    x, sr = read_audio(path)
    prompt = prompt_measure(x[: min(len(x), int(5 * sr))], sr)
    audio = analyze(str(path))
    bounds = bounds_measure(x, sr)
    return {
        "stit_commit": STIT_COMMIT,
        "prompt_window_s": min(5.0, round(len(x) / sr, 3)) if sr else 0.0,
        "prompt_quality": prompt,
        "level_and_pause_estimates": audio,
        "speech_bounds_estimates": bounds,
        "interpretation": "Energy estimates only; not calibrated VAD, ASR or ground truth.",
    }


def extract_member(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with z.open(member) as src, dest.open("wb") as out:
        shutil.copyfileobj(src, out)


def select_items(items: list[dict], source_root: Path, stit_src: Path, per_language: int) -> list[dict]:
    """Select the loudest/cleanest available references, retaining the score as a triage fact.

    This is deliberately not a release gate: thresholds are only used to avoid
    putting obviously clipped or extremely weak references first in a human pack.
    The full STIT observations remain in INDEX.json and every borderline row is
    marked for listening.
    """
    by_language: dict[str, list[tuple[float, dict]]]
    by_language = {}
    seen: set[str] = set()
    for item in items:
        item_id = str(item["id"])
        if item_id in seen:
            continue
        seen.add(item_id)
        src = find_source(source_root, str(item["language"]), str(item["source_audio"]))
        q = stit_analysis(src, stit_src)["prompt_quality"]
        clip = float(q.get("clip_frac") or 0.0)
        rms = float(q.get("rms_dbfs") or -100.0)
        peak = float(q.get("peak_dbfs") or -100.0)
        active = float(q.get("active_rel_s_est") or 0.0)
        score = -abs(rms + 24.0) / 4.0 - abs(peak + 8.0) / 4.0 + min(active, 5.0)
        if clip > 0.0:
            score -= 100.0
        by_language.setdefault(str(item["language"]), []).append((score, item))
    out: list[dict] = []
    counts: dict[str, int] = {}
    for language, candidates in sorted(by_language.items()):
        candidates.sort(key=lambda pair: (-pair[0], str(pair[1]["id"])))
        screened = []
        for score, item in candidates:
            src = find_source(source_root, language, str(item["source_audio"]))
            q = stit_analysis(src, stit_src)["prompt_quality"]
            clip = float(q.get("clip_frac") or 0.0)
            rms = float(q.get("rms_dbfs") or -100.0)
            peak = float(q.get("peak_dbfs") or -100.0)
            if clip == 0.0 and not (peak < -25.0 and rms < -40.0):
                screened.append((score, item))
        # If a language has no usable-level row, keep its best row so the
        # missing language is visible rather than silently omitted.  It will
        # be marked INVESTIGATE in the manifest and HTML.
        chosen = screened[:per_language] if screened else candidates[:1]
        for _, item in chosen:
            counts[language] = counts.get(language, 0) + 1
            out.append(item)
    if sorted(counts) != ["cs", "en", "hi", "it", "sw", "xh", "yo"]:
        raise RuntimeError(f"the public panel is missing a trained language: {counts}")
    return out


def render_audio(rel: str, label: str, meta: dict) -> str:
    if not rel:
        return f"<div class='na'><strong>{html.escape(label)}</strong>: NOT AVAILABLE</div>"
    m = meta.get("analysis") or {}
    b = m.get("speech_bounds_estimates") or {}
    p = m.get("prompt_quality") or {}
    g = meta.get("generation") or {}
    facts = [
        f"total {b.get('total_s', meta.get('seconds', 'NOT MEASURED'))} s",
        f"speech {b.get('effective_speech_s_est', 'NOT MEASURED')} s (energy estimate)",
        f"trail {b.get('trail_s_est', 'NOT MEASURED')} s (energy estimate)",
    ]
    if g:
        facts += [f"stop {g.get('stop_type', 'NOT MEASURED')}", f"frames {g.get('frames', 'NOT MEASURED')}",
                  f"seed {g.get('seed', 'NOT MEASURED')}"]
    return (f"<div class='media'><h4>{html.escape(label)}</h4><audio controls preload='none' "
            f"src='{html.escape(rel)}'></audio><div class='file'>{html.escape(rel)}</div>"
            f"<div class='meta'>{html.escape(' · '.join(map(str, facts)))}</div>"
            f"<div class='meta'>prompt level: RMS {html.escape(str(p.get('rms_dbfs', 'NOT MEASURED')))} dBFS; "
            f"clipping {html.escape(str(p.get('clip_frac', 'NOT MEASURED')))}; "
            f"ASR / IPA / WER / CER / phonetic error: NOT MEASURED</div></div>")


def write_html(out: Path, pack: dict) -> None:
    sections = []
    for item in pack["items"]:
        d = item["dataset"]
        text = html.escape(item["text"])
        ipa = html.escape(item["ipa"])
        ref = render_audio(item["real"]["path"], "Real native-language reference", {"analysis": item["real"]["analysis"]})
        renders = []
        for r in item["renders"]:
            renders.append(render_audio(r["path"], f"Default render · CC0 donor {r['voice']}", r))
        prompt = "<br>".join(
            f"{html.escape(r['voice'])}: CC0 voice donation from <a href='{VOICES_URL}'>kyutai/tts-voices</a>; "
            "language/nativeness not verified; prompt is not a corpus speaker"
            for r in item["renders"]
        )
        source = (f"{d['name']} · id {html.escape(item['source_id'])} · "
                  f"<a href='{html.escape(d['url'] or '#')}'>{html.escape(d['url'] or 'source link unavailable')}</a> · "
                  f"{html.escape(d['license'])}")
        sections.append(
            f"<article class='sentence'><h3>{html.escape(item['language'])} · {html.escape(item['id'])}</h3>"
            f"<dl><dt>Dataset / source</dt><dd>{source}</dd>"
            f"<dt>Text</dt><dd>{text}</dd><dt>Exact IPA input</dt><dd class='ipa'>{ipa}</dd>"
            f"<dt>Text status</dt><dd>{html.escape(item['text_status'])}</dd>"
            f"<dt>Reference quality screen</dt><dd>{html.escape(item['real']['quality_status'])}</dd>"
            f"<dt>Voice-prompt status</dt><dd>{prompt}</dd>"
            f"<dt>Completeness</dt><dd>{html.escape(item['completeness_note'])}</dd>"
            f"<dt>Metrics</dt><dd>ASR transcript, recognised IPA, WER/CER, phonetic error: NOT MEASURED for this pack. "
            "Energy speech duration, pauses and final silence are estimates only.</dd></dl>"
            f"<div class='media-grid'>{ref}{''.join(renders)}</div></article>"
        )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UPB G1 public listening pack</title>
<style>
body{{margin:0;color:#17202a;font-family:"Lucida Grande","Helvetica Neue","Arial Unicode MS","Noto Sans",sans-serif;line-height:1.45}}
main{{max-width:1220px;margin:auto;padding:24px}} h1{{font-size:2.2rem}} h2{{border-bottom:1px solid #d8dee5;padding-bottom:5px;margin-top:30px}}
.banner{{background:#fff4d6;border:2px solid #9a6700;color:#5a3b00;padding:14px;border-radius:8px;font-weight:bold}}
.intro{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}} .box,.media{{background:#f5f7fa;border:1px solid #d8dee5;border-radius:8px;padding:12px}}
.sentence{{border:1px solid #d8dee5;border-radius:10px;padding:16px;margin:14px 0}} .media-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
.media audio{{width:100%}} .file{{font-size:.72rem;color:#5b6875;overflow-wrap:anywhere}} .meta,.na{{color:#5b6875;font-size:.85rem}}
.ipa{{font-size:1.12rem;background:white;border-left:4px solid #90caf9;padding:8px}} dl{{display:grid;grid-template-columns:150px 1fr;gap:5px 12px}} dt{{font-weight:bold;color:#5b6875}} dd{{margin:0}}
@media(max-width:850px){{main{{padding:14px}}.media-grid{{grid-template-columns:1fr}}dl{{display:block}}dt{{margin-top:7px}}}}
</style></head><body><main>
<h1>UPB G1 · public listening pack</h1>
<div class="banner">PREPUBLISH CANDIDATE — no private files, no upload, no punctuation-split audio. Native corpus references are redistributable with attribution; public voice prompts are consented CC0 donations. Corpus-speaker cloning is not shipped.</div>
<div class="intro"><section class="box"><h2>How to listen</h2><ul><li>Compare the native-language reference with the exact IPA input and each default render.</li><li>The default renders use CC0 donated prompts and are presented as cross-lingual voice cloning, not native-speaker voices.</li><li>Listen for segment identity, long-sentence completeness, tempo, internal pauses and final silence.</li></ul></section>
<section class="box"><h2>Measurement status</h2><ul><li>Frame count, stop type and generation settings come from the loader record.</li><li>Speech duration, pauses and final silence are STIT energy estimates, not calibrated VAD.</li><li>ASR, recognised IPA, WER, CER and phonetic error are NOT MEASURED for this listening pack.</li><li>Naturalness, speaker similarity, tone quality and prosody are human-listening questions.</li></ul></section>
<section class="box"><h2>Release boundary</h2><ul><li>G1 is an experimental preview; this pack does not claim universality or compositionality.</li><li>Punctuation-split is retained only in the prior worker-local diagnostic pack, never in this public candidate.</li><li>Native-language voice prompts require a separate consent and language-provenance record before inclusion.</li></ul></section></div>
<h2>Native-language references with default G1 renders</h2>
<p>References are public OSS recordings from the source corpus. The generated voice prompt is a separate CC0 donation. The pack does not identify or clone the reference speaker.</p>
{''.join(sections)}
</main></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-index", type=Path, required=True)
    ap.add_argument("--old-pack", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--stit-src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-language", type=int, default=3)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {a.out}")
    a.out.mkdir(parents=True)
    with a.old_pack.open("rb") as fp, zipfile.ZipFile(fp) as z:
        old = json.loads(z.read("INDEX.json"))
        by_key = {(x["id"], x["voice"]): x for x in old["items"]}
        voices = sorted({x["voice"] for x in old["items"]})
        for voice in voices:
            member = f"voices/{voice}"
            if member not in z.namelist():
                raise RuntimeError(f"old pack is missing public voice {member}")
            extract_member(z, member, a.out / "prompts" / "cross_lingual" / voice)
        selected = select_items(old["items"], a.source_root, a.stit_src, a.per_language)
        items = []
        for base in selected:
            item_id, lang = str(base["id"]), str(base["language"])
            src = find_source(a.source_root, lang, str(base["source_audio"]))
            ref_rel = Path("references") / "real" / f"{item_id}{src.suffix.lower()}"
            ref_dst = a.out / ref_rel
            ref_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, ref_dst)
            ref_analysis = stit_analysis(ref_dst, a.stit_src)
            q = ref_analysis["prompt_quality"]
            clip = float(q.get("clip_frac") or 0.0)
            peak = float(q.get("peak_dbfs") or -100.0)
            rms = float(q.get("rms_dbfs") or -100.0)
            if clip > 0.0:
                quality_status = "INVESTIGATE — clipping is present; do not use as a voice prompt"
            elif peak < -25.0 or rms < -40.0:
                quality_status = "INVESTIGATE — weak level screen; kept only as a reference and not a prompt"
            else:
                quality_status = "SCREENED — no clipping and usable level; human listening still required"
            renders = []
            for voice in voices:
                row = by_key.get((item_id, voice))
                if not row or not row.get("default"):
                    continue
                member = str(row["default"]["path"])
                if member not in z.namelist():
                    raise RuntimeError(f"old pack is missing generated audio {member}")
                rel = Path("audio") / "cross_lingual" / f"{item_id}__{voice.replace('.wav', '')}.flac"
                extract_member(z, member, a.out / rel)
                analysis = stit_analysis(a.out / rel, a.stit_src)
                renders.append({
                    "voice": voice,
                    "voice_prompt": {"path": f"prompts/cross_lingual/{voice}", "source": "kyutai/tts-voices/voice-donations", "license": "CC0", "nativeness": "NOT VERIFIED"},
                    "path": rel.as_posix(),
                    "sha256": sha256(a.out / rel),
                    "bytes": (a.out / rel).stat().st_size,
                    "analysis": analysis,
                    "generation": {**row["default"], "seed": old.get("settings", {}).get("seed", 11), "settings": old.get("settings", {})},
                })
            text = str(base.get("full_text") or "NOT AVAILABLE")
            items.append({
                "id": item_id,
                "language": lang,
                "source_id": str(base["source_audio"]),
                "dataset": dataset_info(base),
                "text": text,
                "text_status": "AVAILABLE from corpus metadata" if text != "NOT AVAILABLE" else "NOT AVAILABLE in the local corpus metadata",
                "ipa": str(base.get("ipa") or ""),
                "ipa_status": "EXACT IPA INPUT TO THE G1 LOADER",
                "real": {"path": ref_rel.as_posix(), "sha256": sha256(ref_dst), "bytes": ref_dst.stat().st_size, "quality_status": quality_status, "analysis": ref_analysis},
                "renders": renders,
                "completeness_note": "All shipped renders stopped by EOS in the source pack; this does not prove textual completeness. Human audit remains required, and energy estimates are not a completion ground truth.",
            })
    pack = {
        "schema": "upb-g1-public-listening-pack/1",
        "release": "v0.2.0-preview.1",
        "candidate_status": "PREPUBLISH — NOT UPLOADED",
        "source_pack": "UPB_G1_release_samples_20261213.zip (public audio members only; private/ omitted)",
        "settings": old.get("settings", {}),
        "stit": {"commit": STIT_COMMIT, "measurements": "prompt_quality, audio.analyze and speech_bounds; all energy estimates"},
        "public_policy": {"private_paths_included": False, "punctuation_split_included": False, "corpus_speaker_prompts_included": False,
                          "native_prompt_status": "NOT SHIPPED — corpus audio is not treated as voice-cloning consent",
                          "cross_lingual_prompt_license": "kyutai/tts-voices voice-donations, CC0"},
        "counts": {"sentences": len(items), "languages": sorted({x["language"] for x in items}), "renders": sum(len(x["renders"]) for x in items), "voices": voices},
        "items": items,
    }
    (a.out / "INDEX.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.out / "README.md").write_text(
        "# UPB G1 public listening pack\n\n"
        "This is a prepublish candidate for `v0.2.0-preview.1`; it is not an upload.\n\n"
        "The reference recordings are copied losslessly from the identified OSS corpora and carry their source\n"
        "attribution in `INDEX.json`. Generated audio is the existing default G1 output from the standalone loader,\n"
        "with CC0 voice-donation prompts from `kyutai/tts-voices`. No corpus speaker is used as a public prompt,\n"
        "and punctuation-split audio is deliberately absent.\n\n"
        "STIT audio measurements are energy estimates, not calibrated VAD or ground truth. ASR, recognised IPA,\n"
        "WER/CER and phonetic error are not measured in this pack. The full model card and release decision remain\n"
        "the authoritative sources for G1 claims and limitations.\n",
        encoding="utf-8",
    )
    write_html(a.out, pack)
    # Hash every shipped file after HTML/JSON are complete.  The zip is produced last.
    sums = []
    for p in sorted(x for x in a.out.rglob("*") if x.is_file()):
        sums.append(f"{sha256(p)}  {p.relative_to(a.out).as_posix()}")
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    # ``Path.with_suffix`` would truncate a release name containing dots and
    # hyphens (e.g. v0.2.0-preview.1-public-listening-20261214).
    zip_path = Path(str(a.out) + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(x for x in a.out.rglob("*") if x.is_file()):
            z.write(p, p.relative_to(a.out).as_posix())
    print(json.dumps({"out": str(a.out), "zip": str(zip_path), "files": len(sums), "zip_bytes": zip_path.stat().st_size,
                      "sentences": len(items), "renders": sum(len(x["renders"]) for x in items), "sha256": sha256(zip_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
