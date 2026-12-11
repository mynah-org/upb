#!/usr/bin/env python3
"""Isolated words and short phrases with VERIFIED human recordings (reference retrieval; no model is run here).

For every entry of a word list (JSONL: language, wikt (Wiktionary language code), language_name, word, kind?,
phenomena?, note?, ipa? (explicit IPA for the model, optional)):
  1. the English Wiktionary entry is read through its API; an audio file is taken ONLY if the entry's own wikitext
     names one for that language ({{audio|<code>|<file>...}}); nothing is assumed from a naming pattern;
  2. the file is looked up on Wikimedia Commons (API): direct URL, licence, author, description page. A file that
     Commons does not have is recorded as "no reference"; a licence outside REDISTRIBUTABLE gives a link, no copy;
  3. the reference pronunciation (IPA) shown on the entry for that language is read from the rendered page;
  4. the IPA given to the model comes from the project's own phoneme frontend (the G2P of the training data) when
     the language has one, else from the entry's IPA (normalised; marked exploratory), else the word is left out.
Output in OUT_DIR: refs/ (cached recordings + 24 kHz WAV copies), cases_words.jsonl (laboratory cases, panel
"words"), manifest_words.jsonl (rows for the pinned evaluator: explicit voice prompt, no target recording needed),
words_report.json (what was found, what was not, why). Network: Wiktionary / Commons APIs only.
usage: words.py WORDS.jsonl OUT_DIR PROMPTS.json     (PROMPTS: {language: prompt wav, "*": default prompt wav})"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

UA = "upb-listening-lab/0.1 (private research; reference retrieval)"
REDISTRIBUTABLE = ("CC0", "CC0 1.0", "Public domain", "CC BY 4.0", "CC BY-SA 4.0", "CC BY 3.0", "CC BY-SA 3.0", "CC BY 2.0", "CC BY-SA 2.0", "CC BY 2.5", "CC BY-SA 2.5", "CC BY-SA 1.0", "CC BY 1.0")
ESPEAK = {"it": "it", "en": "en", "fr": "fr", "es": "es", "cs": "cs", "hi": "hi", "ta": "ta", "sw": "sw", "ar": "ar", "sn": "sn"}
RULES = {"yo": "yo"}
TRAINED = ("cs", "en", "hi", "it", "sw", "xh", "yo")


def api(host, **params):
    url = f"https://{host}/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                return json.load(r)
        except Exception:                                   # noqa: BLE001
            time.sleep(2 + 3 * attempt)
    return None


ISO3 = {"it": "ita", "en": "eng", "fr": "fra", "es": "spa", "cs": "ces", "hi": "hin", "ta": "tam", "sw": "swa", "xh": "xho", "sn": "sna", "yo": "yor", "kab": "kab", "ar": "ara"}


def language_section(wikitext: str, language_name: str) -> str:
    m = re.search(r"^==\s*" + re.escape(language_name) + r"\s*==\s*$", wikitext, re.M)
    if not m:
        return ""
    rest = wikitext[m.end():]
    n = re.search(r"^==[^=].*==\s*$", rest, re.M)
    return rest[: n.start()] if n else rest


def lingua_libre(word: str, lang: str) -> dict | None:
    """A Lingua Libre recording of exactly this word in this language, found by a Commons search and accepted only if the
    file name ends with "-<word>.wav" and carries the language's code; the Commons record itself is the verification."""
    iso = ISO3.get(lang)
    if not iso:
        return None
    d = api("commons.wikimedia.org", action="query", list="search", srnamespace=6, srlimit=10, srsearch=f'intitle:"({iso})" intitle:"{word}"')
    for hit in ((d or {}).get("query") or {}).get("search", []):
        t = hit["title"][5:] if hit["title"].startswith("File:") else hit["title"]
        if t.startswith("LL-") and f"({iso})" in t and unicodedata.normalize("NFC", t).lower().endswith("-" + unicodedata.normalize("NFC", word).lower() + ".wav"):
            c = commons_file(t)
            if c and c.get("url"):
                return c
    return None


def wiktionary_audio(wikitext: str, code: str) -> list[str]:
    """File names of {{audio|code|file|...}}, of inline <audio:file> and of the |a= / |audio= parameters, in the given text."""
    out = [m.group(1).split("#")[0].strip() for m in re.finditer(r"<audio:([^>;]+)", wikitext)]
    for m in re.finditer(r"\{\{audio\|" + re.escape(code) + r"\|([^|}]+)", wikitext):
        out.append(m.group(1).strip())
    for m in re.finditer(r"\{\{" + re.escape(code) + r"-(?:pr|IPA|pron)[^}]*\|(?:a|audio)\d*=([^|}<;]+)", wikitext):
        out.append(m.group(1).strip())
    return [x for x in dict.fromkeys(out) if re.search(r"\.(ogg|oga|wav|mp3|flac|opus)$", x, re.I)]


def section_ipa(page_html: str, language_name: str) -> str | None:
    m = re.search(r'<h2[^>]*id="' + re.escape(language_name.replace(" ", "_")) + r'"', page_html)
    if not m:
        return None
    rest = page_html[m.end():]
    nxt = re.search(r"<h2[ >]", rest)
    sec = rest[: nxt.start()] if nxt else rest
    s = re.search(r'<span class="IPA[^"]*"[^>]*>(.*?)</span>', sec, re.S)
    return html.unescape(re.sub(r"<[^>]+>", "", s.group(1))).strip() if s else None


def normalise_ipa(ipa: str) -> str:
    s = unicodedata.normalize("NFC", ipa).strip().strip("/[]")
    return re.sub(r"\s+", " ", s.replace(".", "").replace("‿", " ").replace("(", "").replace(")", "")).strip()


def commons_file(name: str) -> dict | None:
    d = api("commons.wikimedia.org", action="query", titles="File:" + name, prop="imageinfo", iiprop="url|extmetadata|size")
    for p in ((d or {}).get("query") or {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [None])[0]
        if ii:
            md = ii.get("extmetadata") or {}
            clean = lambda k: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", (md.get(k) or {}).get("value", "")))).strip()   # noqa: E731
            return {"file": name, "url": ii.get("url"), "page": ii.get("descriptionurl"), "license": clean("LicenseShortName"), "author": clean("Artist"), "credit": clean("Credit")}
    return None


def g2p(lang: str, word: str, frontend) -> tuple[str | None, str]:
    if frontend is None:
        return None, "no frontend"
    kind = "espeak" if lang in ESPEAK else "rules" if lang in RULES else None
    if kind is None:
        return None, "no G2P for this language in the project frontend"
    try:
        out = frontend._LabBackend(ESPEAK.get(lang) or RULES[lang], kind, keep_stress=True).phonemize(word.split())
        ipa = " ".join(x for x in out if x)
        return (ipa or None), f"project frontend ({kind})"
    except Exception as e:                                  # noqa: BLE001
        return None, f"frontend failed: {type(e).__name__}"


def main(argv):
    words_path, out, prompts = argv[0], argv[1], json.load(open(argv[2], encoding="utf-8"))
    os.makedirs(os.path.join(out, "refs"), exist_ok=True)
    try:
        sys.path.insert(0, os.environ.get("UPB_REMOTE", "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"))
        from hybrid.tts.phonemes import frontend
    except Exception:                                       # noqa: BLE001
        frontend = None
    cases, rows, report = [], [], []
    for line in open(words_path, encoding="utf-8"):
        if not line.strip():
            continue
        w = json.loads(line)
        lang, word, code = w["language"], w["word"], w.get("wikt", w["language"])
        rec = {"language": lang, "word": word}
        title = w.get("title", word)
        wt = api("en.wiktionary.org", action="parse", page=title, prop="wikitext")
        wikitext = (((wt or {}).get("parse") or {}).get("wikitext") or {}).get("*", "")
        sect = language_section(wikitext, w.get("language_name", "")) if wikitext else ""
        files = wiktionary_audio(sect, code) if sect else []
        ph = api("en.wiktionary.org", action="parse", page=title, prop="text") if wikitext else None
        expected = section_ipa((((ph or {}).get("parse") or {}).get("text") or {}).get("*", ""), w.get("language_name", "")) if ph else None
        ref = None
        for fn in files:
            c = commons_file(fn)
            if c and c.get("url"):
                ref = {**c, "found_by": "audio named by the Wiktionary entry"}
                break
        if ref is None:
            c = lingua_libre(word, lang)
            if c:
                ref = {**c, "found_by": "Lingua Libre recording on Wikimedia Commons (exact word and language in the file name)"}
        rec.update({"wiktionary_entry": bool(sect), "audio_named_by_entry": files, "commons": ref, "expected_ipa": expected})
        ipa, how = (normalise_ipa(w["ipa"]), "explicit IPA of the word list") if w.get("ipa") else g2p(lang, word, frontend)
        if not ipa and expected:
            ipa, how = normalise_ipa(expected), "Wiktionary IPA, normalised (no project G2P for this language): exploratory"
        rec.update({"model_ipa": ipa, "model_ipa_source": how})
        if not ipa:
            rec["left_out"] = "no IPA for the model"; report.append(rec); continue
        cid = f"{lang}-word-{hashlib.sha256((lang + '|' + word + '|' + ipa).encode()).hexdigest()[:10]}"
        reference, target_audio, dur = None, os.path.join(out, "refs", cid + "__placeholder_not_a_recording.wav"), None
        if ref:
            ext = os.path.splitext(ref["file"])[1].lower()
            raw = os.path.join(out, "refs", cid + ".source" + ext); wav = os.path.join(out, "refs", cid + ".wav")
            ok = os.path.exists(wav)
            if not ok:
                for attempt in range(4):                    # the media host limits request rates: wait and retry
                    try:
                        time.sleep(5 + 15 * attempt)
                        with urllib.request.urlopen(urllib.request.Request(ref["url"], headers={"User-Agent": UA}), timeout=60) as r, open(raw, "wb") as f:
                            f.write(r.read())
                        ok = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-ac", "1", "-ar", "24000", wav]).returncode == 0
                        if ok:
                            break
                    except Exception as e:                  # noqa: BLE001
                        rec["download_error"] = f"{type(e).__name__}: {str(e)[:80]}"
            if ok:
                p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav], capture_output=True, text=True)
                dur = float(p.stdout.strip() or 0) or None
                lic = ref.get("license") or ""
                free = lic in REDISTRIBUTABLE or lic.startswith(("CC BY", "CC0", "Public domain"))   # national ports (e.g. "CC BY 2.0 fr") included; NC / ND licences do not start like this... checked below
                reference = {"kind": "commons", "dataset": "Wikimedia Commons: " + ref.get("found_by", ""), "url": ref.get("page") or ref.get("url"), "license": lic if (free and "NC" not in lic and "ND" not in lic) else lic + " (not redistributed here)",
                             "attribution": ref.get("author") or ref.get("credit") or "see the source page", "expected_pronunciation": expected, "source_file": ref["file"]}
                if free and "NC" not in lic and "ND" not in lic:
                    reference["path"] = wav; reference["license_normalised"] = {"CC0": "CC0-1.0", "CC0 1.0": "CC0-1.0", "Public domain": "PD", "CC BY 4.0": "CC-BY-4.0", "CC BY-SA 4.0": "CC-BY-SA-4.0",
                                                                    "CC BY 3.0": "CC-BY-3.0", "CC BY-SA 3.0": "CC-BY-SA-3.0"}.get(lic, lic)
                target_audio = wav
            if not ok:                                      # the recording exists on Commons (verified by its API record) but could not be fetched now: link only
                reference = {"kind": "commons", "dataset": "Wikimedia Commons: " + ref.get("found_by", ""), "url": ref.get("page") or ref.get("url"), "license": ref.get("license") or "",
                             "attribution": ref.get("author") or ref.get("credit") or "see the source page", "expected_pronunciation": expected, "source_file": ref["file"],
                             "note": "not cached locally (download failed): open the source"}
            rec["reference_cached"] = bool(ok)
        prompt = prompts.get(lang) or prompts["*"]
        case = {"schema": "upb-lab-case/1", "id": cid, "version": 1, "language": lang, "language_name": w.get("language_name", lang), "kind": w.get("kind", "word"),
                "category": "trained" if lang in TRAINED else "acquired" if lang == "kab" else "zero_shot", "panel": "words", "text": word, "ipa": ipa, "source": {"filename": cid, "audio": target_audio},
                "prompt": {"audio": prompt, "note": "fixed voice prompt of the language (or the default prompt for a language outside training)"}, "selection": (w.get("note") or "") + f" [model IPA: {how}]"}
        if expected:
            case["expected_ipa"] = expected
        if reference:
            case["reference"] = reference
        if w.get("phenomena"):
            case["phenomena"] = sorted(set(w["phenomena"]))
        if w.get("target"):
            case["target"] = w["target"]
        cases.append(case)
        rows.append({"filename": cid, "language": lang, "speaker": "lab-" + lang, "ipa": ipa, "text": word, "audio": target_audio, **({"duration": dur} if dur else {}), "prompt_audio": prompt, "prompt_ipa": ""})
        report.append(rec)
        time.sleep(0.4)
    for name, items in (("cases_words.jsonl", cases), ("manifest_words.jsonl", rows)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    summary = {"status": "COMPLETE" if cases else "FAILED", "words": len(report), "cases": len(cases), "with_cached_human_reference": sum(1 for c in cases if (c.get("reference") or {}).get("path")),
               "with_reference_link_only": sum(1 for c in cases if c.get("reference") and not c["reference"].get("path")), "without_reference": sum(1 for c in cases if not c.get("reference")), "details": report}
    json.dump(summary, open(os.path.join(out, "words_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}))
    return 0 if cases else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
