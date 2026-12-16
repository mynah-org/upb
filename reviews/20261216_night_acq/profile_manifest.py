#!/usr/bin/env python3
"""Cheap manifest profiler for the 2026-12-16 night acquisition inventory.

Reads JSONL manifests only (no audio). Two schemas:
  upb   : fields filename/audio/ipa/language/duration/speaker (+ optional text)
  v3a   : fields path/duration/transcript (+ transcript_orig); filter by
          path substring, speaker = first field of basename, IPA = transcript
Usage (via worker cpu.sh reading stdin):  cpu.sh - MODE PATH [LANG_OR_SUBSTR]
  MODE=upb  LANG_OR_SUBSTR = language code or '-' for all
  MODE=v3a  LANG_OR_SUBSTR = path substring
Output: one JSON object on stdout.
IPA inventory: raw character counts over the IPA strings (not a segmenter;
combining marks counted as characters) plus targeted substring counts.
"""
import json, sys, collections, hashlib, os

TARGETS = {
    # substring counts in IPA (e.g. affricates, length, stress, rhotics)
    "stress_primary": "ˈ", "stress_secondary": "ˌ", "length": "ː",
    "r_trill": "r", "tap_flap": "ɾ", "retroflex_stop_t": "ʈ", "retroflex_stop_d": "ɖ",
    "retroflex_nasal": "ɳ", "retroflex_lateral": "ɭ", "retroflex_approx": "ɻ",
    "pharyngeal_h": "ħ", "pharyngeal_voiced": "ʕ", "uvular_stop": "q",
    "emphatic_s": "sˤ", "emphatic_z": "zˤ", "emphatic_dh": "ðˤ", "emphatic_t": "tˤ",
    "ich_laut_c": "ç", "ach_laut_x": "x", "velar_fricative_gamma": "ɣ",
    "front_round_y": "y", "front_round_o": "ø", "front_round_oe": "œ",
    "front_round_yy": "ʏ", "front_round_ue": "œ",  # dup key guard below
    "nasal_vowel_a": "ã", "nasal_vowel_e": "ẽ", "nasal_vowel_i": "ĩ",
    "nasal_vowel_o": "õ", "nasal_vowel_u": "ũ",
    "breathy_h": "ʱ", "aspirated": "ʰ", "ejective": "ʼ", "palatal_j": "ʲ",
    "labialized_w": "ʷ", "nasalized": "̃", "geminate_t": "tː", "geminate_k": "kː",
    "affricate_tsh": "tʃ", "affricate_dzh": "dʒ", "affricate_ts": "ts",
    "palatal_nasal": "ɲ", "palatal_lateral": "ʎ", "velar_nasal": "ŋ",
    "voiced_uvular_fric": "ʁ", "voiceless_uvular_fric": "χ",
    "schwa": "ə", "centralized_a": "ɐ", "close_back_unround": "ɯ",
    "open_o": "ɒ", "vowel_e_glottal": "ʔ",
}
TARGETS.pop("front_round_ue")

def profile_upb(rows, lang):
    sel = [r for r in rows if lang == "-" or r.get("language") == lang]
    return sel

def main():
    mode, path = sys.argv[1], sys.argv[2]
    filt = sys.argv[3] if len(sys.argv) > 3 else "-"
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    out = {"path": path, "mode": mode, "filter": filt, "file_rows": len(rows), "sha256": sha}
    ipa_list, durs, speakers, langs = [], [], set(), collections.Counter()
    audio_paths, texts = set(), []
    missing_audio = 0
    norm = []
    for r in rows:
        if mode == "v3a":
            if filt != "-" and filt not in r.get("path", ""):
                continue
            name = os.path.splitext(os.path.basename(r["path"]))[0]
            nr = {"filename": name, "audio": r["path"], "ipa": r.get("transcript", ""),
                  "duration": float(r.get("duration") or 0), "speaker": name.split("_")[0],
                  "language": filt, "text": r.get("transcript_orig", "")}
        else:
            if filt != "-" and r.get("language") != filt:
                continue
            nr = r
        norm.append(nr)
        langs[nr.get("language")] += 1
        if nr.get("speaker"): speakers.add(nr["speaker"])
        if nr.get("duration"): durs.append(float(nr["duration"]))
        if nr.get("ipa"): ipa_list.append(nr["ipa"])
        if nr.get("audio"): audio_paths.add(nr["audio"])
        if nr.get("text"): texts.append(nr["text"])
    out["rows"] = len(norm)
    out["languages"] = dict(langs)
    out["hours_sum_duration"] = round(sum(durs) / 3600.0, 3)
    out["duration_n"] = len(durs)
    if durs:
        s = sorted(durs); n = len(s)
        out["duration_q05_q50_q95"] = [round(s[int(0.05*n)],2), round(s[n//2],2), round(s[min(n-1,int(0.95*n))],2)]
        out["duration_le2s"] = sum(1 for d in durs if d < 2.0)
        out["duration_gt20s"] = sum(1 for d in durs if d > 20.0)
        out["duration_2_20s"] = sum(1 for d in durs if 2.0 <= d <= 20.0)
    out["speakers_distinct_field"] = len(speakers)
    out["unique_audio_paths"] = len(audio_paths)
    out["ipa_rows"] = len(ipa_list)
    out["text_rows"] = len(texts)
    blob = " ".join(ipa_list)
    out["ipa_chars"] = len(blob)
    out["ipa_distinct_chars"] = len(set(blob.replace(" ", "")))
    out["targets"] = {k: blob.count(v) for k, v in TARGETS.items()}
    # punctuation in text sample (all rows, cheap on manifest text)
    if texts:
        punct = collections.Counter(ch for t in texts for ch in t if not ch.isalnum() and ch != " ")
        out["text_punct_top"] = punct.most_common(12)
        out["text_sample"] = texts[:2]
    out["ipa_sample"] = ipa_list[:2]
    if mode == "v3a":
        # build_dose.py admissibility: audio file exists on this worker
        miss = sum(1 for r in norm if not os.path.isfile(r["audio"]))
        out["audio_missing_on_this_worker"] = miss
        out["audio_present_on_this_worker"] = len(norm) - miss
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
