#!/usr/bin/env python3
"""Extra realisation-check sources (CPU), referenced read-only, never copied, never training rows:
FLEURS ar_eg train (raw tsv text; 16 kHz wavs of the earlier AR-A1 prep under ~/disk/ft-audio/ar_a1/fleurs), FLEURS
ar_eg test and MASC test clean (normalised text of the AR-A2 eval manifests: no tashkeel, hamza folded; consonant
letters intact). Speaker: FLEURS unknown; MASC = YouTube video id (NOT a speaker). -> OUT/pool_extra.jsonl
usage: ar_build_extra.py OUT_DIR"""
import json, sys
from pathlib import Path
HOME = Path.home()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HOME / "stit-integration/src")]
import ar_g2p as G
from ar_build import check_flags
import soundfile as sf
out = Path(sys.argv[1])
rows, st = [], {}
def add(name, wav, text, spk, src, gender="", accent=""):
    g = G.sentence(text)
    if g is None:
        st[src + "_g2p_rejected"] = st.get(src + "_g2p_rejected", 0) + 1
        return
    if not Path(wav).exists():
        st[src + "_audio_absent"] = st.get(src + "_audio_absent", 0) + 1
        return
    info = sf.info(str(wav))
    ok = check_flags(g["ipa"], g["ipa_flags"])
    rows.append({"filename": name, "audio": str(wav), "ipa": g["ipa"], "language": "ar", "speaker": spk,
                 "duration": round(info.duration, 3), "text": text, "ipa_g2p": g["ipa"], "spelling": " ".join(g["words"]),
                 "ipa_flags": g["ipa_flags"] if ok else None, "sample_rate": info.samplerate, "source": src,
                 "vowels": g["vowels"], "n_vowel_guess": g["n_vowel_guess"], "gender": gender, "accent": accent})
    st[src + "_kept"] = st.get(src + "_kept", 0) + 1
for line in open(HOME / "ft/data/ar_a1/fleurs_ar_eg_train.tsv", encoding="utf-8"):
    c = line.rstrip("\n").split("\t")
    if len(c) >= 7:
        add(f"fleurs_ar_eg_train_{Path(c[1]).stem}", HOME / "disk/ft-audio/ar_a1/fleurs" / f"train_{c[1]}", c[2],
            "unknown-fleurs", "fleurs-ar_eg-train", c[6], "Egypt (FLEURS ar_eg locale)")
for line in open(HOME / "ft/mix/ar2/eval_fleurs_test_ar.json", encoding="utf-8"):
    r = json.loads(line)
    add("fleurs_ar_eg_test_" + Path(r["audio_filepath"]).stem.replace("fleurs_test_", ""), r["audio_filepath"], r["text"],
        "unknown-fleurs", "fleurs-ar_eg-test", "", "Egypt (FLEURS ar_eg locale)")
for line in open(HOME / "ft/mix/ar2/eval_masc_c_ar.json", encoding="utf-8"):
    r = json.loads(line)
    add("masc_test_c_" + Path(r["audio_filepath"]).stem, r["audio_filepath"], r["text"], "masc-video-" + r["speaker"],
        "masc-test-clean", "", "multi-dialect, unlabelled (YouTube)")
with open(out / "pool_extra.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(st))
