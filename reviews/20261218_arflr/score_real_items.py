#!/usr/bin/env python3
"""Auxiliary per-item real-speech hypotheses for the ar floor screen.

Reuses score_recognition.py's OWN load_recogniser (same CTC model loading,
greedy CTC decode, phone_string reduction) by importing that module; computes
edit_distance via upb_iface.metrics. The authoritative pooled/mean floor is
the unmodified scorer's real_speech_floor (separate run); this script's
aggregates MUST reproduce it exactly on the same row set (cross-check).
It exists only because score_recognition.py does not emit per-reference
items, which the tier/per-speaker breakdowns require.
Usage: score_real_items.py SELECTED.jsonl CTC_DIR OUT.jsonl
"""
import importlib.util
import json
import sys
from pathlib import Path

SCORE_PY = Path.home() / "fable-upb-staging/fable-experiments/bin/score_recognition.py"


def main():
    sel_path, ctc_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    spec = importlib.util.spec_from_file_location("score_recognition_arflr", SCORE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from upb_iface.ipa import phone_string
    from upb_iface.metrics import edit_distance

    transcribe = mod.load_recogniser(ctc_dir, "cpu")
    rows = [json.loads(l) for l in sel_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = []
    for r in rows:
        ref = phone_string(r["ipa"])
        hyp = transcribe(Path(r["audio"]))
        ed = edit_distance(ref, hyp)
        items.append({"filename": r["filename"], "speaker": r["speaker"], "language": r["language"],
                      "duration_s": r.get("duration"), "vowels": r.get("vowels"),
                      "n_vowel_guess": r.get("n_vowel_guess"),
                      "article_unresolved": r.get("article_unresolved"),
                      "any_guess_flag": any("guess" in f for w in (r.get("ipa_flags") or []) for f in (w if isinstance(w, list) else [w])),
                      "has_vowel_guess": any(f == "vowel_guess" for w in (r.get("ipa_flags") or []) for f in (w if isinstance(w, list) else [w])),
                      "ref": "".join(ref), "hyp": "".join(hyp), "edits": ed, "ref_len": len(ref),
                      "per_utt": ed / max(1, len(ref)), "ipa": r["ipa"], "audio": r["audio"]})
        print(f"{r['filename']} edits={ed} ref_len={len(ref)}", flush=True)
    out_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
    print(json.dumps({"n": len(items)}))


if __name__ == "__main__":
    main()
