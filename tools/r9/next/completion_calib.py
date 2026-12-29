#!/usr/bin/env python3
"""Calibration controls for CONTENT COMPLETION, kept apart from phonetic correctness and from acoustic termination.
CPU, worker only (loads the phone recogniser). Generic completion assessment belongs in STIT: this file only RUNS
STIT's existing tail verifier (stit.ctc_tail.verify: the posterior over "the audio holds the first k expected
phones") on controls with a known answer, so that a completion rule can be chosen on evidence instead of on the
exact recognition of the last phone. Candidate to move to STIT with its fixtures once the numbers are read.

Controls, all made from REAL recordings of the evaluation manifest (text known, audio complete by construction):
  complete        the recording as it is
  cut_30          the audio cut where 70 % of the expected phones have been aligned (the last 30 % never spoken)
  cut_last        the audio cut just before the last expected phone (exactly one phone missing)
  wrong_final     the complete audio, scored against a reference whose LAST phone is replaced by another phone:
                  the content is complete, the final phone is "mispronounced" with respect to the reference
  babble_tail     complete audio followed by 4 s of speech from ANOTHER recording (what a head-silenced dump holds
                  after the content), scored on the whole
  cut_30_babble   cut_30 followed by the same 4 s: truncated content hidden under later speech
Per item and control: p_complete, P(at least 2 phones missing), expected missing, k_hat / L, fit — STIT's own fields.
Summary per control: share judged complete under each candidate rule:
  exact      k_hat == L                        (every phone, the strict rule)
  tolerant   P(>= 2 missing) < 0.5             (STIT's verdict: a single doubtful phone does not make a cut)
  coverage   k_hat / L >= 0.9
A usable completion rule calls `complete` and `wrong_final` complete and `cut_30` not; `cut_last` shows what one
missing phone looks like under each rule; the two babble controls show whether later speech fakes completion.
usage: completion_calib.py MANIFEST.jsonl OUT.json [--language kab] [--limit 200]"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

CONTROLS = ("complete", "cut_30", "cut_last", "wrong_final", "babble_tail", "cut_30_babble")
RULES = {"exact": lambda r: r["k_hat"] == r["L"], "tolerant": lambda r: r["p_missing_ge_m"] < 0.5, "coverage": lambda r: r["k_hat"] / r["L"] >= 0.9}


def summarise(rows: list[dict]) -> dict:
    """rows: {"control", "status", "k_hat", "L", "p_missing_ge_m"} -> per control: items measured and the share judged
    complete under each rule (pure)."""
    out = {}
    for c in CONTROLS:
        rs = [r for r in rows if r["control"] == c]
        ok = [r for r in rs if r.get("status") == "MEASURED"]
        out[c] = {"items": len(rs), "measured": len(ok), **{name: (None if not ok else round(sum(bool(f(r)) for r in ok) / len(ok), 4)) for name, f in RULES.items()}}
    return out


def phone_frame(vit: list, index: int):
    """First frame of expected phone `index` in a Viterbi state path (label position per frame, -1 = blank)."""
    return next((t for t, s in enumerate(vit) if s == index), None)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    man, out_p = argv[0], argv[1]
    lang = argv[argv.index("--language") + 1] if "--language" in argv else "kab"
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 200
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq")); sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, verify, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False); torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    same = {voc[k]: voc[v] for k, v in NEUTRAL.items() if k in voc and v in voc}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc); model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    def logp(x):
        lp = torch.log_softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy().copy()
        for member, canon in same.items():
            lp[:, canon] = np.logaddexp(lp[:, canon], lp[:, member]); lp[:, member] = -1e9
        return lp

    def read(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
    rows_in = [r for r in (json.loads(x) for x in open(man, encoding="utf-8") if x.strip()) if r.get("language") == lang and os.path.isfile(r.get("audio", ""))][:limit]
    rows, skipped = [], 0
    others = [read(r["audio"])[:64000] for r in rows_in[:8]]            # 4 s of other speech, a different recording for each item
    for n, r in enumerate(rows_in):
        ids, _, _ = to_ids([p for w in r["ipa"].split() for p in expected_phones(w)], voc, neutral=True)
        if ids is None or len(ids) < 6:
            skipped += 1; continue
        x = read(r["audio"]); lp = logp(x)
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            skipped += 1; continue
        f30, flast = phone_frame(vit, int(0.7 * len(ids))), phone_frame(vit, len(ids) - 1)
        if f30 is None or flast is None or f30 < 10:
            skipped += 1; continue
        wrong = list(ids); wrong[-1] = next(v for v in sorted(set(voc.values())) if v not in (blank, ids[-1], ids[-2]) and v not in same)
        tail = others[(n + 1) % len(others)]
        cut30 = x[:f30 * 320]
        cases = {"complete": (lp, ids), "cut_30": (lp[:f30], ids), "cut_last": (lp[:flast], ids), "wrong_final": (lp, wrong),
                 "babble_tail": (logp(np.concatenate([x, tail])), ids), "cut_30_babble": (logp(np.concatenate([cut30, tail])), ids)}
        for name, (l, t) in cases.items():
            v = verify(l, t, blank)
            rows.append({"filename": r["filename"], "control": name, "status": v.get("status"), "L": v.get("L"), "T": v.get("T"), "k_hat": v.get("k_hat"),
                         "p_complete": v.get("p_complete"), "p_missing_ge_m": v.get("p_missing_ge_m"), "expected_missing": v.get("expected_missing"), "fit": v.get("fit")})
    body = {"schema": "upb-completion-calibration/1", "manifest": man, "language": lang, "items": len(rows_in), "skipped": skipped, "rules": {"exact": "k_hat == L", "tolerant": "P(>= 2 missing) < 0.5", "coverage": "k_hat / L >= 0.9"},
            "summary": summarise(rows), "rows": rows}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    os.replace(out_p + ".tmp", out_p)
    print(json.dumps({"items": len(rows_in), "skipped": skipped, "summary": body["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
