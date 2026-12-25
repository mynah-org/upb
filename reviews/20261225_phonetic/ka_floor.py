"""Georgian PER floor + representability under the pinned recognizer.

Pinned recognizer: facebook/wav2vec2-xlsr-53-espeak-cv-ft snapshot
2c733782da5604684829819a5eb744c193fe9398 (the UPB CTC pin).
Receipt: KA-GATE/receipt_v1.json eval rows (100, ejective-bearing).

Outputs, honestly separated:
- representable: every ref phone in vocab (or NEUTRAL) -> expected FAIL for
  ejectives (vocab has no ʼ tokens; verified on worker).
- strict PER: only computable on rows whose ref is fully representable
  (expected: none of the ejective eval rows) -> reported as unmeasurable if 0.
- collapse PER: ref ejectives mapped to plain twins (pʼ->p etc.) before
  scoring; labelled collapse-PER, NOT the prereg floor. Informative about
  recognizer access to ka segmental content modulo the laryngeal mark.

Gate reading (PREREG_DRAFT section 9.1/9.2): floor unmeasured via pinned
recognizer => PER leg void; training requires the hidden-probe leg instead.
Usage: ka_floor.py <receipt_v1.json> <ka_gate_root> <out.json>
"""
import json
import os
import sys
from pathlib import Path

EJ2PLAIN = {"pʼ": "p", "tʼ": "t", "kʼ": "k", "qʼ": "k", "tsʼ": "ts", "tʃʼ": "tʃ"}


def edit(a, b):
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]


def main():
    receipt_p, root, out_p = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    ctc = next(Path(d) for d in sorted(home.joinpath(
        "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
        "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots").glob("*"))
        if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items()
           if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval()
    id2tok = {v: k for k, v in voc.items()}
    blank = int(vocab.get("<pad>", 0))

    rec = json.loads(Path(receipt_p).read_text(encoding="utf-8"))
    manifest = rec["manifest"]
    rows = rec["eval"]
    ejective_phones = sorted({p for r in rows
                                for p in r["ipa_letter_route"].split()
                                if p in EJ2PLAIN})
    representable = {p: (p in voc or p.replace("ː", "") in NEUTRAL)
                     for p in ejective_phones}
    print("representable:", representable, flush=True)

    def read(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def decode_ids(x):
        logits = model(fx(x, sampling_rate=16000,
                          return_tensors="pt").input_values).logits[0]
        ids = logits.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != blank and i in id2tok:
                out.append(id2tok[i])
            prev = i
        return out

    strict_err = strict_ref = 0
    strict_rows = 0
    coll_err = coll_ref = 0
    per_rows = []
    for r in rows:
        wav = root / "audio" / r["split"].replace(".tsv", "") / r["wav"]
        if not wav.exists():
            continue
        ref = r["ipa_letter_route"].split()
        hyp = decode_ids(read(str(wav)))
        ids_strict, _, _ = to_ids(ref, voc, neutral=True)
        if ids_strict is not None:
            strict_rows += 1
            strict_err += edit(ref, hyp)
            strict_ref += len(ref)
        ref_coll = [EJ2PLAIN.get(p, p) for p in ref]
        e = edit(ref_coll, hyp)
        coll_err += e
        coll_ref += len(ref_coll)
        per_rows.append({"id": r["id"], "ref_n": len(ref),
                         "collapse_err": e, "ejectives": r["ejectives"]})
        print(f"row {r['id']} ref={len(ref)} coll_err={e}", flush=True)
    body = {
        "schema": "upb-ka-floor/1",
        "recognizer_snapshot": ctc.name,
        "representable_ejectives": representable,
        "strict": {"rows_measurable": strict_rows,
                   "per": (strict_err / strict_ref) if strict_ref else None},
        "collapse": {"rows": len(per_rows), "per": coll_err / max(coll_ref, 1),
                     "err": coll_err, "ref": coll_ref,
                     "note": "ejective refs collapsed to plain twins; NOT the "
                             "prereg floor"},
        "manifest": {k: manifest[k] for k in
                     ("rows_total", "donor_n", "eval_n", "census")},
        "rows": per_rows,
    }
    Path(out_p).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print("STRICT measurable rows:", strict_rows)
    print("COLLAPSE PER:", body["collapse"]["per"])


if __name__ == "__main__":
    main()
