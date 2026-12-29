#!/usr/bin/env python3
"""C2 shootout label builder (worker-side): XLSR CTC forced alignment of
reference rows -> per-latent-frame remaining-content/word fractions.

Pipeline per row (fail-closed; rejected rows are listed, never repaired):
  phones per word (STIT phonetics.segment) -> map_phones (unmapped => reject)
  -> viterbi_states(full targets) (None => reject)
  -> token states mapped to phone indices via owner[]
  -> upbn.progress_labels (incomplete/non-monotone => reject).

usage (worker): build_progress_labels.py MANIFEST.jsonl OUT.jsonl
MANIFEST rows need: filename, audio, ipa, language.
"""
import glob, importlib.util, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
from stit.ctc_tail import map_phones, viterbi_states
from stit.phonetics import segment
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

torch.set_grad_enabled(False); torch.set_num_threads(4)
spec = importlib.util.spec_from_file_location("progress_labels", "/home/gabriele/upb-runtime/staging-night28/progress_labels.py")
pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)

home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))))
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

man_path, out_path = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(man_path) if l.strip()]
stats = Counter(); rejects = []
with open(out_path, "w") as out:
    for r in rows:
        fn = r["filename"]
        words = [segment(w) for w in (r.get("ipa") or "").split()]
        phones = [p for w in words for p in w]
        phone_word = [i for i, w in enumerate(words) for _ in w]
        if not phones:
            stats["reject_empty_phones"] += 1; rejects.append((fn, "empty_phones")); continue
        mp = map_phones(phones, vocab)
        if mp["unmapped"]:
            stats["reject_unmapped"] += 1; rejects.append((fn, "unmapped:" + ",".join(mp["unmapped"][:4]))); continue
        x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
        x = x.mean(1)
        y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
        logits = model(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
        lp = torch.log_softmax(logits.float(), dim=-1).numpy()
        st_tok = viterbi_states(lp, mp["ids"], blank)
        if st_tok is None:
            stats["reject_viterbi_none"] += 1; rejects.append((fn, "viterbi_none")); continue
        st_phone = [mp["owner"][s] if s >= 0 else -1 for s in st_tok]
        try:
            rem = pl.remaining_fraction(st_phone, len(phones))
            remw = pl.word_remaining(st_phone, phone_word)
        except ValueError as e:
            stats["reject_labels"] += 1; rejects.append((fn, f"labels:{e}")); continue
        stats["aligned"] += 1
        out.write(json.dumps({"filename": fn, "language": r.get("language"),
                              "n_phones": len(phones), "n_words": len(words),
                              "n_latent_frames": int(len(rem)),
                              "remaining_phone": [round(float(v), 4) for v in rem],
                              "remaining_word": [round(float(v), 4) for v in remw]}) + "\n")
print(json.dumps({"total": len(rows), "stats": dict(stats),
                  "rejects_sample": rejects[:12]}, indent=1))
