"""Gate v2.1 content span: first / last frame in which the gates' CTC phone recogniser (wav2vec2-xlsr-53-espeak-cv-ft,
the model of score_recognition / listening_pack; loaded and run the same way) emits a non-blank phone token.
span(x, sr) -> (start_s, end_s, n_phone_frames); (None, None, 0) when nothing is emitted."""
from pathlib import Path
import json
import numpy as np
E = Path.home() / "upb-remote-evacuation-20261129"
_M = {}
def _load():
    if not _M:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        d = sorted((E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots").glob("*"))[0]
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        _M.update(torch=torch, ext=Wav2Vec2FeatureExtractor.from_pretrained(d), model=Wav2Vec2ForCTC.from_pretrained(d).eval(),
                  skip={int(v) for k, v in vocab.items() if k.startswith("<") or k == "|"}, model_dir=str(d))
    return _M
def span(x, sr):
    from scipy.signal import resample_poly
    M = _load(); x = np.asarray(x, dtype=np.float32).reshape(-1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    if x.size < 400:
        return None, None, 0
    with M["torch"].no_grad():
        ids = M["model"](M["ext"](x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].argmax(-1).tolist()
    step = len(x) / 16000 / max(1, len(ids)); nz = [i for i, t in enumerate(ids) if t not in M["skip"]]
    if not nz:
        return None, None, 0
    return nz[0] * step, (nz[-1] + 1) * step, len(nz)
