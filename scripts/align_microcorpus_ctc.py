#!/usr/bin/env python3
"""Constrained CTC alignment for the existing ES/IT microcorpus.

The transcript-derived IPA is only the requested label sequence. Boundaries
come from an independently pretrained phone CTC model. Unknown tokens,
low-score paths and missing phones are retained as INVALID rather than turned
into training supervision.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
DATA = ROOT / "datasets/microcorpus/selection.json"
OUT = Path(os.environ.get("UPB_OUT", str(ROOT / "artifacts/microcorpus_ctc_alignment")))
MODEL_NAME = os.environ.get("UPB_CTC_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")
SR = 16000


def read_audio(path):
    path = str(path).replace("/root/upb-remote", str(ROOT))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype("float32")
    return np.asarray(x, dtype="float32")


def align(logits, tokens, processor, ratio_s):
    vocab = processor.tokenizer
    ids = [int(vocab.convert_tokens_to_ids(t)) for t in tokens]
    if any(i == vocab.unk_token_id for i in ids):
        return {"status": "INVALID", "reason": "unknown_token", "tokens": tokens}
    blank = int(vocab.pad_token_id)
    logp = torch.log_softmax(logits, dim=-1)
    ext = [blank]
    for i in ids:
        ext.extend([i, blank])
    t_len, s_len = logp.shape[0], len(ext)
    if t_len < len(tokens):
        return {"status": "INVALID", "reason": "too_few_ctc_frames", "frames": t_len, "tokens": tokens}
    neg = -1e9
    dp = torch.full((t_len, s_len), neg)
    bp = torch.full((t_len, s_len), -1, dtype=torch.long)
    dp[0, 0] = logp[0, blank]
    if s_len > 1:
        dp[0, 1] = logp[0, ext[1]]
    for t in range(1, t_len):
        for s in range(s_len):
            choices = [(dp[t - 1, s], s)]
            if s > 0:
                choices.append((dp[t - 1, s - 1], s - 1))
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                choices.append((dp[t - 1, s - 2], s - 2))
            value, previous = max(choices, key=lambda item: float(item[0]))
            dp[t, s] = value + logp[t, ext[s]]
            bp[t, s] = previous
    end = max((s_len - 1, s_len - 2), key=lambda s: float(dp[-1, s]))
    states = []
    state = end
    for t in range(t_len - 1, -1, -1):
        states.append(state)
        state = int(bp[t, state]) if t else 0
    states.reverse()
    spans = []
    for i, token in enumerate(tokens):
        target_state = 2 * i + 1
        positions = [t for t, current in enumerate(states) if current == target_state]
        if not positions:
            return {"status": "INVALID", "reason": "missing_phone", "tokens": tokens, "score": float(dp[-1, end] / max(1, t_len))}
        spans.append({"token": token, "start_s": min(positions) * ratio_s, "end_s": (max(positions) + 1) * ratio_s, "frames": len(positions)})
    score = float(dp[-1, end] / max(1, t_len))
    return {"status": "OK" if score > -8.0 else "INVALID", "score": score, "frames": t_len, "spans": spans, "tokens": tokens}


def phone_tokens(ipa, processor):
    """Segment word-level espeak IPA using the CTC vocab, never G2P timing."""
    vocab = set(processor.tokenizer.get_vocab())
    vocab -= {"<s>", "</s>", "<pad>", "<unk>"}
    pieces = []
    for word in ipa.replace("\u200d", "").strip().rstrip(".").split():
        word = word.replace("ˈ", "").replace("ˌ", "")
        pos = 0
        while pos < len(word):
            matches = [token for token in vocab if word.startswith(token, pos) and token not in {".", "?"}]
            if not matches:
                return None, {"word": word, "offset": pos, "remaining": word[pos:]}
            token = max(matches, key=len)
            pieces.append(token)
            pos += len(token)
    return pieces, None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(DATA.read_text())["rows"]
    selected = []
    for language, predicate in (("es", lambda r: r.get("n_r", 0) > 0 or r.get("n_tap", 0) > 0), ("it", lambda r: "ː" in r.get("ipa", ""))):
        selected.extend([r for r in rows if r["language"] == language and predicate(r)][:10])
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).to("cuda").eval()
    ratio_s = float(model.config.inputs_to_logits_ratio) / SR
    records = []
    with torch.no_grad():
        for row in selected:
            normalized = row["ipa"].replace("\u200d", "").strip().rstrip(".")
            tokens, token_error = phone_tokens(normalized, processor)
            audio = read_audio(row["audio"])
            inputs = processor(audio, sampling_rate=SR, return_tensors="pt").input_values.to("cuda")
            logits = model(inputs).logits[0].float().cpu()
            result = {"status": "INVALID", "reason": "unrepresentable_ipa", "token_error": token_error, "tokens": []} if token_error else align(logits, tokens, processor, ratio_s)
            target_spans = [s for s in result.get("spans", []) if s["token"] in {"r", "ɾ", "rʲ", "ɽ", "ː", "tː", "kː"}]
            records.append({"language": row["language"], "speaker": row["speaker"], "filename": row["filename"], "transcript": row["transcript_original"], "ipa": row["ipa"], "audio": str(row["audio"]).replace("/root/upb-remote", str(ROOT)), "target_counts": {"r": row.get("n_r", 0), "tap": row.get("n_tap", 0)}, "alignment": result, "target_spans": target_spans})
    result = {"status": "COMPLETE_EXPLORATORY", "model": MODEL_NAME, "items": len(records), "ok": sum(r["alignment"].get("status") == "OK" for r in records), "ratio_s": ratio_s, "records": records, "interpretation": "Independent phone-CTC alignment attempt; labels originate from transcript IPA and alignment confidence is not phonetic ground truth. INVALID cases are excluded from any future training denominator."}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"items": len(records), "ok": result["ok"], "invalid": len(records) - result["ok"], "ratio_s": ratio_s}, indent=2))


if __name__ == "__main__":
    main()
