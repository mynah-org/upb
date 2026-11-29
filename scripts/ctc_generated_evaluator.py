#!/usr/bin/env python3
"""Track A: calibrate a CTC phoneme evaluator on real/Mimi Beja speech.

Real phone tiers are used only for calibration. Generated files are aligned to
their requested IPA sequence with CTC Viterbi; reference timestamps are never
copied to generated audio. Low-confidence or missing-phone alignments are
reported INVALID rather than silently counted.
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

sys.path.insert(0, os.environ.get("UPB_POCKET", "/root/upb-pocket-tts"))
from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import init_states

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
DATA = Path(os.environ.get("UPB_CTC_DATA", str(ROOT / "datasets/doreco_beja_quantity")))
MODEL_DIR = Path(os.environ.get("UPB_MODEL_DIR", str(ROOT / "hf_v3")))
OUT = ROOT / "artifacts/phase8_ctc_evaluator"
SR = 24000
CTC_SR = 16000
CTC_NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
SHORT_IPA = os.environ.get("UPB_CTC_SHORT_IPA", "a")
LONG_IPA = os.environ.get("UPB_CTC_LONG_IPA", "aː")
OUT = Path(os.environ.get("UPB_CTC_OUT", str(ROOT / "artifacts/phase8_ctc_evaluator")))


def read(path, target_sr=CTC_SR):
    path = str(path).replace("/root/upb-remote", str(ROOT))
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    if sr != target_sr: x = resample_poly(x, target_sr, sr).astype("float32")
    return np.asarray(x, dtype="float32")


class Evaluator:
    def __init__(self):
        self.processor = Wav2Vec2Processor.from_pretrained(CTC_NAME)
        self.model = Wav2Vec2ForCTC.from_pretrained(CTC_NAME).to("cuda").eval()
        self.blank = int(self.processor.tokenizer.pad_token_id)
        self.ratio_s = float(self.model.config.inputs_to_logits_ratio) / CTC_SR
        self.id_to_token = {int(v): k for k, v in self.processor.tokenizer.get_vocab().items()}

    @torch.no_grad()
    def logits(self, path):
        x = read(path)
        inp = self.processor(x, sampling_rate=CTC_SR, return_tensors="pt").input_values.to("cuda")
        return self.model(inp).logits[0].float().cpu(), len(x) / CTC_SR

    def token_id(self, token):
        return int(self.processor.tokenizer.convert_tokens_to_ids(token))

    def labels_in_span(self, logits, start_s, end_s, expected):
        ids = logits.argmax(-1).numpy()
        lo = max(0, int(math.floor(start_s / self.ratio_s)))
        hi = min(len(ids), max(lo + 1, int(math.ceil(end_s / self.ratio_s))))
        tokens = [self.id_to_token.get(int(x), "<unk>") for x in ids[lo:hi]]
        return {"frames": hi - lo, "tokens": tokens, "expected": expected, "expected_fraction": float(sum(t == expected for t in tokens) / max(1, len(tokens))), "active_fraction": float(sum(t in {SHORT_IPA, LONG_IPA} for t in tokens) / max(1, len(tokens))), "long_fraction": float(sum(t == LONG_IPA for t in tokens) / max(1, len(tokens))), "short_fraction": float(sum(t == SHORT_IPA for t in tokens) / max(1, len(tokens)))}

    def forced_align(self, logits, tokens):
        ids = [self.token_id(t) for t in tokens]
        if any(x == self.processor.tokenizer.unk_token_id for x in ids):
            return {"status": "INVALID", "reason": "unknown_token", "tokens": tokens}
        logp = torch.log_softmax(logits, dim=-1)
        ext = [self.blank]
        for token_id in ids: ext.extend([token_id, self.blank])
        t_len, s_len = logp.shape[0], len(ext)
        neg = -1e9
        dp = torch.full((t_len, s_len), neg)
        bp = torch.full((t_len, s_len), -1, dtype=torch.long)
        dp[0, 0] = logp[0, self.blank]
        if s_len > 1: dp[0, 1] = logp[0, ext[1]]
        for t in range(1, t_len):
            for s in range(s_len):
                choices = [(dp[t - 1, s], s)]
                if s > 0: choices.append((dp[t - 1, s - 1], s - 1))
                if s > 1 and ext[s] != self.blank and ext[s] != ext[s - 2]: choices.append((dp[t - 1, s - 2], s - 2))
                val, prev = max(choices, key=lambda z: float(z[0]))
                dp[t, s] = val + logp[t, ext[s]]; bp[t, s] = prev
        end = max((s_len - 1, s_len - 2), key=lambda s: float(dp[-1, s]))
        states = []
        s = end
        for t in range(t_len - 1, -1, -1):
            states.append(s); s = int(bp[t, s]) if t else 0
        states.reverse()
        spans = []
        for i, token in enumerate(tokens):
            state = 2 * i + 1
            idx = [t for t, x in enumerate(states) if x == state]
            if not idx: return {"status": "INVALID", "reason": "missing_phone", "tokens": tokens, "score": float(dp[-1, end] / max(1, t_len))}
            spans.append({"token": token, "start_s": min(idx) * self.ratio_s, "end_s": (max(idx) + 1) * self.ratio_s, "frames": len(idx)})
        score = float(dp[-1, end] / max(1, t_len))
        return {"status": "OK" if score > -8.0 else "INVALID", "score": score, "spans": spans, "tokens": tokens}


def mimi_reconstruct(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    if sr != SR: x = resample_poly(x, SR, sr).astype("float32")
    return x.astype("float32")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (DATA / "metadata.jsonl").read_text().splitlines()]
    items = []
    for speaker in sorted({r["speaker"] for r in rows}):
        for typ in ("short", "long"):
            pool = [r for r in rows if r["speaker"] == speaker and any(t["type"] == typ for t in r["targets"])]
            for row in pool[:20]:
                target = next(t for t in row["targets"] if t["type"] == typ)
                items.append({"row": row, "target": target})
    evaluator = Evaluator()
    # Load Mimi once and create reconstructions for the same clips.
    os.chdir(MODEL_DIR); tts = TTSModel.load_model(config="model.yaml").to("cuda").eval(); mimi = tts.mimi.eval()
    real = []; recon = []
    with torch.no_grad():
        for ix, item in enumerate(items):
            row, target = item["row"], item["target"]
            real_logits, real_dur = evaluator.logits(row["audio"])
            expected = LONG_IPA if target["type"] == "long" else SHORT_IPA
            real_meas = evaluator.labels_in_span(real_logits, float(target["start_s"]), float(target["end_s"]), expected)
            x = torch.from_numpy(read(row["audio"], SR))[None, None].cuda()
            latent = mimi.encode_to_latent(x).float(); steps = int(mimi.encoder_frame_rate / mimi.frame_rate); state = init_states(mimi, batch_size=1, sequence_length=latent.shape[1] * steps + 256)
            restored = mimi.decode_from_latent(latent, state).detach().float().cpu().numpy().reshape(-1)
            recon_path = OUT / f"recon_{ix:03d}.wav"; sf.write(recon_path, restored[: len(x.reshape(-1).cpu())], SR, subtype="PCM_16")
            recon_logits, recon_dur = evaluator.logits(recon_path)
            recon_meas = evaluator.labels_in_span(recon_logits, float(target["start_s"]), float(target["end_s"]), expected)
            real.append({"speaker": row["speaker"], "type": target["type"], "duration_s": target["duration_s"], **real_meas})
            recon.append({"speaker": row["speaker"], "type": target["type"], "duration_s": target["duration_s"], **recon_meas})
    generated = []
    generated_root = Path(os.environ.get("UPB_CTC_GENERATED_DIR", str(ROOT / "artifacts/phase8_timeline_conditioner_eval")))
    paths = sorted(generated_root.glob("*.wav"))
    for path in paths:
        match = re.search(r"_(short|long)(?:_s(\d+))?\.wav$", path.name)
        if not match: continue
        tokens = ["b", LONG_IPA if match.group(1) == "long" else SHORT_IPA, "b"]
        logits, duration = evaluator.logits(path)
        generated.append({"path": str(path), "tokens": tokens, "duration_s": duration, "alignment": evaluator.forced_align(logits, tokens), "decoded": evaluator.processor.decode(logits.argmax(-1).tolist())})
    result = {"status": "COMPLETE", "ctc_model": CTC_NAME, "ctc_frame_s": evaluator.ratio_s, "calibration_items": len(items), "real": real, "mimi_reconstruction": recon, "generated": generated, "interpretation": "CTC phone-evaluator calibration; generated samples use independent monotonic CTC alignment and INVALID status for low confidence/missing phones. This is a promotion candidate only after real/Mimi discrimination is adequate."}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "items": len(items), "generated": len(generated), "ctc_frame_s": evaluator.ratio_s}, indent=2))


if __name__ == "__main__": main()
