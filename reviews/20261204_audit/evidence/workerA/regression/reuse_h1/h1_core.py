"""H1 scoring core (CPU): the calibrated Kabyle L12 hidden-state probes read at ONE requested phone position, plus the
recogniser's greedy phone transcript from the same forward pass. Re-uses kab_probe.py (layer, neutral alignment
table, to_ids) and stit.ctc_tail (expected_phones, viterbi_states) exactly as kab_probe_score.py does; the only
additions are (a) a lenient alignment for host-language phones the Kabyle alignment table does not map (diacritics
stripped, or the phone dropped from the alignment; the scored phone and its two neighbours must map strictly, otherwise
the token is 'unmapped_near_target' and not scored) and (b) scoring a named token index instead of every token.
EVALUATOR LIMIT: the probes are validated on Kabyle speech only; on other languages they are EXPLORATORY.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

HOME = Path.home()
S = HOME / "fable-upb-staging"
E = HOME / "upb-remote-evacuation-20261129"
K = S / "regression/kab_acq"
for p in (str(S / "fable-experiments/r1_acquisition"), str(S / "fable-experiments"), str(K), str(HOME / "stit-integration/src")):
    if p not in sys.path:
        sys.path.insert(0, p)
from stit.ctc_tail import expected_phones, viterbi_states  # noqa: E402
from kab_probe import LAYER, position, to_ids  # noqa: E402

# contrast key (as in the calibration summary) -> (marked, plain)
PAIRS = {"q|k": ("q", "k"), "zˤ|z": ("zˤ", "z"), "ðˤ|ð": ("ðˤ", "ð"), "ħ|h": ("ħ", "h"), "ʕ|ʁ": ("ʕ", "ʁ")}
PLAIN_TO_PAIR = {v[1]: k for k, v in PAIRS.items()}
MARKED_TO_PAIR = {v[0]: k for k, v in PAIRS.items()}


def phones_of(words):
    """flat phone list + meta (word index, index in word, word position) with stit.ctc_tail.expected_phones."""
    phones, meta = [], []
    for wi, w in enumerate(words):
        ph = expected_phones(w)
        for j, p in enumerate(ph):
            phones.append(p)
            meta.append((wi, j, position(j, len(ph))))
    return phones, meta


def load_probes(keys=tuple(PAIRS)):
    summ = json.loads((K / "kab_calibration_summary.json").read_text(encoding="utf-8"))
    assert "neutral" in summ.get("alignment", ""), "calibration summary is not the neutral configuration"
    out = {}
    for key in keys:
        want, avoid = key.split("|")
        f = K / "probe_L12_neutral" / f"probe_{want}_{avoid}_L{LAYER}.npz"
        z = np.load(f)
        out[key] = {"mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"]), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    "cells": {p: c["status"] for p, c in summ["pairs"][key]["cells"].items()}}
    return out


class Scorer:
    def __init__(self, threads=6):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        sys.path.insert(0, str(E / "upb-remote"))
        from upb_iface.ipa import phone_string
        self.phone_string = phone_string
        torch.set_grad_enabled(False)
        torch.set_num_threads(threads)
        self.torch = torch
        ctc = next(Path(d) for d in sorted(glob.glob(str(E / "upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
        vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
        self.blank = int(vocab.get("<pad>", 0))
        self.id2tok = {int(v): k for k, v in vocab.items()}
        self.voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
        self.fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
        self.model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
        self.probes = load_probes()

    def ids_lenient(self, phones):
        ids, owner, strict = [], [], []
        for j, p in enumerate(phones):
            i_, _, _ = to_ids([p], self.voc, neutral=True)
            if i_ is not None:
                ids += i_
                owner += [j] * len(i_)
                strict.append(True)
                continue
            base = [c for c in unicodedata.normalize("NFD", p) if c in self.voc]
            ids += [self.voc[c] for c in base]
            owner += [j] * len(base)
            strict.append(False)
        return ids, owner, strict

    def run(self, path, words, targets):
        """targets: list of (phone index, [pair keys]). Returns hyp (greedy phones, same splitting as listening_pack.timed)
        and per target {pair: probe score} or a status."""
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(1)
        out = {"hyp": "", "targets": {}}
        if len(x) < 0.2 * sr:
            out["status"] = "too_short"
            return out
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        o = self.model(self.fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
        lg = o.logits[0].float()
        am = lg.argmax(-1).tolist()
        hyp, prev = [], self.blank
        for i in am + [self.blank]:
            if i != prev and prev != self.blank:
                t = self.id2tok[prev]
                if not (t.startswith("<") or t == "|"):
                    hyp += list(self.phone_string(t))
            prev = i
        out["hyp"] = "".join(hyp)
        out["status"] = "ok"
        if not targets:
            return out
        phones, meta = phones_of(words)
        ids, owner, strict = self.ids_lenient(phones)
        lp = self.torch.log_softmax(lg, -1).numpy()
        vpath = viterbi_states(lp, ids, self.blank)
        if vpath is None:
            for j, _ in targets:
                out["targets"][str(j)] = {"status": "abstained_alignment"}
            return out
        frames = {}
        for t, s in enumerate(vpath):
            if s >= 0:
                frames.setdefault(owner[s], []).append(t)
        H = o.hidden_states[LAYER][0].numpy()
        T = H.shape[0]
        for j, keys in targets:
            if not all(strict[k] for k in (j - 1, j, j + 1) if 0 <= k < len(phones)):
                out["targets"][str(j)] = {"status": "unmapped_near_target"}
                continue
            fr = frames.get(j)
            if not fr or not 1 <= fr[len(fr) // 2] < T - 1:
                out["targets"][str(j)] = {"status": "unlocated"}
                continue
            c = fr[len(fr) // 2]
            v = H[c - 1:c + 2].mean(0)
            sc = {}
            for key in keys:
                p = self.probes[key]
                sc[key] = float(((v - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
            out["targets"][str(j)] = {"status": "ok", "phone": phones[j], "position": meta[j][2], "scores": sc}
        return out
