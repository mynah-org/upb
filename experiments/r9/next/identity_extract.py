#!/usr/bin/env python3
"""Recogniser-side features for identity.py, from a probe token export and the audio it was made from. CPU, worker only
(loads the phone recogniser). NOT YET RUN: written off the worker on 2026-12-11; needs a smoke on real recordings.

For every file the export aligned, the recogniser runs once; for every probed token that the probe scored or tried to
score: the inter-spike window (identity.window, centres = middle of each phone's exported span), the maximum
posterior of every recogniser symbol in the window (every symbol whose maximum is at least `--floor`, default 0.001,
is written: a missing symbol is below the floor, so a class score read from the file is exact to the floor times the
class size, whatever the classes are), the maximum non-blank mass, the
op of the unconstrained greedy decoding at that phone (identity.align against the expected symbols, the pair members
as their shared symbol, exactly as the probe aligns them) and the local error around it.
usage: identity_extract.py TOKENS.jsonl AUDIO_ROOT OUT.jsonl [--condition original] [--floor 0.001] [--model NAME]
  --model NAME keeps only the files of that model: a probe export holds the real references AND a system, whose audio
  live in different directories (first run on a worker, 2026-12-11: half the files were "missing").
  AUDIO_ROOT/<file> must exist for every `file` of the export (generated wav directory, or a directory of links to
  the real / copy-synthesised recordings). Refuses to overwrite."""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    tokens_p, root, out_p = argv[0], Path(argv[1]), argv[2]
    opts = {"--condition": "original", "--floor": "0.001", "--model": None}
    for i in range(3, len(argv), 2):
        if argv[i] not in opts or i + 1 >= len(argv):
            print(f"unknown option {argv[i]}", file=sys.stderr)
            return 2
        opts[argv[i]] = argv[i + 1]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr)
        return 6
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, str(K))
    import identity as idn
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    sym = {v: k for k, v in voc.items()}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    files, spans, toks = {}, {}, {}
    for line in open(tokens_p, encoding="utf-8"):
        r = json.loads(line)
        key = (r.get("model"), r.get("role"), r.get("filename"), r.get("file"))
        if opts["--model"] is not None and key[0] != opts["--model"]:
            continue
        if r["rec"] == "file":
            files[key] = r
        elif r["rec"] == "spans":
            spans[key] = {int(j): v for j, v in r["spans"].items()}
        elif r["rec"] == "token":
            toks.setdefault(key, []).append(r)
    if not files:
        print(f"no file record{' of model ' + opts['--model'] if opts['--model'] else ''} in {tokens_p}", file=sys.stderr)
        return 4
    floor, n_out, missing = float(opts["--floor"]), 0, []
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        for key, frec in files.items():
            base = {"model": key[0], "role": key[1], "filename": key[2], "file": key[3], "condition": opts["--condition"]}
            for t in toks.get(key, []):
                rec = {**base, "j": t["j"], "sym": t["sym"], "position": t.get("position"), "probe_status": t.get("status"), "scores": t.get("scores"),
                       "max_post": None, "decode_op": None, "decode_symbol": None, "word_error": None}
                t["_rec"] = rec
            path = root / key[3]
            if frec.get("status") == "ok" and key in spans and not path.exists():
                missing.append(str(key[3]))
            if frec.get("status") == "ok" and key in spans and path.exists():
                x, sr = sf.read(str(path), dtype="float32", always_2d=True)
                x = x.mean(1)
                if sr != 16000:
                    x = resample_poly(x, 16000, sr).astype("float32")
                post = torch.softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy()
                phones = frec["phones"]
                ids, owner, _ = to_ids(phones, voc, neutral=True)
                centres = [None] * len(phones)
                for j, (lo, hi) in spans[key].items():
                    centres[j] = (lo + hi) // 2
                best, hyp = post.argmax(-1), []
                for a, b in zip(best, [-1] + list(best[:-1])):
                    if a != blank and a != b and int(a) in sym:
                        hyp.append(sym[int(a)])
                ref = [sym[i] for i in ids]
                ops = idn.align(ref, hyp)
                first = {}
                for pos, j in enumerate(owner):
                    first.setdefault(j, pos)
                for t in toks.get(key, []):
                    j, rec = t["j"], t["_rec"]
                    w = idn.window(centres, j, post.shape[0])
                    if w is not None:
                        seg = post[w[0]:w[1] + 1]
                        mx = seg.max(0)
                        order = [int(i) for i in np.argsort(-mx) if int(i) != blank and int(i) in sym and float(mx[int(i)]) >= floor]
                        rec["max_post"] = {sym[i]: round(float(mx[i]), 5) for i in order}
                        rec["max_post_floor"] = floor
                        rec["nonblank_max"] = round(float((1.0 - seg[:, blank]).max()), 5)
                        rec["window"] = [int(w[0]), int(w[1])]
                    if j in first:
                        rec["decode_op"], rec["decode_symbol"] = ops[first[j]]
                        rec["word_error"] = round(idn.local_error(ops, first[j]), 4)
            for t in toks.get(key, []):
                f.write(json.dumps(t["_rec"], ensure_ascii=False) + "\n")
                n_out += 1
        f.flush(); os.fsync(f.fileno())
    bad = bool(missing) or n_out == 0                         # a wrong AUDIO_ROOT or an export without tokens must not look like a finished extraction:
    final = out_p + ".incomplete" if bad else out_p           # what was written is kept under another name, never as OUT
    os.replace(out_p + ".tmp", final)
    print(json.dumps({"files": len(files), "tokens": n_out, "out": final, "aligned_files_without_audio": len(missing), "first_missing": missing[:3]}))
    return 4 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
