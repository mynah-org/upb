#!/usr/bin/env python3
"""Content-end labels of a head-silenced EOS dump: the ITEMS.jsonl that eos_fit_adapter.py and eos_replay.py read.
CPU, worker only for the run (loads the phone recogniser); the decisions are pure functions tested off the worker.

Every dumped item ran to the frame cap, so its audio holds the whole text and then whatever the model produced
after it. Per item, two independent estimates of where the content ends:
  recogniser   the greedy phone sequence of the recogniser (20 ms frames) is aligned to the expected phones (edit
               distance, the pair members of the probe as one symbol, as the probe aligns them); the content end is
               the end of the hypothesis phone matched to the LAST expected phone. The item is rejected when that
               phone is not matched (deleted), or when the error rate of the alignment UP TO that point is too high
  energy       last 20 ms frame within 35 dB of the recording's peak
and eos_replay.label_item (the D1 rule) turns them into end_min / end_max / reject / non_speech_tail. Items are split
into fit / replay / confirm BY SPEAKER (eos_fit_adapter.split_of). Logits are not copied: the adapter reads them from
the dump. A rejected item stays in the file with its reason (it is in the denominators, never silently dropped).

usage: eos_label_dump.py DUMP_DIR[,DUMP_DIR...] OUT_ITEMS.jsonl [--max-phone-error 0.5]
  DUMP_DIR  one output directory of eos_dump.py (dump_index.jsonl, wav/, dump/*.npz), e.g. OUT/kab,OUT/preserve"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eos_fit_adapter as fa  # noqa: E402
import eos_replay as er  # noqa: E402

FRAME_S = 0.02                                               # recogniser frame


def collapse(best: list[int], blank: int) -> list[tuple[int, int, int]]:
    """Greedy CTC path -> [(symbol id, first frame, last frame)] (repeats merged, blanks dropped)."""
    out, prev = [], None
    for t, a in enumerate(best):
        a = int(a)
        if a != blank:
            if a == prev and out:
                out[-1] = (a, out[-1][1], t)
            else:
                out.append((a, t, t))
        prev = a
    return out


def align_last(ref: list, hyp: list) -> dict:
    """Edit-distance alignment of the expected symbols to the recognised ones. -> index in `hyp` of the symbol
    aligned (match or substitution) to the LAST reference symbol, or None when it is deleted; `matched_last` says
    whether it is an exact match; `errors_to_end` counts substitutions, deletions and insertions up to that point."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return {"hyp_index": None, "matched_last": False, "errors_to_end": None}
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for k in range(1, m + 1):
        d[0][k] = k
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            d[i][k] = min(d[i - 1][k - 1] + (ref[i - 1] != hyp[k - 1]), d[i - 1][k] + 1, d[i][k - 1] + 1)
    # the last reference symbol may be aligned to ANY hypothesis position: what follows it in the hypothesis is the
    # tail (babble after the content), which must not count as error nor pull the alignment to the end of the audio.
    # Among the positions with the fewest errors, the EARLIEST exact match (the content end, not a later repetition).
    best = None
    for k in range(1, m + 1):
        cost = d[n - 1][k - 1] + (ref[n - 1] != hyp[k - 1])
        exact = ref[n - 1] == hyp[k - 1]
        key = (cost, not exact, k)
        if best is None or key < best[0]:
            best = (key, k - 1, exact, cost)
    deleted = d[n - 1][0] + 1 if m == 0 else min(d[n - 1][k] for k in range(m + 1)) + 1      # the last symbol deleted
    if best is None or deleted < best[3]:
        return {"hyp_index": None, "matched_last": False, "errors_to_end": deleted}
    return {"hyp_index": best[1], "matched_last": best[2], "errors_to_end": best[3]}


def energy_end(x, sr: int, db: float = 35.0, frame_s: float = FRAME_S):
    """End (s) of the last frame whose RMS is within `db` of the loudest frame; None for silence."""
    import math
    n = max(1, int(sr * frame_s))
    rms = []
    for i in range(0, len(x) - n + 1, n):
        seg = x[i:i + n]
        rms.append(math.sqrt(sum(float(v) * float(v) for v in seg) / n) if not hasattr(seg, "dot") else math.sqrt(float(seg.dot(seg)) / n))
    if not rms or max(rms) <= 0:
        return None
    floor = max(rms) * 10 ** (-db / 20)
    last = max(i for i, v in enumerate(rms) if v >= floor)
    return round((last + 1) * n / sr, 3)


def label(ref_ids, hyp, duration_s: float, e_end, max_phone_error: float = 0.5) -> dict:
    """One item's label from the expected symbol ids, the collapsed hypothesis [(id, first, last)] and the energy end."""
    if ref_ids is None:
        return {"end_min": None, "end_max": None, "reject": "unmapped_phone"}
    a = align_last(list(ref_ids), [h[0] for h in hyp])
    last_end = None if a["hyp_index"] is None else round((hyp[a["hyp_index"]][2] + 1) * FRAME_S, 3)
    err = None if a["errors_to_end"] is None else a["errors_to_end"] / max(1, len(ref_ids))
    lab = er.label_item(last_phone_end_s=last_end, last_phone_aligned=a["hyp_index"] is not None, phone_error_to_end=err, energy_end_s=e_end, duration_s=duration_s,
                        max_phone_error=max_phone_error)
    return {**lab, "last_phone_end_s": last_end, "last_phone_exact": a["matched_last"], "phone_error_to_end": None if err is None else round(err, 4), "energy_end_s": e_end}


def item(row: dict, lab: dict) -> dict:
    return {"id": fa.item_id(row), "split": fa.split_of(str(row.get("language")), str(row.get("speaker"))), "language": row.get("language"), "speaker": row.get("speaker"),
            "group": "head_silenced_dump", "censored_at": None, **lab}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    dumps, out_p = argv[0].split(","), argv[1]
    mpe = float(argv[argv.index("--max-phone-error") + 1]) if "--max-phone-error" in argv else 0.5
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    import glob
    from pathlib import Path
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    from stit.ctc_tail import expected_phones                     # STIT's segmentation of an IPA word, as the probe scorer uses it
    import soundfile as sf
    import torch
    from kab_probe import to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False); torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    n = rejected = missing = 0
    reasons: dict[str, int] = {}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        for d in dumps:
            for line in open(os.path.join(d, "dump_index.jsonl"), encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                wav = os.path.join(d, row["wav_file"])
                if not os.path.isfile(wav):
                    missing += 1
                    lab = {"end_min": None, "end_max": None, "reject": "audio_missing"}
                else:
                    x, sr = sf.read(wav, dtype="float32", always_2d=True)
                    x = x.mean(1)
                    e_end = energy_end(x, sr)
                    y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
                    best = model(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0].argmax(-1).tolist()
                    ids, _, _ = to_ids([p for w in str(row["ipa"]).split() for p in expected_phones(w)], voc, neutral=True)       # the probe's own phone sequence
                    lab = label(ids, collapse(best, blank), len(x) / sr, e_end, mpe)
                it = item(row, lab)
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
                n += 1
                if it.get("reject"):
                    rejected += 1; reasons[it["reject"]] = reasons.get(it["reject"], 0) + 1
        f.flush(); os.fsync(f.fileno())
    bad = n == 0 or missing > 0
    os.replace(out_p + ".tmp", out_p + ".incomplete" if bad else out_p)
    print(json.dumps({"items": n, "labelled": n - rejected, "rejected": reasons, "audio_missing": missing, "out": out_p + (".incomplete" if bad else "")}, ensure_ascii=False))
    return 4 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
