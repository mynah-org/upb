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

usage: eos_label_dump.py DUMP_DIR[,DUMP_DIR...] OUT_ITEMS.jsonl [--max-phone-error 0.3]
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
    """Alignment of ALL the expected symbols to a PREFIX of the recognised ones (what follows in the hypothesis is the
    tail after the content and costs nothing). -> {"hyp_index": position in `hyp` aligned to the last expected symbol
    (None when it is deleted), "matched_last": exact match, "errors_to_end", "ops": per expected symbol
    ("match" | "sub" | "del", hyp position or None), "insertions_before_last": hypothesis symbols between the last two
    aligned expected symbols, "ambiguous": another end position reaches the same cost with an exact last symbol}.
    Among the prefixes of equal cost the SHORTEST is taken; `label` rejects an ambiguous end instead of trusting it."""
    n, m = len(ref), len(hyp)
    empty = {"hyp_index": None, "matched_last": False, "errors_to_end": None, "ops": [], "insertions_before_last": 0, "ambiguous": False}
    if n == 0:
        return empty
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for k in range(1, m + 1):
        d[0][k] = k
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            d[i][k] = min(d[i - 1][k - 1] + (ref[i - 1] != hyp[k - 1]), d[i - 1][k] + 1, d[i][k - 1] + 1)
    best = min(d[n])
    ends = [k for k in range(m + 1) if d[n][k] == best]
    k = ends[0]
    exact_ends = [x for x in range(1, m + 1) if d[n][x] == best and hyp[x - 1] == ref[n - 1] and d[n - 1][x - 1] == best]
    ops, i = [], n
    while i > 0:                                                    # ties: match, substitution, deletion, insertion
        if k > 0 and ref[i - 1] == hyp[k - 1] and d[i][k] == d[i - 1][k - 1]:
            ops.append(("match", k - 1)); i, k = i - 1, k - 1
        elif k > 0 and d[i][k] == d[i - 1][k - 1] + 1:
            ops.append(("sub", k - 1)); i, k = i - 1, k - 1
        elif d[i][k] == d[i - 1][k] + 1:
            ops.append(("del", None)); i -= 1
        else:
            k -= 1
    ops = ops[::-1]
    last = ops[-1]
    prev = next((o[1] for o in reversed(ops[:-1]) if o[1] is not None), None)
    ins = 0 if last[1] is None or prev is None else last[1] - prev - 1
    return {"hyp_index": last[1], "matched_last": last[0] == "match", "errors_to_end": best, "ops": ops, "insertions_before_last": ins, "ambiguous": len(exact_ends) > 1}


def energy_end(x, sr: int, db: float = 35.0, frame_s: float = FRAME_S, floor_rms: float = 1e-4):
    """End (s) of the last RUN of at least two consecutive frames whose RMS is within `db` of the loudest frame and
    above an absolute floor (a single late click is not speech); None for silence, a level below the floor or
    non-finite samples."""
    import math
    n = max(1, int(sr * frame_s))
    rms = []
    for i in range(0, len(x) - n + 1, n):
        seg = x[i:i + n]
        v = float(seg.dot(seg)) if hasattr(seg, "dot") else sum(float(a) * float(a) for a in seg)
        if not math.isfinite(v):
            return None
        rms.append(math.sqrt(v / n))
    if not rms or max(rms) <= floor_rms:
        return None
    floor = max(max(rms) * 10 ** (-db / 20), floor_rms)
    on = [v >= floor for v in rms]
    runs = [i for i in range(1, len(on)) if on[i] and on[i - 1]]
    if not runs:
        return None
    return round((runs[-1] + 1) * n / sr, 3)


SUFFIX = 4                                                   # expected phones at the end that must be recognised almost intact
TAIL_MARGIN_S = 0.2                                          # the recogniser's spike is not the acoustic end of the last phone


def label(ref_ids, hyp, duration_s: float, e_end, max_phone_error: float = 0.3, max_gap_s: float = 0.5) -> dict:
    """One item's label from the expected symbol ids, the collapsed hypothesis [(id, first, last)] and the energy end.
    A label is given only when the END of the text is recognised: the last expected phone matched exactly, at most
    one error among the last four, nothing inserted and no long gap before the last phone, one end position only.
    Anything else is rejected with its reason (a cut or garbled item must never get a confident content end: a label
    that is too early teaches the stop head to truncate)."""
    none = {"end_min": None, "end_max": None}
    if ref_ids is None:
        return {**none, "reject": "unmapped_phone"}
    a = align_last(list(ref_ids), [h[0] for h in hyp])
    err = None if a["errors_to_end"] is None else a["errors_to_end"] / max(1, len(ref_ids))
    extra = {"phone_error_to_end": None if err is None else round(err, 4), "energy_end_s": e_end}
    if a["hyp_index"] is None or not a["matched_last"]:
        return {**none, "reject": "last_phone_not_matched", **extra}
    tail_ops = a["ops"][-SUFFIX:]
    if sum(o[0] != "match" for o in tail_ops) > 1 or (len(a["ops"]) > 1 and a["ops"][-2][0] == "del"):
        return {**none, "reject": "end_of_text_not_recognised", **extra}
    if a["ambiguous"]:
        return {**none, "reject": "ambiguous_end", **extra}
    prev = next((o[1] for o in reversed(a["ops"][:-1]) if o[1] is not None), None)
    gap = 0.0 if prev is None else (hyp[a["hyp_index"]][1] - hyp[prev][2]) * FRAME_S
    if a["insertions_before_last"] or gap > max_gap_s:
        return {**none, "reject": "break_before_last_phone", **extra}
    last_end = round((hyp[a["hyp_index"]][2] + 1) * FRAME_S, 3)
    lab = er.label_item(last_phone_end_s=last_end, last_phone_aligned=True, phone_error_to_end=err, energy_end_s=e_end, duration_s=duration_s, max_phone_error=max_phone_error)
    if lab.get("reject") is None:
        # the recogniser heard the last phone at last_end: "keep going" must hold at least until just before it, even
        # when the energy estimate ends earlier (the D1 rule alone would start the unlabelled band up to 0.5 s early)
        lab = {**lab, "end_min": round(max(lab["end_min"], last_end - 0.1), 3)}
        if lab.get("non_speech_tail"):                               # and an unlabelled band over the acoustic end of the last phone
            lab = {**lab, "end_max": round(min(duration_s, last_end + TAIL_MARGIN_S), 3)}
        lab = {**lab, "end_max": max(lab["end_max"], lab["end_min"])}
    return {**lab, "last_phone_end_s": last_end, "last_phone_exact": True, **extra}


def item(row: dict, lab: dict) -> dict:
    return {"id": fa.item_id(row), "split": fa.split_of(str(row.get("language")), str(row.get("speaker"))), "language": row.get("language"), "speaker": row.get("speaker"),
            "group": "head_silenced_dump", "censored_at": None, **lab}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    dumps, out_p = argv[0].split(","), argv[1]
    mpe = float(argv[argv.index("--max-phone-error") + 1]) if "--max-phone-error" in argv else 0.3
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
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False); torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    same = {voc[k]: voc[v] for k, v in NEUTRAL.items() if k in voc and v in voc}      # the expected symbols merge the probe's pair members: the recognised ones must too
    n = rejected = missing = 0
    seen_ids: set[str] = set()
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
                    lab = label(ids, collapse([same.get(int(b), int(b)) for b in best], blank), len(x) / sr, e_end, mpe)
                it = item(row, lab)
                if it["id"] in seen_ids:
                    raise SystemExit(f"item {it['id']} is in more than one dump: nothing is written under the final name")
                seen_ids.add(it["id"])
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
