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

usage: eos_label_dump.py DUMP_DIR[,DUMP_DIR...] OUT_ITEMS.jsonl [--method ctc_prefix|greedy] [--max-phone-error 0.3]
  ctc_prefix (default): the content end is the first frame at which the best CTC path holding the WHOLE expected text
  beats every path holding only a prefix by 2 nats, and keeps beating them for 0.5 s (no free decoding; STIT's phone mapping, any language);
  greedy: the first method (free decoding aligned to the text), kept for comparison: it labels few items.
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


def prefix_trace(logp, targets: list, blank: int):
    """Best-path (Viterbi) CTC scores of the expected symbols, per frame. -> (margin[t], fit[t]): margin = log score of
    the best path that has emitted ALL expected symbols by frame t minus the best path that has emitted only a proper
    prefix; fit = how far the complete path falls below the recogniser's own best path, per frame (0 = as good).
    A sum over paths (the posterior of STIT's ctc_tail, made for clean tails) is not used here: after the content a
    dump holds seconds of babble, and the many ways of hiding one missing symbol in it would add up to "complete".
    With best paths a missing last symbol gains nothing from the babble: the margin stays near zero."""
    import numpy as np
    lp = np.asarray(logp, dtype=np.float64)
    T, L = lp.shape[0], len(targets)
    S = 2 * L + 1
    ext = np.array([blank if i % 2 == 0 else int(targets[i // 2]) for i in range(S)])
    skip = np.zeros(S, dtype=bool)
    for i in range(3, S, 2):
        skip[i] = ext[i] != ext[i - 2]
    NEG = -np.inf
    v = np.full(S, NEG); v[0] = lp[0, ext[0]]
    if S > 1:
        v[1] = lp[0, ext[1]]
    free = np.cumsum(lp.max(axis=1))
    margin, fit = np.full(T, NEG), np.full(T, NEG)
    for t in range(T):
        if t:
            v = np.maximum.reduce([v, np.concatenate([[NEG], v[:-1]]), np.where(skip, np.concatenate([[NEG, NEG], v[:-2]]), NEG)]) + lp[t, ext]
        full = max(v[S - 1], v[S - 2]) if S > 1 else v[0]
        part = v[:S - 2].max() if S > 2 else NEG
        if np.isfinite(full):
            margin[t] = full - part if np.isfinite(part) else np.inf
            fit[t] = (full - free[t]) / (t + 1)
    return margin, fit


def content_end(margin, fit, enter: float = 2.0, hold: float = 0.0, hold_frames: int = 25, fit_floor: float = -1.0):
    """First frame at which the complete text beats every incomplete prefix by `enter` nats, provided it keeps
    beating them (margin >= `hold`) for the next `hold_frames` frames and fits the audio up to there.
    -> (frame or None, reason)."""
    n = len(margin)
    for t in range(n):
        if margin[t] >= enter:
            if t + hold_frames >= n:
                return None, "text_complete_only_at_the_cap"
            if min(margin[t:t + hold_frames + 1]) < hold:
                continue                                          # a moment of confusion, not the end
            if fit[t] < fit_floor:
                return None, "text_does_not_fit_the_audio"
            return t, None
    return None, "text_never_complete"


def label_ctc(ids, logp, blank: int, duration_s: float, e_end) -> dict:
    """Label of one item by the prefix posterior: no free decoding, no greedy alignment."""
    none = {"end_min": None, "end_max": None}
    if ids is None or not len(ids):
        return {**none, "reject": "unmapped_phone"}
    margin, fit = prefix_trace(logp, list(ids), blank)
    t, why = content_end(margin, fit)
    if t is None:
        return {**none, "reject": why, "energy_end_s": e_end}
    last_end = round((t + 1) * FRAME_S, 3)
    lab = er.label_item(last_phone_end_s=last_end, last_phone_aligned=True, phone_error_to_end=0.0, energy_end_s=e_end, duration_s=duration_s)
    if lab.get("reject") is None:
        lab = {**lab, "end_min": round(max(lab["end_min"], last_end - 0.1), 3)}
        if lab.get("non_speech_tail"):
            lab = {**lab, "end_max": round(min(duration_s, last_end + TAIL_MARGIN_S), 3)}
        lab = {**lab, "end_max": max(lab["end_max"], lab["end_min"])}
    return {**lab, "last_phone_end_s": last_end, "fit_at_end": round(float(fit[t]), 4), "margin_at_end": round(float(min(margin[t], 99.0)), 3), "energy_end_s": e_end, "method": "ctc_prefix"}


def item(row: dict, lab: dict) -> dict:
    return {"id": fa.item_id(row), "split": fa.split_of(str(row.get("language")), str(row.get("speaker"))), "language": row.get("language"), "speaker": row.get("speaker"),
            "group": "head_silenced_dump", "censored_at": None, **lab}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    dumps, out_p = argv[0].split(","), argv[1]
    mpe = float(argv[argv.index("--max-phone-error") + 1]) if "--max-phone-error" in argv else 0.3
    method = argv[argv.index("--method") + 1] if "--method" in argv else "ctc_prefix"
    if method not in ("ctc_prefix", "greedy"):
        print("--method is ctc_prefix or greedy", file=sys.stderr); return 2
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    import glob
    from pathlib import Path
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    from stit.ctc_tail import expected_phones, map_phones         # STIT's segmentation of an IPA word and its notation mapping (any language)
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
                    logits = model(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
                    phones = [p for w in str(row["ipa"]).split() for p in expected_phones(w)]
                    if method == "greedy":
                        ids, _, _ = to_ids(phones, voc, neutral=True)       # the probe's own phone sequence
                        lab = label(ids, collapse([same.get(int(b), int(b)) for b in logits.argmax(-1).tolist()], blank), len(x) / sr, e_end, mpe)
                    else:
                        mp = map_phones(phones, voc, None)
                        lp = torch.log_softmax(logits.float(), -1).numpy()
                        ids, how = (None, "stit") if mp["unmapped"] else (mp["ids"], "stit")
                        if ids is None:                           # the probe's own mapping knows the Kabyle symbols STIT's default rules do not:
                            ids, _, _ = to_ids(phones, voc, neutral=True)      # it merges the pair members, so their columns are merged too
                            how = "probe_neutral"
                            if ids is not None:
                                import numpy as np
                                lp = lp.copy()
                                for member, canon in same.items():
                                    lp[:, canon] = np.logaddexp(lp[:, canon], lp[:, member]); lp[:, member] = -1e9
                        lab = {**label_ctc(ids, lp, blank, len(x) / sr, e_end), "phone_mapping": how}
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
