"""D1: can the existing free-running backbone states recover EOS with only a refitted head (no acoustic weight
changed, no runtime dependency)? Evaluation only.

    label  PYTHONPATH=REPO python eos_head_refit.py label --eval-dir FLEURS_EVAL_DIR --tag TAG --dump DUMP/TAG \
               --omni W --omni-tokens T --out LABELS.json                                    (GPU: Omni CTC)
    fit    python eos_head_refit.py fit --fit DUMP_A/TAG:LABELS_A.json [--fit ...] --head CKPT_OR_HEAD --out HEAD.pt \
               [--branch cfg] [--cfg 2] [--l2 1e-3]                                             (CPU)
    eval   python eos_head_refit.py eval --eval DUMP/TAG:LABELS.json [--eval ...] --head HEAD.pt [--orig ORIG.pt] \
               [--hard HARD.json] --out REPORT.json                                            (CPU, offline replay)

Data: `fleurs_eval.py say --dump-z` saves, for every generated item, the conditional (zc) and unconditional (zu)
backbone states the EOS head reads at every step, the CFG logit actually used and the generated latents; step t
decides after t generated frames (12.5 per second).

Labels (conservative; energy alone is not ground truth): per item, two independent speech-end estimates on the
generated audio, the energy end (last 20 ms frame within 35 dB of the clip's peak) and the end of the last non-blank
Omni CTC emission (20 ms frames); the item is LABELLED only if the CTC transcript matches the reference reasonably
(CER < 0.5), the two ends agree within 0.5 s and no speech island follows a > 1 s pause (hallucinated continuation).
Frames are negative ("keep going") up to min(ends) - 0.1 s and positive ("should have stopped") from max(ends) +
0.3 s; frames in between are not used. Unlabelled items are reported, never used as positives. With
`--neg-rejected`, items rejected only because the two ends disagree (CER < 0.5) contribute NEGATIVE frames up to
min(ends) - 0.1 s (certainly still speech, whichever end is right): without them the fit never sees the
mid-sentence pauses those items contain, and the head fires on such pauses in free running (consolidation, D1).

Fit: logistic regression on one branch's states (cond, uncond, or the CFG combination u + cfg (c - u) the decoder
thresholds), L2 towards the existing head, item-balanced (each item's positive and negative frames weigh 1 in total,
so the long tails of capped items do not turn the head into a silence detector); the bias is then set on the fit items so that the
production rule (logit > -1) fires before min(ends) - 0.1 s on at most 2 % of them. Items, prompts and voices of
the fit and evaluation sets must be disjoint (the caller passes utterance-disjoint dump directories; `eval` checks
that no (lang, text) pair appears in both).

Eval (offline replay on the logged trajectories; MUST be confirmed by real free-running generation with
`fleurs_eval.py say --eos-head HEAD.pt`, since after an earlier stop the trajectory would differ): per item, the
first step whose refitted logit exceeds -1: "fixed" (a capped item now stops after the speech end), "early" (fires
before min(ends) - 0.1 s: truncation risk), "still_capped", "unchanged_stop_or_later" (an item that stopped: the
new head has not fired before the original stop; its real behaviour after that is unknown offline). Reported for
all items, per language group and for the hard-case suite.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FPS = 12.5


def frame_labels(n_steps: int, end_min: float, end_max: float, neg_margin: float = 0.1, pos_margin: float = 0.3) -> list:
    """Per step 0..n_steps-1: 0 (keep going), 1 (should have stopped) or None (unused) (pure)."""
    out = []
    for t in range(n_steps):
        sec = t / FPS
        out.append(0 if sec <= end_min - neg_margin else 1 if sec >= end_max + pos_margin else None)
    return out


def negative_bound(lab: dict, max_cer: float = 0.5):
    """For a REJECTED label: the time (s) up to which every frame is certainly still speech, or None (pure). Only
    'ends_disagree' items with a matching transcript qualify: both ends lie inside the spoken text, so frames before
    the earlier one are speech. After a late speech island the main speech end is unknown, and with a mismatching
    transcript the CTC end is unreliable: those give no negatives."""
    if lab.get("ok") or lab.get("why") != "ends_disagree":
        return None
    e = [x for x in (lab.get("energy_end"), lab.get("ctc_end")) if x is not None]
    if len(e) < 2 or lab.get("cer") is None or lab["cer"] >= max_cer:
        return None
    return min(e)


def label_item(energy_end: float, ctc_end, cer: float, late_islands: int, max_gap: float = 0.5, max_cer: float = 0.5) -> dict:
    """Conservative label decision for one generated item (pure)."""
    if ctc_end is None:
        return {"ok": False, "why": "no_ctc_emission"}
    if cer is None or cer >= max_cer:
        return {"ok": False, "why": "asr_mismatch"}
    if late_islands:
        return {"ok": False, "why": "speech_after_pause"}
    if abs(energy_end - ctc_end) > max_gap:
        return {"ok": False, "why": "ends_disagree"}
    return {"ok": True, "end_min": round(min(energy_end, ctc_end), 3), "end_max": round(max(energy_end, ctc_end), 3)}


def first_fire(logits: list, thr: float = -1.0):
    return next((t for t, v in enumerate(logits) if v > thr), None)


def outcome(new_logits: list, lab: dict, capped: bool, thr: float = -1.0, window: float = 1.0) -> str:
    """Offline replay outcome of one item (pure). A capped item counts as "fixed" only if the first crossing falls
    within `window` s after the later speech-end estimate; a later crossing is "late" (still wasted time)."""
    t = first_fire(new_logits, thr)
    if t is not None and t / FPS < lab["end_min"] - 0.1:
        return "early"
    if capped:
        if t is None:
            return "still_capped"
        return "fixed" if t / FPS <= lab["end_max"] + window else "late"
    return "unchanged_stop_or_later" if t is None or t >= len(new_logits) - 1 else "stops_earlier_after_end"


def wasted_sec(new_logits: list, lab: dict, thr: float = -1.0) -> float:
    """Seconds generated after the later speech-end estimate + 0.2 s under the replayed rule (pure; capped items
    that never fire count to the end of the trajectory)."""
    t = first_fire(new_logits, thr)
    stop = t if t is not None else len(new_logits)
    return max(0.0, stop / FPS - lab["end_max"] - 0.2)


def _load(spec: str):  # pragma: no cover - files
    import numpy as np
    d, lab = spec.split(":", 1)
    labels = json.loads(Path(lab).read_text())
    out = []
    for key, L in labels["items"].items():
        lang, i, voice = key.split("|")
        f = Path(d) / lang / f"{i}.{voice}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        out.append({"key": key, "lang": lang, "label": L, "zc": z["zc"].astype("float32"), "zu": z["zu"].astype("float32"),
                    "cfg": z["cfg"], "text": L.get("text", "")})
    return out


def features(it: dict, branch: str, cfg: float):  # pragma: no cover - numpy
    if branch == "cond":
        return it["zc"]
    if branch == "uncond":
        return it["zu"]
    return it["zu"] + cfg * (it["zc"] - it["zu"])


def head_of_file(path: str):  # pragma: no cover - files
    """(weight [dim], bias) of the EOS head: a refitted head file, or a training checkpoint's raw weights."""
    import torch
    st = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "weight" in st and "bias" in st:
        return st["weight"].float().reshape(-1), st["bias"].float().reshape(-1)[0]
    m = st["model"]
    return m["flow_lm.out_eos.weight"].float().reshape(-1), m["flow_lm.out_eos.bias"].float().reshape(-1)[0]


def fit_main(a) -> None:  # pragma: no cover - CPU fit
    import numpy as np
    import torch
    loaded = [x for s in a.fit for x in _load(s)]
    items = [x for x in loaded if x["label"]["ok"]]
    neg_items = [x for x in loaded if a.neg_rejected and negative_bound(x["label"]) is not None]
    X, Y, Wt = [], [], []
    for it in items + neg_items:
        F = features(it, a.branch, a.cfg)
        if it["label"]["ok"]:
            lab = frame_labels(len(F), it["label"]["end_min"], it["label"]["end_max"])
        else:                          # negatives only, never positives
            nb = negative_bound(it["label"])
            lab = [0 if t / FPS <= nb - 0.1 else None for t in range(len(F))]
        npos = sum(1 for y in lab if y == 1); nneg = sum(1 for y in lab if y == 0)
        for t, y in enumerate(lab):
            if y is not None:          # item-balanced: every item's positives (and negatives) sum to weight 1, so
                X.append(F[t]); Y.append(y); Wt.append(1.0 / (npos if y else nneg))   # long capped tails don't dominate
    X = torch.tensor(np.stack(X)); Y = torch.tensor(Y, dtype=torch.float32); Wt = torch.tensor(Wt, dtype=torch.float32)
    w0, b0 = head_of_file(a.head)
    w = w0.clone().requires_grad_(True); b = b0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = X @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, Y, reduction="none")
        loss = (bce * Wt).sum() / Wt.sum() + a.l2 * ((w - w0) ** 2).sum()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    w, b = w.detach(), b.detach()
    # bias so that the production rule (> -1) fires early on at most 2 % of the fit items
    shifts = np.linspace(-6, 6, 241)
    best = None
    for s in shifts:
        early = 0
        for it in items:
            lg = (torch.tensor(features(it, a.branch, a.cfg)) @ w + b + s).tolist()
            t = first_fire(lg)
            early += t is not None and t / FPS < it["label"]["end_min"] - 0.1
        if early / len(items) <= 0.02:
            best = s
    b = b + float(best if best is not None else 0.0)
    torch.save({"weight": w, "bias": b.reshape(1), "branch": a.branch, "cfg": a.cfg, "n_items": len(items),
                "fit_texts": sorted({f"{it['lang']}|{it['text']}" for it in items + neg_items}),
                "n_neg_only_items": len(neg_items),
                "n_frames": int(len(Y)), "pos_frames": int(Y.sum()),
                "note": f"refit on {a.branch}, l2 {a.l2}, bias shift {best}, negatives from rejected: {len(neg_items)}"},
               a.out)
    print("FIT", a.branch, "items", len(items), "neg-only items", len(neg_items), "frames", len(Y), "pos", int(Y.sum()), "cos to original",
          round(float(torch.nn.functional.cosine_similarity(w[None], w0[None])[0]), 4), "bias", round(float(b), 3),
          "shift", best, flush=True)


def eval_main(a) -> None:  # pragma: no cover - CPU replay
    import collections
    import torch
    from eos_probe import roc_auc
    hd = torch.load(a.head, map_location="cpu", weights_only=False)
    w, b = hd["weight"].float(), float(hd["bias"].reshape(-1)[0]); branch, cfg = hd["branch"], hd["cfg"]
    fit_texts = set(hd.get("fit_texts", []))
    hard = set()
    if a.hard:
        H = json.loads(Path(a.hard).read_text())["items"]
        hard = {(L, int(i)) for g in H.values() for L, i in g}
    res = collections.defaultdict(collections.Counter)
    pos_o, neg_o, pos_n, neg_n = [], [], [], []
    rows = []
    for spec in a.eval:
        for it in _load(spec):
            lab = it["label"]
            if f"{it['lang']}|{it['text']}" in fit_texts:
                raise SystemExit(f"LEAK: {it['key']} has a fit text")
            if not lab["ok"]:              # kept in the denominator as unknown, never dropped silently
                grp0 = "af" if it["lang"] in ("am", "ha", "lg", "rw", "sw", "yo", "zu") else "eu"
                for key in ("all", grp0):
                    res[key]["unlabelled"] += 1; res[key]["n_total"] += 1
                    res[key]["unlabelled_capped"] += len(list(it["cfg"])) >= 375
                continue
            F = torch.tensor(features(it, branch, cfg))
            new = (F @ w + b).tolist(); old = list(it["cfg"])
            capped = len(old) >= 375
            o = outcome(new, lab, capped)
            o_old = outcome(old, lab, capped)
            grp = "af" if it["lang"] in ("am", "ha", "lg", "rw", "sw", "yo", "zu") else "eu"
            lang, i, voice = it["key"].split("|")
            for key in ("all", grp) + (("hard",) if (lang, int(i)) in hard else ()):
                res[key][o] += 1; res[key]["n"] += 1; res[key]["capped_before"] += capped
                if key != "hard":
                    res[key]["n_total"] += 1
                res[key]["early_before"] += o_old == "early"
            fl = frame_labels(len(new), lab["end_min"], lab["end_max"])
            for t, y in enumerate(fl):
                if y is None:
                    continue
                (pos_n if y else neg_n).append(new[t]); (pos_o if y else neg_o).append(old[t])
            for key in ("all", grp):
                res[key]["wasted_new_x100"] += round(100 * wasted_sec(new, lab)); res[key]["wasted_old_x100"] += round(100 * wasted_sec(old, lab))
            rows.append({"key": it["key"], "capped": capped, "outcome": o, "first_fire_new": first_fire(new),
                         "first_fire_old": first_fire(old), "end_min": lab["end_min"], "end_max": lab["end_max"]})
    rep = {"head": a.head, "branch": branch, "counts": {k: dict(v) for k, v in res.items()},
           "frame_auc_original": roc_auc(pos_o, neg_o), "frame_auc_refit": roc_auc(pos_n, neg_n), "rows": rows}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("D1EVAL", branch, "frame AUC orig", round(rep["frame_auc_original"] or 0, 4), "refit", round(rep["frame_auc_refit"] or 0, 4), flush=True)
    for k, v in rep["counts"].items():
        print("D1EVAL", k, v, flush=True)


def label_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from hybrid.asr.omni.torch_asr import OmniTorchASR, normalize
    from eos_analysis import speech_profile
    ev = Path(a.eval_dir)
    rep = {(r["tag"], r["lang"], r["voice"], r["i"]): r for r in json.loads((ev / "report.json").read_text())["rows"]}
    texts = {(x["lang"], x["i"]): x["text"] for x in json.loads((ev / "texts.json").read_text())}
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")
    out = {}
    for w in sorted((ev / "wav" / a.tag).glob("*/*.wav")):
        lang = w.parent.name; i, voice = w.stem.split(".")
        if not (Path(a.dump) / lang / f"{i}.{voice}.npz").exists():
            continue
        x, sr = sf.read(str(w), dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
        sp = speech_profile(x, sr)
        g = gcd(16000, sr); y = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        with asr.torch.inference_mode():
            lg = asr.model(asr.torch.from_numpy(normalize(y))[None].to(asr.device), lengths=[len(y)]).float().cpu().numpy()[0]
        L = len(y)
        for k, st in zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)):
            L = (L - k) // st + 1
        ids = lg[:L].argmax(1)
        nz = np.flatnonzero(ids != 0)
        ctc_end = round(float((nz[-1] + 1) * len(y) / L / 16000), 3) if len(nz) else None
        r = rep.get((a.tag, lang, voice, int(i)), {})
        lab = label_item(sp["speech_end"], ctc_end, r.get("cer"), sp["late_islands"] if sp["late_speech_sec"] > 0.3 else 0)
        lab.update(energy_end=sp["speech_end"], ctc_end=ctc_end, cer=r.get("cer"), text=texts.get((lang, int(i)), ""))
        out[f"{lang}|{i}|{voice}"] = lab
    asr.close()
    import collections
    why = collections.Counter(v.get("why", "ok") for v in out.values())
    Path(a.out).write_text(json.dumps({"eval_dir": str(ev), "tag": a.tag, "summary": dict(why), "items": out}, ensure_ascii=False, indent=1))
    print("D1LABEL", a.tag, dict(why), flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["label", "fit", "eval"])
    ap.add_argument("--eval-dir", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--dump", default="")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--fit", action="append", default=[]); ap.add_argument("--eval", action="append", default=[])
    ap.add_argument("--head", default=""); ap.add_argument("--branch", default="cfg", choices=["cfg", "cond", "uncond"])
    ap.add_argument("--cfg", type=float, default=2.0); ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--hard", default="")
    ap.add_argument("--neg-rejected", action="store_true",
                    help="fit: also use the negative frames of 'ends_disagree' items (negative_bound)")
    a = ap.parse_args()
    {"label": label_main, "fit": fit_main, "eval": eval_main}[a.step](a)


if __name__ == "__main__":
    main()
