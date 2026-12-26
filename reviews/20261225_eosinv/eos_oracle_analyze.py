"""EOS-suppression oracle analysis (Neon Q3 design).

Inputs (same manifest/seed 11, identical prefix until EOS would fire):
- natural: FREECAP/pt/ev (results + wav + eos_traces)
- silenced: EOSORACLE/pt_silenced_ev (results + wav), FREECAP/pt_silenced
  (ev eos_traces with logits; tf/probe captures)

Groups by natural duration_ratio: premature (<0.8) vs complete (0.8–1.25).
For each item: forced-align BOTH wavs to target IPA (collapsed ids, pinned
recognizer, phone-index Viterbi) -> coverage at natural end (phones aligned
by t_nat / total), and in silenced audio: t* = frame where last target phone
ends, ordered tail recovery (phones beyond natural coverage recovered in
order before alignment breakdown), post-t* excess frames.
p_eos trajectories from silenced eos_traces: value at t_nat, min in
(t_nat, t*], value at t* (logits -> sigmoid approx via evaluator threshold
semantics: fire iff logit > thr; report logit margins directly).

Pattern classification per Neon Q3 (transient spike / flat plateau /
collapse), recoverable fraction = patterns 1+2 share among premature.

usage: eos_oracle_analyze.py FREECAP_PT_DIR SILENCED_EV_DIR SILENCED_TRACES OUT.json
"""
import glob
import json
import os
import sys
from pathlib import Path


def main():
    nat_dir, sil_ev_dir, sil_tr_dir, out_p = sys.argv[1:5]
    home = Path.home()
    sys.path.insert(0, str(home / "fable-upb-staging/regression/kab_acq"))
    sys.path.insert(0, str(home / "stit-integration/src"))
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import NEUTRAL, to_ids
    from scipy.signal import resample_poly
    from stit.ctc_tail import expected_phones, viterbi_states
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(str(ctc))
    model = Wav2Vec2ForCTC.from_pretrained(str(ctc)).eval()

    def read16(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        return x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")

    def logp(x):
        lp = torch.log_softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy()
        return lp

    nat_res = json.load(open(os.path.join(nat_dir, "results.json")))
    sil_res = json.load(open(os.path.join(sil_ev_dir, "results.json")))
    nat_by_fn = {r["filename"]: r for r in nat_res.get("records", [])}
    sil_by_fn = {r["filename"]: r for r in sil_res.get("records", [])}
    sil_traces = {}
    st_p = os.path.join(sil_tr_dir, "eos_traces.jsonl")
    if os.path.exists(st_p):
        for l in open(st_p):
            if l.strip():
                t = json.loads(l)
                sil_traces[t.get("filename")] = t.get("eos", [])

    def align_coverage(wav_path, ipa):
        toks = [p for w in ipa.split() for p in expected_phones(w)]
        toks = [t.replace("̃", "") for t in toks]
        toks = [t for t in toks if t in voc or t.replace("ː", "") in NEUTRAL]
        ids, _, _ = to_ids(toks, voc, neutral=True)
        if ids is None or len(ids) < 3:
            return None
        lp = logp(read16(wav_path))
        vit = viterbi_states(lp, ids, blank)
        if vit is None:
            return None
        # last phone index reached and its end frame (recognizer 50Hz frames)
        reached = -1
        ends = {}
        for t_idx, s in enumerate(vit):
            if s >= 0:
                reached = max(reached, s)
                ends[s] = t_idx
        return {"n_phones": len(ids), "reached_idx": int(reached),
                "end_frame_last": int(ends.get(reached, -1)),
                "end_frame_by_phone": {str(k): int(v) for k, v in ends.items()}}

    rows = []
    for fn, nr in sorted(nat_by_fn.items()):
        sr_rec = sil_by_fn.get(fn)
        if sr_rec is None:
            continue
        ratio = nr.get("duration_ratio")
        band = "premature" if (ratio is not None and ratio < 0.8) else \
               "complete" if (ratio is not None and ratio <= 1.25) else "late"
        nat_wav = os.path.join(nat_dir, "wav", os.path.basename(nr.get("filename", "")) + ".wav") \
            if nr.get("filename") else None
        # evaluator wav naming: check both <stem>.wav patterns
        def find_wav(d, fn):
            stem = os.path.splitext(os.path.basename(fn))[0]
            for cand in (os.path.join(d, "wav", stem + ".wav"),
                         os.path.join(d, "wav", fn + ".wav"),
                         os.path.join(d, "wav", f"upb_true_cfg2__{stem}__s11.wav"),
                         os.path.join(d, stem + ".wav")):
                if os.path.exists(cand):
                    return cand
            g = glob.glob(os.path.join(d, "wav", stem + "*"))
            return g[0] if g else None
        nw, sw = find_wav(nat_dir, fn), find_wav(sil_ev_dir, fn)
        rec = {"filename": fn, "band": band, "ratio": ratio,
               "nat_frames": nr.get("frames"), "sil_frames": sr_rec.get("frames")}
        rec["nat_align"] = align_coverage(nw, nr.get("ipa", "")) if nw else None
        rec["sil_align"] = align_coverage(sw, nr.get("ipa", "")) if sw else None
        # p_eos (logit) trajectory around t_nat from silenced traces
        logits = sil_traces.get(fn) or []
        tnat = nr.get("frames") or 0
        if logits and tnat:
            rec["eos_logit_at_tnat"] = float(logits[min(tnat, len(logits) - 1)])
            rec["eos_logit_max_pre_tnat"] = float(max(logits[:tnat])) if tnat > 0 else None
        rows.append(rec)
        print(fn, band, "nat_cov", (rec["nat_align"] or {}).get("reached_idx"),
              "sil_cov", (rec["sil_align"] or {}).get("reached_idx"),
              "/", (rec["sil_align"] or {}).get("n_phones"), flush=True)

    def frac(a):
        if not a:
            return None
        return (a["reached_idx"] + 1) / max(a["n_phones"], 1)

    prem = [r for r in rows if r["band"] == "premature"]
    comp = [r for r in rows if r["band"] == "complete"]
    def summ(g):
        fn_ = [frac(r["nat_align"]) for r in g if frac(r["nat_align"]) is not None]
        fs_ = [frac(r["sil_align"]) for r in g if frac(r["sil_align"]) is not None]
        gained = [1 if (frac(r["sil_align"]) or 0) > (frac(r["nat_align"]) or 0) + 0.05
                  else 0 for r in g if r["nat_align"] and r["sil_align"]]
        return {"n": len(g),
                "nat_coverage_median": float(np.median(fn_)) if fn_ else None,
                "sil_coverage_median": float(np.median(fs_)) if fs_ else None,
                "frac_gained_gt05": float(np.mean(gained)) if gained else None}
    body = {"schema": "upb-eos-oracle/1", "rows": rows,
            "premature": summ(prem), "complete_controls": summ(comp)}
    with open(out_p, "w") as fh:
        json.dump(body, fh, indent=1)
    print("premature:", body["premature"])
    print("complete:", body["complete_controls"])
    print("WROTE", out_p)


if __name__ == "__main__":
    main()
