#!/usr/bin/env python3
"""Item 2: paired EOS-margin / trailing-silence trajectories step1->step2->step3.

Instrument check (pinned STIT 8b9631f, verified on worker before this run):
  stit.eos_margin EXISTS (item_facts/analyze) but requires per-step EOS logits
  plus a VERIFIED speech_end ("never pass a single energy estimate as verified").
  Logits ARE stored (gen_*/eos_traces.jsonl, keyed filename+seed).
  Verified (recogniser/alignment) speech ends are NOT stored in recognition.json
  (items carry ref/hyp/edits/frames only, no timings).
Therefore: PRIMARY = speech_bounds trail-duration trajectories (the labelled
substitute the task prescribes). SECONDARY = stit.eos_margin.item_facts with a
PROXY speech_end: speech_bounds end accepted only when the second, differently-
thresholded energy estimate (stit.acoustic) agrees within 0.5 s. Proxy-verified
items are flagged end_agree=1; they are NOT recogniser-verified and the
eos_margin group shares must be read with that caveat (docstring of the module
itself warns energy ends are estimates).
Usage (worker): PYTHONPATH=<stit>/src $UPB_STAGE/cpu.sh triage_traj.py --worker dgx|dgx2 --nc1 <root> --out <csv> --eosjson <json>
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

# (lineage_seed_label, step, arm_label, panel, gen_subdir, preserve_subdir)
ARMS = {
    "dgx": [
        ("s11", 1, "DEACQ-S11", "DE", "DEACQ-S11E500-EMA/gen_de500", "DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve"),
        ("s11", 1, "DEACQ-S11", "PV", "DEACQ-S11PV500-EMA/gen_pv", "DEACQ-S11PV500-EMA/DEACQ-S11PV500-EMA_preserve"),
        ("s11", 2, "SEQQDEREPLAY-S11", "DE", "SEQDEREPLAY-S11DE-EMA/gen_de500", "SEQDEREPLAY-S11DE-EMA/SEQDEREPLAY-S11DE-EMA_preserve"),
        ("s11", 2, "SEQQDEREPLAY-S11", "PV", "SEQDEREPLAY-S11PV500-EMA/gen_pv", "SEQDEREPLAY-S11PV500-EMA/SEQDEREPLAY-S11PV500-EMA_preserve"),
        ("s11", 3, "SEQSTEP3-S11", "DE", "SEQSTEP3-S11DE-EMA/gen_de500", "SEQSTEP3-S11DE-EMA/SEQSTEP3-S11DE-EMA_preserve"),
        ("s11", 3, "SEQSTEP3-S11", "PV", "SEQSTEP3-S11PV500-EMA/gen_pv", "SEQSTEP3-S11PV500-EMA/SEQSTEP3-S11PV500-EMA_preserve"),
        ("s23", 1, "DEACQ-S23", "DE", "DEACQ-S23E500-EMA/gen_de500", "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve"),
        ("s23", 1, "DEACQ-S23", "PV", "DEACQ-S23PV500-EMA/gen_pv", "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve"),
    ],
    "dgx2": [
        ("s23", 2, "SEQQDEREPLAY-S23", "DE", "SEQQDEREPLAY-S23DE-EMA/gen_de500", "SEQQDEREPLAY-S23DE-EMA/SEQQDEREPLAY-S23DE-EMA_preserve"),
        ("s23", 2, "SEQQDEREPLAY-S23", "PV", "SEQQDEREPLAY-S23PV500-EMA/gen_pv", "SEQQDEREPLAY-S23PV500-EMA/SEQQDEREPLAY-S23PV500-EMA_preserve"),
        ("s23", 3, "SEQSTEP3-S23", "DE", "SEQSTEP3-S23DE-EMA/gen_de500", "SEQSTEP3-S23DE-EMA/SEQSTEP3-S23DE-EMA_preserve"),
        ("s23", 3, "SEQSTEP3-S23", "PV", "SEQSTEP3-S23PV500-EMA/gen_pv", "SEQSTEP3-S23PV500-EMA/SEQSTEP3-S23PV500-EMA_preserve"),
    ],
}
FRAME_RATE = 12.5  # stit.eos_margin default; pocket-tts frame rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=["dgx", "dgx2"])
    ap.add_argument("--nc1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eosjson", required=True)
    a = ap.parse_args()
    import soundfile as sf
    from stit import speech_bounds, acoustic, eos_margin
    rows, eos_groups = [], {}
    for lineage, step, arm, panel, genrel, presrel in ARMS[a.worker]:
        gen = Path(a.nc1) / genrel
        recp = Path(a.nc1) / presrel / "recognition.json"
        if not recp.exists():
            print(f"MISSING {arm} {panel} {recp}", flush=True); continue
        rec = json.loads(recp.read_text())
        valid = rec.get("valid_languages") or {}
        traces = {}
        tp = gen / "eos_traces.jsonl"
        if tp.exists():
            for line in tp.read_text().splitlines():
                if line.strip():
                    t = json.loads(line); traces[(t["filename"], t.get("seed"))] = t.get("eos") or []
        eos_items = []
        for it in rec.get("items") or []:
            fn, seed, lang = it["filename"], it.get("seed"), it.get("language")
            wav = gen / "wav" / f"upb_true_cfg2__{fn}__s{seed}.wav"
            bnd, acu = {}, {}
            if wav.exists():
                x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
                xm = x.mean(axis=1)
                bnd = speech_bounds.measure(xm, sr)
                acu = acoustic.measure(xm, sr)
            bend, aend = bnd.get("speech_end_s_est"), acu.get("speech_end_s_est")
            agree = int(bnd.get("speech_found") and acu.get("speech_end_s_est") is not None
                        and bend is not None and abs(bend - aend) <= 0.5)
            proxy_end = bend if agree else None
            eos = traces.get((fn, seed)) or []
            facts = eos_margin.item_facts(
                {"key": fn, "lang": lang, "logits": eos, "speech_end": proxy_end,
                 "capped": bool(it.get("hit_max_frames"))},
                thr=-1.0, frame_rate=FRAME_RATE) if eos else {"status": "no_logits"}
            endwin_max = None
            if eos and proxy_end is not None:
                lo = int(proxy_end * FRAME_RATE); seg = eos[lo:lo + int(FRAME_RATE) + 1]
                endwin_max = round(max(seg), 3) if seg else None
            rows.append(dict(worker=a.worker, lineage=lineage, step=step, arm=arm, panel=panel,
                filename=fn, seed=seed, language=lang, valid_language=bool(valid.get(lang, False)),
                capped=int(bool(it.get("hit_max_frames"))),
                per=round(it["edits"] / it["ref_len"], 4) if it.get("ref_len") else None,
                wav_found=int(wav.exists()), total_s=bnd.get("total_s"),
                trail_s=bnd.get("trail_s_est"), lead_s=bnd.get("lead_s_est"),
                bounds_end_s=bend, acoustic_end_s=aend, end_agree=agree,
                acoustic_trail_s=acu.get("trail_s_est"), speech_found=bnd.get("speech_found"),
                eos_len=len(eos), eos_max=round(max(eos), 3) if eos else None,
                eos_endwin_max=endwin_max,
                eos_status=facts.get("status"), end_margin_proxy=facts.get("end_margin"),
                first_cross_rel_proxy=facts.get("first_cross_rel"),
                premature_proxy=facts.get("premature")))
            if eos:
                eos_items.append({"key": f"{fn}|s{seed}", "lang": lang, "logits": eos,
                                  "speech_end": proxy_end, "capped": bool(it.get("hit_max_frames"))})
        eos_groups[f"{arm}|{panel}"] = eos_margin.analyze(eos_items, thr=-1.0, frame_rate=FRAME_RATE)
        print(f"{arm} {panel}: {len(eos_items)} traced items -> {a.out}", flush=True)
    fields = list(rows[0].keys()) if rows else []
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    Path(a.eosjson).write_text(json.dumps(eos_groups, indent=1))
    print(f"WROTE {len(rows)} rows -> {a.out}; eos_margin groups -> {a.eosjson}")


if __name__ == "__main__":
    main()
