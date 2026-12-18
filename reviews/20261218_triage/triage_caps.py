#!/usr/bin/env python3
"""Item 1: Type-A/Type-B decomposition of capped utterances (CPU, existing wavs only).

Pre-declared classification (written before seeing classification output):
  Alignment ref->hyp by Levenshtein backtrace over recognition phone sequences.
  tail_complete := last min(5, len(ref)) ref phones are all match/sub (none deleted).
  Type B        := not tail_complete (text never complete), OR a loop repeat
                   (>=8 phone inserted suffix repeat of a >=8-phone ref chunk),
                   OR speech continues to the cap (trail<=0.25s) with heavy
                   insertions (hyp_len > 1.2 * ref_len).
  Type A        := tail_complete AND trail_s >= 1.0s (subtype A_silent if few
                   trailing inserted phones, else A_noisy).
  AMBIG         := tail_complete but trail in (0.25, 1.0)s, or complete-at-cap
                   with trail<=0.25s and no heavy insertions, or no speech found.
v2 (added after v1 spot-check showed v1's strict last-5 rule misclassifies
recogniser-scattered deletions, e.g. a PER-0.08 item whose hyp ends with the
exact ref tail): tail_complete2 := trailing_del_run<=2 AND
coverage=(match+sub)/ref_len>=0.85. type_v2 uses tail_complete2 in place of
tail_complete; type (v1) kept as sensitivity. trailing_del_run = consecutive
deletions counting back from the final ref phone.
Evidence quality:
  LOW    if language invalid in the arm's recognition.json, or PER>=0.50, or
         speech_found is False / wav missing.
  HIGH   if valid language, PER<0.35, and (trail>=2.0s or trail<=0.10s).
  MEDIUM otherwise.
All continuous metrics are emitted so any threshold can be re-cut by the reader.
Usage (worker): PYTHONPATH=<stit>/src $UPB_STAGE/cpu.sh triage_caps.py --worker dgx|dgx2 --nc1 <root> --out <csv>
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path

ARMS = {
    "dgx": [
        # label, panel, gen_subdir, preserve_subdir, primary (task-named) ?
        ("SEQDIST-S11", "DE", "SEQDIST-S11DE-EMA/gen_de500", "SEQDIST-S11DE-EMA/SEQDIST-S11DE-EMA_preserve", 1),
        ("SEQDIST-S11", "PV", "SEQDIST-S11PV500-EMA/gen_pv", "SEQDIST-S11PV500-EMA/SEQDIST-S11PV500-EMA_preserve", 1),
        ("SEQQDEREPLAY-S11", "DE", "SEQDEREPLAY-S11DE-EMA/gen_de500", "SEQDEREPLAY-S11DE-EMA/SEQDEREPLAY-S11DE-EMA_preserve", 1),
        ("SEQQDEREPLAY-S11", "PV", "SEQDEREPLAY-S11PV500-EMA/gen_pv", "SEQDEREPLAY-S11PV500-EMA/SEQDEREPLAY-S11PV500-EMA_preserve", 1),
        ("SEQQDEREPLAY-S11", "ES", "SEQDEREPLAY-S11ES-EMA/gen_es500", "SEQDEREPLAY-S11ES-EMA/SEQDEREPLAY-S11ES-EMA_preserve", 0),
        ("SEQSTEP3-S11", "DE", "SEQSTEP3-S11DE-EMA/gen_de500", "SEQSTEP3-S11DE-EMA/SEQSTEP3-S11DE-EMA_preserve", 1),
        ("SEQSTEP3-S11", "PV", "SEQSTEP3-S11PV500-EMA/gen_pv", "SEQSTEP3-S11PV500-EMA/SEQSTEP3-S11PV500-EMA_preserve", 1),
        ("SEQSTEP3-S11", "ES", "SEQSTEP3-S11ES-EMA/gen_es500", "SEQSTEP3-S11ES-EMA/SEQSTEP3-S11ES-EMA_preserve", 0),
        ("SEQSTEP3-S11", "PT", "SEQSTEP3-S11PT-EMA/gen_pt500", "SEQSTEP3-S11PT-EMA/SEQSTEP3-S11PT-EMA_preserve", 0),
    ],
    "dgx2": [
        ("SEQQDEREPLAY-S23", "DE", "SEQQDEREPLAY-S23DE-EMA/gen_de500", "SEQQDEREPLAY-S23DE-EMA/SEQQDEREPLAY-S23DE-EMA_preserve", 1),
        ("SEQQDEREPLAY-S23", "PV", "SEQQDEREPLAY-S23PV500-EMA/gen_pv", "SEQQDEREPLAY-S23PV500-EMA/SEQQDEREPLAY-S23PV500-EMA_preserve", 1),
        ("SEQQDEREPLAY-S23", "ES", "SEQQDEREPLAY-S23ES-EMA/gen_es500", "SEQQDEREPLAY-S23ES-EMA/SEQQDEREPLAY-S23ES-EMA_preserve", 0),
        ("SEQSTEP3-S23", "DE", "SEQSTEP3-S23DE-EMA/gen_de500", "SEQSTEP3-S23DE-EMA/SEQSTEP3-S23DE-EMA_preserve", 1),
        ("SEQSTEP3-S23", "PV", "SEQSTEP3-S23PV500-EMA/gen_pv", "SEQSTEP3-S23PV500-EMA/SEQQDEREPLAY-S23PV500-EMA_preserve".replace("SEQQDEREPLAY-S23PV500-EMA_preserve", "SEQSTEP3-S23PV500-EMA_preserve"), 1),
        ("SEQSTEP3-S23", "ES", "SEQSTEP3-S23ES-EMA/gen_es500", "SEQSTEP3-S23ES-EMA/SEQSTEP3-S23ES-EMA_preserve", 0),
        ("SEQSTEP3-S23", "PT", "SEQSTEP3-S23PT-EMA/gen_pt500", "SEQSTEP3-S23PT-EMA/SEQSTEP3-S23PT-EMA_preserve", 0),
    ],
}
# fix the one obfuscated entry above transparently:
ARMS["dgx2"][4] = ("SEQSTEP3-S23", "PV", "SEQSTEP3-S23PV500-EMA/gen_pv",
                   "SEQSTEP3-S23PV500-EMA/SEQSTEP3-S23PV500-EMA_preserve", 1)


def align_ops(ref, hyp):
    """Levenshtein backtrace. Returns list of (op, ref_idx_or_None, hyp_idx_or_None)."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): D[i][0] = i
    for j in range(1, m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            D[i][j] = min(D[i - 1][j - 1] + cost, D[i - 1][j] + 1, D[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("match" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", i - 1, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1)); j -= 1
    return ops[::-1], D[n][m]


def longest_repeat(ref, ins_seq):
    """Longest len>=1 chunk of ref (as token seq) occurring in ins_seq. Returns max len (0 if none>=2)."""
    best = 0
    if len(ins_seq) < 2 or len(ref) < 2: return 0
    ins_set = set()
    for L in range(2, min(len(ref), len(ins_seq)) + 1):
        chunks = {tuple(ref[k:k+L]) for k in range(len(ref) - L + 1)}
        hit = any(tuple(ins_seq[k:k+L]) in chunks for k in range(len(ins_seq) - L + 1))
        if hit: best = L
        else: break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=["dgx", "dgx2"])
    ap.add_argument("--nc1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from stit import speech_bounds  # pinned STIT via PYTHONPATH
    rows = []
    for label, panel, genrel, presrel, primary in ARMS[a.worker]:
        gen = Path(a.nc1) / genrel
        recp = Path(a.nc1) / presrel / "recognition.json"
        if not recp.exists():
            print(f"MISSING recognition {label} {panel}: {recp}", flush=True); continue
        rec = json.loads(recp.read_text())
        valid = rec.get("valid_languages") or {}
        traces = {}
        tp = gen / "eos_traces.jsonl"
        if tp.exists():
            for line in tp.read_text().splitlines():
                if line.strip():
                    t = json.loads(line); traces[(t["filename"], t.get("seed"))] = t.get("eos") or []
        for it in rec.get("items") or []:
            if not it.get("hit_max_frames"): continue
            fn, seed, lang = it["filename"], it.get("seed"), it.get("language")
            ref, hyp = it.get("ref") or [], it.get("hyp") or []
            ops, dist = align_ops(ref, hyp)
            ndel = sum(1 for o, _, _ in ops if o == "del")
            nins = sum(1 for o, _, _ in ops if o == "ins")
            nsub = sum(1 for o, _, _ in ops if o == "sub")
            ref_op = {}
            tail_ins_idx = []
            last_ref_hyp_pos = -1
            for o, ri, hi in ops:
                if ri is not None: ref_op[ri] = o
                if hi is not None and ri is not None: last_ref_hyp_pos = hi
            for o, ri, hi in ops:
                if o == "ins" and hi is not None and last_ref_hyp_pos >= 0 and hi > last_ref_hyp_pos:
                    tail_ins_idx.append(hi)
            tail_ins_seq = [hyp[h] for h in sorted(tail_ins_idx)]
            last5 = [ref_op.get(i, "del") for i in range(max(0, len(ref) - 5), len(ref))]
            tail_complete = bool(ref) and all(o in ("match", "sub") for o in last5)
            tail_del25 = sum(1 for i, o in ref_op.items() if o == "del" and i >= int(0.75 * len(ref)))
            trailing_run = 0
            for i in range(len(ref) - 1, -1, -1):
                if ref_op.get(i) == "del": trailing_run += 1
                else: break
            coverage = (sum(1 for o, _, _ in ops if o in ("match", "sub")) / len(ref)) if ref else 0.0
            tail_complete2 = bool(ref) and trailing_run <= 2 and coverage >= 0.85
            loop_len = longest_repeat(ref, tail_ins_seq) if len(tail_ins_seq) >= 2 else 0
            per = (it.get("edits") / it["ref_len"]) if it.get("ref_len") else None
            wav = gen / "wav" / f"upb_true_cfg2__{fn}__s{seed}.wav"
            bnd = {}
            if wav.exists():
                try: bnd = speech_bounds.measure_file(str(wav))
                except Exception as e: bnd = {"error": f"{type(e).__name__}: {e}"}
            trail = bnd.get("trail_s_est"); found = bnd.get("speech_found")
            eos = traces.get((fn, seed)) or []
            eos_max = max(eos) if eos else None
            eos_argmax = eos.index(eos_max) if eos else None
            # classification (see docstring)
            if not bnd or "error" in bnd or found is False:
                typ, subtype = ("AMBIG", "no_speech_found") if tail_complete else ("B", "text_incomplete_no_speech")
            elif not tail_complete:
                typ, subtype = "B", "text_never_complete"
            elif loop_len >= 8 and len(tail_ins_seq) >= 8:
                typ, subtype = "B", "loop_after_completion"
            elif trail is not None and trail >= 1.0:
                typ = "A"
                subtype = "A_silent" if len(tail_ins_seq) <= max(5, 0.05 * len(ref)) else "A_noisy"
            elif trail is not None and trail <= 0.25:
                if len(hyp) > 1.2 * max(1, len(ref)):
                    typ, subtype = "B", "speech_to_cap_heavy_insertions"
                else:
                    typ, subtype = "AMBIG", "complete_at_cap_short_trail"
            else:
                typ, subtype = "AMBIG", "complete_short_trail_0.25_1.0s"
            # v2 classification: same rules with tail_complete2
            if not bnd or "error" in bnd or found is False:
                typ2, subtype2 = ("AMBIG", "no_speech_found") if tail_complete2 else ("B", "text_incomplete_no_speech")
            elif not tail_complete2:
                typ2, subtype2 = "B", ("truncated_tail" if trailing_run >= 5 else "incomplete_scattered")
            elif loop_len >= 8 and len(tail_ins_seq) >= 8:
                typ2, subtype2 = "B", "loop_after_completion"
            elif trail is not None and trail >= 1.0:
                typ2 = "A"; subtype2 = "A_silent" if len(tail_ins_seq) <= max(5, 0.05 * len(ref)) else "A_noisy"
            elif trail is not None and trail <= 0.25:
                if len(hyp) > 1.2 * max(1, len(ref)): typ2, subtype2 = "B", "speech_to_cap_heavy_insertions"
                else: typ2, subtype2 = "AMBIG", "complete_at_cap_short_trail"
            else:
                typ2, subtype2 = "AMBIG", "complete_short_trail_0.25_1.0s"
            is_valid = bool(valid.get(lang, False))
            if (not is_valid) or (per is not None and per >= 0.50) or found is not True:
                quality = "LOW"
            elif per is not None and per < 0.35 and ((trail or 0) >= 2.0 or (trail or 9) <= 0.10):
                quality = "HIGH"
            else:
                quality = "MEDIUM"
            rows.append(dict(worker=a.worker, arm=label, panel=panel, primary=primary,
                filename=fn, seed=seed, language=lang, valid_language=is_valid,
                per=round(per, 4) if per is not None else None, edits=it.get("edits"),
                ref_len=it.get("ref_len"), hyp_len=len(hyp), align_dist=dist,
                n_match=sum(1 for o, _, _ in ops if o == "match"), n_sub=nsub, n_del=ndel, n_ins=nins,
                tail_complete=tail_complete, tail_del_last25pct=tail_del25,
                last_ref_op=last5[-1] if last5 else None,
                tail_ins_after_last_ref=len(tail_ins_seq), loop_repeat_len=loop_len,
                trailing_del_run=trailing_run, coverage=round(coverage, 4), tail_complete2=tail_complete2,
                type_v2=typ2, subtype_v2=subtype2,
                wav_found=wav.exists(), total_s=bnd.get("total_s"), speech_end_s=bnd.get("speech_end_s_est"),
                trail_s=trail, lead_s=bnd.get("lead_s_est"), speech_found=found,
                eos_len=len(eos), eos_max=round(eos_max, 3) if eos_max is not None else None,
                eos_argmax_frame=eos_argmax, type=typ, subtype=subtype, evidence_quality=quality))
            print(f"{label} {panel} {lang} {fn} s{seed} -> {typ}/{subtype} trail={trail} per={per} q={quality}", flush=True)
    fields = list(rows[0].keys()) if rows else []
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"WROTE {len(rows)} capped rows -> {a.out}")


if __name__ == "__main__":
    main()
