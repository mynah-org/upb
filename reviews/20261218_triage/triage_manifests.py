#!/usr/bin/env python3
"""Item 3: manifest trailing-silence audit with stit.speech_bounds (existing audio only).

Manifests (dgx2, sha256 identical on dgx):
  replay_mixed.jsonl  exp/s1/seqrep_replay/        ebbb d45f...
  replay_dees.jsonl   staging-step3/               b415 a6e4... (task: dgx2 staging-step3)
  es_dose/R1.jsonl    exp/s1/es_dose/              849d 1c47...
  pt_dose/R1.jsonl    exp/s1/pt_dose/              e865 16cf...
Raw-line and filename-deduplicated (trainer-admitted) denominators both emitted:
the trainer dedups replay rows by filename (724-line DE slice -> 484 unique),
so the admitted-pool trail>0.25s fraction differs from the raw-line fraction.
Audio measured once per unique path (cache). Missing files counted, not dropped.
Usage (dgx2): PYTHONPATH=<stit>/src $UPB_STAGE/cpu.sh triage_manifests.py --out <per-row csv> --summary <summary csv>
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

MANIFESTS = [
    ("replay_mixed", "/home/gabriele/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"),
    ("replay_dees", "/home/gabriele/upb-runtime/staging-step3/replay_dees.jsonl"),
    ("es_dose_R1", "/home/gabriele/upb-runtime/exp/s1/es_dose/R1.jsonl"),
    ("pt_dose_R1", "/home/gabriele/upb-runtime/exp/s1/pt_dose/R1.jsonl"),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    from stit import speech_bounds
    cache, rows = {}, []
    for name, path in MANIFESTS:
        mrows = [json.loads(l) for l in open(path) if l.strip()]
        seen = set()
        for idx, r in enumerate(mrows):
            audio, lang, fn = r.get("audio"), r.get("language"), r.get("filename")
            dedup_first = fn not in seen
            seen.add(fn)
            if audio not in cache:
                if audio and Path(audio).exists():
                    try: cache[audio] = speech_bounds.measure_file(audio)
                    except Exception as e: cache[audio] = {"error": f"{type(e).__name__}: {e}", "speech_found": False}
                else:
                    cache[audio] = {"missing": True, "speech_found": False}
            b = cache[audio]
            rows.append(dict(manifest=name, manifest_sha256=sha(path) if idx == 0 else "",
                             row=idx, filename=fn, language=lang, audio=audio,
                             dedup_first=int(dedup_first), audio_missing=int(bool(b.get("missing"))),
                             measure_error=b.get("error", ""), speech_found=b.get("speech_found"),
                             total_s=b.get("total_s"), trail_s=b.get("trail_s_est"),
                             lead_s=b.get("lead_s_est"), duration_declared=r.get("duration")))
        print(f"{name}: {len(mrows)} rows, {len(cache)} unique audios so far", flush=True)
    fields = list(rows[0].keys())
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    # summary: manifest x language x {raw, dedup}
    def agg(sel):
        g = defaultdict(list)
        for r in sel: g[(r["manifest"], r["language"])].append(r)
        out = []
        for (mname, lang), rs in sorted(g.items()):
            for scope in ("raw", "dedup"):
                sub = rs if scope == "raw" else [r for r in rs if r["dedup_first"]]
                ok = [r for r in sub if r["trail_s"] not in (None, "")]
                trails = sorted(float(r["trail_s"]) for r in ok)
                def q(p): return trails[min(len(trails) - 1, int(p * len(trails)))] if trails else None
                out.append(dict(manifest=mname, language=lang, scope=scope, n=len(sub),
                    n_missing=sum(r["audio_missing"] for r in sub),
                    n_no_speech_found=sum(1 for r in sub if r["speech_found"] is not True),
                    n_measured=len(ok),
                    frac_trail_gt_0_25=round(sum(1 for t in trails if t > 0.25) / len(ok), 4) if ok else None,
                    frac_trail_gt_0_5=round(sum(1 for t in trails if t > 0.5) / len(ok), 4) if ok else None,
                    frac_trail_gt_1_0=round(sum(1 for t in trails if t > 1.0) / len(ok), 4) if ok else None,
                    trail_median_s=q(0.5), trail_p90_s=q(0.9)))
        return out
    summ = agg(rows)
    with open(a.summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    print(f"WROTE {len(rows)} rows -> {a.out}; summary -> {a.summary}")


if __name__ == "__main__":
    main()
