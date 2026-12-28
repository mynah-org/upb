#!/usr/bin/env python3
"""S0 parity comparison between free-run capture arms (ev dirs).

Compares paired items across arms: wav sha256 identity, EOS-trace array
exactness (max abs diff), trace length (stop frame) identity. Missing
items are reported as their own cell. usage (worker cpu.sh):
s0_parity.py OUT.json LABEL=EVDIR [LABEL=EVDIR ...]  (first dir = reference)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def load_arm(d):
    d = Path(d)
    traces = {}
    tp = d / "eos_traces.jsonl"
    if tp.exists():
        for line in open(tp):
            if line.strip():
                t = json.loads(line)
                traces[(t.get("filename"), t.get("seed"))] = np.asarray(t.get("eos") or [], dtype=np.float64)
    wavs = {w.name: w for w in (d / "wav").glob("*.wav")} if (d / "wav").exists() else {}
    return traces, wavs


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out_path = sys.argv[1]
    arms = {}
    for arg in sys.argv[2:]:
        lab, path = arg.split("=", 1)
        arms[lab] = load_arm(path)
    labels = list(arms)
    ref_lab = labels[0]
    ref_traces, ref_wavs = arms[ref_lab]
    report = {"reference": ref_lab, "arms": labels, "comparisons": {}}
    for lab in labels[1:]:
        traces, wavs = arms[lab]
        keys = sorted(set(ref_traces) | set(traces), key=lambda k: (str(k[0]), str(k[1])))
        rows = []
        n_ident_wav = n_ident_trace = n_ident_stop = n_both = 0
        first_div = None
        for k in keys:
            a, b = ref_traces.get(k), traces.get(k)
            wa = next((w for name, w in ref_wavs.items() if str(k[0]) in name and f"s{k[1]}" in name), None)
            wb = next((w for name, w in wavs.items() if str(k[0]) in name and f"s{k[1]}" in name), None)
            row = {"filename": k[0], "seed": k[1]}
            if a is None or b is None:
                row["status"] = "trace_missing_one_side"
            else:
                n_both += 1
                minlen = min(len(a), len(b))
                md = float(np.abs(a[:minlen] - b[:minlen]).max()) if minlen else 0.0
                row["eos_max_abs_diff_common_prefix"] = md
                row["len_ref"] = int(len(a)); row["len_other"] = int(len(b))
                row["stop_identical"] = bool(len(a) == len(b))
                if md == 0.0 and len(a) == len(b):
                    n_ident_trace += 1
                if len(a) == len(b):
                    n_ident_stop += 1
                elif first_div is None:
                    first_div = {"filename": k[0], "seed": k[1],
                                 "len_ref": int(len(a)), "len_other": int(len(b))}
            if wa is not None and wb is not None:
                row["wav_sha_identical"] = bool(sha(wa) == sha(wb))
                if row["wav_sha_identical"]:
                    n_ident_wav += 1
            else:
                row["wav_sha_identical"] = None
            rows.append(row)
        report["comparisons"][lab] = {
            "n_items_union": len(keys), "n_both_traces": n_both,
            "n_eos_trace_exact": n_ident_trace, "n_stop_identical": n_ident_stop,
            "n_wav_sha_identical": n_ident_wav,
            "first_stop_divergence": first_div, "rows": rows}
        print(lab, {"both": n_both, "trace_exact": n_ident_trace,
                    "stop_ident": n_ident_stop, "wav_ident": n_ident_wav,
                    "first_div": first_div})
    json.dump(report, open(out_path, "w"), indent=1, sort_keys=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
