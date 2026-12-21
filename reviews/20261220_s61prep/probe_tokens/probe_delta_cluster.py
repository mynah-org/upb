#!/usr/bin/env python3
"""Corrected probe paired-delta CI (REVIEW F6): speaker-cluster paired
bootstrap. Pairing mirrors probe_recompute.py: key (item, phone,
position) + occurrence index in file order, marked members only.
FAILS CLOSED (SystemExit) unless file-order sequences of (item, phone,
position, speaker) match ARFS0 exactly and every paired token's speaker
agrees (Neon #14 preliminary defect 4).
B=20000, seed 20261219. Pure python; run: probe_delta_cluster.py OUT.json
(token files resolved next to this script)."""
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = 20000
SEED = 20261219
PAIRS = ["q|k", "ʕ|ħ", "ħ|h", "sˤ|s"]


def load(name):
    return [json.loads(l) for l in open(HERE / name, encoding="utf-8")
            if json.loads(l).get("source") == "cv17"]


def seq(rows, pair, member):
    return [(r["item"], r["phone"], r["position"], r["speaker"])
            for r in rows if r["pair"] == pair and r["member"] == member]


def keyed(rs):
    c = collections.Counter()
    d = {}
    for r in rs:
        k = (r["item"], r["phone"], r["position"])
        idx = c[k]
        c[k] += 1
        d[(k, idx)] = r
    return d


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "probe_delta_cluster.json"
    arms = []
    for a in sys.argv[2:]:
        label, _, fname = a.partition("=")
        arms.append((label, fname))
    if not arms:
        arms = [("A1", "a1_tokens.jsonl"), ("A2", "a2_tokens.jsonl")]
    base_rows = load("arfs0_tokens.jsonl")
    out = {}
    for arm, fname in arms:
        rows = load(fname)
        out[arm] = {}
        for pair in PAIRS:
            parity = seq(rows, pair, "marked") == seq(base_rows, pair, "marked")
            if not parity:
                raise SystemExit(f"FAILED: {arm} {pair} file-order mismatch vs ARFS0 (fail-closed)")
            ma = [r for r in rows if r["pair"] == pair and r["member"] == "marked"]
            mb = [r for r in base_rows if r["pair"] == pair and r["member"] == "marked"]
            A, Bs = keyed(ma), keyed(mb)
            common = sorted(set(A) & set(Bs), key=str)
            diffs_by_spk = collections.defaultdict(list)
            spk_mismatch = 0
            for k in common:
                if A[k]["speaker"] != Bs[k]["speaker"]:
                    spk_mismatch += 1
                    raise SystemExit(f"FAILED: {arm} {pair} speaker mismatch at {k} (fail-closed)")
                diffs_by_spk[A[k]["speaker"]].append(
                    bool(A[k]["judged_marked"]) - bool(Bs[k]["judged_marked"]))
            diffs = [d for v in diffs_by_spk.values() for d in v]
            spks = sorted(diffs_by_spk)
            rng = random.Random(SEED)
            means = []
            for _ in range(B):
                samp = []
                for _ in range(len(spks)):
                    samp.extend(diffs_by_spk[spks[rng.randrange(len(spks))]])
                means.append(sum(samp) / len(samp))
            means.sort()
            out[arm][pair] = {
                "n_common": len(diffs),
                "delta_recall": sum(diffs) / len(diffs) if diffs else None,
                "delta_ci95_speakercluster": [means[int(0.025 * (B - 1))],
                                              means[int(0.975 * (B - 1))]] if means else [None, None],
                "speakers": len(spks),
                "file_order_parity_marked": parity,
                "speaker_mismatch_paired": spk_mismatch,
            }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
