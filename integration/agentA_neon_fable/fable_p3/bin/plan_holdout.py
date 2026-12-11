#!/usr/bin/env python3
"""CPU planning for the compositional holdout (P2). No torch.

Without --select: lists segments that can be held out (enough tokens, every feature supported by
other segments, a feature vector no other segment has). With --select: writes holdout.json and
reports what the split costs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_iface.data import apply_holdout, holdout_candidates, read_manifest, segment_counts  # noqa: E402
from upb_iface.ipa import active_features  # noqa: E402
from upb_iface.vocab import InterfaceVocab  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--eval-manifest", type=Path, action="append", required=True, help="dev and test manifests")
    ap.add_argument("--select", action="append", default=[], help="segment to hold out (repeatable)")
    ap.add_argument("--out", type=Path, help="holdout.json (required with --select)")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--max-train-loss", type=float, default=0.35, help="largest acceptable share of removed train rows")
    args = ap.parse_args()
    vocab = InterfaceVocab.from_json(json.loads(args.contract.read_text(encoding="utf-8")))
    cfg = vocab.cfg
    train = read_manifest(args.train_manifest)
    evals = [r for m in args.eval_manifest for r in read_manifest(m)]
    if not args.select:
        cands = holdout_candidates(train, cfg, args.min_count, args.min_support)
        print(json.dumps({"candidates": cands[:40], "note": "sorted by the share of training rows they remove"},
                         ensure_ascii=False, indent=2))
        return 0
    if not args.out:
        raise SystemExit("--out is required with --select")
    counts = segment_counts(train, cfg)
    held = set(args.select)
    unknown = sorted(held - set(counts))
    if unknown:
        raise SystemExit(f"segments not present in the training manifest: {unknown}")
    split = apply_holdout(train, evals, held, cfg)
    remaining = segment_counts(split["train"], cfg)
    report = {}
    for seg in sorted(held):
        fs = active_features(seg)
        support = {f: sorted(s for s in remaining if s not in held and f in active_features(s))[:12] for f in sorted(fs)}
        twins = sorted(s for s in remaining if s not in held and active_features(s) == fs)
        report[seg] = {"features": sorted(fs), "support": support, "min_support": min(len(v) for v in support.values()),
                       "identical_feature_segments_in_train": twins, "tokens_removed": counts[seg]}
    loss = split["removed_train_rows"] / len(train)
    problems = [f"{seg}: a feature has fewer than {args.min_support} supporting segments"
                for seg, r in report.items() if r["min_support"] < args.min_support]
    problems += [f"{seg}: {r['identical_feature_segments_in_train']} share its feature vector (the test would be trivial)"
                 for seg, r in report.items() if r["identical_feature_segments_in_train"]]
    if loss > args.max_train_loss:
        problems.append(f"holdout removes {loss:.0%} of the training rows")
    out = {"segments": sorted(held), "contract_sha256": vocab.to_json()["contract_sha256"], "report": report,
           "train_rows": len(train), "train_rows_kept": len(split["train"]), "eval_heldout_rows": len(split["eval_heldout"]),
           "eval_seen_rows": len(split["eval_seen"]), "problems": problems, "status": "BLOCKED" if problems else "PASS"}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "segments", "train_rows", "train_rows_kept", "eval_heldout_rows",
                                          "eval_seen_rows", "problems")}, ensure_ascii=False, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
