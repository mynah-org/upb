#!/usr/bin/env python3
"""Interface contract audit -- CPU only, no model weights, no GPU.

For each candidate symbol scheme it reports what the migration would cost:

* how many embedding rows already exist in the pretrained tokenizer and how many
  would have to be invented (an invented row starts from the mean of a few
  pretrained rows, so it is the expensive part of a migration);
* the sequence length distribution against the serving limit;
* which distinct symbols the factorized features cannot tell apart;
* which one-feature-apart symbol pairs exist (the usable material for a
  counterfactual feature direction).

Usage
-----
    python3 bin/audit_contract.py --tokenizer $M/tokenizer.json --n-bins 4006 \
        --sample --out run/contract_audit.json

    python3 bin/audit_contract.py --tokenizer $M/tokenizer.json --n-bins 4006 \
        --manifest data/train.jsonl --manifest data/dev.jsonl --out run/contract_audit.json

``--sample`` uses the illustrative multilingual inventory in ``upb_lab.samples``
(clearly labelled as such in the output); a real audit must pass ``--manifest``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_lab import ipa, samples  # noqa: E402
from upb_lab.features import DEFAULT_SPACE, collision_report, single_feature_pairs  # noqa: E402
from upb_lab.vocab import audit_vocabulary, build_vocabulary  # noqa: E402


def load_texts(manifests: list[str], use_sample: bool) -> tuple[list[str], str]:
    if manifests:
        texts: list[str] = []
        for path in manifests:
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("ipa"):
                    raise ValueError(f"{path}: a row has no 'ipa' field")
                texts.append(row["ipa"])
        return texts, "manifest:" + ",".join(manifests)
    if use_sample:
        return samples.all_texts(), "illustrative_sample (NOT corpus statistics)"
    raise SystemExit("pass --manifest FILE (repeatable) or --sample")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json of the pretrained model")
    parser.add_argument("--n-bins", type=int, required=True, help="tokenizer vocab size (config n_bins)")
    parser.add_argument("--manifest", action="append", default=[])
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--scheme", action="append", default=[],
                        help=f"repeatable; default {list(ipa.SCHEMES)}")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import tokenizers

    tokenizer = tokenizers.Tokenizer.from_file(args.tokenizer)
    if tokenizer.get_vocab_size() != args.n_bins:
        raise SystemExit(f"tokenizer vocab size {tokenizer.get_vocab_size()} != --n-bins {args.n_bins}")
    texts, source = load_texts(args.manifest, args.sample)
    schemes = args.scheme or list(ipa.SCHEMES)

    report = {
        "tokenizer": str(args.tokenizer),
        "n_bins": args.n_bins,
        "text_source": source,
        "rows": len(texts),
        "inventory": {k: (len(v) if isinstance(v, dict) else v)
                      for k, v in ipa.inventory(texts).items()},
        "schemes": {},
        "required_contrasts": samples.REQUIRED_CONTRASTS,
    }
    for scheme in schemes:
        vocab = build_vocabulary(texts, scheme, tokenizer, args.n_bins)
        share = vocab.native_share()
        audit = audit_vocabulary(vocab, texts)
        keys = sorted({k for k in vocab.rows if k not in ("▁",)})
        collisions = collision_report(keys, DEFAULT_SPACE)
        pairs = single_feature_pairs(keys, DEFAULT_SPACE)
        report["schemes"][scheme] = {
            "symbols": share["symbols"],
            "native_rows": share["native"],
            "invented_rows": share["invented"],
            "native_share": share["native_share"],
            "invented": [{"key": spec.key, "init_mode": spec.init_mode,
                          "init_sources": spec.init_sources}
                         for spec in vocab.invented()],
            "length": {k: audit[k] for k in ("mean_symbol_len", "p50_symbol_len",
                                             "p90_symbol_len", "max_symbol_len",
                                             "n_above_50", "n_above_200")},
            "oov_rate": audit["oov_rate"],
            "feature_collisions": collisions["n_collisions"],
            "feature_collision_examples": collisions["collisions"][:10],
            "feature_coverage": collisions["coverage"],
            "single_feature_pairs": {k: len(v) for k, v in pairs.items()},
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    summary = {scheme: {"native_share": round(v["native_share"], 3),
                        "invented": v["invented_rows"],
                        "p50_len": v["length"]["p50_symbol_len"],
                        "max_len": v["length"]["max_symbol_len"]}
               for scheme, v in report["schemes"].items()}
    print(json.dumps({"source": source, "rows": len(texts), "schemes": summary}, indent=1))


if __name__ == "__main__":
    main()
