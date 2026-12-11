#!/usr/bin/env python3
"""CPU preflight: build and audit the interface contract for a tokenizer and a set of manifests.

No torch, no model. Needs only ``tokenizers`` and the manifests. Writes
``interface_contract.json`` and ``preflight_report.json``; exits non-zero on a blocking finding.

Blocking findings
  * unknown IPA characters (not described by the feature inventory)
  * the tokenizer does not use the word-start marker, or word-by-word encoding differs
    from sentence encoding (mixed segmentation would then be ill-defined)
  * the ``speaker`` field groups rows with the same text (it is a sentence id, not a speaker)
  * too few rows have a same-speaker prompt from another utterance
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_iface.data import assign_prompts, file_sha256, read_manifest, segment_counts  # noqa: E402
from upb_iface.ipa import SegmentationConfig, UnknownSymbol, normalize_text, segment_features, segment_text  # noqa: E402
from upb_iface.vocab import MARKER, InterfaceVocab, check_word_additivity, native_id  # noqa: E402


def parse_char_map(items: list[str]) -> tuple[tuple[str, str], ...]:
    out = []
    for item in items:
        src, _, dst = item.partition("=")
        if not src or not dst:
            raise SystemExit(f"--char-map expects SRC=DST, got {item!r}")
        out.append((src, dst))
    return tuple(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json of the pretrained model")
    ap.add_argument("--n-bins", type=int, required=True)
    ap.add_argument("--manifest", type=Path, action="append", required=True, help="every manifest the experiment reads")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stress", choices=("separate", "attach"), default="separate")
    ap.add_argument("--sequential-modifier", action="append", default=[], help="e.g. ː or ʰ (repeatable)")
    ap.add_argument("--char-map", action="append", default=[], help="explicit rewrite SRC=DST (repeatable)")
    ap.add_argument("--no-reuse-native", action="store_true", help="give every segment its own created row (P2)")
    ap.add_argument("--lang-tokens", action="store_true", help="add one language token row per language")
    ap.add_argument("--min-prompt-coverage", type=float, default=0.9)
    ap.add_argument("--prompt-seed", type=int, default=20261201)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    cfg = SegmentationConfig(stress=args.stress, sequential_modifiers=tuple(args.sequential_modifier),
                             char_map=parse_char_map(args.char_map))
    rows = [r for m in args.manifest for r in read_manifest(m)]
    texts = [r["ipa"] for r in rows]
    blocking: list[str] = []
    report: dict = {"tokenizer_sha256": file_sha256(args.tokenizer), "n_bins": args.n_bins,
                    "manifests": {str(m): file_sha256(m) for m in args.manifest}, "rows": len(rows),
                    "segmentation": cfg.to_json()}

    # --- characters -----------------------------------------------------------------
    chars = Counter(c for t in texts for c in t)
    report["ascii_g_count"], report["ipa_g_count"] = chars.get("g", 0), chars.get("ɡ", 0)
    if chars.get("g") and chars.get("ɡ") and not any(s in ("g", "ɡ") for s, _ in cfg.char_map):
        blocking.append("both ASCII g and IPA ɡ occur; choose one with --char-map g=ɡ (or ɡ=g) so that "
                        "one phone has one row")
    report["non_nfc_rows"] = sum(1 for t in texts if unicodedata.normalize("NFC", t) != t)
    norm = getattr(tok, "normalizer", None)
    report["tokenizer_normalizer"] = type(norm).__name__ if norm is not None else None
    if norm is not None:
        def normalised(c: str) -> str:
            # the word-start marker and surrounding spaces are added by design, not a rewrite
            return norm.normalize_str(c).replace(MARKER, "").strip()

        changed = Counter()
        for c in chars:
            if not c.isspace() and unicodedata.normalize("NFC", normalised(c)) != unicodedata.normalize("NFC", c):
                changed[c] += chars[c]
        report["chars_rewritten_by_tokenizer_normalizer"] = {
            f"U+{ord(c):04X} {c}": {"count": n, "becomes": normalised(c)} for c, n in changed.most_common()}
        if changed:
            blocking.append("the tokenizer normaliser rewrites IPA characters (see report); a phone that the "
                            "tokenizer cannot distinguish cannot be re-keyed from its rows")

    # --- segments and features ------------------------------------------------------
    unknown: Counter = Counter()
    for seg in segment_counts(rows, cfg):
        try:
            segment_features(seg)
        except UnknownSymbol as e:
            unknown[str(e)] += 1
    if unknown:
        blocking.append(f"{len(unknown)} segment types contain characters outside the feature inventory")
    report["unknown_segments"] = list(unknown)[:50]

    # --- tokenizer behaviour --------------------------------------------------------
    try:
        vocab = InterfaceVocab.build(texts, tok, args.n_bins, cfg, reuse_native=not args.no_reuse_native,
                                     languages=[r["language"] for r in rows] if args.lang_tokens else None)
    except Exception as e:  # ContractError and anything the tokenizer raises
        print(json.dumps({"status": "BLOCKED", "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False, indent=2))
        return 2
    non_additive = check_word_additivity(tok, texts, cfg)
    report["non_additive_rows"] = len(non_additive)
    if non_additive:
        blocking.append(f"{len(non_additive)} rows encode differently word by word than as a sentence")
    counts = segment_counts(rows, cfg)
    keys = Counter()
    for t in texts:
        for word in segment_text(t, cfg):
            for i, seg in enumerate(word):
                keys[(MARKER if i == 0 else "") + seg] += 1
    by_kind: dict[str, dict] = defaultdict(lambda: {"types": 0, "tokens": 0})
    for key, n in keys.items():
        k = vocab.rows[key].init_kind
        by_kind[k]["types"] += 1
        by_kind[k]["tokens"] += n
    report["row_sources"] = dict(by_kind)
    total = sum(keys.values())
    report["native_token_share"] = sum(n for k, n in keys.items()
                                       if native_id(tok, vocab.rows[k].segment, vocab.rows[k].initial, args.n_bins)
                                       is not None) / max(1, total)
    report["created_rows"] = [r.to_json() for r in vocab.created][:400]
    report["segment_types"], report["total_rows"] = len(counts), vocab.total_rows
    uni = [len(tok.encode(normalize_text(t, cfg)).ids) for t in texts]
    comp = [len(vocab.compact_ids(t)) for t in texts]

    def pct(v, q):
        return sorted(v)[min(len(v) - 1, int(q * len(v)))]

    report["token_length"] = {name: {"mean": sum(v) / len(v), "p50": pct(v, .5), "p90": pct(v, .9), "p99": pct(v, .99),
                                     "max": max(v)} for name, v in (("unigram", uni), ("compact", comp))}

    # --- speakers and prompts -------------------------------------------------------
    by_speaker: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_speaker[(r["language"], str(r["speaker"]))].append(r["ipa"])
    multi = [v for v in by_speaker.values() if len(v) > 1]
    same_text = sum(1 for v in multi if len(set(v)) == 1)
    report["speaker_groups"], report["speaker_groups_single_text"] = len(by_speaker), same_text
    if multi and same_text / len(multi) > 0.5:
        blocking.append("more than half of the multi-row 'speaker' groups contain a single text: the field is "
                        "a sentence id, not a speaker. Same-speaker prompts would leak the target text. Use a "
                        "corpus with real speaker ids (for example the reader id of MLS file names)")
    kept, dropped = assign_prompts(rows, rows, args.prompt_seed)
    report["prompt_coverage"] = len(kept) / len(rows)
    if report["prompt_coverage"] < args.min_prompt_coverage:
        blocking.append(f"only {report['prompt_coverage']:.1%} of rows have a same-speaker prompt from "
                        f"another utterance (need {args.min_prompt_coverage:.0%})")

    args.out.mkdir(parents=True, exist_ok=True)
    contract = vocab.to_json()
    (args.out / "interface_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n",
                                                      encoding="utf-8")
    report["contract_sha256"] = contract["contract_sha256"]
    report["blocking"] = blocking
    report["status"] = "BLOCKED" if blocking else "PASS"
    (args.out / "preflight_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "blocking", "rows", "segment_types", "total_rows",
                                             "native_token_share", "row_sources", "token_length",
                                             "prompt_coverage", "contract_sha256")}, ensure_ascii=False, indent=2))
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
