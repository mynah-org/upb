#!/usr/bin/env python3
"""CPU audit for IPA coverage, segmentation and Pocket prefix length.

This is a preflight contract, not an acoustic evaluator.  It reports the
native Unigram vocabulary coverage and compares current Unigram lengths with
gesture and compact-segment hypotheses without pretending that a character
string is a valid acoustic segmentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path


SEQUENTIAL_MODIFIERS = set("ːˑʰʷʲˠˤˈˌ")
TEXT_KEYS = (
    "ipa",
    "phonemes",
    "phoneme",
    "text",
    "transcription",
    "sentence",
    "utterance",
    "target_text",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_text(value: object) -> str | None:
    if isinstance(value, dict):
        for key in TEXT_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            found = extract_text(candidate)
            if found:
                return found
    elif isinstance(value, list):
        for candidate in value:
            found = extract_text(candidate)
            if found:
                return found
    return None


def read_texts(paths: list[Path], limit: int) -> tuple[list[str], dict[str, int]]:
    texts: list[str] = []
    counts: Counter[str] = Counter()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = extract_text(value)
            if text:
                text = unicodedata.normalize("NFC", text)
                texts.append(text)
                counts[str(path)] += 1
                if limit and len(texts) >= limit:
                    return texts, dict(counts)
    return texts, dict(counts)


def graphemes(text: str) -> list[str]:
    clusters: list[str] = []
    for char in unicodedata.normalize("NFC", text):
        if char.isspace():
            continue
        if unicodedata.combining(char) and clusters:
            clusters[-1] += char
        else:
            clusters.append(char)
    return clusters


def compact_segments(text: str) -> list[str]:
    segments: list[str] = []
    for cluster in graphemes(text):
        if cluster in SEQUENTIAL_MODIFIERS:
            segments.append(cluster)
        else:
            segments.append(cluster)
    return segments


def quantiles(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p90": None, "p99": None, "max": None}
    ordered = sorted(values)

    def percentile(q: float) -> int:
        index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
        return int(ordered[index])

    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p99": percentile(0.99),
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tokenizer_data = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    vocab_rows = tokenizer_data.get("model", {}).get("vocab", [])
    vocab = {str(row[0]) for row in vocab_rows if isinstance(row, list) and row}
    added = {str(row.get("content")) for row in tokenizer_data.get("added_tokens", []) if row.get("content")}
    all_tokens = vocab | added
    byte_tokens = sorted(token for token in all_tokens if token.startswith("<0x") and token.endswith(">"))
    texts, source_counts = read_texts(args.manifest, args.limit)

    native_chars = sorted({char for text in texts for char in graphemes(text) if len(char) == 1 and char in all_tokens})
    chars = sorted({char for text in texts for char in graphemes(text) if len(char) == 1})
    native_coverage = {char: char in all_tokens for char in chars}

    unigram_lengths: list[int] = []
    gesture_lengths: list[int] = []
    compact_lengths: list[int] = []
    standalone_frequency: Counter[str] = Counter()
    fallback_counts: Counter[str] = Counter()
    examples: list[dict] = []
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        for text in texts:
            encoded = tokenizer.encode(text)
            tokens = encoded.tokens
            unigram_lengths.append(len(tokens))
            gesture = graphemes(text)
            compact = compact_segments(text)
            gesture_lengths.append(len(gesture))
            compact_lengths.append(len(compact))
            for token in tokens:
                standalone_frequency[token] += 1
                if token.startswith("<0x"):
                    fallback_counts[token] += 1
            if len(examples) < 20:
                examples.append({"text": text, "tokens": tokens, "gesture": gesture, "compact": compact})
    except ImportError as exc:
        raise RuntimeError("the tokenizers package is required for the CPU audit") from exc

    result = {
        "status": "COMPLETE",
        "experiment": "p0_tokenizer_length_audit",
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": sha256(args.tokenizer),
        "vocab_size": len(all_tokens),
        "byte_fallback_tokens": byte_tokens,
        "source_manifests": source_counts,
        "rows": len(texts),
        "native_single_character_coverage": {
            "observed_characters": len(chars),
            "native_rows": len(native_chars),
            "missing_rows": [char for char, present in native_coverage.items() if not present],
        },
        "lengths": {
            "unigram": quantiles(unigram_lengths),
            "gesture": quantiles(gesture_lengths),
            "compact_segment_modifier": quantiles(compact_lengths),
            "unigram_over_50": sum(value > 50 for value in unigram_lengths),
            "gesture_over_50": sum(value > 50 for value in gesture_lengths),
            "compact_over_50": sum(value > 50 for value in compact_lengths),
        },
        "standalone_token_frequency": standalone_frequency.most_common(100),
        "byte_fallback_frequency": fallback_counts.most_common(100),
        "examples": examples,
        "interpretation": "Coverage and length are prerequisites for segmentation migration; neither validates acoustic realization.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "rows": len(texts), "lengths": result["lengths"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
