#!/usr/bin/env python3
"""Compare immutable G1 IPA with the candidate MIT rule frontend."""

from __future__ import annotations

import argparse
from collections import Counter
import difflib
import hashlib
import importlib
import json
from pathlib import Path
import sys
import unicodedata


G1_LANGS = ("cs", "en", "hi", "it", "sw", "xh", "yo")
CANDIDATE_MIT_TABLE_LANGS = frozenset(("sw", "xh", "yo"))
CANDIDATE_CLEAN_ROUTE = "CANDIDATE_RULE_EXECUTION_CLEAN"
EDGE_PUNCTUATION_ALLOWLIST = frozenset(",.!?;:…()[]{}\"“”«»、。，！？")
UNSAFE_EVENTS = (
    "unmapped_passthrough",
    "combining_mark_dropped",
    "diacritic_base_fallback",
    "schema_unknown",
    "mixed_punctuation_token",
    "word_separator_removed",
    "trace_implementation_mismatch",
    "trace_ipa_clean_mismatch",
    "historical_schema_unknown",
    "punctuation_token_removed",
    "punctuation_passthrough_cleaned",
    "apostrophe_stripped",
    "input_hyphen_removed",
    "input_leading_quote_stripped",
    "input_lossy_norm_deletion",
    "input_unexpected_norm_mutation",
    "orthography_word_count_changed",
    "orthography_token_changed",
    "orthography_edge_unexpected_stripped",
    "non_ascii_whitespace",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _record_mutation(events: Counter, name: str, amount: int = 1) -> None:
    if amount:
        events[name] += amount


def expected_rule_input(word: str, backend, rule_g2p) -> str:
    """Return the explicitly declared spelling normalization contract."""
    apostrophes = getattr(rule_g2p, "APOS", "'’‘`")
    expected = unicodedata.normalize("NFC", word).lower()
    expected = "".join("'" if char in apostrophes else char for char in expected if char != "-")
    for rewrite, replacement in getattr(backend, "pre", []) or []:
        expected = rewrite.sub(replacement, expected)
    return expected.lstrip("'")


def trace_rule_word(word: str, backend, rule_g2p) -> tuple[str, Counter, bool]:
    """Reproduce and audit the pinned apply_rules plus backend rewrites."""
    w = rule_g2p.norm_word(word, pre=getattr(backend, "pre", None))
    events = Counter()
    apostrophe_chars = getattr(rule_g2p, "APOS", "'’‘`")
    if w != word:
        _record_mutation(events, "norm_word_changed")
    backtick = chr(0x60)
    if w.count("-") < word.count("-"):
        _record_mutation(events, "input_hyphen_removed", word.count("-") - w.count("-"))
    original_non_ascii_apostrophes = sum(ch in apostrophe_chars and ch != "'" for ch in word)
    if original_non_ascii_apostrophes:
        _record_mutation(events, "input_apostrophe_normalized", original_non_ascii_apostrophes)
    if word.startswith(("'", "’", "‘", backtick)) and not w.startswith(("'", "’", "‘", backtick)):
        _record_mutation(events, "input_leading_quote_stripped")
    normalized_input = unicodedata.normalize("NFC", word).lower()
    normalized_input = "".join("'" if ch in apostrophe_chars else ch for ch in normalized_input)
    hyphen_free = normalized_input.replace("-", "")
    deletion_count = sum(
        max(0, (i2 - i1) - (j2 - j1)) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=hyphen_free, b=w, autojunk=False
        ).get_opcodes() if tag in ("delete", "replace")
    )
    if deletion_count:
        _record_mutation(events, "input_lossy_norm_deletion", deletion_count)
    expected = normalized_input.replace("-", "")
    for rewrite, replacement in getattr(backend, "pre", []) or []:
        rewritten = rewrite.sub(replacement, expected)
        if rewritten != expected:
            _record_mutation(events, "input_pre_rewrite")
        expected = rewritten
    expected = expected.lstrip("'")
    if w != expected:
        _record_mutation(events, "input_unexpected_norm_mutation")

    rules = backend.rules
    longest = max((len(k) for k in rules), default=1)
    pieces: list[str] = []
    i = 0
    while i < len(w):
        matched = False
        for n in range(min(longest, len(w) - i), 0, -1):
            piece = w[i : i + n]
            if piece in rules:
                pieces.append(rules[piece])
                i += n
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        base = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
        if unicodedata.category(ch).startswith("P"):
            kind = "punctuation_passthrough_cleaned"
        elif not base:
            kind = "combining_mark_dropped"
        elif base in rules:
            kind = "diacritic_base_fallback"
        else:
            kind = "unmapped_passthrough"
        events[kind] += 1
        events[f"{kind}:U+{ord(ch):04X}"] += 1
        pieces.append(rules.get(base, base))
        i += 1

    traced = "".join(pieces)
    if "'" in traced:
        _record_mutation(events, "apostrophe_stripped", traced.count("'"))
    traced = traced.replace("'", "")
    for rewrite, replacement in getattr(backend, "rewrites", []):
        if hasattr(rewrite, "sub"):
            traced = rewrite.sub(replacement, traced)
        else:
            traced = traced.replace(rewrite, replacement)
    traced = unicodedata.normalize("NFC", traced)
    actual = backend.phonemize([word])[0]
    return traced, events, traced == actual


def trace_ipa_clean(text: str, keep_stress: bool, ipa_words) -> tuple[str, Counter]:
    """Reproduce ipa_words.clean while recording every mutation."""
    events = Counter()
    if any(ch.isspace() and ch != " " for ch in text):
        _record_mutation(events, "non_ascii_whitespace")
    cleaned = text.strip()
    if cleaned != text:
        _record_mutation(events, "ipa_outer_whitespace_removed")
    if " " in cleaned or "-" in cleaned:
        _record_mutation(events, "word_separator_removed", cleaned.count(" ") + cleaned.count("-"))
    cleaned = cleaned.replace(" ", "").replace("-", "")
    if not keep_stress:
        removed = len(ipa_words.STRESS.findall(cleaned))
        _record_mutation(events, "stress_removed", removed)
        cleaned = ipa_words.STRESS.sub("", cleaned)
    tied = ipa_words.tie(cleaned)
    _record_mutation(events, "affricate_tie_normalized", int(tied != cleaned))
    return tied, events


def normalize_mit_word(text: str, schema_v3) -> tuple[str, Counter]:
    """Normalize MIT output through deployed UPB segmentation, recording deletion."""
    v2 = schema_v3.v2
    cfg = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
    audit = Counter()
    out: list[str] = []
    for token in v2.segment_utterance(text, cfg):
        parsed = schema_v3.parse(token.text)
        for ch in parsed.unknown:
            audit["schema_unknown"] += 1
            audit[f"schema_unknown:U+{ord(ch):04X}"] += 1
        raw_nfd = unicodedata.normalize("NFD", token.text)
        if parsed.punct:
            if raw_nfd and all(ch in v2.PUNCTUATION for ch in raw_nfd):
                audit["punctuation_token_removed"] += 1
                for ch in raw_nfd:
                    audit[f"punctuation_token_removed:U+{ord(ch):04X}"] += 1
                continue
            audit["mixed_punctuation_token"] += 1
        out.append(token.text)
    return "".join(out), audit


def classify_route(fallback: Counter, selected_cleanup: Counter, historical_unknown: int,
                   alignment_ok: bool, control_cleanup: Counter | None = None) -> str:
    """Classify one row; the production gate is pure and directly testable."""
    if not alignment_ok:
        return "WORD_ALIGNMENT_MISMATCH"
    events = list(fallback.items()) + list(selected_cleanup.items())
    if control_cleanup:
        events += [(key, value) for key, value in control_cleanup.items() if key != "stress_removed"]
    if historical_unknown:
        return "UNSAFE_TRANSFORM"
    if any(value > 0 and key.startswith(UNSAFE_EVENTS) for key, value in events):
        return "UNSAFE_TRANSFORM"
    if any(value > 0 for _, value in events):
        return "TRANSFORM_NON_IDENTITY"
    return CANDIDATE_CLEAN_ROUTE


def unsafe_input_mutations(input_mutations: Counter) -> Counter:
    """Select lossy spelling normalization events that must reach the production gate."""
    return Counter({
        key: value for key, value in input_mutations.items()
        if key in (
            "input_hyphen_removed",
            "input_leading_quote_stripped",
            "input_lossy_norm_deletion",
            "input_unexpected_norm_mutation",
            "orthography_word_count_changed",
            "orthography_token_changed",
            "orthography_edge_unexpected_stripped",
            "non_ascii_whitespace",
        )
    })


def audit_words_of(raw_text: str, normalized_words: list[str]) -> Counter:
    """Record punctuation/token cleanup before the G2P frontend is invoked."""
    raw_words = raw_text.split()
    events = Counter()
    if any(char.isspace() and char != " " for char in raw_text):
        events["non_ascii_whitespace"] += 1
    if len(raw_words) != len(normalized_words):
        events["orthography_word_count_changed"] += abs(len(raw_words) - len(normalized_words))
    trimmed_words = []
    for raw in raw_words:
        trimmed = raw
        removed = []
        while trimmed and unicodedata.category(trimmed[0]).startswith(("P", "S")):
            removed.append(trimmed[0])
            trimmed = trimmed[1:]
        while trimmed and unicodedata.category(trimmed[-1]).startswith(("P", "S")):
            removed.append(trimmed[-1])
            trimmed = trimmed[:-1]
        trimmed_words.append(trimmed)
        if removed:
            event = (
                "orthography_edge_punctuation_stripped"
                if all(char in EDGE_PUNCTUATION_ALLOWLIST for char in removed)
                else "orthography_edge_unexpected_stripped"
            )
            events[event] += 1
            for char in removed:
                events[f"{event}:U+{ord(char):04X}"] += 1
    if len(raw_words) == len(normalized_words):
        for trimmed, normalized in zip(trimmed_words, normalized_words):
            if trimmed != normalized:
                events["orthography_token_changed"] += 1
    return events


def _schema_tokens(text: str, schema_v3) -> list[tuple[int, int, str, bool, bool]]:
    v2 = schema_v3.v2
    cfg = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
    norm = v2.normalize_ipa(text, cfg)
    out = []
    for word_index, raw_word in enumerate(norm.split()):
        segments = v2.segment_word(raw_word, cfg)
        for segment_index, segment in enumerate(segments):
            out.append((word_index, segment_index, segment, segment_index == 0, segment_index == len(segments) - 1))
    return out


def _lane_signature(vector: list[float], schema_v3, lane_name: str) -> list[float]:
    start, end = schema_v3.LANES[lane_name]
    return list(vector[start:end])


def _schema_vector(segment: str, word_initial: bool, word_final: bool, schema_v3) -> list[float]:
    """Use the deployed v3 API while accepting its pre-boundary-mode signature."""
    try:
        return schema_v3.segment_feature_vector(segment, word_initial, word_final, boundary_mode="none")
    except TypeError as exc:
        if "boundary_mode" not in str(exc):
            raise
        return schema_v3.segment_feature_vector(segment, word_initial, word_final)


def schema_metrics(text: str, schema_v3) -> dict:
    """Compare schema lanes with token, bearer and prosodic-event positions."""
    metrics = {
        "phoneme_atoms": 0,
        "stress": 0,
        "quantity_events": 0,
        "syllabic_events": 0,
        "tone_bearer_tokens": 0,
        "tone_active_features": 0,
        "non_tone_modifier_events": 0,
        "unknown_chars": 0,
        "segments": 0,
        "segment_grid": [],
        "bearer_signature": [],
        "core_signature": [],
        "modifier_signature": [],
        "modifier_sequence": [],
        "modifier_anchor_signature": [],
        "quantity_signature": [],
        "quantity_anchor_signature": [],
        "quantity_active_signature": [],
        "syllabic_active_signature": [],
        "stress_signature": [],
        "stress_sequence": [],
        "stress_anchor_signature": [],
        "stress_active_signature": [],
        "tone_signature": [],
        "tone_sequence": [],
        "tone_anchor_signature": [],
        "tone_active_signature": [],
        "unknown_signature": [],
        "base_sequence": [],
    }
    tokens = _schema_tokens(text, schema_v3)
    infos: list[dict] = []
    bearer_ordinals: dict[int, int] = Counter()
    for word_index, segment_index, segment, word_initial, word_final in tokens:
        parsed = schema_v3.parse(segment)
        vector = _schema_vector(segment, word_initial, word_final, schema_v3)
        core = _lane_signature(vector, schema_v3, "core")
        modifiers = _lane_signature(vector, schema_v3, "modifier")
        tone = _lane_signature(vector, schema_v3, "tone")
        modifier_names = [
            name for name, value in zip(schema_v3.MODIFIER_NAMES, modifiers)
            if value and name not in ("stress_primary", "stress_secondary")
        ]
        quantity_names = [name for name in modifier_names if name in schema_v3.QUANTITY_MODIFIERS]
        syllabic_names = [name for name in modifier_names if name in ("syllabic", "nonsyllabic")]
        articulatory_modifier_names = [
            name for name in modifier_names if name not in quantity_names and name not in syllabic_names
        ]
        stress_names = [name for name in ("stress_primary", "stress_secondary") if name in parsed.flags]
        base_table = getattr(schema_v3.v2, "BASES_V2", schema_v3.v2.BASES)
        vowel_atoms = sum(
            1 for base in parsed.bases
            if base in base_table and base_table[base].get("kind") == "vowel"
        )
        is_bearer = bool(vowel_atoms) or "syllabic" in parsed.flags
        bearer_width = max(1, vowel_atoms) if is_bearer else 0
        bearer_ordinal = bearer_ordinals[word_index]
        if is_bearer:
            bearer_ordinals[word_index] += bearer_width
        infos.append({
            "word_index": word_index,
            "segment_index": segment_index,
            "segment": segment,
            "parsed": parsed,
            "vector": vector,
            "core": core,
            "tone": tone,
            "modifier_names": modifier_names,
            "quantity_names": quantity_names,
            "syllabic_names": syllabic_names,
            "articulatory_modifier_names": articulatory_modifier_names,
            "stress_names": stress_names,
            "is_bearer": is_bearer,
            "bearer_width": bearer_width,
            "bearer_ordinal": bearer_ordinal,
        })

    last_segment: dict[int, int] = {}
    for info in infos:
        last_segment[info["word_index"]] = max(last_segment.get(info["word_index"], -1), info["segment_index"])
    next_bearer: dict[tuple[int, int], tuple[int, int]] = {}
    next_seen: dict[int, int] = dict(bearer_ordinals)
    next_seen_nonbearer_bases: dict[int, int] = {word: 0 for word in last_segment}
    for info in reversed(infos):
        key = (info["word_index"], info["segment_index"])
        if info["is_bearer"]:
            next_seen[info["word_index"]] = info["bearer_ordinal"]
            next_seen_nonbearer_bases[info["word_index"]] = 0
        else:
            next_seen_nonbearer_bases[info["word_index"]] += len(info["parsed"].bases)
        next_bearer[key] = (
            next_seen.get(info["word_index"], 0),
            -next_seen_nonbearer_bases.get(info["word_index"], len(info["parsed"].bases)),
        )
    for info in infos:
        word_index = info["word_index"]
        segment_index = info["segment_index"]
        parsed = info["parsed"]
        core = info["core"]
        modifier_names = info["modifier_names"]
        articulatory_modifier_names = info["articulatory_modifier_names"]
        tone = info["tone"]
        quantity_names = info["quantity_names"]
        stress_names = info["stress_names"]
        if info["is_bearer"]:
            prosodic_anchor = [word_index, info["bearer_ordinal"], "bearer"]
        else:
            next_ordinal, relative_base_offset = next_bearer[(word_index, segment_index)]
            prosodic_anchor = [word_index, next_ordinal, "nonbearer", relative_base_offset]
        metrics["phoneme_atoms"] += len(parsed.bases)
        metrics["stress"] += len(stress_names)
        metrics["quantity_events"] += len(quantity_names)
        metrics["syllabic_events"] += len(info["syllabic_names"])
        metrics["tone_bearer_tokens"] += int(any(tone))
        metrics["tone_active_features"] += sum(1 for value in tone if value)
        metrics["non_tone_modifier_events"] += len(articulatory_modifier_names)
        metrics["unknown_chars"] += len(parsed.unknown)
        metrics["segments"] += 1
        metrics["segment_grid"].append([word_index, segment_index])
        if info["is_bearer"]:
            metrics["bearer_signature"].append([word_index, info["bearer_ordinal"], info["bearer_width"]])
        metrics["core_signature"].append([word_index, segment_index, core])
        metrics["modifier_signature"].append([word_index, segment_index, modifier_names])
        metrics["modifier_anchor_signature"].append([word_index, segment_index, info["articulatory_modifier_names"]])
        metrics["quantity_signature"].append([word_index, segment_index, quantity_names])
        metrics["quantity_anchor_signature"].append([word_index, segment_index, quantity_names])
        if modifier_names:
            metrics["modifier_sequence"].append([word_index, modifier_names])
        metrics["stress_anchor_signature"].append([word_index, segment_index, stress_names])
        if stress_names:
            metrics["stress_signature"].append([word_index, segment_index, stress_names])
            metrics["stress_sequence"].append([word_index, stress_names])
        metrics["tone_anchor_signature"].append([word_index, segment_index, tone])
        if any(tone):
            metrics["tone_signature"].append([word_index, segment_index, tone])
            metrics["tone_sequence"].append([word_index, tone])
        if parsed.unknown:
            metrics["unknown_signature"].append([word_index, segment_index, parsed.unknown])
        if quantity_names:
            metrics["quantity_active_signature"].append([*prosodic_anchor, quantity_names])
        if info["syllabic_names"]:
            metrics["syllabic_active_signature"].append([*prosodic_anchor, info["syllabic_names"]])
        if stress_names:
            metrics["stress_active_signature"].append([*prosodic_anchor, stress_names])
        if any(tone):
            metrics["tone_active_signature"].append([*prosodic_anchor, tone])
        metrics["base_sequence"].extend(parsed.bases)
    return metrics


def canonical_ipa(text: str, schema_v3) -> str:
    cfg = schema_v3.v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
    return schema_v3.v2.normalize_ipa(text, cfg)


def strip_stress(text: str, schema_v3) -> str:
    return "".join(ch for ch in text if ch not in schema_v3.v2.STRESS)


def add_counts(dst: Counter, src: dict[str, int]) -> None:
    for key, value in src.items():
        if isinstance(value, int):
            dst[key] += value


def word_diffs(historical_words: list[str], derived_words: list[str], schema_v3, stats: Counter) -> None:
    for historical, derived in zip(historical_words, derived_words):
        a = schema_metrics(historical, schema_v3)["base_sequence"]
        b = schema_metrics(derived, schema_v3)["base_sequence"]
        stats["phoneme_atoms_historical"] += len(a)
        stats["phoneme_atoms_mit"] += len(b)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace":
                for x, y in zip(a[i1:i2], b[j1:j2]):
                    stats[f"sub:{x}>{y}"] += 1
                stats["phoneme_replace"] += max(i2 - i1, j2 - j1)
            elif tag == "delete":
                stats["phoneme_delete"] += i2 - i1
            elif tag == "insert":
                stats["phoneme_insert"] += j2 - j1


def update_comparison_stats(stats: Counter, historical: dict, mit: dict, historical_drop: dict, mit_drop: dict,
                            historical_words: list[str], historical_drop_words: list[str], mit_words: list[str],
                            schema_v3) -> None:
    stats["stratum_rows"] += 1
    for prefix, metrics in (("historical", historical), ("mit", mit),
                            ("historical_drop_stress", historical_drop),
                            ("mit_drop_stress", mit_drop)):
        add_counts(stats, {f"{prefix}_{key}": value for key, value in metrics.items()})
    grid_equal = historical["segment_grid"] == mit["segment_grid"]
    stats["segment_grid_equal_rows"] += int(grid_equal)
    stats["bearer_grid_equal_rows"] += int(historical["bearer_signature"] == mit["bearer_signature"])
    stats["core_identity_rows"] += int(historical["core_signature"] == mit["core_signature"])
    stats["base_sequence_equal_rows"] += int(historical["base_sequence"] == mit["base_sequence"])
    stats["modifier_identity_rows"] += int(
        grid_equal and historical["modifier_anchor_signature"] == mit["modifier_anchor_signature"]
    )
    stats["quantity_identity_rows"] += int(
        historical["quantity_active_signature"] == mit["quantity_active_signature"]
    )
    stats["stress_identity_rows"] += int(historical["stress_active_signature"] == mit["stress_active_signature"])
    stats["tone_identity_rows"] += int(historical["tone_active_signature"] == mit["tone_active_signature"])
    stats["unknown_identity_rows"] += int(historical["unknown_signature"] == mit["unknown_signature"])
    stats["syllabic_identity_rows"] += int(
        historical["syllabic_active_signature"] == mit["syllabic_active_signature"]
    )
    stats["stress_control_identity_rows"] += int(
        historical_drop["stress_active_signature"] == mit["stress_active_signature"]
    )
    stats["stress_control_canonical_equal_rows"] += int(
        canonical_ipa(" ".join(historical_drop_words), schema_v3)
        == canonical_ipa(" ".join(mit_words), schema_v3)
    )
    word_diffs(historical_words, mit_words, schema_v3, stats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--tool", type=Path, required=True, help="directory containing ipa_words.py, rule_g2p.py and g2p/")
    ap.add_argument("--upb-root", type=Path, required=True, help="deployed UPB checkout containing upbn/schema_v3.py")
    ap.add_argument("--out", type=Path, required=True, help="new worker-only derivation directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    sys.path.insert(0, str(args.upb_root))
    sys.path.insert(0, str(args.tool))
    ipa_words = importlib.import_module("ipa_words")
    rule_g2p = importlib.import_module("rule_g2p")
    schema_v3 = importlib.import_module("upbn.schema_v3")

    tool_files = sorted((args.tool / "g2p").glob("*.csv")) + sorted((args.tool / "g2p").glob("*.json"))
    code_files = [args.tool / n for n in ("ipa_words.py", "rule_g2p.py", "upb_phonetics.py")]
    schema_files = [args.upb_root / "upbn" / n for n in ("schema_v3.py", "phonetics_v2.py")]
    table_hashes = {str(p.relative_to(args.tool)): sha256(p) for p in tool_files + code_files}
    schema_hashes = {str(p.relative_to(args.upb_root)): sha256(p) for p in schema_files}
    script_sha = sha256(Path(__file__).resolve())
    tool_commit = (args.tool / "MAIN_COMMIT").read_text(encoding="utf-8").strip() if (args.tool / "MAIN_COMMIT").exists() else None
    available = {p.stem for p in tool_files if p.suffix == ".csv"} & set(CANDIDATE_MIT_TABLE_LANGS)
    mit_languages = sorted(set(G1_LANGS) & available)
    backends = {lang: ipa_words.RuleG2P(lang, tables=args.tool / "g2p") for lang in mit_languages}

    source_by_path: dict[str, dict] = {}
    duplicate_source_rows = 0
    conflicting_source_rows = 0
    with args.source.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            path = row["path"]
            needed = {k: row.get(k) for k in ("path", "transcript", "transcript_orig", "duration", "words")}
            old = source_by_path.get(path)
            if old is not None:
                duplicate_source_rows += 1
                if json_sha(old) != json_sha(needed):
                    conflicting_source_rows += 1
                continue
            source_by_path[path] = needed

    pool_sha = sha256(args.pool)
    report_lang = {lang: Counter() for lang in G1_LANGS}
    verified_lang = {lang: Counter() for lang in G1_LANGS}
    fallback_by_language = {lang: Counter() for lang in G1_LANGS}
    cleanup_by_language = {lang: Counter() for lang in G1_LANGS}
    control_cleanup_by_language = {lang: Counter() for lang in G1_LANGS}
    input_mutations_by_language = {lang: Counter() for lang in G1_LANGS}
    route_counts = Counter()
    fallback_counts = Counter()
    cleanup_counts = Counter()
    control_cleanup_counts = Counter()
    rows_out = []
    source_misses = 0
    source_ipa_present_rows = 0
    source_ipa_missing_rows = 0
    source_ipa_mismatch_rows = 0
    trace_mismatch_rows = 0

    with args.pool.open(encoding="utf-8") as f:
        for pool_index, line in enumerate(f):
            pool = json.loads(line)
            lang = pool["language"]
            source_path = pool.get("split", {}).get("source_audio") or pool["audio"]
            source = source_by_path.get(source_path)
            lang_stats = report_lang.setdefault(lang, Counter())
            historical_full = pool.get("split", {}).get("ipa_full", pool["ipa"])
            result = {
                "schema": "upb-g1-mit-ipa-sidecar/3",
                "comparison_script_sha256": script_sha,
                "pool_row_index": pool_index,
                "filename": pool.get("filename"),
                "language": lang,
                "source_path": source_path,
                "parent_pool_sha256": pool_sha,
                "historical_ipa_sha256": hashlib.sha256(pool["ipa"].encode()).hexdigest(),
                "historical_ipa_drop_stress_sha256": None,
                "historical_full_ipa_sha256": hashlib.sha256(historical_full.encode()).hexdigest(),
                "frontend": {"name": "UPB candidate MIT rule frontend", "table_lineage_verified": False, "tool_commit": tool_commit, "tool_files_sha256": table_hashes, "schema_files_sha256": schema_hashes, "route": None},
                "route": None,
                "route_status": None,
                "historical_ipa": pool["ipa"],
                "mit_ipa": None,
                "mit_ipa_drop_stress": None,
                "mit_ipa_sha256": None,
                "mit_ipa_drop_stress_sha256": None,
                "fallback_counts": {},
                "cleanup_counts": {},
                "control_cleanup_counts": {},
            }
            if source is None:
                source_misses += 1
                result["route"] = result["frontend"]["route"] = "source_join_missing"
                result["route_status"] = "SOURCE_JOIN_MISSING"
                route_counts["SOURCE_JOIN_MISSING"] += 1
                lang_stats["source_join_missing"] += 1
                rows_out.append(result)
                continue

            lang_stats["rows"] += 1
            source_transcript_orig = source.get("transcript_orig")
            source_transcript = source.get("transcript")
            original_words = ipa_words.words_of(source_transcript_orig or "", lang)
            orthography_audit = audit_words_of(source_transcript_orig or "", original_words)
            result["normalized_orthography_sha256"] = json_sha(original_words)
            result["normalized_orthography_word_count"] = len(original_words)
            result["source_transcript_orig_sha256"] = (
                hashlib.sha256(source_transcript_orig.encode()).hexdigest()
                if isinstance(source_transcript_orig, str) else None
            )
            result["source_transcript_ipa_sha256"] = (
                hashlib.sha256(source_transcript.encode()).hexdigest()
                if isinstance(source_transcript, str) else None
            )
            source_ipa_present = isinstance(source_transcript, str) and bool(source_transcript)
            source_ipa_matches_historical_full = source_ipa_present and source_transcript == historical_full
            result["source_ipa_present"] = source_ipa_present
            result["source_ipa_matches_historical_full"] = source_ipa_matches_historical_full
            lang_stats["source_ipa_present_rows"] += int(source_ipa_present)
            lang_stats["source_ipa_unavailable_rows"] += int(not source_ipa_present)
            source_ipa_present_rows += int(source_ipa_present)
            source_ipa_missing_rows += int(not source_ipa_present)
            source_ipa_mismatch_rows += int(not source_ipa_matches_historical_full)
            if not source_ipa_matches_historical_full:
                result["route"] = result["frontend"]["route"] = "source_transcript"
                result["route_status"] = "SOURCE_IPA_MISSING" if not source_ipa_present else "SOURCE_IPA_MISMATCH"
                route_counts[result["route_status"]] += 1
                lang_stats[result["route_status"].lower()] += 1
                rows_out.append(result)
                continue
            if lang not in backends:
                result["route"] = result["frontend"]["route"] = "no_candidate_table_route"
                result["route_status"] = "NO_MIT_TABLE"
                route_counts["NO_MIT_TABLE"] += 1
                lang_stats["no_candidate_table_route"] += 1
                rows_out.append(result)
                continue

            backend = backends[lang]
            fallback = Counter()
            cleanup = Counter()
            control_cleanup = Counter()
            input_mutations = Counter()
            input_mutations.update(orthography_audit)
            keep_words: list[str] = []
            drop_words: list[str] = []
            trace_mismatch = False
            for written in original_words:
                traced, events, matches_engine = trace_rule_word(written, backend, rule_g2p)
                trace_mismatch |= not matches_engine
                fallback.update({k: v for k, v in events.items() if not k.startswith("input_") and not k.startswith("norm_")})
                input_mutations.update({k: v for k, v in events.items() if k.startswith("input_") or k.startswith("norm_")})
                clean_keep, clean_keep_events = trace_ipa_clean(traced, True, ipa_words)
                clean_drop, clean_drop_events = trace_ipa_clean(traced, False, ipa_words)
                if clean_keep != ipa_words.clean(traced, keep_stress=True):
                    trace_mismatch = True
                    fallback["trace_ipa_clean_mismatch"] += 1
                if clean_drop != ipa_words.clean(traced, keep_stress=False):
                    trace_mismatch = True
                    fallback["trace_ipa_clean_mismatch"] += 1
                kept, kept_audit = normalize_mit_word(clean_keep, schema_v3)
                dropped, dropped_audit = normalize_mit_word(clean_drop, schema_v3)
                cleanup.update(clean_keep_events)
                cleanup.update(kept_audit)
                control_cleanup.update(clean_drop_events)
                control_cleanup.update(dropped_audit)
                keep_words.append(kept)
                drop_words.append(dropped)
            if trace_mismatch:
                trace_mismatch_rows += 1
                fallback["trace_implementation_mismatch"] += 1
            unsafe_input = unsafe_input_mutations(input_mutations)
            cleanup.update(unsafe_input)
            historical_full_metrics = schema_metrics(historical_full, schema_v3)
            if historical_full_metrics["unknown_chars"]:
                fallback["historical_schema_unknown"] += historical_full_metrics["unknown_chars"]
            fallback_counts.update(fallback)
            cleanup_counts.update(cleanup)
            control_cleanup_counts.update(control_cleanup)
            fallback_by_language[lang].update(fallback)
            cleanup_by_language[lang].update(cleanup)
            control_cleanup_by_language[lang].update(control_cleanup)
            input_mutations_by_language[lang].update(input_mutations)
            result["fallback_counts"] = dict(fallback)
            result["cleanup_counts"] = dict(cleanup)
            result["control_cleanup_counts"] = dict(control_cleanup)
            result["input_mutation_counts"] = dict(input_mutations)

            historical_words = historical_full.split()
            prompt_words = int(pool.get("split", {}).get("words_prompt", 0))
            target_words = int(pool.get("split", {}).get("words_target", len(pool["ipa"].split())))
            target_hist_words = pool["ipa"].split()
            output_words_ok = all(word and not any(ch.isspace() for ch in word) for word in keep_words + drop_words)
            target_content_ok = 0 <= prompt_words <= len(historical_words) and historical_words[prompt_words:] == target_hist_words
            word_alignment_ok = (
                len(original_words) == len(historical_words)
                and len(source.get("words") or []) == len(original_words)
                and source_ipa_matches_historical_full
                and len(keep_words) == len(historical_words)
                and 0 <= prompt_words <= len(historical_words)
                and prompt_words + target_words == len(historical_words)
                and target_words == len(target_hist_words)
                and bool(target_hist_words)
                and target_content_ok
                and output_words_ok
                and bool(original_words)
                and bool(historical_words)
            )
            result["word_alignment"] = {
                "source_words": len(original_words),
                "source_word_records": len(source.get("words") or []),
                "historical_full_words": len(historical_words),
                "mit_words": len(keep_words),
                "words_prompt": prompt_words,
                "words_target": target_words,
                "target_content_matches_historical_full": target_content_ok,
                "orthography_audit": dict(orthography_audit),
                "verified": word_alignment_ok,
            }
            route = f"candidate_rule_tables:{lang}"
            result["route"] = result["frontend"]["route"] = route
            if not word_alignment_ok:
                result["route_status"] = "WORD_ALIGNMENT_MISMATCH"
                route_counts["WORD_ALIGNMENT_MISMATCH"] += 1
                lang_stats["word_alignment_mismatch"] += 1
                rows_out.append(result)
                continue

            mit_full = " ".join(keep_words)
            mit_full_drop = " ".join(drop_words)
            mit_target_words = keep_words[prompt_words:]
            mit_target_drop_words = drop_words[prompt_words:]
            mit_target = " ".join(mit_target_words)
            mit_target_drop = " ".join(mit_target_drop_words)
            result["mit_full_ipa"] = mit_full
            result["mit_full_ipa_drop_stress"] = mit_full_drop
            result["mit_ipa"] = mit_target
            result["mit_ipa_drop_stress"] = mit_target_drop
            result["mit_ipa_sha256"] = hashlib.sha256(mit_target.encode()).hexdigest()
            result["mit_ipa_drop_stress_sha256"] = hashlib.sha256(mit_target_drop.encode()).hexdigest()
            result["schema_metrics"] = {
                "historical_target": schema_metrics(pool["ipa"], schema_v3),
                "mit_target_keep_stress": schema_metrics(mit_target, schema_v3),
                "mit_target_drop_stress": schema_metrics(mit_target_drop, schema_v3),
            }
            historical_metrics = result["schema_metrics"]["historical_target"]
            mit_metrics = result["schema_metrics"]["mit_target_keep_stress"]
            mit_drop_metrics = result["schema_metrics"]["mit_target_drop_stress"]
            historical_drop_ipa = strip_stress(pool["ipa"], schema_v3)
            historical_drop_metrics = schema_metrics(historical_drop_ipa, schema_v3)
            historical_drop_words = historical_drop_ipa.split()
            if historical_metrics["unknown_chars"]:
                result["historical_schema_unknown_chars"] = historical_metrics["unknown_chars"]
            if historical_full_metrics["unknown_chars"]:
                result["historical_full_schema_unknown_chars"] = historical_full_metrics["unknown_chars"]
            result["historical_ipa_drop_stress_sha256"] = hashlib.sha256(historical_drop_ipa.encode()).hexdigest()
            result["schema_metrics"]["historical_target_drop_stress"] = historical_drop_metrics
            result["route_status"] = classify_route(
                fallback, cleanup, historical_full_metrics["unknown_chars"], word_alignment_ok, control_cleanup
            )
            unsafe = result["route_status"] == "UNSAFE_TRANSFORM"
            has_transform = result["route_status"] == "TRANSFORM_NON_IDENTITY"
            route_counts[result["route_status"]] += 1
            lang_stats["comparable_rows"] += 1
            if unsafe:
                lang_stats["unsafe_rows"] += 1
            elif has_transform:
                lang_stats["transform_non_identity_rows"] += 1

            result["canonical_target_equal"] = canonical_ipa(pool["ipa"], schema_v3) == canonical_ipa(mit_target, schema_v3)
            result["canonical_full_equal"] = canonical_ipa(historical_full, schema_v3) == canonical_ipa(mit_full, schema_v3)
            result["historical_drop_stress_canonical_equal"] = canonical_ipa(historical_drop_ipa, schema_v3) == canonical_ipa(mit_target, schema_v3)
            lang_stats["canonical_target_equal_rows"] += result["canonical_target_equal"]
            lang_stats["canonical_full_equal_rows"] += result["canonical_full_equal"]
            update_comparison_stats(lang_stats, historical_metrics, mit_metrics, historical_drop_metrics, mit_drop_metrics, target_hist_words, historical_drop_words, mit_target_words, schema_v3)
            if result["route_status"] == CANDIDATE_CLEAN_ROUTE:
                update_comparison_stats(verified_lang[lang], historical_metrics, mit_metrics, historical_drop_metrics, mit_drop_metrics, target_hist_words, historical_drop_words, mit_target_words, schema_v3)
            rows_out.append(result)

    sidecar = args.out / "g1_mit_sidecar.jsonl"
    with sidecar.open("w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    languages = {}
    for lang in G1_LANGS:
        counts = dict(report_lang[lang])
        counts["candidate_clean_route_only"] = dict(verified_lang[lang])
        languages[lang] = counts

    report = {
        "schema": "upb-g1-ipa-frontend-comparison/3",
        "classification": "CPU_ONLY_PROVISIONAL",
        "comparison_script_sha256": script_sha,
        "parent": {"pool_sha256": pool_sha, "source_sha256": sha256(args.source), "rows": len(rows_out)},
        "mit_frontend": {
            "route_policy": "candidate MIT rule tables only; no eSpeak or other fallback is permitted",
            "route_status_definition": "CANDIDATE_RULE_EXECUTION_CLEAN means execution, trace and row-contract checks passed on a candidate table; it does not verify table lineage, licensing or training authority",
            "table_lineage_verified": False,
            "tool_commit": tool_commit,
            "tool_files_sha256": table_hashes,
            "schema_files_sha256": schema_hashes,
            "available_g1_table_languages": mit_languages,
            "candidate_g1_table_languages": sorted(CANDIDATE_MIT_TABLE_LANGS),
            "missing_g1_table_languages": sorted(set(G1_LANGS) - set(mit_languages)),
            "selected_keep_stress": True,
            "control_keep_stress": False,
            "metrics": "schema_v3 lane-native; segment-grid and bearer-grid diagnostics; active suprasegmental events on all segment positions with prosodic anchors; quantity/syllabic event totals; canonical g normalization",
        },
        "source_join": {
            "rows": len(rows_out),
            "source_misses": source_misses,
            "duplicate_source_rows": duplicate_source_rows,
            "conflicting_source_rows": conflicting_source_rows,
            "source_ipa_present_rows": source_ipa_present_rows,
            "source_ipa_missing_rows": source_ipa_missing_rows,
            "source_ipa_mismatch_rows": source_ipa_mismatch_rows,
        },
        "trace": {"implementation_mismatch_rows": trace_mismatch_rows, "exit_gate": "nonzero on any mismatch"},
        "route_counts": dict(route_counts),
        "fallback_counts": dict(fallback_counts),
        "cleanup_counts": dict(cleanup_counts),
        "control_cleanup_counts": dict(control_cleanup_counts),
        "fallback_by_language": {lang: dict(counts) for lang, counts in fallback_by_language.items()},
        "cleanup_by_language": {lang: dict(counts) for lang, counts in cleanup_by_language.items()},
        "control_cleanup_by_language": {lang: dict(counts) for lang, counts in control_cleanup_by_language.items()},
        "input_mutations_by_language": {lang: dict(counts) for lang, counts in input_mutations_by_language.items()},
        "languages": languages,
        "derivation": {"sidecar": sidecar.name, "sidecar_sha256": sha256(sidecar), "stores_raw_transcript": False, "stores_audio": False, "historical_pool_unchanged": True},
        "interpretation": [
            "G1-original remains unchanged; this sidecar is a separate G1-MIT derivation.",
            "NO_MIT_TABLE is an explicit unavailable route, never an eSpeak fallback.",
            "UNSAFE_TRANSFORM rows are excluded from candidate-clean aggregates and are not authoritative.",
            "The selected MIT keep-stress route is compared with both MIT drop-stress and historical drop-stress controls; the latter isolates stress omission from other G2P changes.",
            "Frontend relabeling is a distinct intervention, but stress, tone and duration can couple it to prosody; no prosody claim is inferred from this comparison.",
        ],
    }
    (args.out / "REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.out / "SHA256SUMS").write_text(
        "\n".join(f"{sha256(p)}  {p.name}" for p in sorted(args.out.iterdir()) if p.is_file() and p.name != "SHA256SUMS") + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(rows_out), "source_misses": source_misses, "routes": dict(route_counts), "fallbacks": dict(fallback_counts), "out": str(args.out)}, sort_keys=True))
    return 0 if source_misses == 0 and conflicting_source_rows == 0 and source_ipa_mismatch_rows == 0 and trace_mismatch_rows == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
