#!/usr/bin/env python3
"""Fail-closed Amharic fidel census (Mac-only testable, LAN-runnable).

Counts codepoint *series* (Unicode-name parse, longest consonant token
first -- same rule as reviews/20261226_macwindow/gen_amharic_route_draft.py),
independently of any IPA assignment.  Focus series are Q (U+1240-U+1247),
QW (U+1248, U+124A-U+124D) and CH (U+1328-U+132F, the chaw/ejective
series), plus the arbitrated order-1 (suffix A, a-grave series = schwa)
and order-6 (suffix E) symbols for every series.

Orders 1<->6 are ARBITRATED (order1 = schwa, order6 = barred-i;
PLAN section 13.34, route-draft addendum 2026-12-27) and are not open.
The phonetic value of Q/QW (k'/k-w' vs q/qw, ambiguity A1 in
reviews/20261228_eos2/acquisition/prep2.json) is NOT decided here:
this script only counts series; relabelling Q as velar-ejective
exposure is conditional on a future freeze.

Usage (explicit pool path required):
  python3 census_amharic.py POOL [--out OUT.json]
      [--text-field F] [--speaker-field F] [--split-field F]
Pool formats: .jsonl/.ndjson, .json (list, or {"rows": [...]}),
.csv/.tsv, .parquet (requires pyarrow on the worker), or a directory
of such files (sorted, concatenated).  Row fields auto-detected from
(sentence|text|transcript|...) / (speaker_id|speaker|client_id) /
(split|partition|subset), overridable by flags.

Fail-closed contract: a missing/unreadable pool, an unsupported
format, a pool with zero rows, or a row set with no text field exits
nonzero with a BLOCKED-absent message on stderr and prints no census
JSON.  Ingest is NFC once (never NFKC/NFKD).  Output is deterministic
(sort_keys, no timestamps): two runs on the same pool are byte-equal.
"""
import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# Series consonant tokens (Unicode-name prefix) -> draft IPA consonant.
# Copied from gen_amharic_route_draft.py SERIES_IPA keys; only the key
# set and vowel-order table are used here, never the draft IPA values.
SERIES_IPA_KEYS = [
    "H", "HH", "X", "L", "M", "SZ", "S", "SH", "R", "Q", "QW", "QH",
    "QHW", "B", "V", "T", "C", "KX", "N", "NY", "GLOTTAL", "PHARYNGEAL",
    "K", "KW", "KXW", "W", "Z", "ZH", "Y", "D", "DD", "J", "G", "GW",
    "GG", "TH", "CH", "PH", "TS", "TZ", "F", "P", "RY", "MY", "FY",
]
LABIALIZED_SERIES = {"KW", "GW", "QW", "QHW", "KXW"}
# Unicode-name vowel suffix -> order number. Orders 1/6 ARBITRATED.
VOWEL_ORDER = {"A": 1, "U": 2, "I": 3, "AA": 4, "EE": 5, "E": 6, "O": 7}
ORDER8_SUFFIXES = ("WAA", "WEE", "WA", "WI", "WE", "OA")
CONS_LONGEST_FIRST = sorted(SERIES_IPA_KEYS, key=len, reverse=True)
SUFFIXES_LONGEST_FIRST = sorted([*VOWEL_ORDER, *ORDER8_SUFFIXES],
                                key=len, reverse=True)
COMBINING = {0x135D, 0x135E, 0x135F}
ETHIOPIC_PUNCT = set(range(0x1360, 0x1369))
# Explicit focus sets (asserted against the generated map at runtime).
EXPECTED_FOCUS = {
    "Q": set(range(0x1240, 0x1248)),
    "QW": {0x1248, 0x124A, 0x124B, 0x124C, 0x124D},
    "CH": set(range(0x1328, 0x1330)),
}
FOCUS_SERIES = ["Q", "QW", "CH", "TH", "TS", "TZ", "PH"]
TEXT_FIELDS = ["sentence", "text", "transcript", "orthography",
               "raw_text", "input_text"]
SPEAKER_FIELDS = ["speaker_id", "speaker", "client_id", "speakerID"]
SPLIT_FIELDS = ["split", "partition", "subset"]
UPSTREAM_TOTALS_UNVERIFIED = {"TH": 12368, "TS": 2597, "TZ": 844, "PH": 4}


def blocked(msg):
    print(f"BLOCKED-absent: {msg}", file=sys.stderr)
    return 2


def build_map():
    """codepoint -> (series, order_label, order_num_or_8)."""
    mapping = {}
    for cp in range(0x1200, 0x1380):
        ch = chr(cp)
        if unicodedata.category(ch) != "Lo":
            continue
        name = unicodedata.name(ch, None)
        if not name or not name.startswith("ETHIOPIC SYLLABLE "):
            continue
        rest = name.removeprefix("ETHIOPIC SYLLABLE ")
        parsed = None
        for cons in CONS_LONGEST_FIRST:
            if rest.startswith(cons):
                suffix = rest[len(cons):].strip()
                if suffix in VOWEL_ORDER or suffix in ORDER8_SUFFIXES:
                    parsed = (cons, suffix)
                    break
        if parsed is None:
            continue
        cons, suffix = parsed
        if suffix in ORDER8_SUFFIXES:
            mapping[cp] = (cons, "8", 8)
        else:
            num = VOWEL_ORDER[suffix]
            label = f"lab{num}" if cons in LABIALIZED_SERIES else str(num)
            mapping[cp] = (cons, label, num)
    return mapping


def check_focus(mapping):
    for series, expected in EXPECTED_FOCUS.items():
        got = {cp for cp, (s, _, _) in mapping.items() if s == series}
        if got != expected:
            raise ValueError(
                f"focus set mismatch for {series}: generated "
                f"{sorted(hex(c) for c in got)} != expected "
                f"{sorted(hex(c) for c in expected)}; "
                f"unicodedata={unicodedata.unidata_version}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pool_digest(pool):
    if pool.is_file():
        return sha256_file(pool)
    h = hashlib.sha256()
    for p in sorted(q for q in pool.rglob("*") if q.is_file()):
        h.update(p.relative_to(pool).as_posix().encode())
        h.update(bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def read_rows_file(path):
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows, "jsonl"
    if suffix == ".json":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data, "json-list"
        if isinstance(data, dict) and isinstance(
                data.get("rows", data.get("data")), list):
            return data.get("rows", data.get("data")), "json-rows"
        raise ValueError(f"{path}: JSON top level is not a row list")
    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with open(path, newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh, delimiter=delim)), suffix[1:]
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ValueError(
                f"{path}: parquet requires pyarrow (unavailable here); "
                "export the pool to jsonl on the worker or run under "
                "$STAGE/cpu.sh where pyarrow is installed")
        return pq.read_table(path).to_pylist(), "parquet"
    raise ValueError(f"{path}: unsupported pool format {suffix!r}")


def read_pool(pool):
    if pool.is_file():
        rows, fmt = read_rows_file(pool)
        return rows, fmt
    files = sorted(q for q in pool.rglob("*")
                   if q.is_file() and q.suffix.lower() in
                   (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet"))
    if not files:
        raise ValueError(f"{pool}: directory holds no readable pool files")
    rows, fmts = [], []
    for f in files:
        r, fmt = read_rows_file(f)
        rows.extend(r)
        fmts.append(fmt)
    return rows, "dir:" + "+".join(sorted(set(fmts)))


def pick_field(rows, explicit, candidates):
    if explicit:
        return explicit
    for cand in candidates:
        if any(isinstance(r, dict) and cand in r for r in rows):
            return cand
    return None


def bucket():
    return {"tokens": 0, "rows": set(), "speakers": set()}


def finish(bucket_):
    return {"tokens": bucket_["tokens"], "rows": len(bucket_["rows"]),
            "speaker_count": len(bucket_["speakers"]),
            "speakers": sorted(bucket_["speakers"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pool", help="explicit pool path (file or directory)")
    ap.add_argument("--out", help="write JSON here instead of stdout")
    ap.add_argument("--text-field")
    ap.add_argument("--speaker-field")
    ap.add_argument("--split-field")
    args = ap.parse_args(argv)

    pool = Path(args.pool)
    if not pool.exists():
        return blocked(f"pool unreadable: {pool} does not exist; "
                       "refusing to invent counts (pools live on DGX "
                       "workers; run there via $STAGE/cpu.sh)")
    try:
        mapping = build_map()
        check_focus(mapping)
        digest = pool_digest(pool)
        rows, fmt = read_pool(pool)
    except (OSError, ValueError, KeyError) as exc:
        return blocked(f"pool unreadable: {pool} ({exc})")
    if not rows or not all(isinstance(r, dict) for r in rows):
        return blocked(f"pool unreadable: {pool} holds no dict rows")
    text_field = pick_field(rows, args.text_field, TEXT_FIELDS)
    if not text_field or not any(text_field in r for r in rows):
        return blocked(
            f"pool {pool} has no text field among {TEXT_FIELDS} "
            f"(or --text-field); refusing to guess the text column")
    speaker_field = pick_field(rows, args.speaker_field, SPEAKER_FIELDS)
    split_field = pick_field(rows, args.split_field, SPLIT_FIELDS)

    per_series = defaultdict(bucket)
    per_series_order = defaultdict(bucket)          # (series,label)
    per_series_order_split = defaultdict(bucket)    # (series,label,split)
    arbitrated = {s: {1: bucket(), 6: bucket()} for s in FOCUS_SERIES}
    combining = Counter()
    unmapped = Counter()
    speakers_all, splits_seen = set(), set()
    rows_missing_speaker = nfc_changed = 0

    for idx, row in enumerate(rows):
        text = row.get(text_field)
        if not isinstance(text, str):
            return blocked(f"row {idx}: text field {text_field!r} "
                           "missing or not a string; refusing partial census")
        nfc = unicodedata.normalize("NFC", text)
        if nfc != text:
            nfc_changed += 1
        speaker = row.get(speaker_field) if speaker_field else None
        speaker = str(speaker) if speaker not in (None, "") else None
        if speaker is None:
            rows_missing_speaker += 1
        else:
            speakers_all.add(speaker)
        split = str(row.get(split_field)) if split_field \
            and row.get(split_field) not in (None, "") else "unknown"
        splits_seen.add(split)
        for ch in nfc:
            cp = ord(ch)
            if cp in COMBINING:
                combining[f"U+{cp:04X}"] += 1
                continue
            hit = mapping.get(cp)
            if hit is None:
                if not ch.isspace() and cp not in ETHIOPIC_PUNCT:
                    unmapped[f"U+{cp:04X}"] += 1
                continue
            series, label, num = hit
            for target in (per_series[series],
                           per_series_order[(series, label)],
                           per_series_order_split[(series, label, split)]):
                target["tokens"] += 1
                target["rows"].add(idx)
                if speaker is not None:
                    target["speakers"].add(speaker)
            if series in arbitrated and num in (1, 6):
                b = arbitrated[series][num]
                b["tokens"] += 1
                b["rows"].add(idx)
                if speaker is not None:
                    b["speakers"].add(speaker)

    def series_block(series):
        orders = {}
        for (s, label), b in sorted(per_series_order.items()):
            if s == series:
                orders[label] = finish(b)
        by_split = {}
        for (s, label, split), b in sorted(per_series_order_split.items()):
            if s == series:
                by_split.setdefault(label, {})[split] = finish(b)
        block = finish(per_series[series]) if series in per_series \
            else finish(bucket())
        block["per_order"] = orders
        block["per_order_split"] = by_split
        block["order8_tokens"] = orders.get("8", {}).get("tokens", 0)
        return block

    out = {
        "pool_path": str(pool),
        "pool_sha256": digest,
        "format": fmt,
        "text_field": text_field,
        "speaker_field": speaker_field,
        "split_field": split_field,
        "unicodedata_version": unicodedata.unidata_version,
        "rows_total": len(rows),
        "speakers_total": len(speakers_all),
        "rows_missing_speaker": rows_missing_speaker,
        "nfc_changed_rows": nfc_changed,
        "splits": sorted(splits_seen),
        "focus_series": {s: series_block(s) for s in FOCUS_SERIES},
        "per_series": {s: finish(per_series[s])
                       for s in sorted(per_series)},
        "arbitrated_order1_order6": {
            s: {"order1": finish(arbitrated[s][1]),
                "order6": finish(arbitrated[s][6]),
                "note": "order1=A-suffix (schwa), order6=E-suffix "
                        "(barred-i); ARBITRATED 2026-12-27, not open"}
            for s in FOCUS_SERIES},
        "order8_by_series": {
            s: per_series_order[(s, "8")]["tokens"]
            for s in sorted({s for (s, lab) in per_series_order
                             if lab == "8"})},
        "combining_mark_counts": dict(sorted(combining.items())),
        "unmapped_char_counts": dict(sorted(unmapped.items())),
        "upstream_targets_UNVERIFIED_granularity": UPSTREAM_TOTALS_UNVERIFIED,
        "series_value_note": "Q/QW phonetic value UNFROZEN (ambiguity "
                             "A1); counts are codepoints, not k' claims",
    }
    payload = json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
