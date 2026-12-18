#!/usr/bin/env python3
"""Validate a returned M1 labelling sheet (pack copy).

Usage:
    python3 validate_labelling_sheet.py [path/to/labelling_sheet.csv]

With no argument it validates ``labelling_sheet.csv`` next to this script.

PASS requires (all 24 rows, in the original order):
  * exactly the 9 expected columns (no PROVISIONAL_* column present);
  * item_id / wav_file / duration_s / language unchanged from the issued
    sheet (requested_ipa must be non-blank; byte-for-byte IPA equality is
    checked by the coordinator at merge time against the official sheet);
  * human_speech_end_s filled, numeric, 0 <= value <= duration_s;
  * human_class filled and exactly one of the allowed values;
  * human_pause_positions_s blank (= no pause heard) or a ``;``-separated
    list of ``start-end`` ranges inside the file, in order, non-overlapping;
  * human_notes free text (blank allowed).

Blank counts per human_* column are always printed.  Warnings (e.g. more
than 2 decimal places) do not fail the check.  Exit 0 = PASS, 1 = FAIL.
Standard library only.
"""

import csv
import re
import sys
from pathlib import Path

EXPECTED_COLUMNS = [
    "item_id",
    "wav_file",
    "duration_s",
    "language",
    "requested_ipa",
    "human_speech_end_s",
    "human_class",
    "human_pause_positions_s",
    "human_notes",
]

ALLOWED_CLASSES = {
    "complete",
    "premature_cut",
    "late_stop_silent_tail",
    "babble_tail",
    "repetition",
}

# (item_id, duration_s as issued, language as issued) -- from the official sheet.
EXPECTED_ROWS = [
    ("M1-01", 11.62, "fr"),
    ("M1-02", 10.56, "it"),
    ("M1-03", 6.48, "fr"),
    ("M1-04", 19.2, "cs"),
    ("M1-05", 19.2, "fr"),
    ("M1-06", 3.92, "sw"),
    ("M1-07", 12.578, "fr"),
    ("M1-08", 19.2, "yo"),
    ("M1-09", 6.32, "cs"),
    ("M1-10", 6.64, "en"),
    ("M1-11", 8.8, "it"),
    ("M1-12", 10.64, "it"),
    ("M1-13", 19.2, "sw"),
    ("M1-14", 19.2, "fr"),
    ("M1-15", 9.68, "it"),
    ("M1-16", 9.92, "fr"),
    ("M1-17", 19.2, "yo"),
    ("M1-18", 5.94, "fr"),
    ("M1-19", 10.64, "xh"),
    ("M1-20", 19.2, "rw"),
    ("M1-21", 4.96, "xh"),
    ("M1-22", 2.56, "en"),
    ("M1-23", 14.0, "fr"),
    ("M1-24", 19.2, "sw"),
]
EXPECTED_IDS = [r[0] for r in EXPECTED_ROWS]
EXPECTED_BY_ID = {r[0]: (r[1], r[2]) for r in EXPECTED_ROWS}

PAUSE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$")
NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")


def decimals(text):
    return len(text.split(".", 1)[1]) if "." in text else 0


def parse_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def validate(path):
    errors = []
    warnings = []
    blanks = {c: 0 for c in EXPECTED_COLUMNS if c.startswith("human_")}

    p = Path(path)
    if not p.is_file():
        return [f"file not found: {p}"], warnings, blanks
    with p.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if fieldnames != EXPECTED_COLUMNS:
        prov = [c for c in fieldnames if c.startswith("PROVISIONAL_")]
        if prov:
            errors.append(
                "PROVISIONAL_* column(s) present (this pack sheet must not "
                f"have them): {prov}"
            )
        errors.append(
            "columns differ from the issued sheet.\n"
            f"  expected: {','.join(EXPECTED_COLUMNS)}\n"
            f"  found:    {','.join(fieldnames)}"
        )
        return errors, warnings, blanks

    if len(rows) != 24:
        errors.append(f"row count is {len(rows)}, expected exactly 24 data rows")

    ids = [(r.get("item_id") or "").strip() for r in rows]
    if ids != EXPECTED_IDS:
        missing = [i for i in EXPECTED_IDS if i not in ids]
        extra = [i for i in ids if i not in EXPECTED_IDS]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if missing:
            errors.append(f"missing item_id(s): {missing}")
        if extra:
            errors.append(f"unexpected item_id(s): {extra}")
        if dupes:
            errors.append(f"duplicate item_id(s): {dupes}")
        if not missing and not extra and not dupes:
            errors.append(
                "item_id order differs from the issued sheet (do not sort "
                "or filter the rows; restore the original order M1-01..M1-24)"
            )

    for idx, row in enumerate(rows):
        line = idx + 2  # +1 for header, +1 for 1-based lines
        item = (row.get("item_id") or "").strip() or f"row {line}"
        if row.get(None):
            errors.append(f"{item} (line {line}): extra fields beyond the last "
                          f"column: {row[None]}")
        for col in blanks:
            if not (row.get(col) or "").strip():
                blanks[col] += 1

        exp = EXPECTED_BY_ID.get(item)
        if exp is not None:
            exp_dur, exp_lang = exp
            if (row.get("wav_file") or "").strip() != f"{item}.wav":
                errors.append(f"{item}: wav_file changed "
                              f"(found {row.get('wav_file')!r}, expected '{item}.wav')")
            if (row.get("language") or "").strip() != exp_lang:
                errors.append(f"{item}: language changed "
                              f"(found {row.get('language')!r}, expected {exp_lang!r})")
            dur = parse_float((row.get("duration_s") or "").strip())
            if dur is None or abs(dur - exp_dur) > 1e-9:
                errors.append(f"{item}: duration_s changed "
                              f"(found {row.get('duration_s')!r}, expected {exp_dur})")
        if not (row.get("requested_ipa") or "").strip():
            errors.append(f"{item}: requested_ipa is blank (leave the issued columns unchanged)")
        dur = parse_float((row.get("duration_s") or "").strip())
        if dur is None and exp is not None:
            dur = exp[0]

        # human_speech_end_s -- required, numeric, within the file
        end_text = (row.get("human_speech_end_s") or "").strip()
        if not end_text:
            errors.append(f"{item}: human_speech_end_s is blank (required on every row)")
        elif not NUMBER_RE.match(end_text):
            errors.append(f"{item}: human_speech_end_s {end_text!r} is not a plain "
                          "number like 3.42 (seconds, dot as decimal separator)")
        else:
            end_val = float(end_text)
            if decimals(end_text) > 2:
                warnings.append(f"{item}: human_speech_end_s {end_text!r} has more "
                                "than 2 decimal places (2 dp requested)")
            if dur is not None and not (0.0 <= end_val <= dur):
                errors.append(f"{item}: human_speech_end_s {end_text} is outside "
                              f"the file (must be between 0 and duration_s={dur})")

        # human_class -- required, exact enum
        cls = (row.get("human_class") or "").strip()
        if not cls:
            errors.append(f"{item}: human_class is blank (required on every row)")
        elif cls not in ALLOWED_CLASSES:
            errors.append(f"{item}: human_class {cls!r} is not allowed; use exactly "
                          f"one of: {', '.join(sorted(ALLOWED_CLASSES))}")

        # human_pause_positions_s -- blank = none heard; else start-end; start-end...
        pauses = (row.get("human_pause_positions_s") or "").strip()
        if pauses:
            prev_end = None
            for token in pauses.split(";"):
                if not token.strip():
                    errors.append(f"{item}: human_pause_positions_s has an empty "
                                  "item between ';' separators")
                    continue
                m = PAUSE_RE.match(token)
                if not m:
                    errors.append(f"{item}: pause {token.strip()!r} does not match "
                                  "the 'start-end' format (e.g. 1.20-1.55)")
                    continue
                start, end = float(m.group(1)), float(m.group(2))
                if max(decimals(m.group(1)), decimals(m.group(2))) > 2:
                    warnings.append(f"{item}: pause {token.strip()!r} has more than "
                                    "2 decimal places (2 dp requested)")
                if not start < end:
                    errors.append(f"{item}: pause {token.strip()!r} must have start < end")
                if dur is not None and (start < 0.0 or end > dur):
                    errors.append(f"{item}: pause {token.strip()!r} is outside the "
                                  f"file (must be within 0..{dur})")
                if prev_end is not None and start < prev_end:
                    errors.append(f"{item}: pauses must be in time order and must "
                                  "not overlap (check the ';' list)")
                prev_end = end

    return errors, warnings, blanks


def main(argv):
    if len(argv) > 2 or (len(argv) == 2 and argv[1] in ("-h", "--help")):
        print(__doc__.strip())
        return 0 if len(argv) == 2 else 2
    path = argv[1] if len(argv) == 2 else str(Path(__file__).resolve().parent / "labelling_sheet.csv")
    errors, warnings, blanks = validate(path)

    print(f"Sheet: {path}")
    print("Blank cells per human_* column (of the data rows present):")
    for col, n in blanks.items():
        print(f"  {col}: {n} blank")
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        print(f"\nFAIL -- {len(errors)} problem(s) to fix before returning the sheet:")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1
    print("\nPASS -- sheet is complete and in the required format "
          "(24 rows, ids unchanged, timings in range, classes allowed).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
