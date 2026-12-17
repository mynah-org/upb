#!/usr/bin/env python3
"""Pure tests for make_panels joins: `python3 -m pytest -q <this file>` locally."""
from pathlib import Path

import make_panels as mp


def test_dedupe_hash_order_cap():
    rows = [{"filename": f"de__{i}", "speaker": "s1"} for i in range(5)]
    rows.append({"filename": "de__0", "speaker": "s1"})  # duplicate
    out = mp.dedupe_sort_hash(rows)
    assert len(out) == 5
    capped = mp.dedupe_sort_hash(rows, max_per_speaker=2)
    assert len(capped) == 2 and all(r["speaker"] == "s1" for r in capped)


def test_gen_join():
    eval_rows = [{"filename": "es__101_567_000050", "ipa": "aβa", "language": "es", "speaker": "es-1"},
                 {"filename": "es__999_9_000001", "ipa": "x", "language": "es", "speaker": "es-2"}]
    wavs = [Path("/w/upb_true_cfg2__es__101_567_000050__s11.wav"),
            Path("/w/upb_true_cfg2__es__404_1_000002__s11.wav"),
            Path("/w/other.wav")]
    rows, summary = mp.gen_rows(eval_rows, wavs)
    assert rows == [{"filename": "es__101_567_000050",
                     "audio": "/w/upb_true_cfg2__es__101_567_000050__s11.wav",
                     "ipa": "aβa", "language": "es", "speaker": "es-1"}]
    assert summary["matched"] == 1 and len(summary["wav_without_eval_row"]) == 2
    assert summary["eval_rows_without_wav"] == ["es__999_9_000001"]
