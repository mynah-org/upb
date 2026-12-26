"""Build the Georgian generation panel with prompt != target recording.

ka_dev.jsonl (donor-prep output) sets prompt_audio == audio on every
row; the evaluator's exposure contract skips all such rows
(CONTRACT_VIOLATION prompt_is_target_recording, observed 2026-12-26
on KAEGFS0 entries). This builder writes ka_panel.jsonl identical to
ka_dev.jsonl except prompt_audio points to a different utterance of the
same pseudo-speaker (deterministic rotation offset 37). Receipt with
input/output sha256, counts, and the single-pseudo-speaker limitation.

usage: ka_panel_build.py KA_DEV_JSONL OUT_JSONL RECEIPT_JSON [OFFSET]
"""
import hashlib
import json
import os
import sys
from collections import Counter

SRC, OUT, RECEIPT = sys.argv[1], sys.argv[2], sys.argv[3]
OFFSET = int(sys.argv[4]) if len(sys.argv) > 4 else 37


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    by_spk = {}
    for i, r in enumerate(rows):
        by_spk.setdefault(r.get("speaker"), []).append(i)
    out_rows = []
    bad = 0
    for i, r in enumerate(rows):
        pool = by_spk[r.get("speaker")]
        j = pool[(pool.index(i) + OFFSET) % len(pool)]
        cand = rows[j]
        if os.path.realpath(cand["audio"]) == os.path.realpath(r["audio"]):
            bad += 1
            continue
        nr = dict(r)
        nr["prompt_audio"] = cand["audio"]
        nr["prompt_source_filename"] = cand["filename"]
        out_rows.append(nr)
    with open(OUT, "w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    receipt = {
        "source_manifest": SRC,
        "source_sha256": sha256(SRC),
        "panel_manifest": OUT,
        "panel_sha256": sha256(OUT),
        "offset": OFFSET,
        "n_in": len(rows),
        "n_out": len(out_rows),
        "n_skipped_same_recording": bad,
        "speakers": dict(Counter(r.get("speaker") for r in out_rows)),
        "builder": "reviews/20261225_phonetic/ka_panel_build.py",
        "limitations": [
            "single pseudo-speaker in ka_dev (female_dev): generation panel voice diversity = 1",
            "prompt drawn from same pseudo-speaker pool; prompt_is_target_recording exclusion enforced by evaluator contract",
        ],
    }
    with open(RECEIPT, "w") as fh:
        json.dump(receipt, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: receipt[k] for k in
                      ("n_in", "n_out", "n_skipped_same_recording", "speakers")},
                     indent=1))


if __name__ == "__main__":
    main()
