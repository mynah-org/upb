"""Build AR-amplified replay manifest (PREREG_V3_ARMITIGATION).

Duplicates AR rows x2 (oversampling) in the trimmed replay pool;
all other rows unchanged and in order, AR copies appended. Receipt
with counts and sha256 of source/output.

usage: ka_replay_ar2x_build.py SRC OUT_JSONL RECEIPT_JSON
"""
import collections
import hashlib
import json
import sys

SRC, OUT, RECEIPT = sys.argv[1:4]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    cnt = collections.Counter(r.get("language") for r in rows)
    ar = [r for r in rows if r.get("language") == "ar"]
    out = rows + ar
    with open(OUT, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rec = {
        "source": SRC, "source_sha256": sha256(SRC),
        "output": OUT, "output_sha256": sha256(OUT),
        "n_source": len(rows), "n_output": len(out),
        "counts_source": dict(cnt),
        "ar_rows_source": len(ar), "ar_rows_output": 2 * len(ar),
        "construction": "AR rows duplicated x2 (oversampling); all "
                        "other rows unchanged, order preserved, AR "
                        "copies appended",
        "builder": "reviews/20261225_phonetic/ka_replay_ar2x_build.py",
        "prereg": "reviews/20261225_phonetic/PREREG_V3_ARMITIGATION.md",
    }
    with open(RECEIPT, "w") as f:
        json.dump(rec, f, indent=1)
    print(rec["n_source"], "->", rec["n_output"],
          "ar", rec["ar_rows_source"], "->", rec["ar_rows_output"])
    print("counts", dict(cnt))


if __name__ == "__main__":
    main()
