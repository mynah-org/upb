"""Build AR-protected replay pool (PREREG_V3_ARMITIGATION).

Appends a deterministic stride subsample (~360 rows) of
ar_donor/ar_train_full_written.jsonl to replay_pvdeespt_trim.jsonl.
Train file only: rows are disjoint from the ar_donor/dev.jsonl
retention panel by construction. Receipt with counts + sha256;
overlap check against dev filenames asserted empty.

usage: ka_replay_plusar_build.py BASE AR_TRAIN AR_DEV OUT RECEIPT [STRIDE]
"""
import hashlib
import json
import sys

BASE, AR_TRAIN, AR_DEV, OUT, RECEIPT = sys.argv[1:6]
STRIDE = int(sys.argv[6]) if len(sys.argv) > 6 else 28


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    base = load(BASE)
    ar_train = load(AR_TRAIN)
    ar_dev = load(AR_DEV)
    sub = ar_train[::STRIDE]
    dev_keys = {(r.get("filename"), r.get("audio")) for r in ar_dev}
    bad = [r for r in sub
           if (r.get("filename"), r.get("audio")) in dev_keys]
    assert not bad, f"{len(bad)} AR subsample rows overlap dev panel"
    out = base + sub
    with open(OUT, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rec = {
        "base": BASE, "base_sha256": sha256(BASE), "n_base": len(base),
        "ar_train": AR_TRAIN, "ar_train_sha256": sha256(AR_TRAIN),
        "ar_dev_panel": AR_DEV, "stride": STRIDE,
        "n_ar_subsample": len(sub), "n_output": len(out),
        "output": OUT, "output_sha256": sha256(OUT),
        "overlap_with_dev_panel": 0,
        "construction": "base pool in order + every STRIDE-th AR train "
                        "row appended (train file only, panel-disjoint)",
        "builder": "reviews/20261225_phonetic/ka_replay_plusar_build.py",
        "prereg": "reviews/20261225_phonetic/PREREG_V3_ARMITIGATION.md",
    }
    with open(RECEIPT, "w") as f:
        json.dump(rec, f, indent=1)
    print("base", len(base), "+ ar", len(sub), "=", len(out),
          "overlap", len(bad))


if __name__ == "__main__":
    main()
