"""words[] coverage measurement for the PT replay pool (D1 companion, worker CPU).

Contract-faithful variant A: join pool rows to recipe_eu train_ipa rows by
audio_sha256 (candidate = same basename), require IPA equality (source IPA
rebuilt from words[].word sequence), validate words[] against pool duration.
Expected finding for trimmed pools: sha joins collapse because trimmed
audio bytes differ from source bytes — that is a measurement result, not a
script failure.

Variant B (diagnostic only): identity by recording-id prefix + pool IPA as
contiguous subsequence of source IPA words. Estimates recoverable coverage
if builders rejoin pre-trim or record trim offsets. NOT a production join.

Usage: cpu.sh words_coverage.py POOL_JSONL TRAIN_IPA_JSONL OUT_JSON [--language pt]
"""
import hashlib
import json
import os
import sys
from collections import Counter


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_words(words, duration_s=None):
    prev = 0.0
    for w in words:
        if not (w["end"] > w["start"] >= prev):
            return "non_monotonic_or_empty"
        if duration_s is not None and w["end"] > duration_s + 1e-6:
            return "beyond_duration"
        prev = w["end"]
    return None


def main(argv):
    pool_path, source_path, out_path = argv[1:4]
    language = "pt"
    if "--language" in argv:
        language = argv[argv.index("--language") + 1]
    pool = [json.loads(l) for l in open(pool_path) if l.strip()]
    pool = [r for r in pool if r.get("language") == language]
    source = [json.loads(l) for l in open(source_path) if l.strip()]
    by_base = {}
    for r in source:
        by_base.setdefault(os.path.basename(str(r.get("path") or "")), []).append(r)
    counts = Counter()
    examples = {}
    for r in pool:
        audio = str(r.get("audio") or "")
        base = os.path.basename(audio)
        cands = by_base.get(base, [])
        # variant A: sha-verified candidate
        status = "no_candidate_by_basename"
        if cands and os.path.exists(audio):
            psha = _sha256_file(audio)
            verified = [c for c in cands if os.path.exists(str(c.get("path")))
                        and _sha256_file(str(c["path"])) == psha]
            if not verified:
                status = "candidate_sha_mismatch_trimmed_or_other"
            else:
                src = verified[0]
                src_ipa = " ".join(w["word"] for w in src.get("words") or [])
                if src_ipa != str(r.get("ipa") or ""):
                    status = "sha_joined_ipa_mismatch"
                else:
                    bad = _valid_words(src.get("words") or [], r.get("duration"))
                    status = "joined" if bad is None else f"timing_invalid:{bad}"
        counts[f"A:{status}"] += 1
        examples.setdefault(f"A:{status}", r.get("filename"))
        # variant B: recording-id prefix + IPA subsequence (diagnostic)
        stem = base.rsplit(".", 1)[0]
        rec = "_".join(stem.split("_")[:-1]) if "_" in stem else stem
        pool_ipa = str(r.get("ipa") or "")
        hit = False
        for c in source:
            cstem = os.path.basename(str(c.get("path") or "")).rsplit(".", 1)[0]
            if not cstem.startswith(rec):
                continue
            src_words = [w["word"] for w in c.get("words") or []]
            pw = pool_ipa.split()
            if pw and any(src_words[i:i + len(pw)] == pw for i in range(len(src_words) - len(pw) + 1)):
                hit = True
                break
        counts[f"B:{'ipa_subsequence_found' if hit else 'not_found'}"] += 1
    out = {"pool": pool_path, "source": source_path, "language": language,
           "n_pool_rows": len(pool), "n_source_rows": len(source),
           "counts": dict(counts), "examples": examples}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
