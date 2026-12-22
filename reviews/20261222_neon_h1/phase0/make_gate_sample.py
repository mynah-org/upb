"""Terminal-phone gate sample (H1 Phase-0 step 5): deterministic stride
sample of trimmed uniques per pool/language, joined with pool IPA.
Outputs gate_manifest.jsonl (audio+ipa for boundary_gaps forced) and
gate_keys.json (audio -> {pool, language, cut_s, ipa}).
"""
import json
import sys

BASE = "reviews/20261222_neon_h1/phase0"
POOLS = {
    "ar": (f"{BASE}/ar_donor_h1.receipt.json", "/tmp/R1.jsonl", 54, None),
    "replay": (f"{BASE}/replay_h1.receipt.json", "/tmp/replay_pvdeespt_trim.jsonl",
               None, 12),  # per-language cap
}


def stride_sample(items, n):
    if n is None or len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main():
    out_rows, keys = [], {}
    for pool, (receipt_path, manifest_path, total_n, per_lang_n) in POOLS.items():
        receipt = json.load(open(receipt_path))
        rows = [json.loads(l) for l in open(manifest_path) if l.strip()]
        by_audio = {}
        for r in rows:
            by_audio.setdefault(str(r["audio"]), r)
        trims = [x for x in receipt["rows"] if x["action"] == "trim"]
        if per_lang_n:
            by_lang = {}
            for t in trims:
                lang = str(by_audio[t["audio"]].get("language", "?"))
                by_lang.setdefault(lang, []).append(t)
            sampled = []
            for lang in sorted(by_lang):
                sampled += stride_sample(by_lang[lang], per_lang_n)
        else:
            sampled = stride_sample(trims, total_n)
        for t in sampled:
            src = t["audio"]
            row = by_audio[src]
            rec = {"filename": row.get("filename", src),
                   "language": row.get("language"), "speaker": row.get("speaker"),
                   "audio": src, "ipa": row.get("ipa", "")}
            out_rows.append(rec)
            keys[src] = {"pool": pool, "language": row.get("language"),
                         "cut_s": t["cut_s"], "trail_s": t["trail_s"],
                         "tail_rel_db": t["tail_rel_db"], "ipa": row.get("ipa", "")}
        print(pool, "sampled", len(sampled), "of", len(trims))
    with open(f"{BASE}/gate_manifest.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(keys, open(f"{BASE}/gate_keys.json", "w"), indent=1, ensure_ascii=False)
    print("total", len(out_rows))


if __name__ == "__main__":
    main()
