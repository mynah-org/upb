"""H1 scoring of generated audio (CPU): per record the recogniser's greedy phones (for rest-of-sentence PER, first phone,
empty), the Kabyle probe score at every pair position the text carries (edited: the marked phone; control: the plain
phone at the same index), and voice_cos (preservation.py log-mel statistic vs the real target recording of the row).
usage: h1_score.py ITEMS.json GEN_RESULTS.json OUT.json [--max-records N]"""
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_core as C  # noqa: E402
from preservation import cos, logmel_stats  # noqa: E402


def main():
    items, res_p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    maxr = int(sys.argv[sys.argv.index("--max-records") + 1]) if "--max-records" in sys.argv else None
    it = json.loads(items.read_text(encoding="utf-8"))
    texts = {t["text_id"]: t for t in it["texts"]}
    targets = collections.defaultdict(list)
    for p in it["pairs"]:
        for k in (p["control"], p["edited"]):
            e = (p["phone_index"], [p["contrast"]])
            if e not in targets[k]:
                targets[k].append(e)
    res = json.loads(res_p.read_text(encoding="utf-8"))
    recs = res["records"][:maxr] if maxr else res["records"]
    sc = C.Scorer(threads=6)
    real, out_recs, stats, t0 = {}, [], collections.Counter(), time.time()
    for n, r in enumerate(recs):
        t = texts[r["text_id"]]
        path = res_p.parent / r["file"]
        d = sc.run(path, t["ipa"].split(), targets[r["text_id"]])
        stats[d.get("status", "?")] += 1
        if t["real_audio"] not in real:
            real[t["real_audio"]] = logmel_stats(Path(t["real_audio"]))
        g = logmel_stats(path) if d.get("status") == "ok" else None
        vc = None if g is None or real[t["real_audio"]] is None else float(cos(g, real[t["real_audio"]]))
        out_recs.append({**{k: r[k] for k in ("system", "condition", "text_id", "language", "tag", "file", "frames", "hit_max_frames", "duration_s")},
                         "status": d.get("status"), "hyp": d["hyp"], "targets": d["targets"], "voice_cos": vc})
        if n % 50 == 0:
            print(n, len(recs), dict(stats), round(time.time() - t0), flush=True)
    out.write_text(json.dumps({"schema": "h1-score/1", "gen": str(res_p), "items": str(items), "stats": dict(stats),
                               "probes": {k: v["sha256"] for k, v in sc.probes.items()}, "records": out_recs,
                               "seconds": round(time.time() - t0)}, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(stats)))
    print("H1_SCORE_DONE")


if __name__ == "__main__":
    main()
