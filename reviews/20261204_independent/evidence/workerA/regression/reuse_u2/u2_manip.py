"""U2 manipulation checks on the prompt windows (CPU; before generation). Re-uses the H1 recogniser (h1_core.Scorer,
greedy phones) and the H1 voice statistic (preservation.logmel_stats / cos). Per group (kab, host) and level (scr, fine):
  M1 content destroyed: normalised edit distance between the greedy phone strings of the scrambled and the intact window,
     against an unrelated baseline = the same distance between two different intact windows of the group (window i vs
     i+1 in sorted order). PASS if median(scrambled vs intact) >= 0.75 x median(unrelated).
  M2 timbre proxy kept: nearest neighbour (log-mel statistic cosine) of each scrambled window among all intact windows of
     the group is its own intact window. PASS if >= 0.9. (Weak by construction: segment re-ordering keeps the long-term
     spectrum; there is no speaker-verification model on worker A. Stated as a limit.)
usage: u2_manip.py MAP.json OUT_PREFIX"""
import json, statistics, sys
from pathlib import Path
H = Path.home() / "fable-upb-staging/regression/reuse_h1"
sys.path.insert(0, str(H))
import h1_core as C  # noqa: E402
from preservation import cos, logmel_stats  # noqa: E402


def ned(a, b):
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def main():
    mp = json.load(open(sys.argv[1], encoding="utf-8"))
    outp = sys.argv[2]
    lim = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    sc = C.Scorer(threads=6)
    res = {"schema": "u2-manip/1", "groups": {}}
    lines = ["# U2 manipulation checks (prompt windows; recogniser greedy phones + log-mel statistic)"]
    for g in ("kab", "host"):
        paths = sorted(p for p, gg in mp["group"].items() if gg == g)[:lim]
        hyp = {lv: {p: sc.run(Path(mp[lv][p]), [], [])["hyp"] for p in paths} for lv in ("intact", "scr", "fine")}
        lm = {lv: {p: logmel_stats(Path(mp[lv][p])) for p in paths} for lv in ("intact", "scr", "fine")}
        unrel = [ned(hyp["intact"][paths[i]], hyp["intact"][paths[(i + 1) % len(paths)]]) for i in range(len(paths))]
        gr = {"n": len(paths), "unrelated_median": round(statistics.median(unrel), 3)}
        for lv in ("scr", "fine"):
            dd = [ned(hyp[lv][p], hyp["intact"][p]) for p in paths]
            nn = 0
            for p in paths:
                best = max(paths, key=lambda q: cos(lm[lv][p], lm["intact"][q]))
                nn += best == p
            gr[lv] = {"ned_median": round(statistics.median(dd), 3), "M1_content_destroyed": statistics.median(dd) >= 0.75 * gr["unrelated_median"],
                      "self_cos_median": round(statistics.median(float(cos(lm[lv][p], lm["intact"][p])) for p in paths), 4),
                      "nn_self_rate": round(nn / len(paths), 3), "M2_timbre_proxy_kept": nn / len(paths) >= 0.9}
            lines.append(f"  {g:4s} {lv:4s} n {len(paths):3d}  ned(scrambled, intact) median {gr[lv]['ned_median']:.3f} vs unrelated "
                         f"{gr['unrelated_median']:.3f} -> M1 {'PASS' if gr[lv]['M1_content_destroyed'] else 'FAIL'};  "
                         f"log-mel cos {gr[lv]['self_cos_median']:.4f}, NN self {gr[lv]['nn_self_rate']:.2f} -> M2 {'PASS' if gr[lv]['M2_timbre_proxy_kept'] else 'FAIL'}")
        gr["examples"] = {p: {lv: hyp[lv][p][:80] for lv in hyp} for p in paths[:2]}
        res["groups"][g] = gr
    json.dump(res, open(outp + ".json", "w"), ensure_ascii=False, indent=1)
    open(outp + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("U2_MANIP_DONE")


if __name__ == "__main__":
    main()
