#!/usr/bin/env python3
"""Complementary-donor ranking for the UPB-native pool (pure Python, reads the 2026-12-04 donor atlas).

The atlas ranked donors against the 23-language label set of the previous backbone. The UPB-native parents are
trained on 7 languages, so the complement is different. Same rule as the atlas, new baseline:

  support(contrast) = languages whose documented inventory has BOTH members (atlas layer 1, PHOIBLE format);
                      zu / xh and hi / ur count as one cluster;
  gain(donor)       = sum over contrasts of testability x (new independent support, capped at 2 in total),
                      so a contrast gains from a first AND a second language (variety with redundancy);
  greedy order over the candidate set, K steps.

Layer 1 is theory, not labels and not sound: the ranking proposes, the acquisition readout decides. Contrasts
with testability 0 (no instrument) add nothing, by construction: a donor whose class cannot be scored cannot be
called acquired. usage: donor_cover_native.py ATLAS.json POOL(csv) CANDIDATES(csv) [K] [ALREADY(csv)]"""
import json
import sys

CLUSTER = {"zu": "xh", "ur": "hi"}


def support(row, langs):
    return {CLUSTER.get(lg, lg) for lg in langs if row["layer1"].get(lg, {}).get("status") == "DOCUMENTED"}


def rank(rows, pool, candidates, k, already=()):
    cov = {r["contrast"]: support(r, list(pool) + list(already)) for r in rows}
    order, left = [], [c for c in candidates if c not in pool and c not in already]

    def gain(lg):
        g, hit = 0.0, []
        for r in rows:
            have = cov[r["contrast"]]
            new = support(r, [lg]) - have
            if new and len(have) < 2:
                g += float(r.get("testability") or 0.0)
                hit.append(r["contrast"])
        return g, hit

    for _ in range(k):
        scored = sorted(((gain(lg), lg) for lg in left), key=lambda x: (-x[0][0], x[1]))
        if not scored or scored[0][0][0] <= 0:
            break
        (g, hit), lg = scored[0]
        testable = [c for c in hit if next(r for r in rows if r["contrast"] == c).get("testability")]
        order.append({"donor": lg, "gain": g, "testable_contrasts": testable, "untestable_contrasts": len(hit) - len(testable),
                      "runner_up": [(x[1], x[0][0]) for x in scored[1:4]]})
        for r in rows:
            cov[r["contrast"]] |= support(r, [lg])
        left.remove(lg)
    redundant = sum(1 for r in rows if len(cov[r["contrast"]]) >= 2)
    return {"order": order, "contrasts": len(rows), "with_two_languages_after": redundant,
            "with_two_languages_before": sum(1 for r in rows if len(support(r, list(pool) + list(already))) >= 2)}


if __name__ == "__main__":
    atlas = json.load(open(sys.argv[1]))
    pool, cand = sys.argv[2].split(","), sys.argv[3].split(",")
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    already = [x for x in (sys.argv[5].split(",") if len(sys.argv) > 5 else []) if x]
    print(json.dumps({"pool": pool, "already": already, "candidates": cand, **rank(atlas["rows"], pool, cand, k, already)},
                     ensure_ascii=False, indent=1))
