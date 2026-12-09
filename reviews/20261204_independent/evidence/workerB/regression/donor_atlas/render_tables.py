"""Markdown tables from donor_atlas.json (CPU). usage: render_tables.py donor_atlas.json OUT.md"""
import json
import sys

A = json.load(open(sys.argv[1], encoding="utf-8"))
MIX = ["am", "cs", "de", "en", "es", "et", "fr", "ha", "hi", "it", "ko", "lg", "nl", "pl", "pt", "ru", "rw", "sn", "sw",
       "tr", "xh", "yo", "zu"]
out = []
P = out.append


def short(v, n=60):
    v = str(v)
    return v if len(v) <= n else v[: n - 1] + "…"


P("## Languages (layer 2 denominators, stit.ipa-seg/1)\n")
P("| lang | unique h | weighted h | repeat × | speakers identified (source) | stress marks (uniq) | tone letters (uniq) |")
P("|---|---|---|---|---|---|---|")
for lg, m in sorted(A["languages"].items()):
    if "hours_unique" not in m:
        P(f"| {lg} | metadata only | – | – | {short(json.dumps(m.get('metadata_only', {}).get('train_cv', {})), 70)} | – | – |")
        continue
    P(f"| {lg} | {m['hours_unique']} | {m['hours_weighted']} | {m['repeat_factor']} | {m['speakers_identified']} "
      f"({', '.join(f'{k} {v}' for k, v in m['speaker_id_source'].items())}) | {m['stress_marks_unique']} | {m['tone_letters_unique']} |")

classes = []
for r in A["rows"]:
    if r["class"] not in classes:
        classes.append(r["class"])
P("\n## Per-class contrast table\n")
P("L1 = languages whose PHOIBLE-format inventory lists BOTH members (Mixed23 / candidates). "
  "L2 = Mixed23 languages with ≥ %d unique tokens of each member (label support), with unique marked tokens; "
  "donor manifests (kab, ta) shown separately. T = testability weight used by the set-cover.\n" % A["label_min_unique"])
for cl in classes:
    P(f"\n### {cl}\n")
    P("| contrast | T | L1 Mixed23 | L1 candidates | L2 Mixed23 label support (marked uniq) | L2 kab / ta | L3 real speech | L4 backbone | L5 encoder | L6 reuse |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for r in [x for x in A["rows"] if x["class"] == cl]:
        l1m = [lg for lg in MIX if r["layer1"][lg]["status"] == "DOCUMENTED"]
        l1c = [lg for lg, v in r["layer1"].items() if lg not in MIX and v["status"] == "DOCUMENTED"]
        l2 = sorted(((lg, v) for lg, v in r["layer2"].items() if lg in MIX), key=lambda kv: -kv[1]["marked_u"])
        sup = [f"{lg} {v['marked_u']}" for lg, v in l2 if v["label_support"]]
        nosup = [f"{lg} {v['marked_u']}{' DEFECT' if v['defect'] else ''}" for lg, v in l2 if not v["label_support"] and v["marked_u"] > 0]
        don = [f"{lg} {v['marked_u']}/{v['plain_u']}" for lg, v in r["layer2"].items() if lg not in MIX]
        l3 = "; ".join(f"{lg}: {short(v['value'], 45)}" for lg, v in r["layer3"].items()) or f"NO CELL ({r['layer3_class']['status']})"
        l4 = "; ".join(f"{lg}: {short(v['value'], 45)}" for lg, v in r["layer4"].items()) or "NOT MEASURED"
        l5 = "; ".join(f"{lg}: {short(v['value'], 40)}" for lg, v in r["layer5"].items()) or "NOT MEASURED"
        l6 = "; ".join(f"{lg}: {short(v['value'], 40)}" for lg, v in r["layer6"].items()) or "NOT MEASURED"
        P(f"| {r['contrast']} | {r['testability']} | {len(l1m)} | {' '.join(l1c) or '–'} | "
          f"{', '.join(sup) or '–'}{' (below min: ' + ', '.join(nosup[:4]) + ')' if nosup else ''} | {', '.join(don) or '–'} | "
          f"{l3} | {l4} | {l5} | {l6} |")

P("\n## Position × neighbour detail for the contrasts with an instrument (unique tokens marked / plain)\n")
for r in A["rows"]:
    if not r["layer3"] and not r["layer4"]:
        continue
    for lg, v in r["layer2"].items():
        if v["marked_u"] < 20:
            continue
        bp = v["by_position_u"]
        P(f"- {r['contrast']} [{lg}]: " + ", ".join(f"{pos} {bp.get(pos, {}).get('m_u', 0)}/{bp.get(pos, {}).get('p_u', 0)}"
                                               for pos in ("initial", "medial", "final")))

sc = A["setcover"]
P("\n## Set-cover\n")
P(sc["rule"] + "\n")
for name in ("coverage_optimised", "conventional_popularity", "on_worker_only"):
    e = sc[name]
    P(f"\n### {name}: {' → '.join(e['order'])} (weighted score {e['weighted_score']})\n")
    for s in e["steps"]:
        P(f"- {s['lang']}: +{s['marginal_testable_gain']} — {' '.join(s['contrasts_reaching_redundancy'])}")
    P("\n| testability tier | contrasts | ≥ 2 independent languages after selection | Mixed23 labels alone |")
    P("|---|---|---|---|")
    for k, v in e["summary"].items():
        P(f"| {k} | {v['contrasts']} | {v['with_2plus_independent_languages_documented']} | {v['baseline_mixed23_labels']} |")
    P(f"\nclasses gaining redundancy: {', '.join(e['classes_gaining_redundancy'])}")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("RENDER_DONE")
