#!/usr/bin/env python3
"""Weekend DGX2 B25/B40 frozen splits (DGX2_PLAN_REVISED.md B25). CPU, deterministic, stdlib only.
Source: regression/cumulative3/cmerge_items.json (PX Tamil ta3_x + Kabyle kab1c_x items and the kab1c_x replay panel).
Split rule (C-MERGE Amendment 1): speaker -> dev if int(sha256("cmerge_split|" + speaker), 16) % 2 == 0 else hold,
applied per language and role (the rule is a pure function of the speaker, so a speaker never crosses splits).
Stress: the Polish loop item pl__3492_2857_000019, the archived F-divergent replay keys (es / it / nl / pl / pt) and (v2) the
five continuation / re-reading keys of the coordinator triage (fr x2, pl x3), seeds 11 and 12; they, their speakers and their families are excluded from dev and hold (named stress cases outside the estimand).
Family = language + normalised sentence text (ipa when no text); a family present in both splits is removed from dev
(cross-split alias), so hold stays untouched. Word-level aliasing across different sentences: NOT VERIFIED.
Selection inside each split: stable sha256 order, round-robin over roles (Tamil, Kabyle) or replay languages (legacy).
usage: wk_split.py OUT_DIR"""
import hashlib, json, sys, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"
SRC = S / "regression/cumulative3/cmerge_items.json"
TARGET = {"dev": {"ta": 48, "kab": 72, "legacy": 48}, "hold": {"ta": 64, "kab": 112, "legacy": 72}}
STRESS = {"pl__3492_2857_000019": [11, 12], "pt__13196_13511_000004": [11, 12], "es__12428_12700_000001": [11, 12],
          "nl__123_2211_000030": [11, 12], "it__12428_11418_000089": [11, 12],
          # v2 (coordinator triage 2026-12-04, auto_eval/regress_pairs.jsonl): continuation past the end of the text /
          # re-reading of the last phrase, B11 vs base (PER rise >= .20 and speech > 1.30x base, stock and F alike)
          "fr__10065_10039_000443": [11, 12], "fr__11954_7727_000042": [11, 12], "pl__3492_2857_000012": [11, 12],
          "pl__3492_2857_000038": [11, 12], "pl__7014_6254_000414": [11, 12]}
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
out = Path(sys.argv[1])
for f in ("dev.json", "hold.json", "stress.json"):
    if (out / f).exists(): sys.exit(f"refusing to overwrite {out/f}")
items = json.loads(SRC.read_text(encoding="utf-8"))["items"]
text = {}
for m in (S / "run/ta3_x/eval.jsonl", S / "run/kab1c_x/eval.jsonl", S / "run/kab1c_x/kab_eval.jsonl"):
    for l in open(m, encoding="utf-8"):
        r = json.loads(l); text.setdefault(r["filename"], r.get("text") or "")
grp = lambda it: it["language"] if it["language"] in ("ta", "kab") else "legacy"
fam = lambda it: grp(it) + "|" + " ".join((text.get(it["filename"]) or it["ipa"]).lower().split())
stress = [it for it in items if it["filename"] in STRESS]
assert len(stress) == len(STRESS), [it["filename"] for it in stress]
st_spk = {it["speaker"] for it in stress}; st_fam = {fam(it) for it in stress}
split = lambda it: "dev" if int(h("cmerge_split|" + it["speaker"]), 16) % 2 == 0 else "hold"
pool = collections.defaultdict(list); excluded = collections.Counter()
for it in items:
    if it["filename"] in STRESS or it["speaker"] in st_spk or fam(it) in st_fam:
        excluded["stress_item_speaker_or_family"] += 1; continue
    pool[split(it)].append(it)
hold_fam = {fam(it) for it in pool["hold"]}
dev = [it for it in pool["dev"] if fam(it) not in hold_fam]; excluded["dev_cross_split_alias"] = len(pool["dev"]) - len(dev); pool["dev"] = dev
res, rep = {}, {"source": str(SRC), "source_sha256": h(SRC.read_text(encoding="utf-8")) if False else hashlib.sha256(SRC.read_bytes()).hexdigest(),
                "rule": __doc__.split("usage")[0].strip(), "targets": TARGET, "excluded": dict(excluded), "splits": {}}
for sp in ("dev", "hold"):
    chosen = []
    for g, n in TARGET[sp].items():
        cand = [it for it in pool[sp] if grp(it) == g]
        key = (lambda it: it["role"]) if g in ("ta", "kab") else (lambda it: it["language"])
        buckets = collections.defaultdict(list)
        for it in sorted(cand, key=lambda it: h("wk_order|" + it["id"])):
            buckets[key(it)].append(it)
        seen_fam, pick, order = set(), [], sorted(buckets)
        while len(pick) < n and any(buckets[b] for b in order):
            for b in order:
                while buckets[b]:
                    it = buckets[b].pop(0)
                    if fam(it) in seen_fam: continue
                    seen_fam.add(fam(it)); pick.append(it); break
                if len(pick) >= n: break
        chosen += pick
        rep["splits"].setdefault(sp, {})[g] = {"target": n, "selected": len(pick), "available": len(cand),
                                              "speakers": len({it["speaker"] for it in pick}),
                                              "by_key": dict(collections.Counter(key(it) for it in pick))}
    res[sp] = chosen
# disjointness checks
for a, b in (("dev", "hold"),):
    sa = {it["speaker"] for it in res[a]}; sb = {it["speaker"] for it in res[b]}
    fa = {fam(it) for it in res[a]}; fb = {fam(it) for it in res[b]}
    rep["disjoint"] = {"speakers_overlap": len(sa & sb), "families_overlap": len(fa & fb),
                       "stress_speakers_in_splits": len(st_spk & (sa | sb)), "ids_overlap": len({i["id"] for i in res[a]} & {i["id"] for i in res[b]})}
    assert not (sa & sb) and not (fa & fb) and not (st_spk & (sa | sb)), rep["disjoint"]
out.mkdir(parents=True, exist_ok=True)
for sp in ("dev", "hold"):
    (out / f"{sp}.json").write_text(json.dumps({"schema": "cmerge-items/1+wk", "split": sp, "items": res[sp]}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as f:
        for it in res[sp]: f.write(json.dumps({**it, "family": fam(it)}, ensure_ascii=False) + "\n")
st_items = [{**it, "stress_seeds": STRESS[it["filename"]], "stress_kind": "polish_loop" if it["filename"] == "pl__3492_2857_000019" else ("F_divergent" if it["filename"].split("__")[0] in ("pt", "es", "nl", "it") else "continuation")} for it in stress]
(out / "stress.json").write_text(json.dumps({"schema": "cmerge-items/1+wk", "split": "stress", "items": st_items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
with open(out / "stress.jsonl", "w", encoding="utf-8") as f:
    for it in st_items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
rep["stress"] = {it["filename"]: {"seeds": STRESS[it["filename"]], "language": it["language"], "speaker": it["speaker"]} for it in stress}
(out / "SPLIT_REPORT.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: rep[k] for k in ("excluded", "splits", "disjoint")}, ensure_ascii=False))
