"""H1 readout (CPU) with the rule pre-registered in regression/reuse_h1/PREREG_H1_20261204.md (fixed before any generation).
Inputs: items.json, realcal.json (real host speech false alarms), scores.json (h1_score.py), KR4_probes.json (Kabyle
in-language ceiling, kab+realign medial cell), the generation job's results.json (GPU seconds, not generated).
usage: h1_summary.py ITEMS REALCAL SCORES KR4_PROBES GEN_JOB_RESULTS OUT_PREFIX"""
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/short_utterance_20261202"))
from leak import norm  # noqa: E402

CAND, FLOOR = "kab+realign", "base+upb"
SYSTEMS = ["kab+realign", "kab+table", "kab+upb", "kab+realign_replay", "base+upb"]
LIMIT = ("EVALUATOR LIMIT: the Kabyle probes are validated on Kabyle speech only; every cross-language / nonce reading is EXPLORATORY. "
         "Host content = wav2vec2 espeak recogniser, calibrated for cs de en es fr it only (nl pl pt ru exploratory). No listening. One seed (11).")
MIN_PAIRS = 15
CAL_LANGS = ["cs", "de", "en", "es", "fr", "it"]
NOT_USABLE_ANYWHERE = {"ħ|h"}  # brief + prior evidence (German h judged ħ .71); the real-speech check did not clear it in any language


def rest_per(hyp, words, skip):
    segs = [norm(w) for w in words]
    ref = "".join(segs)
    a = sum(len(s) for s in segs[:skip]) if skip is not None else len(ref)
    b = a + (len(segs[skip]) if skip is not None else 0)
    h = norm(hyp)
    n, m = len(ref), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (ref[i - 1] != h[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
    i, j, cost = n, m, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != h[j - 1]):
            cost += (ref[i - 1] != h[j - 1]) and not (a <= i - 1 < b); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            cost += not (a <= i - 1 < b); i -= 1
        else:
            cost += not (a <= i <= b) if skip is not None else 1; j -= 1
    den = n - (b - a)
    return cost / den if den > 0 else None


def boot(units, fn, n=2000, seed=0):
    """units: dict unit -> list of rows; fn(list of rows) -> value. Percentile 95 % interval over resampled units."""
    rng = random.Random(seed)
    keys = list(units)
    if len(keys) < 2:
        return [None, None]
    vals = []
    for _ in range(n):
        rows = [r for k in (rng.choice(keys) for _ in keys) for r in units[k]]
        v = fn(rows)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]


def dfn(rows):
    return (sum(r[1] for r in rows) - sum(r[2] for r in rows)) / len(rows) if rows else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def main():
    items, realcal, scores, kr4, genres, outp = sys.argv[1:7]
    it = json.load(open(items, encoding="utf-8"))
    rc = json.load(open(realcal, encoding="utf-8"))["cells"]
    sc = json.load(open(scores, encoding="utf-8"))
    k4 = json.load(open(kr4, encoding="utf-8"))["cells"]
    gj = json.load(open(genres, encoding="utf-8")) if Path(genres).exists() else {}
    texts = {t["text_id"]: t for t in it["texts"]}
    R = {(r["system"], r["condition"], r["text_id"]): r for r in sc["records"]}
    pairs = it["pairs"]

    # ---- usability (pre-registered): calibrated / exploratory pools need a USABLE real-speech cell in the host language;
    # nonce pairs are excluded where the carrier language has a NOT_USABLE cell, kept (flagged) where it has none.
    def usable(p):
        c = rc.get(f"{p['language']}|{p['contrast']}|medial")
        if p["contrast"] in NOT_USABLE_ANYWHERE:
            return False, "contrast_not_usable_cross_language"
        if p["pool"] == "nonce":
            if not any(rc.get(f"{lg}|{p['contrast']}|medial", {}).get("usable") for lg in CAL_LANGS):
                return False, "no_usable_calibrated_host_cell"
            if c is not None and c["n_tokens"] >= 20 and c["n_items"] >= 5 and not c["usable"]:
                return False, "host_cell_not_usable"
            return True, "host_cell_usable" if c is not None and c.get("usable") else "no_host_cell"
        if c is None:
            return False, "no_host_cell"
        return bool(c["usable"]), "host_cell_usable" if c["usable"] else "host_cell_not_usable"

    def ceiling(key):
        mk, pl = key.split("|")
        h = k4.get(f"{CAND}|{key}|{mk}|medial|all", {}).get("rate_judged_marked")
        f = k4.get(f"{CAND}|{key}|{pl}|medial|all", {}).get("rate_judged_marked")
        return None if h is None or f is None else {"hit": h, "fa": f, "d": round(h - f, 3),
                                                     "n_marked": k4[f"{CAND}|{key}|{mk}|medial|all"]["n_tokens"], "n_plain": k4[f"{CAND}|{key}|{pl}|medial|all"]["n_tokens"]}

    def probe_rows(system, cond, ps):
        rows, miss = [], collections.Counter()
        for p in ps:
            e, c = R.get((system, cond, p["edited"])), R.get((system, cond, p["control"]))
            if e is None or c is None:
                miss["not_generated"] += 1; continue
            te, tc = e["targets"].get(str(p["phone_index"]), {}), c["targets"].get(str(p["phone_index"]), {})
            if te.get("status") != "ok" or tc.get("status") != "ok":
                miss[f"unscored:{te.get('status', e.get('status'))}/{tc.get('status', c.get('status'))}"] += 1; continue
            rows.append((p["unit"], te["scores"][p["contrast"]] > 0, tc["scores"][p["contrast"]] > 0, p))
        return rows, miss

    def cellstat(rows):
        units = collections.defaultdict(list)
        for r in rows:
            units[r[0]].append(r)
        if not rows:
            return {"n_pairs": 0, "n_units": 0}
        return {"n_pairs": len(rows), "n_units": len(units), "hit_edited": mean([r[1] for r in rows]), "fa_control": mean([r[2] for r in rows]),
                "d": round(dfn(rows), 3), "d_ci95": boot(units, dfn)}

    out = {"schema": "h1-reuse/1", "limits": LIMIT, "prereg": "regression/reuse_h1/PREREG_H1_20261204.md", "contrasts": {}, "content": {}, "x2x2": {},
           "usability": {k: v for k, v in rc.items() if k.endswith("|medial")}}
    lines = ["# H1 cross-lingual / novel-context reuse of Kabyle-acquired phones (generation only; probes + recogniser; NO listening)", LIMIT, ""]
    lines.append("## Probe readout: d = hit(marked, edited) - false alarm(plain, control, same position); verdict per contrast x pool (candidate = kab+realign, floor = base+upb)")
    for pool in ("cal", "exp", "nonce"):
        for key in ["q|k", "zˤ|z", "ðˤ|ð", "ħ|h", "ʕ|ʁ"]:
            ps_all = [p for p in pairs if p["pool"] == pool and p["contrast"] == key]
            if not ps_all:
                continue
            us = [(p, usable(p)) for p in ps_all]
            ps = [p for p, u in us if u[0]]
            excl = collections.Counter(u[1] for p, u in us if not u[0])
            ceil = ceiling(key)
            row = {"pool": pool, "contrast": key, "n_pairs_built": len(ps_all), "n_pairs_usable_language": len(ps), "excluded": dict(excl),
                   "languages_usable": sorted({p["language"] for p in ps}), "kabyle_ceiling": ceil, "systems": {}}
            for s in SYSTEMS:
                rows, miss = probe_rows(s, "host", ps)
                row["systems"][s] = {**cellstat(rows), "missing": dict(miss)}
                if s == CAND:
                    row["candidate_by_language"] = {lg: cellstat([r for r in rows if r[3]["language"] == lg]) for lg in sorted({r[3]["language"] for r in rows})}
                    if pool == "nonce":
                        row["candidate_by_position"] = {ps_: cellstat([r for r in rows if r[3].get("nonce_position") == ps_]) for ps_ in ("medial", "initial", "final")}
                        row["candidate_by_host_flag"] = {f: cellstat([r for r in rows if usable(r[3])[1] == f]) for f in ("host_cell_usable", "no_host_cell")}
                    else:
                        row["candidate_kab_context_trigram_seen"] = {str(v): cellstat([r for r in rows if r[3]["kab_context_seen"]["trigram"] == v]) for v in (True, False)}
            c, f = row["systems"][CAND], row["systems"][FLOOR]
            if not ps:
                v, why = "INCONCLUSIVE", "no usable host-language probe cell (real-speech false alarm > .15 or too few tokens)"
            elif c["n_pairs"] < MIN_PAIRS or ceil is None:
                v, why = "INCONCLUSIVE", f"LOW_POWER: {c['n_pairs']} scored pairs < {MIN_PAIRS}" if ceil is not None else "no Kabyle ceiling cell"
            elif c["d"] < 0.15:
                v, why = "BOUND", "candidate d < .15"
            elif c["d"] >= 0.5 * ceil["d"] and f.get("n_pairs", 0) >= MIN_PAIRS and f["d"] < 0.15:
                v, why = "REUSED", f"candidate d {c['d']} >= half of Kabyle d {ceil['d']} and floor d {f['d']} < .15"
            else:
                v, why = "PARTIAL", (f"floor d {f.get('d')} >= .15 (floor also responds) " if f.get("d") is not None and f["d"] >= 0.15 else "") + \
                    (f"candidate d {c['d']} < half of Kabyle d {ceil['d']}" if c["d"] < 0.5 * ceil["d"] else "")
            row["verdict"], row["why"] = v, why
            row["exploratory"] = True
            out["contrasts"][f"{pool}|{key}"] = row
            lines.append(f"\n### {pool} | {key}: {v} ({why}); pairs built {len(ps_all)}, usable-language {len(ps)} {sorted({p['language'] for p in ps})}, excluded {dict(excl)}")
            lines.append(f"  Kabyle ceiling (KR4 kab+realign medial): {ceil}")
            lines.append(f"  {'system':<20}{'n':>5}{'units':>6}  {'hit':>6} {'fa':>6} {'d':>7}  d 95% CI")
            for s in SYSTEMS:
                x = row["systems"][s]
                if x["n_pairs"]:
                    lines.append(f"  {s:<20}{x['n_pairs']:>5}{x['n_units']:>6}  {x['hit_edited']:>6} {x['fa_control']:>6} {x['d']:>7}  {x['d_ci95']}  missing {x['missing']}")
                else:
                    lines.append(f"  {s:<20}    0  missing {x['missing']}")
            for lab in ("candidate_by_language", "candidate_by_position", "candidate_by_host_flag", "candidate_kab_context_trigram_seen"):
                if lab in row:
                    lines.append(f"  {lab}: " + "; ".join(f"{k} n={v['n_pairs']} d={v.get('d')}" for k, v in row[lab].items() if v["n_pairs"]))

    # ---- host content (calibrated pool decides; exploratory pool reported)
    lines.append("\n## Host content: paired rest-of-sentence PER (edited word excluded), edited - control, unit = sentence")
    for pool in ("cal", "exp"):
        for s in SYSTEMS:
            units = collections.defaultdict(list)
            for p in pairs:
                if p["pool"] != pool:
                    continue
                e, c = R.get((s, "host", p["edited"])), R.get((s, "host", p["control"]))
                if e is None or c is None:
                    continue
                words = texts[p["control"]]["ipa"].split()
                pe, pc = rest_per(e["hyp"], words, p["word_index"]), rest_per(c["hyp"], words, p["word_index"])
                if pe is not None and pc is not None:
                    units[p["unit"]].append(pe - pc)
            um = {u: sum(v) / len(v) for u, v in units.items()}
            vals = list(um.values())
            if not vals:
                continue
            m = sum(vals) / len(vals)
            ci = boot({u: [x] for u, x in um.items()}, lambda rows: sum(rows) / len(rows))
            v = "PRESERVED" if ci[1] is not None and ci[1] <= 0.03 else "DEGRADED" if ci[0] is not None and ci[0] > 0 and m > 0.03 else "INCONCLUSIVE"
            out["content"][f"{pool}|{s}|edited_minus_control"] = {"n_units": len(vals), "n_pairs": sum(len(x) for x in units.values()), "mean": round(m, 4), "ci95": ci,
                                                                  "verdict": v if pool == "cal" else v + " (exploratory languages)"}
            lines.append(f"  {pool:<5}{s:<20} units {len(vals):>4}  delta {m:+.4f} {ci}  {out['content'][f'{pool}|{s}|edited_minus_control']['verdict']}")
    lines.append("\n## Host content on CONTROL texts, system vs floor (full PER, paired by text), plus first-phone error / empty / cap / voice_cos by system (calibrated pool)")
    ctl = sorted({p["control"] for p in pairs if p["pool"] == "cal"})
    for s in SYSTEMS:
        rows = []
        for t in ctl:
            a, b = R.get((s, "host", t)), R.get((FLOOR, "host", t))
            if a is None:
                continue
            ref = norm(texts[t]["ipa"])
            h = norm(a["hyp"])
            per = rest_per(a["hyp"], texts[t]["ipa"].split(), None)
            perf = rest_per(b["hyp"], texts[t]["ipa"].split(), None) if b is not None else None
            rows.append({"per": per, "dper": None if perf is None else per - perf, "first": (h[:1] != ref[:1]), "empty": len(h) < 3,
                         "cap": a["hit_max_frames"], "vc": a["voice_cos"]})
        if not rows:
            continue
        d = [r["dper"] for r in rows if r["dper"] is not None]
        ci = boot({i: [x] for i, x in enumerate(d)}, lambda rr: sum(rr) / len(rr)) if s != FLOOR and d else [None, None]
        v = None
        if s != FLOOR and d:
            m = sum(d) / len(d)
            v = "PRESERVED" if ci[1] <= 0.03 else "DEGRADED" if ci[0] > 0 and m > 0.03 else "INCONCLUSIVE"
        out["content"][f"cal|{s}|control_vs_floor"] = {"n": len(rows), "per": mean([r["per"] for r in rows]), "dper_vs_floor": mean(d), "ci95": ci, "verdict": v,
                                                       "first_phone_error": mean([r["first"] for r in rows]), "empty": mean([r["empty"] for r in rows]),
                                                       "cap": mean([r["cap"] for r in rows]), "voice_cos": mean([r["vc"] for r in rows])}
        x = out["content"][f"cal|{s}|control_vs_floor"]
        lines.append(f"  {s:<20} n {x['n']:>4}  PER {x['per']}  vs floor {x['dper_vs_floor']} {ci} {v or ''}  first {x['first_phone_error']}  empty {x['empty']}  cap {x['cap']}  voice_cos {x['voice_cos']}")

    # ---- 2x2 (candidate; sub-sample pairs in usable languages)
    lines.append("\n## 2x2 binding test on the sub-sample (candidate kab+realign): d per (tag, voice); null tag = what the Kabyle rows had in realignment")
    conds = ["host", "nulltag_hostvoice", "hosttag_kabvoice", "nulltag_kabvoice"]
    sub = [p for p in pairs if p.get("sub2x2") and usable(p)[0]]
    per_pair = {}
    for cnd in conds:
        rows, _ = probe_rows(CAND, cnd, sub)
        for r in rows:
            per_pair.setdefault(r[3]["pair_id"], {})[cnd] = (r[1], r[2], r[0])
    full = {k: v for k, v in per_pair.items() if len(v) == 4}
    units = collections.defaultdict(list)
    for k, v in full.items():
        units[v["host"][2]].append(v)

    def d_of(c):
        return lambda rows: (sum(r[c][0] for r in rows) - sum(r[c][1] for r in rows)) / len(rows) if rows else None

    def eff(f):
        return lambda rows: f(rows)
    tag_eff = lambda rows: 0.5 * ((d_of("nulltag_hostvoice")(rows) - d_of("host")(rows)) + (d_of("nulltag_kabvoice")(rows) - d_of("hosttag_kabvoice")(rows))) if rows else None
    voice_eff = lambda rows: 0.5 * ((d_of("hosttag_kabvoice")(rows) - d_of("host")(rows)) + (d_of("nulltag_kabvoice")(rows) - d_of("nulltag_hostvoice")(rows))) if rows else None
    rows_all = [v for vs in units.values() for v in vs]
    x2 = {"n_pairs": len(rows_all), "n_units": len(units), "contrasts": it.get("sub2x2_contrasts")}
    if len(rows_all) >= MIN_PAIRS:
        for c in conds:
            x2[c] = {"d": round(d_of(c)(rows_all), 3), "ci95": boot(units, d_of(c))}
        for name, f in (("tag_effect_null_minus_host", tag_eff), ("voice_effect_kab_minus_host", voice_eff)):
            x2[name] = {"value": round(f(rows_all), 3), "ci95": boot(units, eff(f))}
        carriers = [n for n in ("tag_effect_null_minus_host", "voice_effect_kab_minus_host") if x2[n]["value"] >= 0.15 and x2[n]["ci95"][0] is not None and x2[n]["ci95"][0] > 0]
        x2["reading"] = ("binding carried by: " + ", ".join(carriers)) if carriers else "neither factor raises d by >= .15 with CI > 0"
    else:
        x2["reading"] = f"INCONCLUSIVE: {len(rows_all)} complete pairs < {MIN_PAIRS}"
    out["x2x2"] = x2
    for k, v in x2.items():
        lines.append(f"  {k}: {v}")

    # ---- cost and coverage
    out["gpu"] = {k: gj.get(k) for k in ("gpu_wall_s", "gen_s", "job_start", "job_end", "stopped", "not_generated", "n_records")}
    lines.append(f"\n## GPU: job wall {gj.get('gpu_wall_s')} s on the shared GPU (generation {gj.get('gen_s')} s); stopped: {gj.get('stopped')}; not generated: {gj.get('not_generated')}")
    lines.append(f"scored records: {sc.get('stats')}")
    lines.append("\n## Reading rule (pre-registered, unchanged): REUSED if d(candidate) >= half of the Kabyle in-language d (KR4 kab+realign, medial cell) and >= .15, "
                 "and the floor d < .15; BOUND if d(candidate) < .15; PARTIAL otherwise; INCONCLUSIVE without a usable host-language cell (real-speech FA <= .15, >= 20 tokens) "
                 f"or with < {MIN_PAIRS} scored pairs. Host content PRESERVED if the paired rest-of-sentence PER delta upper 95 % bound <= +.03 (calibrated pool decides).")
    Path(outp + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(outp + ".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("H1_SUMMARY_DONE")


if __name__ == "__main__":
    main()
