"""V-NAT natural prompt selection (CPU, before any generation). Pre-registered: regression/reuse_u2/PREREG_VNAT.md.

Two steps:
  vnat_prompts.py candidates OUTDIR   -> OUTDIR/cand_kab/results.json, OUTDIR/cand_ar/results.json (scorer inputs:
                                         candidate prompt recordings as "references"), then run kab_probe_score.py
                                         --tokens-out on each (the job script / operator does it)
  vnat_prompts.py select OUTDIR       -> OUTDIR/map.json (per text: prompt path per condition), OUTDIR/selection.{json,txt}

Kabyle prompt classes, by labels + flags + spelling (CV17-kab test rows of speakers never fed to K1 or KR2):
  Q  = >= 1 unflagged q, no emphatic (no ˤ in labels, none of ḍṣṭẓṛ in spelling)
  E  = >= 1 emphatic segment, no q (labels and spelling)
  0  = neither q nor emphatic
Arabic (CV17-ar held-out test speakers, ar_heldout_all): Q = >= 1 unflagged q and ق in the text; 0 = no ق and no q.
Acoustic presence check on the conditioning window (first 5.0 s): a Q prompt needs >= 1 q token located inside the
window and judged marked by the Kabyle q|k probe; an E prompt >= 1 emphatic token in the window judged marked by its
validated probe (zˤ|z, sˤ|s, ðˤ|ð). Absence (0 classes) rests on labels + spelling only (stated limit).
Matching per speaker (window measures, stit.prompt_quality + a voicing estimate): the triple (Q, E, 0) for Kabyle and the
pair (Q, 0) for Arabic that minimises the summed standardised distance of window length, active speech, RMS level and
voiced proportion; a speaker whose best set exceeds the caps (|d window| > 1.5 s, |d RMS| > 6 dB, |d active| > 1.5 s,
|d voiced| > .2) is dropped and listed.
Assignment: every sentence unit (host row) of the usable H1KV-x sub2x2 pairs gets one Kabyle and one Arabic speaker
(hash order, cycling), so the edited and control texts of a pair, and the q and zˤ pairs of one row, share prompts.
"""
import collections
import os
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

HOME = Path.home()
S = HOME / "fable-upb-staging"
sys.path.insert(0, str(HOME / "stit-integration/src"))
sys.path.insert(0, str(S / "regression/kab_acq"))
from stit.ctc_tail import expected_phones  # noqa: E402

KAB_MAN = [S / "run/kab1b/kab_eval.jsonl", S / "run/kab1b/kab_train.jsonl"]
AR_MAN = HOME / "disk/ft-audio/ar_donor_20261204/manifests/ar_heldout_all.jsonl"
ITEMS = S / "regression/reuse_h1kv/items_x.json"
REALCAL = S / "regression/reuse_h1/realcal.json"
WIN = 5.0
EMPH_SP = set("ḍṣṭẓṛḌṢṬẒṚ")
E_PROBES = {"zˤ": "zˤ|z", "sˤ": "sˤ|s", "ðˤ": "ðˤ|ð"}   # validated emphatic probes (tˤ|t unusable, rˤ none)
OK_FLAGS = {"", "q_voicing"}
PER_CLASS = {"kab": int(os.environ.get("VNAT_PER_CLASS_KAB", "3")), "ar": int(os.environ.get("VNAT_PER_CLASS_AR", "3"))}
CAPS = {"window_s": 1.5, "rms_dbfs": 6.0, "active_rel_s_est": 1.5, "voiced_prop_est": .2}
if os.environ.get("VNAT_CAPS"):  # diagnostic override (JSON); the registered caps are the line above
    CAPS = json.loads(os.environ["VNAT_CAPS"])
H = lambda s: hashlib.sha256(s.encode()).hexdigest()


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def phones_flags(r):
    out = []
    for wi, w in enumerate(r["ipa"].split()):
        ph = expected_phones(w)
        fl = r["ipa_flags"][wi] if wi < len(r.get("ipa_flags", [])) and len(r["ipa_flags"][wi]) == len(ph) else [None] * len(ph)
        out += list(zip(ph, fl))
    return out


def kab_class(r):
    pf = phones_flags(r)
    sp = r.get("spelling", "") or ""
    q_any = any(p.replace("ː", "") == "q" for p, _ in pf) or "q" in sp.lower()
    q_ok = any(p.replace("ː", "") == "q" and f in OK_FLAGS for p, f in pf)
    e_any = any("ˤ" in p for p, _ in pf) or any(c in EMPH_SP for c in sp)
    if q_ok and not e_any:
        return "Q"
    if e_any and not q_any:
        return "E"
    if not q_any and not e_any:
        return "0"
    return None


def ar_class(r):
    pf = phones_flags(r)
    q_ok = any(p.replace("ː", "") == "q" and f == "" for p, f in pf)
    q_any = any(p.replace("ː", "") == "q" for p, _ in pf) or "ق" in r.get("text", "")
    if q_ok and "ق" in r.get("text", ""):
        return "Q"
    if not q_any:
        return "0"
    return None


def units_and_pairs():
    it = json.load(open(ITEMS, encoding="utf-8"))
    rc = json.load(open(REALCAL, encoding="utf-8"))["cells"]
    ok = lambda p: p["contrast"] != "ħ|h" and bool((rc.get(f"{p['language']}|{p['contrast']}|medial") or {}).get("usable"))
    sub = [p for p in it["pairs"] if p.get("sub2x2") and ok(p)]
    unit_texts = collections.defaultdict(set)
    for p in sub:
        unit_texts[p["unit"]].update((p["edited"], p["control"]))
    return sub, unit_texts


def candidates(out):
    out = Path(out)
    plan = json.load(open(S / "run/kab1b/plan.json"))
    fed = {i["filename"] for k, v in plan["roles"].items() if k.startswith("train") for i in v}
    man = {}
    for m in KAB_MAN:
        for r in rows(m):
            man[r["filename"]] = r
    fed_spk = {man[f]["speaker"] for f in fed if f in man}
    rl_spk = set()
    for f in (S / "data/kab_realign").glob("*.jsonl"):
        for r in rows(f):
            rl_spk.add(r.get("speaker"))
    kab = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in man.values():
        if r["speaker"] in fed_spk or r["speaker"] in rl_spk or not (2.0 <= r.get("duration", 0) <= 9.0):
            continue
        c = kab_class(r)
        if c:
            kab[r["speaker"]][c].append(r)
    ar = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows(AR_MAN):
        if r.get("source") != "cv17-test" or not (2.0 <= r.get("duration", 0) <= 9.0):
            continue
        c = ar_class(r)
        if c:
            ar[r["speaker"]][c].append(r)
    stats = {"kab_speakers_disjoint": len(kab), "kab_fed_speakers": len(fed_spk), "kab_realign_speakers": len(rl_spk),
             "ar_speakers": len(ar)}
    for name, pool, need, lang in (("kab", kab, ("Q", "E", "0"), "kab"), ("ar", ar, ("Q", "0"), "ar")):
        refs = []
        n_ok = 0
        for spk, cl in sorted(pool.items(), key=lambda kv: H(kv[0])):
            if not all(cl[c] for c in need):
                continue
            n_ok += 1
            for c in need:
                for r in sorted(cl[c], key=lambda r: H(r["filename"]))[:PER_CLASS[name]]:
                    refs.append({"filename": r["filename"], "language": lang, "ipa": r["ipa"], "audio": r["audio"],
                                 "speaker": spk, "class": c, "duration": r.get("duration")})
        stats[f"{name}_speakers_all_classes"] = n_ok
        stats[f"{name}_candidate_files"] = len(refs)
        (out / f"cand_{name}").mkdir(parents=True, exist_ok=False)
        json.dump({"status": "COMPLETE", "schema": "vnat-candidates/1", "references": refs, "records": []},
                  open(out / f"cand_{name}/results.json", "w"), ensure_ascii=False)
    json.dump(stats, open(out / "candidates_stats.json", "w"), indent=1)
    print(json.dumps(stats))
    print("VNAT_CANDIDATES_DONE")


def voiced_prop(x, sr):
    """Voicing ESTIMATE: share of 40 ms frames (20 ms hop) in the window with a normalised autocorrelation peak > .45 at
    lags 2.5-14 ms (70-400 Hz) and energy within 35 dB of the loudest frame."""
    n, hop = int(.04 * sr), int(.02 * sr)
    if len(x) < n:
        return 0.0
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    act = e > e.max() - 35
    lo, hi = int(.0025 * sr), int(.014 * sr)
    v = 0
    for f, a in zip(fr, act):
        if not a:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        if (ac[lo:hi] / ac[0]).max() > .45:
            v += 1
    return v / len(fr)


def window_measures(path):
    import soundfile as sf
    from stit.prompt_quality import measure
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    m = measure(x, sr, {"window_s": WIN})
    w = x[: int(WIN * sr)]
    m["voiced_prop_est"] = voiced_prop(w.astype(np.float64), sr)
    return m


def select(out):
    out = Path(out)
    dest = Path(os.environ.get("VNAT_SELECT_OUT", out))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "map.json").exists():
        sys.exit("map.json exists: refusing to overwrite")
    verified = {}
    for name, probe_of in (("kab", None), ("ar", None)):
        cand = json.load(open(out / f"cand_{name}/results.json", encoding="utf-8"))["references"]
        toks = collections.defaultdict(list)
        files = {}
        for line in open(out / f"cand_{name}/tokens.jsonl", encoding="utf-8"):
            t = json.loads(line)
            if t["rec"] == "file":
                files[t["filename"]] = t
            elif t["rec"] == "token":
                toks[t["filename"]].append(t)
        for c in cand:
            ts = [t for t in toks.get(c["filename"], []) if t.get("status") == "ok" and t["centre_s"] < WIN - .1]
            q_in = [t for t in ts if t["sym"] == "q" and t["scores"].get("q|k", -1) > 0]
            e_in = [t for t in ts if t["sym"] in E_PROBES and t["scores"].get(E_PROBES[t["sym"]], -1) > 0]
            q_lab_in = [t for t in toks.get(c["filename"], []) if t["sym"] == "q" and t.get("centre_s", 99) < WIN - .1]
            c["n_q_judged_in_window"], c["n_emph_judged_in_window"] = len(q_in), len(e_in)
            c["n_q_label_located_in_window"] = len(q_lab_in)
            c["n_zh_judged_in_window"] = sum(t["sym"] == "zˤ" for t in e_in)
            c["file_status"] = (files.get(c["filename"]) or {}).get("status")
            c["presence_ok"] = {"Q": len(q_in) >= 1, "E": len(e_in) >= 1, "0": True}[c["class"]]
            if c["presence_ok"]:
                c["window"] = window_measures(c["audio"])
        verified[name] = cand
    keys = ("window_s", "active_rel_s_est", "rms_dbfs", "voiced_prop_est")
    chosen, dropped, binding = {}, {}, {}
    for name, need in (("kab", ("Q", "E", "0")), ("ar", ("Q", "0"))):
        ok = [c for c in verified[name] if c["presence_ok"] and c.get("window")]
        sd = {k: float(np.std([c["window"][k] for c in ok]) or 1.0) for k in keys}
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for c in ok:
            by[c["speaker"]][c["class"]].append(c)
        chosen[name], dropped[name] = {}, collections.Counter()
        worst_all = []
        for spk, cl in sorted(by.items(), key=lambda kv: H(kv[0])):
            if not all(cl[x] for x in need):
                dropped[name]["class_missing_after_presence_check"] += 1
                continue
            best = None
            combos = [[a] for a in cl[need[0]]]
            for x in need[1:]:
                combos = [cb + [b] for cb in combos for b in cl[x]]
            for cb in combos:
                dist = sum(abs(a["window"][k] - b["window"][k]) / sd[k] for k in keys for i, a in enumerate(cb) for b in cb[i + 1:])
                worst = {k: max(abs(a["window"][k] - b["window"][k]) for i, a in enumerate(cb) for b in cb[i + 1:]) for k in keys}
                if best is None or dist < best[0]:
                    best = (dist, cb, worst)
            worst_all.append(best[2])
            if any(best[2][k] > CAPS[k] for k in keys):
                dropped[name]["over_matching_caps"] += 1
                continue
            chosen[name][spk] = {c["class"]: c for c in best[1]}
        binding[name] = {k: sum(w[k] > CAPS[k] for w in worst_all) for k in keys}
    sub, unit_texts = units_and_pairs()
    units = sorted(unit_texts, key=H)
    kspk, aspk = sorted(chosen["kab"], key=H), sorted(chosen["ar"], key=H)
    cond_of = {"vn_kQ": ("kab", "Q"), "vn_kE": ("kab", "E"), "vn_k0": ("kab", "0"), "vn_aQ": ("ar", "Q"), "vn_a0": ("ar", "0")}
    texts, unit_spk = {}, {}
    for i, u in enumerate(units):
        ks, as_ = kspk[i % len(kspk)], aspk[i % len(aspk)]
        unit_spk[u] = {"kab": ks, "ar": as_}
        for tid in unit_texts[u]:
            texts[tid] = {cond: chosen[lang][ks if lang == "kab" else as_][cl]["audio"] for cond, (lang, cl) in cond_of.items()}
    # balance table over the chosen prompts
    bal = {}
    for name, need in (("kab", ("Q", "E", "0")), ("ar", ("Q", "0"))):
        bal[name] = {cl: {k: round(float(np.mean([v[cl]["window"][k] for v in chosen[name].values()])), 3) for k in keys}
                     for cl in need}
        bal[name]["n_speakers"] = len(chosen[name])
        for cl in need:
            bal[name][cl]["mean_q_judged_in_window"] = round(float(np.mean([v[cl]["n_q_judged_in_window"] for v in chosen[name].values()])), 2)
            bal[name][cl]["mean_emph_judged_in_window"] = round(float(np.mean([v[cl]["n_emph_judged_in_window"] for v in chosen[name].values()])), 2)
            bal[name][cl]["share_with_zh_judged"] = round(float(np.mean([v[cl]["n_zh_judged_in_window"] > 0 for v in chosen[name].values()])), 3)
    presence = {n: dict(collections.Counter((c["class"], c["presence_ok"]) for c in verified[n]).items()) for n in verified}
    sel = {"schema": "vnat-selection/1", "window_s": WIN, "caps": CAPS, "n_units": len(units), "n_pairs": len(sub),
           "pairs_by_contrast": dict(collections.Counter(p["contrast"] for p in sub)),
           "kab_speakers_used": len({v["kab"] for v in unit_spk.values()}), "ar_speakers_used": len({v["ar"] for v in unit_spk.values()}),
           "dropped": {k: dict(v) for k, v in dropped.items()}, "speakers_over_each_cap": binding, "presence_check": {n: {f"{a}|{b}": c for (a, b), c in d.items()} for n, d in presence.items()},
           "balance": bal, "unit_speakers": unit_spk,
           "chosen": {n: {s: {cl: {k: c[k] for k in ("filename", "audio", "ipa", "window", "n_q_judged_in_window", "n_emph_judged_in_window", "n_zh_judged_in_window")}
                              for cl, c in v.items()} for s, v in chosen[n].items()} for n in chosen}}
    json.dump({"schema": "vnat-map/1", "texts": texts, "unit_speakers": unit_spk}, open(dest / "map.json", "w"), ensure_ascii=False, indent=1)
    json.dump(sel, open(dest / "selection.json", "w"), ensure_ascii=False, indent=1)
    L = [f"# V-NAT prompt selection: {len(units)} units, {len(sub)} pairs {sel['pairs_by_contrast']}; Kabyle speakers used "
         f"{sel['kab_speakers_used']} (of {len(chosen['kab'])} matched), Arabic {sel['ar_speakers_used']} (of {len(chosen['ar'])})",
         f"presence check (class|ok: files): {sel['presence_check']}", f"dropped speakers: {sel['dropped']}; speakers over each cap: {binding}", "balance (means over chosen prompts):"]
    for n in bal:
        for cl, v in bal[n].items():
            L.append(f"  {n} {cl}: {v}")
    open(dest / "selection.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("VNAT_SELECT_DONE")


if __name__ == "__main__":
    {"candidates": candidates, "select": select}[sys.argv[1]](sys.argv[2])
