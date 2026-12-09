"""ADAPTATION GATE v2 (owner GO 2026-12-04; rule + pre-registration regression/adapt_gate_v2_RULE.md, hashed in
regression/gate_v2/V2_FROZEN_sha256.txt BEFORE any v2 run). v1 = regression/adapt_gate.py (sha dd3d752c), untouched.
THE ONLY RULE CHANGE vs v1: completeness `frames_rel_replay` (same replay rows, same paired ratio, same item-cluster
bootstrap, same thresholds: FAIL if |mean| > 0.10 and the interval excludes 0; PASS if the interval lies inside
[-0.10, +0.10]; else INCONCLUSIVE) is computed on the EFFECTIVE SPEECH DURATION of each output (speech end - speech
start, `stit.speech_bounds` estimates from --bounds, internal pauses included) instead of total frames. Pairs need the
base output to have speech found and >= 0.3 s of effective speech; a model output with no speech found counts -1.0.
Without --bounds, or when --detector-validation is not status VALID, the check is NOT_MEASURED (-> completeness
INCONCLUSIVE, never PASS). The v1 total-frames ratio is reported as `frames_rel_replay_total` (REPORTED, not deciding),
and an `efficiency` block reports the serving benefit of less trailing silence (not deciding). Everything else is v1.
Why: total frames mix content with appended trailing silence; base trails silence (v1 long_trail already calls it a
defect); trailing silence is not content. Truncation still lowers effective speech and is caught by last_phone_missing
and empty (unchanged).

v1 docstring follows (its frames line is superseded by the paragraph above).
Full adaptation gate for a backbone adaptation (rule fixed 2026-12-04 ~03:30 host time, BEFORE it was run on any data).

Operates on an evaluation run's existing outputs (no generation): gen/results.json, gen/per.json, gen/preservation.json
(generate_acquisition + score_recognition + preservation), the STIT audio observations of the same audio, the detached
probe-score files, and the evaluation manifest(s) (prompt texts / prompt classes). Reference = model "base" (immutable
Mixed23) unless --reference says otherwise. The FIRST model decides; the others are reported with the same rule.

Paired statistics: model - reference on identical (role, filename, seed); 95 % interval = cluster bootstrap over items
(both seeds of an item resampled together), 2000 resamples, seed 7. Generic limit rule for a "harm" delta d with interval
[lo, hi]:  FAIL if mean > F and lo > 0;  PASS if hi <= P;  else INCONCLUSIVE (P >= F; the gap is the non-inferiority margin).

DIMENSIONS (each reported separately, with numbers, n, CI and evaluator status)
1. content: regression/preserve_gate.py, unchanged, called as a subprocess on the same gen dir (pooled paired phone-error
   delta on eval_replay; per recogniser-valid language; voice cosine; cap). Its PASS / FAIL / INCONCLUSIVE is taken as is.
2. completeness / EOS (all paired rows unless stated):
   empty (no recognised phone)           F = P = 0.01
   cap hit                               F = P = 0.02
   long trailing silence (STIT trail_s_est > 0.6 s)   F = 0.05, P = 0.05
   last reference phone not reached (alignment; calibrated-language rows cs de en es fr it only)   F = 0.05, P = 0.15
   frames, replay rows only: relative change model/base - 1; FAIL if |mean| > 0.10 and the interval excludes 0;
     PASS if the interval lies inside [-0.10, +0.10]; else INCONCLUSIVE.
   Dimension: FAIL if any check FAILs; PASS if all PASS; else INCONCLUSIVE (missing STIT observations -> INCONCLUSIVE).
3. prompt leakage, clean-prompt rows only (prompt = another utterance of the speaker, or prompt = start of the recording
   and target = the rest; rows whose prompt is a window of the target are excluded and counted):
   (i) prefix echo (contract_audit/prompt_prefix_echo.py logic): the first K = 6 recognised output phones match the
       prompt's content (best window, normalised edit distance <= .34) better than the reference start (by >= .15);
       prompt content = phone_string of the prompt's own IPA (eval manifest row of the prompt file; for continuation
       rows the first `words_prompt` words of split.ipa_full);
   (ii) STIT stit.recognition.leak (3-grams of the output in the prompt and not in the request) > 0.2.
   Both detectors are UNCALIBRATED LOWER BOUNDS. Per detector, paired rate delta vs reference: FAIL if mean > 0.05 and
   lo > 0. Otherwise the dimension is "NOT_DETECTED (lower bound)" - never PASS - and the verdict carries the flag
   leakage_evaluator_uncalibrated. No clean rows -> NOT_MEASURED.
4. onset: first reference phone substituted / deleted, or output starting with inserted phones (alignment), paired;
   deciding rows = calibrated languages cs de en es fr it, F = 0.05, P = 0.15, at least 10 items, else INCONCLUSIVE;
   all other languages (adapted language included) are reported as exploratory and never decide.
5. contrast preservation, validated probe cells only (Tamil: ssl_probe_score status USABLE; Kabyle: kab_probe_score
   calibration "validated" for the (pair, position) cell); others listed as INCONCLUSIVE and not deciding:
   (a) twin confusion in each adapted language: rate of the UNMARKED member judged as the MARKED member, model - ref.
       Tamil cells "<model>|<t,d,l,n,r>|all" (rate_above_half; interval = two independent binomial proportions over
       tokens, which ignores within-item clustering); deciding if n >= 30 tokens in both models.
       Kabyle cells member == plain, novelty all: the pooled position "*" cell when it is validated, else every validated
       position cell; interval = difference of the two item-bootstrap intervals combined as independent
       (half-widths in quadrature); deciding if n_items >= 10 in both models.
       Per cell: F = 0.05, P = 0.10 (rise of the twin judged as marked). Dimension: FAIL if any deciding cell FAILs,
       PASS if every deciding cell PASSes and at least one decides, else INCONCLUSIVE.
   (b) previously acquired contrasts (--prior LANG:MODEL, the ORIGINAL acquisition checkpoint, present in the same
       evaluation): marked-member rate drop (prior - candidate) with F = 0.05, P = 0.10, and twin confusion rise vs the
       prior with the rule of (a). NOT_APPLICABLE when no --prior is given.
   (c) the 23 original languages: no validated contrast probe exists -> NOT_MEASURED (never invented).
VERDICT (deterministic): FAIL if any dimension is FAIL (leakage increase included). PASS only if 1, 2, 4 and 5(a) are
PASS, 3 is NOT_DETECTED (lower bound) and 5(b) is PASS or NOT_APPLICABLE; a PASS always carries the flags
leakage_evaluator_uncalibrated and contrast_original_languages_not_measured. Anything else -> INCONCLUSIVE.
Probe files may be awaited (--wait-s); absent at the deadline -> 5 is INCONCLUSIVE (not FAIL).

usage: adapt_gate.py --gen GEN_DIR --manifest EVAL.jsonl [--manifest ...] --adapted ta|kab|ta,kab
         [--probes-ta F] [--probes-kab F] [--stit DIR] [--prior ta:MODEL] [--reference base] [--wait-s 0]
         --out-json OUT.json --out-txt OUT.txt MODEL [MODEL ...]
"""
import argparse, collections, json, math, os, random, subprocess, sys, time
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path[:0] = [str(S / "fable-experiments"), str(Path.home() / "stit-integration/src")]
from upb_iface.ipa import phone_string  # noqa: E402
from upb_iface.data import assign_prompts, read_manifest  # noqa: E402
from stit.recognition import leak as stit_leak  # noqa: E402

CAL = {"cs", "de", "en", "es", "fr", "it"}
TA_PAIRS = {"t": "ʈ|t", "d": "ɖ|d", "l": "ɭ|l", "n": "ɳ|n", "r": "ɻ|r"}
TA_MARKED = {"ʈ": "ʈ|t", "ɖ": "ɖ|d", "ɭ": "ɭ|l", "ɳ": "ɳ|n", "ɻ": "ɻ|r"}
K = 6


def limit(mean, lo, hi, F, P):
    if mean is None:
        return "NOT_MEASURED"
    if mean > F and lo > 0:
        return "FAIL"
    if hi <= P:
        return "PASS"
    return "INCONCLUSIVE"


def combine(states):
    st = [s for s in states]
    if "FAIL" in st:
        return "FAIL"
    if st and all(s == "PASS" for s in st):
        return "PASS"
    return "INCONCLUSIVE"


def boot(by_item, reps=2000, seed=7):
    items = [i for i in by_item if by_item[i]]
    if not items:
        return None
    rng = random.Random(seed)
    f = lambda its: sum(sum(by_item[i]) for i in its) / max(1, sum(len(by_item[i]) for i in its))
    est = f(items)
    bs = sorted(f([items[rng.randrange(len(items))] for _ in items]) for _ in range(reps))
    return {"mean": round(est, 4), "lo": round(bs[int(0.025 * reps)], 4), "hi": round(bs[int(0.975 * reps) - 1], 4),
            "n_items": len(items), "n_pairs": sum(len(v) for v in by_item.values())}


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("M" if ref[i - 1] == hyp[j - 1] else "S", i - 1)); i -= 1; j -= 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", i - 1)); i -= 1
        else:
            ops.append(("I", i)); j -= 1
    return ops[::-1]


def ed(a, b):
    D = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, D[0] = D[0], i
        for j in range(1, len(b) + 1):
            cur = min(D[j] + 1, D[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev, D[j] = D[j], cur
    return D[-1]


def best(seg, seq):
    if not seq:
        return 9.0
    if len(seq) < len(seg):
        return ed(seg, seq) / len(seg)
    return min(ed(seg, seq[p:p + len(seg)]) for p in range(len(seq) - len(seg) + 1)) / len(seg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--adapted", required=True)
    ap.add_argument("--probes-ta"); ap.add_argument("--probes-kab")
    ap.add_argument("--stit")
    ap.add_argument("--bounds", help="v2: stit.speech_bounds JSONL per output (bounds.py)")
    ap.add_argument("--detector-validation", help="v2: validation JSON; the length check decides only if status VALID")
    ap.add_argument("--prior", action="append", default=[])
    ap.add_argument("--reference", default="base")
    ap.add_argument("--wait-s", type=float, default=0)
    ap.add_argument("--out-json", required=True); ap.add_argument("--out-txt", required=True)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    G, REF, adapted = a.gen, a.reference, [x for x in a.adapted.split(",") if x]
    res = json.load(open(G / "results.json")); per = json.load(open(G / "per.json"))
    limitations = []

    # ------------------------------------------------------------------ 1. content (preserve_gate.py as is)
    pg_out = Path(a.out_json).with_suffix(".preserve_gate.json")
    pg = subprocess.run([sys.executable, str(S / "regression/preserve_gate.py"), str(G), str(pg_out)] + a.models,
                        capture_output=True, text=True)
    pgr = json.load(open(pg_out)) if pg_out.exists() else {"models": {}}
    if pg.returncode != 0:
        limitations.append(f"preserve_gate.py rc={pg.returncode}: {pg.stderr[-300:]}")

    # ------------------------------------------------------------------ prompts and prompt classes
    rows = []
    for m in a.manifest:
        rows += read_manifest(Path(m), 0, [])
    seen, uniq = set(), []
    for r in rows:
        if r["filename"] not in seen:
            seen.add(r["filename"]); uniq.append(r)
    rows, _ = assign_prompts(uniq, uniq, 20261201)  # exactly as generate_acquisition.py
    by_name = {r["filename"]: r for r in rows}
    by_audio = {str(r["audio"]): r for r in uniq}

    def prompt_info(fn):
        r = by_name.get(fn)
        if r is None:
            return None, "unknown"
        if r.get("self_prompt"):
            sp = r.get("split")
            if not sp:
                return None, "overlapping"  # prompt is a window of the target itself
            words = sp["ipa_full"].split()
            return phone_string(" ".join(words[:int(sp["words_prompt"])])), "continuation"
        pr = by_audio.get(str(r["prompt_audio"]))
        if pr is None:
            return None, "unknown"
        return phone_string(pr["ipa"]), "independent_same_speaker"

    # ------------------------------------------------------------------ per-item metrics
    P = {(x["condition"].split("@")[0], x["condition"].split("@")[1], x["filename"], x["seed"]): x for x in per["items"]}
    obs = collections.defaultdict(dict)
    stit_ok = False
    if a.stit and (Path(a.stit) / "obs_audio.jsonl").exists():
        for l in open(Path(a.stit) / "obs_audio.jsonl"):
            o = json.loads(l)
            if o["status"] == "MEASURED" and o["measure"] in ("trail_s_est",):
                obs[(o["system"], o["item"])][o["measure"]] = o["value"]
        stit_ok = True
    else:
        limitations.append("no STIT audio observations: long-trailing-silence check NOT_MEASURED")
    # v2: speech-boundary estimates per output
    BND, det_ok, det_reason = {}, False, "no --detector-validation"
    if a.detector_validation and Path(a.detector_validation).exists():
        dv = json.load(open(a.detector_validation)); det_ok = dv.get("status") == "VALID"; det_reason = f"detector validation {dv.get('status')}"
    if a.bounds and Path(a.bounds).exists():
        for l in open(a.bounds):
            o = json.loads(l); BND[(o["system"], o["item"])] = o
    else:
        limitations.append("v2: no speech-boundary file: frames_rel_replay NOT_MEASURED")
    if not det_ok:
        limitations.append(f"v2: {det_reason}: frames_rel_replay NOT_MEASURED")
    pclass = collections.Counter()
    M = collections.defaultdict(dict)  # model -> key -> metrics
    lang_of = {}
    for x in res["records"]:
        h = P.get((x["model"], x["role"], x["filename"], x["seed"]))
        if h is None:
            continue
        ref, hyp = h["ref"], h["hyp"]; n = len(ref)
        m = {"empty": float(len(hyp) == 0), "cap": float(bool(x["hit_max_frames"])), "frames": float(x["frames"])}
        bd = BND.get((x["model"], f"{x['role']}/{x['filename']}#s{x['seed']}"))
        if bd is not None:
            m["speech_found"] = float(bool(bd["speech_found"])); m["eff_s"] = float(bd["effective_speech_s_est"] or 0.0)
            m["total_s"] = float(bd["total_s"]); m["trail_s"] = float(bd["trail_s_est"] or 0.0); m["lead_s"] = float(bd["lead_s_est"] or 0.0)
        tr = obs.get((x["model"], f"{x['role']}/{x['filename']}#s{x['seed']}"), {}).get("trail_s_est")
        if tr is not None:
            m["long_trail"] = float(tr > 0.6)
        if n >= 3:
            ops = align(ref, hyp)
            lead = 0
            for o, i in ops:
                if o == "I" and i == 0: lead += 1
                else: break
            first = next((o for o, i in ops if i == 0 and o != "I"), "D")
            m["onset_bad"] = float(first != "M" or lead > 0)
            last = [o for o, i in ops if i == n - 1 and o != "I"]
            m["last_phone_missing"] = float(not last or last[0] == "D")
        pp, cls = prompt_info(x["filename"])
        if x["model"] == REF:
            pclass[cls] += 1
        if pp is not None and cls in ("continuation", "independent_same_speaker"):
            if len(hyp) >= K:
                dp = best(hyp[:K], pp); dref = best(hyp[:K], ref[:K + 4])
                m["echo_start"] = float(dp <= 0.34 and dp + 0.15 <= dref)
            lk = stit_leak(hyp, x["ipa"], pp)
            m["stit_leak"] = lk; m["stit_leak_flag"] = float(lk > 0.2)
        key = (x["role"], x["filename"], x["seed"])
        M[x["model"]][key] = m
        lang_of[(x["role"], x["filename"])] = x["language"]

    def paired(model, metric, pred, ratio=False):
        d = collections.defaultdict(list)
        for k, v in M[model].items():
            b = M[REF].get(k)
            if b is None or metric not in v or metric not in b or not pred(k[0], lang_of[(k[0], k[1])]):
                continue
            if ratio:
                if b[metric] <= 0: continue
                d[(k[0], k[1])].append(v[metric] / b[metric] - 1.0)
            else:
                d[(k[0], k[1])].append(v[metric] - b[metric])
        return boot(d)

    def paired_eff(model, pred):
        """v2 length check: effective speech ratio model / base - 1; base needs speech >= 0.3 s; no model speech = -1."""
        d, dropped = collections.defaultdict(list), 0
        for k, v in M[model].items():
            b = M[REF].get(k)
            if b is None or not pred(k[0], lang_of[(k[0], k[1])]):
                continue
            if "eff_s" not in v or "eff_s" not in b or not b["speech_found"] or b["eff_s"] < 0.3:
                dropped += 1; continue
            d[(k[0], k[1])].append(-1.0 if not v["speech_found"] else v["eff_s"] / b["eff_s"] - 1.0)
        r = boot(d)
        return None if r is None else {**r, "pairs_dropped": dropped}

    def efficiency(model, pred):
        rows = [(v, M[REF][k]) for k, v in M[model].items() if k in M[REF] and "total_s" in v and "total_s" in M[REF][k]
                and pred(k[0], lang_of[(k[0], k[1])])]
        if not rows:
            return {"status": "NOT_MEASURED"}
        n = len(rows); bt = sum(b["total_s"] for _, b in rows) / n; mt = sum(v["total_s"] for v, _ in rows) / n
        btr = sum(b["trail_s"] for _, b in rows) / n; mtr = sum(v["trail_s"] for v, _ in rows) / n
        return {"status": "REPORTED", "n_pairs": n, "base_total_s": round(bt, 3), "model_total_s": round(mt, 3),
                "saved_s_per_utt": round(bt - mt, 3), "saved_frames_per_utt": round((bt - mt) * 12.5, 1),
                "saved_pct": round(100 * (bt - mt) / bt, 1) if bt else None, "base_trail_s": round(btr, 3),
                "model_trail_s": round(mtr, 3), "trail_saved_s_per_utt": round(btr - mtr, 3)}

    def level(model, metric, pred):
        v = [m[metric] for k, m in M[model].items() if metric in m and pred(k[0], lang_of[(k[0], k[1])])]
        return round(sum(v) / len(v), 4) if v else None

    allrows = lambda role, lang: True
    calrows = lambda role, lang: lang in CAL
    replay = lambda role, lang: role == "eval_replay" and lang not in adapted
    expl = lambda role, lang: lang not in CAL

    # ------------------------------------------------------------------ probes
    def wait_json(path, done_marker):
        if not path:
            return None, "not given"
        deadline = time.time() + a.wait_s
        while True:
            p = Path(path); lg = p.with_suffix(".log")
            ok = p.exists() and (not lg.exists() or done_marker in lg.read_text(errors="ignore")[-400:])
            if ok:
                try:
                    return json.load(open(p)), "ok"
                except Exception as e:  # being written
                    if time.time() > deadline: return None, f"unreadable: {e}"
            elif time.time() > deadline:
                return None, "absent at deadline"
            time.sleep(60)

    pta, sta = wait_json(a.probes_ta, "DONE") if "ta" in adapted or any(p.startswith("ta:") for p in a.prior) else (None, "not needed")
    pkb, skb = wait_json(a.probes_kab, "KAB_PROBE_SCORE_DONE") if "kab" in adapted or any(p.startswith("kab:") for p in a.prior) else (None, "not needed")

    def bin_diff(r1, n1, r0, n0):
        se = math.sqrt(max(r1 * (1 - r1), 1e-9) / n1 + max(r0 * (1 - r0), 1e-9) / n0)
        d = r1 - r0
        return round(d, 4), round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)

    def ta_cells(model, ref_model, members, sign=+1):
        """sign +1: harm = rise (twin judged marked); sign -1: harm = drop (marked member rate)."""
        out = []
        if pta is None:
            return out
        for sym, pair in members.items():
            st = pta["probes"].get(pair, {}).get("status")
            c1, c0 = pta["cells"].get(f"{model}|{sym}|all"), pta["cells"].get(f"{ref_model}|{sym}|all")
            row = {"lang": "ta", "pair": pair, "phone": sym, "probe_status": st, "model": model, "reference": ref_model}
            if not c1 or not c0:
                out.append({**row, "status": "NOT_MEASURED", "deciding": st == "USABLE"}); continue
            d, lo, hi = bin_diff(c1["rate_above_half"], c1["n"], c0["rate_above_half"], c0["n"])
            harm = (d, lo, hi) if sign > 0 else (-d, -hi, -lo)
            deciding = st == "USABLE" and c1["n"] >= 30 and c0["n"] >= 30
            row.update(rate=c1["rate_above_half"], rate_ref=c0["rate_above_half"], n=c1["n"], n_ref=c0["n"], delta=d, ci95=[lo, hi],
                       deciding=deciding, status=limit(*harm, 0.05, 0.10) if deciding else "INCONCLUSIVE")
            out.append(row)
        return out

    def kab_cells(model, ref_model, member, sign=+1):
        out = []
        if pkb is None:
            return out
        cells = pkb["cells"]
        pairs = sorted({c["pair"] for c in cells.values()})
        for pair in pairs:
            cand = [c for c in cells.values() if c["model"] == ref_model and c["pair"] == pair and c["member"] == member and c["novelty"] == "all"]
            pooled = [c for c in cand if c["position"] == "*"]
            use = pooled if pooled and pooled[0]["calibration"] == "validated" else [c for c in cand if c["position"] != "*" and c["calibration"] == "validated"]
            listed = use or cand
            for c0 in listed:
                c1 = cells.get(f"{model}|{pair}|{c0['phone']}|{c0['position']}|all")
                row = {"lang": "kab", "pair": pair, "phone": c0["phone"], "position": c0["position"], "calibration": c0["calibration"],
                       "model": model, "reference": ref_model}
                if c1 is None or c0.get("rate_judged_marked") is None or c1.get("rate_judged_marked") is None:
                    out.append({**row, "status": "INCONCLUSIVE" if c0 not in use else "NOT_MEASURED", "deciding": c0 in use}); continue
                r1, r0 = c1["rate_judged_marked"], c0["rate_judged_marked"]
                h1 = (c1["ci95"][1] - c1["ci95"][0]) / 2; h0 = (c0["ci95"][1] - c0["ci95"][0]) / 2
                d = r1 - r0; w = math.sqrt(h1 ** 2 + h0 ** 2)
                lo, hi = round(d - w, 4), round(d + w, 4)
                harm = (d, lo, hi) if sign > 0 else (-d, -hi, -lo)
                deciding = c0 in use and c1["n_items"] >= 10 and c0["n_items"] >= 10
                row.update(rate=r1, rate_ref=r0, n_items=c1["n_items"], n_items_ref=c0["n_items"], delta=round(d, 4), ci95=[lo, hi],
                           deciding=deciding, status=limit(*harm, 0.05, 0.10) if deciding else "INCONCLUSIVE")
                out.append(row)
        return out

    def contrast_status(cells, needed_ok):
        dec = [c for c in cells if c.get("deciding")]
        if not needed_ok:
            return "INCONCLUSIVE"
        if any(c["status"] == "FAIL" for c in dec):
            return "FAIL"
        if dec and all(c["status"] == "PASS" for c in dec):
            return "PASS"
        return "INCONCLUSIVE"

    report = {}
    for model in a.models:
        if model not in M or REF not in M:
            report[model] = {"status": "INCONCLUSIVE", "reason": f"model {model} or reference {REF} absent from the evaluation"}
            continue
        r = {}
        # 1
        c = pgr.get("models", {}).get(model, {})
        r["1_content"] = {"status": c.get("status", "NOT_MEASURED"), "evaluator": "recogniser PER (preserve_gate.py); valid languages decide",
                          "pooled_paired_delta": c.get("pooled_paired_delta"), "ci95": c.get("ci95"), "n": c.get("n"),
                          "voice_cos_delta": c.get("voice_cos_delta"), "cap_delta": c.get("cap_delta"),
                          "valid_languages_over_0.10": c.get("valid_languages_over_0.10")}
        if r["1_content"]["status"] == "NOT_MEASURED":
            r["1_content"]["status"] = "INCONCLUSIVE"
        # 2
        checks = {}
        for name, metric, pred, F, Pp in (("empty", "empty", allrows, 0.01, 0.01), ("cap", "cap", allrows, 0.02, 0.02),
                                         ("long_trail_gt_0.6s", "long_trail", allrows, 0.05, 0.05),
                                         ("last_phone_missing_calibrated", "last_phone_missing", calrows, 0.05, 0.15)):
            b = paired(model, metric, pred)
            if b is None:
                checks[name] = {"status": "NOT_MEASURED"}; continue
            st = limit(b["mean"], b["lo"], b["hi"], F, Pp)
            if name == "last_phone_missing_calibrated" and b["n_items"] < 10:
                st = "INCONCLUSIVE"
            checks[name] = {**b, "base_level": level(REF, metric, pred), "F": F, "P": Pp, "status": st}
        fr = paired_eff(model, replay) if (BND and det_ok) else None
        if fr is None:
            checks["frames_rel_replay"] = {"status": "NOT_MEASURED", "measure": "effective speech (v2)"}
        else:
            st = "FAIL" if abs(fr["mean"]) > 0.10 and (fr["lo"] > 0 or fr["hi"] < 0) else ("PASS" if -0.10 <= fr["lo"] and fr["hi"] <= 0.10 else "INCONCLUSIVE")
            checks["frames_rel_replay"] = {**fr, "status": st, "measure": "effective speech (v2)"}
        ft = paired(model, "frames", replay, ratio=True)
        checks["frames_rel_replay_total"] = {**(ft or {}), "status": "REPORTED", "measure": "total frames (v1 quantity, not deciding)"}
        checks["last_phone_missing_exploratory"] = {**(paired(model, "last_phone_missing", expl) or {}), "status": "EXPLORATORY"}
        r["efficiency"] = {"all": efficiency(model, allrows), "replay": efficiency(model, replay)}
        r["2_completeness"] = {"status": combine([v["status"] for k, v in checks.items() if not k.endswith("exploratory") and v["status"] != "REPORTED"]),
                               "evaluator": "per.json transcripts + alignment; STIT observe-audio trail_s_est (energy estimate)", "checks": checks}
        # 3
        det = {}
        for name in ("echo_start", "stit_leak_flag"):
            b = paired(model, name, allrows)
            det[name] = {**(b or {}), "base_level": level(REF, name, allrows), "model_level": level(model, name, allrows),
                         "status": ("FAIL" if b and b["mean"] > 0.05 and b["lo"] > 0 else ("NOT_DETECTED (lower bound)" if b else "NOT_MEASURED"))}
        det["stit_leak_mean"] = {**(paired(model, "stit_leak", allrows) or {}), "status": "REPORTED"}
        sts = [det["echo_start"]["status"], det["stit_leak_flag"]["status"]]
        st3 = "FAIL" if "FAIL" in sts else ("NOT_MEASURED" if all(s == "NOT_MEASURED" for s in sts) else "NOT_DETECTED (lower bound)")
        r["3_leakage"] = {"status": st3, "evaluator": "UNCALIBRATED lower bounds (prefix echo; STIT leak)",
                          "rows_by_prompt_class": dict(pclass), "detectors": det}
        # 4
        b = paired(model, "onset_bad", calrows)
        st4 = "INCONCLUSIVE" if b is None or b["n_items"] < 10 else limit(b["mean"], b["lo"], b["hi"], 0.05, 0.15)
        explo = {}
        for lg in sorted({l for (_, _), l in lang_of.items() if l not in CAL}):
            e = paired(model, "onset_bad", lambda role, lang, lg=lg: lang == lg)
            if e: explo[lg] = e
        r["4_onset"] = {"status": st4, **(b or {}), "base_level": level(REF, "onset_bad", calrows), "F": 0.05, "P": 0.15,
                        "evaluator": "recogniser alignment; calibrated languages decide", "exploratory_by_language": explo}
        # 5
        c5a = []
        ok_a = True
        for lg in adapted:
            if lg == "ta":
                c5a += ta_cells(model, REF, TA_PAIRS); ok_a &= pta is not None
            elif lg == "kab":
                c5a += kab_cells(model, REF, "plain"); ok_a &= pkb is not None
            else:
                ok_a = False; limitations.append(f"no validated probe for adapted language {lg}")
        c5b, prior_used = [], []
        for spec in a.prior:
            lg, pm = spec.split(":", 1); prior_used.append(spec)
            if lg == "ta":
                c5b += ta_cells(model, pm, TA_MARKED, sign=-1) + ta_cells(model, pm, TA_PAIRS)
            elif lg == "kab":
                c5b += kab_cells(model, pm, "marked", sign=-1) + kab_cells(model, pm, "plain")
        st5b = "NOT_APPLICABLE" if not a.prior else contrast_status(c5b, all((pta if s.startswith("ta:") else pkb) is not None for s in a.prior))
        r["5_contrast"] = {"a_twin_confusion": {"status": contrast_status(c5a, ok_a), "probe_files": {"ta": [a.probes_ta, sta], "kab": [a.probes_kab, skb]}, "cells": c5a},
                           "b_prior_acquisitions": {"status": st5b, "prior": prior_used, "cells": c5b},
                           "c_original_languages": {"status": "NOT_MEASURED", "reason": "no validated contrast probe for the 23 original languages"}}
        # verdict
        dims = [r["1_content"]["status"], r["2_completeness"]["status"], r["4_onset"]["status"], r["5_contrast"]["a_twin_confusion"]["status"],
                st5b if st5b != "NOT_APPLICABLE" else "PASS"]
        flags = []
        if st3 == "FAIL" or "FAIL" in dims:
            verdict = "FAIL"
        elif all(d == "PASS" for d in dims) and st3 == "NOT_DETECTED (lower bound)":
            verdict = "PASS"; flags = ["leakage_evaluator_uncalibrated", "contrast_original_languages_not_measured"]
        else:
            verdict = "INCONCLUSIVE"
        r["status"] = verdict; r["flags"] = flags
        r["blocking"] = [k for k, s in (("1_content", dims[0]), ("2_completeness", dims[1]), ("3_leakage", st3), ("4_onset", dims[2]),
                                        ("5a_twin", dims[3]), ("5b_prior", dims[4])) if s not in ("PASS", "NOT_DETECTED (lower bound)")]
        report[model] = r
    limitations += ["leakage detectors uncalibrated: 'NOT_DETECTED' is a lower bound, not evidence of absence",
                    "no listening; recogniser and probes only",
                    "onset / last-phone decide on calibrated languages only (few items per run)",
                    "Tamil probe interval treats tokens as independent (anti-conservative); Kabyle interval combines two "
                    "unpaired item-bootstrap intervals (conservative)",
                    "contrast preservation of the 23 original languages NOT_MEASURED (no validated probe)",
                    "trailing silence is an energy-based estimate (STIT trail_s_est)"]
    out = {"schema": "upb-adapt-gate/2", "status": report[a.models[0]]["status"], "decides": a.models[0],
           "flags": report[a.models[0]].get("flags", []), "source": str(G), "reference": REF, "adapted": adapted,
           "manifests": a.manifest, "models": report, "limitations": sorted(set(limitations)), "rule": __doc__}
    json.dump(out, open(a.out_json, "w"), indent=1, ensure_ascii=False)
    L = [f"ADAPT GATE v2 {G}  reference={REF}  adapted={','.join(adapted)}  decides={a.models[0]}", ""]
    f = lambda b: (f"{b['mean']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}] n_items={b['n_items']}" if b and "mean" in b else "-")
    for model, r in report.items():
        if "1_content" not in r:
            L.append(f"{model}: {r['status']} ({r.get('reason')})"); continue
        L.append(f"== {model}: {r['status']} flags={r['flags']} blocking={r['blocking']}")
        c = r["1_content"]
        L.append(f"  1 content      {c['status']:<26} pooled {c['pooled_paired_delta']} ci {c['ci95']} n {c['n']} voice {c['voice_cos_delta']} cap {c['cap_delta']} over.10 {list((c['valid_languages_over_0.10'] or {}).keys())}")
        L.append(f"  2 completeness {r['2_completeness']['status']}")
        for k, v in r["2_completeness"]["checks"].items():
            L.append(f"      {k:<34} {v['status']:<13} {f(v)}  base {v.get('base_level')}")
        for part, e in r["efficiency"].items():
            L.append(f"      efficiency[{part}] (not deciding) " + " ".join(f"{k}={v}" for k, v in e.items()))
        L.append(f"  3 leakage      {r['3_leakage']['status']}   prompt classes {r['3_leakage']['rows_by_prompt_class']}")
        for k, v in r["3_leakage"]["detectors"].items():
            L.append(f"      {k:<34} {v['status']:<26} {f(v)}  base {v.get('base_level')} model {v.get('model_level')}")
        o = r["4_onset"]
        L.append(f"  4 onset        {o['status']:<13} {f(o if 'mean' in o else None)} base {o['base_level']}  (calibrated rows)")
        L.append("      exploratory: " + " ".join(f"{k}:{v['mean']:+.2f}" for k, v in o["exploratory_by_language"].items()))
        for part in ("a_twin_confusion", "b_prior_acquisitions"):
            p = r["5_contrast"][part]
            L.append(f"  5{part[0]} {part:<22} {p['status']}")
            for cc in p["cells"]:
                L.append(f"      {cc['lang']} {cc['pair']:<6} {cc['phone']:<3} {cc.get('position', 'all'):<7} vs {cc['reference']:<9} "
                         f"{cc.get('rate_ref', '-')} -> {cc.get('rate', '-')}  d {cc.get('delta', '-')} ci {cc.get('ci95', '-')} "
                         f"n {cc.get('n', cc.get('n_items', '-'))} {'DECIDES' if cc.get('deciding') else 'not deciding'} {cc['status']}")
        L.append(f"  5c original languages NOT_MEASURED")
    L.append(""); L.append(f"GATE {out['status']} flags={out['flags']}")
    L.append("limitations: " + "; ".join(out["limitations"]))
    Path(a.out_txt).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
