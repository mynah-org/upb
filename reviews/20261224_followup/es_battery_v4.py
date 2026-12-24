"""ES completeness battery v4 (worker CPU via cpu.sh) — independent scope.

New pre-registered contract (V4_BATTERY_DESIGN.md, 2026-12-24): per-language
(ES only here), per-tier non-pooled gates, length-stratified tau (P0 prefix-
drift diagnosis: ranking stable, absolute calibration drifts), Mimi-roundtrip
positive leg, excised-duration logging, DROP_LAST1 stratified by excised
duration. PT v1-v3/D2B LOCK_FAILED records untouched; PT gates unchanged.

Legs: COMPLETE_REAL + COMPLETE_MIMI_RT (positives), TRUNC_ONLY_30,
DROP_LAST1/2 (excised_ms logged; salient tiers gated), WRONG_FINAL,
INTERNAL_OMIT, APPEND_BABBLE, REPEAT_TAIL (defects), LAST1/LAST2 controls,
PAUSE_INSERT + RATE_SLOW (completeness-positive controls), ZERO_AUDIO
(must abstain or score below tau).

Lock (per length bin, bins frozen from ES pool tertiles): tau feasible iff
pooled-positive recall >= 0.90 (>= 0.85 in the long bin) AND every gated tier
passes (TRUNC FC<=0.05; DROP_LAST>=160ms FC<=0.10; WRONG_FINAL<=0.10;
INTERNAL_OMIT<=0.10; APPEND+REPEAT false-clean<=0.10; ZERO false-complete=0;
PAUSE/RATE/LAST2 complete-rate>=0.85). LOCKED iff every bin feasible with
n_pos>=20 attempted. DROP_LAST1 salient>=80ms FC reported against a 0.25
diagnostic target (not lock-blocking, per design note).

---

D2 Part A completeness-calibration battery (worker CPU via cpu.sh).

Purpose: calibrate the lv60 completeness measurer BEFORE it is used on
generated (EOSDUMP-S71) audio. The measurer is the STIT ctc_tail
prefix-end POSTERIOR (verify -> p_complete = end_posterior(prefix)[L]),
never bare Viterbi end-state reachability (rejected by Neon #4 as
unsatisfiable under the phone-index path convention, ledger S69-04).

Battery (built per REAL pool row, blind to EOSDUMP rows):
- COMPLETE_REAL : full pool audio vs full IPA          (positive)
- TRUNC_ONLY_30 : audio cut at 70% of speech end vs full IPA (defect)
- DROP_LAST1    : audio cut before the final phone vs full IPA (defect)
- DROP_LAST2    : audio cut before the final 2 phones vs full IPA (defect)
- WRONG_FINAL   : full audio vs IPA with final phone substituted (defect)
- LAST1         : full audio vs IPA minus last phone    (control)
- LAST2         : full audio vs IPA minus last 2 phones (control)

DROP_LASTk (added 2026-12-23 night per Neon consultation): the realistic
premature-EOS failure is stopping 1-2 phones early, which reference-
shortened LASTk cannot express under verify (k <= L' space). DROP cuts
the AUDIO at the forced-align boundary before the last k phones and
keeps the full reference; cuts are 20 ms-faded and silence-padded so
the verifier cannot shortcut on abrupt waveform edges. TRUNC_ONLY_30
gets the same fade+pad treatment.

Controls are NOT defects: verify's hypothesis space is k <= L, so a
reference shortened by construction is complete for that reference;
counting it as a defect would make the lock unsatisfiable by
construction. LAST1/LAST2 are reported separately (a low rate flags
fit/abstention problems). --last-as-defect pools them into the defect
set instead, for coordinator audit; the pooled false-complete under
that reading is always reported too.

Lock rule (selected on battery classes ONLY, never on EOSDUMP-S71):
predict complete iff p_complete >= tau (abstain = not complete).
tau maximises Youden J = recall - false_complete among candidates
satisfying complete-recall >= 0.90 AND false-complete <= 0.10
(recall over COMPLETE_REAL attempted; false-complete over pooled
defect attempted). No feasible tau -> LOCK_FAILED with best rates.
Minimum attempted n: 20 positives and 20 pooled defects, else
LOCK_FAILED (insufficient_n).

usage: cpu.sh d2_calib_battery.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC \
           OUT_JSON [--threads 3] [--max-items N] [--languages a,b] \
           [--expect-pool-sha256 HEX] [--last-as-defect]
"""
import hashlib
import json
import os
import statistics
import sys
from collections import Counter

BATTERY_VERSION = 4
# v2 (2026-12-23 night, after v1 LOCK_FAILED): the ONLY unmapped PT phone
# in the pool is U+028A U+0303 (nasalised small capital U, 273 occurrences,
# all 138 v1 row abstentions). lv60 vocab has the oral counterpart
# U+028A (id 29). Declared equiv rule: nasalised -> oral token for
# completeness scoring (phone identity for tail purposes is preserved
# positionally; nasality of this one phone is not scored). Recorded in
# meta; v1 output/receipt remain the LOCK_FAILED record.
# v3: pin map_phones records equiv rewrites in its `collapsed` audit
# list ([phone, replacement, rule]), so v2 (which abstained on any
# collapsed entry) reproduced v1 abstentions exactly. v3 abstains only
# on collapsed entries that are NOT the declared equiv rewrite
# (dedupe merges / unlength rewrites still abstain, as in v1).
MAP_EQUIV = {"ʊ̃": "ʊ"}
MAP_CFG = {"equiv": MAP_EQUIV}


def _bad_collapsed(mapped):
    """Collapsed-audit entries other than the declared equiv rewrite (pure)."""
    out = []
    for c in mapped.get("collapsed") or []:
        if len(c) >= 3 and c[0] in MAP_EQUIV and c[2] == "equiv":
            continue
        out.append(c)
    return out

LABELS = ("COMPLETE_REAL", "COMPLETE_MIMI_RT", "TRUNC_ONLY_30", "DROP_LAST1",
          "DROP_LAST2", "WRONG_FINAL", "INTERNAL_OMIT", "APPEND_BABBLE",
          "REPEAT_TAIL", "LAST1", "LAST2", "PAUSE_INSERT", "RATE_SLOW",
          "ZERO_AUDIO")
POSITIVE_LABELS = ("COMPLETE_REAL", "COMPLETE_MIMI_RT")
DEFECT_LABELS = ("TRUNC_ONLY_30", "DROP_LAST1", "DROP_LAST2", "WRONG_FINAL",
                 "INTERNAL_OMIT", "APPEND_BABBLE", "REPEAT_TAIL")
CONTROL_LABELS = ("LAST1", "LAST2")
POSCONTROL_LABELS = ("PAUSE_INSERT", "RATE_SLOW")
RECALL_MIN = 0.90
RECALL_MIN_LONG = 0.85
LOCK_MIN_N = 20
TRUNC_FRACTION = 0.70
SR16K = 16000
# Frozen ES length bins (pool tertiles measured 2026-12-24, before scoring):
LENGTH_BINS = ((0, 130), (131, 164), (165, 10 ** 9))  # (lo, hi) in phones
TIER_GATES = {"TRUNC_ONLY_30": 0.05, "WRONG_FINAL": 0.10,
              "INTERNAL_OMIT": 0.10, "DROP160": 0.10, "APPEND_REPEAT": 0.10}
CONTROL_GATE = 0.85  # PAUSE_INSERT / RATE_SLOW / LAST2 complete-rate floor
DROP1_SALIENT_MS = 80.0
DROP_SALIENT_MS = 160.0
DROP1_DIAG_TARGET = 0.25


def length_bin(n_phones):
    """Frozen v4 length bin index for a phone count (pure)."""
    for i, (lo, hi) in enumerate(LENGTH_BINS):
        if lo <= int(n_phones) <= hi:
            return i
    return len(LENGTH_BINS) - 1


# ---------------------------------------------------------------- pure helpers

def truncate_sample(speech_end_s, sr=SR16K, fraction=TRUNC_FRACTION):
    """Sample index of the TRUNC_ONLY_30 cut: fraction of speech end (pure)."""
    if speech_end_s is None:
        return None
    return int(round(float(fraction) * float(speech_end_s) * int(sr)))


def pad_fade(x, sr=SR16K, fade_s=0.02, pad_s=0.30):
    """20 ms linear fade-out + 0.30 s trailing silence (pure): a cut that
    decays like natural speech end instead of an abrupt waveform edge."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32).copy()
    n_fade = min(int(round(fade_s * sr)), len(x) // 2)
    if n_fade > 0:
        x[-n_fade:] *= np.linspace(1.0, 0.0, n_fade).astype(np.float32)
    return np.concatenate([x, np.zeros(int(round(pad_s * sr)), dtype=np.float32)])


def drop_last_phone_ids(ids, owner, n_phones, k):
    """Token ids kept after dropping the last k phones (pure).

    owner[token_index] = phone index the token came from, so split
    phones lose all their tokens together. None if nothing remains."""
    keep_limit = n_phones - k
    if keep_limit < 1:
        return None
    kept = [int(t) for t, o in zip(ids, owner) if int(o) < keep_limit]
    return kept or None


def choose_substitute(inventory_keys, last_phone, exclude=("<pad>", "<unk>")):
    """Deterministic wrong-final replacement phone (pure): first token
    in sorted inventory order, excluding blanks/unk and the original."""
    for tok in sorted(inventory_keys):
        if tok not in exclude and tok != last_phone:
            return tok
    return None


def predicted_complete(score, tau):
    """Abstain (score None) never predicts complete (pure)."""
    return score is not None and tau is not None and score >= tau


def rate(scores, tau, want_complete=True):
    """Fraction predicted complete over ATTEMPTED rows (pure).
    scores: list of float|None (None = abstained)."""
    if not scores:
        return None
    hits = sum(1 for s in scores if predicted_complete(s, tau))
    return hits / len(scores) if want_complete else 1.0 - hits / len(scores)


def splice_excise(x, start, end, sr=SR16K, fade_s=0.02):
    """Excise x[start:end] and join with a short crossfade (pure-ish numpy).

    Head and tail overlap by the fade length with linear ramps so the join
    does not click. Returns joined audio (no trailing pad)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    n_fade = min(int(round(fade_s * sr)), max(0, end - start) // 2,
                 max(0, len(x) - end) // 2)
    head, tail = x[:start], x[end:]
    if n_fade <= 0 or len(head) == 0 or len(tail) == 0:
        return np.concatenate([head, tail]).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, n_fade).astype(np.float32)
    join = head[-n_fade:] * (1.0 - ramp) + tail[:n_fade] * ramp
    return np.concatenate([head[:-n_fade], join, tail[n_fade:]]).astype(np.float32)


def insert_pause(x, at, pause_s=0.75, sr=SR16K):
    """Insert pause_s of digital silence at sample `at` (pure numpy)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    pad = np.zeros(int(round(pause_s * sr)), dtype=np.float32)
    return np.concatenate([x[:at], pad, x[at:]]).astype(np.float32)


def append_segment(x, seg, sr=SR16K, fade_s=0.02):
    """Append seg after a fade-in/out join (pure numpy)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    seg = np.asarray(seg, dtype=np.float32)
    n_fade = min(int(round(fade_s * sr)), len(x) // 2, len(seg) // 2)
    if n_fade > 0:
        ramp = np.linspace(0.0, 1.0, n_fade).astype(np.float32)
        x = x.copy()
        x[-n_fade:] *= (1.0 - ramp * 0.5)
        seg = seg.copy()
        seg[:n_fade] *= (0.5 + ramp * 0.5)
    return np.concatenate([x, seg]).astype(np.float32)


def select_threshold_v4(pos_scores, tiers, controls, recall_min):
    """Per-bin v4 tau selection (pure).

    tiers: {tier_name: (scores, gate)} — feasible iff false-complete <= gate
    for all tiers with >= LOCK_MIN_N attempted (tiers below min_n are
    reported insufficient and make the bin infeasible).
    controls: {name: scores} — feasible iff complete-rate >= CONTROL_GATE
    (tiers with < LOCK_MIN_N attempted likewise block).
    Objective: maximise recall - pooled_defect_FC (pooled over gated defect
    tiers), tie-break tau closest to 0.5 then smallest (v3 convention)."""
    pos = list(pos_scores)
    observed = sorted({s for s in pos
                       if s is not None} |
                      {s for sc, _ in tiers.values() for s in sc if s is not None})
    pooled_defect = [s for sc, _ in tiers.values() for s in sc]

    def feasible(tau):
        rec = rate(pos, tau)
        if rec is None or rec < recall_min:
            return False, rec, None
        worst = None
        for name, (sc, gate) in tiers.items():
            if len(sc) < LOCK_MIN_N:
                return False, rec, None
            fc = rate(sc, tau)
            if fc is None or fc > gate:
                return False, rec, None
            worst = fc if worst is None else max(worst, fc)
        for name, sc in controls.items():
            if len(sc) < LOCK_MIN_N:
                return False, rec, None
            cr = rate(sc, tau)
            if cr is None or cr < CONTROL_GATE:
                return False, rec, None
        return True, rec, worst

    best, chosen = None, None
    for tau in observed:
        rec = rate(pos, tau)
        fc_pool = rate(pooled_defect, tau)
        row = {"tau": tau, "recall": rec, "false_complete_pooled": fc_pool,
               "youden": (rec - fc_pool) if (rec is not None and fc_pool is not None) else None}
        if best is None or (row["youden"], -abs(tau - 0.5), -tau) > \
                (best["youden"], -abs(best["tau"] - 0.5), -best["tau"]):
            best = row
        ok, _, _ = feasible(tau)
        if ok and (chosen is None or (row["youden"], -abs(tau - 0.5), -tau) > \
                   (chosen["youden"], -abs(chosen["tau"] - 0.5), -chosen["tau"])):
            chosen = row
    return {"tau": chosen["tau"] if chosen else None,
            "recall_at_tau": chosen["recall"] if chosen else None,
            "false_complete_pooled_at_tau": chosen["false_complete_pooled"] if chosen else None,
            "n_feasible_tau": 0 if chosen is None else 1,
            "best_youden": best, "n_candidates": len(observed)}


def select_threshold(pos_scores, defect_scores):
    """Locked tau selection over battery scores only (pure).

    Candidates are the observed non-None scores. Feasible taus satisfy
    recall >= RECALL_MIN and false_complete <= FALSE_COMPLETE_MAX.
    Among feasible taus pick max Youden J = recall - false_complete;
    tie-break: tau closest to 0.5, then smallest tau. Returns a dict
    with tau=None when infeasible, plus the best-J rates for audit."""
    pos = list(pos_scores)
    defect = list(defect_scores)
    observed = sorted({s for s in pos + defect if s is not None})
    best = None
    feasible = []
    for tau in observed:
        rec = rate(pos, tau)
        fc = rate(defect, tau)
        row = {"tau": tau, "recall": rec, "false_complete": fc,
               "youden": (rec - fc) if (rec is not None and fc is not None) else None}
        if best is None or (row["youden"], -abs(tau - 0.5), -tau) > \
                (best["youden"], -abs(best["tau"] - 0.5), -best["tau"]):
            best = row
        if rec is not None and fc is not None and rec >= RECALL_MIN \
                and fc <= FALSE_COMPLETE_MAX:
            feasible.append(row)
    chosen = None
    if feasible:
        chosen = max(feasible,
                     key=lambda r: (r["youden"], -abs(r["tau"] - 0.5), -r["tau"]))
    return {"tau": chosen["tau"] if chosen else None,
            "recall_at_tau": chosen["recall"] if chosen else None,
            "false_complete_at_tau": chosen["false_complete"] if chosen else None,
            "n_feasible_tau": len(feasible),
            "best_youden": best,
            "n_candidates": len(observed)}


def class_summary(scores_with_status, tau):
    """Per-class rates at a given tau (pure).
    scores_with_status: list of (score_or_None, abstain_reason_or_None)."""
    attempted = len(scores_with_status)
    measured = [(s, r) for s, r in scores_with_status if r is None]
    vals = [s for s, _ in measured if s is not None]
    return {
        "n_attempted": attempted,
        "n_measured": len(measured),
        "n_abstain": attempted - len(measured),
        "abstain_reasons": dict(Counter(r for _, r in scores_with_status if r)),
        "complete_rate_at_tau": rate([s for s, _ in scores_with_status], tau),
        "p_complete_median": statistics.median(vals) if vals else None,
        "p_complete_min": min(vals) if vals else None,
        "p_complete_max": max(vals) if vals else None,
    }


def load_pool_rows(pool_path):
    """Pool manifest rows, first-occurrence filename dedup (the trainer's
    read_manifest rule). Returns (rows, reasons Counter). Pure-ish IO."""
    rows, seen, reasons = [], set(), Counter()
    with open(pool_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fn = r.get("filename")
            if not fn:
                reasons["row_no_filename"] += 1
                continue
            if fn in seen:
                reasons["duplicate_filename"] += 1
                continue
            seen.add(fn)
            rows.append(r)
    return rows, reasons


def select_pool_rows(rows, languages=None, max_items=0):
    """Deterministic battery item selection (pure): optional language
    filter, sort by sha256(filename) (trainer order_key), cap."""
    sel = [r for r in rows
           if languages is None or str(r.get("language")) in languages]
    sel = sorted(sel, key=lambda r: hashlib.sha256(
        str(r["filename"]).encode()).hexdigest())
    if max_items and int(max_items) > 0:
        sel = sel[:int(max_items)]
    return sel


def _parse_args(argv):
    """Positional POOL MODEL STIT OUT plus options (freerun conventions)."""
    opts = {"threads": 3, "max_items": 0, "languages": None,
            "expect_pool_sha256": None, "last_as_defect": False,
            "rt_dir": None}
    positional = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--threads":
            opts["threads"] = int(argv[i + 1]); i += 2
        elif a == "--max-items":
            opts["max_items"] = int(argv[i + 1]); i += 2
        elif a == "--languages":
            opts["languages"] = {s for s in argv[i + 1].split(",") if s}; i += 2
        elif a == "--expect-pool-sha256":
            opts["expect_pool_sha256"] = argv[i + 1]; i += 2
        elif a == "--last-as-defect":
            opts["last_as_defect"] = True; i += 1
        elif a == "--rt-dir":
            opts["rt_dir"] = argv[i + 1]; i += 2
        else:
            positional.append(a); i += 1
    if len(positional) != 4:
        raise SystemExit(
            "usage: d2_calib_battery.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC "
            "OUT_JSON [--threads 3] [--max-items N] [--languages a,b] "
            "[--expect-pool-sha256 HEX] [--last-as-defect]")
    return positional, opts


def _write_out(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)


def main(argv):
    (pool_path, model_dir, stit_src, out_path), opts = _parse_args(argv)
    reasons = Counter()
    meta = {"pool": pool_path, "model_snapshot": model_dir,
            "stit_src": stit_src, "opts": {**opts,
            "languages": sorted(opts["languages"]) if opts["languages"] else None},
            "labels": list(LABELS), "defect_labels": list(DEFECT_LABELS),
            "control_labels": list(CONTROL_LABELS),
            "battery_version": BATTERY_VERSION, "map_equiv": MAP_EQUIV,
            "rt_dir": opts["rt_dir"],
            "lock_rule": {"score": "stit.ctc_tail.verify p_complete",
                          "version": "v4 per-length-bin tiered (V4_BATTERY_DESIGN.md)",
                          "recall_min": RECALL_MIN, "recall_min_long_bin": RECALL_MIN_LONG,
                          "length_bins_phones": [list(b) for b in LENGTH_BINS],
                          "tier_gates": TIER_GATES, "control_gate": CONTROL_GATE,
                          "drop160_ms": DROP_SALIENT_MS, "drop1_salient_ms": DROP1_SALIENT_MS,
                          "drop1_diag_target": DROP1_DIAG_TARGET,
                          "min_n_per_bin_tier": LOCK_MIN_N,
                          "last_as_defect": opts["last_as_defect"]}}

    # ---- preflight (fail closed, explicit JSON + exit 2) ----
    preflight = {}
    if opts["expect_pool_sha256"] and os.path.exists(pool_path):
        h = hashlib.sha256(open(pool_path, "rb").read()).hexdigest()
        meta["pool_sha256"] = h
        if h != opts["expect_pool_sha256"]:
            preflight["pool_sha256_mismatch"] = f"{h} != {opts['expect_pool_sha256']}"
    for key, p in (("pool_missing", pool_path),
                   ("model_missing", model_dir),
                   ("vocab_missing", os.path.join(model_dir, "vocab.json")),
                   ("stit_missing", stit_src)):
        if not os.path.exists(p):
            preflight[key] = p
    if preflight:
        reasons.update(preflight)
        _write_out(out_path, {"status": "FAILED_PRECONDITION", "meta": meta,
                              "reasons": dict(reasons), "items": [],
                              "lock": {"status": "LOCK_FAILED",
                                       "reason": "failed_precondition"}})
        print(json.dumps({"status": "FAILED_PRECONDITION",
                          "reasons": dict(reasons)}))
        return 2

    rows, load_reasons = load_pool_rows(pool_path)
    reasons.update(load_reasons)
    selected = select_pool_rows(rows, opts["languages"], opts["max_items"])
    meta["pool_rows"] = len(rows)
    meta["selected_rows"] = len(selected)

    # ---- heavy imports inside main (module stays torch-free) ----
    sys.path.insert(0, os.path.abspath(stit_src))
    from stit.ctc_tail import expected_phones, map_phones, verify, viterbi_states
    from stit.speech_bounds import measure
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(opts["threads"])
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()
    pool_dir = os.path.dirname(os.path.abspath(pool_path))

    def logp_of(x16):
        inp = fx(x16, sampling_rate=SR16K, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        return torch.log_softmax(out.logits[0].float(), dim=-1).numpy()

    def score_variant(logp, ids, n_phones):
        """(p_complete|None, evidence dict, abstain_reason|None)."""
        try:
            r = verify(logp, ids, blank, n_phones=n_phones)
        except Exception as exc:  # counted, never silent
            return None, {}, f"verify_error:{type(exc).__name__}"
        ev = {k: r.get(k) for k in
              ("margin_raw", "margin_per_frame", "margin_per_phone", "fit",
               "fit_full", "expected_missing", "k_hat", "L", "T", "tail_fit")}
        if r.get("status") != "MEASURED":
            return None, ev, f"verify_abstain:{r.get('reason') or r.get('status')}"
        return float(r["p_complete"]), ev, None

    def resolve_audio(row):
        p = str(row.get("audio") or "")
        if not p:
            return None
        if os.path.isabs(p):
            return p if os.path.exists(p) else None
        cand = p if os.path.exists(p) else os.path.join(pool_dir, p)
        return cand if os.path.exists(cand) else None

    records = []

    def emit(row, label, score, evidence, reason, **extra):
        rec = {"filename": row.get("filename"), "language": row.get("language"),
               "label": label,
               "status": "measured" if reason is None else "abstain",
               "reason": reason, "p_complete": score, **evidence, **extra}
        if reason:
            reasons[f"{label}:{reason.split(':')[0]}"] += 1
        records.append(rec)
        return rec

    def emit_all_abstain(row, reason, **extra):
        for label in LABELS:
            emit(row, label, None, {}, reason, **extra)

    for row_idx, row in enumerate(selected):
        wav = resolve_audio(row)
        if wav is None:
            emit_all_abstain(row, "missing_audio")
            continue
        try:
            x, sr = sf.read(wav, dtype="float32", always_2d=True)
        except Exception as exc:
            emit_all_abstain(row, f"audio_read_error:{type(exc).__name__}")
            continue
        x = x.mean(axis=1)
        x16 = x if sr == SR16K else resample_poly(x, SR16K, sr).astype("float32")
        bounds = measure(x16, SR16K)
        speech_end = bounds.get("speech_end_s_est")
        if not bounds.get("speech_found") or speech_end is None:
            emit_all_abstain(row, "no_speech", speech_end_s=speech_end)
            continue
        ipa = str(row.get("ipa") or "")
        phones = [p for w in ipa.split() for p in expected_phones(w)]
        mapped = map_phones(phones, vocab, MAP_CFG) if phones else None
        if (not phones or mapped is None or mapped["unmapped"]
                or mapped.get("dropped") or _bad_collapsed(mapped)
                or not mapped["ids"]):
            emit_all_abstain(row, "abstain_mapping", speech_end_s=speech_end,
                             n_phones=len(phones))
            continue
        ids = [int(v) for v in mapped["ids"]]
        owner = [int(o) for o in mapped["owner"]]
        n_phones = len(phones)
        base = {"speech_end_s": speech_end, "n_phones": n_phones,
                "n_tokens": len(ids), "bin": length_bin(n_phones)}
        lp_full = logp_of(x16)
        s, ev, why = score_variant(lp_full, ids, n_phones)
        emit(row, "COMPLETE_REAL", s, ev, why, **base)
        # WRONG_FINAL: substitute the final phone, remap, score full audio.
        q = choose_substitute(vocab.keys(), phones[-1])
        if q is None:
            emit(row, "WRONG_FINAL", None, {}, "no_substitute_phone", **base)
        else:
            mw = map_phones(phones[:-1] + [q], vocab, MAP_CFG)
            if mw["unmapped"] or mw.get("dropped") or _bad_collapsed(mw):
                emit(row, "WRONG_FINAL", None, {}, "abstain_mapping_wrong",
                     substitute=q, **base)
            else:
                s, ev, why = score_variant(
                    lp_full, [int(v) for v in mw["ids"]], n_phones)
                emit(row, "WRONG_FINAL", s, ev, why,
                     substitute=q, orig_final=phones[-1], **base)
        # LAST1 / LAST2 controls: shortened reference vs full audio.
        for k, label in ((1, "LAST1"), (2, "LAST2")):
            kept = drop_last_phone_ids(ids, owner, n_phones, k)
            if kept is None:
                emit(row, label, None, {}, "short_ref", **base)
            else:
                s, ev, why = score_variant(lp_full, kept, n_phones - k)
                emit(row, label, s, ev, why, dropped_phones=k, **base)
        # TRUNC_ONLY_30: audio cut at 70% of speech end vs full reference.
        cut = truncate_sample(speech_end)
        if cut is None or cut < 1 or cut >= len(x16):
            emit(row, "TRUNC_ONLY_30", None, {}, "bad_trunc_point",
                 cut_s=(cut / SR16K if cut else None), **base)
        else:
            lp_tr = logp_of(pad_fade(x16[:cut]))
            s, ev, why = score_variant(lp_tr, ids, n_phones)
            emit(row, "TRUNC_ONLY_30", s, ev, why,
                 cut_s=cut / SR16K, **base)
        # DROP_LAST1/2: audio cut at the forced-align start of the last
        # k phones (owner-aware spans), fade+pad, full reference kept.
        path_full = viterbi_states(lp_full, ids, blank)
        for k, label in ((1, "DROP_LAST1"), (2, "DROP_LAST2")):
            j0 = n_phones - k
            if path_full is None or j0 < 0:
                emit(row, label, None, {}, "drop_no_path", dropped_phones=k, **base)
                continue
            toks = {t for t, o in enumerate(owner) if o == j0}
            starts = [t for t, s in enumerate(path_full) if s in toks]
            if not starts:
                emit(row, label, None, {}, "drop_no_span", dropped_phones=k, **base)
                continue
            cut_samp = starts[0] * int(round(0.02 * SR16K))
            if cut_samp < 1 or cut_samp >= len(x16):
                emit(row, label, None, {}, "drop_bad_cut", dropped_phones=k,
                     cut_s=cut_samp / SR16K, **base)
                continue
            lp_dr = logp_of(pad_fade(x16[:cut_samp]))
            s, ev, why = score_variant(lp_dr, ids, n_phones)
            emit(row, label, s, ev, why, dropped_phones=k,
                 cut_s=cut_samp / SR16K,
                 excised_ms=max(0.0, (speech_end * SR16K - cut_samp) / SR16K * 1000.0),
                 **base)

        # ---- v4 legs ----
        # COMPLETE_MIMI_RT: codec-roundtripped audio vs full reference.
        rt_wav = None
        if opts["rt_dir"]:
            cand = os.path.join(opts["rt_dir"], str(row.get("filename")) + ".wav")
            rt_wav = cand if os.path.exists(cand) else None
        if rt_wav is None:
            emit(row, "COMPLETE_MIMI_RT", None, {}, "no_rt_wav", **base)
        else:
            try:
                xr, srr = sf.read(rt_wav, dtype="float32", always_2d=True)
                xr = xr.mean(axis=1)
                xr16 = xr if srr == SR16K else resample_poly(xr, SR16K, srr).astype("float32")
                s_rt, ev_rt, why_rt = score_variant(logp_of(xr16), ids, n_phones)
                emit(row, "COMPLETE_MIMI_RT", s_rt, ev_rt, why_rt, **base)
            except Exception as exc:
                emit(row, "COMPLETE_MIMI_RT", None, {}, f"rt_error:{type(exc).__name__}", **base)
        # INTERNAL_OMIT / PAUSE_INSERT: middle-phone span from the forced path.
        j0 = n_phones // 2
        span_start = span_end = None
        if path_full is not None and 0 <= j0 < n_phones:
            toks0 = {t for t, o in enumerate(owner) if o == j0}
            toks1 = {t for t, o in enumerate(owner) if o == j0 + 1}
            st0 = [t for t, s in enumerate(path_full) if s in toks0]
            st1 = [t for t, s in enumerate(path_full) if s in toks1]
            if st0:
                span_start = st0[0] * int(round(0.02 * SR16K))
                span_end = (st1[0] if st1 else len(path_full)) * int(round(0.02 * SR16K))
        if span_start is None or span_end is None or span_end >= len(x16) or span_start < 1:
            emit(row, "INTERNAL_OMIT", None, {}, "omit_no_span", **base)
            emit(row, "PAUSE_INSERT", None, {}, "omit_no_span", **base)
        else:
            excised = (span_end - span_start) / SR16K * 1000.0
            joined = splice_excise(x16, span_start, span_end)
            s_om, ev_om, why_om = score_variant(logp_of(pad_fade(joined)), ids, n_phones)
            emit(row, "INTERNAL_OMIT", s_om, ev_om, why_om,
                 excised_ms=excised, omit_phones=[j0, j0 + 1], **base)
            paused = insert_pause(x16, span_start, pause_s=0.75)
            s_pa, ev_pa, why_pa = score_variant(logp_of(paused), ids, n_phones)
            emit(row, "PAUSE_INSERT", s_pa, ev_pa, why_pa, **base)
        # RATE_SLOW: 1.25x stretch (resample_poly up=5/down=4).
        try:
            slow = resample_poly(x16, 5, 4).astype("float32")
            s_rs, ev_rs, why_rs = score_variant(logp_of(slow), ids, n_phones)
            emit(row, "RATE_SLOW", s_rs, ev_rs, why_rs, **base)
        except Exception as exc:
            emit(row, "RATE_SLOW", None, {}, f"rate_error:{type(exc).__name__}", **base)
        # REPEAT_TAIL: append the last 1 s of own speech.
        tail0 = max(0, int(round(speech_end * SR16K)) - SR16K)
        rep = append_segment(x16, x16[tail0:int(round(speech_end * SR16K))])
        s_rp, ev_rp, why_rp = score_variant(logp_of(rep), ids, n_phones)
        emit(row, "REPEAT_TAIL", s_rp, ev_rp, why_rp, **base)
        # APPEND_BABBLE: append first 1 s of the NEXT selected row's audio.
        babble = None
        if row_idx + 1 < len(selected):
            nw = resolve_audio(selected[row_idx + 1])
            if nw:
                try:
                    xn, sn = sf.read(nw, dtype="float32", always_2d=True)
                    xn = xn.mean(axis=1)
                    xn16 = xn if sn == SR16K else resample_poly(xn, SR16K, sn).astype("float32")
                    babble = xn16[:SR16K]
                except Exception:
                    babble = None
        if babble is None or len(babble) < SR16K // 2:
            emit(row, "APPEND_BABBLE", None, {}, "no_babble_source", **base)
        else:
            app = append_segment(x16, babble)
            s_ba, ev_ba, why_ba = score_variant(logp_of(app), ids, n_phones)
            emit(row, "APPEND_BABBLE", s_ba, ev_ba, why_ba, **base)
        # ZERO_AUDIO: 3 s digital silence (must abstain or score below tau).
        s_z, ev_z, why_z = score_variant(
            logp_of(np.zeros(3 * SR16K, dtype="float32")), ids, n_phones)
        emit(row, "ZERO_AUDIO", s_z, ev_z, why_z, **base)

    # ---- lock v4 (battery classes only; EOSDUMP rows never enter) ----
    def recs_of(labels, b=None):
        return [r for r in records if r["label"] in labels
                and (b is None or r.get("bin") == b)]

    def flat(labels, b=None):
        return [r["p_complete"] for r in recs_of(labels, b)]

    def tier_scores(name, b):
        if name == "DROP160":
            return [r["p_complete"] for r in recs_of(("DROP_LAST1", "DROP_LAST2"), b)
                    if (r.get("excised_ms") or 0) >= DROP_SALIENT_MS]
        if name == "APPEND_REPEAT":
            return flat(("APPEND_BABBLE", "REPEAT_TAIL"), b)
        return flat((name,), b)

    bins_out = {}
    locked_all = True
    reasons_lock = []
    for b in range(len(LENGTH_BINS)):
        pos = flat(POSITIVE_LABELS, b)
        tiers = {name: (tier_scores(name, b), gate) for name, gate in TIER_GATES.items()}
        controls = {name: flat((name,), b)
                    for name in ("PAUSE_INSERT", "RATE_SLOW", "LAST2")}
        zero_scores = flat(("ZERO_AUDIO",), b)
        tiers["ZERO_AUDIO"] = (zero_scores, 0.0)
        recall_min = RECALL_MIN_LONG if b == len(LENGTH_BINS) - 1 else RECALL_MIN
        sel = select_threshold_v4(pos, tiers, controls, recall_min)
        tau_b = sel["tau"]
        audit_tau_b = tau_b if tau_b is not None else (
            sel["best_youden"]["tau"] if sel.get("best_youden") else None)
        tier_rates = {}
        for name, (sc, gate) in tiers.items():
            tier_rates[name] = {"gate": gate, "n": len(sc),
                                "false_complete_at_tau": rate(sc, audit_tau_b)}
        ctrl_rates = {name: {"n": len(sc), "complete_rate_at_tau": rate(sc, audit_tau_b)}
                      for name, sc in controls.items()}
        drop1 = [r for r in recs_of(("DROP_LAST1",), b)]
        d1_sal = [r["p_complete"] for r in drop1 if (r.get("excised_ms") or 0) >= DROP1_SALIENT_MS]
        d1_sub = [r["p_complete"] for r in drop1 if (r.get("excised_ms") or 0) < DROP1_SALIENT_MS]
        bin_locked = tau_b is not None and len(pos) >= LOCK_MIN_N
        if len(pos) < LOCK_MIN_N:
            reasons_lock.append(f"bin{b}_insufficient_pos")
        elif tau_b is None:
            reasons_lock.append(f"bin{b}_no_feasible_tau")
        locked_all = locked_all and bin_locked
        bins_out[str(b)] = {
            "locked": bin_locked, "tau": tau_b, "audit_tau_descriptive": audit_tau_b,
            "selection": sel, "n_positive_attempted": len(pos),
            "recall_at_tau": rate(pos, audit_tau_b),
            "recall_real_at_tau": rate(flat(("COMPLETE_REAL",), b), audit_tau_b),
            "recall_mimi_rt_at_tau": rate(flat(("COMPLETE_MIMI_RT",), b), audit_tau_b),
            "tier_rates": tier_rates, "control_rates": ctrl_rates,
            "drop1_salient_ge80ms": {"n": len(d1_sal),
                                     "fc_at_tau": rate(d1_sal, audit_tau_b),
                                     "diag_target": DROP1_DIAG_TARGET},
            "drop1_subframe_lt80ms": {"n": len(d1_sub),
                                       "fc_at_tau": rate(d1_sub, audit_tau_b)},
        }
    summary = {}
    for label in LABELS:
        # pooled descriptive summary at bin0 audit tau is misleading; use per-bin below
        summary[label] = class_summary(
            [(r["p_complete"], r["reason"]) for r in recs_of((label,))], None)
    summary["_bins"] = bins_out
    lock = {"status": "LOCKED" if locked_all else "LOCK_FAILED",
            "reason": (None if locked_all else ";".join(reasons_lock)),
            "version": "v4",
            "bins": bins_out,
            "n_positive_attempted": len(flat(POSITIVE_LABELS))}
    payload = {"status": lock["status"], "meta": meta,
               "reasons": dict(reasons), "items": records,
               "summary": summary, "lock": lock}
    _write_out(out_path, payload)
    print(json.dumps({"status": lock["status"],
                      "reason": lock["reason"],
                      "bin_taus": {b: bins_out[b]["tau"] for b in bins_out},
                      "n": len(selected), "reasons": dict(reasons)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
