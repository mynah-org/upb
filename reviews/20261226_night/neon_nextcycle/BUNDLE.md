READ-ONLY INDEPENDENT SCIENTIFIC REVIEW. Do not edit files, do not run commands, do not access credentials or hosts, and do not request or grant any GO for training or deployment. Your output is advice only; measured facts, gates and the owner's decisions govern.

You are reviewing NEXT-CYCLE DESIGN decisions for UPB (one compact shared phonetic backbone for TTS; pocket-TTS experimental foundation). All sources are inlined below. First line of your answer: state whether you can see the END OF INPUT marker and the file count. Then: (a) measured facts vs hypotheses, explicitly; (b) answers to Q1-Q3 with confounders, alternatives, minimal discriminating experiments and GPU-hour costs; (c) a clear final verdict per question. Flag any number in this prompt that you cannot trace to the inlined sources as UNVERIFIED-IN-BUNDLE.

VERIFIED HEADLINE NUMBERS (checked against FILE 1 NIGHT_NOTES.md; quoted exactly):
- KABIG 389-row panel, coverage 0.578 (225/389 aligned). Parent: lab EJ 0.156 (n96), vel EJ 0.154 (n39), cor EJ 0.468 (n158).
- FS0->D1000 paired bootstrap: lab PASS all legs, recall 0.229->0.656, delta +0.427 CI95 [0.292,0.552], Manski s=0.5 [+0.046,+0.580] excl. zero. Vel FAIL recall leg only (measurer legs PASS): 0.154->0.308, delta +0.154 CI95 [-0.050,+0.359] incl. zero, Manski incl. zero, n_clusters=3; recorded INCONCLUSIVE-power (ASP-FA diag 0.373->0.015). Overall conjunctive lab+vel: FAIL (vel leg). Cor exploratory delta +0.177 [0.057,0.293], rtasp leg FAIL.
- FS0->AR2: lab PASS 0.229->0.677, delta +0.448 [0.333,0.561]; vel FAIL 0.154->0.205, delta +0.051 CI [-0.139,0.225].
- FS0->D500: lab PASS pt-route 0.229->0.500, delta +0.271 [0.143,0.400]; vel FAIL (+0.077, CI incl. 0). Dose lab: FS0 .229 -> D500 .500 -> D1000 .656 -> AR2 .677. Vel: .154 -> .231 -> .308 -> .205. Measurer legs PASS lab+vel (measurer_domain_v2) in all dose arms.
- Paired gates (FILE 2): recall leg PASS iff dose recall_EJ >= .40 OR (delta >= +.30 AND CI-lo >= +.20); measurer legs FA_RTASP pt <= .05 AND CI-up <= .15; FA_TTSplain twin pt <= .10; AUC >= .85. Overall = lab AND vel conjunctively. No frontier training queued on vel basis.
- PLAST ES@500 (n=100 panel), seed 11: L3 PER 0.0881 [0.081,0.098] hitmax 0.01; L4 PER 0.0889 [0.083,0.102] hitmax 0.00; real floor 0.1088. DE retention readouts PENDING. Arms: L1 encoder-only (front/encoder trainable, inter frozen at parent), L3 selective layers 0,13-23 trainable, L4 joint (all trainable); 500 steps, seeds 11/23; endpoints ES PER + DE retention PER + hit-max-frames. SEQDEESR(r7) ES PER 0.0932 is coordinator-supplied and NOT in FILE 1: treat as UNVERIFIED-IN-BUNDLE until its receipt is shown. PLAST arms trained under trainer revision r9 (stage PLAST9); SEQDEESR reference under r7: the L4-vs-SEQDEESR comparison crosses trainer revisions; PLAST arm-vs-arm does not.
- Tamil: stop_voiceless intervocalic JOINT_CALIBRATED (codec tier: h8 AUC-lo95 .965 BA .916; h12 .967/.922; h16 .972/.931; gates AUC-lo95>=.80, BA>=.75, FA_twin<=.15 at frozen REAL thresholds); approximant MARKING_LEVEL_MAX (PROVISIONAL twin route cap); lateral FAIL both tiers. Screen design in FILE 4: generated-audio joint identity at saves 100/250/500 vs FS0 control, panel 200, 14 queued entries. Domain shift (FILE 1): RT->RT 0.868, RT->GENflow 0.446, RT->GENmimi 0.511, GENmimi->GENmimi 0.527 (synthetic acoustic realization domain gap supported).

Q1. Velar ejectives: lab acquisition is confirmed at 500-1000 steps but the vel leg is inconclusive (39 tokens in 3 sentence clusters of a 389 panel; evaluable-n below the 50 target even at full panel). Design the vel-decisive next panel/frontier preregistration: (i) panel composition rules — how many sentence clusters and how many vel tokens (and what lab/cor token counts to retain), speaker/prompt diversity, coverage/alignment targets; (ii) avoiding selection bias from choosing vel-rich sentences post hoc (freeze panel before generation? sampling frame, stratification, seed); (iii) whether a vel-only primary endpoint with lab as secondary/guardrail is legitimate, or whether the conjunctive lab+vel overall must stand, and what each choice does to the claim; (iv) what effect size the current data actually support (delta +0.154, CI [-0.050,+0.359], 3 clusters) and the power arithmetic (cluster-level, not token-level) for a decisive test of delta>=+0.30 / CI-lo>=+0.20 as gated. Give concrete numbers and a minimal-cost design (generation is ~21-22 min per 389-row panel per arm on one GPU; reuse of existing generations where legitimate).

Q2. PLAST DE->ES plasticity (L1 encoder-only / L3 selective layers 0,13-23 / L4 joint; 500 steps, seeds 11/23; ES PER acquisition + DE retention PER + hit-max-frames rate): critique the comparison plan and decision criteria. Specifically: primary endpoint hierarchy (acquisition noninferiority vs retention superiority?), noninferiority margins for ES PER and DE PER-delta vs parent, how hit-max-frames should (or should not) gate, seed/panel adequacy (n=100, 2 seeds), and the trainer-revision crossing vs the SEQDEESR r7 reference (PLAST trained r9): options include ignoring it, a bridge arm (L4 re-run or SEQDEES re-run under r9), or restricting claims to arm-vs-arm + parent-relative. What concrete observed pattern would count as evidence that selective freezing (L3) is preferable to joint (L4)? What pattern would falsify the selective-freezing rationale? Include costs for any extra arm you propose.

Q3. Tamil screen readout: generated-audio joint identity judged by codec-tier gates (AUC-lo95>=.80, BA>=.75, FA_twin<=.15) at thresholds frozen on REAL dev speech; approximant capped at marking-level (PROVISIONAL twin route); lateral FAIL. Critique the claim boundaries: exactly what may be claimed from a PASS at each save (100/250/500 steps) vs the FS0 control, given (a) thresholds frozen on real speech applied to generated audio across the measured RT->GEN domain gap, (b) the marking-level cap semantics, (c) multiple saves x families multiplicity, (d) the FS0 control's own generated-audio FA behaviour, (e) sentence-disjoint (not speaker-disjoint) calibration ceiling. State the exact allowed claim sentence for: stop_voiceless PASS at 500 only; PASS at 100 already; approximant PASS; lateral continued FAIL. And what a FAIL licenses (nothing? measurer-domain inconclusive vs model negative?).

Constraints for all answers: gates fail closed; an interval containing zero is inconclusive, not negative and not equivalence; high recall alone is not capability (twin false alarm required); comparisons need matched parent/recipe/seed/panel; decision rules must be written before results. Budget context: 380 GPU-h cumulative ceiling, ~222.6h consumed at last snapshot. Prefer 0-GPU-h analyses of existing artifacts where they discriminate.



===== FILE 1 reviews/20261226_night/NIGHT_NOTES.md (full) =====
# Overnight window notes (2026-12-26 night, dgx1 UPB / dgx2 Pocket Duplex RO)

Incremental measured facts; consolidated into PLAN §13.36 at close-out.

## Preflight / ops
- Suspect PID 1027992 = orphaned AR×2 builder heredoc, infinite loop
  (sha() reopened the pool per iteration). SIGTERM exact PID after
  cmdline verification; receipt ~/upb-runtime/pid1027992_receipt_20261226.json.
  Successor builder had already overwritten pool+receipt (3021 rows,
  0 AR rows — the S72-07 discovery).
- dgx2 verified idle/read-only at window start; no pending UPB entries.
- Worker synced to cf47c500 then 4dfe3e5c (12 dirty files proven
  byte-identical to HEAD; worker-only patch preserved). STIT pin 8b9631f.
- Budget live diag 221.355h (snapshot-final 222.552h; non-monotonic
  recomputation known; ceiling 380 COMPLETE, no dedup guard deployed).

## Queue defects found and fixed pre-run
- PLAST run-name collision: L1/L3/L4 (both seeds) shared run names
  PLAST-S11/PLAST-S23 → same exp dirs. Renamed per arm in queue
  (backup standalone.json.bak-plastfix-*), before any PLAST start.
- PLAST readout chains inserted (24 entries, plast_readout_entries.py):
  E500/DE500 GEN+SCORE per arm, depends TRAIN->GEN->SCORE, expect paths
  corrected gen_fr500e -> gen_es500/gen_de500 (historical fr-clone bug
  behind SEQDEES11R INCONCLUSIVE/BLOCKED readouts).
- Storage reclaim: free 351G (1G over guard) -> 454G; 22 unnamed
  intermediate checkpoints removed (~110G), finals/named kept, TFATTN
  untouched. DISK_RECLAIM_RECEIPT_20261226.md.

## KABIG (389-row panel, generations on CUDA)
- PARENT PASS 21:23Z (389 wav). Rescore (ka_readout2, trio v2):
  coverage 0.578 (225/389 aligned), lab EJ 0.156 (n96), vel EJ 0.154
  (n39), cor EJ 0.468 (n158) -> staging-ka1/readout_big_parent.json.
  Vel evaluable-n still below the 50 target even at full panel:
  B1 power blocker stands (bootstrap at achieved n decides).
- FS0D1000 PASS 21:45Z (389 wav, 22 min). Rescore: coverage 0.578,
  lab EJ 0.229 (n96), vel EJ 0.154 (n39), cor EJ 0.430 (n158).
- Paired bootstrap parent->FS0 (diagnostic pair; preregistered primary
  pairs are FS0 vs dose arms): lab delta +0.073 CI95 [-0.011,+0.163]
  (includes zero); vel delta 0.000 CI95 [-0.158,+0.162] with only
  n_clusters=3 — vel power blocker confirmed at full panel. Measurer
  validation legs (FA_RTASP/FA_TTS/AUC from measurer_domain_v2) PASS on
  lab and vel. Overall vs prereg recall gates: FAIL (control arm, as
  expected; dose arms are the test).
- D1000 PASS 22:06Z (389 wav, 21 min). Rescore: lab EJ 0.656 (n96),
  vel EJ 0.308 (n39), cor EJ 0.608 (n158); coverage 0.578.
- PRIMARY paired bootstrap FS0->D1000 (reps 10000, seed 23):
  lab PASS all legs — recall 0.229->0.656, delta +0.427 CI95
  [0.292,0.552] (CI-lo > +0.20 gate met), Manski delta bounds exclude
  zero at s=0.5 [+0.046,+0.580]; ASP-FA diag 0.056->0.085.
  vel FAIL recall leg only (measurer legs PASS) — recall 0.154->0.308,
  delta +0.154 CI95 [-0.050,+0.359] includes zero, Manski includes zero;
  n_clusters=3. Recorded as INCONCLUSIVE-power for vel (point estimate
  positive, ASP-FA diag collapses 0.373->0.015), NOT negative.
  cor exploratory: recall leg PASS, delta +0.177 [0.057,0.293], rtasp
  leg FAIL (known coronal codec-tier limit).
  Overall conjunctive lab+vel: FAIL (vel leg). B1 Stage-1 condition
  (drop confirmed real at achieved n) NOT met for vel; lab drop IS
  confirmed. No frontier training queued on this basis tonight.
- AR2D1000 PASS 22:27Z. Rescore: lab EJ 0.677, vel EJ 0.205, cor 0.525.
  Bootstrap FS0->AR2: lab PASS (0.229->0.677, delta +0.448 CI
  [0.333,0.561]; Manski s=1 includes zero at cov 0.578); vel FAIL recall
  (0.154->0.205, delta +0.051 CI [-0.139,0.225] — weaker than D1000's
  +0.154; ASP-FA diag still collapsed 0.373->0.025); cor exploratory
  delta +0.095 CI includes zero. Reading: ARx2 replay buys lab marginally
  over D1000 at velar cost; D1000 is the better-balanced arm on the big
  panel. D500 dose leg pending (running 22:28Z).
- D500 PASS 22:47Z; rescore lab EJ 0.500, vel 0.231, cor 0.494.
  Bootstrap FS0->D500: lab PASS (0.229->0.500, delta +0.271 CI
  [0.143,0.400], pt>=.40 route); vel FAIL recall (+0.077 CI includes 0).
  Dose curve (lab): FS0 .229 -> D500 .500 -> D1000 .656 -> AR2 .677.
  Vel: .154 -> .231 -> .308 -> .205 (AR2). Lab acquisition confirmed
  already at 500 steps; velar stays power-limited (3 clusters).
- AR2D1000 running from 22:06Z; PLAST trains+readouts after;
  KABIG-D500 last; D250 BLOCKED-deferred.

## Stage-0 CPU (measured earlier tonight)
- Residual PT diagnostic: G1 FAIL on margins only (primary AUC 1.000,
  Z-baseline margin 0.072<0.15; active contrast margin 0.096<0.15). Diagnostic only.
- Allocator real audit: feasible pool fails pre-registered divergence/
  repetition rules -> diagnostic-only, NOT a training candidate.
- Domain-shift decisive control: RT->RT 0.868, RT->GENflow 0.446,
  RT->GENmimi 0.511, GENmimi->GENmimi 0.527. H1 (synthetic acoustic
  realization) supported; H2 (normalization path) rejected as primary.
- Tamil donor prep: FLEURS ta_in (rev 70bb2e84, CC BY 4.0), staging-ta1
  1667 donor + 704 dev rows, retroflex census rich. Token extraction
  (REAL tier, CPU fallback) running; multiclass calibration next.
- Tamil codec tier COMPLETE: stop_voiceless intervocalic JOINT_CALIBRATED
  (h8 AUC-lo95 .965 BA .916; h12 .967/.922; h16 .972/.931, all codec gates
  pass); approximant codec gates pass but verdict MARKING_LEVEL_MAX
  (PROVISIONAL twin route cap); lateral FAIL both tiers. Screen queued
  after PLAST (14 entries, panel 200, builder ta_screen_entries.py).
  Note: worker multiclass copy was stale/buggy (KeyError codec on small
  cells); redeployed current Mac file (bab6bd9e) then ran clean.
- dgx2 mirror: v9 tree + surgical ledger registration applied (428
  findings, final_revision preserved); dgx2 checkout trainer still matches
  r8 pin, so PLAST9 becomes usable there only after the checkout sync
  (owner-tracked). Duplex GPU work untouched (87% util, own processes).
- PLAST first readouts ES@500 (n=100 panel): L3-S11 PER 0.0881
  [0.081,0.098] hitmax 0.01; L4-S11 PER 0.0889 [0.083,0.102] hitmax 0.00;
  real floor 0.1088. Selective (L3) matches joint (L4) on ES acquisition
  at seed 11 so far; DE retention readouts pending in chain.
- Tamil token extraction REAL COMPLETE (CPU fallback, 67m): 84529 tokens,
  receipt COMPLETE, vocab sha d732ab24... Census RET: stop_voiceless 8913,
  lateral 6867, nasal 2606, approximant 1484.
- Tamil multiclass calibration (sentence split, gates AUC>=.90 BA>=.85
  FA_twin<=.05 FA_hull<=.10): stop_voiceless intervocalic CALIBRATED_REAL_ONLY
  at h8-h20 (AUC .995, devBA .98, twinFA .013-.022, hullFA ~0); approximant
  intervocalic CALIBRATED_REAL_ONLY (AUC .982-.986, devBA .94-.95, twinFA
  .027-.044; hull leg None — no hull tokens for this family); lateral
  intervocalic FAIL_REAL all layers (BA .71-.78, AUC .85-.89; matches
  precedent medial-REJECTED); nasal FAIL_REAL (expected-fail control);
  stop_voiced BLOCKED_NO_SOURCE. selected_layer_on_dev: h8 for both
  calibrated cells. Codec RT tier running (ta_rt_audio_capture.py, CPU,
  cap 400, checkpoint sha cdcf1bf1... = ka RT lineage verified).
- Composer LOCO audit BLOCKED (PXZS caches lack h16 vectors; scores only).
  Bilinear composer stays DROPPED. words[] artefacts absent (BLOCKED-absent).

## PLAST gate defect (found live, fixed pre-restart)
- All 6 PLAST TRAIN entries cloned from SEQDEES11R pinned
  UPB_GATE_STAGE=ANCHOR28 (trainer revision r7, Dec-17). Current checkout
  upbn files differ in encoder/schema_v3/train/objective3/acquire3 ->
  upb_guard_gate refused each in <1 min (FAILED x6, readouts BLOCKED).
  No training ran; no GPU-h burned beyond seconds.
- Fix (plast_gate_fix.py, queue backup .bak-plastgate-20261226T222927Z):
  retarget stage to VELDIST8 (registered current stage; KAEJ2AR2 PASS
  under it 2026-12-26T03:47Z) and reset 30 entries to PENDING.
  Cross-revision caveat recorded: SEQDEESR reference = r7 trainer,
  PLAST arms = VELDIST8-revision trainer; arm-vs-arm unaffected,
  L4-vs-SEQDEESR comparison crosses trainer revisions.
- KABIG-D500 (queued after PLAST) started 22:28Z in the gap; PLAST chain
  resumes after D500 PASS.
- Second refusal under VELDIST8: r8 pin also stale (encoder/schema/train
  hashes photograph e58f996; grad_probe3.py extra). Registration fix:
  trainer revision r9 + stage PLAST9 (build_ledger.py, finding S72-12
  PATCHED blocks=[]; ledger consistent 461). Wholesale deploy of the
  rebuilt ledger would break TESTS-REPO evidence (tree_digest recomputed
  79cc46fa vs deployed 64cbbf6e), so the deployed ledger was patched
  surgically (r9_register_deployed.py) preserving final_revision;
  repo<->deployed ledger divergence (deployed 427 findings) recorded as
  separate debt. Gate PLAST9 test on worker: COMPLETE. dgx2 v9/ledger
  mirror pending a safe window. PLAST-L4-S11 TRAIN RUNNING on CUDA from
  22:50Z under PLAST9/r9 (gate.txt verified).
- GEN contract violation (fail-closed, correct): PLAST GEN entries pinned
  eval rev e58f996 (encoder e01aa348) vs training-time sources 0c97d8cf ->
  CONTRACT_VIOLATION rc2, 0 audio. Fix: GEN rev retargeted to the training
  checkout b43db463 (bundle materializes on demand); 12 GEN entries
  retargeted, L4-S11 GEN/SCORE reset. Tamil builder GEN route switched to
  run.sh gen with the same alignment rule.

## Git / CI
- 08d6d66a pushed (plast readout script, Tamil probe tools+tests, reclaim
  receipt). CI run 52012404173 in progress at 21:39Z; previous two runs green.


===== FILE 2 reviews/20261226_night/ka_paired_bootstrap.py lines 1-74 (docstring + gates) =====
#!/usr/bin/env python3
"""Paired sentence-cluster bootstrap + Manski bounds for ka ejective readouts.

Consumes TWO per-token readout dumps (control arm, e.g. FS0 or parent, and
dose arm) scored on the SAME panel, and emits a verdict JSON against the
PREREG_V2 H1 point/CI gates (lab/vel primary; cor exploratory).

Why this file exists: reviews/20261225_phonetic/ka_readout.py emits only
AGGREGATE rates/Wilson CIs -- no per-token rows -- so the preregistered
paired sentence-cluster bootstrap leg (delta CI-lo >= +.20) is not computable
from its receipts (KA_DOSE_READOUT_V1.md; COMPOSITIONAL_DESIGN.md sec.6).
This tool implements that leg for the sec.6 dump format:

  one JSON row per scored token:
    {item_id, sentence_id, checkpoint, arm, gen_seed, prompt_id,
     place (lab/cor/vel), cls (EJ/ASP/VOI), segment, ctx,
     following_vowel, score, thr, aligned (bool), frames}
  plus one row per UNALIGNED item {item_id, sentence_id, aligned: false,
  reason} so coverage denominators are recomputed from rows.

Required fields (fail closed if absent): sentence_id (or item_id), item_id
(or sentence_id), place, cls, score, thr on aligned rows. Optional fields
(segment, ctx, following_vowel, gen_seed, prompt_id) join the token key when
present in BOTH dumps; field-presence parity between dumps is enforced.

Token key: (sentence_id, item_id, place, cls, segment?, ctx?,
following_vowel?, occ) where occ is the 0-based occurrence index of the
preceding tuple within its dump in file order. The two dumps must have
IDENTICAL aligned token-key sets, identical total/aligned/unaligned sentence
sets, and one frozen threshold per place across both dumps. Any mismatch
exits 2 and writes no verdict (fail closed; never silently drop tokens).

Statistics:
  - Point recall/FA per arm/place/cls (hit = score >= thr).
  - Paired sentence-cluster bootstrap: resample sentences (clusters) with
    replacement, all tokens of a sentence together, both arms identically;
    percentile 95% CI for dose recall, control recall, delta, and FA rates.
    --reps must be >= 2000 (default 10000, COMPOSITIONAL_DESIGN sec.6);
    --seed fixed (default 23) and recorded.
  - Manski bounds reuse the semantics of
    reviews/20261226_macwindow/ka_manski_bounds.py exactly: with item
    coverage cov = aligned sentences / total sentences and density
    multiplier s, m = s*n*(1-cov)/cov unaligned tokens are assumed present;
    lo = k/(n+m), hi = (k+m)/(n+m); delta bounds take independent worst
    cases (lo_dose-hi_ctrl, hi_dose-lo_ctrl). s=1 is headline; s in
    {0.5, 1.5, 2} reported as sensitivity. Without a density assumption the
    bounds are vacuous [0,1] -- recorded agents must not read s=1 as
    assumption-free.
  - Generation-domain AUC (EJ scores vs ASP+VOI scores, Mann-Whitney with
    tie-corrected ranks) is DIAGNOSTIC only. The registered AUC/FA_RTASP/
    FA_TTS legs are frozen measurer-validation quantities (PREREG_V2); they
    are evaluated only if supplied via --measurer JSON, else reported
    NOT_SUPPLIED and the place verdict is INCONCLUSIVE (fail closed), never
    PASS. Manski includes-zero is reported, never gated (PREREG_V2 requires
    bounds reported beside every rate, not bounded away from zero).

Gates (PREREG_V2 sec. H1, per place; copied, none weakened):
  recall leg PASS iff dose recall_EJ >= .40 OR (delta >= +.30 AND CI-lo >= +.20)
  measurer legs (when supplied): FA_RTASP pt <= .05 AND CI-up <= .15;
  FA_TTSplain twin pt <= .10; AUC >= .85.
  Place verdict: FAIL if recall leg fails; INCONCLUSIVE if recall passes but
  any measurer leg is NOT_SUPPLIED; PASS only if recall + all measurer legs
  pass. Coronal rows are computed identically but labelled EXPLORATORY and
  never enter the overall verdict. Overall = lab AND vel conjunctively.

Exit codes: 0 = analysis computed (verdict JSON written; read the verdict,
exit 0 does NOT mean gates pass); 2 = rejected input / usage (fail closed).

usage:
  python3 ka_paired_bootstrap.py CTRL_DUMP.jsonl DOSE_DUMP.jsonl \
      [--out verdict.json] [--reps 10000] [--seed 23] \
      [--measurer measurer.json]
numpy + stdlib only.
"""


===== FILE 3 reviews/20261226_night/plast_readout_table.py (full) =====
#!/usr/bin/env python3
"""Aggregate PLAST (and parent/reference) recognition readouts into a table.

Reads every <arm>*_preserve/recognition.json under exp/nc1 for PLAST arms,
DEACQ parents and the SEQDEESR reference; prints per arm: ES PER (CI),
ES hit-max-frames rate, DE PER (CI), DE hit-max-frames rate, floor PERs.
Missing readouts are reported as MISSING, never invented.

usage: plast_readout_table.py [NC1_DIR]
"""
import glob
import json
import os
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/upb-runtime/exp/nc1")
ARMS = ["DEACQ-S11", "DEACQ-S23", "SEQDEESR-S11",
        "PLAST-L4-S11", "PLAST-L3-S11", "PLAST-L1-S11",
        "PLAST-L4-S23", "PLAST-L3-S23", "PLAST-L1-S23"]


def readout(arm, lang):
    hits = glob.glob(os.path.join(
        BASE, "%s%s500-EMA" % (arm, "E" if lang == "es" else "DE"),
        "*_preserve", "recognition.json"))
    if not hits:
        return None
    r = json.load(open(hits[0]))
    v = r.get("by_condition_language", {}).get("upb_true_cfg2|%s" % lang, {})
    fl = r.get("real_speech_floor", {}).get(lang, {})
    return {"per": v.get("per"), "ci": v.get("ci95_utterance_per"),
            "hitmax": v.get("hit_max_frames_rate"),
            "floor": fl.get("per"), "valid": r.get("valid_languages", {}).get(lang)}


def fmt(x, nd=4):
    return "-" if x is None else round(x, nd)


print("%-16s | %-22s | %-22s" % ("ARM", "ES PER [CI] hitmax", "DE PER [CI] hitmax"))
for arm in ARMS:
    es, de = readout(arm, "es"), readout(arm, "de")
    def cell(v):
        if v is None:
            return "MISSING"
        ci = "[%s,%s]" % (fmt(v["ci"][0], 3), fmt(v["ci"][1], 3)) if v["ci"] else "-"
        return "%s %s h=%s" % (fmt(v["per"]), ci, fmt(v["hitmax"], 2))
    print("%-16s | %-22s | %-22s" % (arm, cell(es), cell(de)))


===== FILE 4 reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md (full) =====
# Tamil retroflex joint probe — build + calibration plan (Mac prep, 2026-12-26)

Status: DESIGN ONLY. Zero SSH/network/GPU used to write this. Companion:
`ta_donor_prep.py` (same directory, syntax-checked + synthetic-smoke run
locally; see §6). Sources read in full: `CURRICULUM_DESIGN.md` §1.5/§2/§3.2,
`ARTICULATORY_RECOGNIZER.md` §1.1–1.2/§2/§5, `ka_donor_prep.py`, `ka_gate.py`,
`ka_floor.py`, `ka_probe_extract.py`, `ka_probe_multiclass.py`,
`ka_probe_codec.py`, `docs/datasets/REGISTRY.md` (FLEURS + IndicVoices
records), `docs/dgx.md`, `upbn/phonetics_v2.py` BASES.

**Why this exists.** Tamil retroflex marking probes are VALIDATED on real
speech (ɖ|d .999, ɻ|r .999, ʈ|t medial .991, ɭ|l pooled .938; ɳ|n REJECTED —
`docs/STIT_CAPABILITY_MATRIX.md` §1, SELECTION §3.2) but joint identity is
UNTESTED and the Tamil recogniser floor .479 > .40 is INVALID_EVALUATOR with
0 retroflex phones emitted. Marking ≠ joint (CURRICULUM §3.2). This plan
builds the joint measurer (CPU, 0 GPU-h) that unblocks any future Tamil
retroflex training read; it does not weaken the floor gate.

## 1. Probe design (mirror of ka domain probes, ta instantiation)

Form: **per-family multiclass ridge heads**, not binary pairs — the ka
binary EJ-vs-ASP head learned "−aspirated" (hull FA 0.86–0.93, cross-place
AUC 0.065 inverted); the fix was EJ-vs-{ASP, VOI, HULL} per place
(`ka_probe_multiclass.py` docstring/gates). Tamil analogue, per manner
family (place is the trait under test, so place = the class axis):

| cell | positives (ta real) | same-family plain twins (negatives) | hard negatives | precedent status |
|---|---|---|---|---|
| stop voiceless | ʈ (U+0B9F letter route) | t (U+0BA4) | hull plain t (it/es/cs); other-place stops p/k | ʈ\|t medial .991 validated; pooled REJECTED → per-context cells mandatory |
| stop voiced | ɖ — **no letter-route source** (see §4 blocker B2) | d — no letter either | — | ɖ\|d .999 on ta3 G2P labels; cell BLOCKED until voicing rule receipted |
| approximant | ɻ (U+0BB4) | r (U+0BB0 + U+0BB1, PROVISIONAL collision) | hull r | ɻ\|r .999 validated |
| lateral | ɭ (U+0BB3) | l (U+0BB2) | hull l | ɭ\|l pooled .938 / final validated; medial REJECTED |
| nasal | ɳ (U+0BA3) | n (U+0BA8/U+0BA9, PROVISIONAL collision) | hull n | ɳ\|n REJECTED (pooled+medial) — run as expected-fail control cell, gates below |

- **Joint criterion**: a cell counts JOINT only if (a) retroflex recall at
  the frozen dev threshold, (b) twin FA and hull FA controlled (gates §2),
  AND (c) place identity: retroflex tokens must not be callable as the
  other-place plain stops (ka place-identity-among-ejectives was 99.4%,
  `MEASURER_NOTE.md`). Marking-only passes (a)+(b) without (c) stay
  marking-level claims, never segment identity (NDR-02).
- **Front-end**: pinned `wav2vec2-xlsr-53-espeak-cv-ft` @2c73378 (present
  on workers per `docs/PINS.md`; fingerprint-verify on use). Localization
  by collapsed-ID CTC Viterbi (retroflex→alveolar twin ids; geminate Cː→C),
  label-independent — the recogniser decides *where*, never the class
  (ART §2.3). Hidden-state means over span±1 frame, layers {8,12,16,20}.
  **Primary layer L12** (Tamil precedent: ɖ|d L12 AUC .999), challengers
  8/16/20, lowest-passing-layer rule on dev real speech, selection blind
  to generated cells (ART §5.8). Acoustic feature block as in
  `ka_probe_extract.acoustic_feats` is registered as an arm, not primary
  (1-frame spans made it uninformative for ka: AUC ~0.51–0.72).
- **Contexts**: initial / intervocalic-medial / final cells separately —
  never pooled-blind (ʈ|t pooled REJECTED / medial validated; ʕ|ʁ lesson,
  ART §5.9). Geminate tokens (Cː) are a separate context class; they enter
  stop cells only as their collapsed twin span, flagged in the token JSONL.
- **Splits**: sentence-disjoint filename-hash tri-split (train/dev/test,
  mod-3, ka precedent) on FLEURS ta_in — ceiling **sentence-disjoint
  PROVISIONAL** because FLEURS has no speaker_id (ART §5.1; REGISTRY
  `google_fleurs_upstream` restrictions). True speaker-disjoint cells
  require the speaker-carrying ta3 pool (39 spk) — blocked on B1/B3 (§4);
  if receipted, re-split by speaker id and re-freeze thresholds on real dev.
- **Calibration hygiene**: thresholds/layer from real dev only; generated
  audio never calibrates (ART §5.8). Wrong-label permutation null +
  unseen-word cells via `stit.contrast.validate` per cell (null mean >0.5
  ⇒ cell stays REJECTED regardless of AUC). Coverage + Manski bounds on
  every rate; abstained tokens stay in denominators (ART §5.7).
- **PROVISIONAL-mapping tokens excluded from probe cells**: tokens whose
  letter used a PROVISIONAL mapping (ச s, ந/ன n, ர/ற r, வ ʋ, Grantha
  ஜ/ஸ/ஷ/ஹ) are extracted but tagged `prov=true` and excluded from
  calibration cells until resolved — except r/l/n twins where the twin
  letter itself is provisional (ர/ற, ந/ன): those cells run on the
  CONFIRMED letter only (ல for l; for r: neither letter is CONFIRMED, so
  the ɻ|r cell reports with `twin_route=PROVISIONAL` on its receipt and
  caps at marking-level until B2 resolves it).

## 2. Calibration gates (ka precedent, binding)

Real tier (per cell, per context; `ka_probe_multiclass.py` gates adapted
FA_ASP→FA_twin): **AUC ≥ .90, BA ≥ .85, FA_twin ≤ .05, FA_hull ≤ .10**,
min 20 train/test positives and negatives per subclass else cell SKIPPED-small
(never silently passed). Pooled-across-contexts numbers are descriptive only.

Codec tier (Neon Q1, blocking; `ka_probe_codec.py` docstring, unchanged):
train/threshold on REAL, freeze, test on Mimi round-trip tokens:
**RT AUC-lo95 (utterance bootstrap) ≥ .80, BA ≥ .75, FA_twin ≤ .15**.
Standing warning: ka coronal FAILED here (lo .754, BA .699) while lab/vel
passed — a real-tier pass promotes nothing without the RT leg. RT hull FA
at frozen thresholds is owed in the same run (ka left it open).

Floor leg (unchanged, NOT part of this probe): Tamil PER floor .479 >
.40 INVALID_EVALUATOR stands. Reopen condition (Neon #5): full-utterance
recogniser floor <.25 AND ≥.85 real retroflex recall; only then a PER leg.
This probe calibrates hidden-state joint identity; it never rescues PER.

Passing both tiers on a cell ⇒ that cell's joint probe is CALIBRATED for
real+RT tiers on FLEURS ta_in (sentence-disjoint ceiling stated). Failing
RT ⇒ cell stays marking-level; training reads on generated audio for that
cell remain INCONCLUSIVE (CURRICULUM §1.4 G-measurer).

## 3. Exact worker commands (cpu.sh route, 0 GPU-h)

Coordinator stages first (hash-pinned, symmetric on both workers per
AGENTS rule 11; `$STAGE` = `~/fable-upb-staging` per `docs/dgx.md`):

```
sha256sum ta_donor_prep.py ta_probe_extract.py ta_probe_multiclass.py \
          ta_probe_codec.py rt_audio_capture.py   # record vs local tested hashes
```

Stage `ta_donor_prep.py` + the three probe scripts (generalised from the
ka files; `ta_probe_extract.py`/`ta_probe_multiclass.py`/`ta_probe_codec.py`
do NOT exist yet — building them is this plan's CPU work item W1, §4) under
`$STAGE/ta_prep/`. Then, with `<TA_DIR>` = coordinator-verified FLEURS ta_in
cache dir (TSVs + `audio/<split>/*.wav`; presence check = blocker B3):

```
# 1) donor prep (CPU, seconds-minutes)
$STAGE/cpu.sh $STAGE/ta_prep/ta_donor_prep.py <TA_DIR> $STAGE/ta_prep/out_v1
#    -> ta_donor.jsonl, ta_dev.jsonl, ta_donor.receipt.json (sha256-pinned)

# 2) token extraction, real tier (CPU via cpu.sh; cuda-if-available inside
#    the script is allowed but the launch route stays cpu.sh so the run
#    reports 0 GPU-h; a GPU queue entry is the coordinator's alternative)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_extract.py <TA_DIR> \
    $STAGE/ta_prep/out_v1/ta_donor.receipt.json \
    $STAGE/ta_prep/out_v1/hull_manifest.jsonl \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl

# 3) multiclass calibration, real tier (numpy only)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_multiclass.py \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/probe_multiclass_v1.json

# 4) codec round-trip capture (Mimi encode->decode on worker, ka pattern)
$STAGE/cpu.sh $STAGE/ta_prep/rt_audio_capture.py <TA_DIR> \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/rt_audio/ $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl

# 5) codec-tier validation (frozen real thresholds)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_codec.py \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl \
    $STAGE/ta_prep/out_v1/probe_codec_v1.json
```

Token JSONL schema = ka extractor's (`source, cls, tok, place, ctx, prev,
next, frame0/1`, acoustic features, `h8/h12/h16/h20`, filename/speaker/
gender/split) with ta classes {RET, TWIN, HULLPLAIN} and `prov` flag added.
Read the JSON receipts, not exit codes (AGENTS rule: exit 0 is not a pass).

## 4. Blockers (fail-closed; coordinator-owned checks on worker)

- **B1 licence/source (ta3).** Historical pool `run/ta3` (39 spk, 5.8 h,
  speaker-carrying — the only pool that could give true speaker-disjoint
  cells) has null source/licence in `docs/datasets/REGISTRY.md`
  (SELECTION §3.2 "TODO-COORDINATOR receipt"). Until receipted: FLEURS
  route only, sentence-disjoint ceiling. IndicVoices ta (CC BY gated-auto,
  rev c96f9088…, 422,963 ex spontaneous-majority; _R rev 5f4495c9… 39,292
  read) is the recorded alternative if FLEURS census is too thin — gated
  terms must be pinned at acquisition (REGISTRY gaps field).
- **B2 route (ɖ + PROVISIONAL mappings).** Letter route emits ʈ only; ɖ|d
  cell needs the ta3 G2P voicing rule (worker-side, not in local records)
  receipted by the coordinator — not invented here. Same receipt must
  settle or explicitly accept: ச [s]~[ts], ந/ன and ர/ற collisions, வ
  ʋ~v, ai/au diphthong rows (currently excluded), geminate tt vs tː
  notation (ART §2.2). Until then pool is `CANDIDATE_RULE_EXECUTION_CLEAN`
  at best, never MIT-verified (AGENTS IPA contract).
- **B3 data presence (worker).** REGISTRY `local_locations: none recorded`
  for FLEURS. Coordinator must verify on the assigned worker: FLEURS ta_in
  TSVs+audio in cache, pinned recogniser snapshot 2c73378… (+vocab hash),
  Mimi for RT capture, `cpu.sh` interpreter, ≥100 GB free disk (`docs/dgx.md`).
  None of this was checkable from this Mac (zero SSH by task design).
- **B4 measurer precedent.** ɳ|n REJECTED and ʈ|t pooled REJECTED on ta
  real speech: expect nasal cell to fail and stop cell to pass only
  medially. Gates in §2 are per-context for exactly this reason; a pooled
  pass must not be quoted.

## 5. GPU-h estimate for a first ta screen (ONLY if §2 calibration passes)

Estimate class, not measured (CURRICULUM §1.5 T5 rule). Precedent:
in-hull access ~100 steps (DE PER@100, contrast@500); ka screen charged
~1.3 h train + 0.3 h gen for doses to 1000 (SELECTION §3.1, D3a-calibrated).
Retroflex bases are in-hull via hi labels (ATLAS §5: ʈ 1758 ɖ 697 ɳ 559 ʂ
354 unique in Mixed23), so a first screen mirrors the ka dose pattern:

- one 500-step donor run, saves at 100/250/500, + matched FS0-analog
  control at matched steps/pool/seed/parent (CURRICULUM §2.2.6);
- generation + joint-probe readout on the ta panel per save.

Charged estimate: **≈2–4 GPU-h total for the screen incl. control**
(~1.3 h train per arm + ~0.9 h generation/readout across three saves,
both arms). Realised metered time will be lower (ka realised loop
~0.25 GPU-h at matched doses); quote the charged band until
`acquisition_cost` records this series. Replay minima (§2.2.5 of
CURRICULUM) precondition applies before queueing; 380 GPU-h ceiling
unchanged. If calibration (§2) does not pass, GPU-h = 0 and training
stays blocked-on-measurer.

## 6. Local verification of the companion script

`python3 -m py_compile ta_donor_prep.py` → SYNTAX_OK. Synthetic smoke on a
tiny fake FLEURS dir (stdlib-`wave` wavs, 5 rows incl. diphthong-excluded
and geminate cases) in `/tmp/ta_smoke.fG5Pn3`: donor {'kept': 2,
'provisional_rows': 2, 'unmapped_excluded': 1} census {ʈ:1, r:1, l:1};
dev census {t:1, ɻ:1, ɳ:1}; வணக்கம் → `ʋ a ɳ a kː a m` (geminate kː after
fix); receipt keys match ka schema + `transliteration`/`limitations`.
Smoke proves wiring only — no real Tamil audio was touched.

## NOT verified

- FLEURS ta_in presence, layout, or census on either worker (zero SSH);
  per-config ta_in hours/speakers (REGISTRY: not stated; ~2,100–3,400
  train examples per config is the recorded band).
- ta3 pool source/licence, its G2P voicing rule, and speaker metadata
  quality (registry null; coordinator receipt owed, B1/B2).
- Any probe number on real speech: §2 gates are ka-precedent targets, not
  ta measurements. Tamil L12 precedent cells (matrix §1) are quoted from
  records, not re-derived here.
- Recogniser snapshot hash / Mimi availability on workers (B3 checks).
- Whether letter-route ʈ spans localise cleanly under collapsed IDs
  (extraction run W1 will show; unmapped-span rate is a §3.2 output).
- GPU-h figure in §5 (labelled estimate by precedent, not metered).

*Paths: `reviews/20261226_night/ta_prep/ta_donor_prep.py`,
`reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md`.*


===== END OF INPUT. Files inlined above, in order: FILE 1 reviews/20261226_night/NIGHT_NOTES.md (full); FILE 2 reviews/20261226_night/ka_paired_bootstrap.py lines 1-74 (docstring + gates); FILE 3 reviews/20261226_night/plast_readout_table.py (full); FILE 4 reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md (full) (4 files) =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count.
