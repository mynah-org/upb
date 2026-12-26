You are an independent ML/scientific co-reviewer. Read-only review: do not edit files, do not run commands, do not launch jobs. Confirm receipt by echoing END OF INPUT marker and file count in your first line.

=== FILE 1: PREREG_V3_ARMITIGATION.md ===
# Preregistration v3 amendment — AR replay-protection arm (2026-12-26, revised pre-training)

Written BEFORE any training of this arm. Gates from PREREG_V2 /
DRAFT §4-5 copied unchanged. This amendment corrects its own first
draft (same evening, pre-training): the v2-frozen replay pool
(`replay_pvdeespt_trim.jsonl`, "identical to D3a") contains ZERO
Arabic rows (verified 2026-12-26: 3021 rows over sw/it/cs/pt/de/hi/
en/yo/es/xh). The registered H2 retention legs therefore ran with
no AR replay protection at all, while FS0 (same pool, no donor)
left AR at parent level — donor training without AR anchoring
degrades AR realization dose-dependently (S72-07).

## Hypothesis

AR degradation is an anchoring failure, not dilution of existing
AR replay (there was none) and not pure continuation drift (FS0
intact). Appending AR replay rows (disjoint from the AR retention
panel) to the identical pool restores AR protection at D1000 while
preserving ka ejective gains. Falsifier: AR stays degraded under
AR-protected replay (inherent donor/content conflict), or ka
recall collapses when AR rows enter the pool (share tradeoff).

## Arms (matched pair, single seed 23)

- Parent: SEQSTEP5D3AAR-S23/checkpoint_003000.pt (identical).
- Recipe: identical to KAEJ1 otherwise (VELDIST8, donor-share .25
  for KAEJ2; FS0-analog donor-share 0 for KAEJ2FS0; anchor-vel 1.0 /
  anchor-eos .01; steps 1000; saves 100/250/500/1000 for KAEJ2;
  FS0 saves 1000 only is NOT sufficient — matched saves
  100/250/500/1000 for both, --no-initial-save).
- Replay manifest (new): pvdeespt_trim (3021 rows) + AR train subset
  (deterministic stride sample of ar_train_full_written.jsonl,
  ~360 rows, receipted with sha256/counts; rows disjoint from
  ar_donor/dev.jsonl panel by construction — train file only).
  --replay-languages adds ar. Max-replay-rows 4000 unchanged.
- Donor: staging-ka1/ka_donor.jsonl + receipt (identical, KAEJ2 only).
- Run names: KAEJ2AR2-S23 (donor), KAEJ2FS0AR-S23 (control).

## Readouts and gates (D1000 checkpoints)

- ka panel (ka_panel.jsonl, frozen probes): lab/vel EJ recall
  (v2 leg >= .40 each) + ASP/VOI FA.
- AR panel (ar_donor/dev, seed 11): paired collapse-PER vs parent.
- Mitigation PASS form: AR median dPER <= +.01 (vs +.062 unmitigated,
  S72-07) AND lab+vel EJ recall >= .40 AND gen ASP-FA <= .10 AND
  FS0AR AR median dPER <= +.01 (control sanity).
- Falsifiers: AR recovers, ka recall < .40 (Pareto tradeoff —
  report honestly, no promotion language); AR unchanged (conflict
  hypothesis); FS0AR degrades (pool change itself harmful).

## Envelope

2 trainings ~1.2 GPU-h + ka/AR generations for 2 arms ~0.3 GPU-h;
CPU readouts. Formal budget at preregistration: 224.022/380 used,
155.97 remaining. New screen arm, not seed 2; H2 registered form
still NOT TESTED by this amendment (500-item dual-bulk panels
remain the promotion-path requirement).

=== FILE 2: KA_DOSE_READOUT_V1.md ===
# Georgian ejective screen — dose readout v1 (2026-12-26)

Instrument: frozen per-place domain-adapted probes (lab/cor v1
RT-positives; vel v2 real+RT-positives; negatives RT ASP/VOI + TTS-PT
plain), prereg v2 primary contexts (intervocalic+initial), letter-route
IPA panel `ka_panel.jsonl` (prompt≠target; single pseudo-speaker
female_dev). All doses share the same 57/100 aligned items
(alignment coverage 0.57 at every dose — readout extractor bound;
token counts identical per class across doses, paired comparison).

## Dose curve (EJ recall; ASP/VOI false-alarm rates in ka generations)

| dose | lab EJ (n=16) | lab ASP-FA | lab VOI-FA | vel EJ (n=14) | vel ASP-FA | vel VOI-FA | cor EJ* (n=30) | cor ASP-FA |
|---|---|---|---|---|---|---|---|---|
| parent (D3a) | .062 | .077 | .040 | .143 | .508 | .036 | .567 | .341 |
| D100 | .125 | .192 | .000 | .286 | .079 | .000 | .167 | .182 |
| D250 | .375 | .038 | .020 | .071 | .063 | .018 | .333 | .182 |
| D500 | .375 | .038 | .007 | .286 | .032 | .018 | .600 | .068 |
| D1000 | .625 | .077 | .000 | .500 | .016 | .000 | .733 | .182 |

*coronal exploratory (codec-tier measurer below gates).

Receipts: `readout_{parent,d100,d250,d500,d1000}_v1.json` (KAEG/ on
dgx1; copies in this directory).

## Gate reading (prereg v2 §H1, per place)

- Recall leg (≥.40): lab passes at D1000 (.625); vel passes at D1000
  (.500). D250/D500 point recalls (.375 lab) below .40; Δ-vs-parent
  point +.31 but the preregistered Δ leg is vs FS0 with
  sentence-cluster bootstrap CI-lo ≥ +.20 — not yet computable
  (FS0R generations queued 2026-12-26; ka_readout reports Wilson
  per-rate CIs only, n=14–16 tokens → Δ CIs wide regardless).
- FA legs (measurer-side, frozen at validation): RT-ASP tier lab/vel
  pass; TTS-plain FA lab .02 / vel .00 ≤ .10 ✓. Generation-domain
  ASP-FA at D1000: lab .077, vel .016 — both ≤ .10.
- Notable: parent velar ASP-FA .508 (aspiration shortcut realized in
  ka generations by the untrained parent) collapses to ≤.08 from
  D100 onward — ka training first teaches *not* to realize plain
  aspirated velars as ejectives, then ejective recall rises.
- STOP-flat: not triggered (recall rises 250→1000 at both places).

## FS0 continuation control (added 2026-12-26)

FS0 = same parent/recipe/seed with replay only (no ka donor), same
doses (`readout_fs0_d{100,250,500,1000}_v1.json`):

| dose | lab EJ donor | lab EJ FS0 | Δlab | vel EJ donor | vel EJ FS0 | Δvel | vel ASP-FA FS0 |
|---|---|---|---|---|---|---|---|
| 100 | .125 | .188 | −.063 | .286 | .214 | +.071 | .365 |
| 250 | .375 | .062 | +.312 | .071 | .071 | .000 | .349 |
| 500 | .375 | .125 | +.250 | .286 | .000 | +.286 | .413 |
| 1000 | .625 | .188 | +.437 | .500 | .071 | +.429 | .429 |

At D1000 both Δ points ≥ +.30 (preregistered point threshold met);
the CI-lo ≥ +.20 leg is NOT established: token counts are 14–16 per
place, Wilson CIs overlap, and ka_readout does not compute the
paired sentence-cluster bootstrap the prereg specifies. Unpaired
token-level Fisher exact tests on the receipted counts give
p = .029 (lab, 10/16 vs 3/16) and p = .033 (vel, 7/14 vs 1/14) —
supporting donor-specificity at token level, without substituting
for the registered cluster-bootstrap leg. Velar
ASP-FA: FS0 stays at parent level (.35–.43) at every dose while
donor training suppresses it to ≤.08 — the descriptor-suppression
effect is donor-attributable, not continuation drift.

## Retention / EOS / replay-FA diagnostic legs (100-item panels)

Paired vs parent (D3a) on identical items/seeds; collapse-PER via
pinned recognizer (`retention_{pt,ar,de,es}_v1.json`); EOS bands from
eval records (proxy, not content). These are 100-item diagnostics,
NOT the preregistered §62 dual-bulk H2 form (DE500/ES500/PT500/AR500/
PV500 conjunctive) — H2 verdict remains NOT TESTED in registered form.

| panel | parent PER | D1000 PER (Δ err / ref) | FS0 PER | EOS caps |
|---|---|---|---|---|
| PT100 | .3004 | .3034 (+37/12512, median Δ 0) | .3014 | 0 all arms |
| DE100 | .1412 | .1372 (−44/10827, median Δ 0) | .1314 | ≤.01 |
| ES100 | .0905 | .0900 (−6/11431, median Δ 0) | .0915 | ≤.01 |
| AR100 | .3132 | .3905 (**+306/3956, median Δ +.062**) | .3076 | 0 all arms |

PT/DE/ES retention is intact at D1000 by this measure; AR degrades
donor-specifically (FS0 = parent), i.e. retroactive interference
localized to Arabic. AR dose curve (paired median ΔPER vs parent,
`retention_ar_doses_v1.json`): D250 +.022 (err 1239→1327), D500
+.042 (→1486), D1000 +.062 (→1545), FS0 .000 — monotone in donor
dose, present already at D250. Dose tradeoff at lab (primary):
D250 EJ .375 with AR ΔPER +.022 vs D1000 EJ .625 with AR ΔPER +.062.
PV panel and AR q|k + ʕ|ħ contrast legs outstanding. Error
decomposition by reference class (`ar_confusion_v1.json`; totals
cross-match the PER error counts 1239/1545/1217 exactly): parent ->
D1000 errors VOWEL 348->412 (+64), STOP 84->124 (+40, ʔ deletions
44->61), PHAR 80->108 (+28, ʕ deletions 17->27), UVULAR 78->89 (+11,
q->k 35->47), FRIC 27->38 (+11), EMPHATIC 16->16 (0), LIQ 153->145,
INS 152->133. The interference is broad (vowels dominate), not a
pharyngeal-space collision story; emphatic realization is untouched
at D1000.

Replay-stop FA (frozen probes on generated plain stops,
`replayfa_*_v1.json`): PT PLAIN FA at D1000 lab .017 / cor .005 /
vel .004 (parent .011/.015/.000; FS0 ≤.030) — no donor-driven
increase. DE PLAIN FA cor: parent .184, D1000 .143, FS0 .245
(n=49) — no increase; DE ASP tokens absent in primary contexts of
this panel's IPA. ES PLAIN FA: parent lab .164/cor .225/vel .037,
D1000 .148/.174/.041, FS0 .139/.188/.017 — ES baseline FA is
probe-domain bias, not donor-driven (D1000 ≤ parent).

EOS guardrail (diagnostic): no cap breach at D1000 on any panel
(cap rates 0–.01, all arms); duration-ratio medians unchanged
(PT .886→.903, DE .841→.830, ES .812→.814, AR .848→.848).

## Not yet measured (prereg legs outstanding)

- Δ-vs-FS0 CI-lo leg (paired bootstrap) — point Δ met at D1000 only.
- H2 registered form (§62 dual-bulk, 500-item panels, PV, AR contrast
  legs, frozen anchors) — NOT TESTED; diagnostics suggest AR-specific
  retention risk at D1000 to resolve before any seed-2 design.
- H2 retention panels (DE/ES/PT/AR/PV vs parent), EOS guardrail per
  dose, replay-stop FA leg (ES/PT plain, DE aspirated).
- Manski worst-case bounds over the 43% unaligned items; single
  pseudo-speaker panel; letter-route IPA (not MIT frontend).

## Interim reading

At marking level and within this instrument's limits, 1000 steps of
Georgian donor training with verified replay produces ejective
realizations at labial and velar places that the untrained parent
does not (recall .625/.500 vs .062/.143), with false-alarm rates
staying low. This is a screen result only: it promotes nothing,
authorizes no second seed until H2 + FS0 legs are measured, and
supports no language-acquisition claim beyond the two primary places
in this panel/speaker scope.

=== QUESTION ===
Context: UPB continual-learning screen. Georgian ejective donor training (1000 steps, donor-share .25) from a multilingual parent produced labial/velar ejective recall .625/.500 (parent .062/.143) measured by frozen probes, but Arabic retention PER degraded dose-dependently (paired median dPER +.022/+.042/+.062 at 250/500/1000 steps) while PT/DE/ES stayed intact and a replay-only continuation control left Arabic unchanged. The v2-frozen replay pool contains ZERO Arabic rows ("identical to D3a" pool), although Arabic retention was a registered leg.

Proposed next arm (file 1): identical recipe/D1000, replay pool += ~360 Arabic train rows (panel-disjoint), matched FS0 control with same pool. PASS form: AR median dPER <= +.01 AND ka recall >= .40 both places.

Review asks:
1. Is the anchoring hypothesis the best explanation vs alternatives (donor gradient interference on shared vowel/stop realization, catastrophic drift specific to donor present, recognizer-domain artifact of AR generations after ka training)?
2. Is AR rows appended (360/3381 ~11%) the right dose, or should share be larger/smaller? Any confound from AR rows also being in parent's original training distribution (replay of train rows the parent already saw)?
3. Are the gates discriminating? What failure mode would falsely PASS (e.g. AR panel memorization through train-row proximity)?
4. Anything missing: exposure accounting, seed, checkpoint selection, EOS legs?
Classify measured facts vs hypotheses. End with a clear verdict: PROCEED / PROCEED WITH CHANGES / HOLD, with reasons.
END OF INPUT
