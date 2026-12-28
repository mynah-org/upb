# Retrospective audit — historical UPB EOS / temporal negatives

Date: 2026-12-29. Mac-only, read-only synthesis of this repository's receipts.
No SSH, no GPU, no worker contact, no new measurement. Historical receipts are
untouched; every correction lives in this directory (`NEGATIVES_AUDIT.md` +
`negatives.json`, machine-readable mirror with the same ids).

Companion syntheses read in full: `reviews/20261228_eos/EOS_EVIDENCE_MAP.md`
(23-mechanism map), `reviews/20261228_eos/EOS_CANDIDATE_MECHANISMS.md`,
`reviews/20261226_macwindow/EOS_TAXONOMY.md`, `reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md`,
`reviews/20261228_eos2/attention/ATTENTION_AUDIT.md`,
`reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md`, the audit ledger
(`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, S60–S74), `FINDINGS.md`,
`STATE.md`, `PLAN.md` §13.41–13.43, `docs/SUPERVISED_TRACK.md` §§14/19/23/28/43/60–71b.
Where the evidence map and a primary receipt disagree, the receipt wins and the
disagreement is noted. Two such corrections applied here: the TF residual-screen
JSON does exist in this checkout and was read directly (map §9 said otherwise),
and CFG decoupling §23 was executed (Stage 1 + Stage 2 readouts exist; see NEG-32).

Naming guard: historical **probe-M1 / M3** (S72-01, S72-05/08) are not the planned
**M0/M1/M2 of PLAN §13.43** (EOS-1 on-manifold feedback, EOS-2 factorised heads).
Below, planned items are always written "planned M1 (§13.43)" / "planned M2 (§13.43)".

## 0. Verdict in one paragraph

The frozen-state serving-monitor route is genuinely closed in its preregistered
forms (G1 margin 0.0, G2b 0.639, probe-M1 I-a AUC 0.29–0.52, E6 linear-z null,
top-head ablation shift 0) — these are valid negatives of tested *forms*, and
jointly they close *frozen readouts on D3A3000-class checkpoints*, never
backbone-adapted induction (Level II), which has never been run. The TF mechanism
reading (content-plan × acoustic-end, pure timer and pure progress×silence both
rejected) is valid within the TF regime only; its DELETE probe family and the
Part-A free-run trigger built on the §69 measurer are measurement-invalid.
The premature-truncation premise is dead family-wide on PT+AR (suppression
oracles 0/18 + 0/30); every "stop later" intervention aimed at it is moot.
Three historical items earn reruns — all CPU-first premise repairs that must
precede the planned S0/M0/M1/M2 GPU spend (§5). Everything else that looks like
a candidate rerun was either executed and validly falsified, never executed for
a recorded reason that still holds, or already superseded by a supported form.

## 1. How to read the classifications

- **VALID NEGATIVE** — the tested form was executed correctly, gates were
  pre-registered or measurement is decisive, and the form is dead. Subtype in
  the JSON (`scope`): `falsified_form` vs `falsified_family`.
- **VALID WITH LIMITED SCOPE** — a real measurement (positive or negative) whose
  licence stops at the tested checkpoint / panel / regime / recipe.
- **INCONCLUSIVE** — the locked rule fired no branch (intervals contain the
  null, underpowered cell, or calibration gate failed first). Not evidence of
  absence.
- **INVALID IMPLEMENTATION** — the run did not do what its label claims
  (wrong replay, wrong checkpoint, silent substitution, refused design
  executed differently). Recovered artifacts, where they exist, are noted.
- **INVALID MEASUREMENT** — the instrument or its interpretation was defective
  (Viterbi state encoding, duration bands as content rates, uncalibrated
  recogniser, replay-as-serving-selector). The underlying quantity is unknown,
  not negative.
- **NOT ACTUALLY EXECUTED** — design-only, gated off, refused as written, or
  absent from the record. An untested form is not a falsified form.
- **REPLICATION WARRANTED** — exactly three items (§5), each with a concrete
  defect or new evidence, a redesigned causal test, and a reason to precede
  the planned §13.43 GPU order.

Every row carries receipt citations. A row whose decisive receipt could not be
read in this checkout is marked UNVERIFIED-in-part in §6 (numbers then rest on
`FINDINGS.md`/`STATE.md` transcription, which is itself cited).

## 2. Defect-class accounting (where each known class bites)

| Defect class | Instances in this audit | Disposition |
|---|---|---|
| Replay-language filtering / stale launcher | SEQ46-01 (DE slice silently excluded, §37 verdict invalid), SEQ46-02 (dgx2 hard-coded r9pool7s; SEQDIST-S23/SEQZ1 misattributed), S74-01 (TAMIL1 zero-AR pool, research-only) | NEG-37 INVALID IMPLEMENTATION. Matched PV-only comparisons survive with reduced scope; §37 "capability replay falsified" must never be cited. |
| Viterbi-state misinterpretation (S69-04) | §69/69b/69c span contrasts + Part-A final-phone test (`s == 2*j+1` vs phone-index path; 1816/3621 empty spans by construction) | NEG-16/NEG-15 INVALID MEASUREMENT. Reasons superseded; §68 untouched; D1 fix-only rerun already repaired the sweep (AUC 0.53–0.58 → 0.93–0.96, empty spans 1816 → 0). |
| Wrong checkpoint / encoder-bundle mismatch | S62-04 (endpoint GENs ran ckpt2000 on 3000-step trains; byte-identical duplication), S74-06 D1/D2 clone defects (silent substitution measured parent; env-vs-positional bundle rev conflict) | NEG-44 INVALID IMPLEMENTATION (first-pass). Corrected @3000 / R2 / R4 reruns PASS with contract checks; `clone_guard.py` now guards pre-queue (PATCHED, worker redeploy owed — guard absence does not retroactively validate first passes). |
| Silent clone substitution failures | Same S74-06 D1 class; S61-01 `--save-every` scalar-vs-list (missing curve checkpoints, endpoints unaffected) | NEG-44. No EOS verdict rested on a substituted artifact after recovery; any citation of first-pass Gate-1 numbers is invalid. |
| Evaluation wrapper / manifest inconsistencies | S61-02 (`result.json` vs `results.json` queue labels), S74-06 interp wrapper INCONCLUSIVE on complete artifacts, S64-01 TF arming assumptions (all fail-closed pre-science), S62-01/02/03 queue/launcher incidents | NEG-44 sub-notes. Labels invalid, artifacts valid; harvests were read from output files. No EOS negative below rests on a wrapper label alone. |
| Confounded controls | FREEZE_TRUNC collinearity (S69-02 corrigendum), D4 nominal-step alignment, probe-M1 warp-MAE clock collinearity (correctly unused), variant-(a) deranged cells expected-null, AR presence+anchor joint change, T3 donor-seconds, ST2 worker confound in design | Handled per row (§3). The FREEZE_TRUNC overclaim was withdrawn and replaced by discriminating cells (§71b); D4 confound resolved by content-aligned curves; remaining confounds bound scope, they do not flip verdicts. |
| Invalid instrument calibration | PT pt-BR head on pt-PT battery (VAL PER 0.367 > 0.30 gate; DROP_LAST1 FC 0.827), ST1 Step-A estimate (rejects ~half of complete Kabyle), `internal_del` near chance, `p_complete` conjunctive legs, duration-ratio bands | NEG-07 (refused for this reason), NEG-26/27, NEG-45. Lock failures are valid negatives *for those instruments*; the underlying model quantities (PT finals, internal omissions) remain INCONCLUSIVE. |
| Insufficient power / missing held-out coverage | H1 §67 (PV n=85, PT n=31, 1 seed), E4 (2 judged items), prompt-transfer (n=12 rows / ~7 texts), KAVEL-velar pattern (n=17→34), G2a (no AR panel provided) | NEG-10, NEG-12, NEG-47 INCONCLUSIVE; NEG-31 replication warrant precisely because coverage is missing, not because a negative was weak. |

A recurring bookkeeping rule follows: **prevention ≠ causation ≠ cure**
(trimming NEG-09/10/11), **graft ≠ freeze** (NEG-33/34), **information ≠
controller** (NEG-18/24), **TF capacity ≠ free-run reliability** (NEG-13/29/30),
**screening statistic ≠ serving selector** (NEG-04/05). Most historical
overclaims in this record are one of these five collapses.

## 3. Verdict table

Polarity: "neg." = the tested claim died; "pos." = supported within scope.
Full decisive evidence per row is in §4; the JSON carries machine-readable fields.

| ID | Experiment (form tested) | Classification | Scope / subtype |
|---|---|---|---|
| NEG-01 | D1 EOS-head refit, universal form (Mixed21 + §43 replications) | VALID NEGATIVE | falsified_form; narrow tool survives |
| NEG-02 | §28 parent-anchored EOS-logit matching as cure (λ 0.0012/0.01/0.03) | VALID NEGATIVE | falsified_form (operating point) |
| NEG-03 | Velocity/z anchoring as retention (SEQDIST family) | VALID WITH LIMITED SCOPE | pos. partial at λ=1; EOS-cure claim never licensed |
| NEG-04 | Lead-A threshold rescue (Δb −1/−2) + head/backbone graft locus | VALID WITH LIMITED SCOPE | symptomatic pos.; locus = backbone |
| NEG-05 | Global bias/threshold cure for PV late (Δb ∈ [−4,+4]) | VALID NEGATIVE | falsified_form |
| NEG-06 | EOS-suppression oracle PT+AR (delay-to-recover-content) | VALID NEGATIVE | falsified_family (premature side, PT+AR) |
| NEG-07 | ST1 inference-threshold shortening, v1 as written | NOT ACTUALLY EXECUTED | refused at review (circular calibration) |
| NEG-08 | ST2 trimmed-targets repair, v1 as written (Dec-13) | NOT ACTUALLY EXECUTED | refused at review; successor forms are NEG-09/10 |
| NEG-09 | Prevention trimming SEQTRIM/TRIM25P (DE→ES→PT chain) | VALID WITH LIMITED SCOPE | pos. Type-A caps, that recipe |
| NEG-10 | H1-as-fix §67 sb-trimmed replay (1000 steps, 1 seed) | INCONCLUSIVE | locked rule, no branch fired |
| NEG-11 | TRIM-S23 §44 two-seed reading | INVALID IMPLEMENTATION | donor-only trimmed; verdict INCONCLUSIVE |
| NEG-12 | E4 duration-weighted PT replay (T3 41%→66%) | INCONCLUSIVE | proxy endpoint retired; 2 items |
| NEG-13 | TF mechanism series §66/§71/§71b (FREEZE/SILENCE/RATE_SLOW/TRUNC_ONLY) | VALID WITH LIMITED SCOPE | TF regime only; joint reading §71b+corrigendum |
| NEG-14 | DELETE / DELETE_ABS clock probes | INVALID MEASUREMENT | retired instrument (derailment) |
| NEG-15 | Part-A free-run decomposition trigger (S69-04) | REPLICATION WARRANTED (R1) | historical: INVALID MEASUREMENT |
| NEG-16 | §69/69b/69c acoustic leg as-run (+ D1 fix-only repair) | INVALID MEASUREMENT | superseded reasons; steered leg still INCONCLUSIVE after fix |
| NEG-17 | Probe-M1 explicit cursor, Level I-a (PT+DE linear+MLP) | VALID NEGATIVE | falsified_form (frozen D3A3000) |
| NEG-18 | Variant-(a) frozen p̂/m̂ two-channel head | VALID WITH LIMITED SCOPE | information yes (full mismatch); controller no |
| NEG-19 | E6 linear remaining-content probe on z | VALID NEGATIVE | falsified_form (linear-z) |
| NEG-20 | D4 head-averaged attention aggregate | VALID WITH LIMITED SCOPE | descriptive null for aggregate statistic |
| NEG-21 | ABL-TERM candidate-head ablation (L0H5/L1H13/L21H13/L0H6/L11H13/L1H9) | VALID NEGATIVE | falsified_form (TF steering); SHIFT-END untested |
| NEG-22 | scan384 all-head terminal-attention scan | VALID WITH LIMITED SCOPE | distributed signal; serving use INCONCLUSIVE |
| NEG-23 | tf_attn capture parity (97/100 cross-instrument) | VALID WITH LIMITED SCOPE | within-instrument comparisons stand |
| NEG-24 | M3 emission premise word→phone + RT→GEN transfer | VALID WITH LIMITED SCOPE | RT phone premise pos.; RT→GEN form neg. |
| NEG-25 | M3 soft-DP likelihood + discriminative completeness head (0.720) | REPLICATION WARRANTED (R3) | historical: VALID NEGATIVE (tested forms) |
| NEG-26 | ES `p_complete` battery-v4 conjunctive lock | VALID NEGATIVE | falsified_form (lock); tail/extra legs stand |
| NEG-27 | D2/D2B PT battery + pt-BR native head | INVALID MEASUREMENT | dialect confound; PT finals uncertifiable |
| NEG-28 | Residual screen G1 free-run (S74-05, FREECAP27) | VALID NEGATIVE | falsified_form (frozen serving monitor, PT) |
| NEG-29 | Residual TF diagnostic (margin FAIL, AUC 1.000) | VALID NEGATIVE | falsified_form (no plan lift over Z) |
| NEG-30 | Residual G2b TF→free carried diagnostic (S74-08) | VALID NEGATIVE | falsified_form (TF readout transfer) |
| NEG-31 | Residual G2a PT→AR transfer | REPLICATION WARRANTED (R2) | historical: NOT ACTUALLY EXECUTED |
| NEG-32 | CFG flow/EOS decoupling §23 Stage 1+2 (incl. C15E2) | VALID NEGATIVE | falsified_form (acceptance); hybrid mechanism scoped |
| NEG-33 | Post-training grafts as locus evidence (head inert / backbone transfers) | VALID WITH LIMITED SCOPE | locus only; never licenses a freeze claim |
| NEG-34 | Training-time freeze/scope rescues (SEQENC, LRBB03, BB-INTERP, encoder-only phase) | VALID NEGATIVE | falsified_forms (rescue claims); encoder-only phase INCONCLUSIVE sub-verdict |
| NEG-35 | LoRA/table frozen-backbone line (Mixed23 era) | VALID WITH LIMITED SCOPE | per-phone ACCESS vs ACQUISITION; frozen-head EOS trap |
| NEG-36 | PLAST L1/L3/L4 scopes (DE→ES, both seeds) | VALID WITH LIMITED SCOPE | L1-insufficient form neg.; adoption gate not met |
| NEG-37 | SEQ46-01/02 replay defects + TAMIL1 zero-AR (S74-01) | INVALID IMPLEMENTATION | §37 verdict invalid; TAMIL1 research-only |
| NEG-38 | AR replay-protection mitigation (S72-10, +360 AR rows) | VALID WITH LIMITED SCOPE | AR leg pos.; Pareto fail; presence/anchor confounded |
| NEG-39 | words[] temporal supervision readiness | NOT ACTUALLY EXECUTED | training arms gated/dropped; rejoin form neg. |
| NEG-40 | Historical detached-twin term → stopping attribution | VALID WITH LIMITED SCOPE | twin not the stopping cause (phonetic twin, not EOS twin) |
| NEG-41 | EOS Stop-Gradient Twin (P2) | NOT ACTUALLY EXECUTED | design only; subsumed as twin control arm |
| NEG-42 | NeuTTS-FSM / AVP-FSM native event tokens | NOT ACTUALLY EXECUTED | UPB form never run; Duplex analogue cross-project |
| NEG-43 | Recurrent in-loop temporal state (Candidate B) | NOT ACTUALLY EXECUTED | rejected as specified; premise weakened by G1 |
| NEG-44 | Clone/bundle/wrapper integrity incidents (S62-04, S74-06, S61-02, S64-01) | INVALID IMPLEMENTATION | first passes invalid; recovered artifacts valid |
| NEG-45 | Internal-omission rate (any panel) | INCONCLUSIVE | no locked instrument exists |
| NEG-46 | M2b cap forensics (63/66 silent tail) | VALID WITH LIMITED SCOPE | energy estimate, conditional on cap |
| NEG-47 | Prompt rhythm transfer (rate r≈−0.19 vs F0 r=0.82) | VALID WITH LIMITED SCOPE | descriptive n=12/~7 texts; precise rate null INCONCLUSIVE |

## 4. Decisive evidence per family

### 4.1 Calibration family — refits, anchors, thresholds (NEG-01…05)

**NEG-01 D1 head refit (VALID NEGATIVE, universal form).** Refit of only the linear
`out_eos` head on the checkpoint's own free-running states eliminates PV caps on
B3@500 (10→0) and PTACQ in-regime (12→0; unseen-language FR breaks +0.13), T3C2
5→0 — but harms healthy DEACQ (+0.04 PER), and the tool's own validate FAILs on
SEQDIST-S11 (proven premature harm pv11/de11, no export) and SEQSTEP4AR-S23
(pooled refit Δgood ≤ 0 every regime). A single head trades regimes; the
universal cure is dead, the diagnose-first EXPERIMENTAL tool survives per
checkpoint (`experiments/prosody/eos_repair.py`, APPROVE-FOR-EXPERIMENTAL-USE
after independent review; `FINDINGS.md` D1 block; `docs/SUPERVISED_TRACK.md` §43;
`reviews/20261226_archwindow/PLASTICITY_DESIGN.md` §1.1). Defect accounting:
none — this is a correct execution with a negative universal verdict. It does
not falsify per-regime refits, and it does not create a progress variable.

**NEG-02 §28 EOS anchoring as cure (VALID NEGATIVE, operating point).**
Parent-anchored EOS-logit matching (λ dose-response in seed 11: 0.0012→10 caps,
0.01→4, 0.03→1 vs B3 10, p=0.0156, TF GT drift −67% MSE) failed seed-23
replication (13 vs 1, p=0.000977). Single-seed rescues are inadmissible
(`EOS_TAXONOMY.md` §3.1 rule 5; `FINDINGS.md` Lead A §12; `docs/SUPERVISED_TRACK.md` §28).
The family is not dead as a *retention term* (NEG-03 carries λ_eos=0.01 in the
protection contract), but as an EOS operating-point cure the tested form is dead.

**NEG-03 Velocity anchoring (VALID WITH LIMITED SCOPE).** λ_vel=1 cuts DE
retention loss (−0.0226 CI<0 s11; −0.0184 s23 clean; ≈0 residual with
DE-inclusive replay), λ=2 stalls, unconditional-branch null stalls, clean
anchor_z add-on stalls (`FINDINGS.md` Night-6; SEQDIST2 readout in
`docs/SUPERVISED_TRACK.md`). EOS-relevant limits, verified in source
(`EOS_TAXONOMY.md` §3.0): anchors act on replay rows only, EOS/z conditioned-pass
only (guided combination unanchored), TF-matched so only a proxy for free-run
retention. No EOS-cure claim was ever licensed by these arms.

**NEG-04 Lead-A threshold rescue + locus (VALID WITH LIMITED SCOPE).**
Bias-equivalent shifts −1/−2 monotonically rescue PV500 clean-ending caps at
both seeds (4→2→1, 6→3→1) at zero measured PER cost, FR guard clean; cap items
stretch (median 125 vs 84 frames), they do not un-stall a cursor
(`reviews/20261221_trackc_review/export/reviews/20261215_research/E1_DB_SCAN_20261216.md`;
`FINDINGS.md` Lead A). Transplants: head/encoder grafts inert both directions;
backbone grafts transfer polarity cleanly (BB1 10→1, BB2 2→12, PER clean) —
locus = transformer backbone despite head weights barely moving (rel-delta 0.009
@4k). Two scope guards: threshold *replay* cannot select a serving rule (the
post-stop trajectory would differ; `EOS_TAXONOMY.md` §2.4) — replay-as-selector
is INVALID MEASUREMENT if so used; and a diagnostic rescue is symptomatic, not
a cure (NEG-02/05 are its training-side and global forms, both dead).

**NEG-05 Global bias cure (VALID NEGATIVE).** No shift in [−4,+4] cures PV late
(item-persistent; late = fast speech, early = slow speech — the compression law
of NEG-19). An item-dependent rate error cannot be fixed by a global operating
point (`reviews/20261220_eos_cpu/` via `FINDINGS.md` §60/§61 blocks;
`EOS_EVIDENCE_MAP.md` §5.2). Falsified form: global bias/threshold as cure.
Per-item/per-regime calibration is NEG-01's surviving narrow claim, not this one.

### 4.2 Oracles, ST1/ST2, trimming, replay-dose EOS (NEG-06…12, NEG-46)

**NEG-06 Suppression oracle (VALID NEGATIVE, family-level for premature-side
delay).** Forced-alignment coverage + EOS-silenced continuation: PT premature
band n=18 median coverage 1.0, gains 0/18; AR n=30, 0/30; controls 0/80, 0/70
(`reviews/20261225_eosinv/EOS_ORACLE_NOTE.md`, `oracle_v1.json`, `oracle_ar_v1.json`;
ledger S72-09). Stops are confident (AR premature median logit +3.83 vs complete
+3.38; pre-stop maxima ≈ −5.9/−5.4). Any rule that delays/suppresses/counters-down
the stop *to recover missing content* — threshold raise, k-frame counters,
min-duration floors — has no headroom on these panels; delay manufactures tail
or babble. This is the one family-level falsification in the audit. Stated
limits (do not widen the claim): coverage 1.0 means the final phone was *visited*
(1-frame spurious visit counts; strict minimum-duration audit still owed — now
part of R1); coverage cannot certify phonetic correctness; PT coverage rests on
the pinned recognizer whose PT completeness head failed its lock (NEG-27).
The oracle falsifies *truncation*, not *error*. Late-side anti-flicker counters
were never swept; excluding them is inference from confident crossings, labelled
as such in the map (§5.3) and inherited here.

**NEG-07 ST1 v1 (NOT ACTUALLY EXECUTED).** Inference-threshold shortening with
Step-A calibration / Step-B offline screen / Step-C generation was REFUSED AS
WRITTEN at scientific review: calibration circular, confirmation unable to
generalise (same seeds); the end-of-speech estimate itself was uncalibrated
(rejecting ~half of complete Kabyle examples) (`docs/SUPERVISED_TRACK.md` §14.2e;
review dir absent post-cleanup; §14.2e text is the surviving receipt). Nothing ran. Its valid successors are NEG-04
(measured diagnostic rescue) and NEG-05 (cure falsified) — cite those, never ST1.

**NEG-08 ST2 v1 (NOT ACTUALLY EXECUTED).** Dec-13 trimmed-targets repair
(`UPB_TRIM_SILENCE=0.10,0.15`, KT1/KT2 vs K0L/K0Lb) was REFUSED AS WRITTEN and
never queued (`docs/SUPERVISED_TRACK.md` §19). Premise verification §19.1 found
the design confounded before any run: partners differed by worker as well as
trim, trim variable recorded nowhere, cut precedes STIT speech end by >0.05 s in
18% of sampled clips with phone-class split invalid. The hypothesis later ran
in other forms (NEG-09 supported prevention; NEG-10 inconclusive fix) — ST2 v1
itself is a design tombstone, not evidence either way.

**NEG-09 Prevention trimming (VALID WITH LIMITED SCOPE, positive).** SEQTRIM on
the corrected recipe: PV caps valid-only 0 vs 5 untrimmed at step 2 (seeds 0/2/0),
DE retention intact, ç recall 226/226; caps are Type-A silent-tail (53/53 triage);
TRIM25P holds caps at step 3 with joint 3-seed gate PASS (`FINDINGS.md` Night-6
TRIM block; `docs/SUPERVISED_TRACK.md` §52 lineage). Scope: generation-side caps
*prevented* in the DE→ES→PT chain by removing silent tails at pool build. Says
nothing about PV late (inherited 0.42–0.47 verbatim from step 1000), PT
premature-proxy, or any already-trained checkpoint.

**NEG-10 H1-as-fix §67 (INCONCLUSIVE).** Speech-bounds-trimmed replay (pad 0.24 s)
+ verbatim donor per amendment, parent PAR23, seed 23, 1000 steps vs D3a@1000:
PV late 0.459→0.459 Δ0.000 CI [−.059,+.059], silent-tail median worse 0.35→0.52 s;
PT early 0.258→0.323 Δ+0.065 CI [0,+.161]. No locked branch fires → INCONCLUSIVE;
points adverse both endpoints; no continuation (`reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md`;
ledger S67-01). Power/confound accounting: judged n PV85/PT31 single seed;
donor trim is 0.2% of seconds and its terminal-phone subset was 67% abstained on
emphatics — blind exactly on AR/q|k and PT-nasal classes; estimator divergence
32.8% trim-decision flips, dose shift −1.62%. The locked rule was honoured (no
branch, no promotion); target-end-truth labelling is retained as data hygiene on
census evidence (replay trail p90 ≈1.0 s vs AR donor p90 0.15 s), explicitly not
as an EOS cure. A both-trim (donor+replay) fix form has never run as a fix —
considered and rejected as a replication candidate in §5.3.

**NEG-11 TRIM-S23 §44 (INVALID IMPLEMENTATION).** dgx2 entry intended trimmed
replay; SEQ46-02 launcher silently substituted untrimmed r9pool7s. Recorded
two-seed reading (caps 1/7) is donor-only — confounded; §44 verdict INCONCLUSIVE,
only s11 fully treated (ledger SEQ46-03). Never cite the §44 TRIM numbers as a
trimming effect; NEG-09 is the valid prevention receipt.

**NEG-12 E4 duration-weighted replay (INCONCLUSIVE).** Matched-seconds PT replay
(T3 41%→66%), seed23@3000: all dual gates PASS, q|k identical to D3a, but primary
EOS endpoint PT premature-proxy 0.238 (5/21) vs 0.280 (7/25) — two judged items;
PV late 0.404 vs 0.424 unchanged (`docs/SUPERVISED_TRACK.md` §63; `FINDINGS.md` §63;
`reviews/20261221_e4harvest/E4_REPORT.md` per ledger). The endpoint is a demoted
duration proxy (NEG-06 proof), so the question is retired rather than answered.
E4 not adopted; recipe basis stays D3a-3000-natural.

**NEG-46 M2b cap forensics (VALID WITH LIMITED SCOPE).** Repaired evaluator,
840 parent + 500 Kabyle rows: of 66 capped parent observations, 63 SILENT TAIL,
3 STALL, 0 BABBLE; frozen candidate STOP HEAD / INFERENCE RATE BOUND
(`reviews/20261221_trackc_review/export/reviews/20261214_measures/M2b.md`;
`FINDINGS.md` M2b block). Limits stated by the receipt itself: rate conditional
on cap, energy estimate not VAD, registered panel only. The superseded M2
alignment-failure verdict is INVALID/SUPERSEDED (wrong panel + defective class
contract) — an instrument failure, correctly retired.

### 4.3 Teacher-forced mechanism series and the §69 measurer failure (NEG-13…16)

**NEG-13 TF mechanism §64/§64c/§66/§71/§71b (VALID WITH LIMITED SCOPE, TF regime).**
Under GT latents (D3A3000; Tend_GT clock from §66 onward after Phase-0 found the
earlier bounds misaligned by pt median −0.96 s): TF v1 firing at reference audio
end not content end; TF v3 paired differential branch A1 completion-contingent
(pv 51%/48% vs 1% control, discordant 38v0/36v0) gates H8-lite off; §66 insertions
shift firing by exactly K=25 both panels, FREEZE_TRUNC fires at original clock
with logits depressed Δk3≈−2.0; §71 FREEZE50 exact, FREEZE_TRUNC50 depression
monotone in K; §71b RATE_SLOW 1.25× fires at warped completion (d_manip 0, BASE-like
logits) and TRUNC_ONLY suppresses far past manipulated *and* original end
(Δk3 −10.85/−9.07, ~5× FREEZE_TRUNC) (`reviews/20261222_neon_h1/Q2_FINAL_RECEIPT.md`,
`S71_READOUT_RECEIPT.md`, `S71B_READOUT_RECEIPT.md`; ledger S66-02, S69-02, S71-01).
Joint reading with corrigendum: pure elapsed **timer rejected** (RATE_SLOW exact
tracking, no discontinuity confound), pure progress×silence **rejected**
(TRUNC_ONLY), EOS = content-plan completion × acoustic end with total consumed
length interacting. The §66 "mixed mechanism" sentence was narrowed by S69-02
(FREEZE_TRUNC has Tend_manip ≡ Tend_orig by construction, so it cannot identify
a timer) — values stand, interpretation corrected, discriminating cells then run.
Scope guards: TF/free calibration pt offset median 0 vs free-run −13.9 frames,
paired r=0.16 — TF capacity says nothing about free-run reliability; RATE_FAST as
an EOS-firing cell was not read out in this record (progress-probe capture only,
clock-collinear); the internal variable read (remaining fraction vs terminal mass
vs plan state) is not separated by item-level streams.

**NEG-14 DELETE family (INVALID MEASUREMENT, retired).** DELETE (D∝Tend) is
panel-divergent (pv d_manip +2.0 progress-like; pt +58.5, window 22/100, Δk3
−10.70) with D scaling confounded (pv ~13 < fed 25 < pt ~36); DELETE_ABS D=25
fixed shows no convergence (pv +33.5 vs pt +8.0, 25.5-frame gap) — derailment at
any D (§71 receipt). No clock reading is obtainable from deletion; the family is
retired as a probe. Cite FREEZE/SILENCE/RATE/TRUNC cells only.

**NEG-15 Part-A trigger (REPLICATION WARRANTED R1; historical INVALID MEASUREMENT).**
The locked architectural trigger (≥50% of pt early stops with genuine missing
terminal phones, or ≥50% of pv late stops with >0.6 s silent tail after complete
realisation) was evaluated with the §69-family alignment classifier whose
final-phone test (`s == 2*(L−1)+1`) is unsatisfiable under STIT's phone-index
path — `complete` impossible by construction, 0/23 on-time stops certified,
trigger fraction vacuous (ledger S69-04; `S71B_READOUT_RECEIPT.md` corrigendum;
`reviews/20261223_mac_research/MEASURER_RECOVERY.md`). Descriptive components
(pt fr_offset median −13.9f n=98; pv tail_lag median 0.0 s) survive as
description only. The §71b corrigendum also withdrew "TF evidence removes the
urgency" — TF capacity conflated with free-run reliability. Redesign in §5 (R1).

**NEG-16 §69 acoustic leg (INVALID MEASUREMENT as-run; repair executed, steered
leg still INCONCLUSIVE).** All §69-family consumers tested extended-state indices
against phone-index paths: wrong-phone features, garbled total-LL, ~50% empty
spans by construction (1816/3621), layer ranking void (ledger S69-04;
`MEASURER_RECOVERY.md` §1 with synthetic reproduction). INCONCLUSIVE-measurer
verdicts stand as no-claim outcomes but their stated reasons are SUPERSEDED —
PT-nasal recogniser calibration was never tested with correct spans. The D1
fix-only rerun then discriminated exactly: same-pool buggy replica dict-equal to
the original (AUC 0.53–0.58, empty 1816); fixed sweep AUC 0.926–0.960 overall
(empty 0), front-end locked L6/mean for overall+ɐ only (sole pair with ≥30 held
segments; 1-frame CTC-peak spans persist) (`reviews/20261223_night/D1_RECEIPT.md`).
Steered-cell scoring at the locked front-end still returned
INCONCLUSIVE-measurer-calibration (anchor_in_real_iqr=False despite G_ac +5.13;
coverage 8/15, 7 pairs unmapped in lv60 vocab) — calibration repaired on real
speech, anchor gate not. §70 correctly remains blocked; §68 (different code path)
untouched. No EOS verdict in this audit rests on §69 spans after D1.

### 4.4 Progress / completion readouts on frozen states (NEG-17…25)

**NEG-17 Probe-M1 Level I-a cursor (VALID NEGATIVE, frozen form).** Frozen
D3A3000 TF captures (PT+DE, BASE/RATE/PAUSE/TRUNC/SUFFIX/MISMATCH + text-side
cells), linear + MLP probes at z/L4/L8/L12/L16/L20/L23/z_pre_eos, BASE-only and
deconfounded training: terminal AUC 0.29–0.52, false-complete 0.89–1.00 everywhere;
pause MAE loses to clock (0.078–0.134 vs 0.037); warp/trunc MAE clock-collinear
and correctly not used as discriminators (`reviews/20261224_night/M1_RECEIPT.md`;
ledger S72-01). Binding scope: an explicit cursor readable *without*
counterfactual training does not exist on frozen D3A3000. Rank-0 forensics in the
same receipt keep Level I-c open as *information* (direct classifier TEXT_MISMATCH
AUC 0.845 vs length 0.509) — the BASE-probe inversion is OOD shift, not absence.
Learnability (Level II) untouched. (Historical probe-M1; not planned M1 §13.43.)

**NEG-18 Variant-(a) p̂/m̂ (VALID WITH LIMITED SCOPE).** Counterfactual-trained
two-channel frozen head: m̂ terminal AUC 0.955–0.987 (TEXT_MISMATCH), 0.947–0.981
(TARGET_MISMATCH) passes on *full* mismatch, weak on suffix swaps (0.71–0.72);
p̂ gates fail (suffix advance 0.22–0.26 > 0.08; max p̂ ~1.08 > 0.20) — progress
channel acoustics-bound (`M1_RECEIPT.md` variant-(a) screen). Free-run follow-up
(ledger S72-03; `reviews/20261225_eosinv/VARIANT_A_FREERUNNING_NOTE.md`): correct
generations terminal p̂ 0.88–0.90 (specificity holds); deranged-prefix mismatch
AUC 0.499/0.503 TF-transfer, 0.41–0.52 free-trained — measured null *by
construction* (faithful wrong-plan generation has no internal mismatch; recorded
as a design correction, never a specificity failure). Excluded: frozen p̂ as
cursor/controller and either channel as serving certificate. Not excluded:
m̂-style divergence *diagnostics* offline; adapted (Level-II) versions.

**NEG-19 E6 linear-z probe (VALID NEGATIVE, linear form).** Remaining content not
linearly decodable from pre-end free-run z beyond elapsed+length (partial dR² ≤0
in 5/6 cells; elapsed alone R² 0.52–0.71; EOS direction orthogonal |cos|≤0.05);
no Mahalanobis drift elevation on early-stoppers. Phenomenology retained:
stop ≈ 0.2·Tend + 0.5·Lsym across panels (unifies PT "premature" long items and
PV "late" short items as rate compression) (`FINDINGS.md` E6 block + surviving
`reviews/20261222_e6/raw/` dumps; `E6_REPORT.md` absent post-cleanup).
Nonlinear/multi-tap forms are NEG-17/18/28, not this row.

**NEG-20 D4 aggregate attention (VALID WITH LIMITED SCOPE).** tf_attn SDPA capture,
D3A3000 PT TF cells: stop deltas replicate (−0/+1/+73 medians) while head/layer-
averaged prefix mass agrees within ~0.03 across BASE/RATE_SLOW/TRUNC_ONLY at
matched fractions (end 0.494/0.489/0.498; term10 ≈0.216) (`reviews/20261223_night/D4_RECEIPT.md`).
Descriptive null *for the aggregate statistic only*. Nominal-step per-head flips
(0.3–0.7) were alignment-confounded; content-aligned curves (candidate collapse
set + inverse L1H9) are correlational only. Cross-instrument identity 97/100 with
capture-vs-nondeterminism not separated (NEG-23) — all D4 comparisons are
within-instrument, so the null stands.

**NEG-21 ABL-TERM ablation (VALID NEGATIVE, tested-heads steering form).**
Terminal-prefix masking (width-10 KV) of L0H5/L1H13/L21H13/L0H6/L11H13, L1H9, and
the six together: median firing shift 0 in all cells (85–92/100 exact, remainder
bidirectional); controls ablbase and non-candidate L5H0 exact 100/100 — masking
perturbations are real (heads coupled) with no directional EOS control
(`D4_RECEIPT.md` causal follow-up; `experiments/r9/next/tf_attn_abl.py`). Scope:
single-/few-head terminal-attention steering under TF for the tested heads.
Distributed attention features as probe inputs were explicitly not excluded
there — but NEG-17/28 bound what frozen readouts achieved. SHIFT-END has no run
evidence in this checkout (NOT-TESTED sub-note; `reviews/20261228_eos2/attention/ATTENTION_AUDIT.md` §7).

**NEG-22 scan384 (VALID WITH LIMITED SCOPE).** All-384-head terminal-mass scan:
signal broadly distributed (top-16 = 16.5% of score; 259/384 >0.05), reliability
later recorded Spearman 0.970 — which predicts the NEG-21 single-head null
(`reviews/20261224_followup/d4_scan384_out.json` via `ATTENTION_AUDIT.md` §7;
`PLAN.md` §13.29 area). Best COM tracker weak (L14H8 r=0.668 ranks 14th by
collapse score). Split-half null was still owed at P0. Descriptive distribution
fact only; no serving signal licensed.

**NEG-23 tf_attn capture parity (VALID WITH LIMITED SCOPE).** SDPA side-band
proxy recomputes newest-query weights in float32, forwards real SDPA unchanged;
fork identity with capture installed 100/100, capture-vs-no-capture panels 97/100
(3 items differ, one stop by 1 frame; perturbation vs run-config nondeterminism
not separated) (`D4_RECEIPT.md` integrity; `ATTENTION_AUDIT.md` §3). Honest
overhead accounting: proxy absent = exactly zero; installed-disarmed = one Python
dispatch per SDPA call (24/step), not literally zero; armed cost is per-call CPU
sync + storage (D4 full captures ~41 GB/cell). Wrapper scale/mask conventions must
be pinned before reuse (hardcoded `d**−0.5`; bool vs additive mask handling differs
by wrapper; term10/kv0 off-by-one vs layout `[n_b,n_v,n_seg]` unresolved from repo).
Within-instrument D4 conclusions unaffected.

**NEG-24 M3 emission premise + domain shift (VALID WITH LIMITED SCOPE).**
Word-granular step-2 screen failed its gate (NASAL-vs-ORAL 0.681); phone-granularity
redo on REAL_RT latents is positive (VOWNAS 0.877, STOP-vs-FRIC 0.942, VOW-vs-STOP
0.890, NAS-vs-VOW 0.932, speaker-disjoint pt196) — the word ceiling, not latent
absence, caused step-2 (`reviews/20261225_eosinv/M3_FEASIBILITY.md`, ledger S72-05).
RT-trained heads collapse on generated latents (0.357–0.675, three below chance)
while GEN-trained heads recover 0.835–0.907 (`M3_GAP_SOFTDP_NOTE.md`; ledger
S72-08): pure domain shift, information present in-domain. Excluded: RT-trained
latent verifiers on generated audio (prohibited henceforth). Caveat carried by
the receipt: GEN labels inherit recognizer alignment on generated audio; GENmimi
lag hypothesis (E2 sweep −5..+5) still owed, so the H1/H2 reading is conditional.

**NEG-25 Soft-DP + completeness head (REPLICATION WARRANTED R3; historical
VALID NEGATIVE for tested forms).** Viterbi DP alignment likelihood discriminates
wrong/reversed targets (0.79–0.80) but is at chance for terminal truncation
(TRUNC25 0.522; per-token 0.433; tail 0.616) — alignment likelihood ≠ completeness
evidence, mechanism explained (stay transitions + broad classes + ~43% OTHER frames).
Discriminative completeness head on ten path features (GEN-trained emissions):
paired AUC 0.720 < usable bar (~0.80) (`M3_GAP_SOFTDP_NOTE.md` + addenda; ledger
S72-08). The tested *broad-class* forms are dead; the phone-level discriminative
form named by the receipt itself ("needs phone-level heads and richer temporal
features under its own preregistration") has never run with valid labels — §5 R3.

### 4.5 Completeness locks and the residual-head screen (NEG-26…31)

**NEG-26 ES p_complete battery v4 (VALID NEGATIVE, lock form).** STIT
ctc_completeness conjunctive lock LOCK_FAILED on all length bins: INTERNAL_OMIT
false-complete 0.90–0.98, APPEND+REPEAT 0.91–0.96, DROP160 recall 0.24–0.50;
supporting legs stand measured (tail_margin AUC 0.989/0.982, extra_tail
0.926/0.918; internal_del 0.550/0.582 near chance at recogniser floor PER 0.122)
(`reviews/20261224_followup/ES_V4_RECEIPT.md` via `STATE.md`/`FINDINGS.md` ES
blocks; DEV screen in `reviews/20261224_night/M1_RECEIPT.md`). Blindness to
internal omission is structural for this conjunctive form. D3 automatic stays
OFF; ES oracle remains human-blind pending owner rating — no automatic EOS
verdict may cite p_complete.

**NEG-27 D2/D2B PT lock (INVALID MEASUREMENT for the PT quantity).** Battery v1/v2
LOCK_FAILED (138/196 abstentions from one unmapped phone U+028A U+0303; v2
self-abstained via its collapsed list); v3 LOCK_FAILED no_feasible_tau
(DROP_LAST1 FC 0.561) with autopsy: final reduced vowels (ɐ/ʊ/ɨ) least
identifiable, PT pool is the same 196 items (0.79 h) (`reviews/20261223_night/D2_RECEIPT.md`).
PT-native head (frozen XLS-R-300M + CTC head on FLEURS pt_br, 11.39 h train):
best VAL PER 0.367 @epoch54 misses the ≤0.25–0.30 gate; FT arms destroyed the
init (joint PER 0.713) or diverged (frozen-head PER 1.0); HEAD3 battery
LOCK_FAILED (PT slice recall 0.913 but DROP_LAST1 FC 0.827) (`D2B_RECEIPT.md`).
Decisive defect: FLEURS has no pt_pt — a pt-BR recogniser scored on a pt-PT
battery (dialect confound declared in the receipt); CV pt_pt mirror carries BR
accents, unused. The lock *rule* validly failed; what PT finals are certifiable
remains unknown until a verified pt-PT corpus exists. D3 oracle stays OFF.

**NEG-28 G1 free-run residual screen (VALID NEGATIVE, frozen serving-monitor form).**
FREECAP27/pt (D3A3000, own-generated latents, oracle labels), elapsed-matched
within (t, Lsym) so a pure clock scores 0.50, speaker+text-disjoint split,
bootstrap 1000: best plan arm (EOS-tap ridge) matched AUC 0.835 = raw EOS-logit
baseline exactly (margin 0.0 < 0.15), lo95 0.724 < 0.75, active contrast 0.746 <
0.80 (margin −0.016) — G1 FAIL conjunctive; absolute leg passes, every lift leg
fails (ledger S74-05; direct read this audit:
`reviews/20261227_prep/stage0/residual_freecap27.json` gates block;
`reviews/20261227_night2/NIGHT2_RECEIPT.md`). Excluded: any tested frozen
ridge/MLP readout lifting over clock, acoustics (Z/Zw), duration prior *and the
EOS tap itself* on deployment states (PT). Completion signal exists free-running
but is already owned by the EOS tap. Measurement caveat carried, not overturning:
`eos_len_mismatch_items=100/100` in the receipt (positional-prefix EOS-logit
alignment vs capture steps) — the exact baseline value owes the off-by-one check
the screen notes demand; the FAIL rests on three independent legs plus the
structural zero-margin of the EOS-tap arm, so it stands. Not excluded: backbone-
adapted readouts (Level II), recurrent frozen monitors (new preregistration),
AR/other panels (NEG-31), offline diagnostic use of the screen itself.

**NEG-29 TF residual diagnostic (VALID NEGATIVE, plan-lift form).** Same screen
family on teacher-forced captures (FREECAP/pt TF panel): best plan arm L20|ridge
matched AUC 1.000 (lo95 1.0) but Z|ridge acoustic ceiling 0.928 → margin 0.072 <
0.15; active margin 0.096 < 0.15 over raw EOS logit — G1 FAIL on margins only
(direct read: `reviews/20261227_prep/stage0/residual_pt_v2.json` gates block;
dur_prior baseline absent in that run). Correct reading: remaining-content
information is present in TF taps, but no *plan-specific* component above
acoustics is demonstrated (Z is GT-prefix-conditioned by construction, ceiling
inflated). TF AUC 1.000 without the margin rule would masquerade as a plan readout.

**NEG-30 G2b TF→free (VALID NEGATIVE, transfer form).** Best TF plan tap carried
to the same free-run test: matched AUC 0.639 (lo95 0.486) < 0.75 vs 0.835
in-domain (ledger S74-08; `reviews/20261227_night2/staging-stage0/out/residual_freecap27_g2b.json`;
`NIGHT2_RECEIPT.md` addendum). Excluded: TF-trained frozen readouts in deployment
states; jointly with NEG-29, TF signal is regime-specific GT-history information.
Burden inherited by every successor: free-run evaluation is the arbiter; TF-only
evidence (probes, heads, training metrics) is inadmissible alone. Training-time
auxiliaries evaluated free-running are a different claim (they change the states).

**NEG-31 G2a PT→AR (REPLICATION WARRANTED R2; historical NOT ACTUALLY EXECUTED).**
Both residual receipts record G2a NOT_TESTED — `residual_pt_v2.json`: "AR panel
not provided"; `residual_freecap27.json`: transfer_detail empty
(`reviews/20261227_prep/stage0/residual_pt_v2.json`, `residual_freecap27.json`).
The map records the same gap (§2.1 not-excluded iii, §9 NOT RUN). The "frozen
route closed" claim is therefore PT-scoped (single checkpoint family D3A3000,
single panel); AR — where premature proxies were worst (gallery median ratio
0.695) — has no frozen-transfer measurement and no tap census in this record.
Redesign in §5 (R2): census first, verbatim screen, fail-closed if taps absent.

### 4.6 CFG decoupling (NEG-32)

**NEG-32 CFG flow/EOS decoupling §23 (VALID NEGATIVE, acceptance forms).**
Phenomenon measured Stage-0: FX3-500 cfg2 PER 0.104/caps 1 vs cfg1 PER 0.168/caps
54 (n=100 seed11); guided EOS crosses (+0.91) where cond-only capped traces sit
at −6.14 (`docs/SUPERVISED_TRACK.md` §23). Stage-1 tomography DONE: C21
(cfg_flow2/cfg_eos1) caps 1/28, C12 rescues clean caps (7→1 of 8) not
high-deletion caps (6/8 remain), TF cond EOS crosses at true end in 64% — hybrid
direct+indirect mechanism, no serving change
(`reviews/20261221_trackc_review/export/reviews/20261215_research/CFG_TOMOGRAPHY_READOUT_20261215.md`
via `STATE.md` B1/D1 entry). Stage-2 arms all FAIL §23 acceptance (caps ≤2/100;
tail_del +≤1; ΔPER CI-upper ≤+0.015): coupled 1.35 caps10/CI-upper +0.025 FAIL;
1.60 caps3 FAIL (PER passes); FX3-4k@1.5 falsifier caps5 FAIL (lowering cfg does
not rescue 4k); decoupled C15E2 (flow1.5/eos2.0) caps1/100 PASS but ΔPER
+0.0089 CI-upper +0.0161 and tail-del +7 FAIL
(`.../CFG_STAGE2_READOUT_20261215.md`, read directly this audit). Stop rule fired:
no coupled sweep tuning, no Stage-3, no serving change. Mechanistic residue
retained with scope: EOS guidance rescues stopping on clean caps, flow guidance
carries trajectory quality; high-deletion caps persist under every pass. A rerun
of the same arms would be gate-shopping (C15E2 misses by 0.0011 on one leg) —
explicitly not a replication candidate. Branch-semantics consequence for §13.43:
all historical EOS readouts are cfg=2 serving unless stated; planned cfg=1 cells
(T-1) must preregister which rows drive the stop (row-0-only cursor,
`ATTENTION_AUDIT.md` §5).

### 4.7 Frozen / partially-frozen interventions (NEG-33…36)

**NEG-33 Grafts as locus (VALID WITH LIMITED SCOPE).** Post-training swaps license
locus only: EOS-head/encoder grafts inert for caps both directions (polarity
follows base, seam ≈0); whole-backbone graft transfers polarity (BB1/BB2, NEG-04);
@4000 transformer graft rescues macro, encoder/flow_net grafts do not; layer-subset
I2 early-band (L0–17) rescues caps 2/4 at FR +0.20 while late-band rescues
neither — drift and acquisition co-located in early/mid backbone
(`reviews/20261226_archwindow/PLASTICITY_DESIGN.md` §1.1 table). Binding guard:
a graft never trained under the freeze constraint; citing any graft as evidence
that training-with-X-frozen works (or fails) is a category error
(INVALID MEASUREMENT of the freeze claim). Locus claims themselves stand.

**NEG-34 Training-time freeze/scope rescues (VALID NEGATIVE, rescue forms).**
(1) SEQENC encoder freeze (`--lr-encoder 0`, DE→ES): DE retention +0.0372→+0.0324,
gate ≤+0.0185 still FAIL despite encoder grad cosine −0.167 (only substantial
conflict) — "freeze the conflicting group ⇒ retention rescued" falsified for
this step; fork cosine does not select a working freeze. (2) Backbone-LR
attenuation LRBB03 (3e-6, 2 seeds, 2000 steps): caps 5/7 vs gate ≤4, FR500 cost
+0.0299 CI>0 — falsified as rescue, scalar-LR line stopped. (3) BB-INTERP
post-hoc backbone interpolation: no Pareto knee (FR Δ +0.053…+0.230 at every α) —
isotropic shrinkage refuted as rescue (post-hoc form). (4) Head-only/body-only
scopes worse than joint *for q* on the rev2 line (emphatics on corrected trainer
not measured — VALID WITH LIMITED SCOPE sub-note). Sub-verdict INCONCLUSIVE form:
encoder-only 150-step phase (FR-WARM-CPE) is safe (caps at parent level) but weak
(FR PER 0.332, ckpt500 FAIL both seeds vs B3) — dose-limited, explicitly NOT a
falsifier of encoder-only at full dose. All in `PLASTICITY_DESIGN.md` §1.2 +
`FINDINGS.md` blocks. No arm here falsifies frozen-backbone acquisition as a
family; each tested rescue form is dead.

**NEG-35 LoRA/table frozen-backbone line (VALID WITH LIMITED SCOPE).** Mixed23
era (frozen backbone + LoRA/table, `out_eos` frozen): ACCESS vs ACQUISITION is
per-phone measured (Tamil stops table≈adapter≈real; ɻ table .58 vs adapter .97;
Kabyle table-only barely moves q .15 vs lora4000 q .72) — encoder/table suffices
where the backbone already realises the phone, nowhere else
(`PLASTICITY_DESIGN.md` §1.3; `docs/ACQUISITION_PLAYBOOK.md` §§2/6.3 lineage).
Permanent trap measured there: frozen EOS head ≠ untouched EOS — adapter-shifted
states spike the frozen head (+13 logits frames 1–2) → 1–3-frame empty outputs
on short items only (6/46 ≤16 phones). Any frozen level owes the
short-utterance EOS check. Replay-contract dominance also measured there
(defective prompt=target replay cost +0.068/+0.225 PER) — scope comparisons on
broken replay measured the pool, not the scope.

**NEG-36 PLAST L1/L3/L4 (VALID WITH LIMITED SCOPE).** DE→ES both seeds
(ledger S74-04; `reviews/20261227_prep/stage0/plast_screen.json`): L1 encoder-only
insufficient both seeds (ES .128) though best DE retention (.084) — L1-insufficient
form negative at tested dose/parent; L3 non-inferiority on ES both seeds,
superiority on DE 1/2 seeds → adoption gate NOT fully satisfied (step-size check
owed before claim; S74-04 step-size/interp screen then showed L4@250 does not
dominate L3@500 and EMA interpolation beats L3 nowhere material — L3 stays
adoptable arm, L4-LRA not adopted). Scope: DEACQ parent, ES donor, EMA, cfg2
panels as run. S72-07 AR damage under ka/joint is replay omission under L4
(zero AR rows), NOT freeze evidence in either direction (`PLASTICITY_DESIGN.md` §1.5).

### 4.8 Replay integrity and words[] supervision (NEG-37…39)

**NEG-37 Replay/launcher defects (INVALID IMPLEMENTATION).** SEQ46-01: all
§37-family arms silently excluded DE (trainer default `--replay-languages` never
overridden; 724 DE rows never entered; replay_rows=2099 zero de) — the §37
"capability replay falsified" verdict is INVALID/superseded, never tested;
matched PV-only comparisons among the arms remain valid on effective PV replay
(ledger SEQ46-01; `FINDINGS.md` Night-6). SEQ46-02: dgx2 `run_train.sh` hard-coded
r9pool7s ignoring `UPB_REPLAY_MANIFEST` (fixed by symmetric deploy 84dcd9bf);
SEQDIST-S23 ran wrong replay (vs-parent stands, exact-recipe withdrawn), SEQZ1
anchor_z attribution INCONCLUSIVE. S74-01: TAMIL1 inherited zero-AR
`replay_pvdeespt_trim` (3,021 rows 0 AR) by builder clone without override
(`reviews/20261227_evening/tamil/REPLAY_AUDIT.md` L0–L5 checklist; worker census
later confirmed) — TAMIL1 research-only, anchor must retrain on `replay_plusar`;
acquisition numbers stand scoped to the zero-AR recipe. Forward rule now
structural: census receipt + `replay_rows_by_language` verification, clone_guard
pre-queue gates (NEG-44).

**NEG-38 AR mitigation Pareto (VALID WITH LIMITED SCOPE).** Matched pair seed23
D1000 (+360 panel-disjoint AR rows; v2 pool had ZERO ar): AR leg PASS (paired
median dPER 0.0000, aggregate −0.0053 vs +0.062 unmitigated; FS0AR 0.0000 no
masking); ka leg FAIL points (vel EJ .357<.40 Δ+.214; lab ASP-FA .115>.10) —
preregistered PASS form NOT MET, Pareto tradeoff, no sweep under that amendment
(ledger S72-10; `reviews/20261225_phonetic/ARMITIGATION_READOUT.md`). Attribution
limit stated in `EOS_TAXONOMY.md` §3.0 and inherited: presence and anchor exposure
changed together (row-uniform ~639 expected AR draws) — "rows present" vs "rows
anchored" cannot be separated by this design. The protection contract (§3.1:
census fail-closed, λ_vel=1.0, λ_eos=0.01 retention-only, both-seeds) is the
durable output, pending independent review.

**NEG-39 words[] supervision readiness (NOT ACTUALLY EXECUTED training arms).**
Post-hoc deterministic re-join on the trimmed PT replay pool recovers 3/196 rows
(1.5%): sha-verified candidates 74/196, canonical IPA equality 3/74 (different
frontend lineage, not formatting) — post-hoc rejoin form dead; build-time capture
required (`reviews/20261223_night/WORDS_COVERAGE_RECEIPT.md`). Coverage census:
PT gaps 3/196, Kabyle 0/412, EN 110/327 invalid (offset-v3 217/327 valid after
QA-script clipping fix; anchor-word join 100% on its subset) — no pool ≥80%
verified, the joint-supervision Stage-1 as framed was DROPPED (Neon Q4: inverted
gate, TF collinearity, words[] gaps, zero truncation headroom on old premise;
`reviews/20261226_archwindow/JOINT_SUPERVISION_DESIGN.md` + `PLAN.md` §13.35).
Consequences: every words[]-supervised training arm (joint aux, P2 twin targets,
Candidate A/C label pipelines) is gated on a per-pool QA audit that has not run;
phone-level timings do not exist and are the wrong granularity at 12.5 fps
(anyway). Numerical accounting (9,925-row pilot: boundary median 20 ms/p90 40 ms;
phoneme-CTC infeasible 6.22%, nuclei>frames 0/9925) bounds targets to word-level.

### 4.9 Twins, FSM/recurrent proposals, integrity incidents (NEG-40…45)

**NEG-40 Historical detached twin (VALID WITH LIMITED SCOPE).** The rev5/6
detached twin term is a *phonetic contrast* hinge, not an EOS progress twin:
stopping regressed in every continuation with or without it (6–22/188 at cap vs
parent 0; `FINDINGS.md` Kabyle block; `docs/SUPERVISED_TRACK.md` §9 table AB6n/B6d
raw→EMA trailing +0.89/+0.97 s both twins) — attribution negative: twin term is
not the stopping cause. Symmetric-margin form separately falsified for q
(recall −0.33 vs one-way) as an utterance-level hinge (`FINDINGS.md` negatives
block). Do not cite twin-term history for or against the EOS Stop-Gradient Twin.

**NEG-41 EOS Stop-Gradient Twin / P2 (NOT ACTUALLY EXECUTED).** The P2 form
(identical aux trunk, gradients detached before backbone; twin-match ⇒
Level-II claim dead) exists only as design (`INDUCTION_PREREG` variant (a);
`reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md` §1.3–1.4 mandatory twin leg;
`PLAN.md` §13.41 P2 gated on words[] QA closure C-3). §13.42 subsumes standalone
P2 as the twin *control arm* of planned M1/M2 rather than a standalone run;
§13.43 lists standalone P2 DEFERRED. No receipt, no numbers — neither falsified
nor supported. Its gated-off status is correct while NEG-39 QA is open.

**NEG-42 NeuTTS-FSM / AVP-FSM (NOT ACTUALLY EXECUTED on UPB).** Source audit
(`reviews/20261223_mac_research/NEUTTS_AUDIT.md`, `NEUTTS_DEEPENING.md` @4041ce56):
Mini-1 FSM advances on symbolic self-declared events; END is content-blind;
acoustic realisation never verified; licence NeuTTS Open 1.1 (not Apache-2.0,
outputs tainted above threshold) — ideas-only transfer, original UPB code only.
UPB AVP-FSM greedy formulation ABANDONED as designed (Neon #5;
`AVP_FSM_DESIGN.md` corrigendum; `ROADMAP.md` revision note) — no UPB run exists.
Pocket Duplex W236–242 (TRUNC1 ≈chance zero-shot; supervised TRUNC2 .936) is a
valid negative *on Duplex artifacts* and UNVERIFIED for UPB by import (standing
rule; `EOS_EVIDENCE_MAP.md` §2.9). Objective tension stands independent of
licence: FSM-masked serving is an inference-time module vs PLAN §0.

**NEG-43 Recurrent in-loop state (NOT ACTUALLY EXECUTED).** Candidate B
(GRU state in the generation loop, per-CFG-branch) was rejected-as-specified in
§13.41 and deferred behind D/A mechanism legs (`EOS_CANDIDATE_MECHANISMS.md` §5);
premise weakened by NEG-28 (per-frame EOS tap already carries free-run completion
signal). No implementation, no run. A recurrent *frozen monitor* (GRU-64 arm in
variant-(a) design text) likewise never ran — the executed screens were
ridge/MLP per-frame heads. Any revival needs its own preregistration naming the
integrative quantity (pause accumulation, long-span rate) it is *for*.

**NEG-44 Clone/bundle/wrapper incidents (INVALID IMPLEMENTATION, first passes).**
S62-04: D3a/D3b builders cloned B3b GEN entries without retargeting checkpoint —
endpoint generations ran ckpt2000 on 3000-step trains (token files byte-identical
to C2000); first-pass endpoints relabelled @2000 (valid same-seed measurements),
corrected @3000 PASS (ledger S62-04). S74-06 night: (D1) checkpoint substitution
silently no-opped (`$HOME` vs expanded path) — first "Gate1" measured parent;
(D2) bundle rev env-vs-positional conflict → CONTRACT_VIOLATION (parent e58f996…
vs donor b43db463… encoder hashes); (D3) `{run_dir}`/brace re-format breakage;
(D4) `endswith("SCORE")` selector miss; (D5) wrapper INCONCLUSIVE on complete
artifacts blocking SCORE (`experiments/nc1/clone_guard.py` header D1–D5;
`reviews/20261227_night2/NIGHT2_RECEIPT.md` addendum; `tests/test_clone_guard.py`
16 tests). Recovery R2/R4 completed all contract checks (R-AR aggregate FAIL
+0.0033 stands as measured). S61-02/S64-01: queue-label and TF-arming defects,
all fail-closed pre-science or label-only (artifacts harvested directly).
Disposition: first-pass measurements INVALID; recovered artifacts VALID WITH
LIMITED SCOPE as relabelled. clone_guard is PATCHED not VERIFIED (worker redeploy
owed, ledger S74-03/S74-15 family) — its absence on workers today means any new
clone without `verify_entry_before_queue` repeats the class.

**NEG-45 Internal omission (INCONCLUSIVE, instrument gap).** No panel has a
locked internal-omission rate: duration instruments blind by construction,
`p_complete` FC 0.90–0.98 (NEG-26), STIT `internal_del_llr` AUC 0.550/0.582
(word-span re-screen 0.552/0.585) explicitly cannot gate (`EOS_TAXONOMY.md` §1.4;
DEV screen in `M1_RECEIPT.md`). Battery-v2 content leg (alignment coverage +
transcript deletion patterns where recogniser calibrated, else
INCONCLUSIVE-measurer) is the honest instrument; oracle "0 premature" zeros are
no-evidence-under-rules for *terminal* truncation and say nothing about internal
gaps (ledger S74-10 scope note). Any future EOS intervention must report this
quantity as INCONCLUSIVE-capable until an instrument locks — caps-down-by-
omissions-up remains an open trap door for planned M1/M2 readouts.

### 4.10 Prompt rhythm transfer (NEG-47)

**NEG-47 Rate vs register transfer (VALID WITH LIMITED SCOPE, descriptive).**
Prompt→generated correlations (diag-12, ~7 unique texts): F0 median r=0.82
(slope 0.81, SD ratio 0.98 — level transfers at full spread), speaking rate
r=−0.19 stored / −0.29 recomputed (slope −0.06, SD ratio 0.33 — spread collapses
3× to backbone default ≈2.7 w/s), F0 contour ≈0.15 (level only), generated
internal pauses ≥120 ms absent in 9/12 vs 2/12 prompts; IT pack rows span
0.59/0.61× REF with rate proxy up, pauses halved, range compressed
(`reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md`;
`reviews/20261228_cont/expressive/` ledger S74-14; slopes in `TEMPORAL_DESIGN.md` §0).
Mechanism ranking (learned pooling from decorrelated prompt assignment M1 >
prior compression M2 > codec quantisation M3 > artefacts M4) is design inference,
not measurement; wiring verified in source (per-frame linear speaker_proj, no
pooling, ≤5 s head-truncated prompt, flow loss on targets only). The precise
rate *null* is INCONCLUSIVE at this n; the 3× spread collapse is the durable
descriptive fact. No tempo claim may cite r=−0.19 as a precise zero.

## 5. Replication warrants (exactly three — all CPU-first)

Selection rule applied: a rerun earns GPU-order priority only if (a) a concrete
defect or missing measurement invalidates a premise the §13.43 plan stands on,
(b) the redesigned test is causal with matched controls and a pre-written
falsification rule, and (c) it is cheaper than the planned spend it de-risks.
All three below run on existing artifacts at 0 GPU-h (R2 has a gated ≤0.6 GPU-h
fallback only if taps are absent). They sequence *with* Stage −1 / Stage 0
battery registration, not instead of S0's GPU diagnostic: S0 stays the first
GPU spend; R1–R3 decide what S0/M0/M1/M2 results will be allowed to mean.

### R1 (NEG-15 + NEG-06 hardening) — Fixed-measurer content-leg recomputation

(a) **Defect/new evidence.** Part-A trigger evaluated with an unsatisfiable
final-phone test (S69-04): 0/23 on-time stops certifiable, trigger vacuous,
−13.9f PT free-run offset undiagnosed. Separately, the oracle's coverage 1.0
counts a 1-frame spurious visit; the strict minimum-duration audit over receipted
`end_frame_by_phone` spans was never run — yet "zero premature headroom" is the
premise on which §13.43 targets late/cap/babble and drops delay interventions.

(b) **Redesigned test (CPU, existing artifacts).** Inputs: EOSDUMP pv11/pt11 wavs +
`oracle_v1.json` / `oracle_ar_v1.json` spans (all already on worker/Mac receipts).
Fixed phone-index alignment (post-S69-04 convention, regression-tested), stop-sliced
audio (not full-cap head-silenced wavs), two computations sharing one code path:
(i) Part-A trigger re-evaluation under the locked ≥50% rule; (ii) strict coverage
recomputation requiring final-phone span ≥2 recogniser frames (40 ms), reported
with sensitivity at 1/2/4 frames, abstentions as cells with worst-case bounds.
Controls: on-time stops (|offset|≤0.1 s) must certify complete at a preregistered
rate (proposed ≥80%) or the run FAILS CLOSED as INCONCLUSIVE-measurer — no
trigger number reported. **Falsification rule:** if ≥50% of pt early stops show
genuine missing terminal phones under strict coverage (upper Wilson bound
reported), the truncation premise reopens and delay-family exclusions narrow to
the strict-audit scope; if content-complete holds under strict audit, NEG-06
hardens from visited-phone to realised-phone evidence. Either outcome is decisive
for endpoint definitions; neither costs GPU time.
**GPU-h: 0** (CPU recomputation; D1 precedent ~9 min diagnostic class; budget
≤1 CPU-h including review).

(c) **Why before planned M1/M2.** Planned EOS-1/EOS-2 train against late/cap
endpoints *because* NEG-06 killed the premature premise. If strict audit flips
even a minority of premature-band items to genuinely incomplete, M1/M2 acceptance
criteria (content-truncation guard) and the permanent battery's primary estimand
change before 2.5–7 GPU-h are spent. S0 (attention diagnostic) does not subsume
this: S0 measures a cursor correlate, R1 measures realised content. R1 is a
Stage −1 CPU prerequisite in the §13.43 table's own terms (battery registration).

### R2 (NEG-31) — G2a PT→AR frozen-transfer census + screen

(a) **Defect/new evidence.** G2a never ran: both residual receipts say NOT_TESTED
("AR panel not provided", transfer_detail empty). The frozen-route closure
(NEG-28) is thus PT/D3A3000-scoped, while every general statement ("no frozen
readout lifts", monitor designs rejected for AR serving) cites it panel-wide.
AR tap presence (L12/L20/z_pre_eos in screen form) was never censused.

(b) **Redesigned test (verbatim screen, existing captures first).** Step 1 (CPU,
fail-closed): tap census on AR free-run captures via
`experiments/r9/next/residual_head_screen.py --taps-census-only`; absent taps ⇒
record NOT_TESTED-capture and stop (no silent skip, no RT-trained substitute —
prohibited by NEG-24). Step 2: G2a exactly as preregistered — PT-best carried arm
(refit on all PT FREECAP27 items) → AR free-run, elapsed-matched (t, Lsym),
speaker+text-disjoint union-find split, bootstrap ≥1000, baselines clock /
EOS-logit-raw / Z-ceiling / dur_prior on the same table; diagnostic threshold
matched AUC ≥0.75 with margin rule reported. Matched control is the in-panel AR
raw EOS logit (the NEG-28 bar). **Falsification rule:** carried AUC <0.75 or
margin ≤0 closes AR frozen transfer (PT closure generalises to the second panel);
carried AUC ≥0.75 *with* ≥+0.15 margin over AR baselines reopens a frozen-monitor
preregistration for AR only (never a controller claim without battery-v2).
**GPU-h: 0** if AR taps exist; else a separately-gated capture block ≤0.6 GPU-h
(anchored estimate, `EOS_TAXONOMY.md` §2.5/§4.1) — decision recorded, not assumed.

(c) **Why before planned M1/M2.** Planned M1's premise ("frozen signal already
owned by EOS tap; adaptation must change states") cites NEG-28 panel-wide. R2
either finally closes the last frozen loose end on existing captures for ≤0.6
GPU-h, or finds the one panel where a cheap monitor still lives — information
that changes whether M1 immunity claims ("heads dropped, serving unchanged")
need a monitor-arm comparator. S0 does not subsume it (S0 = attention weights on
D3A3000 PT; R2 = tap readout transfer PT→AR).

### R3 (NEG-25) — Phone-level GEN-domain discriminative completeness head

(a) **Defect/new evidence.** Tested completeness forms used broad-class posteriors
(or word-granular labels): DP likelihood TRUNC 0.522, discriminative head 0.720.
Since then, three repairs landed without a completeness rerun: phone-granularity
RT premise positive (0.877–0.942, NEG-24), GEN-trained emission recovery
(0.835–0.907), and S69-04-fixed span alignment validated on real speech (D1,
NEG-16). The receipt's own next step — phone-level heads + richer temporal
features under own preregistration — is the untested form.

(b) **Redesigned test (CPU, existing FREECAP captures).** GEN-domain only
(RT-trained prohibited): phone-level emission heads on FREECAP Z with oracle-span
labels (fixed-span recogniser, training-only), speaker/voice-disjoint split;
discriminative completeness head on path/tail features (per-token quantiles,
tail-residual, argmax agreement, full-vs-truncated path margin) evaluated paired
full-vs-TRUNC25 exactly as in `m3_complete_head_v1.json` (45-item test protocol,
enlarged if frames allow with the enlargement preregistered). Matched controls
on every table: alignment-likelihood functionals (bars 0.522/0.433/0.616),
length/clock predictor, shuffled-target negative. **Falsification rule:** paired
AUC <0.80 (usable-verifier bar as preregistered in the original screen) ⇒
frozen GEN-domain completeness verification dead at phone granularity; planned
M2's linguistic factor must then be judged behaviourally (battery-v2 content
leg) with no probe-AUC mechanism legit. AUC ≥0.80 with CI excluding 0.5 ⇒ a
completeness readout exists in-domain and M2/S0 mechanism legs may cite it as a
comparator. **GPU-h: 0** (captures exist; original M3 screens were CPU 0 GPU-h
beyond captures).

(c) **Why before planned M2 (EOS-2), sequenced after S0.** Planned M2 factorises
linguistic completion × acoustic end; its L-factor mechanism leg needs to know
whether *any* frozen GEN-domain completeness signal is readable with valid
phone labels before 2.5–4.0 GPU-h of factorised training are interpreted through
probe AUCs. R3 bounds that interpretation for free. It does not displace S0
(attention diagnostic, different object) and must not be cited as M2 evidence
either way beyond the comparator role stated.

### 5.3 Considered and rejected (no manufactured reruns)

- **H1 both-trim fix rerun** (donor+replay trimmed, content-leg endpoints, both
  seeds): the §67 form tested replay-only trim at −1.62% dose shift with adverse
  points (NEG-10), prevention is already supported (NEG-09), and planned M2
  supersedes it for late/cap endpoints with a mechanism mirroring TF (NEG-13).
  Information per GPU-h (≈1.4–2 GPU-h training) is dominated by M2. Rejected.
- **CFG decoupling rerun / C15E2 retry**: executed, acceptance failed narrowly
  (NEG-32). Rerunning the same arms is gate-shopping; new evidence would need a
  new mechanism (e.g. per-regime cfg), which is design work, not replication.
- **§69 steered-cell rerun**: D1 already executed the fix-only repair; residual
  failure is the anchor IQR/domain-shift diagnostic (~9 min CPU follow-up defined
  in `D1_RECEIPT.md`) plus held-nasal cardinality — Track-C §70 business judged
  apart from §13.43 EOS order, not an EOS replication warrant. Recorded as owed
  CPU diagnostic, gates not lowered post-hoc.
- **D4 SHIFT-END cell**: sibling of falsified ABL-TERM steering (NEG-21) on the
  same heads; scan384 distribution (NEG-22) already predicts sparse-head nulls.
  No new evidence; rejected.
- **G1 arm-level re-derivation**: receipts read directly this audit (NEG-28);
  `eos_len_mismatch_items=100` off-by-one check is folded into R1's fixed-codepath
  hygiene, not a standalone rerun — three FAIL legs stand regardless.
- **Threshold/counter sweeps** (any Δb, k-frame, floor): family dead by NEG-06
  (premature side) and NEG-05 (global cure); late-side anti-flicker counters
  carry an explicit prior to beat (longer tails) and no defect evidence. Rejected.

## 6. NOT verified in this audit

- Worker artifacts not re-read (Mac-only): FREECAP27 arm-level frames behind
  NEG-28/30 (receipt JSONs read; per-frame tensors not), D4 npz cells (~41 GB/cell),
  scan384 worker original (local copy read), oracle row-level values beyond
  receipts' medians, AR capture tap census (R2 step 1), EOSDUMP wav inventory for
  R1 (assumed per §71b receipt; verify at Stage −1 before queueing any recompute).
- Export-copy receipts: NEG-04/26/32/46 originals (`reviews/20261215_research/`,
  `reviews/20261214_measures/`) are absent from this checkout (post-cleanup);
  copies under `reviews/20261221_trackc_review/export/` were read and cross-checked
  against `STATE.md`/`FINDINGS.md`. Treat export fidelity as UNVERIFIED beyond
  digit agreement with those records.
- G2a status is verified NOT_TESTED in both local JSONs; whether an AR capture
  block exists on workers under another name is R2's census question, not assumed.
- RATE_FAST EOS-firing cell, confirmation-counter sweeps, SHIFT-END run: no
  receipt found in searched tree — recorded NOT-TESTED/UNVERIFIED, never inferred.
- Pocket Duplex rows (NEG-42): cross-project via UPB transfer records only;
  Duplex primaries not re-derived. Analogy-level relevance only.
- Checkpoint SHAs / bundle revisions / worker deployment symmetry: not checked
  (Mac-only). Any R2 capture fallback or R1 wav reuse must re-verify by hash at LAN.
- H8-lite (never run), planned S0/M0/M1/M2/T-1 (§13.43): no LAN entries exist yet
  (`PLAN.md` §13.43 recovery verdict) — this audit classifies history only and
  queueing authority for R1–R3 remains with the coordinator + gates above.
- No code was executed for this audit beyond reading receipts/JSON gates; no
  model was loaded, no listening performed.

## 7. Boundary every successor must respect

Established (cite with scopes above): NEG-06 (no premature headroom PT+AR),
NEG-13 TF joint mechanism (TF regime), NEG-28/30/17/19/21 frozen-form closures,
NEG-09 prevention trimming (chain recipe), NEG-32 cfg acceptance failures,
NEG-46 silent-tail cap anatomy (energy, conditional). Open (never cite closures
here): Level-II induction in all forms (planned M1/M2 §13.43, twin NEG-41),
internal omission rate (NEG-45), Part-A trigger (R1), G2a (R2), phone-level GEN
completeness (R3), PT-final certifiability (NEG-27), late/cap/babble shared-vs-
separate mechanism, words[] QA at ≥80% for any pool (NEG-39).
