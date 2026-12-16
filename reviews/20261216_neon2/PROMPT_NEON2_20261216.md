# UPB — Neon High co-investigator consultation #2 (2026-12-16, read-only)

You are an independent scientific co-investigator, NOT an approver and NOT only a reviewer: propose discriminating experiments and alternatives. Read-only: no edits, commands, launches or GO. First line: confirm END OF INPUT marker + file count. Classify statements MEASURED vs HYPOTHESIS. End with a verdict per question.

Context: UPB builds one universal compositional phonetic TTS backbone from few representative languages. Current evidence (receipt in FILE 1): (a) PV500 frame-cap locus = transformer backbone (clean double dissociation grafts); head/encoder grafts inert. (b) Section-28 parent-anchored EOS-logit matching: seed-11 caps 10->1 at lambda=0.03 with GT EOS drift -67% MSE, but seed-23 replication failed (caps 13 = unanchored control 13); at 4000 steps macro-PER fails identically to all previous recipes (+0.0285) despite small GT drift (MSE 0.048). (c) Lead B patching: single-layer host<->mod substitution partial; contiguous L6-L23 range substitution bit-exact both directions on 30/30 cells; integrity: seam shortening excluded, PER clause provisional (kab recogniser floor). (d) D1 codec tier QUOTABLE for sibilant identity; nasalisation cells validated+QUOTABLE x3; gemination t contrast-validated only.

QUESTIONS
Q1 (Lead B next discriminant): Range bit-exactness proves distributed prefix re-injection for this checkpoint/pair set. Rank the next causal probes: (i) prefix-token (encoder_output) patching implementation, (ii) range dose-response (alpha sweep on range, L0-23 vs L6-23 vs L12-23), (iii) cross-checkpoint range grafts under seam controls, (iv) attention-routing interventions. State what each outcome would change for training/architecture priorities, and the single most informative next run.
Q2 (PV4000 interior failure): GT EOS drift is small/opposite-sign at 4000 while free-running macro-PER fails with interior sub/ins/del dominance. Critique the planned prefix-rollout diagnostic (end-anchored Delta in {1,3,8,20,T}, paired noise, dual nulls W2+CTRL@2000, falsifiers zero-horizon and 5-frame) and propose alternatives/complements (duration/cursor probes from captures, TF-vs-free-running flow-loss growth). What result pattern would localize the interior failure?
Q3 (Boundary/prosody structure): Owner hypothesis: missing structural hierarchy phoneme -> syllable -> word boundary -> prosodic group -> utterance completion (boundaries as information, not silence commands) may drive rhythm/pause/EOS naturalness gaps. Rank minimal architecture-compatible interventions (typed boundary tokens/embeddings in existing lanes, inference-only boundary perturbations, temporal conditioning) with falsifiers, and the cheapest inference-only discriminant BEFORE any training. What would you measure first?
Q4 (EOS structural): Given seed-lottery caps (training-seed variance dominates), design the cheapest variance-decomposition study (training seeds x generation seeds x arms) that separates luck from mechanism, with stopping rules. Is multi-seed anchor worth it, or pivot to progression/cursor representations?
Q5 (Track S next training): All 4000-step recipes fail retention macro; 500-step operating point is fragile (caps). Propose the single cheapest informative next TRAINING experiment (micro-pool 100-500 steps, contrast-dense selection via existing atlas/cost tools, FR/Kabyle/Tamil options) with matched control, gates and falsifier. What would you stop doing?

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1: reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md (whole) =====
# E1 receipt — head/encoder transplants, cross-trajectory audit, patching sweep (2026-12-16)

Status: MEASURED components; causal reading narrowed, not closed. All generations
existing artifacts only; no parent checkpoint modified (derived checkpoints are new
files with transplant receipts under `exp/nc1/E1-DERIVED/` on dgx).

## 1. Seam controls and transplants (PV500, EMA, calibrated paired readout)

| graft | vs base (ΔPER, caps) | vs donor-side reference | reading |
|---|---|---|---|
| S1 CTRL@2k + W2 head | vs CTRL@2k: Δ +0.0000 [0,0], caps 5 vs 5 | vs W2: Δ +0.0007 CI crosses 0, caps 5 vs 2 | W2 head into the PV-clean CTRL@2k changes nothing → head-graft seam penalty ≈ 0 at this site |
| S2 W2 + B3@500 head | vs W2: Δ +0.0000 [0,0], caps 2 vs 2 | vs B3@500: Δ +0.0108 CI crosses 0, caps 2 vs 10 | child head into W2 does **not** transfer cap polarity |
| A2a B3@500 + W2 encoder | vs B3@500: Δ −0.0000, caps 9 vs 10 | vs W2: caps 9 vs 2 | W2 encoder does **not** rescue B3 caps |
| A2b W2 + B3@500 encoder | vs W2: Δ −0.0038 CI crosses 0, caps 1 vs 2 | vs B3@500: Δ +0.0070 CI crosses 0, caps 1 vs 10 | B3 encoder does **not** break W2 |

Caps polarity follows the base checkpoint (backbone + flow path) in all four grafts.
Encoder grafts exclude `cpe.lang_film.w` (shape mismatch: fr row added in child) —
lang_film stayed with the base in both directions; stated limit. No dedicated
encoder seam control (CTRL@2k + W2 encoder) was run, so the A2 reading is weaker
than S1/S2; the backbone seam control BB0 (CTRL@2k + W2 transformer, §3 below) is
queued with the backbone grafts.

## 2. Cross-trajectory audit R2 (W2 vs B3@500, 25 items × 2 seeds = 50 cells)

Report: dgx `readout-input-r0r5/cross_traj_b3500_r2.json` (panel sha `c63737b3…`,
config fingerprint `edd64d66…`). Discrete labels: H1_H2_AND_H4 44, H1_H2 3, H4 3,
H3 0, INCONSISTENT_WITH_TF 0, CLEAN 0.

**The discrete labels are saturated and must not be read as locus evidence.**
Broken = no EOS at end (conditional logit ≤ −1) OR any crossing strictly before
the end, applied to *conditional* teacher-forced logits at the serving threshold.
Parent on its own generated trajectory is "broken" in 46/50 cells (only 11/50
clean at end): free-running generation stops under cfg-guided logits, so the
conditional TF criterion is uncalibrated on generated trajectories. Generated-
trajectory cells are broken for both evaluators (45–47/50); GT cells are mostly
clean at end (46/50 both models) with broken driven by premature crossings
(parent 8, child 10).

Continuous paired end-margins (child − parent, same trajectory; negative = child
further from stopping):

| trajectory | mean | median | child lower | parent flow loss | child flow loss |
|---|---|---|---|---|---|
| GT | −0.263 | −0.190 | 36/50 | 0.2514 | 0.2529 |
| parent-generated | −0.754 | −0.637 | 41/50 | 0.1592 | 0.1610 |
| child-generated | −0.972 | −1.076 | 44/50 | 0.1465 | 0.1448 |

Reading (measured): (i) on identical GT acoustics the child conditional EOS
end-logit is already shifted down modestly — an evaluator-side stop-decision
shift exists independent of trajectory; (ii) the shift grows on generated
trajectories; (iii) the parent scores child trajectories as *less* OOD than its
own (flow 0.1465 vs 0.1592) — child acoustics are not garbage/off-manifold.
Together with §1: the locus is neither head weights nor encoder weights alone;
it sits in the backbone conditioning path and/or free-running dynamics
(duration stretch). The Δb threshold rescue (E1_DB_SCAN_20261216.md) remains the
logit-level compensation evidence; its free-running guided magnitude need not
equal the TF conditional shift above.

## 3. Queued next discriminants (2026-12-16, preflight OK, guard COMPLETE)

- dgx backbone grafts (`model.flow_lm.transformer.*`, 192 tensors swapped):
  BB1 B3@500+W2bb, BB2 W2+B3@500bb, BB0 CTRL@2k+W2bb seam control; PV500 GEN+SCORE.
- dgx2 patching: mod→host at L0/L6/L12/L18 (α=1), host→mod α=0.5 at L0/L18
  (single pair), and multi-pair (15 captured pairs) L6/L18 both directions α=1.

## 4. Activation patching sweep (K0L, pair kab_24280028, α=1 host→mod)

Controls: α=0 null reproduces the clean mod wav bit-exact (sha `8a387082…`);
L23 host→mod reproduces the clean host wav bit-exact (`16dbc226…`) and reverse
mod→host reproduces mod bit-exact. L23 sufficiency is by proximity to the output
(plumbing validation), not a commitment-site discovery.

L0/L6/L12/L18 host→mod: wav hashes all distinct from both clean wavs
(`df373333…`, `aa481437…`, `0a0e3009…`, `05f9a3b5…`); all stop at 44 frames/3.52 s
vs 49/3.92 s for both clean conditions (uniform shortening = seam signature to
control for). Kabyle L12 probe `zˤ|z` medial score (kab_probe_score `c9eca6c9…`,
probe npz sha `69c97dbe…`; historical STIT tree caveat as in prior readouts):

| condition | zˤ\|z score | retained Δ fraction |
|---|---|---|
| clean host (z) | −1.876 | 0 |
| clean mod (zˤ) | +4.339 | 1 |
| patch L0 | +0.696 | 0.42 |
| patch L6 | +0.607 | 0.40 |
| patch L12 | +0.843 | 0.44 |
| patch L18 | +1.770 | 0.59 |
| patch L23 (bit-exact host) | −1.876 | 0 |

Reading (n=1 pair, descriptive): single-site host substitution at ≤L18 attenuates
the modifier realisation strongly but does not abolish it — downstream layers
re-create part of the emphatic (all patched outputs still judged marked). The
Lead-B falsifier "patching the Δ at backbone sites does not move realisation"
does **not** fire. The uniform 5-frame shortening means attenuation is partly
seam degradation until the mod→host direction and α dose-response read out
(queued §3): if mod→host patches raise the host-run score toward +, sites
≤L18 are causal carriers; if scores only attenuate toward 0 in both directions,
the effect is seam-dominated.

## 5. Addendum (same day): reverse direction, α dose, MP failure fix, D1 incident

Mod→host patching (α=1, same pair; probe score `zˤ|z` medial, same scorer):
clean host −1.876 → L0 +7.542, L6 +8.424, L12 +8.387, L18 +4.209. The host run
crosses into clearly-marked territory and overshoots the clean mod score
(+4.339) at L0–L12 — directional creation, not symmetric seam collapse toward
0 (Neon Q4 criterion, `reviews/20261216_eos28/RECONCILIATION_20261216.md`).
Host→mod α=0.5: L0 +1.772 (monotone 4.339 → 1.772 → 0.696 across α=0/0.5/1);
L18 −0.768 (non-monotone vs α=1 +1.770 — late-layer dose anomaly, unresolved).
Integrity (non-target PER, alignment coverage, duration explanation) not yet
measured; scores above clean-mod also warn of possible probe overshoot on
seam-distorted acoustics. Multi-pair replication MP2 (15 pairs × L6/L18 × both
directions × α=1, per-pair entries so a single donor-frame refusal cannot kill
a batch — the first MP batch failed fail-closed on exactly that) queued dgx2
behind the D1 codec roundtrip.

D1 entry incident: first D1 roundtrip entry died WORKER_EXCEPTION (empty run
dir) — unescaped `{...}` dict braces in the inline results-writer python vs the
worker command `.format(run_dir=...)` (the Gate-0 incident class; entry
preflight did not catch it). Fixed in R1 by brace-doubling, verified by local
format simulation before enqueue. Preflight extension (format dry-run) is a
recorded tool gap.

Reading caveats added by Neon Q1/Q2 (adopted): parent flow loss on Y_c may be
diluted by stretched/capped tail frames (stratify interior vs tail before
"in-manifold" claims); all grafts so far leave `out_norm`/`flow_net`/parent
`lang_film.w` rows with the base — a clean BB double-null points there next,
before any abstract interaction claim.

## 6. Addendum: backbone grafts BB0/BB1/BB2 — clean double dissociation

`model.flow_lm.transformer.*` (192 tensors) grafts, PV500 calibrated paired:

| graft | vs base | vs other side |
|---|---|---|
| BB1 B3@500 + W2 backbone | caps **1 vs 10** (7 better, 0 worse, sign p=0.0156); ΔPER +0.0116 CI crosses 0 | vs W2: caps 1 vs 2, Δ +0.0008 ns |
| BB2 W2 + B3@500 backbone | caps **12 vs 2** (9 worse, 1 better, p=0.0215); ΔPER −0.0052 CI crosses 0 | vs B3@500: caps 12 vs 10, Δ +0.0056 ns |

BB0 seam control (CTRL@2k + W2 backbone): ΔPER +0.0033 CI crosses 0 vs
CTRL@2k, caps 2 vs 5 — seam clean. This is Neon outcome-table Pattern 1
(clean double dissociation): backbone transfer rescues and induces cap
polarity at clean PER in both directions, with the seam bounded by BB0.
Combined with inert head/encoder grafts, the PV500-cap locus is the transformer
backbone (conditioning→EOS-logit path), not `out_eos` weights, not the encoder
alone, and not child-acoustic garbage. Implication for §28: the parent-anchored
EOS-logit matching arm is locus-supported (its gradients update precisely this
path); the guided-logit audit decides whether the anchor must also cover the
unconditional pass.

## 7. Addendum: D1 QUOTABLE, multi-pair patching, guided audit, section 28 review

**D1 codec tier (identity leg `z_vs_rest`): QUOTABLE.** Roundtrip of the exact
563-file calibration panel (dgx1 receipt `real_real_reproduction_z_rest.json`
reproduced JSON-identical), codec calibration validated (AUC 0.9624, BA 0.9462;
ΔAUC −0.0328 within 0.05), cross Real→Codec recall 0.9395, twin FA 0.0382
(ΔFA +0.0107), coverage 1.0; pairs z|s PASS (0.9629/0.9425), zˤ|sˤ PASS
(0.9730/0.9797). Marking leg on roundtripped references (same tokens):
`zˤ|z` judged-marked 0.893 on zˤ (n=150), FA 0.071 on z (n=98); `sˤ|s` 0.684
(n=57), FA 0.043 (n=466). Reports: `reviews/20261216_codec_d1/REPORT.md` §6 +
worker `CODEC-D1-KAB/compare_report.json`.

**Multi-pair patching (15 captured pairs, all `zˤ|z`; MP2 52 PASS + MP3
frame-bounded retries 8 PASS).** Median retained fraction of the clean
host→mod probe-score contrast: MH L6 0.922, MH L18 0.979 (judged-marked
11/13 each); HM L6 0.369 (marked 9/13), HM L18 0.095 (marked 4/13). MP3 cells
(n=2) same direction (MH ≥0.94 retained). Reading: directional creation in
mod→host at both layers and majority abolition at L18 host→mod — not the
symmetric seam-collapse pattern; L6 host→mod still leaves downstream
re-creation (prefix re-injection), L18 substitution overrides it. Limits:
clean controls themselves misjudge on ~5/15 pairs (host scored marked), so
per-pair retained fractions are noisy where clean separation is weak;
integrity (non-target PER) unmeasured; all pairs are z-hosts. Per-pair table:
worker `readout-input-r0r5/mp23_analysis.json`.

**Guided-logit audit (full 25×2 cells, cfg=2.0).** GT paired end-margins
(child−parent): @500 cond −0.263 (36/50 lower), uncond −0.475 (46/50 lower),
guided −0.050 (30/50) — the unconditional branch drifted DOWN more than
conditional on GT, rejecting the Neon upward-uncond hypothesis on GT, while
the guided combination nearly cancels. @4000: cond +1.807, uncond +1.484,
guided +2.129 (child higher — opposite sign; interior macro failure is a
separate mechanism). Capped child trajectories: guided end margin on own Y_c
mean −5.87 (@500, n=17) / −9.28 (@4000, n=7). Generated-trajectory TF cells
remain mismatch-flagged (parent guided "broken" on own Y_p): TF-vs-serving
alignment/roundtrip gap — GT-anchored readings only. §28 anchor operates
teacher-forced on replay rows, i.e. inside the GT-valid regime; its falsifier
(gate iv) decides.

**Section 28 implementation review (Neon, `reviews/20261216_eos28impl/`):**
NOT-READY as first written — B1 calibration pass pinned an autograd graph
(fixed: `torch.no_grad()` + separate `anchor_calibration.json`), B2 λ rule
invalid (fixed: drift-scale rule in §28 addendum, λ=0.0012 preregistered;
weighted-ratio telemetry added), B3 bundle truncation (verified in source:
fp32 casts + clamp present). Non-blocking NB3/NB4/NB5 fixed in the same patch;
tests 65 green; deployed symmetric (objective3 `615d5e46…`, acquire3
`232add33…`, both workers identical). 6-step smoke queued on dgx.

## 8. Addendum: trainer revision 7 registration (ledger gate incident)

First arm attempt (stage R6P) was refused by the ledger gate: the §28 changes
to `upbn/objective3.py`/`acquire3.py` are not revision r6. Registered properly
following the r6 pattern: **revision 7** deployed beside r6 on both workers
(`v7/SOURCES.sha256` = v6 with exactly those two digests updated, 615d5e46… /
232add33…, digest `277f5540…` identical both workers, sha256sum -c clean),
stage **ANCHOR28** bound to r7 (includes R10+LATER), findings AE28-01..03
VERIFIED on r7, worker evidence `tests_worker_v7.json` (122 passed + mutations
detected, each worker own run), validation records M1/M2, repo evidence
regenerated on the dev machine (90 passed; two budget tests aligned to the
0f9ba44e fail-closed contract in `e281f9b3`). ANCHOR28 gate COMPLETE on both
workers; R6P gate still COMPLETE (no regression). Failed attempt dir moved
aside (`ANCHOREOS25-11.failed-gate-20261216`), arm requeued as R1 with fresh
eval arm names (output-dir uniqueness vs the failed entries).

## 9. Addendum: section 28 arm readout (λ=0.0012), nasalisation tiers, leakage

**ANCHOR-EOS λ=0.0012 (2000 steps, checkpoints 500/2000): caps NOT rescued.**
PV500 anchored@500: caps 10 vs B3@500 10 (ΔPER −0.0012 ns), vs W2 caps 10 vs 2
— gate (i) FAIL. PV2000: caps 2, ΔPER ns vs CTRL@2000 and W2 (regression guard
(iii) clean). FR2000: PER 0.105, caps 1/100 (guard clean). Telemetry
anchor_eos (training replay batches): step500 0.063, step1000 0.218 — drift
only partially suppressed at this λ. Gates (i) fails, (iv) proper GT
end-margin measurement on the anchored checkpoint queued (CROSSANCHOR500);
dose-response arm λ=0.01 @500 steps queued (ANCHORHITRAIN + PV500/FR500
evals): if TF drift is eliminated there yet caps persist, the §28 falsifier
fires and the locus pivots to free-running trajectory dynamics. Scoring of
the R1 generations was recovered manually with `preserve_score.sh` after an
expect-path arm-name mismatch marked GENs INCONCLUSIVE (generations
themselves COMPLETE, 188/188 wavs; no regeneration).

**Nasalisation codec tiers: QUOTABLE ×3** (ɑ̃|a AUC codec 0.9813, ɔ̃|ɔ 0.9832,
ɛ̃|ɛ 0.9446; cross recall ≥0.92, coverage 1.0; œ̃|œ rejected real-side,
excluded). Worker `CODEC-D1-FRNASAL/nasal_codec_summary.json`.

**Speaker leakage (calibrated RawNet3, FR AUC 0.998 / IT 0.994):** donor and
unseen-speaker NO_LEAKAGE_DETECTED (median gaps +0.139/+0.140); parent
cross-language MIXED_OR_AMBIGUOUS (gap +0.038, leakage 11/40, coverage 0.675,
weakness concentrated in 13 FLEURS prompts). Unseen≈donor parity survives;
parent collapse is neither quotable nor wholesale donor snap-back
(`reviews/20261216_voice_leakage/REPORT.md`).

## 10. Addendum: dose-response to lambda=0.03 rescues caps; patching integrity

**ANCHOR-EOS dose-response @500 steps (PV500 calibrated caps / ΔPER vs B3@500):**
λ=0.0012 → 10 caps (−0.0012 ns); λ=0.01 → 4 caps (+0.0086 ns); **λ=0.03 → 1 cap**
(0 worse / 7 better, sign p=0.0156; +0.0052 ns vs B3, −0.0056 ns vs W2 2 caps).
Gate (i) PASS at λ=0.03. GT-panel cond MSE-diff: B3 0.104 → anchored λ0.0012
0.028 → λ0.01 0.029 (GT drift saturates early; training-batch equilibrium
anchor_eos stays 0.05–0.13 across λ — the free-running cap response tracks
anchor strength, not GT MSE alone). Production arm λ=0.03 @2000 steps queued
(ANCHORXL2K-11 + PV500/PV2000/FR2000 evals) under stage ANCHOR28.

**Patching integrity (60 cells, `reviews/20261216_patch_integrity/`):**
frames ratio median 0.971 (target aligned 60/60, deletions unchanged,
coverage patched 0.949 vs clean 0.943) — seam shortening/clipping does NOT
explain the probe-score movement (ΔPER vs probe-retained ρ≈0). Non-target PER
deltas positive (median +0.04…+0.17 by cell) but the Kabyle recogniser fails
its floor (INVALID_EVALUATOR, real PER 0.455 > 0.40): criterion-3 PER clause
provisional. Duration/coverage clauses hold.

## 11. Addendum: production arm XL2K readout — section 28 gates

**ANCHORXL2K (λ=0.03, 2000 steps, stage ANCHOR28):**

| cell | result | gate |
|---|---|---|
| PV500 (ckpt500) caps | **1 vs B3@500 10** (0 worse/7 better, p=0.0156), ΔPER +0.0024 ns vs B3, −0.0083 ns vs W2 (caps 1 vs 2) | (i) **PASS** |
| PV2000 caps/macro | caps 5 vs CTRL@2k 5, vs W2 2 (Δ+3); ΔPER −0.0045 ns vs CTRL, −0.0038 ns vs W2 | (iii) macro **PASS** (guard); caps at 2000 not rescued — operating point remains 500 |
| FR2000 | PER 0.1112 vs CTRL@2000 0.1069, Δ +0.0043 [−0.0042,+0.0130] ns, caps 2 vs 1 | (ii) **PASS** |
| TF drift (ckpt500, CROSSXL2K500) | GT cond end-margin child−parent mean −0.011 (median −0.051, 32/50 lower); GT logit MSE 0.0347 vs B3 0.104 (−67%) | (iv) **PASS** (cond; guided@XL2K not measured) |

Decision: **§28 ANCHOR-EOS at λ=0.03 is a validated PV500-cap rescue** within
the tested recipe/seed/panel; no serving threshold change, no checkpoint
promotion claim (research arm only). The 2000-step caps regression vs W2
(5 vs 2, same as CTRL@2k) bounds the operating point discussion to 500 steps
for caps, while macro-PER holds at 2000. PV4000 interior failure remains
separate/unlocalized. Next discriminants (not launched): guided audit on
XL2K@500, seed replication of XL2K@500, λ=0.03 @4000 only under a new
preregistered decision (macro interior failure is the blocker there).

**Gemination measurer:** extractor shipped+tested; STIT contrast validates t
only (p rejected on permutation null, k on unseen-word); identity_calib
rejects all at BA gate. Provisional, no joint/F5 cell yet (§5 of panels
report; docs §26).

## 12. Addendum: seed-23 replication FAILED — rescue is seed-11 specific

ANCHORXL2K seed-23 (dgx2, parent path FROM-PEER hash-identical, R1 after a
parent-path failure): PV500 caps **13 vs W2 2** and vs seed-11 XL2K 13 vs 1
(11 worse/0 better, p=0.000977); PV2000 caps 12 vs W2 2; ΔPER ns everywhere.
Per the preregistered replication rule this is FAILURE (≥8): the λ=0.03
cap rescue does not replicate across seed. Downgrades §11: §28 ANCHOR-EOS
is a seed-11 result; no operating-point or recipe claim survives. Guided
XL2K@500 (dgx): GT guided end-margin mean +0.089/median −0.028 (cond −0.011)
— gate (iv) holds at seed 11 in all branches; irrelevant to the seed failure.

## 13. Addendum: B3 seed-23 control — anchor inert at seed 23

B3 recipe (no anchor) seed 23 @500: PV500 caps **13 vs W2 2** (ΔPER ns) —
identical cap count to anchored seed-23 (13; paired sentences split 4/4).
So at seed 23 the anchor is inert, while at seed 11 it moved caps 10→1.
Caps at 500 steps are therefore seed-lottery at the training-seed level
(B3: s11 10, s23 13; anchored: s11 1, s23 13), and the seed-11 rescue cannot
be separated from a seed×treatment interaction with n=2 seeds. §28 claim
remains downgraded (§12): no operating point. A multi-seed anchor study
(≥3 seeds/arm) would be required to estimate any average effect — not
launched; budget discipline.

## 14. Addendum: XL@4000 — macro gate FAIL, anchor line closed for retention

ANCHORXL4000 (λ=0.03, 4000 steps): PV4000 macro Δ vs W2 **+0.0285
[+0.0119,+0.0457]** — CI-upper exceeds the +0.015 bound; vs B3@4000
+0.0035 ns (identical failure). Caps 4 vs W2 2. Per the preregistered
extension rule: **the anchor does not rescue the 4000-step interior macro
failure; the anchor line is closed for retention.** Remaining §28 value is
the seed-11 PV500 cap phenomenon (§10–13), itself seed-specific. PV4000
interior localisation (guided audit: opposite-sign GT shift +1.8; interior
sub/ins/del dominance) remains the open Track-S blocker, now explicitly not
an EOS-logit-drift problem at the GT-anchor level.

## 15. Addendum: range patching L6–L23 bit-exact; guided@2000 clean

Contiguous range substitution (18 sites, α=1, single pair): RANGEHM wav =
clean host bit-exact (`16dbc226…`), RANGEMH = clean mod bit-exact
(`8a387082…`). Single-layer patches only attenuated/created partially;
substituting the whole L6–L23 span switches the realised condition exactly
in both directions. Under Neon Q4 patterns this is the distributed
re-injection pattern: every layer re-reads prefix conditioning, so only
range substitution overrides it — Lead-B causal site = prefix/range, not a
single block. (Prefix-token patching remains the cleaner follow-up design;
range patching is its proven proxy here.)

Guided XL2K@2000 (GT): cond −0.043, uncond −0.036, guided −0.050 (medians
−0.057/−0.068/−0.122) — gate (iv) holds in all branches at 2000 too.

## 16. Addendum: multi-pair range patching 30/30 bit-exact; XL4000 GT drift small

Range L6–L23 α=1 on all 15 captured pairs, both directions: **30/30 wav
bit-exact** vs the donor-condition clean generation (worker
`readout-input-r0r5/range_mp_exact.json`). Single-layer substitution was
partial (HM retained medians 0.37@L6 / 0.095@L18; MH creation 0.92–0.98);
the full span switches the realised condition exactly. Neon Q4 reading:
distributed prefix re-injection — each layer re-reads prefix conditioning,
so only range substitution overrides it. Integrity (§10): shortening/clipping
excluded as explanation; PER clause provisional.

XL4000 GT audit: cond end-margin mean −0.101 (med −0.046), MSE 0.048 —
small GT EOS drift despite macro-PER failure, consistent with §14 (interior
failure is not GT-visible EOS drift). Guided XL2K@2000 all branches ≈0 (§15).

## Not verified

Encoder seam control; MP3 truncation effect on
the 8 retried pairs (intervention bounded at donor frames); guided-TF on
generated trajectories (TF/serving mismatch unresolved); nasalisation codec
tiers (roundtrip queued); §28 smoke/arm outcomes.

===== FILE 2: FINDINGS.md lines 286-345 (leads) =====
## Promising leads (2026-12-16; measured components, causal reading still open)

Two results from the December EOS/activation nights are registered here as
priority scientific leads — not conclusions — because each could generalise
beyond the checkpoints and languages tested. Each carries its falsifiers;
§26/§27 of `docs/SUPERVISED_TRACK.md` and PLAN §13.17 own the follow-ups.

**Lead A — EOS stop-decision calibration + temporal stretch.**
MEASURED: (i) shifting the EOS threshold by −1/−2 logit units (bias-equivalent,
zero seam: no weight touched) monotonically rescues PV500 clean-ending caps
at both seeds (calibrated caps 4→2→1 and 6→3→1) at zero measured PER cost,
with a clean French guard (ΔPER −0.0005 ns, caps 1 vs 1)
(`reviews/20261215_research/E1_DB_SCAN_20261216.md`); (ii) on the shared cap
items, B3@500 generations stretch in time (median 125 vs 84 frames vs W2 on
identical items) with indistinguishable normalised cursor position and
final-token mass — stretch, not cursor stall. LIMITS: threshold shift is a
diagnostic, not a serving change (tuning it on PV would need its own
validation); head weights barely moved (rel-delta 0.009 @4k) so the locus may
be conditioning-z drift moving effective logits, not the head itself.
STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`): head and
encoder grafts in both directions are inert for caps (polarity follows the base;
S1 seam ≈ 0), so the head-weight form of the locus is falsified; the discrete
cross-trajectory labels saturate (parent broken on own trajectories 46/50 —
conditional TF criterion uncalibrated on generated trajectories), but continuous
paired end-margins show the child conditional EOS logit shifted down even on
identical GT acoustics (mean −0.26, 36/50 lower; −0.75 on parent trajectories)
with child acoustics not off-manifold for the parent (flow 0.1465 vs 0.1592).
Backbone grafts then READ OUT as a clean double dissociation (BB1 rescue
10→1 caps, BB2 transfer 2→12 caps, PER clean both ways, BB0 seam clean:
ΔPER +0.0033 ns caps 2 vs 5) — locus = transformer backbone
(`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md` §6). **Section 28
parent-anchored EOS-logit matching (λ=0.03, trainer revision 7) then rescued
PV500 caps in the matched arm (1 vs B3 10, p=0.0156; FR/PV2000 guards clean;
TF GT drift −67% MSE) — receipt §10–11.** Dose-response: λ 0.0012→caps 10,
0.01→4, 0.03→1. Research arm only; no serving/promotion change. **Seed-23 replication FAILED
(2026-12-16, receipt §12): caps 13 vs seed-11 1 (p=0.000977) — the rescue is
seed-11 specific; no operating-point claim.**
FALSIFIERS: reverse transplant (W2 + child head) does not transfer cap
polarity; Δb rescue vanishes under the CTRL@2k seam control reading; the
cross-trajectory audit shows ℓ_c clean on GT/parent trajectories and
ℓ_p failing on child trajectories (then the locus is teacher-forced-invisible
trajectory drift, and threshold compensation is symptomatic only).

**Lead B — modifier geometry preserved at the encoder, lost downstream.**
MEASURED: contrast-Δ (host+modifier − host) alignment W2→K0L over 20 Kabyle
pairs: encoder_output Procrustes residual median 0.248 with Δ norm amplified
×1.22 and unchanged Δ-vs-host orientation; downstream (flow probe, last
transformer block, z_pre_eos) residuals ≈0.7–0.94 where frames align, with
heavy alignment attrition (26/74 candidate rows) (`D3_CAPTURE_FIRST_20261216.md`,
consistent with Probe P2). LIMITS: n=1–4 at depth; parent captures use
null-language conditioning (no kab in W2 mapping); observational geometry,
not causation. STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`):
same-checkpoint patching validated (α=0 bit-exact; L23 both directions
bit-exact); host→mod substitution at L0/L6/L12/L18 moves the `zˤ|z` probe score
from +4.34 (clean mod) to +0.70/+0.61/+0.84/+1.77 (n=1 pair, descriptive) —
attenuated, not abolished, with uniform seam shortening (49→44 frames) as a
confound. Directional creation measured at n=1: mod→host patching drives the
host run from −1.88 to +4.2…+8.4 (past clean mod +4.34) at L0–L18 — not the
symmetric seam-collapse pattern; α=0.5 monotone at L0, anomalous at L18;
integrity/multi-pair (MP2) and D1 codec closure pending

===== FILE 3: docs/SUPERVISED_TRACK.md sections 26-28 =====
## 26. Block E1-EOS-CAUSAL: locate the free-running EOS/retention drift before any new loss (DESIGN 2026-12-16, HELD pending Neon validation; DGX1)

**Phenomenon to explain (measured across B1/B2-B/B3).** Parent-panel (PV)
free-running retention degrades by 4k steps (macro ≈+0.020…+0.025 FAIL)
while teacher-forced parent loss improves or stays flat; PV500 caps fail
in every arm at 500 steps (Δ+6…+9 calibrated caps vs W2) even where PV500
PER passes; French acquisition is real by 500 steps. Halving donor dose
removes the TF memorisation pattern without rescuing PV4000 (D3, causal
scope corrected). Four candidate loci, deliberately separated here:
- **H1 stop-head alteration:** the EOS head (`out_eos`) itself drifts with
  steps, shifting logit calibration on otherwise intact inputs.
- **H2 input-representation drift:** encoder/backbone conditioning (z)
  drifts in norm/direction, so an intact head reads out-of-distribution
  inputs (the tomography ‖Δz‖/norm-inflation observations live here).
- **H3 TF/free-running mismatch (exposure bias):** teacher-forced metrics
  are blind to autoregressive compounding; identical TF behaviour coexists
  with diverging free-running trajectories.
- **H4 acoustic-trajectory deterioration:** flow sampling itself degrades
  (duration/RMS/phone-density drift) independently of the stop decision.

**Stage A0 — reuse first (CPU, zero GPU).** `artifact_index.py` inventories
(both workers, done 2026-12-16: dgx 572 runs/282 recognitions, dgx2 274/36);
`eos_temporal_stress.py` over existing PV500/PV4000 recognitions (CTRL/B2B/B3
+ CTRL@2k); `weight_delta.py` parent→child per arm grouped (EOS head /
encoder / backbone norms and cosines at 500/2k/4k); `exposure_replay.py`
expected passes per arm from saved configs. No generation in A0; its output
selects which Stage-A arms are worth GPU time.

**Stage A1 — EOS-head transplant (H1).** Derived copy of CTRL@4000 (and
B3@4000) with the parent W2 `out_eos` head weights transplanted (donor
checkpoint never modified; derived file + parity control: identity
transplant child→child must reproduce the child readout). Generate PV4000
(+PV500) panels, score caps/PER/macro vs W2. Restoration ⇒ H1 supported.
**Stage A2 — conditioning transplant (H2).** Mixed checkpoints: child
backbone+head with parent encoder, and parent backbone+head with child
encoder (weight mixing via the existing derive/merge tooling, construction
recorded verbatim). Same PV panels. The 2×2 (head × conditioning source)
with A1 separates H1 from H2.
**Stage A3 — prefix-rollout probe (H3).** Force k ground-truth Mimi frames
from real PV targets, release free-running for m frames; measure EOS-logit
and latent divergence vs horizon m for parent vs child. Divergence growth
from an identical TF start ⇒ H3 component quantified. Runner is new code:
pure tests + one smoke entry read before the measured run (pattern of
`cfg_tomography.py`).
**Stage A4 — TF EOS audit.** Per-language teacher-forced EOS loss/margin on
PV-slice items (existing split-loss slices extended to PV languages),
parent vs child at 500/2k/4k. H1/H2 predict TF-EOS degradation somewhere;
H3 predicts TF-EOS intact while A3 diverges.

**Decision table (primary: PV4000 macro + caps; guard: FR PER regression
≤+0.01 vs the unmodified child).** Head transplant rescues caps/macro →
H1 locus. Encoder-swap rescues → H2. Neither rescues but A3 diverges from
identical prefixes → H3 dominant. TF-EOS (A4) degrades in the rescued
configuration's locus → corroborates. Mixed outcomes are reported as
mixed; no single-cause claim without its intervention. **Stage B**
(training-side EOS calibration / stop-head regularisation / scheduled
sampling — choice follows the locus) is a separate preregistration (§28)
written only after Stage A readout. Budget Stage A: A0 CPU 0; A1/A2 ≈0.6
GPU-h; A3 smoke+run ≈0.5; A4 CPU/GPU-minutes ≈0.1; **total ≤1.5 GPU-h**,
DGX1, under the 380 envelope (guard COMPLETE before queueing). Launch
requires: this section Neon-validated, each new runner smoke-read on ONE
entry first, derived checkpoints as new files with equality/parity proofs,
no parent checkpoint ever overwritten.

## 27. Block D1-DIAG: complementary diagnostics on DGX2 (DESIGN 2026-12-16, HELD pending Neon validation; zero training)

Four inference/CPU diagnostics that unblock measurement for §26 and for
composition claims, each independently gated; none trains anything.

- **D1 codec ceiling (CPU, 0 GPU-h).** Real panel audio → Mimi
  encode/decode → roundtripped WAVs (`codec_ceiling.py`); `identity_calib`
  calibrate on real vs roundtripped (FR donor + PV subsets); report
  threshold/AUC/balanced-accuracy deltas per symbol. Closes the
  "real recordings only (no codec condition)" limit before any probe is
  trusted on generated (codec-passed) audio. Fail-closed: a symbol whose
  calibrated rule does not survive the codec is marked codec-fragile and
  excluded from later gates.
- **D2 voice-invariance panels (GPU ≈0.5).** `challenge_generator.py
  prompt_pairs`: French donor contrast rows × {donor-language,
  parent-language, unseen-speaker} prompts (unseen speakers disjoint by
  construction, fail-closed). Generate + score on dgx2; report per-contrast
  prompt gap (donor-prompt vs parent-prompt recall, twin FA) via the
  calibrated identity readout where D1 permits, else PER-by-condition
  descriptive. This is the control that separates a reusable phonetic
  representation from donor-speaker/prompt entanglement.
- **D3 activation capture → patching (GPU ≈0.6, staged).** Observational
  capture first (`activation_capture.py`: encoder output, conditioning,
  backbone layers × flow timesteps, pre-EOS; matched host/mod pairs,
  parent vs child) analysed with `activation_analysis.py` contrast-Δ
  alignment (including Δ-vs-host angles). Causal patching (backbone sites,
  `intervene.py` marker/quarantine pattern extended beyond the encoder)
  only if capture discriminates a locus; patching runner is separate code
  + smoke + review. Feeds §26 H2/H3 localisation as its DGX2 complement.
- **D4 zero-shot compositional holdout (GPU ≈0.4).** Existing checkpoints
  only (W2, CTRL/B3@500/1k, K0L): `unseen_combos` panels (host×modifier
  combos absent from a stated training manifest) + synthetic-IPA strata
  labelled diagnostic-only. Read per-combo recall/FA into
  `capability_atlas.py` rows (evidence grades, not verdicts) to measure
  current compositional transfer before any composition training design.
  Trait-general measurer gaps (which traits have calibrated joint probes
  beyond pharyngealisation) are inventoried in
  `reviews/20261216_measurers/` and reviewed with Neon alongside §26.

Budget DGX2: **≤1.5 GPU-h** total (D1 CPU-only), guard COMPLETE per stage.
Launch requires: this section Neon-validated; D1 runner deployed symmetric
and smoke-read (CPU) before D2/D4 scoring relies on it; D3 capture runner
one-entry smoke read before the measured run; panel manifests hashed and
recorded. FR remains a testbed throughout: no diagnostic here promotes a
checkpoint, a language, or a serving change.

### 26.1 Amendments after Neon validation + Stage A0 (2026-12-16; supersedes Stage-A ordering above)

Neon verdict on §26 as first written: **FAIL for GPU stages** (A0 PASS-WITH-FIXES);
on §27: PASS-WITH-FIXES (`reviews/20261216_measurers/NEON_EOS27_RAW_20261216.txt`
+ reconciliation). Stage A0 is complete (zero GPU) and changes the design:

- **Two phenomena, separated.** PV500 caps (23–24/188 every arm, 18 items
  identical across CTRL/B2B/B3, hyp/ref≈1, tail_ins≈0: clean-ending caps,
  EOS did not fire) are the EOS target — tested at **500 steps** (B3@500:
  caps 10 vs 2 calibrated, macro clean, minimal seam drift), not @4000
  (caps 3 vs 2, no power). PV4000 macro failure (+0.025) decomposes
  (A0 receipt) into interior substitutions/deletions/insertions
  (B3@4000 vs W2: sub +102, ins +95, del +79; sw del +48 with tail_del −2)
  with tail deletions a minority (+40 tokens) — EOS-head grafts on @4000
  are **not** the primary macro-PER test.
- **F1 A0 hard gate (done):** decomposition, cap taxonomy + cross-arm
  overlap, weight trajectories incl. targeted `out_eos` tensors (rel-delta
  0.0094 @4k vs encoder group 0.151 — head barely moved), per-language
  replay passes (epoch-cycled sampler ⇒ passes are uniform across
  languages within an arm; the sw/xh smaller-pool hypothesis is refuted
  for unstratified CTRL/B3 subsets). RAW-vs-EMA PV500 caps remain
  unmeasured (no RAW PV generations exist — a Stage-A candidate, §26 A1b).
- **F2 targets:** PV500 caps → B3@500 (+CTRL@500 control); PV4000 macro →
  B3@4000 via cross-trajectory audit (below), not head grafts. Duplicate
  CTRL@4000 grafts dropped.
- **F3 seam controls (mandatory before any transplant reading):** S1
  CTRL@2000 seam-compatibility control (graft W2 head/encoder into the
  PV-clean CTRL@2k; degradation there measures seam penalty directly);
  S2 reverse transplant (W2 + child head must reproduce the child failure
  polarity); S3 zero-seam H1 tests first — scalar EOS-bias shift Δb and
  affine logit calibration at inference, plus Procrustes-aligned frozen
  probe `H_p(R·h_c)`. Module boundaries verified in checkpoint keys:
  `cpe.*` encoder (36), `model.flow_lm.transformer.*` backbone (192),
  `model.flow_lm.flow_net.*` flow head (66), `out_eos` (2), `out_norm` (2);
  conditioning is prefix self-attention (objective3 assemble), so routing
  capture (§27 D3) targets prefix-attention mass. A rescue failure without
  S1–S3 controls is uninterpretable and must not be read as H3.
- **F4 cross-trajectory audit replaces naive A3:** teacher-force both
  models (W2, child) on {GT, Y_W2, Y_child} PV trajectories: EOS logits
  ℓ_p/ℓ_c on all three + parent flow-loss OOD score ℒ_p(·) (timing-invariant).
  Reading: ℓ_c broken on GT/Y_p ⇒ H1/H2; ℓ_p also fails on Y_c ⇒ H4;
  only ℓ_c(Y_c) fails ⇒ pure H3. Prefix-rollout (end-anchored Δ∈{1,3,8,20,T},
  paired noise) secondary, with dual nulls W2 **and CTRL@2000**, statistics
  = stop-time error, ℒ_p growth, norm/cursor growth; H3 falsifiers:
  zero-horizon failure at Δ=1, or failure already at 5-frame horizon.
- **Revised budget:** A0 0; S3 bias scan + A1@500 grafts+controls ≈0.5;
  cross-trajectory (TF evals, cheap) ≈0.3; rollout if needed ≈0.4;
  **≤1.5 GPU-h unchanged**, DGX1. Stage B (§28) still follows the locus.

### 27.1 Amendments after Neon validation (2026-12-16)

- **F5 D1 three regimes + tiers:** Real→Real, Real→Codec (real-calibrated
  probe on roundtripped), Codec→Codec (codec-calibrated, speaker-disjoint).
  Codec path must be the exact inference Mimi path (verify continuous vs
  RVQ at smoke). Gates: AUC ≥0.90, BA ≥0.85, target recall ≥0.80, twin
  FA ≤0.15 (ΔFA ≤+0.05), ΔAUC ≥−0.05, alignment coverage ≥95%.
  Tiers: `QUOTABLE` (Real→Codec passes) / `CODEC_CALIBRATED` (only
  Codec→Codec) / `CODEC_FRAGILE` (excluded from confirmatory gates).
- **F6 D2 disentangling:** conditions read as seen-donor-speaker (donor),
  unseen-donor-speaker, unseen-parent-speaker (parent, cross-language);
  per-condition caps/duration/coverage reported beside PER. A
  **speaker-leakage check** (sim(gen,prompt) vs sim(gen, donor voices)) is
  required before any voice-invariance claim — no packaged speaker
  evaluator exists in STIT/UPB today, so D2 readouts stay descriptive
  (PER-by-condition) until that instrument is built; covert
  voice-switching would otherwise pass a prompt-gap test. W2 baseline
  generation deferred (descriptive first pass).
- **F7 D3 attention routing from the start:** capture per-frame attention
  cursor (center-of-mass over prefix positions), entropy, final-token
  mass, and target-token mass/value-norm (prefix self-attention verified
  in `upbn/objective3` assemble) alongside layer activations; capture both
  TF and free-running trajectories on A0 failing-vs-clean PV500 cap items;
  patching (when reached) validates same-checkpoint counterfactuals before
  cross-checkpoint grafts. D3 runs parallel to D1 (no D1 dependency).
- **F8 D4 union check:** unseen-combo absence verified against the union
  of parent+donor training manifests (fail-closed file construction);
  combos without a D1-closed joint probe are `DIAGNOSTIC/EXPLORATORY`
  only — no composition verdict. Trait-general priorities (Neon Q7):
  nasalization first (French/Portuguese-type panels, oral twins excluding
  nasal-adjacent contexts, coda-insertion guard), quantity/gemination
  second (split vowel/consonant, rate-normalized, phrase-position
  stratified), both gated through D1; PER/marking-only claims forbidden
  meanwhile (§27 D4 readouts are atlas evidence rows, not verdicts).

## 28. Stage B (training-side EOS): parent-anchored EOS-logit matching (PREREGISTERED 2026-12-16, HELD)

Design source: Neon co-investigator consultation 2026-12-16
(`reviews/20261216_eos28/`, ranking (a)>(b)>(c)>(d) adopted in reconciliation).
Launch order is binding: BB0/BB1/BB2 grafts + guided-logit TF audit read out
FIRST; trainer implementation with pure tests + independent source review
(REVIEW_POLICY) before any training entry; one 6-step smoke read before the arm.

- **Arm ANCHOR-EOS (first matched training arm):** B3 recipe exactly
  (parent W2, donor share 0.25 replay mix, seed 11, LR/steps as B3) PLUS one
  added term: on replay batches only, match the child's conditional EOS logit
  trace to the frozen parent's on the same inputs (same dropout mask; if the
  trainer's CFG/text-voice dropout pass exists, anchor BOTH conditioned and
  unconditioned passes so `l_uncond` cannot drift up and defeat `l_guided`).
  `λ` fixed by a stated calibration at the smoke: anchor loss ≈10–30% of the
  native EOS BCE at step 0, recorded; no mid-run tuning. Checkpoints
  500/2000 (4000 only if gates pass at 2000 and a separate decision is recorded).
- **Matched control:** B3 seed-11 existing checkpoints (500/2000/4000 exist;
  no retrain). Same panels/seeds for scoring.
- **Acceptance gates (all required):** (i) PV500 calibrated caps vs W2:
  Δcaps ≤ +2 AND material drop vs B3@500 (10 caps); (ii) FR guard: ΔPER vs
  CTRL@2000 within +0.01 (paired CI); (iii) PV@2000 macro-PER regression
  guard: CI upper ≤ +0.015 vs W2 (the §22 retention bound) — a guard, NOT a
  PV4000 rescue proof; (iv) TF anchor success measured: paired end-margin
  |Δ| < 0.05 vs parent on GT for cond (and guided once the audit exists).
- **Falsifier (Neon):** TF drift eliminated per (iv) yet gate (i) fails, or
  (i) passes only by regressing (ii)/(iii) → TF-visible EOS-calibration drift
  refuted as the PV500-cap cause; pivot to free-running trajectory dynamics
  (prefix-rollout / stretch), no λ escalation. If TF drift is NOT reduced,
  the arm is INCONCLUSIVE (under-weighted/conflicted), not a refutation.
- **Budget:** implementation + smoke ≈0.3 GPU-h; arm to 2000 steps ≈2–3 GPU-h
  (estimate from B3 realised rates, re-read guard before queueing). PV4000
  interior failure stays a separate localisation question (guided-TF on
  B3@4000) — no 4000-step arm is authorised by this section.
- **λ calibration addendum (2026-12-16, Neon impl-review B2):** the step-0
  record is a fork-identity sanity check only (student ≡ parent ⇒ anchor ≈ 0
  by construction) and smoke steps 1–6 cannot calibrate λ (warmup-suppressed,
  quadratic in drift). λ is instead set from the measured drift scale at the
  target horizon: anchor_eos MSE between B3@500 and W2 conditional EOS logits
  on GT panel traces = 0.104 (median 0.096); native EOS BCE at step ~500 from
  B3 telemetry ≈ 0.0057 with eos_weight 0.1 (weighted denominator 0.00057).
  λ = 0.0012 ⇒ weighted ratio λ·anchor_eos/(eos_weight·eos) ≈ 0.22 at the
  B3@500 drift scale (band 0.1–0.3 ⇒ λ ∈ [0.0005, 0.0017]). Recorded before
  the arm; gate (iv) verifies the drift actually shrinks (else INCONCLUSIVE).
  Smoke READ CLEAN 2026-12-16 (`SA-E1-DGX-ANCHORSMOKE`, dgx
  `_smoke/ANCHOREOS-SMOKE.20261216T082349Z`): fork-identity anchor_eos = 0.0,
  weighted ratios steps 3–5 ∈ [0.13, 0.24] at λ=0.0012, config limitation
  keys present. Arm ANCHOREOS25-11 (2000 steps) + PV500/PV2000/FR2000 evals
  queued on dgx behind it.
- **Replication addendum (2026-12-16, after XL2K gates):** seed-23 replication
  of the λ=0.03 recipe (2000-step schedule, checkpoints 500/2000, PV500/PV2000
  evals) on dgx2, plus the guided-logit audit of XL2K@500 on dgx. Replication
  success = PV500 caps ≤3 vs W2 ≤2±multi-seed variation with FR/PV guards
  clean; failure = caps back at B3 level (≥8) → §28 rescue is seed-specific,
  no operating-point claim. **READ OUT 2026-12-16: FAILURE — seed-23 PV500
  caps 13 vs W2 2 (11 worse/0 better vs seed-11 XL2K, p=0.000977), PV2000
  caps 12; PER clean both.** The λ=0.03 rescue does not replicate across
  seed; §28 stands as a seed-11 result only. No B3-seed23 control exists
  (skipped by design in B1–B3); comparison is vs W2 caps and the seed-11 arm.
- **Extension addendum (2026-12-16, after seed-23 failure):** (a) matched
  control B3 recipe seed 23 (no anchor), 500 steps + PV500 eval — without it
  the seed-23 anchor result has no baseline (caps ≥8 could be anchor-inert or
  anchor-partial vs an unknown seed-23 level). (b) ANCHORXL@4000: λ=0.03,
  4000-step schedule, checkpoints 2000/4000, gates = PV4000 macro-PER CI
  upper ≤ +0.015 vs W2 (the §22 retention bound that B3/CTRL/B2B all fail at
  +0.020…+0.025) AND FR@4000 Δ vs B3@4000 within +0.01. A pass would extend
  the anchor claim to the interior macro failure; a fail closes the anchor
  line for retention (caps-only, seed-11 phenomenon).
- **Rejected first arms (recorded):** (b) terminal-margin hinge (blunt,
  can raise global bias → premature crossings/tail deletions); (c) EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus); (d) duration/stretch
  penalty (ill-posed under teacher-forced flow-matching without rollouts).
