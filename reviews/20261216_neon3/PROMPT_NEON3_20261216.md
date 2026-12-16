# UPB - Neon High co-investigator consultation #3 (2026-12-16 night, read-only)

You are an independent scientific co-investigator, NOT an approver: propose discriminating experiments, rank alternatives, state falsifiers. Read-only: no edits, commands, launches or GO. First line: confirm END OF INPUT marker + file count (5 files). Classify statements MEASURED vs HYPOTHESIS. End with a verdict per question.

Context (overnight, budget 380 GPU-h cumulative, ~135 used): UPB = one universal compositional phonetic TTS backbone from few representative languages; cheap acquisition with retention is the mission. Running now on both DGX: LRBB03 (backbone LR 3e-6 vs default 1e-5, B3 recipe seeds 11+23, 2000 steps, preregistered section 30 in FILE 2; gates: PV500 caps<=4 both seeds, PV2000 macro CI-upper<=+0.015 vs W2, FR500 PER<=B3@500+0.01). Results pending; design follow-on tree.

Established since consultation #2 (FILE 1 receipt sections 19-21): @4000 module grafts - W2 encoder NO rescue (seam +0.017 measured), W2 flow_net NO, W2 transformer YES (macro restored to W2 level). Backbone graft dose: @1000 caps 1, @2000 caps 2, @500 caps 10->1. CFG lowering worsens. Cursor COM kinematics non-discriminating. Section28 anchor seed-locked (s11 rescue, s23 inert); section29 warmstart caps ok but FR cost +0.020..0.024 FAIL. FILE 3 (prosody audit): punctuation never reaches model (0 rows; none-mode comma==period==question==semicolon==exclamation); word boundary = flag bits only; late stops (trail>5s, non-cap) distinct from caps (17/188 XL2K PV500, PER intact); generations under-pause vs references (confounded).

QUESTIONS
Q1 (EOS/backbone next, conditional on LRBB): Rank single-variable next training arms AND inference-only discriminants (parent-child backbone weight interpolation alpha-grid generation-only; backbone L2-SP drift penalty; layer-subset LR/freeze; warmstart dose-down). For each: hypothesis, matched control, gates (caps+macro+FR+late-stop), GPU-h, falsifier, what outcome changes priorities. What do you STOP if LRBB fails on magnitude?
Q2 (Prosody/boundaries): Given punctuation provably absent and typed A1 channel active-but-not-relocatable, rank: (a) inference-only boundary presence/absence + seed x item grid on late-stop items, (b) acoustic boundary learning from data (word timings/pause_s exist in source manifests; STIT alignment at pin) -> lightweight boundary representation training design, (c) ignore boundaries, fix stopping trajectory. Cheapest informative sequence with falsifiers; what measurer must exist before any pause claim?
Q3 (Cheap acquisition): Design first two non-French acquisitions: ONE near language (capabilities mostly present, expect <=500 steps) and ONE far language (genuinely new contrasts), candidates ES/DE/KAB/TA (FILE 5; pool availability being measured tonight in parallel - design conditionally but concretely). For each: donor pool requirements (rows/hours/speakers/IPA route/licence receipt), zero-shot baseline cell, 100/250/500-step curve, retention panel (parent PV + FR), EOS/late-stop/duration measures, acquisition-cost accounting, gates distinguishing language-acquisition vs new-phoneme acquisition vs compositional generalisation, promotion rule (next parent only if retention-clean). Which contrasts do DE vs ES vs TA add over W2 cs/en/hi/it/sw/xh/yo + fr?
Q4 (Variance/robustness): Caps/late-stops are seed-lottery-like. Design cheapest variance decomposition (training seed x generation seed x arm x length stratum) separating luck from mechanism, with stopping rule.
Q5 (GPU allocation tonight): 2 DGX GPUs, ~245 GPU-h authorised remaining, keep GPUs busy only with preregistered informative chains. Propose exact sequence per worker after LRBB evals, per-chain GPU-h and decision points. Flag anything you would NOT run.

Be concrete and numeric. End each answer with VERDICT: <one line>.


===== FILE 1 receipt: reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md =====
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
`readout-input-r0r5/range_mp_exact.json`). **CORRECTION (Neon consultation #2):
this does NOT prove distributed re-injection — L6–L23 includes L23, which
alone is bit-exact (§4), so range bit-exactness including L23 is forced by
construction (plumbing identity).** The distributed reading rests only on
the single-layer gradient (HM retained medians 0.37@L6 / 0.095@L18; MH
creation 0.92–0.98), which is indirect. Decisive test queued: L23-excluded
range sweep (L0–18, L6–18, L6–22, L18–22 + L22 single). Integrity (§10):
shortening/clipping excluded as explanation; PER clause provisional.

XL4000 GT audit: cond end-margin mean −0.101 (med −0.046), MSE 0.048 —
small GT EOS drift despite macro-PER failure, consistent with §14 (interior
failure is not GT-visible EOS drift). Guided XL2K@2000 all branches ≈0 (§15).

## 17. Addendum: L23-excluded sweep — last substituted layer wins (late binding)

Scores (zˤ|z, clean host −1.876 / mod +4.339) and wav identity:
X0-18HM = X6-18HM = L18HM single (`05f9a3b5…`, score +1.770);
X6-22HM = X18-22HM = **L22HM single** (`b2659c18…`, score −3.506, retained
−0.26 overshoot); MH mirror (4.707). **The last substituted layer wholly
determines the output; every upstream substitution is overwritten by the
free downstream layers.** Mechanism consistent with prefix re-reading at
each block (downstream layers re-inject target conditioning, washing out
earlier edits) with effective commitment at L22→L23. This replaces the §15
distributed reading (already tautology-corrected in §16): neither
single-site early commitment nor uniform distribution — late binding with
per-layer prefix re-injection. Training implication (Neon Q1): mid-backbone
regularization alone would be overridden; late-layer prefix readout is the
causal surface. Prefix-KV band patching (Rank 3) remains the discriminating
follow-up design.

## 18. Addendum: FR-WARM-CPE readout; prefix-rollout full panel

**FR-WARM-CPE (§29):** ckpt150 (encoder-only): PV caps 2=2 W2 both seeds,
macro ns; FR PER 0.332. ckpt500: caps s11 5 (B3 10), s23 2 (B3 13);
PV macro ns vs W2 both; FR PER +0.0239/+0.0204 vs B3@500 (CI>0 both).
Gates (i) strict fail s11, (ii) fail both → not adopted. Shock hypothesis
partially supported (caps fall) at an FR-quality cost.

**Prefix-rollout full panel (25 items, v2 stop-time):** labels
SHARED_HORIZON_EFFECT 14, BASELINE_TF_FAILURE 7, EARLY_FAILURE_BY_5 1,
NO_ROLLOUT_FAILURE 2, INCONCLUSIVE 1, ZERO_HORIZON 0. Own-generator median
stop errors similar across child/W2/CTRL@2000 at every Δ (Δ8: 2.5/10.5/0.5);
censoring ~30% at Δ=1 for all generators. No child-specific horizon failure
isolated — the release seam dominates (Neon Q2 critique confirmed in data).
Rollout tool v2 deployed (sha 9bc13ad3…); diagnostic negative for the
tested PV500 form. PV4000 interior follows Neon Q2 order next (CFG scan,
@4000 grafts, cursor/TF forensics).

## 19. Addendum: @4000 module grafts localize macro failure to backbone

| graft into B3@4000 | Δmacro vs W2 | vs B3@4000 | verdict |
|---|---|---|---|
| + W2 cpe (encoder) | +0.0358 FAIL | +0.0108 ns | no rescue |
| + W2 transformer | **−0.0028 ns** | **−0.0278 CI<0** | **rescue to W2 level** |
| + W2 flow_net+out_norm | +0.0336 FAIL | +0.0086 ns | no rescue |

Seam control CTRL@2k+W2cpe: Δ +0.0166 vs CTRL@2k (boot CI [0.0013,0.0330],
sign ns) — encoder-graft seam penalty ≈+0.017, so the cpe negative stands
within seam. BB seam clean (§6). CFG scan: cfg1.0 worsens (+0.052 CI>0),
cfg1.5 +0.0098 ns — uncond-drift hypothesis rejected (seed-11 screening).
**PV4000 interior locus = transformer backbone** (same module as PV500 caps).
Next discriminants: backbone-drift dose (graft rescue at 2000/1000),
cursor kinematics on existing captures, backbone-side stabilization
(warmstart caps stabilized but FR cost §18; LR/anchor variants seed-locked).

## 20. Addendum: backbone graft dose curve @1000/@2000

W2-transformer grafts into B3: @2000 caps 2 (=W2; CTRL@2k 5), macro clean;
@1000 caps 1, macro clean. Backbone drift is already cap-causal by
1000 steps (BB@500 caps 10→1) and macro-causal by 4000 (§19); @2000 macro
is clean with or without graft (drift below macro threshold). Dose curve
supports a single backbone-drift process with step-dependent manifestations.

## 21. Addendum: cursor kinematics non-discriminating

Attention COM stats on 27 common PV capture items (W2/B3@500/B3@4000,
layers 0/6/12/18/23): vel_med ≈0.001–0.005, skip_frac (vel>2.5) = 0
everywhere, stall ≈0.40–0.49, entropy 0.57–0.75 — distributions overlap
across checkpoints; B3@4000 median frames 73 vs 84 (shorter outputs).
Coarse cursor COM does not localize the @4000 interior failure. Worker:
`readout-input-r0r5/cursor_analysis.json`.

## Not verified

MP3 truncation effect on
the 8 retried pairs (intervention bounded at donor frames); guided-TF on
generated trajectories (TF/serving mismatch unresolved); nasalisation codec
tiers (roundtrip queued); §28 smoke/arm outcomes.

===== FILE 2 SUPERVISED sections 26-30: docs/SUPERVISED_TRACK.md (sec26-end) =====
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
## 29. FR-WARM-CPE@500 (PREREGISTERED 2026-12-16 per Neon consultation #2 Q5; stage ANCHOR28 trainer)

Hypothesis: the 500-step PV500 cap spike (10–13 caps every arm/seed) is a
step-0 conditioning shock — unfreezing all 192 backbone tensors simultaneously
with the new `fr` lang_film row. Two-phase arm, ordinary flow-matching only:
Phase 1 (150 steps, `--scope encoder`: only `cpe.*` trains, backbone = parent
exactly) → save ckpt150; Phase 2 (350 steps, `--scope joint`, parent = ckpt150
EMA; LR schedule/warmup restart is a recorded deviation) → ckpt500.
Seeds **11 (dgx) and 23 (dgx2)** mandatory. Controls (zero-cost, existing):
B3@500 s11/s23, W2. Evals per seed: PV500 + FR at ckpt150 and ckpt500;
nasalisation via the 3 D1-QUOTABLE French probes on generated FR audio.

Gates (both seeds, ≥2 gen seeds at readout):
(i) PV500 caps ≤4 on both seeds AND ≥50% below paired B3@500, PV macro
CI-upper ≤+0.015 vs W2; (ii) FR PER ≤ B3@500+0.01 paired AND nasalisation
recall ≥0.80 / twin FA ≤0.15 on all 3 contrasts; (iii) leakage NO_LEAKAGE
on donor/unseen prompts (existing RawNet3 instrument).
Falsifier: ckpt150 caps ≤3 (expected, backbone untouched) yet ckpt500 caps
≥8 on either seed → not a step-0 shock; → backbone-LR attenuation / Q2-Q3
mechanisms. ckpt150 FR/nasalisation strong + caps clean = lightweight
language-profile evidence (encoder-only acquisition path).

Stopped by this decision: 4000-step runs (until PV4000 localized), §28
anchor tuning/multi-seed, single-seed claims, Tamil gated training,
Kabyle macro-gated training (recogniser floor invalid).

**Readout (2026-12-16):** ckpt150 caps at W2 level both seeds (2 vs 2,
macro ns) but FR PER 0.332 (encoder-only 150 steps acquires little).
ckpt500: caps s11 **5** (vs B3 10), s23 **2** (vs B3 13) — stabilization
real but gate (i) strict fail at s11 (>4); FR PER **+0.024 (s11) / +0.020
(s23)** vs B3@500 both CI>0 → gate (ii) FAIL both seeds. Warmstart trades
French acquisition for cap stability; not adopted as-is. Step-0-shock
falsifier (ckpt500 ≥8) not met — shock contributes, but phase-2 still
reintroduces instability at s11 and costs FR quality (only 350 joint steps).

## 30. LRBB03 backbone-LR attenuation (PREREGISTERED 2026-12-16; stage ANCHOR28)

Rationale: macro+caps locus = transformer backbone (§19-20); warmstart
stabilized caps at FR cost (§18/29 readout). Cheapest backbone-side
discriminant: B3 recipe with `--lr-backbone 3e-6` (0.3× default 1e-5;
encoder LR unchanged), seeds 11 (dgx) + 23 (dgx2), 2000-step schedule,
checkpoints 500/2000. Gates (both seeds): PV500 caps ≤4; PV2000 macro
CI-upper ≤+0.015 vs W2; FR500 PER ≤ B3@500+0.01 paired. Falsifier: caps
and macro unchanged vs B3 → drift direction, not magnitude, is causal;
→ stop LR tuning, pivot to trajectory/cursor mechanisms. Cursor COM
kinematics on existing captures was non-discriminating (§18 receipt §21:
skip_frac 0, entropy identical W2/B3@500/B3@4000).

- **Rejected first arms (recorded):** (b) terminal-margin hinge (blunt,
  can raise global bias → premature crossings/tail deletions); (c) EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus); (d) duration/stretch
  penalty (ill-posed under teacher-forced flow-matching without rollouts).
===== FILE 3 prosody audit: reviews/20261216_prosody_audit/REPORT.md =====
# Prosody audit — boundary representation (Task A) and the AnchorXL2K English long generation (Task B)

Date: 2026-12-16. Ownership: this directory only. CPU/inference-only audit; no training, no GPU job, no queue entry, no code change outside this directory.
Scripts and raw outputs live beside this report (`boundary_trace.py/.json`, `ipa_inventory.py`, `ipa_inv_dgx*.json`, `quantify_gen.py`, `pv500.json`, `fr500.json`, `ref_gaps.py`, `refgaps_*.json`, `case_probe.py`, `case_probe_pv.json`, `recog_join.py`, `recog_pv500.json`).
Worker measurements were run through `$UPB_STAGE/cpu.sh` on dgx/dgx2 after sourcing `standalone/env.sh` (STIT pin `8b9631f` at `~/upb-runtime/stit/8b9631f/src`); nothing was run on a GPU and no worker tree was modified (scripts executed from `/tmp/prosody_audit/`).

Evidence classes: MEASURED = executed on real code/audio in this audit; DOCUMENTED = read in a cited repo record; INCONCLUSIVE/HYPOTHESIS where the audit cannot decide. **No listening was performed by the author.** Energy estimates are labelled `_est` throughout and are never called VAD ground truth (the rule in `docs/PROSODY_AND_DURATION.md:16`).

---

## Headline answers

**Task B (the English item).** The gallery item is `en__14449439516409895989`, seed 29, in `ANCHORXL2KPV500-EMA/gen_pv` and Pack B (`reviews/20261216_gallery/packB_QC_REPORT.json`, row `XL2KPV-en__14449439516409895989`): reference 4.462 s, generation 16.56 s (207 frames, **not** a frame cap). Re-measured here with pinned STIT `speech_bounds`: effective speech 3.94 s (reference 3.58 s), trailing silence estimate 12.62 s. Per-second RMS falls from ≈ −35 dBFS (seconds 0–3) to −56…−59 dBFS sustained for 13 s: the tail is silence, not babble. The recogniser hypothesis (existing calibrated preserve readout, PER 0.1897) contains the full requested content including the tail ("…by their family names or by job titles"). **Classification: linguistic completion YES, acoustic completion YES, stopping failure (late stop, not cap, not repetition, not trailing speech).** This is a class, not an anecdote: in the full 188-item PV500 set, 17 items (9.0%) are non-cap late stops with trailing estimate > 5 s and 10 (5.3%) are caps; the class median PER (0.20) is better than the normal-stop class (0.26). The same item at seed 11 stops after 3.02 s of trailing estimate (effective 3.62 s): the defect is seed/trajectory-dependent stopping, with identical content.

**Task A.** In every deployed none-mode contract audited here (G1/W2, A0, ANCHORXL2K), orthographic punctuation never reaches the model: frontends strip it before IPA (0/11,412 G1 pool rows, 0/4,085 MIT-sidecar rows, 0/101 Pack-A `used_ipa` rows contain any punctuation character — measured), and even if punctuation were supplied, schema v2 and schema v3 `boundary_mode="none"` map comma, period, question, semicolon and exclamation to **bit-identical** feature streams (executed collision check, `boundary_trace.json`). Word boundaries survive only as `word_initial`/`word_final` bits; spaces themselves are collapsed at segmentation. A typed lane (`minor/major/question/exclamation` + `boundary_known`, on the word-final token) exists in schema v3 and is trained only in the A1 receipt-backed recipe, which requires an orthography-derived sidecar; the earlier A1 causal suite found the channel causally active but **not** relocatable (NEGATIVE-for-tested-form). **Therefore the boundary representation cannot explain the Task-B case**: its input contains no boundary symbol in any mode, and the same input stops normally at another seed.

---

## A1. Boundary trace: orthography → IPA frontend → tokenization → encoder → backbone prefix

| # | Stage | What happens to spaces / boundaries | Evidence (file:line) |
|---|---|---|---|
| 1 | Orthography (historical source) | `data_N` stores `transcript_orig` (orthography) beside `transcript` (IPA). Punctuation exists here and only here; the G1 sidecar later re-derives typed events from it fail-closed (ambiguous token → whole row `unannotated`). | `experiments/prosody/build_g1_sidecar.py:27-37` (`,`/`;`/`:`→minor, `.`/`…`/`।`→major, `?`→question, `!`→exclamation), `:139-169`, `:248-265`; `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:13-17` |
| 2 | Historical G1 frontend | Frontend-2 arm receipt (espeak-ng 1.51; yo `rules`; sw/xh eSpeak) is **arm-level, not per-row** evidence. Word preparation strips edge punctuation before phonemization (traced reproduction in the comparison tool); the IPA cleaner removes intra-word spaces/hyphens. Net measured effect: **stored IPA contains no punctuation at all** (target and full, all 11,412 rows). | `reviews/20261214_prosody/G1_IPA_PROVENANCE.md:19-54`; `experiments/prosody/compare_g1_ipa_frontends.py:153-170,230-262`; measured `ipa_inv_dgx.json` (g1pool: punct_rows 0/11,412) |
| 3 | Candidate MIT frontend (sw/xh/yo only; cs/en/hi/it have no recovered MIT table) | Same word preparation; pure-punctuation tokens are dropped in the traced normalization. Measured on the dgx2 sidecar (11,412 rows, `mit_ipa` present for 4,085): **0 punctuation rows**, and the MIT route additionally emits **no stress and no length marks** (sw stress 2,000→0 rows vs historical; length 0). Status `CANDIDATE_RULE_EXECUTION_CLEAN` proves execution/contract only, not lineage or authority. | `experiments/prosody/compare_g1_ipa_frontends.py:173-193,196-210`; `docs/IPA_FRONTEND.md:56-71`; measured `ipa_inv_dgx2_mit.json` |
| 4 | Serving input contract | Release inference takes an **IPA string**, not orthography. There is no text→IPA code path in `inference/upb_tts.py`; the caller supplies IPA. G1.1 MIT tables are an HF-side evaluated route, "not redistributed or presented as a verified MIT release frontend". | `inference/upb_tts.py:11-15,95-99`; `releases/v0.2.0-preview.2/README.md:105-110` |
| 5 | `normalize_ipa` | NFC + ASCII `g`→`ɡ` only. Nothing boundary-related is added or removed. | `upbn/phonetics_v2.py:214-218` |
| 6 | `segment_utterance` / `segment_word` | `norm.split()` **collapses all whitespace** (double space ≡ single; missing space merges words). Word identity survives only as `word_initial`/`word_final` flags on edge segments. Stress attaches to the following segment (`ˈo`), length `ː` attaches as a modifier; punctuation (set at `phonetics_v2.py:25`) becomes its **own segment** when `keep_punctuation=True`, or is dropped when False. | `upbn/phonetics_v2.py:25,225-277`; executed `boundary_trace.json` segment_cases |
| 7 | Encoder token policy | Historical policy: a trailing punctuation segment **steals `word_final`** from the last phone (executed: `ʊ`=final=False, `,`=final=True). The opt-in `phonetic_word_boundaries` policy (default False) restores flags to first/last *phonetic* segments but keeps the punctuation token in the sequence. | `upbn/encoder.py:49-82,103-105`; executed comparison in `boundary_trace.json` |
| 8 | Featurization | v2: one `is_punctuation` bit for every punctuation char (`phonetics_v2.py:156,344-345`). v3-none: same single bit (`schema_v3.py:39,220-221`), lanes core/modifier/tone/state. Atomic arm: only 4 prosody bits (word_initial, word_final, stress×2). Typed mode (hybrid_v3 only) appends `boundary_minor/major/question/exclamation` + `boundary_known`, attached **only to the word-final token** of each word; it refuses to run without complete sidecar lists matching the whitespace word count. | `upbn/encoder.py:33,327-430` (flags at `:383-396`, contract at `:347-358`); `upbn/schema_v3.py:83-92,298-302`; executed `boundary_trace.json` |
| 9 | Encoder forward | Per-segment vectors → front → language FiLM → two depthwise ConvNeXt blocks (k=3,5) → norm-matched projection. **No positional embedding inside the encoder** and no separator/word-index embedding; order enters through the convolutions and later through backbone prefix positions. | `upbn/encoder.py:454-461` |
| 10 | Backbone prefix | Layout `[bos_before_voice, voice, text, bos, audio]` (training `assemble`, caller-injected into objective3; identical layout at inference). Text positions are the segment vectors in order; text dropout can zero the whole text span in training. The CFG unconditional row is `bos_before_voice` alone. **Utterance end has no symbol**: the prefix simply ends; stopping is the audio-side EOS head. | `upbn/train.py:204-228` (used at `upbn/acquire3.py:282,758,791`); `upbn/objective3.py:102,140-141`; `inference/upb_tts.py:141-148` |
| 11 | EOS supervision / stopping | One terminal EOS slot after the last audio frame; per-frame `out_eos` BCE (shifted). At inference the loop stops when the guided logit crosses −1.0 (countdown 1). There is no duration, pause or boundary term in the objective. | `upbn/train.py:183,249-253`; `inference/upb_tts.py:156-182` |

### Executed collision facts (`boundary_trace.py`, all from the repo's own code)

- `"hɛlˈoʊ, wˈɜːld"` ≡ `"hɛlˈoʊ. wˈɜːld"` ≡ `"hɛlˈoʊ? wˈɜːld"` ≡ `"hɛlˈoʊ; wˈɜːld"` — **identical feature streams in both v2 and v3-none**. Presence of *a* punctuation token differs from no punctuation; its *type* does not exist in the representation.
- Final `.` ≡ final `?` ≡ final `!` (same streams).
- Attached `,` ≠ standalone `,` — not because of type, but because the historical flag policy assigns `word_initial/word_final` differently (standalone punctuation is its own "word"). Under the phonetic policy the punctuation token carries neither flag.
- `"hɛlˈoʊ,wˈɜːld"` (no space) is one whitespace-word: `w` loses `word_initial`. Word-boundary information is exactly the two flag bits; there is no boundary token to recover it from.
- `keep_punctuation=False` drops punctuation tokens cleanly (flags return to the edge phones) — at segmentation level. No training/serving contract audited here uses it (encoder default True, `encoder.py:101`; stored IPA has no punctuation to drop).
- Stress: `attach` (default) folds `ˈ` into the next segment (`ˈo`, `ˈɜː`); `separate` emits a stress-only token. Length `ː` attaches as a `long` modifier on its segment (v3 `mod_long`). A lone stress mark is a token with both word flags under the historical policy, neither under the phonetic policy.
- Typed-mode contract errors are fail-closed and executed: event without `boundary_known`, any typed field in `none` mode, and `boundary_known` in `none` mode all raise.

### What IPA punctuation/boundary symbols exist in real rows?

None. Measured character inventories (`ipa_inventory.py`, worker CPU):

| Corpus | rows | punct rows | stress rows | length rows | tone rows |
|---|---|---|---|---|---|
| G1 pool `r9pool7s/train.jsonl` (target `ipa`) | 11,412 | **0** | 9,325 (81.7%) | 6,730 (59.0%) | 1,441 (12.6%) |
| G1 pool `split.ipa_full` | 11,012 | **0** | 8,925 | 6,730 | 1,445 |
| MIT sidecar `mit_ipa` (sw/xh/yo) | 4,085 | **0** | **0** | **0** | 1,440 (yo) |
| MIT sidecar `historical_ipa` (same rows) | 11,412 | **0** | 9,325 | 6,730 | 1,441 |
| PV500 eval manifest | 94 | **0** | 60 | 46 | 11 |
| FR donor `R3.jsonl` | 722 | **0** | 722 (100%) | 130 (18.0%) | 0 |
| FR500 eval manifest | 100 | **0** | 100 | 13 | 0 |
| Pack B gallery pool rows are the same manifests; Pack A `used_ipa` (101 rows, historical-retained + MIT) | 101 | **0** chars | — | — | — |

Per-language G1 detail (target IPA): cs 1,991 rows stress 1,991/length 1,878; en 1,816 / 1,816 / 1,718; hi 1,518 / 1,518 / 1,517; it 2,000 / 2,000 / 1,617; sw 2,000 / 2,000 / **0**; xh 348 / **0** / **0**; yo 1,739 / **0** stress, 0 length, 1,441 tone. The zero-punctuation result is identical for target and full-utterance IPA, so it is a frontend property, not a slicing artifact. Full counters: `ipa_inv_dgx.json`, `ipa_inv_dgx2_mit.json`.

### Does the model distinguish word boundary / comma / clause end / sentence end / utterance end?

- **Word boundary**: only as two bits on edge segments (plus local conv context). No separator token, no word index.
- **Comma vs clause end vs sentence end vs question**: **no** in every none-mode contract (bit-identical, executed above). **Yes, as a 4-way one-hot**, only in `hybrid_v3` + `boundary_mode="typed"` + complete sidecar (A1 recipe; also the A1 release variant, which fails closed without sidecars at `inference/upb_tts.py:110-118`). ANCHORXL2K inherits the W2 encoder config (`boundary_mode="none"` default at `upbn/train.py:95`; `acquire3` featurizes without boundary events at `upbn/acquire3.py:576`), so **XL2K cannot see boundary type at all**.
- **Utterance end**: no input symbol in any mode; the prefix ends and the backbone must learn to stop from audio-terminal supervision. A typed `major` on the final word is the closest available marker (A1 only).

Prior causal evidence on A1 (DOCUMENTED, `reviews/20261214_prosody/CAUSAL_EMA_RESULTS_20261215.md:24-46`): the typed channel is causally active (identity controls bit-exact; removing internal events drops the uncalibrated RMS boundary-hit rate 0.639→0.139 on 18 rows), but position shifting does **not** relocate pauses (interaction −0.0584, shifted arm farther from target: NEGATIVE-for-tested-form) and type-swap is unidentifiable. Seed variation dominates aggregate timing (seeds 29/47: 18 cap hits vs 0 at seed 11).

---

## A2. Temporal/structural information present in source data but lost before the loss

| Information | In source? | Where it survives | Where it is lost |
|---|---|---|---|
| Word timings | Yes — `data_N` `words[]` with start/end per IPA word; the sidecar builder *validates* their count/identity for every row. | Pool split fields (`prompt_s`, `target_start_s`, `pause_s`) used to cut prompt/target audio. | Not exported by the sidecar (no timing fields emitted) and never read by the trainer/encoder: `collate` consumes latents + packs only. Internal word gaps therefore exist only inside the audio waveform. `experiments/prosody/build_g1_sidecar.py:211-217,354-376`; `upbn/train.py:180-201` |
| Orthographic punctuation / clause boundaries | Yes — `transcript_orig`. | Only in the later sidecar derivation (typed events, fail-closed to `unannotated`). | Dropped by the historical/MIT frontends before IPA (A1 above). In none-mode contracts it is unrecoverable from the input string. |
| Pauses > x ms (internal silences) | Yes — in the recording; split records even name the cut pause (`pause_s`). | Inside target audio latents (implicit); nothing else. | No label, no duration, no position. `UPB_TRIM_SILENCE` (edge-only) is an unpersisted env setting in the historical recipe; the current trainer refuses it only for receipt-backed prosody runs (`upbn/train.py:344-346`; cf. `docs/PROSODY_AND_DURATION.md:57-59`). |
| Stress (ˈ ˌ) | Frontend-dependent: present in cs/en/hi/it/sw historical IPA and 100% of FR donor rows; absent for xh, yo, and the whole MIT sw/xh/yo route (measured). | Attached segment flags (`stress_primary/secondary`) where emitted; v3 state lane distinguishes known/unknown/inapplicable per language profile. | Absent labels are indistinguishable from "no stress" in v2; v3 mitigates with the state lane (`schema_v3.py:266-283`). Stress *realisation* (duration/F0/energy) has no target. |
| Vowel/consonant length, gemination | Lexical `ː`/`ˑ` in cs/en/hi/it historical IPA and FR (18% of donor rows); absent in sw/xh/yo both routes. | `long`/`half_long` modifier on the single segment (`tː` is one token). Doubled letters (`tt`) are two segments — a different representation of quantity. | No duration values; quantity is a binary flag. Pre-boundary lengthening has **no symbol at all** — it can only be learned implicitly from audio at word-final positions where labels happen to correlate. |
| Phrase-final lengthening, F0/energy/rhythm contours, speaking rate | In the audio and in the voice prompt (implicitly). | Prompt latents condition speaker/rate weakly (continuation training: 96.5% of G1 rows are `self_prompt`, prompt = the same recording's first words). | No F0, energy, rate or contour input or objective anywhere in encoder/objective (`docs/PROSODY_AND_DURATION.md:48-50`). |
| Utterance completeness | Targets are usually **suffix fragments** of a longer recording (self-split at a word boundary after a pause). | EOS label = "stop at this fragment's end". | Serving asks for complete sentences; the supervision never saw a sentence-type distinction between fragment-end and utterance-end. PV500 panel: 164/188 items are `self_split` continuations (measured from `pv500.json` manifest joins). |

A2 summary: **every temporal quantity in the source (word times, pause durations, rate, F0) is either discarded at manifest/IPA construction or survives only implicitly inside the waveform latents.** The input side labels segment identity well (including stress/length/tone where the frontend emits them) and timing not at all.

---

## A3. STIT/UPB prosody measurer inventory at the pin (`8b9631f`)

Pin verified: `~/upb-runtime/stit/8b9631f/src` on both workers (`docs/PINS.md:14`); local `mynah-stit` HEAD is newer and was **not** used for measurements. Statuses below are the pin's own capability-registry statuses (`stit/capabilities.py` at `8b9631f`).

| Quantity needed | Instrument at pin | Status | Limits |
|---|---|---|---|
| Speech vs total duration; lead/trail silence | `stit.speech_bounds` (level-independent, 20 ms frames) | EXPERIMENTAL proxy | Energy estimate; registry: "validate per use domain … before a gate uses it". Fails/refuses on very low-dynamic clips (see B: 0.4 s span found in a 5.65 s quiet reference; 2/94 PV references `speech_found=False`). `measure_hybrid` anchors on a recogniser content span when available. |
| Same, absolute-level variant | `stit.acoustic` (+ gallery `stit.audio`) | EXPERIMENTAL proxy | Absolute −55 dBFS floor: quiet speech counts as silence. On the Task-B item it reports trail 0.06 s where `speech_bounds` reports 12.62 s (its last "active" frame sits in the −57 dBFS tail noise). Instrument choice changes the class — always name the instrument. |
| Articulation rate | — | **Missing as a packaged measure** | `stit.genaudio` computes `sec_per_phone` (active_est ÷ requested phones) with uncalibrated thresholds set on short-utterance material. Phones-per-active-second can be composed from `speech_bounds` + `stit.phonetics.segment`, but no tool does it. |
| Internal pause distribution | `stit.acoustic` totals only (`max_internal_pause_s_est`, `internal_silence_s_est`) | Proxy (totals) | No distribution, no pause list. The gap lists in this audit are script glue over pinned `speech_bounds.frame_levels` (`quantify_gen.py`), labelled as such. |
| Pauses vs linguistic boundaries | — | **Missing** | Needs word alignment × boundary sidecar join. `stit.alignment` only validates existing `words[]` timings; neither STIT nor UPB ships a boundary-aligned pause measurer. The A1 causal readout used an uncalibrated RMS envelope (`calibrated_vad=false, word_alignment=false`). |
| Phone/syllable duration distributions | Recogniser runner `times` field + `stit.phonetics` alignment; `stit.nuclei` for label-side vowel/stress positions | Proxy (runner-dependent) | No packaged duration-distribution evaluator at the pin. **`audiomeasures.py` does not exist at `8b9631f`** (it appears in the later local STIT HEAD `b9ec772`); do not cite it for pin-based readouts. |
| Pre-boundary lengthening | — | **Missing** | Requires forced alignment + boundary labels + rate normalisation. No tool, no fixture. |
| Premature / missing termination | `stit.ctc_tail` (prefix-end posterior); `stit.recognition` content measures (`last_phone_missing`, tail measures); `stit.asrtext`/`stit.content` (`tail_missing`, `tail_repeat`) | `ctc_tail` DEVCAL in registry but its own docstring: "Thresholds are NOT calibrated here", RESEARCH PROTOTYPE. Content measures believed only where the recogniser is calibrated on real speech of that language. | `eos_margin` is RESEARCH and requires a **verified** speech end — "Never pass a single energy estimate as verified" (`eos_margin.py` docstring). This audit therefore reports EOS-trace facts against the energy end as diagnostics, not `eos_margin` verdicts. |
| Repetitions / trailing speech | `stit.content.tail_repeat` (ASR text), `stit.recognition` `extra_material`; `ctc_tail` posterior in principle | Proxy | Text-level only; needs a calibrated recogniser per language. No acoustic repetition detector at the pin. |
| F0 / energy / rhythm contours with speaker/language controls | Energy: `stit.dsp_features` (energy, band balance, LPC formants), `stit.audio.frame_db`. F0: only `examples/runners/direct_runner.py` (pyworld Harvest, exact-DTW MCD/F0 vs a reference; RESEARCH prototype, VERSA env) | Energy = EXPERIMENTAL extractors; F0 = runner-only, not a `stit.*` module; rhythm metrics **missing** | No packaged F0 contour evaluator, no nPVI-type rhythm measure, and no speaker/language control framework for prosody at the pin. `prompt_quality` measures prompt level/activity only (no verdict). `stit.scan` = cached `acoustic` over training manifests (triage, drops nothing). |

Bottom line: at the pin the *calibrated* path for completion is recogniser-based (`stit.recognition` calibration, `ctc_tail` with frozen thresholds per domain). Everything pause/timing-shaped is an uncalibrated energy proxy or missing. The 20-row human-labelled completion fixture proposed in `docs/PROSODY_AND_DURATION.md:85-86` does not yet exist in the repo (no such fixture found).

---

## B. Case quantification — `en__14449439516409895989` (seed 29) and its class

### Identification and alignment verification (no gallery-bug ambiguity)

- The item is in Pack B as a **main** row (`XL2KPV-en__14449439516409895989`, seed 29): reference 4.462 s, generated 16.56 s (`reviews/20261216_gallery/packB_QC_REPORT.json`). Its sibling `en__18190151322333920420` (reference 6.051 s, generation 16.56 s, trailing estimate 13.68 s) is the same class; the owner's "~4 s reference" matches the former.
- Content alignment is structural and verified here from the generation manifest itself (`pv500.json` row joins): manifest `ipa` == record `ipa`; `split.ipa_full` suffix after `words_prompt=5` == target IPA (13 words); manifest `duration` 4.462 s == reference wav duration; `prompt_policy=self_split`. The gallery content gate also records PASS (13 reference tokens = 13 target tokens). **The reference contains no extra clause** — this is not the Pack-A full-vs-target defect class (`reviews/20261216_gallery/REPORT.md:11-45`).
- Recognised content (existing preserve readout, en calibrated cell): PER 0.1897 (seed 29), hypothesis ends "…baɪ dʒɑːb tˈaɪɾəlz" = the requested tail. Linguistic completion: yes.

### Numbers (pinned STIT `speech_bounds`, re-measured in this audit)

| Item | total | effective speech_est | lead_est | trail_est | frames | cap | EOS first cross (frame) |
|---|---|---|---|---|---|---|---|
| Reference (target wav) | 4.462 s | 3.58 s | 0.00 | 0.88 s | — | — | — |
| Gen seed 11 | 6.64 s | 3.62 s | 0.00 | 3.02 s | 83 | no | 83 (of 84 logits) |
| **Gen seed 29 (owner item)** | **16.56 s** | **3.94 s** | **0.00** | **12.62 s** | **207** | **no** | **207 (of 208 logits)** |

- Internal gaps ≥0.20 s inside the speech span: none ≥0.3 s except one 0.44 s gap at 3.44 s (the energy end region); max gap 0.44 s. The pronounced content is normally paced (effective ratio gen/ref = 3.94/3.58 = 1.10).
- Trail character: per-second RMS −56.5…−58.6 dBFS for seconds 4–16 vs −33.8…−40.0 during speech (`case_probe_pv.json`). Sustained codec-noise floor, not trailing speech/babble.
- EOS trace after the energy speech end (159 logits): plateau ≈ −6.7, only 1.9% of frames above −4.0, then a final +2.77 crossing that stops generation at frame 207. I.e. the stop head stayed far below threshold through 12.6 s of silence and fired abruptly at the trajectory end. (Diagnostic fact against an *energy* end; not an `eos_margin` verdict, which requires a verified end.)
- Instrument disagreement (reported, not hidden): `stit.acoustic` on the same file gives trail_est 0.06 s / internal_silence 12.32 s / max_internal_pause 3.82 s — its absolute floor keeps sporadic tail frames "active". The per-second RMS profile arbitrates: silence. Class counts below are `speech_bounds`-defined and must be quoted with the instrument.

### Class comparison — all 188 PV500 items (`pv500.json`, `recog_pv500.json`)

| Class (speech_bounds trail_est) | n | share | trail median | effective median | PER median (existing readout) |
|---|---|---|---|---|---|
| Cap (`hit_max_frames`) | 10 | 5.3% | 16.13 s | 3.03 s | 0.46 |
| Late stop, trail > 5 s (non-cap) | 17 | 9.0% | 7.58 s | 3.52 s | **0.20** |
| Trail 2–5 s | 32 | 17.0% | 2.56 s | 3.30 s | 0.31 |
| Trail ≤ 2 s ("normal") | 129 | 68.6% | 0.92 s | 3.14 s | 0.26 |

- Overall: gen total median 5.36 s / p90 11.84 s; trail median 1.16 s, p90 7.40 s, max 17.02 s; 59/188 trail > 2 s, 27/188 > 5 s (incl. caps). Paired effective-speech ratio gen/ref: median 0.84 (n=186 after 2 reference refusals; the max 10.6 is one quiet reference — `en__16971641335479052495`, where `speech_bounds` finds 0.40 s in a 5.65 s reference: instrument artifact, excluded from interpretation).
- Late stops by language (non-cap, >5 s): en 5/24, sw 3, it 2, rw 2, xh 2, yo 2, cs 1. Caps: yo 8/24, en 1, rw 1. English is the worst late-stop language in this set but the class is multilingual.
- Seed dependence is the rule, not the exception: e.g. `en__1819…` trails 7.28 s (s11) → 13.68 s (s29); `en__1469…` 2.56 → 6.88 s; `en__1697…` 1.34 → 7.76 s — with effective speech nearly unchanged (±0.3 s). Content duration is stable; stopping is a lottery. This matches the A1 causal suite's seed anomaly (seeds 29/47: 18 caps vs 0 at seed 11; DOCUMENTED above) and must not be conflated with the PV500 cap phenomenon in §26/§28 (XL2K@500 calibrated caps = 1 vs W2 2 — **late stops with normal PER are a different observable from caps**, and any readout that pools them will mislead).

**Classification of the owner item: EOS failure of the late-stop kind** (acoustic completion achieved, linguistic completion achieved, stop fired ~12.6 s after speech end). Not repetition (recognised hyp length 53 vs 58 ref phones, no duplicated tail), not trailing speech (tail RMS = floor), not a cap (207 < 240 frames, EOS crossed), not content stretch (effective ratio 1.10).

### French items (ANCHORXL2KFR500, 100 items, seed 11) — with confounds stated

Measured (`fr500.json`, `refgaps_fr.json`): gen lead median 0.56 s (refs 0.48 s — generations mirror the MLS reference leading silence); trail median 0.80 s, p90 1.70 s; trail > 5 s only for the 3 caps (then 8.9–9.5 s). Internal gaps: gen median max-gap 0.46 s, mean 1.86 gaps ≥0.3 s/item; **references: median max-gap 0.72 s, mean 2.72 gaps ≥0.3 s/item**. Paired effective ratio median 0.77.

Reading (bounded): French generations *do* pause internally — roughly two-thirds of the reference pause scale — unlike PV generations (median max-gap 0.06 s vs PV refs 0.18 s; mean gaps ≥0.3 s/item 0.14 vs ref 0.54). **But this is not a language effect**: every FR eval item uses an `explicit_independent` prompt and complete long utterances (ref effective median 11.66 s), whereas 164/188 PV items are `self_split` continuation fragments (ref effective median 3.88 s) whose targets were cut from mid-utterance. Length, prompt policy and donor training (full-utterance FR rows) are fully confounded with language here. What survives the confound: in *both* panels generations under-pause relative to their own references (PV max-gap 0.06 vs 0.18 s; FR 0.46 vs 0.72 s), and FR-style long items do not show the PV late-stop tail (max non-cap trail 3.36 s). INCONCLUSIVE as to why.

---

## Ranked minimal inference-only discriminants (no training proposals)

1. **Reuse the saved outputs first (0 GPU-h, CPU only).** Run `quantify_gen.py` unchanged on the existing generation sets of W2, CTRL@2k, B3@500 and XL2K seed-23 (all already on the workers with `results.json`/`eos_traces.jsonl`). This separates "late-stop prevalence follows the recipe/seed" from "XL2K-specific" without generating anything, and directly tests whether the §28 seed-11 phenomenon has a late-stop counterpart.
2. **EOS-trace threshold analysis on existing traces (CPU only).** For the 17 late-stop + 10 cap PV500 traces, compute the would-be stop frame at thresholds −2/−4/−6 against the energy speech end. The case item's post-speech plateau (≈−6.7) predicts threshold-insensitivity in [−4,−1] but sensitivity near −6 — a cheap discriminator between "threshold too high" and "trajectory never approaches stopping", before anyone proposes a serving-threshold change (which §28 already rejected as a cap fix).
3. **Punctuation perturbation panel — scoped by the collision proof.** On a none-mode checkpoint, type perturbation (`,`→`.`→`?`) is *provably vacuous* (identical streams); only presence-vs-absence and attached-vs-standalone are testable, and both are off-manifold for a model whose training IPA never contained punctuation — expect UNK/garbage, interpret as channel probes, not prosody. On the typed A1 checkpoint the boundary_events ablation already ran; the remaining discriminant is the one already recommended in `CAUSAL_EMA_RESULTS_20261215.md:85-87`: separated early/late internal boundaries × seeds 11/29/47 with continuous inter-word gap measurement at both sites, read with forced alignment instead of the RMS envelope.
4. **Seed × item grid on the late-stop items only (small inference).** Re-generate the 17 late-stop PV items at seeds {11, 23, 29, 47} fixed everything else: if trail follows seed (as the two-seed evidence suggests), stopping is trajectory-lottery; if it follows item, it is content-length/prompt driven. This also sizes the seed variance that the A1 suite flagged.
5. **Prompt-rate swap on the case item class (consented prompts).** Same IPA/seed, slower vs faster consented prompt (and the CC0 cross-lingual controls): discriminates prompt-rate continuation bias (H2 in `docs/PROSODY_AND_DURATION.md:67-68`) from a stable fast/late mode. Reuse `build_prompt_variants.py` patterns; energy bounds only until a calibrated VAD exists.
6. **Human-labelled completion fixture before any pause claim (CPU + listening).** 20-row length-stratified fixture with deliberate cut/wrong-final/babble-tail negatives (`docs/PROSODY_AND_DURATION.md:85-86`); calibrate `speech_bounds`/`ctc_tail` against it. Until then every pause/de-tection number above stays exploratory.

Hypothesis ranking for coordinator/Neon (not conclusions): (i) free-running stopping-trajectory lottery (seed-stable content, seed-varying trail; EOS plateau far below threshold) — best supported by B; (ii) prompt/continuation bias shaping lead and pause scale (FR-vs-PV confound pattern) — untested; (iii) missing boundary representation causing under-pausing — plausible for *internal* pauses (A1 channel active) but **falsified as the cause of the Task-B tail** (no boundary input exists to miss, and the same input stops at seed 11).

## What NOT to conclude

- Not that punctuation erasure explains the 16.56 s item: its input has no punctuation in any contract, it stops at seed 11, and its PER is normal. Boundary absence remains a candidate cause for *internal under-pausing* (A1 evidence is mixed: channel active, relocation negative).
- Not that French "has rhythm" and English does not: prompt policy, item length and training-target completeness are confounded with language (see B-FR).
- Not that trailing-estimate classes are ground truth: they are `speech_bounds` energy estimates; `stit.acoustic` classifies the case item differently (trail 0.06 s). Quote the instrument with every number.
- Not that late stop = cap: XL2K@500 has 1 calibrated cap and 17 late stops >5 s in the same set; §26/§28 cap conclusions do not transfer to the late-stop tail (its PER is intact).
- Not that stress/length marks in IPA imply realised stress/length: presence in labels was measured, realisation was not (no calibrated duration/F0 measurer at the pin).
- Not that the MIT route is prosodically equivalent: it strips stress entirely for sw (measured) — a segmental-identical-looking relabel that changes the suprasegmental input; any MIT-vs-historical generation comparison must carry that confound (already noted in `docs/IPA_FRONTEND.md:68-69`).

## Reproduction

```bash
# local, pure (dev machine)
python3 reviews/20261216_prosody_audit/boundary_trace.py        # -> boundary_trace.json

# dgx (worker 1), CPU only
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/gen_pv \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out pv500.json \
  --recognition $HOME/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/ANCHORXL2KPV500-EMA_preserve/recognition.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/quantify_gen.py \
  --gen-dir $HOME/upb-runtime/exp/nc1/ANCHORXL2KFR500-EMA/gen_fr500e \
  --stit-src $HOME/upb-runtime/stit/8b9631f/src --out fr500.json
$UPB_STAGE/cpu.sh /tmp/prosody_audit/ipa_inventory.py --out ipa_inv.json \
  g1pool=$HOME/fable-upb-staging/data/r9pool7s/train.jsonl \
  fr_donor_R3=$HOME/upb-runtime/exp/s1/fr_dose/R3.jsonl
$UPB_STAGE/cpu.sh /tmp/prosody_audit/recog_join.py <recognition.json> pv500.json recog_pv500.json
```

## Not verified

- No listening by the author; no new generation was run (all B numbers are from saved generations, manifests, traces and the existing preserve recognition readout).
- `upbn.encoder._segment_tokens` policy comparison in `boundary_trace.py` is a labelled line-for-line replication (importing `upbn.encoder` needs torch, unavailable on the dev machine by policy); the v2/v3 segmenter/schema paths are executed directly.
- The historical frontend's per-row behaviour is arm-level receipt + traced reproduction, not per-row execution receipts (unchanged limitation from `G1_IPA_PROVENANCE.md`).
- FR internal-pause reading is confounded (prompt policy/length/donor completeness); no language claim is made.
- EOS-trace reading uses the energy speech end as reference, not a verified end; `stit.eos_margin` verdicts would require verified ends.
- Worker script copies lived in `/tmp/prosody_audit/`; the canonical copies are the ones in this directory. The one-line `split`-type fix applied to `quantify_gen.py` during the audit is in the canonical copy (FR manifests carry `split` as a string).

===== FILE 4 FINDINGS excerpts: FINDINGS.md (head+tail) =====
# UPB findings (consolidated; the dated log with every detail is `docs/history/FINDINGS_LOG.md`)

Classes: MEASURED (with its scope), NEGATIVE (for the tested form), INCONCLUSIVE, HYPOTHESIS, WITHDRAWN.
A number is cited with where it comes from; nothing here was verified by listening unless it says so.

## MEASURED (within the stated scope)
| finding | scope and evidence |
|---|---|
| Acquisition of SEEN Kabyle q and of the zˤ marked rate in a 1,000-step continuation, as recall gained over matched replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall; intervals for zˤ, false alarms and coverage in the report) | corrected trainer; three flat seeds, hybrid, shuffled (the shuffled arm is a valid control for q only: NDR-01); `reviews/20261211_morning/report` |
| The shuffled-feature encoder acquires seen q (q\|k) too | so acquisition alone is not evidence of structure; holds as written for q\|k only (ledger NDR-01) |
| The tested encoder arms have similar seen-language phone error (.250-.254) | no advantage detected on seen languages; equivalence not formally bounded; `docs/history/FINDINGS_LOG.md` |
| The hybrid encoder places an emphatic at plain + shared offset by construction (also untrained) | architecture, not learning: `reviews/20261210_neon_training_review/RECLASSIFICATION.md` |
| Prompt level and target trailing silence cause most frame caps of the parents | causal, paired; same file |
| The corrected trainer resumes bit-exactly on CPU | a GPU-only restoration defect is not excluded (ledger OWN-14) |

## MEASURED — M2b stop forensics (2026-12-14)

On the registered panel, the repaired evaluator joined 840 parent rows and
500 separate Kabyle rows with complete energy observations. Among 66 capped
parent observations, 63 were SILENT TAIL, 3 STALL and 0 BABBLE; per-system cap
rates were 3.57–19.05%. The 36 distinct capped parent items were only partly
shared across systems (20 unique to one system; 2 shared by all five). The
frozen conditional candidate is therefore STOP HEAD / INFERENCE RATE BOUND,
not alignment failure. This is measured for the STIT energy estimate and the
registered panel; it is not yet a broad model-level stopping claim because
the rate is conditional on a cap and the estimate is not VAD. The old M2
alignment-failure result is INVALID/SUPERSEDED; its wrong panel and defective
class contract are instrument failures, not model failures. Evidence:
`reviews/20261214_measures/M2b.md`.

## MEASURED — repaired ZS1 generation contract; INCONCLUSIVE phonetic reading (2026-12-14)

All three repaired generation entries were independently audited `VERIFIED` on
the same 464-row, 23-language panel with 928 records per arm. The earlier
source-hash failure was an evaluator defect and is superseded. The existing
free-CTC readout is `PARTIAL` (15/23 language floors pass). Its descriptive T
gaps are -0.037 (H), -0.047 (H2) and -0.032 (flat), but the `lg` floor is
broken, generated error below the real error is not success, and the prompts
are not a controlled cross-speaker test. The T result is therefore
INCONCLUSIVE, with no paired intervals or twin false-alarm control. No C-core
composition or C-mod acquisition claim is valid. Evidence:
`reviews/20261214_generation/RESULTS.md` and
`reviews/20261214_generation/NEON_ZS1_READOUT_REVIEW.md`.

## PROVISIONAL ACOUSTIC-ONLY — modifier dose response (2026-12-14)

On the existing C1 audio, with M000-anchored windows, PXZS2–4 show a
directional zˤ consonant-centroid shift at strength 1.5 of -3276, -3210 and
-3450 Hz; z shifts -683, -1238 and -766 Hz, and ðˤ shifts -1056, -959 and
-1200 Hz. The PXZS1 dose-specific token export is absent, but its checkpoint
and base generation exist. This establishes a dose-sensitive acoustic
direction under the current M000-anchored instrument, but the plain-z negative
control also moves at every strength. Host entanglement is therefore
INCONCLUSIVE; identity, codec validity and compositionality are not
established, and the export lacks calibrated decode symbols. Evidence:
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json` on
worker 2, its SHA-256 and the full negative-control audit are recorded in
`reviews/20261214_generation/DOSE_AUDIT.md` and
`reviews/20261214_generation/RESULTS.md`.

## MEASURED / PROVISIONAL — context-aware encoder geometry (2026-12-14)

On 12 exact singleton-zˤ full-utterance rows per checkpoint, the Neon-reviewed
CPU probe passed strict EMA, target-only feature, and scale-1 forward parity
checks for PXZS1–4 and PYZS1–2. Post-encoder target angles were 0.777–0.927
rad at modifier scale 1.0 and 0.884–1.053 rad at 1.25. The 1.0→1.25 angle
increase was 0.108–0.127 rad. Context leakage was bounded and local: the
tabulated maximum adjacent-token displacement was roughly 15–23% of target
displacement at scale 1.0 (17–26% at 1.25), with smaller
two- and three-token effects. This is a representation-geometry finding only;
it does not establ
...[middle omitted]...
ices, 0.26-0.47 under host voices; hybrid held-out arm 0.63 and 0.42): INCONCLUSIVE, probe validity under voice shift is not bounded on real speech.
- **Stopping** regresses after every tested continuation (up to 114 of 551 items at the frame cap), mostly complete content
  plus a non-speech tail. Head refit is a hypothesis, prepared, not run.
  A stop threshold of −3 removes about two thirds of the caps of the hybrid held-out arm (preservation set 51 → 16
  of 188, no item cut, phone error unchanged); emphatic cells are too small (9-19 tokens) to exclude a recall cost.
- **Survivorship**: tokens of files the scorer cannot align are in no rate (ledger OWN-32); coverage and
  missing-token bounds are reported beside every rate.
- **GPU-dependent code of 2026-12-11 is unverified**: read by three review rounds, never executed on a worker.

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
(`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md` §5, Neon reconciliation
`reviews/20261216_eos28/`). **Range L6–L23 substitution is bit-exact on 30/30
cells but includes L23 (bit-exact alone) — tautological (corrected §16).
**L23-excluded sweep (§17): last substituted layer wholly determines output
(L22 single = X6-22 = X18-22 bit-identical) — late binding at L22→L23 with
per-layer prefix re-injection washing out upstream edits.** D1 identity
leg QUOTABLE (§7).**
FALSIFIERS: same-checkpoint
counterfactual patching (host Δ into mod run at backbone sites) does not move
realisation toward the donor condition; deeper-layer residuals stay ≈1 even
on frame-aligned clean pairs after the single-row/measured captures mature
(then "downstream loss" is alignment attrition, not geometry loss); encoder
Δ amplification fails to replicate on a second trait (e.g. quantity) once its
measurer exists.

## Negative, for the tested form only
- Donor-share 0.25 over 4,000 steps (B3 seed 11, §25): falsified as 4k rescue —
  PV4000 retention macro FAILs identically (+0.0250 [+0.005,+0.046]) while
  CTRL@2k is clean (+0.0007), FR@4k merely mirrors CTRL@2k (dose-delay), RAW
  4k−1k degrades (+0.0215 [+0.010,+0.035]), and the TF memorisation pattern
  disappears without rescuing free-running retention. Across CTRL/B2B/B3 the
  PV4000 failure (≈+0.020…+0.025 at 4k, clean at 2k) is invariant to replay
  composition, LR schedule and donor dose: reducing dose is **insufficient**,
  and the TF memorisation pattern is not necessary for the free-running
  failure — but step-count, replay-overexposure, TF/free-running mismatch and
  EOS-drift candidates remain confounded, not isolated (causal scope corrected
  2026-12-16). **Localization update (2026-12-16, receipt §19): @4000 module
  grafts — W2 encoder does NOT rescue (seam penalty +0.017 measured at CTRL@2k),
  W2 flow_net does NOT rescue, W2 transformer DOES rescue macro to W2 level
  (−0.0028 ns; −0.0278 vs B3@4000 CI<0). The PV4000 interior locus is the
  transformer backbone, same module as the PV500 caps locus.** PV500 caps fail in
  every arm (Δ+6…+9), so t*=500 remains unverified as an operating point
  (`reviews/20261215_research/B3_D3_READOUT_20261215.md`).
- Cosine LR decay to `lr_min_ratio=0.1` over 4,000 steps (B2-B seed 11 vs CTRL-11):
  falsified as rescue at this dose — FR 4k−500 still degrades (EMA +0.0292
  [+0.018,+0.041], RAW +0.0329 [+0.021,+0.046]), direct B2B−CTRL EMA @4k CI crosses
  0, PV4000 retention macro FAILs (+0.0239 [+0.002,+0.047]). A direct RAW FR gain
  (−0.0395, CI<0) does not rescue the preregistered cell. Replay composition was
  already falsified the same way (B1 D1). Split-loss (arm-independent): 500 steps
  reads retention-preserved acquisition, 4,000 reads donor memorisation
  (`reviews/20261215_research/B2B_D2_READOUT_20261215.md`, B1 addendum).
- Symmetric twin margin (q recall −0.33 [−0.47, −0.22] against the one-way margin): the tested utterance-level hinge; not frame-local contrast.
- Head-only and body-only scopes: worse than joint FOR q; not measured for the emphatics on the corrected trainer.
- Cross-voice invariance term A3 / A4: for that implementation (gradient into the encoder, donor audio after a host
  prompt); the principle is open.
- Weight interpolation parent → acquired: one path, one seed, one coefficient for encoder and backbone.

## INCONCLUSIVE: no difference shown (underpowered; not evidence of absence)
Function-space anchor, history noise, consistency term, voice dropouts, 2,000 steps; preservation deltas
−0.02 … +0.03 with intervals mostly containing zero.

## Withdrawn
"The hybrid arm acquires less q" (revision-2 trainer defect); "features give no advantage" (measured where any code
suffices); every statement resting on a logged loss of the revision-2 trainers (drifting learned weight).

## Open questions and what decides each
`PLAN.md` (P1-P3) and `docs/objectives.md`.

===== FILE 5 dataset candidates: reviews/20261215_research/PUBLIC_DATASET_CANDIDATES_20261215.md =====
Verification date: 2026-12-15 — all licence, SHA, amount and split facts below come from the primary Hugging Face API / official project pages cited inside this report.

# Licence-clean speech datasets for UPB's phonetic gaps — verified shortlist

**Method / evidence rule.** `websearch` failed (HTTP 402) in this session, so all facts below come from `webfetch` of primary sources: Hugging Face API JSON (`https://huggingface.co/api/datasets/<id>` — licence tag, `sha`, `cardData`, splits, siblings) and official project pages (OpenSLR, HF raw READMEs). Licence strings are quoted exactly as returned. Checked 2026‑12‑15. Amounts are only what the primary page states; where a card states no hours/counts, I say so rather than importing textbook numbers. Several 2026‑dated HF uploads surfaced in search were treated as unverified provenance and mostly rejected (see end).

**Cross-cutting voice/consent caveat (applies to every candidate).** A CC/MIT licence settles copyright, not voice/personality rights. UPB's own rule still binds: corpus recordings are never redistributed as public voice prompts, speakers stay pseudonymous, no re-identification, and gated terms/consent scope must be recorded in the dataset receipt. This matters most for the 1–2‑speaker sets (Halabi, BibleTTS‑Hausa) — usable for phonetic acquisition, never as cloneable voice-prompt material without separate speaker consent.

**Gap key:** 1 pharyngealized/uvular · 2 ejective/implosive/breathy · 3 clicks · 4 tone · 5 retroflex · 6 nasal vowels · 7 front‑rounded vowels · 8 length/gemination

---

## Serious candidates (12 distinct datasets; mega‑dataset configs are distinct acquisitions)

### 1. `google/fleurs` — the breadth acquisition
- **Licence (exact):** `cc-by-4.0` · **sha:** `70bb2e84b976b7e960aa89f1c648e09c59f894dd` · gated: false
- **Verified at:** https://huggingface.co/api/datasets/google/fleurs
- **Languages/configs relevant here** (from the API `lang_id` enumeration): `ar_eg, he_il, am_et, ha_ng, ka_ge, gu_in, zu_za, yo_ng, ig_ng, vi_vn, th_th, cmn_hans_cn, yue_hant_hk, ta_in, ml_in, hi_in, fr_fr, pt_br, de_de, tr_tr, sv_se, da_dk, fi_fi, ja_jp, it_it` (+ ~80 more).
- **Amount/splits:** card states "Training sets have around 10 hours of supervision"; `all` config = train 271,798 / validation 34,452 / test 77,810 examples; per‑config train counts observed in API are ~2,100–3,400 utterances (e.g. `am_et` train 3,163, `ar_eg` 2,104, `cmn_hans_cn` 3,246). Splits per config: train/validation/test.
- **Speakers:** train speakers differ from dev/test speakers (card). No `speaker_id` feature (gender only) — speaker‑disjointness of a custom UPB split cannot be recovered from metadata alone; hold out `validation/test` as eval to avoid contamination.
- **Gaps filled:** 1 (`ar_eg` Egyptian pharyngealized/uvular; `he_il` uvulars /χ ʁ/ — modern Hebrew has largely lost pharyngeals/emphatics, so Hebrew value is uvular, not pharyngealized), 2 (`ka_ge` Georgian ejectives, `am_et`, `ha_ng`, `gu_in`), 3 (`zu_za` Zulu clicks c/q/x series — lexical‑frequency driven, not click‑balanced; count click tokens at receipt before claiming coverage), 4 (yo/ig/vi/th/cmn), 5 (ta/ml), 6 (fr/pt/hi), 7 (de/tr/sv/fi), 8 (fi/ja/it).

### 2. Mozilla Common Voice 22.0 — depth slices, with an access‑route warning
- **Licence (exact, mirror card):** `cc0-1.0` tag; README frontmatter `license: cc0-1.0`, "Licensing Information: Public Domain, CC‑0" · **sha (mirror):** `ae911de250fe9375d08e2daa2105b671d659d446`
- **Verified at:** https://huggingface.co/api/datasets/fsicoli/common_voice_22_0 and its raw README (example: `load_dataset("fsicoli/common_voice_22_0", "pt", split="train")`).
- **Critical caveat:** the *official* HF repos are now empty stubs — `mozilla-foundation/common_voice_17_0` (sha `11dc88355e899d1bf2df74f01b904a8544a17b33`, siblings = README only, usedStorage 0) states: *"Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective."* (https://huggingface.co/api/datasets/mozilla-foundation/common_voice_17_0). The `fsicoli` repo is explicitly an **unofficial** mirror downloaded from commonvoice.mozilla.org. Treat it as a locator: the authoritative acquisition/receipt must come via Mozilla/Data Collective with its terms pinned at download. **CONDITIONAL.**
- **Languages relevant here** (mirror frontmatter): `am, ar, da, de, fi, fr, ha, he, hi, ig, ja, ka, kab, ml, pt, quy` (Quechua Chanka), `ta, th, tr, vi, yo, zh, zgh` (Tamazight), `it`. **Notable absences from the card list: `zu` (Zulu) and `gu` (Gujarati)** — do not plan on CV for clicks or Gujarati; the README text list also mentions Swedish while frontmatter omits `sv` (discrepancy to resolve at receipt).
- **Amount/splits:** per‑language configs; the fetched README states no per‑language hours — validated hours per config must be read from the pinned release at acquisition. Crowdsourced prompted read speech, hashed `client_id`, self‑reported demographics.
- **Gaps filled:** 1 (`ar, kab, zgh, he` multi‑speaker — the only multi‑speaker Kabyle/Tamazight route), 2 (`ka` ejectives, `am, ha`, **`quy` Quechua ejectives/aspirates — no FLEURS config exists**), 4 (yo/ig/vi/th/zh depth beyond FLEURS), 5 (ta/ml), 6 (fr/pt/hi), 7 (de/tr/fi), 8 (fi/ja).

### 3. `ai4bharat/IndicVoices` — retroflex + breathy + nasal, at scale
- **Licence (exact):** `cc-by-4.0` · **sha:** `c96f9088f138cf89d419da7e8e643e1f05c00a87` · **gated: auto** (HF terms acceptance required — record it)
- **Verified at:** https://huggingface.co/api/datasets/ai4bharat/IndicVoices
- **Amount:** card states 23.7K hours total (read 8% / extempore 76% / conversational 15%), 11.2K hours transcribed (Dec‑2025 update), 51K speakers, 22 languages. Relevant configs (train/valid examples): `gujarati` 216,331 / 2,970 · `hindi` 445,160 / 5,530 · `malayalam` 339,508 / 4,524 · `tamil` 422,963 / 5,276.
- **Gaps filled:** 5 (ta/ml retroflex stops/nasals/liquids, huge multi‑speaker spontaneous speech), 2 (`gu` breathy‑voiced series /bʱ dʱ ɟʱ ɡʱ/ and murmured vowels; hi breathy stops), 6 (hi nasalization — contextual, not a phonemic nasal‑vowel inventory). This is the cleanest large source for Gujarati since CV22 lacks `gu`.
- **Caveat:** spontaneous/extempore majority — transcripts are human but registers/noise are far wider than read corpora; QC with STIT instruments at receipt, and expect to filter. Speaker/demographic metadata is present (`speaker_id, gender, age_group, district…`).

### 4. `ai4bharat/indicvoices_r` — cleaned read subset of the above
- **Licence (exact):** `cc-by-4.0` · **sha:** `5f4495c91d500742a58d1be2ab07d77f73c0acf8` · gated: auto
- **Verified at:** https://huggingface.co/api/datasets/ai4bharat/indicvoices_r
- **Amount:** card states 1,704 hours, 10,496 speakers, 22 languages, 48 kHz. Splits train/test. Relevant train examples: `Tamil` 39,292 · `Malayalam` 31,106 · `Hindi` 26,318 · **`Gujarati` only 1,129 train examples** (vs 216k in IndicVoices proper).
- **Use:** only where clean, TTS‑grade read speech is wanted (ta/ml/hi). For Gujarati breathy coverage use #3, not this. Redundant with #3 otherwise — do not acquire both by default.

### 5. `facebook/multilingual_librispeech` (MLS) — depth for gaps 6/7/8
- **Licence (exact):** `cc-by-4.0` · **sha:** `2e83e61823b4c47dcbcb1980bb88601274127609`
- **Verified at:** https://huggingface.co/api/datasets/facebook/multilingual_librispeech
- **Amount/splits** (API `dataset_info`, per language: train/dev/test + 1‑hour/9‑hour sub‑splits): `german` train 469,942 ex · `french` 258,213 · `portuguese` 37,533 · `italian` 59,623 · `dutch` 374,287. LibriVox read audiobooks, `speaker_id/chapter_id` present.
- **Gaps filled:** 7 (`de` /y ø ʏ œ/ at depth), 6 (`fr` phonemic nasal vowels, `pt` nasal vowels/diphthongs), 8 (`it` gemination volume beyond the current anchor). Low priority gaps, but cheapest depth in the list.

### 6. `halabi2016/arabic_speech_corpus` — highest phonetic density for gap 1
- **Licence (exact):** `cc-by-4.0` · **sha:** `a66b1d6ba1c5cc79570bffcd4d83b9ce566db2b4`
- **Verified at:** https://huggingface.co/api/datasets/halabi2016/arabic_speech_corpus (+ raw README)
- **Amount/splits:** train 1,813 / test 100 utterances, 48 kHz, download_size 1,192,302,846 bytes. Hours not stated on card. Features include **`phonetic` and `orthographic` transcriptions** — rare and directly usable for phonetic‑identity work.
- **Speakers/consent (from card):** **one** anonymous voice talent (Damascus/formal Arabic), who "agreed in writing for their voice to be used in speech technologies as long as they stay anonymous"; card instructs not to attempt speaker identification. Corpus was diphone‑greedy‑selected and includes computationally generated non‑sense utterances to cover missing diphones.
- **Gaps filled:** 1 (pharyngealized /sˤ dˤ tˤ ðˤ/, pharyngeals /ʕ ħ/, uvulars /q χ ʁ/ — the only phonetically‑annotated source here), 8 (shadda gemination, visible in the phonetic field). Single speaker caps speaker‑generality; never use this voice as a prompt/clone.

### 7. `snapwre/amharic-speech` — cleanest gap‑2 depth source
- **Licence (exact):** `cc-by-4.0` (README: "Audio: CC BY 4.0. Contributors granted Dataset.ET a perpetual, irrevocable, worldwide, royalty‑free licence to publish…") · **sha:** `4861d6445842ad365e8a3cd29025bb401b7b37e7`
- **Verified at:** https://huggingface.co/api/datasets/snapwre/amharic-speech and raw README
- **Amount/splits:** **51.547 hours · 16,866 clips · 493 speakers · 15,443 prompts**; splits are **speaker‑disjoint and prompt‑disjoint** (train 13,792 clips/42.126 h/360 speakers; validation 1,526/28 spk; test 1,548/105 spk).
- **Speakers/consent:** explicit open‑dataset consent stated; salted speaker IDs, k‑anonymity ≥5 on demographics, PII‑scanned prompts. Stated biases: 68.6% male clips, 78.2% age 18–24, Addis‑Ababa‑heavy, Telegram‑Opus origin, read (not conversational) speech, imperfect peer validation with acoustic screening on top.
- **Gap filled:** 2 (Amharic ejectives /pʼ tʼ tʃʼ kʼ/ with 493 speakers — far beyond the FLEURS `am_et` slice). Exemplary consent/provenance documentation; provenance audit still required at receipt (2026 release).

### 8. `CLEAR-Global/BibleTTS-Hausa` — implosive depth, heavily caveated · CONDITIONAL
- **Licence (exact):** `cc-by-sa-4.0` · **sha:** `8b0c54c3e313437ce786e83979866f85c9025a31`
- **Verified at:** https://huggingface.co/api/datasets/CLEAR-Global/BibleTTS-Hausa
- **Amount/splits:** card states 101.5 hours, 43,405 clips, 24 kHz; configs `read` with train/dev/test/other splits (counts not in API `dataset_info`).
- **Caveats:** **two speakers only**, Bible‑narration domain, ShareAlike encumbrance on redistribution of adapted corpus material (keep quarantined; model‑weight implications need a licence decision before training‑data release). The older mirror `vpetukhov/bible_tts_hausa` (86.6 h, 40,603 verses, same `cc-by-sa-4.0` tag) is superseded by this CLEAR‑Global/Masakhane release — prefer CLEAR if used at all.
- **Gap filled:** 2 (Hausa implosives /ɓ ɗ/ and /kʼ/ in Boko orthography), at a depth no other clean source offers; speaker/domain narrowness limits backbone value.

### 9. OpenSLR SLR86 — Yoruba tone, Google volunteer corpus · CONDITIONAL (SA)
- **Licence (exact, page):** "Attribution‑ShareAlike 4.0 International" (= CC BY‑SA 4.0), © Google 2018–2020
- **Verified at:** https://www.openslr.org/86/
- **Amount:** page lists `yo_ng_female.zip` [462M] + `yo_ng_male.zip` [445M] with `line_index_female/male.tsv`; utterance/speaker counts are **not stated on the OpenSLR page** (a 2026 HF mirror claims 2,804 utterances/30 speakers — unverified secondary claim, do not budget on it). No official splits — build a speaker‑disjoint split at receipt.
- **Gap filled:** 4 (Yoruba lexical tone; volunteer read sentences, manually quality‑checked). ShareAlike quarantine as with #8. Marginal over FLEURS `yo_ng` + CV `yo` unless tone‑marked density is specifically needed.

### 10. `issai/Turkish_Speech_Corpus` — front‑rounded depth
- **Licence (exact):** `mit` · **sha:** `d79ea01392882322e8f46657cb635236af25b6d4`
- **Verified at:** https://huggingface.co/api/datasets/issai/Turkish_Speech_Corpus (+ raw README)
- **Amount/splits:** card states **218.2 hours, 186,171 utterances**, single tarball `ISSAI_TSC_218.tar.gz` (~21 GB usedStorage). **No splits, speaker counts, or consent/speaker metadata stated on the card** — receipt audit must establish speaker‑disjointness before any eval use.
- **Gap filled:** 7 (Turkish /y ø/ in large multi‑speaker ASR speech; complements FLEURS `tr_tr` and CV `tr`).

### 11. `boffire/kabyle-ljspeech-22khz` — tempting Kabyle volume · DOWNGRADED
- **Licence (exact on card):** `cc0-1.0` · **sha:** `f090699d05791ce3f0d9cbd744fc7521fbbd977e`
- **Verified at:** https://huggingface.co/api/datasets/boffire/kabyle-ljspeech-22khz and raw README
- **Amount:** 59,462 utterances, ~38–45 h (card: ~40 h), 22,050 Hz, LJSpeech format, no splits.
- **Why downgraded:** the README itself states sources are Mozilla Common Voice **and Tatoeba**, audio may be "synthetic or cleaned", and licences are only "typically CC0 1.0 or CC‑BY 4.0 — users should verify the specific licenses… for commercial purposes". Card‑level `cc0-1.0` is therefore not a clean provenance claim, and any synthetic subset would pollute a real‑speech backbone. Usable only after per‑utterance source/licence/synthetic audit separates verified real CV speech (which makes it largely redundant with #2 `kab`).
- **Gap filled if cleared:** 1 (Kabyle pharyngealized consonants, uvulars).

### 12. AISHELL‑1 (OpenSLR SLR33) — Mandarin tone depth · DOWNGRADED on licence ambiguity
- **Licence (exact, page):** "Apache License v.2.0" — **but the same page states "The data is free for academic use."**
- **Verified at:** https://www.openslr.org/33/
- **Amount:** page lists `data_aishell.tgz` [15G] + resources; 400 recording participants, 16 kHz; hours not stated on the fetched page. Splits must be taken from corpus resources at download (not stated on page).
- **Disposition:** the Apache label vs academic‑use text is an unresolved commercial‑use ambiguity. Do not acquire for commercial training until the rights holder's terms are clarified in writing; FLEURS `cmn_hans_cn` + CV `zh` (#1/#2) already cover gap 4 cleanly. THCHS‑30 (SLR18, https://www.openslr.org/18/) has the identical pattern ("Apache License v.2.0" vs "totally free to academic users") and is downgraded for the same reason.

---

## Ranked shortlist — top 8 by marginal phonetic value per acquisition effort

Effort = access friction + licence/provenance audit burden + download/QC cost. Value = gap priority × speaker diversity × depth beyond what FLEURS slices already give.

1. **`google/fleurs` slices** (`zu_za, ka_ge, ar_eg, he_il, am/hi/gu/ta/ml/fr/pt/de/tr/sv/fi/ja, yo/ig/vi/th/cmn`) — one clean CC‑BY licence, immediate download, speaker‑disjoint splits, and it is the *only* verified clean route for Zulu clicks (#3) and Georgian ejectives at any depth, plus first coverage of every gap. Hold `test` out as eval.
2. **`ai4bharat/IndicVoices`** — one gated‑auto acceptance buys order‑of‑magnitude depth for gaps 5 + 2 (Gujarati breathy) + 6, multi‑speaker and spontaneous (matches UPB's real‑speech need). Effort is the gated terms + QC filtering, not licence risk.
3. **`snapwre/amharic-speech`** — direct Parquet, exemplary consent record, speaker+prompt‑disjoint splits; 51.5 h/493 speakers of ejectives is the best value/effort ratio of any single‑language set here.
4. **`halabi2016/arabic_speech_corpus`** — tiny, immediate, and uniquely phonetically annotated; highest gap‑1 density per hour in the list despite one speaker. Acquire for phonetic acquisition/probing, not for speaker generality.
5. **Common Voice 22.0 slices via Mozilla/Data Collective** (`ka, quy, kab, zgh, yo, ig, vi, th, zh, fi, ja, de, tr`) — the depth/multi‑speaker layer FLEURS lacks, and the only routes to Quechua ejectives and Tamazight/Kabyle. Ranked below the direct downloads solely because the official HF route was withdrawn (Oct 2025) — budget the Data Collective terms audit; the `fsicoli` mirror is a locator, not the authority.
6. **`facebook/multilingual_librispeech`** (`de, fr, pt, it`) — streaming‑friendly CC‑BY depth for gaps 6/7/8; lower rank only because those gaps are lower priority and partially covered by #1/#5.
7. **`issai/Turkish_Speech_Corpus`** — one 218 h MIT download for gap‑7 depth; ranked here because its card states no splits/speaker metadata — cheap to acquire, moderate receipt‑audit cost.
8. **`CLEAR-Global/BibleTTS-Hausa`** (conditional, SA‑quarantined) — the only deep implosive source; two speakers + Bible domain + ShareAlike cap its marginal value, so it follows the clean multi‑speaker options. Drop entirely if SA‑on‑training‑data is unacceptable; FLEURS `ha_ng` + CV `ha` remain the fallback.

*Not shortlisted:* IndicVoices‑R (subset redundancy; use only for clean ta/ml/hi read speech), SLR86 Yoruba (SA, small, duplicative of #1/#5 tone coverage), Kabyle `boffire` (audit burden > marginal value over CV `kab`), AISHELL‑1/THCHS‑30 (licence ambiguity).

---

## Tempting but rejected / downgraded (rejecting fact given)

- **`facebook/mms_lab` / MMS family (incl. `facebook/mms-1b-all`)** — would cover Kabyle, Quechua, Zulu, Hebrew and most gap languages at once. Rejected: model API states licence `cc-by-nc-4.0` (sha `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`, https://huggingface.co/api/models/facebook/mms-1b-all) and the lab dataset API returned 401 (gated) in this check. Non‑commercial = excluded for commercial training.
- **`Arabic-STT/kejue-common-voice`** — 7,732,647 clips / ~11,920 h, 21 dialect configs, perfect gap‑1 fit on paper. Rejected: licence `other`, gated manual, gated prompt states *"use it for research only"* (https://huggingface.co/api/datasets/Arabic-STT/kejue-common-voice).
- **OpenSLR SLR100 Multilingual TEDx** — fr/pt/de/ar/it at scale. Rejected: licence on page is "Creative Commons Attribution‑NonCommercial‑NoDerivs 4.0 (CC BY‑NC‑ND 4.0)" (https://www.openslr.org/100/).
- **Hebrew scraped sets** (`imvladikon/hebrew_speech_kan`, `…_coursera`, `…_campus` — the latter card: subtitles "scraped from the Campus website… aligned", 152 h) — no licence tag returned by the API and no consent/provenance chain. Rejected as unlicenced scrapes; FLEURS `he_il` is the clean Hebrew route.
- **"Pooled" 2026 repackagings** — `Professor/yoruba-speech-data` (~1,039 h), `Professor/igbo-speech-data` (~930 h), `Professor/hausa-speech-data` (~683 h) all carry licence `other` with no per‑source licence map in the API search record; `michsethowusu/yoruba-speech-text-parallel` claims CC‑BY‑4.0 for 1,647,022 pairs and `suleiman2003/unified-hausa-speech` claims `apache-2.0` over six pooled collections, likewise without a verifiable per‑source chain. Rejected/downgraded: pooled hours inherit the *most restrictive* upstream licence; until a source‑by‑source map is published these are not authoritative, whatever the headline tag says.
- **Japanese length sets (JSUT/JSSS/CSS10/JVS mirrors)** — HF re‑uploads carry inconsistent tags (`apache-2.0` on some CSS10 re‑packs vs `cc-by-nc-nd-4.0` on the combined JSUT/JSSS/CSS10 mirror `vumichien/common_voice_large_jsut_jsss_css10`, sha `fe2b27aeec9a4e74e359082a9a5c2f40ad151d180`… i.e. `fe2b27aeec9a4e74e359082a9a5c2f40ad111180`). No single primary licence verified → do not use; gap 8 for Japanese is covered cleanly by FLEURS `ja_jp` + CV `ja`.
- **`Speech-data/Swedish-Speech-Dataset` (162 h) and `Speech-data/Finnish-Speech-Dataset` (181 h)** — both tagged `cc-by-nc-nd-4.0`. Rejected (NC‑ND).
- **`IbrahimSalah/The_Arabic_News_speech_Corpus_Dataset`** (15 h MSA) — licence `cc-by-nc-4.0` in API record. Rejected (NC).
- **`SilencioNetwork/*-speech-transcribed`** (ha/yo/ig spontaneous sets) — `cc-by-nc-4.0` tags, and tiny (≤0.53 h each). Rejected (NC + negligible volume).
- **`labari-voice/igbo-speech-nigeria`** and **`SpeechDataAI/*-conversational-speech`** (sv/fi) — card‑only HF repos; audio "licensed commercially… isn't hosted on Hugging Face" / "Proprietary… under contract". Not public datasets; procurement routes only, terms/price not public — excluded from a public‑source shortlist.
- **!Xóõ / Naro clicks (gap 3 beyond Zulu)** — no licence‑verifiable public corpus located: HF API search for `naro` returns only unrelated Japanese *Narou* text corpora. This gap remains **open**; closing it needs commissioned/partnership collection with explicit community consent and licensing, not a download.
- **THCHS‑30 (SLR18)** — downgraded with AISHELL‑1: page licence "Apache License v.2.0" contradicted by "totally free to academic users" (https://www.openslr.org/18/).

**Residual unknowns to pin at acquisition (receipt‑blocking):** CV per‑language validated hours and the Data Collective terms replacing the withdrawn HF repos; FLEURS per‑config hours/speaker counts for `zu_za/ka_ge/he_il` (API gives examples, not hours); IndicVoices gated‑terms text; TSC speaker/split metadata; SLR86 utterance counts; BibleTTS‑Hausa per‑split counts. None of these gaps blocks the top‑8 order above, but each must be recorded in the dataset receipt before the data is authoritative.


END OF INPUT
