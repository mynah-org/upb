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

## 22. Addendum: LRBB03 (§30) readout — falsified as rescue, tradeoff unfavourable

Paired calibrated readouts (EMA; json on workers `readout-input-r0r5/lrbb11_full_paired.json`,
`lrbb23_paired.json`; s23 FR control = B3 s11 FR500 rec, LRBB FR PERs identical
across seeds 0.1346/0.1347):

| gate (§30) | seed 11 | seed 23 | verdict |
|---|---|---|---|
| PV500 caps ≤4 | 5 (B3 10, W2 2) | 7 (B3 13) | FAIL both |
| PV2000 macro CI-upper ≤+0.015 | +0.0064 PASS | +0.0153 (by 0.0003) | guard only (B3@2k already clean) |
| PV2000 caps (Neon delay check) | 6 | 7 | not cured, delayed at best |
| FR500 Δ vs B3@500 ≤+0.01 | +0.0299 [+0.0196,+0.0409] | +0.0299 [+0.0203,+0.0406] | FAIL both |

LR attenuation halves caps but costs +0.030 FR PER — magnitude is partial,
the tradeoff is unfavourable. Scalar backbone-LR line STOPPED per §30
falsifier + Neon #3 stop-list. Next discriminant: BB-INTERP (§32) — is
post-hoc backbone interpolation's tradeoff better than LR scaling's?

## 23. Addendum: BB-INTERP (§32) — no Pareto knee, collinearity confirmed

Backbone-only interpolation α (parent weight) into B3@500, both seeds,
PV500 calibrated caps / FR500 Δ vs B3@500 paired:

| α | caps s11 | caps s23 | FR Δ s11 | FR Δ s23 |
|---|---|---|---|---|
| 1.00 | 1 | 2 | +0.220 | +0.230 |
| 0.75 | 2 | 4 | +0.201 | +0.199 |
| 0.50 | 4 | 8 | +0.137 | +0.142 |
| 0.25 | 6 | 13 | +0.053 | +0.053 |
| 0 (B3) | 10 | 13 | 0 | 0 |

No α passes caps≤4 + FR≤+0.01 jointly on both seeds (gate needs caps≤4
both AND FR≤+0.01): FR acquisition is backbone-resident (α=1 FR PER
0.325/0.335 ≈ W2 zero-shot 0.351; child cpe+flow_net alone retain almost
nothing) and roughly collinear with PV drift in weight space. §32
falsifier fires: isotropic shrinkage/L2-SP closed as rescue. Note LRBB
training-time attenuation reached a better tradeoff (caps 5/7 at FR
+0.030) than any post-hoc α — dynamics ≠ shrinkage. Tool:
`experiments/prosody/blend_subset.py` (α=1 tensor-equal to BB1 transplant,
worker-verified). Paired jsons: `readout-input-r0r5/bbi_*_paired.json` (dgx).

## Not verified

MP3 truncation effect on
the 8 retried pairs (intervention bounded at donor frames); guided-TF on
generated trajectories (TF/serving mismatch unresolved); nasalisation codec
tiers (roundtrip queued); §28 smoke/arm outcomes.
