# EOS / stopping — historical evidence synthesis (2026-12-22, read-only recovery)

Scope: read-only digests of UPB EOS history from repo files only. No SSH,
no GPU, no new measurements. Every claim carries a file pointer. Items
marked **NOT-verified** were not re-derived here (worker dumps/checkpoints
not inspected); they rest on the cited receipt as written.

Estimand used throughout the December diagnose lineage unless noted:
threshold `-1.0`, countdown `1`, `eos_replay classify/replay` verbatim
(`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:3-4`;
`reviews/20261220_eos_cpu/EOS_CPU.md:5`). Caps = generated to frame cap
without EOS crossing; PV = parent-language retention panel; PT = Portuguese
panel; PAR = TRIM25P-S23 parent of the §59/§60/§61 line.

## 0. Digests (what was actually run)

### 0.1 D1 experiments (EOS-head refit on own free-running states)

- **Historical D1, Mixed21 Nov 2026.** Refit of only the linear EOS head
  (`flow_lm.out_eos`, 1,025 params) on the checkpoint's own free-running
  states eliminated caps `.196/.149 → 0` (African/European clone sets in
  STIT case study; playbook table `.29` raw-parent on one set → `0` caps,
  `0.01–0.02 s` wasted) with zero acoustic-weight changes
  (`docs/EOS_PLAYBOOK.md:70`; `docs/SUPERVISED_TRACK.md:2071-2075`;
  `FINDINGS.md:397-400`). − **Mixed23/UPB-23 Dec 2026.** Same procedure:
  trailing silence `>0.6 s 43% → 0%` (mean `5.3 s → 3.4 s`); isolated-word
  empty `53% → 3%`; held-out early `8%→2%`, late `17%→0%` offline
  (`docs/EOS_PLAYBOOK.md:71-73`). Procedure: head-silenced dump → audio-derived
  labels (end−0.1 s keep-going, end+0.3 s should-stop) → logistic fit L2 to
  existing head → offline replay screen → free-running confirm on disjoint
  items (`docs/EOS_PLAYBOOK.md:39-57`).
- **UPB-native §43 replicate (B3@500).** D1 refit eliminates PV caps `10→0`
  (FR PER `+0.0035` multi-regime fit); PTACQ `12→0` in-regime but unseen-FR
  breaks `+0.13`; T3C2 `5→0`; **harms healthy DEACQ `+0.04` PER** ⇒
  diagnose-first, regime coverage mandatory (`FINDINGS.md:397-402`;
  design `docs/SUPERVISED_TRACK.md:2069-2086`). Rule: refitted checkpoint is
  never a training parent; refit again after any backbone training
  (`docs/EOS_PLAYBOOK.md:29-35`, `docs/SUPERVISED_TRACK.md:2085-2086`).
- **Later D1 failures (MEASURED).** EOSPIPE on SEQDIST-S11: diagnose
  EOS_PATHOLOGY, fit COMPLETE, **validate FAIL** (proven premature harm
  pv11/de11), no export (`FINDINGS.md:465-468`). EOS Stage-0/1 on
  SEQSTEP4AR-S23: pooled head-only refit **validate FAILS** (`Δgood ≤0`
  every regime; PV late `44–53%`, PT early `38–43%`, AR good `82.8%`)
  (`FINDINGS.md:540-544`). Reading in receipts: single-head repair
  trades regimes; D1 as configured is rejected for those checkpoints.

### 0.2 TRIM / TRIM25 lineage EOS behavior

- **Design (§44).** Trim donor AND replay targets at `speech_bounds`
  energy-end `+0.15 s` (rows trail `<0.1 s` verbatim) so targets end at
  linguistic content, not trailing silence (`docs/SUPERVISED_TRACK.md:2088-2100`;
  `reviews/20261220_s61prep/EOS_TET_DESIGN.md:24-28`). Rationale lineage
  cited as upstream `#244/#394/#397/#353` (`docs/SUPERVISED_TRACK.md:2090-2091`).
- **Defect found.** TRIM-S23 was **donor-only trimmed** (ledger SEQ46-03);
  §44 two-seed verdict therefore **INCONCLUSIVE**, s11 fully treated only
  (`docs/SUPERVISED_TRACK.md:2307-2309`; `FINDINGS.md:479-480`).
- **Corrected SEQTRIM (§52, λ_vel=1 recipe + trimmed manifests).** §37 PASS:
  PV caps valid-only **0 vs 5** untrimmed (λ1 `SEQDEREPLAY-S11`), DE retention
  intact (`+0.0022`, CI∋0 vs λ1), ç recall `226/226`
  (`docs/SUPERVISED_TRACK.md:2329-2337`; `reviews/20261218_trimprop/REPORT.md`
  §A). Caps cure replicates third seed (SEQTRIM-S47 caps `0`; PV-macro
  FAIL-form by `0.0015` sw-driven) (`docs/SUPERVISED_TRACK.md:2363-2366`).
- **Where TRIM does NOT hold.** Step-3 (SEQSTEP3TRIM, PT donor untrimmed):
  caps valid-only `6` — halved vs untrimmed step-3 `12` but **cure does not
  hold at step 3** (`docs/SUPERVISED_TRACK.md:2348-2351`). STEP3TRIM25P
  (both-side trimmed, `+0.15 s`) became the promoted parent lineage itself;
  its EOS diagnose is still EOS_PATHOLOGY (PAR baseline below), so TRIM
  cured **caps** (silent-tail Type-A, see §0.6) without curing the
  diagnose late/premature rates. Triage: remaining TRIM caps still Type-A
  silent-tail (`5/5` DE, trails `7.8–10.6 s`); trimming did not change cap
  *type* (`reviews/20261218_trimprop/REPORT.md` §A5).
- **Triage context.** Manifest trails `>0.25 s` in `69–97%` of rows; caps
  are Type-A silent-tail `53/53` valid-language; EOS margins flat across
  steps (no monotonic erosion; cap items pre-separated at step 1)
  (`docs/SUPERVISED_TRACK.md:2335-2337`; `FINDINGS.md:475-478`).

### 0.3 Target-end-truth (TET) design + prior arms (§61.3) — NOT fired

- **Design.** Exact B3b recipe (parent TRIM25P-S23, 2000 steps natural AR
  donor share `0.25`, seed 23) with AR donor + ALL replay (PV/DE/ES/PT)
  trimmed at content end (`speech_bounds` energy-end `+0.15 s`); control =
  B3b whole-file targets (§59)
  (`reviews/20261220_s61prep/EOS_TET_DESIGN.md:19-29`;
  `docs/SUPERVISED_TRACK.md:2654-2664`). Falsifier pre-registered:
  PV late unchanged `±5pp` ⇒ trailing targets are not the PV-late driver
  at this dose (`reviews/20261220_s61prep/EOS_TET_DESIGN.md:37-39`).
- **Condition.** Fires only if B3b PV late `≥40%` (parent class)
  (`docs/SUPERVISED_TRACK.md:2654-2657`). Measured B3b PV late `36.0%`
  (official diagnose; PAR `.500`, A1 `.441`, A2 `.460`) ⇒ **§61.3 does not
  fire** (`docs/SUPERVISED_TRACK.md:2668-2672`;
  `reviews/20261220_eos_cpu/B3B_EOS.md` §61.3 evaluation). R1 seed-11 PV
  late `.393` also `<.40` (`reviews/20261220_s61prep/R1_EOS.md:20-21`).
- **Mechanistic mismatch noted at design time.** B3b's dominant defect is
  PT premature `30.4%` (worst arm), which trimming does not address
  (slow-speech duration-prior reading, Q3-3)
  (`docs/SUPERVISED_TRACK.md:2670-2672`;
  `reviews/20261220_eos_cpu/B3B_EOS.md`). TET therefore remains **designed,
  conditioned, and unfired** — no TET training arm has run in this lineage.
  Prior-arm evidence for/against trimming proper is §0.2 (SEQTRIM caps cure
  vs §58 Stage-0 "trimming falsified as cause" for SEQSTEP4 caps, below).

### 0.4 Upstream Kyutai pocket-tts stopping / duration handling

- **Pinned serving semantics (UPB evaluator).** `generate` is **single-shot**
  (prefix concat on first step, no chunking): EOS threshold `-1.0`,
  countdown `1`, no minimum-frames gate, EOS reads guided `z`
  (`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:7-11`;
  `reviews/20261217_duplex2/REPORT.md:326-328` citing
  `inference/upb_tts.py:149,166,171-178`). With countdown `1` the loop breaks
  *before* appending the triggering frame; firing at step 0 yields 0-sample
  WAV (`reviews/20261211_gap_cycle/NEON_DESIGN_REVIEW.md:221-222`).
  `eos_last` on completed items is right-censored at the crossing frame
  (min `-0.985`), so `countdown ∈ {0,1}` is proven from traces
  (`reviews/20261215_research/NEON_CFG_INVESTIGATION_20261215.md:14`).
- **Upstream serving path differs.** Kyutai `generate_audio_stream` chunks
  text at `≤50 tokens` with per-chunk EOS; the chunk-boundary
  premature-stop hypothesis therefore does not apply to UPB eval dumps
  (`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:6-11` — E5, worker-read
  upstream source). Generic endpoint path (`TTSModel.generate_audio`) uses
  no CFG, source-default EOS `-4.0`, `frames_after_eos=3`, `max_tokens=40`,
  `truncate=True` (`docs/history/FINDINGS_LOG.md:495-500`) — i.e. upstream
  serving tolerates `1–3` frames after EOS (`3` for `≤4`-word texts)
  (`docs/history/NEXT_LOG.md:929`). UPB's tuned regime (`-1.0`/countdown `1`)
  is a UPB serving choice, not the upstream default (NOT-verified beyond
  receipts: upstream source not re-read in this pass).
- **Objective form.** One terminal EOS slot after last audio frame;
  per-frame `out_eos` BCE (shifted); **no duration, pause or boundary term**
  in the objective (`reviews/20261216_prosody_audit/REPORT.md:33`;
  `docs/PROSODY_AND_DURATION.md:49-50`). Historical batch-one paths audited
  as all-valid-mask: generic EOS positive = first invalid frame, so those
  paths supply **no** mask-derived positive EOS supervision; ordinary Phase-8
  conditioner explicitly zeros EOS loss (`docs/history/FINDINGS_LOG.md`
  Verified-implementation-findings). NOT-verified: per-arm gradient tracing
  into the current `acquire3` trainer was not in scope here.

### 0.5 Velocity distillation (VELDIST / SEQDIST receipts)

- **Form.** Parent-anchored velocity matching on replay rows (SEQDIST
  `λ_vel=1.0`, `null_prob=0`, `eos λ=0.01`), isolating the velocity term vs
  SEQANCH (eos-only) (`reviews/20261217_seqdist/REPORT.md` Arm identity;
  `docs/SUPERVISED_TRACK.md:2110-2120`).
- **Effect (MEASURED, s11).** λ=1 cuts DE retention loss `−0.0226 CI<0` vs
  matched SEQREP (`−0.0217` vs SEQANCH) — ~60% of the `~+0.036` SEQ
  regression removed; DE vs parent still `+0.0144 [+0.0051,+0.0237]` (§37
  FAIL on CI-upper), PV caps valid-only `4` FAIL, but ES/ç PASS
  (`reviews/20261217_seqdist/REPORT.md` Verdict; `FINDINGS.md:444-448`).
  Telemetry: λ=1 contributes only `~0.9%` of late-training flow loss
  (weighted ratio median `0.0090`) — dose far from saturation
  (`docs/SUPERVISED_TRACK.md:2117-2120`).
- **Dose / branch stalls (NEGATIVE for tested forms).** λ=2 **STALLS**
  (paired `+0.0007` ns vs λ=1); unconditional-branch (`null 0.5`) STALLS
  (`+0.0054` wrong direction); clean `anchor_z` add-on STALLS (`−0.0035` ns)
  (`FINDINGS.md:446-449`; `docs/SUPERVISED_TRACK.md:2145-2158`). Operating
  point fixed at λ=1.0; no λ=4 (`docs/SUPERVISED_TRACK.md:2146-2148`).
- **Corrected-replay attribution.** With DE rows actually in replay,
  λ=1 gives DE `Δ≈0` vs parent (s11 `−0.0005`, s23 `−0.0012`); plain
  corrected replay without anchors `+0.0038` (point attribution ~71%
  flow-replay, anchor residual `−0.0043` inconclusive)
  (`FINDINGS.md:450-454`). Two confounds therefore bound every VELDIST
  claim: (i) §37-family arms silently excluded DE replay rows (ledger
  SEQ46-01; §37 capability-replay verdict INVALID/superseded)
  (`FINDINGS.md:434-439`; `docs/SUPERVISED_TRACK.md:2190-2207`);
  (ii) dgx2 launcher hard-coded replay manifest (SEQ46-02), so SEQDIST-S23/
  SEQZ1 entries ran a different replay than entered (`FINDINGS.md:440-443`).
  Matched comparisons on the *effective* replay remain valid; absolute
  gate readings do not.

### 0.6 Grafting interventions (§26/§27/§28 + EOS-mech E3)

- **Head (H1) falsified as weight locus.** S1 (W2 head into CTRL@2k): no
  change (seam ≈0). S2 (B3@500 head into W2): caps `2 vs 2` — child head
  does **not** transfer polarity. Caps polarity follows the base backbone
  (`reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`
  §1; `FINDINGS.md:305-308`). Head weights barely moved (rel-delta `0.009
  @4k` vs encoder `0.151`) (`docs/SUPERVISED_TRACK.md:1654-1656`).
- **Encoder (H2-as-encoder-weights) inert for caps.** A2a (W2 encoder into
  B3@500): caps `9 vs 10` no rescue. A2b (B3 encoder into W2): caps `1 vs 2`
  no break (`E1 receipt §1`). @4000: W2 `cpe` no rescue, W2 `flow_net` no
  rescue, **W2 transformer rescues macro to W2 level** (`−0.0028` ns;
  `−0.0278` vs B3@4000 CI<0) (`FINDINGS.md:372-376`; `E1 receipt §19`).
- **Backbone double dissociation (BB1/BB2).** BB1 rescue `10→1` caps; BB2
  transfer `2→12` caps; PER clean both ways; BB0 seam clean (`ΔPER +0.0033`
  ns) ⇒ locus = transformer backbone (`FINDINGS.md:313-316`).
  Dose curve: W2-transformer graft rescues caps already @1000/@2000
  (`E1 receipt §20`). Layer-subset I2: early-band graft rescues caps
  (`2/4`) at FR `+0.20`; late-band neither (caps `10/15`, seam `+0.0229`)
  ⇒ drift+acquisition co-located early/mid backbone
  (`FINDINGS.md:423-425`).
- **Bias/threshold = diagnostic, not cure.** `Δb −1/−2` monotonically rescues
  PV500 caps (`4→2→1`, `6→3→1`) at zero PER cost (`FINDINGS.md:294-298`),
  but on §59 dumps **no shift in `[−4,+4]` brings PV late `≤2%`** (min
  `23.5%` at `−4` bought with `56.5%` never; post-speech logits `≪ thr−4`)
  ⇒ bias-only cure **falsified** (`reviews/20261220_eos_cpu/EOS_CPU.md`
  Joint bias sweep). §60/§61 CPU: bias cure falsified; PV late inherited
  item-persistent (`FINDINGS.md:594-596`).
- **E3 head-swap on frozen dumps (2026-12-21).** Child EOS heads cos
  `(parent,child)=0.9999984`, biases `−0.2942…−0.2944` all arms
  (anchor regularization). Parent-head swap onto child rollout states
  changes premature counts by **ZERO** (R1 `8/32` both cells; D3A3000
  `7/33` both; recon `≤2.7e-06`) ⇒ head-locus falsified; premature-stop is
  a backbone **state-trajectory** phenomenon (closed-loop caveat: states
  are child-rollout states) (`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:28-35`;
  `e3_results.json`).

### 0.7 Prefix-rollout experiments (§26 A3/F4, §23 CFG)

- **Design.** Force `k` GT Mimi frames from real PV targets, release
  free-running `m` frames; measure EOS-logit/latent divergence vs horizon
  for parent vs child (H3) (`docs/SUPERVISED_TRACK.md:1566-1575`). F4
  amendment: cross-trajectory audit (both models teacher-forced on
  `{GT, Y_W2, Y_child}`) primary; end-anchored prefix-rollout
  `Δ∈{1,3,8,20,T}` secondary with dual nulls W2 **and** CTRL@2000
  (`docs/SUPERVISED_TRACK.md:1675-1682`). Tool v2 uses stop-time error
  (countdown semantics; v1 EOS-at-T saturates by construction — Δ=1
  "broken" for every generator) (`docs/RESEARCH_TOOLS.md:1384-1396`).
- **Readout (diagnostic negative for PV500 form).** 25 items: labels
  `SHARED_HORIZON_EFFECT 14, BASELINE_TF_FAILURE 7, EARLY_FAILURE_BY_5 1,
  NO_ROLLOUT_FAILURE 2, INCONCLUSIVE 1, ZERO_HORIZON 0`. Own-generator
  median stop errors similar across child/W2/CTRL@2000 at every Δ
  (Δ8: `2.5/10.5/0.5`); censoring `~30%` at Δ=1 for all generators. **No
  child-specific horizon failure isolated — the release seam dominates**
  (`E1 receipt §18`). Cross-trajectory continuous margins: child EOS logit
  shifted down even on identical GT (`mean −0.26`, `36/50` lower; `−0.75`
  on parent trajectories) with child acoustics not off-manifold (flow
  `0.1465 vs 0.1592`) (`FINDINGS.md:310-312`; `E1 receipt §2`). Discrete
  labels saturated (parent broken on own trajectories `46/50`) — must not
  be read as locus evidence (`E1 receipt §2`).
- **CFG-EOS (§23, adjacent).** FX3-500: cfg2 caps `1/100` vs cfg1 caps
  `54/100`; guided EOS crosses (`+0.91`) where cond-only capped traces sit
  at `−6.14` (`docs/SUPERVISED_TRACK.md:1302-1309`). H-Direct (contrastive
  boost masks weak cond-only calibration) vs H-Indirect (unguided drift
  never reaches clean end states) left as ranked hypotheses with a
  preregistered tomography/factorial (§23 Stages 1–3) — **NOT-verified**
  whether Stage-1 read out in the receipts consulted here; §23 design
  itself is tested-form only (NOT-verified outcome).

## 1. Target-end-truth / supervision quality

*Claim tested:* trailing silence / untrimmed targets teach late EOS;
trimming donor+replay targets at content end sharpens the stop boundary.

Supporting evidence:
- `reviews/20261218_trimprop/REPORT.md` §A — SEQTRIM (both-side trimmed,
  λ1 recipe): PV caps valid-only `0 vs 5` untrimmed, DE/ç guards intact;
  first s11 screen with zero valid PV caps + intact PER.
- `docs/SUPERVISED_TRACK.md:2335-2337` — manifest trails `>0.25 s` in
  `69–97%` of rows; caps are Type-A silent-tail `53/53`.
- `reviews/20261220_s61prep/EOS_TET_DESIGN.md:10-17` — §44 precedent +
  Q3-3 (late=fast, early=slow) motivate both-side trimming; trimming only
  the new language leaves PV untouched (Neon #15 Q2a).

Opposing evidence:
- `docs/SUPERVISED_TRACK.md:2348-2351` — STEP3TRIM caps `6`: cure halves
  vs untrimmed step-3 (`12`) but does not hold at step 3 (PT donor
  untrimmed in that arm; scoped trim).
- `FINDINGS.md:544` — §58 Stage-0 on SEQSTEP4AR-S23: "trimming falsified
  as cause" (donor trails SHORTER than replay trim pool, median `0.13 s
  vs 0.18 s`; `FINDINGS.md:533-534`); caps mechanism read as head drift
  in that receipt — directly conflicts with the "trailing targets drive
  caps" reading. NOT-verified: the two receipts use different estimands
  (caps count vs diagnose late/premature); no head-to-head on one estimand.
- `reviews/20261220_eos_cpu/EOS_CPU.md` — PV late items' audio energy ends
  `≈0.1 s` after last phone (non-speech-tail share `0.27–0.32` late vs
  `0.63–0.70` good): late-stop is not explained by target tails on those
  items; head-silenced audio babbles on for good items instead.
- `docs/SUPERVISED_TRACK.md:2668-2672` — TET condition failed (B3b PV late
  `.360 < .40`); dominant B3b defect is PT premature, which trimming does
  not address mechanistically.

Status: **tested in SEQTRIM form (caps endpoint: supported at step 2,
falsified-as-held at step 3); untested in §61.3 TET form** (designed,
conditioned, unfired — `EOS_TET_DESIGN.md` + `docs/SUPERVISED_TRACK.md:2654-2672`).
The strong form "trailing-target ends are the PV-late driver" is
**falsified-form** only via the §58 Stage-0 trimming-parity audit on a
different backbone; no matched TET-vs-B3b diagnose arm exists.

Cheapest discriminating diagnostic (existing dumps): on already-dumped
PV11/PT11 traces (PAR/B3b/R1/D3A1000-3000), regress per-item late/premature
class on that item's *training-manifest trail length* (from the trimmed/
untrimmed manifests' receipts: `0ea6b94f`/`c047bd4d` in
`reviews/20261218_trimprop/REPORT.md` §A1) joined to `eos_cpu_results.json`
item classes. If trail length predicts late-stop after conditioning on
speech rate (Q3-3 frames/phone), TET survives; if rate absorbs it, TET is
dead without new training. Pure CPU join; no new gens. NOT-verified:
manifest trail table exists as a joinable artifact (builder was
`experiments/r9/build_trim_manifests.py`, `docs/SUPERVISED_TRACK.md:2302-2305`;
per-row trail receipt owed by `EOS_TET_DESIGN.md:43-47` prep list).

## 2. Teacher-forced vs free-running mismatch (exposure bias, H3)

*Claim tested:* TF metrics look clean while free-running trajectories
diverge; the EOS failure is invisible under teacher forcing.

Supporting evidence:
- `docs/SUPERVISED_TRACK.md:1530-1546` — phenomenon: PV retention degrades
  by 4k (macro `≈+0.020…+0.025` FAIL) while TF parent loss improves/flat;
  PV500 caps fail at 500 steps even where PV500 PER passes.
- `FINDINGS.md:366-372` — halving donor dose removes the TF memorisation
  pattern without rescuing PV4000; TF pattern not necessary for the
  free-running failure (but step-count/replay-overexposure/TF-mismatch/
  EOS-drift remain confounded, causal scope corrected 2026-12-16).
- `E1 receipt §2` — continuous margins: child EOS end-logit shifted down
  `−0.26` on identical GT, `−0.75` on parent trajectories, `−0.97` on own
  — shift grows from GT → generated, consistent with a trajectory component
  on top of an evaluator-side shift.
- `docs/EOS_PLAYBOOK.md:24-27` — head fitted on old states fails on
  free-running states the model no longer produces; refit on own
  free-running states recovers stopping (the playbook's core D1 premise).

Opposing evidence:
- `E1 receipt §18` — prefix-rollout full panel: **no child-specific
  horizon failure isolated**; release seam dominates; own-generator median
  stop errors similar across child/W2/CTRL@2000 at every Δ. Diagnostic
  negative for the tested PV500 form.
- `E1 receipt §2` — discrete cross-trajectory labels saturate (parent
  broken `46/50` on own trajectories): conditional TF criterion at serving
  threshold is uncalibrated on generated trajectories, so "TF clean / FR
  broken" cannot be read off the discrete audit.
- `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:28-35` — E3 head-swap null
  on child rollout states: premature counts unchanged under parent head,
  which is *consistent* with trajectory locus but also with "states already
  encode the (wrong) decision" — E3 does not separate TF-mismatch from
  state-drift (closed-loop caveat stated in receipt).

Status: **tested; strong H3 form (pure exposure bias, TF intact) falsified
for PV500** (rollout negative + GT-margin shift shows a TF-visible
evaluator component exists). A weaker mixed form (TF-visible shift +
free-running amplification) is **INCONCLUSIVE/confounded** — §26 decision
table explicitly keeps H1/H2/H3/H4 separable only via Stage-A interventions
(`docs/SUPERVISED_TRACK.md:1577-1585`), of which A3 read out negative and
A4 (TF EOS audit) outcome is NOT-verified in receipts consulted here.

Cheapest discriminating diagnostic (existing dumps): re-run the F4
cross-trajectory *continuous* margin analysis (already scripted in E1
receipt §2 style) stratified by target-duration bucket (E1 buckets) on
existing PV500 dumps: if the GT-margin shift `−0.26` is duration-flat
while the generated-trajectory shift grows with `Δ` horizon, the mixed
form is quantified without new rollout gens. Uses `dump_R1/`/`dump_D3A3000/`
state relays noted in `EOS_MECH_RECEIPT.md:44-47` (local copies NOT
committed; canonical on workers — NOT-verified locally).

## 3. Error accumulation over long utterances

*Claim tested:* premature-stop / caps concentrate where autoregressive
error has longest to compound (long content), independent of rate.

Supporting evidence:
- `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:13-20` — E1: premature
  elevation concentrates in the **longest-content tercile** (T3 Δ vs PAR
  `+.10` R1/D3A3000/D3B3000/B3b to `+.314` D3A2000); T1_short *improves*
  (`−.09..−.18`); 3–5 of each child's premature items already premature
  in PAR (inherited set, training pushes borderline long items over).
- `reviews/20261220_eos_cpu/DURATION_AUDIT.md` — AR donor median `3.71 s`
  vs PT replay `14.05 s` / PT eval `12.11 s` at similar phone rate: a
  duration-sensitive prior shifted by short AR targets predicts PT (long)
  hurt most — observed jointly (PV late DOWN `.50→.36`, PT premature UP
  `.17→.30` under B3b).
- `docs/SUPERVISED_TRACK.md:1299-1334` (§23) — cfg1 capped audio is long
  but phone-poor; H-Indirect posits unguided drift so clean end states are
  never reached (accumulation form, CFG-conditional).

Opposing evidence:
- `reviews/20261220_eos_cpu/EOS_CPU.md` Q3-3 — late=fast (`15.5–15.9 ph/s`),
  early=slow (`PT early 8.6–9.0 vs good 11.9`): rate, not raw length,
  separates classes; E1's T3 bucket confounds length with rate (NOT-verified
  separation: E1 buckets are `end_min` terciles, rate not partialled out).
- `docs/SUPERVISED_TRACK.md:1917-1918` — §33 pre-check: all MLS donors
  `≈14.8 s` median, near-identical, "duration alone is an unlikely
  explanation" for DE-vs-FR caps differences at that stage.
- `FINDINGS.md:403-408` — speaker count excluded as caps driver; T3
  fragment structure proven vs seconds (C1 full@⅓sec caps `11`; C2
  frag@matched-sec caps `5/6` at PER cost) — seconds-matched controls
  already consumed part of the "longer exposure → more caps" signal into
  fragment structure + PER tradeoff.

Status: **tested observationally (E1 buckets + duration audit); causal
form untested.** Duration-prior hypothesis "survives Neon F1/F2 available
tests" per E1 receipt, but E1 itself is bucket rates on small judged n
(PT judged `≈29–34`/arm, `±9pp` at 1σ — `EOS_CPU.md` Limits). No
length-controlled intervention (beyond E4 replay weighting, §5) has run.

Cheapest discriminating diagnostic (existing dumps): within the existing
dumps, fit per-item premature ~ duration + rate + donor-dose checkpoint
(logistic, items pooled across PAR/R1/B3b/D3A1000-3000 dumps already
collected for E1/E2). If duration survives rate adjustment, accumulation
gains support; if rate absorbs duration, §3 collapses into §5. Data:
`reviews/20261221_eosmech/e1e2_results.json` + `eos_cpu_results.json`
joins; CPU only. This is the E1 analysis extended by one covariate — the
receipts already contain both variables (Q3-3 rate + E1 buckets).

## 4. Implicit phonetic-progress representation

*Claim tested:* the backbone state carries (or fails to carry) an explicit
"how much content remains" signal that EOS could read; failure = state
behaves like elapsed-duration, not content-completion.

Supporting evidence:
- `reviews/20261220_eos_cpu/EOS_CPU.md` Q3-3 — EOS logit "behaves
  substantially like a duration prior": fast content ends before the prior
  fires (late), stretched content outlasts it (early). Same pattern on
  PV and PT, all arms.
- `reviews/20261220_eos_cpu/DURATION_AUDIT.md` — pools at similar phone
  rate but 4× duration difference shift stop behaviour as a duration prior
  would (PV late DOWN, PT premature UP jointly under short-donor training).
- `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:22-26` — E2: Δlogit
  (child−PAR) prem-vs-ctrl differences small/inconsistent; max jump in
  final 6 frames similar (premature `0.84–1.80` vs control `1.13–1.79`).
  No sharp-misfire signature; gradual state drift instead — consistent
  with a weak/absent progress readout, not a threshold glitch.
- `docs/SUPERVISED_TRACK.md:1834-1836` + `E1 receipt §21` — cursor COM
  kinematics non-discriminating (skip_frac 0, entropy identical
  W2/B3@500/B3@4000): coarse attention-cursor does not expose a progress
  variable that separates failing items.

Opposing evidence:
- `docs/EOS_PLAYBOOK.md:24-27` + §0.1 D1 results — the same state *does*
  separate speaking/done well enough that a linear refit on own states
  reaches `0` caps / `2%` early on held-out items (Mixed21/Mixed23).
  Progress information exists in the state; the shipped head misreads it
  after backbone moves. (But §43/EOSPIPE failures show this does not
  transfer to every regime/checkpoint — see §0.1.)
- `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:28-35` — E3: heads
  essentially unmoved (cos `0.9999984`); swap null. If progress were
  simply absent from child states, a refit on child states (E3's implied
  next step, §61.3 falsifier branch: "rollout-state head refit as
  diagnostic") should also fail — that refit has **not** been run on
  R1/D3A3000 dumps in receipts consulted here (NOT-verified).
- `FINDINGS.md:429-431` (Lead B) — modifier geometry preserved at encoder,
  lost downstream: progress-relevant content *is* in early states, which
  cuts against a blanket "no progress representation" claim.

Status: **untested as a representation claim.** No receipt trains/probes
an explicit remaining-content variable on EOS dumps; Q3-3/E1/E2 are
behavioural signatures consistent with duration-prior reading. The
discriminating refit (does a linear head on *child* rollout states
separate premature stops?) is designed (E3 in `EOS_MECHANISM_DESIGN.md`)
but the E3 that ran was a head-*swap*, not a rollout-state *refit*.

Cheapest discriminating diagnostic (existing dumps): fit the playbook
logistic head (existing `eos_head_refit.py` form, `docs/EOS_PLAYBOOK.md:49-51`)
on frozen `dump_R1`/`dump_D3A3000` states with item-split fit/eval, labels
from existing diagnose joins. Separation on held-out items ⇒ progress
signal present, head miscalibrated (D1 transfers); failure ⇒ signal absent
from child states (architecture/supervision needed, §8). CPU-minutes on
existing dumps; this is exactly EOS_MECHANISM_DESIGN E3 as written
(`reviews/20261220_s61prep/EOS_MECHANISM_DESIGN.md` E3).

## 5. Conditioning × duration × content completion

*Claim tested:* stop errors are joint functions of voice/text conditioning,
utterance duration, and whether content is complete — not of any one alone.

Supporting evidence:
- `docs/SUPERVISED_TRACK.md:1302-1334` (§23) — cfg decomposition: guided
  EOS (`eos_cond−eos_uncond` contrast) holds the stop gate; cfg1 caps
  `54/100` vs cfg2 `1/100` at same checkpoint. Conditioning strength is a
  first-order EOS variable.
- `docs/EOS_PLAYBOOK.md:33-35,112-116` — refit must cover served regimes
  (guidance values/schedules, feature encoder, short+long): head fitted
  at cfg2 on sentences "says nothing about words at guidance 3"; adapted-
  model empty outputs concentrate on SHORT items (≤16 ref phones `6/46`
  vs `0/366` long, speaker/length confounded) with frame-1–2 logit spikes.
- `reviews/20261220_eos_cpu/B3B_EOS.md` — PT boundary is training-modulated
  (parent early items persist `4/5` under B3b; `2` good→early new) while
  PV late is parent-carried (`67%` persistence): same conditioning change,
  opposite completion errors by panel duration/content.
- `reviews/20261221_e4harvest/E4_REPORT.md` (also `FINDINGS.md:628-635`) —
  E4 duration-weighted PT replay (T3 share `41%→66%`, matched seconds):
  PT premature `0.238 vs 0.280` D3a — **not materially reduced** (2 judged
  items, CIs overlap widely); never-stop `0/78 vs 3/84` directional only.
  Duration reweighting alone does not move completion errors.

Opposing evidence:
- `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md:6-11` — E5 kills the
  chunk-boundary completion term for eval dumps (upstream chunks at ≤50
  tokens; UPB evaluator single-shot). One conditioning×completion
  interaction (per-chunk EOS) is falsified for the measured regime.
- `FINDINGS.md:403-405` — speaker count excluded as caps driver (FR
  72spk/1h caps `4/3` = FR 24spk/1h): voice-conditioning diversity alone
  does not drive stops in that test.

Status: **tested piecemeal; joint factorial untested.** CFG (§23, outcome
NOT-verified), duration buckets (E1), E4 reweighting (negative for tested
form), and short-utterance strata (§7 playbook) each move one factor. No
receipt crosses conditioning × duration × completion in one design.
E4's negative is for replay-composition form only (`FINDINGS.md:628`).

Cheapest discriminating diagnostic (existing dumps): from E1/E2 dumps,
tabulate premature/late by (duration tercile × speech-rate tercile) —
the 3×3 cell already implied by §3's diagnostic. Content completion is
already in the diagnose labels (last-phone-aligned); conditioning is
fixed at served cfg2 in dumps, so this isolates duration×rate completion
without new gens. If the T3-long elevation survives rate stratification,
completion (not just prior) is implicated; if it vanishes, §5 collapses
to §4's duration-prior reading.

## 6. Temporal-representation drift during cumulative acquisition

*Claim tested:* each acquisition step drifts the backbone's temporal/EOS
behaviour cumulatively, so later-generation models stop worse even when
per-step PER holds.

Supporting evidence:
- `FINDINGS.md:455-459` — three-step cumulative DE→ES→PT: step-3 retains
  DE/ES and acquires PT on both seeds, but PV safety does NOT replicate
  (caps valid-only step3 s23 `5`, s11 `12`; step2 `5/3`): temporal safety
  erodes with cumulative steps while PER retention holds.
- `docs/SUPERVISED_TRACK.md:2299-2301` — SEQSTEP3L2: PV macro repaired
  (CI-upper `+0.0164` PASS) but caps `11` FAIL — λ2 cure does not
  replicate at step 3.
- `reviews/20261220_s61prep/R1_EOS.md:15-18` + `D3_REPORT.md:45-51` —
  PT premature present from step 1000, both seeds, roughly dose-flat
  after induction (PAR `.174` → D3A `.318@1000 → .238@2000 → .280@3000`;
  R1 `.250`); PV late inherited (`.500 → .424@3000`, slow improvement).
  Induction-then-plateau, not monotonic erosion.
- `E1 receipt §20` — backbone drift already cap-causal by 1000 steps
  (BB@500 caps `10→1`); single backbone-drift process with
  step-dependent manifestations.

Opposing evidence:
- `docs/SUPERVISED_TRACK.md:2335-2337` — triage: EOS margins **flat
  across steps** (no monotonic erosion; cap items pre-separated at
  step 1). Directly opposes cumulative-erosion reading on the margin
  estimand (different estimand from caps counts — NOT-verified
  reconciliation).
- `reviews/20261220_eos_cpu/EOS_CPU.md` transitions — PV late item set
  largely stable (`74–79%` persistence PAR→child): the late pathology is
  inherited item-level, not progressively created. PT churn is item-level
  both ways (A2: `2` early→good vs `1` good→early).
- `FINDINGS.md:540-544` — SEQSTEP4AR caps mechanism read as head drift in
  that receipt while E3 (§0.6) falsifies head-weight drift on R1/D3A3000
  heads (cos `0.9999984`). NOT-verified: whether §58 "head drift" meant
  effective-logit drift (backbone-driven) rather than weight drift; the
  receipts use the term differently. Flagged as terminology conflict.

Status: **tested; monotonic-erosion form falsified** (flat margins +
item persistence + dose-flat-after-1000). **Induction form supported:**
a step-1/≤1000-step backbone move induces the premature class, which then
persists item-wise across further steps/seeds. Whether induction is
backbone-state drift vs duration-prior shift (§3/§4) is unresolved.

Cheapest discriminating diagnostic (existing dumps): item-level transition
matrices already exist for PAR→A1/A2/B3b (`EOS_CPU.md`, `B3B_EOS.md`);
extend the same join to D3A1000→2000→3000 dumps (already collected for
E1) and test: (a) new-premature creation rate per step ≈0 after 1000
(induction) vs >0 each step (erosion), (b) margin trajectory per item
flat vs trending. Pure CPU on existing dumps; resolves the flat-margins
vs caps-growth estimand conflict on one item set.

## 7. Selective functional distillation of trajectories

*Claim tested:* matching parent *function* (velocity / EOS-logit /
final-z trajectories on replay) selectively — not by brute replay volume —
prevents temporal drift while acquiring new content.

Supporting evidence:
- `reviews/20261217_seqdist/REPORT.md` + `FINDINGS.md:444-448` — velocity
  distillation λ=1 cuts DE loss `−0.0226 CI<0` vs matched control
  (~60% of SEQ regression) at `~0.9%` loss share; gates FAIL (§37) but
  effect vs matched controls is CI-excluding-zero, s11+s23.
- `FINDINGS.md:317-322` — parent-anchored EOS-logit matching (§28,
  λ=0.03) rescued PV500 caps seed-11 (`1 vs 10`, p=`0.0156`; TF GT drift
  `−67%` MSE), dose-response λ `0.0012→10, 0.01→4, 0.03→1` caps.
- `docs/SUPERVISED_TRACK.md:2046-2049` (§41) — SEQANCHOR falsifier design:
  if EOS-anchor insufficient → velocity distillation (the ladder that
  produced r8). Selective-distillation lineage is preregistered, not
  post-hoc.
- `reviews/20261218_trimprop/REPORT.md` §A — SEQTRIM runs λ=1 + trimming
  jointly: caps `0`, DE intact — distillation+trim stack reads PASS at
  step 2 (single-variable attribution vs λ1 caps-only; PER CIs straddle 0).

Opposing evidence:
- `FINDINGS.md:320-322` — §28 seed-23 replication **FAILED**: caps `13 vs`
  seed-11 `1` (p=`0.000977`); rescue is seed-11 specific, no
  operating-point claim.
- `FINDINGS.md:446-449` — λ=2 STALLS, null-branch STALLS, `anchor_z`
  STALLS; SEQSTEP3 λ2 caps `11` FAIL (`docs/SUPERVISED_TRACK.md:2299-2301`):
  dose escalation does not buy the remaining retention; operating point
  stuck at λ=1 partial effect.
- `FINDINGS.md:450-454` — corrected-replay attribution: plain DE-inclusive
  replay alone gives `+0.0038` vs parent; ~71% of the λ1 gain is
  flow-replay, anchor residual inconclusive. Selective term's marginal
  value over (correct) replay composition is small and CI-straddling.
- `FINDINGS.md:434-443` — SEQ46-01/02 confounds: early VELDIST-family
  absolute readings invalid (DE rows absent; dgx2 wrong replay). Only
  matched-within-effective-replay contrasts survive.
- EOS-specific: **no VDIST receipt reports an EOS-diagnose endpoint**
  (caps/PER only); SEQDIST PV caps `4` FAIL while PER improved
  (`reviews/20261217_seqdist/REPORT.md` Verdict). Functional matching
  helped content retention without curing stops.

Status: **tested for PER retention (partial effect, λ=1, seed-locked for
EOS-anchor form); untested for EOS endpoints.** "Selective" forms
(per-regime/per-subgroup weighting, `docs/SUPERVISED_TRACK.md:2126-2128`)
remain designed-not-run. EOS-logit matching's seed-11 rescue is
falsified-as-general (seed-23 failure).

Cheapest discriminating diagnostic (existing dumps): SEQDIST-S11 dumps
already exist (EOSPIPE dumps, `docs/SUPERVISED_TRACK.md:2135-2141`).
Run the official diagnose estimand (threshold −1/countdown 1 replay)
VS the SEQANCH/SEQREP controls' existing gens/dumps if present
(NOT-verified: control dumps may not exist — EOSPIPE targeted SEQDIST-S11
only). If λ1 dumps show no premature advantage over eos-only control,
velocity matching does not reach the stop decision and §7 closes for EOS
without new training. CPU replay only.

## 8. Lightweight architectural temporal-progress mechanisms

*Claim tested:* an explicit progress/duration/countdown mechanism (small
architectural addition) fixes stops that data/replay/distillation cannot.

Supporting evidence (design-level only):
- `reviews/20261220_s61prep/EOS_MECHANISM_DESIGN.md` E4 — candidate list
  includes "EOS-countdown conditioning" as a prevention variant, ordered
  after E1–E3 diagnostics (GPU only after E1–E3).
- `docs/SUPERVISED_TRACK.md:2813-2816` (§63) — next EOS step named as
  "trajectory-level hypotheses (duration supervision / target-end-truth
  unfired conditions / temporal mechanisms)" — architectural mechanisms
  are the recorded next branch, not a tested arm.
- `docs/PROSODY_AND_DURATION.md:49-50,70` — objective has no duration/
  pause/boundary term; EOS labels terminal frames, not remaining
  duration. (Gap statement, not evidence for any mechanism.)
- Upstream contrast (`docs/history/FINDINGS_LOG.md:495-500`):
  `frames_after_eos=3` tolerance + chunked serving exist upstream;
  UPB single-shot `countdown=1` has neither. NOT-verified as a fix —
  tolerance shifts the estimand, it does not supply progress.

Opposing evidence:
- `docs/SUPERVISED_TRACK.md:2103-2106` (§44 rejected arms) — terminal-margin
  hinge (blunt, raises global bias → premature/tail deletions), EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus), and
  duration/stretch penalty (ill-posed under TF flow-matching without
  rollouts) were **rejected at design time** as the first arms. The
  lightweight-mechanism family was considered and deferred with reasons.
- `FINDINGS.md:413-422` — backbone-LR attenuation falsified as rescue
  (caps `5/7` vs gate `≤4`, FR cost `+0.0299` both seeds); BB-INTERP no
  Pareto knee (FR acquired in same backbone directions as drift).
  Cheap global stabilisers trade acquisition 1:1 — any progress mechanism
  must beat this tradeoff curve, which no receipt yet demonstrates.
- `docs/EOS_PLAYBOOK.md:84-85` — frame floors / higher guidance hide early
  stops, cost onsets (guidance 3 → wrong first phone `45–50%`), do nothing
  for late stops. Inference-time lightweight patches are measured-negative.

Status: **untested.** No architectural temporal-progress arm (countdown
conditioning, remaining-duration head, progress token) has trained in
UPB receipts consulted here. Prior lightweight forms (bias, LR, floors,
guidance) are falsified-form. §8 is the only family with zero training
evidence either way.

Cheapest discriminating diagnostic (existing dumps, pre-architecture):
the §4 rollout-state refit. If a linear head on child states separates
premature stops (progress present, readout wrong), an architecture change
is unjustified and §4/§0.1 D1-form is the cheap path; if it provably
cannot (held-out separation at chance on `dump_R1`/`dump_D3A3000`), §8
earns its first training arm. Running §8 before §4's diagnostic spends
GPU budget on a question CPU dumps already answer. (Order matches
`EOS_MECHANISM_DESIGN.md` E1→E4 costing.)

## Cross-family synthesis

| family | status | one-line verdict |
|---|---|---|
| 1 TET/supervision | tested (SEQTRIM caps ✓ step2, ✗ step3); TET arm unfired | Trimming cures silent-tail caps, not diagnose late/premature |
| 2 TF vs FR mismatch | tested; pure-H3 falsified PV500 | TF-visible shift exists; amplification confounded |
| 3 Long-utterance accumulation | observational only | Longest tercile carries premature elevation; rate confound open |
| 4 Progress representation | untested | Behaviour = duration prior; state-probe (refit) never run on R1/D3A dumps |
| 5 Conditioning×duration×completion | piecemeal tested | CFG/E4/short-strata each negative-or-open; no joint factorial |
| 6 Cumulative drift | monotonic falsified; induction supported | Premature class induced ≤1000 steps, then item-persistent |
| 7 Selective distillation | PER: partial ✓; EOS: untested | λvel=1 helps content, not stops; EOS-anchor seed-locked |
| 8 Architectural progress | untested | Designed-not-run; cheap cousins (bias/LR/floors) falsified |

Load-bearing facts every family must respect:
- Head locus dead three ways: grafts (S1/S2), bias sweep (`[−4,+4]`
  cannot cure), E3 swap null + cos `0.9999984`
  (`E1 receipt §1`; `EOS_CPU.md`; `EOS_MECH_RECEIPT.md:28-35`).
- Locus = backbone state trajectory (BB1/BB2 double dissociation,
  @4000 transformer-only rescue) (`FINDINGS.md:313-316,372-376`).
- PV late = inherited, item-persistent (`67–79%`), fast-speech;
  PT premature = training-induced by ≤1000 steps, slow-speech,
  longest-tercile concentrated (`EOS_CPU.md`; `EOS_MECH_RECEIPT.md:13-20`;
  `R1_EOS.md`).
- Promotion HALTED on EOS throughout §59–§63 despite q/PER passes
  (`D3_REPORT.md:59-66`; `E4_REPORT.md` Judgement).

Cheapest next measurements (CPU, existing dumps, ordered):
1. §4/§8 gate: rollout-state refit separation test on `dump_R1`/
   `dump_D3A3000` (EOS_MECHANISM_DESIGN E3 as written).
2. §3/§5 gate: duration+rate joint logistic on E1/E2 + Q3-3 joins.
3. §6 gate: D3A1000→2000→3000 item transitions (induction vs erosion).
4. §7 gate: diagnose-replay SEQDIST-S11 EOSPIPE dumps vs controls.

NOT-verified in this synthesis (explicit): upstream source beyond E5
receipt wording; §23 Stage-1/2 outcomes; §26 A4 TF-audit outcome;
whether `dump_*` state relays are present locally (receipts say working
copies NOT committed, canonical on workers);
§58-vs-E3 "head drift" terminology reconciliation; manifest trail-table
joinability for §1 diagnostic. No claim above rests on re-execution.



