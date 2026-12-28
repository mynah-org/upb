# EOS evidence map — every falsified form, its exact scope, and what remains open

Mac-only audit, 2026-12-28. Read-only synthesis of existing receipts; no new
measurement, no worker contact, no GPU. Companion:
`EOS_CANDIDATE_MECHANISMS.md` (next designs) and `proto/` (CPU prototype).

Sources read in full or by section: `PLAN.md` §13.17, §13.22, §13.28–13.40;
`FINDINGS.md` EOS blocks (Lead A, Night-6, Day-3, §60–§63, E6/TF, M1,
2026-12-25/26); `reviews/20261227_night2/NIGHT2_RECEIPT.md` (S74-05, S74-08);
`reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md`;
`reviews/20261226_macwindow/EOS_TAXONOMY.md` (incl. §4.3 amendment);
`docs/SUPERVISED_TRACK.md` §§64–71b; `reviews/20261222_neon_h1/{Q2_FINAL,S71,S71B}_READOUT_RECEIPT.md`;
`reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md`;
`reviews/20261223_night/D4_RECEIPT.md`; `reviews/20261224_night/M1_RECEIPT.md`;
`reviews/20261224_mac2/INDUCTION_PREREG.md` (Levels I/II);
`reviews/20261223_mac_research/NEUTTS_AUDIT.md` + `NEUTTS_DEEPENING.md`;
`experiments/r9/next/{residual_head_screen,tf_freecap}.py` headers and gates;
Pocket Duplex `research/UPB_TRANSFER.md` EOS/boundary entries (read-only,
cross-project claims flagged as such — never UPB-verified by import).

## How to read the verdicts

- **FALSIFIED-FORM**: the exact tested instantiation (checkpoint(s), taps,
  head recipe, split, gate) is dead. Nothing follows about other forms.
- **FALSIFIED-FAMILY**: every reasonable member of the mechanism family on
  this backbone, in the tested regime, is covered by the evidence.
- **NOT-TESTED**: gated off, deferred, or never run. An untested form is
  not a falsified form.
- **INCONCLUSIVE**: the locked decision rule fired no branch (usually:
  intervals contain the null, or the instrument failed calibration).
- **SUPPORTED-FORM**: positive in the tested recipe/scope only.

The single most common error in UPB EOS history was collapsing these five
into "EOS is unsolvable" or "the head just needs calibration". The map
below keeps them separate.

## 0. Executive synthesis

1. **The frozen-state serving-monitor route is closed in its preregistered
   form.** On free-running captures the best frozen plan readout (EOS-tap
   ridge) exactly matches the raw EOS logit (matched AUC 0.835 = baseline,
   margin 0.0; G1 FAIL, S74-05), and a teacher-forced–trained readout does
   not transfer to free-running states (0.639 < 0.75; G2b FAIL, S74-08).
   Completion signal in deployment states is already owned by the existing
   EOS tap; no separate frozen readout lifts over it. This closes
   *frozen monitors*, not *induced representations* (Level II,
   `INDUCTION_PREREG.md`): by the data-processing argument, a frozen head
   cannot create information the backbone state does not carry in usable
   form, and none of these failures touch what backbone adaptation under
   temporal supervision could learn.
2. **Under teacher forcing the EOS head is a content-plan × acoustic-end
   detector, not a clock.** Insertions and uniform warps shift firing by
   exactly their length; missing terminal content suppresses firing far
   past both the manipulated and the original end. Pure elapsed timer and
   pure progress×silence are both rejected (§71b, with corrigendum). The
   DELETE family that once clouded this reading is retired as incoherent.
3. **Free-running "premature" stops on PT/AR are content-complete.** The
   suppression oracles find zero recoverable content (0/18 PT, 0/30 AR)
   behind duration-premature stops, with confident crossings. There is no
   threshold-delay or counter-delay headroom on either panel. The residual
   real defects are late stop / silent tail, frame cap, babble/extra
   content, and internal omission (the last still unmeasured by any locked
   instrument).
4. **Free-run failure is a closed-loop trajectory phenomenon, not an EOS
   clock offset**: TF firing offset median 0 frames vs free-run −13.9
   frames (PT), paired r = 0.16. Stop time compresses true duration
   (stop ≈ 0.2·Tend + 0.5·Lsym) across panels, unifying PT "premature"
   (long items) and PV "late" (short items) as one rate-compression law.
5. **H1 (tail-contaminated targets) and H8-lite were never falsified as
   families.** H1-as-training-fix is INCONCLUSIVE on its locked rule;
   prevention trimming at pool build is SUPPORTED for Type-A caps in one
   chain recipe. H8-lite (aux remaining-frames supervision, head discarded)
   was gated off by the preregistered TF branch (A1) and never ran; its
   redesigned form (head in the loop, §64d owed) is exactly the open
   Level-II family designed in the companion document.
6. **What remains genuinely open**: (a) whether backbone adaptation can
   induce a usable free-run progress/completion variable (Level II);
   (b) the internal variable the TF head reads (remaining fraction vs
   terminal-prefix attention vs decoder plan state — item-level TF
   manipulations cannot separate them further); (c) the free-run
   decomposition of the −13.9-frame PT offset (Part A trigger evaluation
   INVALID after the S69-04 measurer bug — must be re-run); (d) internal
   omission rate on every panel; (e) whether late/cap/babble share the
   stop-time compression mechanism or need separate treatment.

## 1. Verdict table

| # | Mechanism | Form actually tested | Verdict | Scope of the verdict |
|---|---|---|---|---|
| 1 | Frozen free-run residual monitor | Ridge/MLP heads on Z/L12/L20/L12+L20/EOS taps, (t,Lsym)-matched, speaker-disjoint, PT FREECAP (D3A3000), G1 gates | **FALSIFIED-FORM** (S74-05) | Best plan arm = EOS tap = raw EOS logit (0.835, margin 0.0). No lift over EOS tap/clock/Z/dual-prior baselines in deployment states |
| 2 | TF-trained readout carried to free-run | Best TF plan tap → free-run test, same G2b threshold | **FALSIFIED-FORM** (S74-08) | 0.639 < 0.75; TF signal (AUC 1.000 in TF) is GT-history regime-specific |
| 3 | TF plan readout lift over acoustics | L20 ridge vs Z ceiling, TF captures (PT diagnostic) | **FALSIFIED-FORM** (margin rule) | Plan AUC 1.000 but Z 0.928 → margin 0.072 < 0.15. No *plan* lift demonstrated under TF either |
| 4 | Linear remaining-content probe on z | Linear probes + covariates, frozen free-run dumps (R1/D3A3000/E4C3000) | **FALSIFIED-FORM** (E6) | Partial dR² ≤ 0 in 5/6 cells; elapsed alone R² 0.52–0.71. MLP/divergence forms: #5, #6 |
| 5 | Explicit cursor readout (Level I-a) | Linear+MLP progress probes, audio-side + text-side cells, PT+DE, BASE-only and deconfounded training | **FALSIFIED-FORM** (M1) | Terminal AUC 0.29–0.52, false-complete ≥ 0.89 at every tap. Zero-shot cursor on frozen D3A3000 dead |
| 6 | Frozen 2-channel (p̂,m̂) head (Level I-c) | Counterfactual-trained progress + on-track heads on frozen taps | **PARTIAL / FALSIFIED serving form** (`INDUCTION_PREREG` (a), variant-(a) screens) | m̂ terminal AUC 0.95–0.99 on *full* mismatch only; p̂ gates fail (advance 0.22–0.26, max p̂ ~1.08); free-run deranged cells ≈ 0.50 (faithful wrong plan). No serving use |
| 7 | Candidate attention-head steering | Ablate L5H0/L6H3/L6H4 (and candidate sets L0H5/L1H9/…), TF cells | **FALSIFIED-FORM** (D4) | Median firing shift 0 in all ablation cells; perturbations real but bidirectional. No directional EOS control via these heads |
| 8 | Soft-DP alignment-likelihood verifier | DP over emission posteriors (M3), RT- and GEN-trained heads | **FALSIFIED-FORM** (M3/S72-08) | Terminal-truncation AUC 0.522 (chance); RT→GEN collapse 0.357–0.675. Alignment likelihood ≠ completeness evidence |
| 9 | External target-blind zero-shot verifier (Duplex) | External verifiers on generated latents, missing-final-unit detection | **FALSIFIED (cross-project)** W236–242 | TRUNC1 ≈ chance zero-shot in all regimes; supervised coverage features recover TRUNC2 (.936) not TRUNC1 (.738). UPB-side analogue untested by import — see §2.9 |
| 10 | H1 trim as caps prevention | Target-end TRIM at pool build, DE→ES→PT chain (SEQTRIM/TRIM25P) | **SUPPORTED-FORM** | Step-2 caps 0 vs 5 untrimmed; step-3 joint PASS. Type-A silent-tail caps only, that recipe |
| 11 | H1 trim as EOS training fix (sb-trimmed replay) | Speech-bounds-trimmed replay, verbatim donor, 1000 steps vs D3a@1000 | **INCONCLUSIVE** (locked §67 rule) | PV late Δ 0.000 CI [−.059,+.059]; PT premature Δ +0.065 CI [0,+.161]. No branch fired; points adverse |
| 12 | "Untrimmed tails cause caps" (causal form) | EOS diagnose on SEQSTEP4AR-S23 | **FALSIFIED-FORM** | Caps locus = head drift on that checkpoint. Prevention (#10) ≠ causation here |
| 13 | H8-lite aux supervision (head discarded) | — | **NOT-TESTED** | Gated off by preregistered §64c branch A1; trigger never met through §71b. Redesigned H8 (§64d) owed, never run |
| 14 | Global EOS bias/threshold cure | Bias-equivalent shifts Δb ∈ [−4,+4], PV/PT CPU + replay | **FALSIFIED-FORM** (§60/61) | No shift cures PV late (item-persistent: late = fast speech). Diagnostic rescue on PV500 caps is symptomatic, seed-fragile (#15) |
| 15 | Parent-anchored EOS-logit matching (training cure) | λ ∈ {0.0012, 0.01, 0.03} EOS anchor (§28) | **FALSIFIED as operating point** | Seed-11 rescue (caps 1 vs 10) failed seed-23 replication (13 vs 1). Single-seed rescues inadmissible |
| 16 | Threshold/counter delay to recover content | EOS suppression oracle (silence-until-cap continuation) | **FALSIFIED-FAMILY** (premature side) | 0/18 PT + 0/30 AR gain >5%; stops are confident (medians +2.5…+3.8) and content-complete. Delay buys tail/babble |
| 17 | D1 EOS-head refit (universal form) | Head-only refit on own free-run states, diagnose→fit→validate | **FALSIFIED-FORM (universal)**; tool-gated narrow form survives | Mixed21 caps→0 but harms healthy DEACQ (+0.04 PER); SEQDIST + SEQSTEP4AR validate FAILs. EXPERIMENTAL tool only |
| 18 | Pure elapsed-timer EOS (TF) | FREEZE/SILENCE insertions, RATE_SLOW warp, TRUNC_ONLY | **FALSIFIED-FORM** (§66/71/71b) | Insertions tracked +K exactly; warp tracked exactly; truncation suppresses past Tend_orig. Timer cannot explain TF firing |
| 19 | Pure progress×acoustic-silence detector (TF) | TRUNC_ONLY vs FREEZE_TRUNC contrast | **FALSIFIED-FORM** (§71b) | Missing terminal content suppresses ~5× beyond FREEZE_TRUNC depression; fed silence does not substitute. Total consumed length interacts |
| 20 | DELETE-family clock probes | DELETE (D∝Tend), DELETE_ABS (D=25) | **RETIRED (instrument)** | Panel-divergent, sign-flipping with D: midpoint discontinuity derails. No clock reading obtainable from deletion |
| 21 | Duration-ratio premature/late *rates* | Whole-file ratio bands as named rates/gates | **FALSIFIED (instrument)** | Oracle: premature-band items are coverage-complete. Bands demoted to screening (§7) |
| 22 | `p_complete` conjunctive completeness lock | STIT ctc_completeness on REAL ES (battery v4) | **FALSIFIED-FORM** | LOCK_FAILED all bins; blind to internal omissions (FC 0.90–0.98), weak on DROP_LAST (0.24–0.50) |
| 23 | Duration-weighted replay for EOS (E4) | Matched-seconds PT replay T3 41%→66% | **NEGATIVE (tested form)** | PT premature-proxy 0.238 vs 0.280 (2 items, noise) on a now-demoted proxy endpoint. Weak evidence either way |

Rows 1–9 are the monitor/readout closures detailed in §2. Rows 10–13 are
H1/H8 (§§3–4). Rows 14–17 are the calibration family (§5). Rows 18–20 are
the TF probes (§6). Rows 21–23 are instrument retirements (§7).

## 2. Frozen-state monitors and readouts (rows 1–9)

Common structure: backbone frozen; a head (ridge/MLP/probe) reads taps
(Z = generated latent, L12/L20 = backbone residual stream, EOS tap =
`z_pre_eos`, the exact EOS-head input) at each frame. None of these forms
update the backbone, so by construction none can falsify Level-II
induction. What they jointly falsify is the *serving-monitor* claim: that
an already-trained backbone's free-run states contain a completion signal
a separate readout can exploit beyond what the EOS head already uses.

### 2.1 G1 — free-run-trained residual head (S74-05, CONFIRMED)

- **Form tested** (`residual_head_screen.py`, `EOS_TAXONOMY.md` §4.1 as
  amended §4.3; FREECAP27 screen, D3A3000 PT free-run captures, oracle
  `end_frame_by_phone` labels, recognizer frames → codec frames //4):
  primary contrast 0-left vs ≥2-left (1-left excluded from training),
  evaluated **elapsed-matched within (t, Lsym) strata** (a pure clock
  scores 0.50 by construction), speaker+text-disjoint union-find split
  over all identity fields, utterance bootstrap ≥1000 in the amended
  screen. Gates: matched AUC ≥ 0.80, lo95 ≥ 0.75, margin ≥ best baseline
  + 0.15 (baselines: clock f(t), f(t,Lsym), VAD-energy, raw EOS logit,
  windowed-Z acoustic ceiling Zw, dur_prior), active-speech contrast
  (1–2-left vs ≥6-left) co-gate.
- **Measured** (`NIGHT2_RECEIPT.md`): best plan arm (EOS-tap ridge)
  matched AUC **0.835 = raw EOS-logit baseline (margin 0.0)**, lo95
  **0.724 < 0.75**, active **0.746 < 0.80**. G1 FAIL in preregistered
  conjunctive form. The absolute leg (0.835 ≥ 0.80) passes; every lift
  leg fails.
- **Excluded**: any frozen ridge/MLP readout (tested taps/recipes) that
  lifts over clock, acoustics (Z/Zw), duration prior, **and the EOS tap
  itself** on deployment-domain states. The completion signal exists in
  free-run states but is carried by the existing EOS tap — a separate
  monitor adds nothing over the head the model already has. PLAN §13.40
  wording: "Serving-monitor route via frozen-state readout is closed in
  preregistered form."
- **Not excluded**: (i) backbone-adapted readouts (Level II — the head
  would be training the representation, not reading it); (ii) recurrent
  readouts with persistent state (a GRU-64 arm existed in
  `INDUCTION_PREREG` variant (a) design but the executed screen's arms
  were ridge/MLP per-frame heads — a recurrent frozen monitor is a new
  preregistration, and §13.40's closure covers the tested forms);
  (iii) panels/languages beyond PT (G2a PT→AR transfer was not reported
  in the night-2 receipt — status NOT RUN in this record, §9);
  (iv) use as an offline diagnostic (the screen itself remains a valid
  instrument; closure is of the *serving* claim).

### 2.2 The TF residual screen (diagnostic run, pre-G1)

- **Form**: same screen family on teacher-forced captures (PT diagnostic
  run, worker receipt `staging-step4/residual_pt_v1.json`; numbers here
  via `EOS_DOMAINSHIFT_NOTES.md`, transcribed from `NIGHT_NOTES` — the
  JSON itself was not re-read on this Mac, §9).
- **Measured**: G1 FAIL on margins only. Best plan arm (L20|ridge)
  matched AUC **1.000 (lo95 1.0)**, but Z|ridge ceiling **0.928**
  (margin **0.072 < 0.15**); active-contrast margin **0.096 < 0.15** over
  the raw EOS logit. Diagnostic only (dur_prior baseline absent in that
  run).
- **Excluded**: "plan lift over acoustics exists under teacher forcing."
  In TF, Z_t is conditioned on the ground-truth prefix, so the acoustic
  ceiling is inflated by construction; remaining-content information is
  present in TF taps (AUC 1.000) but no *plan-specific* component above
  acoustics is demonstrated. This is the correct reading despite the
  perfect AUC: without the margin rule, TF AUC 1.000 masquerades as a
  plan readout.
- **Not excluded**: TF-form diagnostics of representation content
  (e.g. §6's manipulations, which measure the EOS head itself under
  controlled streams — a different instrument).

### 2.3 G2b — TF-trained head carried to free-run (S74-08, CONFIRMED FAIL)

- **Form**: best TF plan tap (EOS ridge) trained on teacher-forced
  captures, evaluated on the same free-run test as G1 (proper free-run
  labels only; `EOS_TAXONOMY.md` §4.3 amendment splits G2b as
  DIAGNOSTIC ONLY, threshold AUC ≥ 0.75).
- **Measured**: matched AUC **0.639 < 0.75 (lo95 0.486)** vs
  free-run-trained 0.835.
- **Excluded**: TF→free transfer of frozen readouts. Jointly with §2.2:
  the TF AUC-1.000 signal is regime-specific GT-history information that
  evaporates in deployment states. Any future proposal whose evidence is
  TF-only (probes, heads, or training-time metrics) inherits this
  burden: free-run evaluation is the arbiter.
- **Not excluded**: training-time auxiliaries evaluated free-running
  (they change the states, so G2b's frozen-transfer failure does not
  apply to them — but their success metric must be free-run).

### 2.4 E6 — linear remaining-content probe on z (frozen dumps)

- **Form**: linear probes of remaining content from pre-end
  free-running z-states (R1/D3A3000/E4C3000, PT+PV panels, grouped CV),
  partialling elapsed+length covariates.
- **Measured**: remaining content **not** linearly decodable from z
  beyond elapsed+length (partial dR² ≤ 0 in 5/6 cells; D3A3000
  significantly negative on both panels); elapsed decodes at R²
  0.52–0.71. EOS-head direction orthogonal to elapsed/remaining probes
  (|cos| ≤ 0.05). Early-stopping items show **no** pre-cutoff
  Mahalanobis drift elevation (closer to the good manifold than good
  items near the true end — drift H2 unsupported in this form). Stop
  time compresses duration: stop ≈ 0.2·Tend + 0.5·Lsym on all panels.
- **Excluded**: linear-z remaining-content code, and zero-shot
  drift-based premature diagnosis, on those checkpoints/dumps.
- **Not excluded**: nonlinear/multi-tap/divergence readouts (#5/#6 test
  them); adapted representations. E6's compression law is retained as a
  *phenomenology* to explain, not a mechanism.

### 2.5 M1 — explicit cursor (Level I-a) falsified; divergence (I-c) open

- **Form** (`BD_PREREG` M1; `M1_RECEIPT.md`): frozen D3A3000, TF cells
  BASE/RATE_SLOW/RATE_FAST/PAUSE/TRUNC/SUFFIX_SWAP/TARGET_MISMATCH
  (PT+DE, 100 items/cell) + text-side cells (acoustics fixed, plan
  perturbed). Linear and 1-hidden-layer MLP progress probes at taps
  z/L4/L8/L12/L16/L20/L23 + z_pre_eos; BASE-only and
  deconfounded (BASE+SLOW+PAUSE) training; speaker-disjoint.
- **Measured**: F3 FAILS everywhere — terminal AUC **0.29–0.52**,
  false-complete **0.89–1.00** (audio-side and text-side, PT and DE,
  linear and MLP; MLP best suffix ≤ 0.628). Pause MAE does not beat
  clock (0.078–0.134 vs 0.037). Warp/trunc MAE readings are
  clock-collinear by construction (clock MAE ≈ 0.002 on warps) and were
  **not** used as discriminators — correctly.
- **Excluded (binding scope, M1 receipt)**: Level I-a — an explicit
  cursor readable without counterfactual training — on frozen D3A3000,
  linear and MLP, audio- and text-side, PT+DE.
- **Explicitly NOT excluded** (Rank-0 forensics, 0 GPU-h): divergence
  information in frozen h_t. Direct counterfactual classifier:
  TEXT_MISMATCH terminal AUC **0.845** vs length-only 0.509;
  TARGET_MISMATCH 0.879 vs 0.453. The BASE-trained probe's AUC ≈ 0.29
  inversion is an out-of-distribution shift effect, not absence of
  information. Level I-c (implicit information extractable by a
  counterfactual-trained head) therefore remains open as *information*;
  §2.6 tests whether it is usable as a *controller*. Learnability
  (Level II), M3, and TF EOS content-coupling (§6) are untouched by M1.

### 2.6 Variant-(a) two-channel frozen head (p̂ progress, m̂ on-track)

- **Form**: ridge p̂ + logistic/MLP m̂ on frozen taps, counterfactual
  training cells, held-out speakers (`INDUCTION_PREREG` variant (a)
  gates: pause drift, warp MAE/slope, TEXT_SUFFIX advance ≤ 0.08,
  TEXT_MISMATCH m̂ AUC ≥ 0.90 and max p̂ ≤ 0.20, TRUNC false-complete
  ≤ 5%).
- **Measured (TF regime)**: m̂ terminal AUC 0.955–0.987 (TEXT_MISMATCH),
  0.947–0.981 (TARGET_MISMATCH) — passes on **full** mismatch; weak on
  suffix swaps (0.71–0.72 terminal, 0.58–0.66 frame). p̂ gates **fail**:
  TEXT_SUFFIX post-divergence advance 0.22–0.26 (gate ≤ 0.08);
  TEXT_MISMATCH max p̂ median ~1.08 (gate ≤ 0.20). Verdict at the time:
  PARTIAL, no serving use (preregistered BLOCK conditions).
- **Measured (free-run, S72-03)**: TF-trained heads transfer to correct
  generations (terminal p̂ 0.88–0.90), but deranged-prefix mismatch is a
  measured null (AUC 0.499/0.503 TF-transfer; free-trained arms
  0.41–0.52 incl. Z): generations conditioned on a wrong plan are
  **faithful to that plan** — there is no internal mismatch to detect,
  by design. On natural premature-proxy stops (FREECAP/pt, n=18 vs 80):
  terminal p̂ AUC 0.72, medians 0.841 vs 0.885 (no jump-to-1 at EOS, no
  fall to realized fraction); m̂ null (0.38–0.42). (Those labels are now
  known content-complete — §5 — so even the 0.72 is a duration-proxy
  discrimination, not a truncation detector.)
- **Excluded**: frozen p̂ progress channel as cursor (acoustics-bound:
  with acoustics fixed it does not register plan divergence);
  deranged-plan cells as specificity failures (expected ≈ 0.50 —
  recorded design correction); m̂/p̂ as serving certificates.
- **Not excluded**: m̂-style divergence *diagnostics* on full mismatch
  (offline forensics only); adapted versions under Level II; audio-side
  divergence against the model's *own* plan in free-run (the natural-
  defect cells — but their labels must now be content-based, §7).

### 2.7 D4 — candidate-head ablation (causal leg)

- **Form**: terminal-prefix attention ablation of candidate heads
  (sets L0H5/L1H9/L21H13/L0H6/L11H13; controls L5H0/L6H3/L6H4, fork
  identity) under TF BASE/RATE_SLOW/TRUNC_ONLY (`D4_RECEIPT.md`).
- **Measured**: stop deltas replicate (+1 slow, +73 trunc medians);
  ablation median firing shift **0** in all cells; candidate masking
  perturbs trajectories (8–15/100 items move, bidirectionally) while
  controls are exact (100/100) — heads are functionally coupled but give
  **no directional EOS control** for the tested heads. Head-averaged
  prefix attention does not encode the manipulation state (cell means
  within ~0.03) despite +73-frame stop deltas; per-head patterns track
  content-aligned completion descriptively (correlational only).
- **Excluded**: single-/few-head terminal-attention steering of EOS
  timing via the tested heads, under TF.
- **Not excluded**: distributed attention-mass *features* as probe
  inputs (the 384-head scan found broadly distributed signal; scan
  reliability Spearman 0.970) — but §2.1/§2.5 already bound what frozen
  readouts of any feature set achieved. Causal control via patching
  other sites (Track C anchored prefill) is a separate claim with its
  own evidence; it does not resurrect D4 steering.

### 2.8 Soft-DP / M3 emission verification and the domain-shift bound

- **Form**: soft monotonic DP (alignment likelihood) over frame emission
  posteriors (M3 feasibility/step-2; `M3_GAP_SOFTDP_NOTE.md` via
  `EOS_TAXONOMY.md` §1.9), plus RT-trained latent probes carried to
  generated latents (domain-shift decisive control,
  `reviews/20261226_night/DOMSHIFT_VERDICT.md`).
- **Measured**: word/phone soft-DP discriminates wrong/reversed targets
  (AUC 0.79–0.80) but is **at chance for terminal truncation (0.522;
  per-token 0.43, tail 0.62)**. RT→GEN latent transfer collapses below
  chance (AUC 0.357–0.675 vs same-domain 0.877–0.942; broad-class table:
  RT→RT 0.868, RT→GENflow 0.446 with inversions, RT→GENmimi 0.511,
  GENflow→GENflow 0.828; diagonal renorm does not recover). Domain
  classifier RT-vs-GENflow frame 0.736 / utterance 0.827. Reading
  (conditional, §9): H1 acoustic-realisation supported, H2
  normalisation rejected as primary — for Mimi-latent broad-class
  probes at ±1-frame windows.
- **Excluded**: alignment-likelihood functionals as completeness
  verifiers (any regime); RT-trained latent verifiers on generated
  audio. A DP tracker that *advances on evidence* (the prototype in
  `proto/`) is a different functional from DP *likelihood* — but it
  inherits the emission-quality burden below and must re-earn it in
  the GEN domain.
- **Not excluded / caveats**: (i) GEN-domain discriminative training
  under its own preregistration (GEN-trained heads recover 0.84–0.91
  same-domain); (ii) the GENmimi paradox (GENmimi→GENflow 0.618 >
  GENmimi→GENmimi 0.527) flags a possible frame-lag capture defect —
  the H1 reading is CONDITIONAL on the E2 Stage-0 lag sweep (−5..+5)
  and span-pooling check, still owed; (iii) SSL-frontend-space
  verification (wav2vec2-xlsr-53 h8, Tamil joint-calibrated readouts on
  generated waveforms) is a different space with positive evidence —
  it verifies *realised content from audio*, never the generator's
  internal plan, and must not be conflated with FlowLM taps
  (`EOS_DOMAINSHIFT_NOTES.md` correction, Neon Q4).

### 2.9 Cross-project: Pocket Duplex external/boundary evidence (read-only)

Flagged cross-project: verified on Duplex artifacts, **not** on UPB by
import; UPB adoption requires re-verification (standing rule).

- W236–W242: external target-blind verifiers verify wrong content
  strongly (AUROC 0.97) but **cannot detect missing final units
  zero-shot** (TRUNC1 ≈ chance in lat32/emits/broad/self-gen regimes);
  supervised coverage features recover TRUNC2 (0.936), not TRUNC1
  (0.738) or SWAP (0.800). Duplex-side conclusion, consistent with
  NeuTTS deepening (END is content-blind symbolically): completion
  knowledge must be internal/supervised, not an external zero-shot
  scorer; emergency interrupt must never be gated by it.
- W300/W305–W310 corrections: raw-z boundary advantage (+0.067 LOUO,
  W314–W326 series; text-held-out 0.842, event P0.43/R0.52 advisory
  only) retracted in its strong form under matched controls (z ≈
  energy ≈ −time; remaining-content MAE clock 3.00 vs z 4.32).
- W378/W381/W396 closure: adding generative z to a causal
  prompt-aware clock gives **zero gain** (clock MAE 0.044 vs lat+z
  0.102; event crossing times favor the clock 10.9f vs 12.0f).
  Internal-state progress regression over a prompt-aware clock is
  closed on that regime — the Duplex analogue of UPB rows 1/5, reached
  independently.
- W319–W321 rate census: at 12.5 Hz, BPE feasible; bytes/phonemes
  ~40% infeasible (IT) — supervision-target granularity is
  rate-constrained (used in candidate C's unit choice).

## 3. H1 trim — three claims that must not be merged (rows 10–12)

H1 (SUPERVISED_TRACK §64 lineage): inconsistent target-end labelling
across pools (trailing silence inside training targets) contaminates
the completion signal. Phase-0 audit (STIT n=300+300): replay trail
p90 ≈ 1.0 s (17% > 0.6 s) vs AR donor p90 0.15 s (0%); AR lead median
0.66 s. The census asymmetry is measured fact; three different claims
were built on it with three different fates.

- **(i) Prevention trimming at pool build — SUPPORTED-FORM.**
  SEQTRIM on the corrected recipe (§37-family): PV caps valid-only **0**
  vs 5 untrimmed at step 2 (three seeds 0/2/0), DE retention intact,
  ç recall 226/226; caps are Type-A silent-tail (53/53 valid-language
  triage); TRIM25P mostly holds caps at step 3 (full pool 3/4, 25%
  pool 3/2/2, joint 3-seed gate PASS). Scope: generation-side caps
  *prevented* in the DE→ES→PT chain by removing silent tails from
  training rows. It says nothing about PV late-stop (inherited
  verbatim 0.42–0.47 in every D3 checkpoint from step 1000), PT
  premature-proxy, or any checkpoint already trained.
- **(ii) H1-as-training-fix (§67 sb-trimmed replay) — INCONCLUSIVE.**
  Form: speech-bounds-trimmed replay (pad 0.24 s, min-saving 0.10 s,
  fade 25 ms) + verbatim donor R1 (amendment: donor trim is 0.2% of
  seconds; its terminal-phone gate subset was 67% abstained on
  emphatics — blind exactly on AR/q|k and PT-nasal classes), parent
  PAR23, seed 23, 1000 steps vs existing D3a@1000 control. Locked rule:
  PV late Δ ≤ −0.05 CI<0 **and** PT premature Δ ≤ +0.03 → promote;
  tradeoff branch; both |Δ| ≤ 0.03 → abandon; else INCONCLUSIVE.
  Measured (`H1_EOS_READOUT_RECEIPT.md`): PV late 0.459 → 0.459,
  Δ 0.000 CI95 [−0.059, +0.059], silent-tail median worse (0.35→0.52 s);
  PT early 0.258 → 0.323, Δ +0.065 CI95 [0.000, +0.161]. **No branch
  fires → INCONCLUSIVE** by the locked rule; no continuation. Retention
  duals and q-guard were not computed (nothing positive to protect).
  Small judged n (PV 85 / PT 31) and single seed by design.
- **(iii) "Untrimmed tails cause caps" — FALSIFIED for SEQSTEP4AR-S23.**
  EOS Stage-0/1 diagnose: PATHOLOGY proven (PV late 44–53%, PT early
  38–43%, AR good 82.8%); "Caps mechanism = head drift; trimming
  falsified as cause." (i) and (iii) coexist without contradiction:
  trimming can prevent caps in one recipe while tails are not the
  cause of caps in a differently-trained checkpoint. Prevention ≠
  causation, and neither transfers across checkpoints.
- **Retained regardless**: target-end-truth as labelling hygiene for
  future pool builds and for all EOS *labels* (Phase-0 evidence), with
  the trim-build gates (removed-tail energy, terminal-phone deletion
  ≤1.5%, prompt untouched) — adopted as data contract, not as an EOS
  cure claim (`EOS_TAXONOMY.md` §4.4: "EOS-fix claim unproven, §67
  readout INCONCLUSIVE as an EOS screen"). Historical TRIM-S23 readings
  confounded donor-only trimming (ledger SEQ46-03) — never cite them.

## 4. H8-lite — gated off, never run (row 13)

- **Definition** (§64): "training-time auxiliary remaining-frames
  supervision from z, prediction head discarded at inference" — the
  narrowest Level-II form: teach the backbone to represent remaining
  frames, throw the readout away, keep only the EOS head's benefit.
  (Neon ranking at E6 time: H4 > H2 > H5 > H1(untested) > H6(falsified
  as root) > H3; "H8 aux progress supervision is the leading
  intervention **only if TF also fails**.")
- **Branch history**: §64 locked "TF still premature/late → H4
  confirmed → H8-lite screen". TF v1 then showed firing at *audio* end
  (confounded, gt_len/Tend median 1.15); §64b's trim bands were
  superseded by Neon (naive trim non-discriminating by causality);
  §64c's paired differential measured **branch A1** (fires after
  Tend-trim, not after 0.5·Tend-trim: pv 51%/48% vs 1%, discordant
  38v0/36v0; pt 32%/36% vs 7%) → locked consequence "**do NOT run
  H8-lite**; investigate H1 and free-run/TF calibration." §66 was then
  preregistered as the anti-leakage probe whose falsification of
  closed-loop tracking would reopen H8-lite (as redesigned, §64d).
  §66, §71, §71b all concluded closed-loop/content tracking **not**
  falsified (DELETE_ABS incoherent; FREEZE50 exact; RATE_SLOW exact;
  TRUNC_ONLY suppression) → trigger never met.
- **Verdict**: **NOT-TESTED**. H8-lite is neither falsified nor
  supported; it was correctly gated off under premises that have since
  changed (G1/G2b close the frozen route; the oracle removes the
  premature-truncation premise; remaining targets are late/cap/babble).
  Any revived H8 must be the redesigned form (head in the loop,
  free-run evaluation, content-leg gates) under a new preregistration —
  candidates A/D in the companion document — and must not cite H8-lite
  as prior evidence either way. §64d (redesign) was owed and never
  written; this audit's companion document discharges that design debt
  without claiming its results.

## 5. Threshold, bias, counter delays, and the calibration family (rows 14–17)

### 5.1 Diagnostic threshold shifts are real — and symptomatic only

Lead A (measured, `E1_DB_SCAN_20261216.md`): shifting the EOS threshold
by −1/−2 logit units (bias-equivalent, zero weight change) rescues
PV500 clean-ending caps monotonically at both seeds (4→2→1, 6→3→1) at
zero measured PER cost, French guard clean. Cap items *stretch* in time
(median 125 vs 84 frames on identical items) with indistinguishable
normalized cursor position — stretch, not cursor stall. Transplant
(`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`): head and encoder
grafts inert both directions (polarity follows the base; lift seam ≈ 0);
backbone grafts transfer polarity cleanly (BB1 rescue 10→1 caps, BB2
transfer 2→12 caps, PER clean both ways) — **locus = transformer
backbone**, despite head weights barely moving (rel-delta 0.009 @4k):
conditioning-z drift moves effective logits. Continuous paired margins:
child conditional EOS logit shifted down even on identical GT acoustics
(mean −0.26, 36/50 lower; −0.75 on parent trajectories), child acoustics
not off-manifold for the parent (flow 0.1465 vs 0.1592). Cross-trajectory
discrete labels saturated (parent broken on own trajectories 46/50) —
the TF criterion is uncalibrated on generated trajectories, an early
warning of §2.3.

### 5.2 Global bias cure — falsified; training-anchor cure — seed-fragile

- **Bias cure**: §60/§61 CPU (`reviews/20261220_eos_cpu`): no head-bias
  shift in [−4,+4] cures PV late; late-stop is item-persistent and
  duration-structured (late = fast speech, early = slow speech; §2.4's
  compression law). A global operating-point shift cannot fix an
  item-dependent rate error. **FALSIFIED-FORM** as a cure; threshold
  replay survives only as a screening statistic (`EOS_TAXONOMY.md` §2.4
  retires it as a serving selector: replay cannot select a serving rule
  because the post-stop trajectory would differ).
- **§28 parent-anchored EOS-logit matching (λ=0.03)**: seed-11 rescue
  real in its arm (PV500 caps 1 vs B3 10, p=0.0156, dose-responsive
  λ 0.0012→10 caps, 0.01→4, 0.03→1; TF GT drift −67% MSE) — then
  **seed-23 replication FAILED (13 vs 1, p=0.000977)**. Falsified as an
  operating-point claim; retained only as evidence that trajectory-level
  retention *can* move caps in one seed (hence the both-seeds rule,
  `EOS_TAXONOMY.md` §3.1 rule 5, applying to every candidate in the
  companion document).

### 5.3 Threshold/counter *delay* to recover missing content — no headroom

The suppression oracle (`EOS_ORACLE_NOTE.md`; `oracle_v1.json`,
`oracle_ar_v1.json`; forced alignment of natural vs EOS-silenced wavs to
target IPA, coverage = last target phone reached):

| panel | premature-band n | natural coverage | silenced gain >5% |
|---|---|---|---|
| PT100 / D3A3000 | 18 (ratios 0.44–0.80) | median 1.0 (min 1.0) | **0/18** |
| AR100 / D3b-line | 30 (ratios 0.53–0.80) | median 1.0 | **0/30** |
| PT / AR complete controls | 80 / 70 | 1.0 | 0/80, 0/70 |

EOS logits at natural stop are confident (AR premature median +3.83 vs
complete +3.38; PT +2.52 vs +2.08), pre-stop maxima suppressive (medians
−5.9/−6.9), no early crossing spikes. Gallery phenomenology agrees:
premature-proxy finals are the *strongest* crossings (median +3.16 vs
+1.93 in-band). Silenced continuations run to the 375-frame cap with
zero ordered phone recovery.

- **Excluded (family-level, premature side)**: any serving rule that
  delays/suppresses/counters-down the stop in order to recover missing
  content — threshold raise, k-frame confirmation counters, min-duration
  floors — on these panels. The stops it would delay are
  content-complete and confident; delay manufactures silent tail or
  babble (the §2.1-trap-1 pattern: silenced continuations to cap, zero
  recovery). A confirmation counter as a *late-side* anti-flicker device
  was not separately swept in this record (INFERENCE from the confident-
  crossing facts, not a tested form — §9); its expected effect is longer
  trailing tails, and any proposal must beat that prior explicitly.
- **Coverage caveats** (binding, `EOS_TAXONOMY.md` §1.9): coverage 1.0
  means the final phone was *visited* under a constrained alignment —
  a 1-frame spurious visit counts; the minimum-duration audit over
  receipted `end_frame_by_phone` spans is still owed. Coverage cannot
  certify phonetic correctness (substituted realizations can reach the
  final index while PER is high), and PT coverage rests on the pinned
  recognizer, whose PT completeness head failed its lock (VAL PER 0.367;
  final reduced phones uncertifiable, DROP_LAST1 false-complete 0.827).
  The oracle falsifies *truncation*, not *error*.

### 5.4 D1 head refit — universal form falsified, narrow tool survives

Refit of ONLY the linear EOS head on the checkpoint's own free-running
states (tool `experiments/prosody/eos_repair.py`, diagnose→label→fit→
validate→export; APPROVE-FOR-EXPERIMENTAL-USE after independent review):
eliminates PV caps on B3@500 (10→0) and PTACQ in-regime (12→0;
unseen-language FR breaks +0.13), T3C2 (5→0) — but **harms healthy
DEACQ (+0.04 PER)**, and validate-FAILs on SEQDIST-S11 (proven premature
harm pv11/de11, no export) and SEQSTEP4AR-S23 (pooled refit Δgood ≤ 0
every regime). Single-head repair trades regimes. Verdict: universal
head-refit cure **FALSIFIED**; diagnose-first, regime-coverage-gated
repair remains an EXPERIMENTAL tool whose own gates decide per
checkpoint. Note the asymmetry with §2.1: refitting the *existing* head
on free-run states can help where a *new* frozen head cannot lift over
it — because refit replaces the operating point per regime rather than
adding information. It still does not create a progress variable.

## 6. TF content-vs-clock probes: FREEZE / RATE / TRUNC (rows 18–20)

All cells: D3A3000, Tend_GT clock (STIT speech_bounds on GT audio;
§66 Phase-0 found the earlier items.jsonl bounds were on generated
dumps — pt median −0.96 s misalignment — so §66+ anchor to Tend_GT),
EOS silenced during injection, exact logits via `out_eos` hook,
threshold −1, paired denominators (speech_found, Tend_GT ≥ 35,
unclipped, applied). Pre-insert identity exact[0..ins] vs BASE: 0
divergent items in every insertion/deletion cell. Machinery:
`experiments/r9/next/tf_freecap.py` (`stretch_plan`/`stretch_stream`/
`stretch_endpoint`; kinds freeze/silence/freeze-trunc/delete/
delete-abs/trunc/rate-slow/rate-fast).

**TF v1 (§64)**: under GT latents the head fires at reference *audio*
end (stop − gt_len median 0, crossings 34/34), not at labelled content
end (D3A3000 good 5/early 7/late 22; PAR23 4/7/23 — arm profiles
identical, so TF does not explain the PAR→D3A free-run difference).
TF logit at Tend−1 for late items −13.1 vs free-run good −8.9: the
logit is spike-like, not a ramp.

**TF v3 paired differential (§64c, supersedes §64b bands)**: Tend-trim
vs 0.5·Tend negative control, both +25 silence frames. Firing pv
51%/48% (D3A/PAR) vs 1% control (discordant 38v0/36v0); pt 32%/36% vs
7% (9v2/10v2); paired Δlogit CIs exclude 0 at k=3/6/12 in all four
pairings. Branch **A1** (completion-contingent). `_eos_loss` audit: no
long-row label drop (collate terminal EOS slot) — the label path is not
the defect.

| cell (§66 Q2 final) | pv (primary) | pt (secondary) | reading |
|---|---|---|---|
| FREEZE_FULL K=25 | d_orig +25.0, d_manip 0, window 147/159 | d_orig +25.0, d_manip 0, 99/100 | Inserted time tracked exactly (timer *or* progress-with-pause) |
| SIL_FULL K=25 | +25 / 0, 138/159 | +25 / 0, 98/100 | Same; no silence-cue separation (during-insert fires rare/disjoint) |
| FREEZE_TRUNC K=25 | d_orig 0, Δk3 −1.96 | d_orig +1.5, Δk3 −1.95 | Fires at original clock **but logit-depressed**: missing content registered → pure TIMER rejected |
| DELETE D∝Tend | d_manip +2.0 (progress-like) | d_manip +58.5, Δk3 −10.70 | Panel-divergent; D scales with Tend (pv ~13 < fed 25 < pt ~36) — weakest cell |

| cell (§71/§71b) | pv | pt | reading |
|---|---|---|---|
| FREEZE50 | d_orig +50, d_manip 0, 150/159 | +50 / 0, 100/100 | Insertion tracking exact at K=50 too |
| DELETE_ABS D=25 fixed | d_manip +33.5, Δk3 −5.54 | d_manip +8.0, Δk3 −6.18 | **No convergence** (25.5f gap): derailment at any D → DELETE family retired |
| FREEZE_TRUNC50 | d_orig +2.0, Δk3 −3.82 (n=28 applied) | +1.0, Δk3 −2.77 | Depression monotone in missing amount (K25 ≈ −2.0 → K50 ≈ −3.8/−2.8) |
| RATE_SLOW 1.25× (§71b) | d_orig +14, d_manip 0, Δk3 +0.16 | d_orig +33.5, d_manip 0, Δk3 −0.34 | Firing at *warped* completion, BASE-like logits, no discontinuity: **pure elapsed timer rejected cleanly** |
| TRUNC_ONLY K=25 (§71b) | d_manip +86, window 17/159, Δk3 −10.85 | d_manip +72, 22/100, Δk3 −9.07 | Missing terminal content suppresses far past manip *and* original end; silence does not substitute |

- **Joint reading (§71b, with corrigendum)**: EOS behaves as a
  content-plan completion detector — (text exhausted) × (acoustic end
  reached) — with total consumed stream length interacting with missing
  content (FREEZE_TRUNC fires at manip end with moderate depression;
  TRUNC_ONLY, same missing content at shorter total length, suppresses
  ~5× more). The §71b corrigendum withdraws the overclaim "no elapsed-
  time component": precise form is *pure timer rejected, pure
  progress×silence rejected, length×content interaction remains*.
- **What TF does NOT show**: (i) free-run reliability — TF/free
  calibration (pt n=98): TF offset median 0 vs free-run −13.9 frames,
  paired diff +17, **r=0.16**; teacher forcing supplies correct content
  and the head fires on completion, free-run divergence is upstream.
  (ii) The internal variable read (remaining fraction vs terminal mass
  vs plan state) — item-level manipulations cannot separate them; that
  needs representation-level intervention or adaptation experiments.
  (iii) Anything about DELETE (retired). (iv) RATE_FAST EOS firing was
  not read out as an EOS cell in this record (it exists as a progress-
  probe capture cell, clock-collinear — §9).
- **Part A free-run decomposition**: trigger evaluation **INVALID**
  (S69-04 state-encoding bug made "complete" unsatisfiable; 0/23
  on-time stops classified complete). Descriptive only: pt fr_offset
  median −13.9f; pv tail_lag median 0.0 s. The ≥50% architectural
  trigger (pt early = missing terminal phones / pv late = >0.6 s silent
  tail after complete realisation) must be re-evaluated with the fixed
  measurer before any architecture urgency claim (§8).

## 7. Instrument retirements (rows 21–23) and standing traps

- **Duration-ratio bands** (premature <0.8 / late >1.25 on whole-file
  ratio, evaluator gross bands): demoted to screening statistics
  forever. The oracle proved the premature band is coverage-complete;
  the evaluator `short_rate=0` hid 27% proxy mass under a clean summary
  (canonical failure). Battery v2 (`EOS_TAXONOMY.md` §2) replaces them
  with the content leg (alignment coverage + suppression gain), STIT
  silent-tail/speech-bounds measures, cap anatomy, and transcript
  deletion patterns — with Wilson intervals, abstentions, and
  worst-case bounds.
- **`p_complete` / STIT conjunctive legs**: ES battery v4 LOCK_FAILED
  all length bins (internal omissions FC 0.90–0.98; DROP_LAST1 blind;
  DROP_LAST ≥160 ms recall 0.24–0.50). Supporting legs stand measured:
  tail_margin AUC 0.989/0.982, extra_tail 0.926/0.918; internal_del
  0.550/0.582 (near chance at 2–3-phone spans, at/below the recogniser
  floor PER 0.122) — never gating. PT native completeness head failed
  its lock (VAL PER 0.367 vs ≤0.25–0.30; DROP_LAST1 FC 0.827).
- **E4 duration-weighted replay**: NEGATIVE for its tested form on a
  proxy endpoint (0.238 vs 0.280, two judged items). Weak evidence;
  the endpoint demotion (§7 above) retires the question rather than
  the answer mattering.
- **Standing traps for any successor** (`EOS_TAXONOMY.md` §4.3):
  (1) delays-EOS-but-adds-babble; (2) caps-down-by-omissions-up;
  (3) clock masquerade (must beat elapsed-matched/prompt-aware clocks —
  Duplex W396's 0.044 MAE clock is the bar); (4) single-seed/single-
  panel rescue. Plus: deranged-plan cells are expected-null controls,
  never specificity failures; RT-trained evaluators are prohibited by
  the measured domain-shift collapse.

## 8. Established vs open (the boundary every successor must respect)

**Established (cite freely, with scopes above):**
- TF EOS = content-plan × acoustic-end detector; pure timer and pure
  progress×silence both rejected; length×content interaction remains.
- Free-run premature-proxy stops are content-complete with confident
  crossings (PT+AR oracles). No delay headroom. Duration bands are
  screening only.
- Frozen free-run readouts do not lift over the EOS tap (G1); TF-trained
  readouts do not transfer to free-run (G2b); explicit zero-shot cursor
  absent on frozen D3A3000 (M1 I-a); linear-z remaining code absent (E6).
- Divergence information exists in frozen terminal states (M1 Rank-0,
  m̂ full-mismatch) — information ≠ controller. Faithful wrong-plan
  generation has no internal mismatch by construction (S72-03).
- TF/free calibration r=0.16 (pt): free-run stops are trajectory
  phenomena. Stop-time compression law across panels.
- Caps locus (PV500 class) = backbone, not head weights (transplants);
  TRIM prevention works in-chain (SEQTRIM) without being the cause
  everywhere (SEQSTEP4AR). EMA reduces caps (23→3 matched panel) as a
  weights effect.
- Alignment-likelihood ≠ completeness (soft-DP chance on truncation);
  RT→GEN latent transfer collapses; `p_complete` blind internally.

**Open (no evidence either way — do not cite closures here):**
- Level-II induction in all forms (aux supervision with backbone
  adaptation, factorised heads trained in, recurrent state, alignment
  supervision, native event tokens): never run. G1/G2b/M1/E6 bound the
  frozen starting point only.
- Redesigned H8 (§64d): owed design, now drafted as candidates A/D in
  the companion document. H8-lite: NOT-TESTED.
- Part A free-run decomposition with the fixed measurer (the −13.9f PT
  offset is undiagnosed; architectural trigger unevaluated).
- Internal-omission rate (no locked instrument exists); strict
  minimum-duration coverage audit; G2a PT→AR frozen transfer.
- Whether late/cap/babble share the compression mechanism; the internal
  variable TF reads; closed-loop vs open-loop timer *in free-run*
  (TF resolved against pure timer; free-run loop not decomposed).
- Joint-supervision Stage-1 as previously framed was DROPPED by Neon
  Q4 (archwindow §13.35: inverted gate, TF collinearity, words[] gaps,
  zero truncation headroom on the old premise). Reopening conditions
  there (≥80% verified words[] pool + >10% free-run headroom) were
  written for the truncation premise; the companion document re-derives
  premises for late/cap/babble instead of inheriting them.

## 9. NOT verified in this audit

- Worker receipts not re-read on this Mac: the TF residual screen JSON
  (`staging-step4/residual_pt_v1.json` — numbers via
  `EOS_DOMAINSHIFT_NOTES.md` transcription of `NIGHT_NOTES`); FREECAP27
  arm-level JSON behind S74-05/S74-08 (receipt numbers taken as recorded;
  arm-level values beyond best-arm/margin/active legs not reproduced
  here); `oracle_ar_v1.json` / `oracle_v1.json` row-level values
  (medians via `EOS_TAXONOMY.md` addendum recomputation).
- G2a (PT-fit → AR free-run transfer) outcome: not present in the
  night-2 receipt text read. Status recorded as NOT RUN in this record;
  verify at LAN before citing either way.
- RATE_FAST as an EOS-firing TF cell (vs progress-probe capture cell):
  no EOS readout found in the sources read. The §71b joint reading does
  not depend on it (RATE_SLOW + TRUNC_ONLY carry it), but the cell
  itself is unverified here.
- Confirmation-counter (k-frame sustained-crossing) serving sweeps:
  none found in the record read. §5.3's exclusion of counter delays is
  for content-recovery delays (oracle-backed); late-side anti-flicker
  counters are INFERENCE, labelled as such.
- GENmimi frame-lag hypothesis (E2 Stage-0 sweep −5..+5 + span pooling):
  still owed; §2.8's H1/H2 reading is conditional on it. Whether
  FREECAP AR captures store L12/L20 taps in screen form: worker-side
  census owed (`EOS_DOMAINSHIFT_NOTES.md`).
- Pocket Duplex rows (§2.9): cross-project, read via UPB's transfer
  ledger + `UPB_TRANSFER.md` grep, not re-derived from Duplex primaries
  in this audit (except file presence). Treat as hypotheses until
  verified on UPB artifacts.
- Checkpoint identities: named by lineage as recorded in PLAN/FINDINGS
  (D3A3000, D3b@3000-R1, TRIM25P-S23, PAR23). Exact SHAs, bundle
  revisions, and worker deployment state were not checked (Mac-only,
  no worker contact) — re-verify symmetric deployment by hash before
  any run (AGENTS.md rule 10/11).
- No code was run for this map except reading sources. The prototype in
  `proto/` is synthetic-only evidence for logic, not for any row above.
