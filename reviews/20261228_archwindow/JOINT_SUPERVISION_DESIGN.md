# Joint phonetic + temporal supervision — design study (2026-12-28, Mac-only)

Status: **design only.** No training, generation, SSH, or worker access.
`experiments/r9/next/residual_head_screen.py` is read, not modified or
duplicated. This note proposes how auxiliary temporal supervision could
attach to the existing Track S trainer; it ratifies no gate and authorizes
no GPU spend. Cumulative budget context at last record: 224.022/380 GPU-h
used, 155.97 remaining (`PLAN.md` §13.31); a joint-supervision arm is
Track S primary-line work and needs its own pre-registration, independent
review (`docs/REVIEW_POLICY.md`), and owner GO before any LAN run.

Sources read in full for this design:
`experiments/r9/next/residual_head_screen.py` (header + gates),
`reviews/20261227_macwindow/RESIDUAL_HEAD_NOTES.md`,
`reviews/20261227_macwindow/NEON_RECONCILIATION.md` §Q3,
`reviews/20261226_macwindow/EOS_TAXONOMY.md`,
`upbn/objective3.py`, `upbn/grad_conflict.py`, `upbn/acquire3.py`,
`reviews/20261224_mac2/INDUCTION_PREREG.md` + `neon_ind/ANSWER_RAW.txt` +
`fps_accounting.py`, `reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md`
+ `DATASET_CONTRACT_DESIGN.md`, `reviews/20261224_mac2/timing_artifacts/REPORT.md`,
`PLAN.md` §13.27–13.30. Pocket Duplex results below are cited from UPB's own
audit (`reviews/20261224_mac2/duplex/REPORT.md`, summarized in the Neon IND
answer); the duplex repository itself was not re-read this window.

## 0. Binding separation: training signal vs serving controller

Two different claims must never share a gate:

1. **Supervision as a training signal (this design).** Auxiliary heads
   exist to shape the shared backbone during acquisition. The strongest
   deployable form drops the heads at export, so inference is unchanged
   (INDUCTION_PREREG variant (a) Arm 1; Neon IND §3). A training-signal
   claim is decided by matched free-running LAN measurements
   (acquisition, retention, EOS battery v2), never by TF fit.
2. **Head as a serving controller (residual screen's path).** Whether a
   remaining-content readout on frozen free-running states may gate,
   suppress, or force stopping is decided *only* by the residual screen's
   pre-registered gates G1/G2a/G2b (`EOS_TAXONOMY.md` §4.1 as amended §4.3;
   `residual_head_screen.py`: G1 matched AUC ≥ 0.80, lo95 ≥ 0.75, and
   ≥ best baseline + 0.15 including the Z ceiling; G2a/G2b transfer ≥ 0.75)
   plus, for any controller use, the battery-v2 content leg. A positive
   joint-training result does **not** promote a head to controller, and a
   residual-screen pass does **not** by itself justify joint training.
   This design must not bypass g1/g2: Stage 0 below reuses them verbatim.

Current objective (unchanged by this design): `native_loss3`
(`upbn/objective3.py`) returns `total = flow + eos_weight * eos` with the
fixed log-variance (`REFERENCE_LOGVAR = 0.0`), optional anchor terms on
replay rows (z / EOS / velocity / velocity-null), and separate passes for
the twin contrast hinge (`contrast_terms3`) and retention terms. The
trainer (`upbn/acquire3.py`) calls `native_loss3` once per main batch
(line 835), then optionally the contrast and retain passes, then
`loss.backward()`. Any aux term attaches the same way the anchor terms
already do: inside `native_loss3`, masked to selected rows, weighted,
reported separately in the metrics dict, off by default and
bit-identical when off. No new trainer loop is needed.

## 1. Multi-task design

### 1.1 Primary task — unchanged

Flow-matching (+ native EOS BCE at `eos_weight=0.1`, twin hinge and
anchors exactly as configured for the matched control) is the primary
task. `docs/SUPERVISED_TRACK.md` discipline (`AGENTS.md` Track S) applies:
no loss, module, or adapter is added to the supervised line unless a
matched comparison against the plain baseline shows it is needed. The
auxiliary terms below are therefore *candidates under test*, each behind
its own flag, default off.

### 1.2 Auxiliary heads and taps

Heads are small causal readouts (linear/ridge-equivalent or 1-hidden-layer
MLP, mirroring the residual screen's fixed recipes so Stage 0 and Stage 1
heads are comparable). Candidate taps, in the residual screen's vocabulary
(`TAP_KEYS` / `PLAN_TAPS` in `residual_head_screen.py`):

| Tap | What it is | Trainer availability | Role in this design |
|---|---|---|---|
| `EOS` (`z_pre_eos`) | Exact EOS-head input, final backbone output `z` | Available now: `_backbone_z` output in `native_loss3` | Primary aux tap (cheapest; same tensor the EOS loss reads) |
| `L12`, `L20` | Intermediate transformer-layer outputs (capture taps) | **Not exposed by the trainer today** — `native_loss3` computes only the final `z` via `_backbone_z`; capturing L12/L20 needs a forward-hook change + review | Secondary taps; enter only if Stage 0 localizes signal there (residual screen already compares them) |
| `Z` | Generated/teacher codec latents | Input side (`normalized`), not a backbone state | **Ceiling/baseline only** (acoustic realization), never a plan head |

Attach point: a single aux module per tap, reading the tapped tensor
before `out_eos`/`flow_net` consume it. Detached vs attached is the
gradient-management variable (§2), not an architecture change.

### 1.3 Target definitions (from `words[]`, at 12.5 fps)

Codec frames are 80 ms (`fps_accounting.py`: `FPS = 12.5`). `words[]`
spans are seconds from 20 ms aligner frames. Conversion to frame labels
is a consumer operation (`frame = round(t * 12.5)`), per the timing
contract.

**Recommended target (adopted from INDUCTION_PREREG): syllable-nucleus-
weighted word-interval progress.** Anchor on real `words[k] = [start_k,
end_k]`; weight word *k* by `max(1, nuclei(k))` (deterministic IPA vowel
count, STIT `vowel_indices`); interpolate linearly inside the span;
hold **flat** in inter-word gaps (real pauses are preserved, not
smoothed over). Auxiliary discrete targets derived from the same spans:

- `remaining_words(t) ∈ {0,1,2,3+}` and its binarization 0-left vs ≥2-left
  (the residual screen's primary contrast form, at word granularity);
- boundary events `START`/`END` at span edges and `GAP` on inter-word
  gaps ≥200 ms (15.6% of gaps in the local subset; §1.4);
- `complete(t) = 1{remaining == 0}`.

**Never interpolate phone timings inside a word.** There is no
phone-level ground truth in the pools; uniform in-word allocation is
tagged `derived:uniform-in-word`, weak-loss only, never a gate
(`DATASET_CONTRACT_DESIGN.md` rule 3). Phone-fractional targets are not
identifiable at 80 ms (§1.4) and are excluded from this design.

### 1.4 Quantization accounting (measured, local subset)

From `fps_accounting.py` rerun on the 9,925-row local pilot subset
(AF/HI; *not* anchor pools — see §4), as reconciled in `PLAN.md` §13.28
and Neon IND §4:

- Boundary quantization to the 80 ms grid: **median 20 ms, p90 40 ms**
  (the physical grid limit).
- Phoneme-CTC infeasible (`len(phones) + repeat_blanks > duration × 12.5`):
  **6.22% overall (617/9925)**, worst language 19% in the original
  accounting and **36–39% in `et.cv`/`nl.fleurs` subsets** on rerun.
  Syllable nuclei: `nuclei > frames = 0/9925` (corrected accounting;
  single-token nucleus CTC infeasible 1.39%).
- Inter-word gaps ≥200 ms: **15.6%** of gaps.

Consequences for word targets at 80 ms/frame:

- A typical content word (several syllables, ~250–400 ms) spans ~3–5
  frames; ±40 ms boundary error is ~10–16% of its duration — usable with
  a ±1-frame tolerance band.
- A short function word (~60–140 ms, the class the timing-audit
  corrigendum flags: 3–7 aligner frames at 20 ms, boundary jitter
  1–3 frames = 30–100% of word duration) spans **1–2 codec frames**;
  ±40 ms quantization is 30–100% of the word. Words <80 ms have no
  guaranteed frame (**unrepresentable** as intervals); words <160 ms
  have <2 frames. These are down-weighted (INDUCTION_PREREG: "down-weight
  words <80 ms") or excluded from boundary-event supervision, but the
  *rows* are kept (§4.3).
- Exact word-duration distribution at 80 ms frames for the anchor pools
  is **not** in the records read (only the pilot-subset feasibility
  numbers above); deriving it is a Stage-0 LAN measurement (§4.4).

Loss form for progress: Huber with a ±1-frame (80 ms) boundary ignore
zone; boundary events: BCE with the same ignore zone. Rate-warp and
pause augmentation targets (INDUCTION_PREREG variant (a)) apply during
training so the clock shortcut is not the low-loss solution: uniform and
piecewise warps with warped targets, `PAUSE_INSERT` (+0.4–2.0 s natural
room-tone, never digital zeros — Duplex W179 energy floor) with flat
targets, and zero-splice text-side negatives (`TEXT_SUFFIX_SWAP`,
`TEXT_MISMATCH`, `TEXT_EXTEND`) for the on-track channel.

### 1.5 Two label sources — never conflated

| | Internal-plan supervision | Acoustic-realization supervision |
|---|---|---|
| Question | "How much of the *target text* should have been spoken by frame *t*?" | "What was *actually pronounced* by frame *t*?" |
| Label source (training) | `words[]` spans of the **reference recording** aligned to the target IPA (teacher-forced history = reference latents) | Recognizer alignment of audio (`end_frame_by_phone`, §4.1 oracle form) — available for reference audio and for generated audio |
| Tap expectation | Backbone states with text prefix (`L12/L20/EOS` taps) | `Z` latents (target-blind ceiling) |
| Failure it detects | Cursor/plan drift: head advances while text remains | Realization drift: audio pauses, babbles, or omits while plan claims progress |
| Conflation hazard | Training a plan head on realization labels teaches it to read acoustics (the Z-ceiling shortcut the residual screen's G1 margin exists to block) | Training a realization head on plan labels rewards hallucinated progress (variant-(a) faithful-wrong-plan generations score ~0.50 by construction) |

Design rule: every aux term carries a `label_source ∈ {plan_words,
realization_align}` field in its config and telemetry. The two sources
are trained and evaluated in separate arms/tables and never pooled
(INDUCTION_PREREG's H vs Z vs H+Z source comparison is the template:
H-only success = plan information; Z-only success = realization
information; neither is an independent verifier — that role remains
M3's target-blind DP on Mimi latents).

## 2. Gradient-conflict management

### 2.1 Measurement (reusing `grad_conflict.py` semantics)

`upbn/grad_conflict.py` measures, per parameter group (transformer
layer / flow_net / out_eos / encoder), over repeated batch draws:
`cos_dr` (cosine between mean donor and mean replay gradients),
`cos_dd`/`cos_rr` (same-task batch cosines as the noise reference),
`donor_snr`, and a pre-registered decision rule (`decide()`): **CONFLICT**
iff ≥3 layers have `cos_dr < −0.10` with magnitude above twice the
same-task noise; otherwise NO_CONFLICT and projection is idle. Its
standing lesson: independent mini-batch gradients are nearly orthogonal
in large layers, so a cross-task cosine is read against the same-task
noise floor, never alone.

Adaptation for joint supervision (diagnostic script change + review;
the existing `decide()` rule is reused, not reinvented):

- Tasks: **primary** = `flow + eos_weight·eos` (the `native_loss3`
  terms, anchor/twin terms excluded or held at the control's config)
  vs **aux** = each aux term separately. Same batches, same dropout
  draws, same interpolant draws for both gradients (the
  `contrast_terms3` shared-draw discipline).
- Per-group `cos_fa` (flow-vs-aux mean gradient), `cos_ff`/`cos_aa`
  same-task references, over ≥24 draws, at **init** (parent fork) and
  **mid-training** (a saved checkpoint at ~50% of steps). Report per
  layer band (L0–5, L6–11, L12–17, L18–23), encoder, `out_eos`,
  `flow_net`.
- Also report gradient-norm ratio `‖g_aux‖/‖g_flow‖` per group: the
  cap variable in §2.2.

### 2.2 Mitigation ladder (in order; stop at the first that suffices)

1. **Detach taps (readout-only baseline).** Aux heads train on
   `tap.detach()`; backbone gradients are exactly the control's. This
   is the Stage-0/Stage-1 control arm and the null hypothesis for every
   conflict claim. Cost: zero risk, zero representation effect — it
   *cannot* improve acquisition, only measure learnability.
2. **Low-weight aux with a norm cap.** Attached taps with weight λ set
   so `‖λ·g_aux‖ ≤ 5–10% ‖g_flow‖` on shared parameters (INDUCTION_PREREG
   variant (b) cap), enforced by per-step gradient-norm monitoring
   (telemetry already exists: `grad_report`/`ClipStats` in
   `objective3.py`/`acquire3.py`) and, if needed, loss rescaling.
   The 5–10% band is a starting operating point from the induction
   preregistration, not a measured optimum; the LAN screen must record
   the realized ratio distribution.
3. **PCGrad-style projection — only if measured CONFLICT.** If the §2.1
   rule fires (≥3 groups, `cos_fa < −0.10` beyond 2× same-task noise),
   project the aux gradient off the conflicting primary direction on
   shared parameters only. If NO_CONFLICT, projection would be idle —
   exactly the conclusion `grad_conflict.py`'s rule encodes — and must
   not be shipped as decoration.

### 2.3 Falsifier (aux supervision harms primary acquisition)

Matched-compute control: same parent, recipe, seed(s), panel, steps,
and wall-step budget, differing only in the aux flag/weight (Track S
matched-comparison rule). The aux-harms-primary claim is decided by:
paired Δ on donor acquisition (recall **and** twin false alarm, §3)
and replay retention (ΔPER) with CIs excluding 0 in the harmful
direction, at equal steps. A TF-loss-only regression does not decide
it (free-run is the arbiter, EOS_TAXONOMY §3.0); a single-seed result
does not decide it (§28 seed-fragility precedent).

## 3. Expected effects per outcome

"Supervision as training signal" = aux loss shapes the backbone
(attached taps, §2.2 rungs 2–3). "Head as serving controller" = a head
gates stopping at inference — out of scope here except through the
residual screen (§0). Rows below are about the training-signal claim.

| Outcome | Mechanism claim | Prior evidence for / against | LAN decider |
|---|---|---|---|
| Acquisition (donor contrast realization) | Progress supervision regularizes the shared representation toward content tracking, easing donor phonetic learning | **For:** TF EOS already tracks content (rate/truncation, §66/D4 pattern) — a cursor-like computation exists under TF to be regularized. **Against:** M1 I-a falsified on frozen D3A3000 (terminal AUC 0.29–0.52, all taps); no measured acquisition benefit anywhere yet | Matched 500-step arms: donor recall + twin FA (paired, speaker-disjoint), §5 Stage 1 |
| Contrast realization (identity vs modifiers) | Nucleus-weighted targets are coarse (syllabic), so they should not coarsen phonetic identity — granularity separation (INDUCTION_PREREG) | **For:** timing granularity ≠ phonetic granularity by construction. **Against:** unmeasured; aux gradients could still compete for capacity (§2) | Same matched arms: per-contrast recall/FA vs control; flat-or-better required |
| Omissions (internal deletions) | A realized-progress signal penalizes skipping content mid-utterance | **Against (strong):** internal-omission instrument is near chance today (`internal_del_llr` AUC 0.550/0.582; word-span re-screen also near chance, §13.29) — the effect, if any, is currently **unmeasurable** as a gate. **For:** none measured | INCONCLUSIVE until a calibrated deletion measurer exists; report recognizer deletion patterns descriptively only |
| Prosody (rate/pause naturalness) | Pause-flat targets teach "pause ≠ progress," preserving natural pauses; warp-equivariant targets preserve rate variance | **Risk (for harm):** a progress loss is trivially minimized by isochronous tempo — robotic prosody is the named failure (Neon IND §6.1). **For (benefit):** none measured | Speaking-rate variance + pause distribution vs control on free-run panel; blind listening |
| Completeness / EOS | Coupling progress into the backbone (or EOS) reduces late/cap and any true truncation | **Against premise:** on PT+AR premature-band items, content coverage is already 1.0 (oracle 0/18, 0/30 gaining >5% when silenced) — there is **no truncation headroom**; remaining defects are late/silent-tail, cap, babble. **For:** TF head suppresses when content missing (TRUNC_ONLY) and fires at warp completion — coupling could reduce late/cap | Battery-v2 content leg (coverage + suppression gain), caps8 pooled, silent-tail rate; paired vs control |
| Retention (replay languages) | Aux terms on replay rows could anchor temporal behavior; on donor rows they compete for capacity | **For:** anchor machinery exists and is row-masked (§3.1 EOS_TAXONOMY). **Against:** §28 anchor efficacy is seed-fragile (seed-23 replication failed); AR lesson — a language absent from replay gets no protection from any term | RET panel ΔPER per language (both seeds 11/23), replay census pre-checked (§4.4) |

NeuTTS note (ideas only, not adopted): interleaved `START/END/GAP`
event tokens and pre-committed duration (`DUR`) tokens are the NeuTTS-style
alternative. Both were assessed and **deferred** in the UPB record
(Neon prog/IND): interleaving forces KV-cache self-conditioning and
sequence growth on a pretrained backbone (exposure-bias risk), and
pre-committed `DUR` is open-loop (crams/pads acoustics when generation
drifts). The parallel-head design above keeps sequence geometry and
cache untouched. Revisit only if parallel aux supervision fails *and*
free-running evidence implicates symbolic pacing specifically.

Pocket Duplex transfer (from UPB's audit, scoped): generative-state
progress beats a clock **only under rate variation** (W247 LOTO R² 0.786
vs clock 0.251; W295 0.894 vs 0.838), while the clock beats the state
under uniform rate (W214b) — hence the mandatory warp/pause
deconfounding in §1.4. External zero-shot verifiers fail 1-word
truncation (W237/W238/W241 AUROC 0.52–0.55); monotone hazard heads lose
to single-head baselines at panel scale (W181/W184); pause-boundary
probes add nothing beyond the EOS logit (W190). None of these transfer
as positive evidence for joint training; they transfer as *shortcut
warnings*.

## 4. Data readiness

### 4.1 `words[]` coverage — what the records actually say

- **Local pilot subset (measured):** 9,925 rows (`words_mls23.jsonl`,
  AF/HI pilot), structurally clean; feasibility numbers in §1.4. This is
  **not** an anchor pool.
- **Valid split (measured):** `data_N` valid split, 2,866 rows, 2,866/2,866
  with `words` (56,113 word entries); timings identical across label
  variants (relabelling never moved a boundary).
- **PT gold panel (measured, poor):** `words[]` covers only **3/196 rows**
  of the PT gold panel — PT supervision from `words[]` is effectively
  absent until re-aligned.
- **Anchor pools (measured on DGX, 2026-12-24/25):** "words[] anchor
  join 100% identity (7 langs), de/es/pt offset-0 consistent, en offset
  anomaly recorded" (`PLAN.md` §13.29; `STATE.md`: "words[] anchor join
  100% (7 lingue), anomalia offset EN registrata"). Identity join is
  100%; this is a *join* result, not a boundary-accuracy result.
- **Donor panels:** `panel_kab_gem.jsonl` carries `words: None` on all
  412 rows — Kabyle donor rows have no timings in that panel.
- **Exact per-pool training coverage** (fraction of current
  `replay_pvdeespt`/donor rows with a joined `words[]` mate, by language)
  is **not quoted in the records read**; the DGX-side checklist
  (`timing_artifacts/REPORT.md` §6) is the measurement instrument.

### 4.2 EN offset anomaly — status

`PLAN.md` §13.29 records the anomaly (EN offset inconsistent while
de/es/pt are offset-0). `PLAN.md` §13.30 closes it: "**words[] EN
anomaly closed as QA-script clipping bug (offset v3: en 217/327
valid)**." Disposition: the anomaly was in the QA script's clipping,
not in the joined data; under offset v3, 217/327 EN rows validate.
The specific −2.67 s figure in the tasking was **not located** in the
records read this window (PLAN/STATE/reviews text searched) — treat
"−2.67 s" as unverified here and rely on the offset-v3 disposition
(217/327 valid) quoted above. Before any EN supervision use, the LAN
QA rerun (§4.4) must reproduce the v3 count and explain the remaining
110/327 invalid rows by name.

### 4.3 Confidence filtering and partial supervision

- Aligner confidence is recorded when the aligner reports it, else
  absent — never fabricated (`DATASET_CONTRACT_DESIGN.md` rule 6).
  Historical local rows carry **no aligner field** and no per-word
  confidence; confidence filtering is therefore unavailable for the
  pilot subsets and must not be invented post-hoc.
- Filtering that *is* specified: reject rows whose `words[]`
  onset/offset disagrees with `stit.speech_bounds` by >250 ms;
  ~30-item cross-language spot-check; non-monotonic/overlapping spans
  → `timing_invalid` (retained, excluded from supervision, counted).
- **Do not filter by phoneme-CTC infeasibility** (§1.4): the 6.22%
  (up to 36–39% per subset) infeasible rows are the fastest, most
  reduced speech; filtering truncates the rate tail and distorts
  language balance (Neon IND §4). Nucleus-weighted targets need no
  such filter.
- Partial supervision: rows without joined `words[]` contribute flow/EOS
  loss only (aux term masked off), with the masked fraction reported
  per language. A language with <50% aux-covered rows should be
  declared aux-unprotected for that arm (mirrors the replay-census
  fail-closed rule, EOS_TAXONOMY §3.1 rule 1) rather than silently
  pooled.

### 4.4 What must be verified on LAN before training

1. **Re-join determinism — the "11/12" disposition.** The timing-rejoin
   harness began as a 5-case suite (green). An extended 12-case probe
   found **4 fail-open defect classes (5 wrong behaviours)**: duplicate
   sources disagreeing on `words[]` joined silently (→ `ambiguous`);
   matched source with absent `words[]` joined as empty (→
   `no_timings`); missing duration-map row skipped the duration check
   (→ `timing_invalid:duration_unknown`); both rows missing
   `audio_sha256` joined via the `None` key (→ `no_source`). All are
   fixed in `timing_rejoin.py` and pinned by
   `tests/test_timing_rejoin.py` (`DATASET_CONTRACT_DESIGN.md`,
   "Harness verification"). So "11/12" does not survive decomposition:
   there is no single residual 12th case — the extended surface had
   four defect classes, all closed synthetically. What remains
   unverified is the harness on **real pool manifests** (the P0
   companion coverage measurement), plus EN offset-v3 reproduction
   (§4.2).
2. Per-pool `words[]` coverage by language (join counts per status:
   joined / no_source / ambiguous / mismatch / no_timings /
   timing_invalid), for the exact manifests the arm will run.
3. Word-duration distribution at 80 ms frames per pool (frames-per-word
   histogram; % words <1 frame, <2 frames) to set down-weighting.
4. `words[]` vs `speech_bounds` agreement (>250 ms mismatch rate) and
   the ~30-item spot-check, including PT nasals (Omni-vs-bounds
   agreement on real PT is explicitly NOT-verified in the audit).
5. Replay census receipt for the arm (EOS_TAXONOMY §3.1 rule 1):
   per-language replay rows/seconds; any zero-row parent language is
   declared unprotected before training.

## 5. Minimal LAN experiment

### Stage 0 — frozen-backbone head-only learnability screen (first; CPU-cheap)

Reuse `residual_head_screen.py` **unmodified** as the screen instrument
(it already implements elapsed-matched AUC, clock/VAD/Z baselines,
speaker+text-disjoint split, G1/G2a/G2b gates). This design adds no new
screen code. Preconditions from Neon §Q3 before any authoritative G1
claim: `dur_prior`+prompt-rate baseline, nested arm selection or
max-stat correction, truncation-silence counterfactual,
`--n-bootstrap ≥1000`. Run order per `RESIDUAL_HEAD_NOTES.md` §5:
taps census (PT + AR H-tap presence) → G1 on PT free-run captures →
G2a/G2b transfers when panels exist. Cost anchored in EOS_TAXONOMY
§4.1: **0 GPU-h on existing PT captures; ≤1.0 GPU-h total** if AR
capture/transfer generation is needed. INDUCTION_PREREG's frozen
deconfounded head (variant (a), warp/pause/text-side cells) is the
complementary Stage-0b if the residual screen's naturalistic cells are
positive but clock-collinearity remains a live reading (~0.5–1.5 GPU-h).

Decision: Stage 1 fires **only if** Stage 0 is positive at the
pre-registered gates (G1 pass, or deconfounded-(a) pass with free-run
decoupling shown). A Stage-0 negative closes the readout route for
this backbone and Stage 1 does not fire (the signal to induce is then
unproven to be extractable even with training-side help at the tested
taps — a joint arm would be flying blind).

### Stage 1 — small joint-training arm vs matched FM-only control (only if Stage 0 positive)

- **Arms (matched compute):** control = current recipe unchanged;
  treatment = control + one aux term (progress@EOS-tap, plan-labeled,
  nucleus-weighted) at the §2.2 rung-2 cap (5–10% grad norm), attached.
  One variable differs. Detached-tap arm optional as the readout-only
  baseline if budget allows.
- **Scale:** 500-step screen arms (the §28/SEQDIST screening dose),
  seeds 11 and 23 (both-seeds rule, EOS_TAXONOMY §3.1 rule 5).
  Gradient-conflict measurement (§2.1) at init and step ~250 before
  interpreting any outcome.
- **Readouts (pre-registered):** donor acquisition recall + twin FA;
  RET ΔPER per language; battery-v2 content leg at P1 (coverage,
  suppression gain, caps8, silent tail); speaking-rate variance;
  EOS traces. TF losses reported, never decisive.
- **Cost:** a 500-step screen + P1 battery is anchored at ~3.7–5.9 GPU-h
  per acquisition in battery-v2 accounting (PROTOCOL §8 base ≈3.5–5.5
  with cached P0; +0.2–0.4 for the oracle leg). Two arms × two seeds
  plus shared P0 ⇒ **~8–15 GPU-h** for the screen (±50% until actuals
  are recorded). Variant (b) minimal adaptation was costed at 4–8 GPU-h
  and full Track S continuation (c) at 15–25 GPU-h in INDUCTION_PREREG;
  those remain gated fallbacks, not this proposal.
- **Falsifiers:** treatment ≤ control on acquisition (CI includes 0 or
  harmful) ⇒ aux-harms/idle at tested weight — stop, do not escalate
  weight post-hoc. Treatment improves TF fit only ⇒ closed-loop
  absence (the §66 pattern) — no serving claim. Any retention
  regression ⇒ arm fails regardless of target gain.

## 6. Per-proposal summary

| # | Proposal | Stage | Cost (GPU-h) | Deciding gate |
|---|---|---|---|---|
| P1 | Residual screen on existing captures (unmodified script) | 0 | 0–1.0 | G1/G2a/G2b as pre-registered |
| P2 | Deconfounded frozen head (warp/pause/text-side), if P1 positive-but-collinear | 0b | 0.5–1.5 | INDUCTION_PREREG invariance gates |
| P3 | Gradient-conflict diagnostic (FM vs aux, init + mid) | 0/1 bridge | ~0.2 (diagnostic draws) | `decide()` CONFLICT rule (§2.1) |
| P4 | Joint arm: plan-labeled nucleus-progress aux @EOS tap, capped, vs matched control, 500 steps × 2 seeds | 1 | 8–15 | Acquisition + retention + battery-v2 (§5) |
| P5 | Minimal adaptation / Track S continuation | deferred | 4–8 / 15–25 | Only on P4 positive + owner GO |

## 7. NOT verified

- No result on real FREECAP/AR/TF captures for the residual screen
  (Mac-only synthetic only; `RESIDUAL_HEAD_NOTES.md` §6) — Stage 0 has
  not run.
- L12/L20 tap exposure in the trainer (capture hooks do not exist in
  `native_loss3` today); AR H-tap presence in captures.
- The "−2.67 s" EN figure: not located in records read; disposition
  relied on is PLAN §13.30 (QA clipping bug; offset v3 en 217/327 valid).
- `words[]` boundary accuracy vs an independent reference on anchor
  pools (incl. PT nasals); per-pool coverage counts; word-duration
  distribution at 80 ms frames.
- Whether aux supervision helps or harms acquisition, prosody, or
  retention — no joint arm has run; §3 rows are mechanism claims with
  prior evidence, not results.
- The 5–10% gradient cap operating point (adopted from
  INDUCTION_PREREG, unmeasured); PCGrad necessity (requires the §2.1
  measurement).
- Pocket Duplex repository read directly this window (cited via UPB's
  audit only); NeuTTS internals beyond the assessments already in the
  UPB record.
- Gate thresholds (residual G1/G2, battery-v2 ‡ proposals) remain
  ‡-proposed until owner GO + independent review.

## Amendment 2026-12-28 (Neon High — Stage 1 DROPPED)

Neon verdict Q4: DROP Stage 1 joint-training supervision from the
current Track S queue. Grounds accepted: (1) inverted Stage-0→1 gate
(frozen-backbone failure is the induction premise, not a cancel
condition; frozen pass leaves little for aux loss to add); (2) TF
collinearity — under teacher forcing plan progress ≡ realized acoustic
progress, so a TF-trained progress head can shortcut on clock +
realized syllable/silence counts; (3) §1.4 augmentations vs §5
"control unchanged / one variable" inconsistency (C8), and per-step
gradient-norm monitoring vs single-backward claim (C9) — both
confirmed in text; (4) words[] gaps (PT 3/196, Kabyle 0/412, EN
110/327 invalid unexplained) and ~zero measured truncation headroom
(0/18 PT, 0/30 AR) against an 8–15 GPU-h Stage 1. What survives:
`residual_head_screen.py` as a standalone 0–1.0 GPU-h diagnostic/
controller check on existing captures, with the 20261227 Neon
preconditions (dur_prior+prompt-rate baseline, nested selection,
truncation counterfactual, ≥1000 bootstrap). Reopening Stage 1
requires: a calibrated free-running failure mode with >10% headroom
on a pool with ≥80% verified words[] coverage, a 0-GPU-h words[]
coverage/EN-invalid audit, and a redesign with matched augmentations
on both arms (detached-tap control mandatory) + explicit loss masking
on text negatives. See NEON_RECONCILIATION.md.
