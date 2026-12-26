# Capability-driven curriculum design — Mac-window design (2026-12-27)

Status: DESIGN ONLY. Zero SSH/network/DGX/GPU used. Every number below is
quoted from a local receipt (path cited); no number is invented here.
Sources read in full: `reviews/20261226_macwindow/REPLAY_DESIGN.md`
(§3 formulation, §7 Neon amendment), `COMPOSITIONAL_DESIGN.md`,
`PLAN.md` §13.31–13.33, `experiments/prosody/{capability_atlas,
transfer_matrix,exposure_replay,acquisition_cost}.py`,
`reviews/20261225_phonetic/{SELECTION,ATLAS}.md` (+ `AMHARIC_PREP.md`
census lines quoted via `COMPOSITIONAL_DESIGN.md`).

**Problem in one paragraph.** SELECTION ranks the next trait by novelty
per GPU-hour, but a rank is not a curriculum: it does not say what the
current atlas already proves, what a candidate puts at risk, what a
calibrated measurer can actually decide, or when to stop. This document
defines (1) an auditable marginal-value rule over the existing tool
schemas, (2) the loop that re-scores after every acquisition, (3) the
ranked instantiation on today's atlas with fail-closed gates, (4) why
cost grows sublinearly if trait sharing holds and what would falsify
sharing, and (5) what would falsify the curriculum itself. The ka
share/dose frontier (REPLAY_DESIGN §4 as amended §7: HOLD, panel
enlargement first) is **repair of an already-trained trait**, not a
curriculum candidate, and is excluded from §3 by construction.

## 1. Marginal value of a candidate acquisition

A candidate is a tuple `(trait/segment/combo, donor slice, panel,
parent checkpoint)`. Its value is never a single number. Following
`transfer_matrix.py`'s discipline — *no scalar combined score anywhere*,
matched-trait Pareto tables per checkpoint×axis (`upb-transfer-anchor-
scores/2`: `matched_n`, `min/median delta_vs_parent` with labelled
basis, `worst_backward_delta`, `twin_damaged_cells`) — the curriculum
emits a **per-term table** plus a gate verdict. Any collapse to a scalar
for queueing convenience must publish its weights and provenance beside
the table; the table remains the auditable object.

### 1.1 The seven terms (each with provenance field, never bare)

| term | definition | source schema / file |
|---|---|---|
| T1 Novelty vs hull | new modifier×host cells the candidate exposes, scored against the G1 hull, not language names | ATLAS §1 hull (70 bases, 12 modifiers; ˤ 0 hosts; ʼ 2 affricate hosts/73 tok); SELECTION novelty rule |
| T2 Atlas-state distance | current evidence grade of the target cells: `MEASURED` / coverage-only / exposure-only / `NO_EVIDENCE` (see §1.2) | `capability_atlas` rows `upb-capability-atlas-row/1`, grades `MEASURED/UNSUPPORTED_INSTRUMENT/INCONCLUSIVE_SAMPLE/NO_EVIDENCE` |
| T3 Vulnerability at risk | retention fragility the training will stress: paired ΔPER + class decomposition of existing capabilities in the replay neighbourhood | REPLAY_DESIGN §3.1 `v_c`; `ar_confusion_v2.json` pattern; transfer_matrix retention pivot `paired_delta_per` |
| T4 Expected transfer | predicted forward rows on axes `cross_speaker|cross_language|host_composition` (never pooled), donor reference + gap beside donor value | `transfer_matrix` rows `upb-transfer-matrix-row/1`; §1.3 below |
| T5 Acquisition cost | cost-to-criterion estimate in `acquisition_cost` units: steps/saves to first candidate/pass, `cumulative_gpu_seconds`, `unique_donor_minutes`, `exposure_rows`, `donor_passes` | `upb-acquisition-cost/1` (`first_pass`≡`first_promotion_pass`; `first_candidate` is screening knee, NOT a pass) |
| T6 Data readiness | licence-clean, receipted, contrast-dense slice exists? unique hours/rows, speakers, IPA route status | SELECTION per-candidate dataset sections; AGENTS.md reproducibility/IPA contracts |
| T7 Regression risk | probability×severity that donor training damages consolidated capabilities — archetype S72-07 below | PLAN §13.31/§13.32; REPLAY_DESIGN §2 |

Plus two **gate inputs** (not value terms — they veto, §1.4):
G-measurer (calibrated? codec tier?) and G-floor (real-speech PER floor
≤.30 quotable / >.40 INVALID, SELECTION rules; ATLAS §6).

### 1.2 T2: MEASURED vs coverage-only vs exposure-only (never conflated)

`capability_atlas.py` joins four layers in separate columns — (a)
symbolic coverage (`segment_present/combo_present/..._in_language`),
(b) effective exposure with mandatory `kind∈{expected,realised,
unknown}` (expected never relabelled realised; a `realised` claim on a
dataset_profile EXPECTED block is refused, exit 2), (c) acquisition
`target_hit/target_scored` + Wilson 95% CI + Manski bounds
`[hit/read,(hit+(read−scored))/read]`, (d) twin FA analogously.
Grades fail closed: `MEASURED` requires `calibrated` exactly True,
scored ≥20, scored fractions ≥0.9 (defaults `--coverage-min-count 20`,
`--coverage-min-fraction 0.9`); `UNSUPPORTED_INSTRUMENT`
(`calibrated:false`) takes precedence over sample grades;
`INCONCLUSIVE_SAMPLE` (unverifiable/failing floors, `calibrated` absent
included); `NO_EVIDENCE` (in coverage/exposure universe, no cell —
recall null, never 0). `MEASURED` is an *evidence grade only* — no
recall threshold, no twin ceiling; verdicts belong to
`verdicts.py`/`retention_curves.py`. Wilson CIs assume iid tokens and
understate speaker/utterance clustering (stated in-code).

Curriculum reading of T2 (the distinction the task requires):

- **MEASURED-acquired**: atlas `MEASURED` **and** a verdict PASS in
  `verdicts/retention_curves` terms (recall + twin FA on common
  samples, paired vs parent). Only these count as acquired (§2.4).
- **Coverage-only**: `segment_present/combo_present=true`, no
  exposure join or `exposure_present=false/null`. ATLAS rungs
  (a)+(b) only — e.g. hull `palatalized ʲ, labialized ʷ` are schema-YES,
  (b) NO (ATLAS §1). Value: the candidate is *larger* than it looks
  (still needs exposure), never smaller.
- **Exposure-only**: `exposure_present=true` (kind expected/realised)
  but grade `INCONCLUSIVE_SAMPLE`/`NO_EVIDENCE` or no passing verdict.
  Tokens were drawn; competence is undecided. ATLAS rungs (a)–(c)
  without (d)/(e) — e.g. aspirated ʰ labels (3,752 tok) with acoustic
  aspiration never measured (ATLAS §1, §5).
- **Marking-only** (sub-case, must be labelled): modifier detection at
  expected position ≠ segment identity (NDR-02; `capability_atlas`
  refuses marking-only counts as `target_hit`). Counts as detector
  evidence for T4 priors, never as acquisition.

A candidate whose target cells are already MEASURED-acquired has T2=0
novelty *for that cell* — re-training it is repair (ka frontier), routed
to REPLAY_DESIGN §4/§7, not selected here.

### 1.3 T4: expected transfer (axes never pooled)

`transfer_matrix.py` emits direction-explicit rows: `forward` (trait
measured on recipient language/host NOT in the exposure join),
`backward` (retention-side: flagged cells + per-language paired deltas
pivoted from a `retention_curves` report). Donor reference = mean
recall over MEASURED in-exposure rows for same checkpoint+trait;
`gap = donor_host_recall − recall` **always beside the donor value**,
with binding abuse warning: a smaller gap from worse donor performance
is NOT independence (repo rule 3); `--donor-floor F` tags
`DONOR_NOT_ACQUIRED` (gap then uninterpretable). Axes
`cross_speaker|cross_language|host_composition` are never pooled.
Decidability requires scoped exposure joins: segment-only or
unknown-kind joins → `INCONCLUSIVE_FORWARD`; without
`--parent-checkpoint`, forward rows are `DESCRIPTIVE_NO_PARENT`, never
MEASURED. Anchor scores are the matched-trait Pareto table above —
deliberately no scalar.

Curriculum use: T4 is stated **per axis** as (donor hosts n, donor
recall mean + contributing recalls, predicted recipient cell,
decidability condition). A prediction that cannot name its parent row
(same trait + recipient, recall-bearing) is labelled hypothesis, and
its future reading is capped at `DESCRIPTIVE_NO_PARENT` until the
parent cell is measured (§2.2 step 6 measures it).

### 1.4 Gates that veto regardless of value (fail-closed)

- **G-measurer**: `calibrated=false` → `UNSUPPORTED_INSTRUMENT`:
  no sample counts, however many tokens. Absent `calibrated` →
  `INCONCLUSIVE_SAMPLE`, never MEASURED. Codec tier is part of the
  measurer: a real-tier-only probe caps claims at marking level and
  leaves the codec cell `INCONCLUSIVE` (COMPOSITIONAL_DESIGN §4.1
  claim ceilings; coronal ka probe codec lo .754 below gates).
  **Measurer absent ⇒ candidate blocked (§2.4), value terms still
  reported for sequencing the CPU build.**
- **G-floor**: real-speech PER floor on the candidate's own panel
  first (CPU, 0 GPU-h): ≤.30 quotable; >.30 UNCALIBRATED (probe-only,
  labelled); >.40 INVALID_EVALUATOR — floor blocks PER legs, never
  bypassed (SELECTION rules; ATLAS §6). Verified floors: de .109,
  es .109, pt .223, fr .178 (ATLAS §6).
- **G-data**: no receipted slice (hash, licence, speaker-disjointness,
  IPA route per AGENTS.md; `NO_ROUTE` rows excluded+counted, silent
  fallback prohibited) ⇒ blocked-on-data. Exposure-contract PASS is
  necessary but never sufficient: it checks pool *validity*, not
  capability *protection* (REPLAY_DESIGN §2.3: 1 AR row among 3381
  passes; zero-AR pool passed with `ar` simply undeclared).

### 1.5 T5 cost semantics (from `acquisition_cost.py`, read in full)

`acquisition_cost` joins a checkpoint series to `retention_curves`
verdicts (imports `evaluate_gates`, never reimplements) and reports,
per checkpoint, every gate verdict plus the FIRST checkpoint where
**all** gates pass at once — fail-closed: missing cell/report or
INCONCLUSIVE blocks exactly like FAIL. Two milestones: strict
`first_promotion_pass` (≡ historical `first_pass` alias; ALL PASS,
zero INCONCLUSIVE) and screening-knee `first_candidate` (acquisition
gates PASS, no FAIL anywhere; INCONCLUSIVE tags
`underpowered_screening_panel`, explicitly NOT a pass). Cost vector
per checkpoint: `step`, incremental + `cumulative_gpu_seconds`
(source-labelled; queue durations are wall-clock, not metered
GPU-seconds, no budget accounting claimed), `unique_donor_minutes`,
`exposure_rows`, passthrough `unique_donor_rows` (→
`donor_passes = exposure_rows/unique_donor_rows`), `eval_gpu_s`
(→ running cumulative), `budget_minutes`/`strategy` groupings;
`promotion_pass_window` (contiguous passing run: step/seconds spans,
null when unknown). Nulls propagate (once cumulative unknown, stays
unknown). `unique_donor_minutes`/`exposure_rows` are whatever the
caller recorded — reconcile against the budget guard before quoting
GPU-hours. **Curriculum rule: T5 estimates are stated as
(step-class, cost-vector fields to be recorded), never as a bare
GPU-h scalar; a candidate with no `first_candidate` in its series
history gets cost class by precedent (SELECTION dose precedent:
DE PER-at-floor @100, contrast @500; PT floor @250; Kabyle emphatics
3–4k; Arabic q 3k; new-axis 500–3000 steps, in-hull access ~100),
labelled estimate.**

### 1.6 T7 regression risk — the S72-07 archetype

MEASURED (PLAN §13.31, S72-07): ka screen at D1000 acquired labial/
velar ejectives (lab .062→.625, vel .143→.500) but degraded Arabic
dose-dependently (paired median dPER +.022/+.042/+.062 at
D250/D500/D1000, FS0 0.000). Cause (PREREG_V3, PLAN §13.32): the
v2-frozen replay pool (3021 rows) contained **zero Arabic rows** — AR
retention ran unprotected. Adding 360 AR rows (expected ~639 draws =
6000×360/3381 at donor-share .25/1000 steps) restored AR completely
(median dPER 0.0000, aggregate −0.0053 vs +.062/+306 unmitigated;
FS0AR +0.0053 rules out masking) but ka point gates failed (vel EJ
.357<.40, Δ+.214; lab ASP-FA .115>.10): Pareto tradeoff (S72-10).
REPLAY_DESIGN §2.3 honesty: velar drop is −2 tokens (7/14→5/14,
p=.38), lab ASP-FA +1 token (2/26→3/26) — point-gate verdicts stand,
effect-size claim INCONCLUSIVE at n=14–16.

T7 is therefore scored on three observable sub-terms, never a feeling:
(a) **unprotected-set size** — critical capabilities (§2.2) with
expected replay draws 0 under the preregistered pool (computable
pre-training by `exposure_replay` EXPECTED; the S72-07 signature);
(b) **dose-interference slope** — paired ΔPER vs dose on the nearest
measured neighbour (AR: +.022→+.062 monotone; FS0-flat ⇒ donor-caused,
FS0-drifting ⇒ continuation-caused, different remedy);
(c) **consolidation fragility** — FS0/parent drift on the candidate's
replay neighbourhood (capability vulnerable to drift needs replay
floor, not donor protection; REPLAY_DESIGN §3.1). T7-high candidates
require the §3.3 minima table (`m_c`) *before* selection, and the
allocator's fail-closed infeasibility (Σm_c > D ⇒ refuse, report
deficits) is a selection blocker, not a warning.

### 1.7 Selection rule (auditable, Pareto-first)

```
for each candidate x: emit row {T1..T7 with provenance, G-measurer,
  G-floor, G-data, verdict∈{SELECTABLE, BLOCKED_MEASURER,
  BLOCKED_DATA, BLOCKED_FLOOR_PER_ONLY}}
selection = Pareto frontier over (T2 novelty-distance, T4 per-axis
  transfer, T5 cost-class, T7 risk) among SELECTABLE rows only;
  dominated rows reported with dominator named, never dropped silently
tie-break (published weights, provenance = this section):
  prefer (i) trait on ≥3 hosts/places (SELECTION pair-coverage rule:
  one dominant host does not transfer — emphatic cliff PLAN §13.7–13.9),
  (ii) in-hull access (~100 steps) over new-axis (500–3000),
  (iii) CPU-unblockable measurer over NONE-with-no-recipe
blocked rows keep their T-table (they sequence the CPU builds, §2)
```

No weighted scalar is computed by this design. If a future
preregistration needs one for queueing, it must publish weights,
their source experiment, and the Pareto table it collapsed — the
transfer_matrix warnings (unmatched-subset bias, collinear hosts,
small-n instability, retention-blindness except explicit
`worst_backward_delta`) apply verbatim.

## 2. Adaptive update algorithm (one loop per acquisition)

### 2.1 State (all persisted, all versioned — the repo is the memory)

```
S = { atlas.jsonl (upb-capability-atlas-row/1, per checkpoint),
      transfer rows + anchors (upb-transfer-matrix-row/1,
        upb-transfer-anchor-scores/2) with parent/donor-floor echoed,
      vulnerability table V = {capability: {vuln, min_draws m_c,
        min_hits h_c?, source}}   (REPLAY_DESIGN §5 --vulnerability
        schema; mandatory provenance string per entry),
      measurer registry M = {contrast: {calibrated, tier
        (real/codec), floor, recipe+hash, speakers}},
      cost ledger from acquisition_cost series (per arm),
      pool receipts (manifest sha256 + exposure_contract verdict),
      queue/budget snapshot (guard COMPLETE read) }
```

MEASURED vs coverage-only vs exposure-only live in
`capability_atlas` columns (`symbolic_coverage`, `exposure{count,
kind, present, scope, languages/hosts/checkpoints}`,
`evidence_grade`, `grade_reasons`, `target_hit_definition`) — the
loop never re-derives them into a private format.

### 2.2 Steps (inputs → outputs, existing schemas only)

1. **Atlas update.** Inputs: new readout cells (`--cells` JSON/JSONL;
   required `checkpoint, segment, language, target_scored,
   target_hit, twin_scored, twin_marked`; optional `host, modifier,
   context, trait, kind/direction, calibrated, target_read,
   twin_read, twin_preserved_hit, n_speakers`, pass-through
   `prompt/donor_speaker_kind, donor_language`) + `--coverage`/
   `--profile`/`--exposure` joins (exposure `kind` mandatory;
   `realised` on EXPECTED block refused exit 2). Output: sorted
   byte-identical `upb-capability-atlas-row/1` JSONL + `--summary`
   (`upb-capability-atlas-summary/1`). Binding: marking-only counts
   never accepted as `target_hit` (joint `marked_and_identity` vs
   `judged_positive` recorded in `target_hit_definition`, never
   pooled); adapters (identity_calib apply, joint-table) are lossy —
   no twin/language/context ⇒ never MEASURED.
2. **Transfer re-read.** Inputs: atlas + optional `--retention`
   (`upb-retention-curves/1`), `--parent-checkpoint`, `--donor-floor`,
   `--twin-fa-max`. Output: `upb-transfer-matrix-row/1` + summary
   (`upb-transfer-summary/1`, axes never pooled) + anchors
   (`upb-transfer-anchor-scores/2`, matched-trait Pareto per
   checkpoint×axis). Forward MEASURED requires designated parent row
   (same trait+recipient, recall-bearing) else
   `INCONCLUSIVE_FORWARD(parent_missing)` /
   `DESCRIPTIVE_NO_PARENT`. Retention pivot rows carry
   `paired_delta_per/interval95/items_paired` with recall null
   (PER delta is not segment recall); non-OK arms emit one visible
   INCONCLUSIVE row, never vanish.
3. **Candidate scoring (§1).** Inputs: S + candidate registry
   (trait-first, SELECTION form). Output: per-term T1–T7 table +
   gate verdicts (G-measurer/floor/data). Scoring is CPU/std-lib;
   it trains nothing and measures no audio (atlas honesty limit,
   inherited). Parents for future forward rows are measured here:
   a candidate cell with no parent row gets a Stage-0 CPU parent
   measurement queued *before* its training (step 6), else its
   transfer reading is capped descriptive forever.
4. **Selection (§1.7).** Pareto frontier among SELECTABLE only;
   dominated/blocked rows retained with reasons. Output: ordered
   selection + preregistration pointer (hypothesis, matched control,
   acceptance with recall AND twin FA, failure interpretation,
   GPU-h estimate — written BEFORE the run, committed before queueing
   per AGENTS.md). One shared checkpoint promoted generation by
   generation; Track C zero-shot success is never a prerequisite for
   promoting a supervised improvement (AGENTS.md tracks rule).
5. **Replay allocation interface.** Inputs: `--candidates` manifests
   (rows with phone fields per exposure_audit2 `PHONE_FIELDS`,
   language, speaker, duration), `--config` (steps/batch/
   donor_share/max_replay_rows/replay_languages — same fields
   `exposure_replay` consumes), `--vulnerability V.json` (§2.1),
   `--constraints` (speaker_min_per_language, context_classes_min,
   max_pool_rows; defaults speakers ≥4, contexts ≥2, echoed).
   Sampler law (only law assumed): row-uniform
   `E[draws_c]=D·|{r∈P:h_r(c)>0}|/|P|`,
   `E[hits_c]=D·Σh_r(c)/|P|`, `D=steps×(batch−round(batch×share))`
   (6000 for KAEJ recipe); stratified variant replaces the first
   form, greedy skeleton unchanged. Objective (REPLAY_DESIGN §3.3):
   `min Σ v_c·shortfall_c + λ|P|` s.t. `E[draws_c]≥m_c ∀c∈C_critical`,
   speaker/context/EOS-tail constraints; `m_c = m_base·v_c/v_ref`
   (AR anchor: ~639 draws/1000 steps fully protective, 0 draws ⇒
   median +.062; B1 ~337 locates midpoint — until §4/§7 reads out,
   minima are hypotheses with provenance, emitted beside every pool).
   Output: pool manifest (rows verbatim, original order) + report
   `upb-replay-allocation/1` (assumed `m_c` table + sources,
   EXPECTED draws/hits per capability, shortfalls, `feasible`,
   sha256s). **Infeasible (Σm_c>D or unreachable at R_max) ⇒ refuse,
   report deficits per capability; never silently dilute minima.**
   Pool must then pass `exposure_contract` pre-train (incl. exact
   `--max-replay-rows` cap simulation) — validity gate, while the
   allocator's minima are the protection gate S72-07 proved missing.
   EOS/prosody is a constraint set (duration quantiles ≥ parent-pool,
   EOS-bearing rows per critical language), not a loss (S72-09: no
   threshold-delay headroom on PT/AR).
6. **Training + measurement (worker chain, never Mac).** Matched
   FS0-analog (donor-share 0) at matched steps/pool/seed/parent for
   every donor arm; saves at preregistered doses; generation →
   scoring → readout chained on a worker with SHA-256 per script
   (repo rule 10), readout on worker (never left for the Mac).
   Exposure audited by `exposure_replay` (`upb-exposure-replay/1`):
   EXPECTED (config draw counts) pre-registered, BOUND
   (`epoch_bounds_from_checkpoint_state` from `acq_sampler`:
   completed×manifest_hits + partial-pass min/max sums; NEVER
   realised even if interval collapses) post-train, REALISED only
   from a validated counter dump (kinds
   `upb-exposure-realised-segments/1` / `-rows/1`, else refused
   exit 3; without `--realised` the tool never emits REALISED).
   Cropping (`max_seconds`/`prompt_seconds`) raises
   `cropping_uncertainty` only — no frame correction (segment timing
   not in manifests). Cost joined by `acquisition_cost`
   (`upb-acquisition-cost/1`): first-candidate vs first-promotion-pass
   kept distinct; gate evaluation imported, not reimplemented.
7. **Loop back to step 1** with the new checkpoint's cells. Per-
   generation: vulnerability re-measured (input estimate, labelled
   as such, never a verdict); capability retirement to `m_min` only
   when MEASURED-retained across two successive generations AND
   survives probe-dose donor challenge (evidence-gated, reversible,
   recorded — pool is a derived artifact with receipt).

### 2.3 Stopping / saturation criteria

- **Candidate stop (dose):** PREREG_DRAFT §3 rules (copied forms,
  COMPOSITIONAL_DESIGN §4.2): STOP-advance (pass form @500 ⇒ generate
  1000, no extension); EXTEND only exception (AUC monotone 500→1000
  AND recall < PASS point ⇒ one extension to 2000, labelled);
  STOP-flat (ΔAUC ≤.05 twice + recall <.20 ⇒ close line);
  STOP-harm (retention/EOS breach @500 ⇒ no extension, no seed 2);
  STOP-FA (FA rises, AUC flat ⇒ FAIL form, close).
- **Atlas saturation (trait axis closed):** target cells
  MEASURED-acquired with twin FA controlled on ≥2 seeds/prompts →
  axis leaves candidate set; further work is repair/retention
  (Track S), not acquisition. One-seed/one-voice results stay
  PARTIAL (claim ceiling stated, never averaged away).
- **Budget saturation (pool):** allocator infeasible at authorised
  steps (Σm_c>D) ⇒ remedies are more steps, retirement evidence, or
  fewer simultaneous donors — a preregistration decision, never an
  allocator silent choice (REPLAY_DESIGN §3.5 limit 5). GPU-h ceiling
  (380, owner-set) is never edited by the loop.
- **Loop stop:** queue of SELECTABLE Pareto rows empty AND blocked
  rows' CPU unblocks exhausted/blocked-on-data with receipts ⇒ loop
  halts with blocker written in STATE.md (idle GPU with exact blocker
  is correct; idle without one is a defect).

### 2.4 Failure modes (fail-closed, each with its tool)

| failure | detection | loop behaviour |
|---|---|---|
| Measurer absent / `calibrated:false` | grade `UNSUPPORTED_INSTRUMENT` (precedence); floor >.40 | candidate **blocked regardless of value**; CPU build sequenced (§3); training prohibited (INCONCLUSIVE by construction) |
| Coverage-only mistaken for acquired | `symbolic_coverage` true, grade ≠ MEASURED or verdict absent | never counted acquired; T2 states coverage-only explicitly |
| Exposure-only mistaken for acquired | `exposure_present=true`, no passing verdict | same; EXPECTED never relabelled realised |
| Zero-replay-row (S72-07) | allocator pre-check: critical capability E[draws]=0; exposure_contract PASS is blind to it | refuse pool; minima table is the gate |
| Segment-only exposure join | transfer `INCONCLUSIVE_FORWARD` | forward claim undecidable; scoped joins required upstream |
| No parent row | `parent_missing` / `DESCRIPTIVE_NO_PARENT` | transfer capped descriptive; parent measured CPU-first (§2.2.3) |
| Donor not acquired | `DONOR_NOT_ACQUIRED` (--donor-floor) | gap uninterpretable; fix donor before reading transfer |
| Marking shortcut | twin FA explodes / wrong-modifier toggle retains score / distant-span raises score (COMPOSITIONAL §4.3 falsifiers) | claim closes for tested form; detector ≠ identity |
| Alignment shortfall | coverage <1; Manski bounds beside every rate | bounds reported; worst-case-including-zero ⇒ not established (ka D1000 Δ bounds include 0 at s=1, COMPOSITIONAL App.A) |
| Infeasible minima | Σm_c>D / unreachable at R_max | allocator refuses with deficits (§2.2.5) |
| EOS regression | caps/premature/late vs parent co-primary every arm | STOP-harm; pool EOS constraints (§2.2.5), never threshold fudge (S72-09) |

## 3. Instantiation on current state (ranked, numbers quoted)

Ranking is by §1 terms; verdicts apply §1.4 gates fail-closed. **No
training candidate is selectable today** — the selectable-now items are
CPU instrument builds (0 GPU-h), which §2 sequences before any GPU.
Training a blocked candidate today buys INCONCLUSIVE by construction
(SELECTION §3.1/§3.2 language, adopted here). Value rank orders the
*unblock sequence*, not a queue exemption.

| rank | candidate | T1/T2 headline | measurer (G) | cost class | verdict |
|---|---|---|---|---|---|
| 1 | Amharic coronal ejectives tʼ/tsʼ (transfer leg) | new host-composition of ʼ axis; coverage-only today | NONE; floor .483 INVALID | new-axis screen 500–3000 steps (precedent) | **blocked-on-measurer** (training); CPU probe build selectable |
| 2 | ta retroflex joint probe (CPU instrument) | closes (d)→(e) gap on hull-present trait | marking VALIDATED, joint UNTESTED | 0 GPU-h (CPU) | **selectable now (CPU build)**; Tamil training blocked |
| 3 | yo tone F0 instrument (CPU build on hull speech) | hull trait, never jointly measured | H\|L .78 PARTIAL, M\|L .59 unusable; floor .446 | 0 GPU-h (CPU) | **selectable now (CPU build)**; tone claims blocked until built |
| 4 | Tamil retroflex training (ʈ ɖ ɭ ɻ) | place breadth beyond hi-labelled mass | joint UNTESTED; floor .479 INVALID; 0 emitted | in-hull? ~100-step access *if* measurable (precedent) | **blocked-on-measurer** (reopen gate stated) |
| 5 | Georgian completion legs (tʼ confirmatory + qʼ) | coronal/uvular hosts of trained ʼ trait | coronal codec lo .754 (below gates); qʼ NONE | repair-adjacent; screen precedent ~1000 steps | **blocked-on-measurer** (confirmatory); exploratory only |
| 6 | Kabyle completion (β ç ʝ + tˤː) — atlas-gap | spirant series + long×ˤ (hosts 0 in hull) | spirant PARTIAL/NV; geminate NONE | donor exists; ~1.1 GPU-h realised / ~4 h charged (SELECTION est.) | **blocked-on-measurer** (+ tarball-hash receipt gap) |

### 3.1 Rank 1 — Amharic coronal ejectives (transfer language, not donor)

- **T1/T2.** `ʼ` modifier exists in schema (one-bit toggle vs plain
  twin, COMPOSITIONAL §2.1); hull exposure is affricates only (73 tok,
  ATLAS §1). Ka line trained pʼ/kʼ (lab .625 vel .500 @D1000 points,
  CI-lo NOT established, n=14–16, coverage .57 — COMPOSITIONAL §0).
  Amharic cells today: coverage-only/documented (b) at best for the
  *trait*; no MEASURED cell (ATLAS §5: ejective stops (d) NONE,
  (e)/(f)/(g) UNKNOWN). Coronal-only inventory is a *feature*: isolates
  host-composition transfer (H3) from place breadth.
- **Data (T6, strong).** snapwre/amharic-speech CC BY 4.0 rev
  `4861d644…`: 51.547 h, 16,866 clips, 493 spk (train 360),
  speaker/prompt-disjoint, k-anonymity ≥5 (SELECTION §3.1). Fidel
  census (AMHARIC_PREP via COMPOSITIONAL §3.1.3): ጠ tʼ 12,368 tok /
  439 spk; ጸ/ፀ tsʼ 2,597/325 + 844/209; ጰ pʼ 4/4 — **no labial/velar
  gate possible**. IPA route caveat: eSpeak `-v am` collapses
  ejectives (unusable for trait); letter-route fidel table labelled,
  freeze/arbitration open (PLAN §13.33).
- **G-measurer/floor (binding).** Ejective measurer NONE (same build
  as ka required: `representable()` + speaker-disjoint hidden probes
  incl. codec tier + am-own plain-series negatives, since am plain
  series is unaspirated unlike ka aspirated — aspiration shortcut must
  be re-derived, COMPOSITIONAL §5). ZS1 floor .483 > .40 INVALID
  (SELECTION §3.1; ATLAS §8.2). Ka coronal probe may be used
  exploratory-only (codec lo .754); promotes nothing.
- **T4/T5/T7.** Transfer legs (COMPOSITIONAL §3.5): zero-shot IPA-toggle
  probe on ka-donor1000 (generation-only) first; H4b cheapening
  continuation parent-vs-ka on am coronal slice — confounded (ka line
  already saw tʼ; host reuse H1 ≠ trait transfer H3), reported as cost
  with confound, never upgrades H3. Cost class: new-axis screen,
  doses 100/250/500/1000 saves (SELECTION §1: ~0.25 GPU-h realised loop,
  charged ~1.3 h train + 0.3 h gen ≈2–3 h — D3a-calibrated estimates,
  not measured for am). T7: am line stresses AR-adjacent replay
  neighbourhood; minima table (§2.2.5) precondition once unblocked.
- **Verdict: blocked-on-measurer.** Correct sequence (SELECTION §3.1):
  fix measurer/floor CPU-first → am becomes *transfer* language for
  ka-trained ejective. Training am today = INCONCLUSIVE by construction.

### 3.2 Rank 2 — ta retroflex joint probe (the CPU unblock) + Rank 4 training

*(Jointly ranked: probe build is the selectable action; training is
its blocked sequel. Listed separately because the task names both.)*

- **T1/T2.** Retroflex bases ʈ ɖ ɳ ɭ ɻ ʂ in schema (a) YES; hull (b)
  via hi (Mixed23 unique: ʈ 1758 ɖ 697 ɳ 559 ʂ 354; G1 hi floor .547
  uncalibrated — ATLAS §5); (c) YES labels via hi-in-hull; (d) marking
  VALIDATED on Tamil real speech (ɖ\|d .999, ɻ\|r .999, ʈ\|t medial
  .991, ɭ\|l pooled .938; ɳ\|n REJECTED), **joint identity UNTESTED**;
  (e) UNKNOWN on G1 (no retroflex cell run on G1). T2 = exposure-only
  (labels drawn, joint competence never measured). Novelty is real:
  ɻ ta-only breadth (SELECTION §3.2) tests whether hi-carried labels
  ever became a trait.
- **Data (T6, ready — measurement is the blocker).** Donor-atlas ta
  slice: ʈ 3134 ɖ 4771 ɭ 4032 ɻ 1099 unique tokens, 5.8 h/39 spk
  (SELECTION §3.2). Pools on workers (licence/counts null in registry —
  TODO-COORDINATOR receipt); IndicVoices ta forms recorded there.
- **G-measurer/floor (binding).** Tamil recogniser floor .479 > .40
  INVALID_EVALUATOR, **0 retroflex phones emitted** (SELECTION §3.2;
  ATLAS §8.1). Reopen gate (Neon #5, binding): full-utterance
  recogniser with real floor <.25 AND ≥.85 real retroflex recall; only
  then a retroflex probe supplement. Marking VALIDATED ≠ joint
  measurer (ATLAS rung (d)≠(e)): the joint build (marked∧identity,
  speaker-disjoint, codec tier, twin FA) is Rank-2 CPU work, 0 GPU-h.
- **T5.** Probe build 0 GPU-h. Training (post-gate only): in-hull
  access precedent ~100 steps to PER floor (DE @100) with contrast
  @500 — but no step number is quotable until the joint cell exists;
  `acquisition_cost` series starts at probe validation.
- **Verdicts: joint probe SELECTABLE NOW (CPU); Tamil retroflex
  training blocked-on-measurer** (training now repeats the
  invalid-evaluator failure, SELECTION §3.2).

### 3.3 Rank 3 — yo tone instrument (hull trait, unmeasured)

- **T1/T2.** Tone lane in schema (a) YES; (b) YES via yo (H/L labels;
  M unmarked) + xh; (c) YES (yo is a G1 hull language, 7-lang pool —
  ATLAS lineage table); (d) **UNTESTED** (H\|L .78, M\|L .59; STIT
  drops tone by default — ATLAS §5); (e)/(f)/(g) UNKNOWN×3. T2 =
  exposure-only: a hull language whose defining trait was never
  jointly measured. Yo PER floor .446 uncalibrated/weak (ATLAS §6);
  G1 EMA yo FAILED stopping (19/60 caps vs 0–2/42–60 on 6/7 — ATLAS
  §7): tone measurement must carry EOS co-primary readout.
- **T4 (why it outranks larger acquisitions).** Tone is the only
  suprasegmental axis with hull mass; a calibrated F0-contour
  instrument (H\|L and M\|L as separate cells, SELECTION §3.3 correct
  sequence) converts exposure-only → decidable and unblocks Igbo tone
  (rank-5 SELECTION deferred candidate: FLEURS `ig_ng` CC BY; tone
  UNTESTED, k͡p NONE — deferred until yo instrument built). One CPU
  build, two languages decided.
- **G/T5.** Build on existing yo real speech, CPU, 0 GPU-h
  (SELECTION §3.3). Until it passes speaker-disjoint validation with
  codec tier, every tone claim stays UNTESTED; PER lines for yo decide
  nothing (ATLAS §6 binding).
- **Verdict: instrument build SELECTABLE NOW (CPU); yo-tone
  acquisition/retention claims blocked-on-measurer until built.**
  Igbo training remains deferred behind it (not ranked as a separate
  training candidate here).

### 3.4 Rank 5 — Georgian completion legs (tʼ + affricates + qʼ)

- **Scope (repair excluded).** Labial/velar legs already trained
  (KAEJ1 D1000 points PASS; KAEJ2AR2 Pareto FAIL points — S72-10);
  their share/dose frontier is REPLAY_DESIGN §4/§7 repair, excluded
  here. Completion = the *untrained hosts of the same trait on the
  same language*: coronal tʼ (30 aligned EJ tok in panel census,
  exploratory), affricates tʃʼ/tsʼ, uvular qʼ (**2,253 tokens** in
  measured ka_ge census, SELECTION §1). LOHO-vel (train pʼ/tʼ, test
  kʼ) is a composition test (H3), not completion — sequenced by
  COMPOSITIONAL_DESIGN §7 Stages 0–5, not re-ranked here.
- **T2/G.** Coronal: exploratory only — codec-tier measurer below
  gates (lo .754; 12.5 fps fast-cue limit, COMPOSITIONAL §5 release/
  burst row; burst measures corroboration only). Lab/vel probes
  support marking-level claims only (PREREG_V2 ceilings). qʼ: no probe
  exists (NONE). Aspiration confound binding: ka plain series is
  aspirated [pʰ tʰ kʰ]; binary EJ probes must carry hull unaspirated
  hard negatives + `kʼ↔kʰ` wrong-modifier toggle (SELECTION correction;
  COMPOSITIONAL §3.4.2). Parent velar ASP-FA .508→≤.08 @D1000 donor-
  specific (FS0 .35–.43) shows the shortcut was live and was moved by
  training — completion readings must show it moved for the right
  reason (toggle battery Stage 1 gates Stages 2–5).
- **T6.** FLEURS `ka_ge` CC BY 4.0 (rev `70bb2e84…`, ~2,100–3,400
  train/config, NO speaker_id — disjointness via holdout + embedding
  cap receipted as approximation); CV22 `ka` CC0 CONDITIONAL
  (terms pin at download); IPA route NONE receipted — screen requires
  explicit receipted route, silent fallback prohibited (SELECTION §1).
  TODO-COORDINATOR confirmations (§6 of SELECTION) apply.
- **Verdict: blocked-on-measurer** for confirmatory tʼ/qʼ claims
  (coronal codec tier + qʼ probe absent). Exploratory coronal readout
  on existing saves is permitted labelled as such; it promotes nothing.

### 3.5 Rank 6 — Kabyle completion: spirants β ç ʝ + geminate emphatics tˤː

*(Atlas-gap candidate justified from ATLAS/SELECTION: the only
candidate offering quantity×secondary composition the hull never shows.)*

- **T1/T2.** Kabyle donor bases +5 over G1 (ç ħ ʕ ʝ β coverage receipt);
  spirantisation β (intervocalic lenition) ç ʝ is a manner series, not
  hosts of a trained modifier. Geminate emphatics tˤː: **407 tokens**
  (DONOR_ATLAS combinations, SELECTION §2); hull `long ː` has 23 hosts
  / 41,058 tok pooled but **long×ˤ hosts = 0** — a genuinely empty
  composition cell (geminate (b) split UNKNOWN from pooled-long table,
  ATLAS §1). DE ç\|x is the one (e)-YES spirant cell (PER floor @100,
  contrast @500, codec-included — ATLAS §4): Kabyle ç sits in a
  different phonotactic system with ʝ twin, so transfer is a question,
  not an assumption.
- **G-measurer (binding, per leg).** Spirants: recogniser cells PARTIAL
  (ç\|x machinery from DE; portability to kab voices NOT VERIFIED —
  CPU revalidation required); β excluded from recogniser scoring
  (correct β heard as v/w, PLAN §13.9) — signal measures only,
  exploratory. Geminate: NONE usable (label-induced .90→class-blind
  .57; it CTC spans 1 frame — ATLAS §5) until class-blind
  closure+burst duration instrument passes. tˤ\|t REJECTED, ħ identity
  NONE (ATLAS §2): cross-manner ˤ stays marking-only. Decidable legs
  today: spirant recall/FA (post-revalidation) + q/ˤ retention.
- **T6/T5.** `kab1b` on both workers (CV17 kab, CC0 recorded; 9,793 rows,
  144 spk / 10.0 h — DONOR_ATLAS Layer-2) but **tarball-hash gap OPEN**
  (SELECTION §2): slice must receipt hash+licence before training or
  stays diagnostic-only. Screen ≈1.1 GPU-h realised / ≈4 h charged
  (SELECTION estimate, one run + spirant panels). Second Berber donor
  (`zgh` CC0 CONDITIONAL) deferred until terms pinned.
- **Verdict: blocked-on-measurer** (spirant portability CPU
  revalidation first; geminate instrument absent), with data-receipt
  gap (tarball hash) as co-blocker. Runnable fallback in SELECTION
  terms = donor present, no download — but under §1.4 gates its
  *claims* are blocked until the CPU legs pass; training without them
  returns PER-level evidence only for the geminate leg.

### 3.6 Explicitly not ranked (for the record)

- **ka share/dose frontier** — repair (REPLAY_DESIGN §4/§7 HOLD:
  enlarge panel n≥50–80/place + rescore existing saves CPU-first;
  branching corrected: B1-AR-fail → B3 not B2; continuation over
  retrain pending LR verification). Excluded per task + §1.2 T2=0.
- **Igbo tone/k͡p, Zulu ǂ/ɬ, Gujarati breathy, Hausa, Finnish/Japanese
  quantity** — remain SELECTION ranks 5–8/deferred for their stated
  reasons (yo instrument first; floor .341 fail + click-blind;
  VOT unbuilt; .408 INVALID + CC BY-SA + 2 spk; NONE usable). None
  outranks §3.1–3.5 under §1 terms; yo instrument (§3.3) is their
  shared unblock.

## 4. Scalability: why sublinear, and what falsifies sharing

REPLAY_DESIGN §3.5 gives the pool-side argument (binding here):
(1) rows are multi-capability — marginal rows/language decline as the
shared core saturates; (2) vulnerability-weighted floors — consolidated
capabilities cost only `m_min`, added language adds ≈|C_new|×m_min;
(3) evidence-gated retirement to `m_min`; (4) draws D, not rows, are the
budget (row-proportional shares at 100 languages recreate the zero-AR
failure generalized); (5) honest infeasibility limit. The curriculum
adds the acquisition-side half: **cost-to-criterion must fall for later
hosts of a carried trait** (COMPOSITIONAL H4). If H4 holds, each new
language mostly *accesses* carried traits (~100-step in-hull precedent)
and only its genuinely new modifier×host cells pay new-axis dose
(500–3000) — total steps grow with the number of *new cells*, which
saturates against the finite schema inventory (129 features,
schema_v3 lanes), not with language count. Pool rows, steps, and
unique donor minutes (the `acquisition_cost` vector) are then each
sublinear in languages; only the CPU measurer registry grows ~linearly
(one calibrated cell per new contrast), at 0 GPU-h.

**Exactly which measurement falsifies sharing** (COMPOSITIONAL_DESIGN
hypotheses, kept distinct — H1 memorisation / H2 trait across contexts /
H3 held-out-host composition / H4 reduced later cost):

- **H3 falsifier (primary):** LOHO-vel arm — trained places pass H1
  gate form in-arm, held-out kʼ realised as plain kʰ/k (or affricate
  template wins worst-neighbour margin ≤0) at matched dose -->
  modifier does not compose onto never-trained hosts; sharing is
  host memorisation. Prior MEASURED negative of the same form:
  held-out q 0.05 vs seen 0.78 realised as k (ATLAS §2, 1 parent/1
  seed/twin-term — plain test absent, so scope-limited). The §3.4
  IPA-toggle battery sharpens it: null identity toggle ⇒ prompt
  copying; wrong-modifier (`kʷ`/`kː`) retains ejective score ⇒
  any-modifier detector; distant-span insertion raises score ⇒ style
  leakage. Any one closes the composition claim for the tested form.
- **H4 falsifier (cost half):** H4a — parent vs LOHO-vel checkpoint
  both continued on kʼ-only slice @100/250/500: trait-carrying line
  fails to reach H1 criterion at a strictly earlier dose (paired CI
  on dose-to-criterion) ⇒ carrying the trait buys no cheapening;
  Σsteps then grows ~linearly in hosts and §3.5(2)'s absorption fails.
- **H2 falsifier (context half):** CTX arm primary-pass +
  held-out-context fail at parent level ⇒ context memorisation;
  context classes, not traits, become the scaling unit and `m_c`
  must be per-context (pool grows with contexts — still sublinear in
  languages only if contexts saturate, itself then to be measured).
- **Genealogy corroboration (never sufficient alone):** dose effect
  riding `inter` host-by-host with cross-host modifier-direction
  cosine flat (vs FS0) predicts memorisation; lane ablation without
  collapse ⇒ lane not causal site (COMPOSITIONAL §2.3). Geometry
  proposes, gated generation disposes.

A single H1-only success (trained hosts pass, held-out fails) is a
legitimate NEGATIVE for compositionality (tested form), not a screen
failure — and under this curriculum it *reprices every downstream
candidate*: T4 expected transfer collapses to in-exposure access,
T5 reverts to per-host new-axis dose, and the sublinear claim is
withdrawn until a trait passes H3 on ≥1 axis.

## 5. Falsifiers for the curriculum itself

The marginal-value selection (§1) + loop (§2) is wrong — as a
selection policy, distinct from any single acquisition failing — if
any of the following MEASURED outcomes occurs under matched controls:

1. **Value anti-predicts outcome.** Across ≥3 completed acquisitions,
   rank order by T-table (novelty×transfer per cost class, gates
   honoured) is inverted vs realised `first_candidate` step /
   `delta_vs_parent` Pareto position (anchors schema): high-T2
   candidates systematically need *more* steps than low-T2 controls
   at matched dose/seed/parent. (One inversion = revise weights'
   provenance; systematic inversion = rule falsified.)
2. **Gates cost more than they save.** Gate-blocked candidates,
   trained anyway under a separate preregistration as controls,
   return decidable MEASURED-acquired cells at rates matching
   gate-passed candidates (measurer/floor vetoes were noise): the
   fail-closed discipline, not the candidates, was the bottleneck.
   (Requires deliberate control arms; labelling rules unchanged.)
3. **Vulnerability terms mislead replay.** Pools built to §2.2.5
   minima show retention no better than row-proportional pools at
   matched D (backward `paired_delta_per` / `worst_backward_delta`
   not improved, FS0-paired): `v_c`/`m_c` calibration (AR anchor
   639-draw point) does not generalise; allocator premise falsified
   for tested form (cf. REPLAY_DESIGN §6.5: minima/retirement have no
   measured instances yet).
4. **Saturation never arrives.** New-language candidates keep paying
   new-axis dose (500–3000 steps to `first_candidate`) with no
   decline in `unique_donor_minutes`/`donor_passes` per added trait
   over successive generations, *while* H3/H4 pass in-arm: sharing is
   real at generation but the curriculum fails to harvest it
   (selection picks new-axis work when access work was available) —
   policy falsified even if mechanism holds.
5. **Coverage-only cells keep winning.** Candidates selected for
   coverage novelty repeatedly resolve to exposure-only /
   `INCONCLUSIVE_SAMPLE` (atlas grades never reach MEASURED-acquired)
   at higher rate than MEASURED-adjacent candidates: T2 weighting is
   backwards; coverage must be demoted below measurer-readiness.

Each falsifier names its instrument in advance (anchors Pareto,
`acquisition_cost` milestones, retention pivot, atlas grades) so the
curriculum cannot explain away its own failure post hoc. Falsification
closes the *policy form tested*; it does not retroactively invalidate
acquisitions already MEASURED under their own preregistered gates.

## 6. NOT verified

1. **No atlas/transfer JSONL was produced or inspected here** — tools
   read as source; populated per-checkpoint outputs' worker state is
   TODO-COORDINATOR (ATLAS §8.6: none found 2026-12-17; deployed
   symmetric claim unverified this session). All §3 grades rest on
   ATLAS/SELECTION records, not fresh tool runs.
2. **Allocator unbuilt/unvalidated.** `replay_allocator.py` is a spec
   (REPLAY_DESIGN §5); greedy (1−1/e) cited theory; `m_c`/`v_c`/
   `m_min`/retirement have no measured instances; frame-share of AR
   protection unknown (worker manifests absent locally); stratified
   quotas untested (KAEJ row-uniform). Until acceptance (a)–(d)
   passes, allocator output is PROVISIONAL.
3. **All cost figures are precedent estimates** (SELECTION screens,
   PREREG envelopes: ka ~0.25 GPU-h realised loop / ~2–3 h charged;
   Kabyle ~1.1/4 h; REPLAY 1000-step ≈0.6 GPU-h extrapolation) —
   `acquisition_cost` series for these candidates do not yet exist;
   queue wall-clock ≠ metered GPU-seconds.
4. **Measurer builds ranked selectable are unbuilt recipes:**
   ta joint identity (substrate marking numbers quoted, joint cell
   absent; recogniser reopen gate <.25/≥.85 unmet), yo F0 instrument
   (H\|L .78 / M\|L .59 quoted from STIT matrix via ATLAS — no fresh
   validation), am coronal probes (fidel table draft; eSpeak orders
   1↔6 freeze-blocker, PLAN §13.33), kab spirant portability +
   class-blind geminate instrument (design-only). Codec-tier passes
   unknown for all (§3.4 coronal lo .754 is the only measured codec
   failure quoted).
5. **Data receipts open:** FLEURS ka presence/hash/speaker clustering,
   kab tarball hash, ta pool licence/counts, am slice build on worker
   — all TODO-COORDINATOR (SELECTION §6). IPA routes for ka/am
   unreceipted (letter-route only, labelled non-MIT).
6. **Statistical ceilings inherited:** ka CI-lo legs unestablished
   (n=14–16, coverage .57, Manski Δ includes 0); single-seed/
   single-pseudo-speaker ka panels; H2 registered form NOT TESTED;
   Wilson iid understatement under clustering. Nothing here weakens
   or re-reads those verdicts.
7. **Curriculum falsifiers (§5) need ≥3 completed matched
   acquisitions** — none exist yet under this policy; §5 is a
   preregistration commitment, not a result. Budget/queue/worker
   state not inspected (zero-access design).

---
Deliverable: `reviews/20261227_macwindow/CURRICULUM_DESIGN.md`
Marginal value = auditable T1–T7 per-term table + fail-closed gates, Pareto-selected (no scalar), reusing atlas/transfer/exposure/cost schemas.
Loop: atlas update → scoring → selection → replay-minima allocation → matched training → bounded measurement → atlas update, with dose/saturation stops.
Instantiation: no training selectable today; CPU unblocks first (ta joint probe, yo tone instrument), then am coronal transfer; Tamil/Georgian-completion/Kabyle blocked on measurers.
Scaling holds iff H3 composition + H4 cheapening pass; LOHO-vel held-out-kʼ failure (or dose-to-criterion parity) falsifies sharing and reprices all downstream candidates.
Curriculum falsified if T-rank anti-predicts realised cost-to-criterion, gates prove costlier than controls, or vulnerability pools fail to beat row-proportional replay.

## 7. Amendment 2026-12-27 (Neon High review — binding corrections)

Independent Neon review (`NEON_ANSWER_raw.txt`, `NEON_RECONCILIATION.md`)
found hidden scalarization and two inverted falsifiers. Corrections:

1. **Roles of T1/T3/T6 made explicit (no silent projection).** T1
   (novelty vs hull) defines candidate identity: a candidate exposing
   zero new modifier×host cells vs the hull is access/repair work, not
   an acquisition candidate. T6 (data readiness) is a fail-closed gate
   (blocked-on-data), never a scored term. T3 (vulnerability at risk)
   feeds replay minima (`V.json`), not Pareto axes. Pareto axes remain
   (T2, T4, T5, T7). Every candidate table must display gates + T1 cell
   count + top-T3 capabilities + T6 status beside the Pareto position;
   no total order is ever assigned over blocked rows.
2. **Two queues, two criteria.** GPU selection ranks SELECTABLE rows
   only (Pareto + tie-breaks (i)/(ii); tie-break (iii) "CPU-unblockable"
   is vacuous on selectable rows and is removed). CPU unblocks form a
   separate queue ranked by expected unlocked selectable candidates per
   CPU-day plus blocker risk. §3 reinterpretation: ta joint probe and yo
   tone instrument are unblock-queue items; Amharic coronal transfer is
   measurer+route-blocked, not "rank 1 training".
3. **Falsifier #1 corrected.** It tests T5/T4 calibration: falsified if
   predicted cost class or expected transfer systematically anti-ranks
   realised `first_candidate` cost / `delta_vs_parent`. High-T2 needing
   more steps than in-hull access is EXPECTED (novelty costs dose) and
   is not a falsifier. The phrase "novelty×transfer per cost class"
   (an undocumented scalar) is withdrawn.
4. **Falsifier #2 scoped.** Applies only to G-floor/G-data soft vetoes.
   A G-measurer-blocked candidate cannot yield MEASURED cells by
   construction (building the measurer unblocks it). Calibration
   exception: tiny budget-capped generation probes to calibrate a
   measurer are permitted under separate preregistration, labelled
   calibration — never acquisition evidence (deadlock avoidance).
5. **New gates.** `G-parent`: no training launch without a recorded
   parent cell at matched panel/seed. `G-replay` feedback: if adding
   the donor makes replay allocation infeasible, selection falls back
   to the next Pareto candidate (recorded; loop decides, allocator
   never silently relaxes minima).
6. **Stops.** STOP-harm applies at EVERY saved dose (500/1000/2000).
   STOP-flat requires a CI floor: flat only if the upper cluster-
   bootstrap CI bound of ΔAUC < 0.10 at both checks (n=14–16 panels
   cannot resolve 0.05). STOP-FA gains the high-FA plateau case (twin
   FA above gate at first dose and not falling ⇒ FAIL form).
7. **Retirement needs phonetic adjacency.** Two retained generations
   against unrelated donors (e.g. tone) do not retire a capability
   against a competing laryngeal donor. Retirement requires an adjacent
   challenge (shared place/manner/laryngeal features), or auto-unretire
   (`m_min → m_c`) when an incoming donor shares features with the
   retired capability.
8. **Saturation is per-cell.** Closing kʼ closes that host×modifier
   cell; axis closure additionally requires the H3 held-out-host pass.
9. **EOS/duration constraints (§2.2.5) are NOT enforced by the
   allocator** (now explicit: report `constraints_not_enforced`).
   LAN stage must implement EOS-bearing-row and duration-quantile
   minima before any authoritative allocation; until then G-replay
   treats allocator feasibility as necessary, not sufficient.




