# Capability-based replay design — Mac-window research design (2026-12-26)

Status: DESIGN ONLY. Zero GPU, zero network/DGX access used. Every number
below is quoted from a receipt read on this machine (paths cited); nothing
is measured here except the explicitly-labelled synthetic prototype in §5.
Sources read in full: `PLAN.md` §13.31–13.32, `STATE.md` top window,
`FINDINGS.md` S72-06/S72-07/S72-10 (+ ledger rows in
`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`),
`reviews/20261225_phonetic/{KA_DOSE_READOUT_V1,ARMITIGATION_READOUT,PREREG_V2,PREREG_V3_ARMITIGATION}.md`,
`experiments/prosody/{capability_atlas,exposure_replay,transfer_matrix}.py`,
`experiments/r9/exposure_contract.py`, `upbn/acquire3.py` (`draw`/`draw_replay`).

**Problem in one paragraph.** The ka screen (PLAN §13.31) acquired labial/velar
ejectives at D1000 (lab EJ .062→.625, vel .143→.500) but degraded Arabic
dose-dependently (paired median dPER +.022/+.042/+.062 at D250/D500/D1000,
FS0 0.000; S72-07). PREREG_V3 then found the cause-level fact: the v2-frozen
replay pool `replay_pvdeespt_trim` (3021 rows) contains **zero Arabic rows**,
so AR retention ran with no replay protection at all. Adding 360 AR rows
(KAEJ2AR2) restored AR completely (median dPER 0.0000, aggregate −0.0053 vs
+.062/+306 unmitigated) but the ka leg failed its point gates (vel EJ .357<.40,
Δ+.214; lab ASP-FA .115>.10): a Pareto tradeoff at donor-share .25/1000 steps
(S72-10, PLAN §13.32). PLAN §13.32's next step is verbatim: "preregister
share x dose frontier design if ka line continues (intermediate AR share /
protected extension)". This document (1) audits the four existing tools,
(2) decomposes the KAEJ1→KAEJ2AR2 case into share/dose/frame/composition
effects, (3) formulates capability-based replay allocation that scales
sublinearly, (4) preregisters the frontier experiment for the next LAN
window, (5) specs + prototypes the allocator, (6) lists what is NOT verified.

## 1. Audit of existing tools

All four are pure-stdlib CPU tools on the dev machine. None of them allocates
a replay pool; that gap is the design target of §3.

### 1.1 `experiments/prosody/capability_atlas.py` — evidence-graded capability join

- **Computes:** per (checkpoint, segment, modifier, host, language, context)
  cell, joins four layers kept in separate columns: (a) symbolic coverage
  (segment/host/combo present in donor+parent pools, from
  `phonetic_coverage.py` `--coverage` and/or `dataset_profile.py` `--profile`
  JSON, joined by recorded names — no phonetic parsing), (b) effective
  exposure with mandatory `kind` ∈ {expected, realised, unknown} (expected
  never relabelled realised; a `realised` claim on a dataset_profile EXPECTED
  block is refused, exit 2), (c) acquisition = `target_hit/target_scored`
  with Wilson 95% CI, (d) twin false alarm = `twin_marked/twin_scored` with
  Wilson CI. Always reports Manski missing-sample bounds
  `[hit/read, (hit+(read−scored))/read]` beside observed rates.
- **Evidence grades (fail-closed):** `MEASURED` (calibrated exactly True,
  scored ≥ `--coverage-min-count` default 20, scored fractions ≥
  `--coverage-min-fraction` default 0.9, optional `--min-speakers` /
  `--twin-preserved-min`), `UNSUPPORTED_INSTRUMENT` (`calibrated: false`,
  takes precedence), `INCONCLUSIVE_SAMPLE` (unverifiable/failing floors),
  `NO_EVIDENCE` (in coverage/exposure universe, no cell; recall null, never 0).
  MEASURED here is an evidence grade only — no recall threshold, no twin
  ceiling; those verdicts belong to `verdicts.py`/`retention_curves.py`.
- **Inputs:** `--cells` JSON/JSONL, required per cell: `checkpoint, segment,
  language, target_scored, target_hit, twin_scored, twin_marked`; optional
  `host, modifier, context, trait, kind/direction, calibrated, target_read,
  twin_read, twin_preserved_hit, n_speakers, n_utterances,
  prompt_speaker_kind, donor_speaker_kind, donor_language`. Adapters:
  identity_calib apply output and nc1 joint-table output (both lossy: no
  twin/language/context → never MEASURED). `--coverage`/`--profile`/
  `--exposure` repeatable. Conflicting aliases or hit>scored abort (exit 2,
  nothing written).
- **Outputs:** JSONL `upb-capability-atlas-row/1` (flat fields incl.
  `target_recall{,_ci95,_bounds}, twin_false_alarm{,_ci95,_bounds},
  twin_preserved, exposure_count/kind/present/scope/languages/hosts/
  checkpoints, evidence_grade, grade_reasons, target_hit_definition`,
  nested `symbolic_coverage`/`exposure`), sorted, byte-identical on rerun;
  `--summary` writes `upb-capability-atlas-summary/1`.
- **Honesty limits in-code:** Wilson CIs assume iid tokens and understate
  uncertainty under speaker/utterance clustering (no cluster bootstrap
  without token-level rows); `target_hit` semantics differ by definition
  (joint marked∧identity vs judged_positive) and must not be pooled.

### 1.2 `experiments/prosody/exposure_replay.py` — realised-exposure auditor

- **Computes:** for acquisition runs, per-pool segment-hit exposure under
  exactly one label per number: `EXPECTED` (model-based, acquire3 draw
  counts), `BOUND` (deterministic epoch bounds from checkpoint `acq_sampler`
  state `{pool: [order, pos, passes]}`: completed full passes contribute
  exactly `completed × manifest_hits`; partial pass between smallest/largest
  `pos` per-row sums), `REALISED` (only from a `--realised` counter dump of
  kind `upb-exposure-realised-segments/1` or `...-rows/1`; anything else
  refused exit 3), `UNKNOWN` (null). Without `--realised` it never emits
  REALISED. Also: ESS (participation ratio `(Σc)²/Σc²`) + repeat histogram
  from per-row counts; manifest totals exact under the EXPECTED-labelled
  `manifest` block.
- **Sampler law (from `--config`, acquire3 semantics):**
  `donor_rows_per_step = int(round(batch_size × donor_share))`,
  `replay_rows_per_step = batch_size − donor_rows_per_step`,
  `contrast_rows_per_step = contrast_batch if twin_weight>0 and donor_share>0 else 0`,
  `expected_draws(pool) = steps × rows_per_step`; segment expectation =
  `manifest_hits × expected_draws / pool_rows` (row-sampling form).
- **Counting:** does NOT reimplement; imports `keys()`/`PHONE_FIELDS`/
  `scan_row()`/`kept_rows()` from `experiments/r9/next/exposure_audit2.py`
  (encoder segments via `upbn.phonetics_v2`; a hit in any phone field counts).
  Applies trainer pool filters offline (donor_language, exclude_donor_segments,
  replay_languages); audio-cache drops/caps/prompt assignment stay UNKNOWN.
  Cropping (`max_seconds`/`prompt_seconds` in config) only raises a
  `cropping_uncertainty` flag — no per-segment frame correction (segment
  timing not in manifests).
- **Inputs:** `--config train/config.json`, optional `--progress`,
  `--donor/--replay NAME=FILE` manifests, `--sampler-state`, `--realised`.
  **Output:** JSON `upb-exposure-replay/1` (+ optional `--md` table); exit
  0/2/3. Contrast pool is modelled from `twin_pairs` (flagged `pool_modelled`).

### 1.3 `experiments/prosody/transfer_matrix.py` — forward/backward reading

- **Computes:** from an atlas JSONL, direction-explicit transfer rows:
  `forward` (trait measured on recipient language/host NOT in the exposure
  join), `backward` (retention-side: atlas cells flagged
  backward/retention, plus per-language paired deltas pivoted from a
  `retention_curves.py` report `--retention`). Donor reference =
  mean recall over MEASURED in-exposure rows for same checkpoint+trait;
  `gap = donor_host_recall − recall`, always beside the donor value, with the
  binding abuse warning: a smaller gap from worse donor performance is NOT
  independence (repo rule 3). `--donor-floor F` tags `DONOR_NOT_ACQUIRED`
  (gap then not interpretable). Axes `cross_speaker|cross_language|
  host_composition` never pooled. Forward decidability requires scoped
  exposure joins; segment-only or unknown-kind joins → `INCONCLUSIVE_FORWARD`.
  Without `--parent-checkpoint`, forward rows are `DESCRIPTIVE_NO_PARENT`,
  never MEASURED.
- **Anchor scores (`--anchor-scores`, schema
  `upb-transfer-anchor-scores/2`):** matched-trait Pareto table
  (intersection of MEASURED-forward trait sets over all candidates) per
  (checkpoint × axis): `matched_n, min/median delta_vs_parent (labelled
  basis), worst_backward_delta, twin_damaged_cells`. **No scalar combined
  score anywhere** (deliberate). Warnings carried in output: unmatched-subset
  bias, collinear hosts, small-n instability, retention-blindness except the
  explicit `worst_backward_delta` (null = not measured, never zero).
- **Inputs:** atlas JSONL (required `checkpoint` + segment/modifier/trait;
  exposure columns in atlas names), optional `--retention` (schema
  `upb-retention-curves/1`), `--parent-checkpoint`, `--donor-floor`,
  `--twin-fa-max`. **Outputs:** JSONL `upb-transfer-matrix-row/1`, stderr
  progress, `--summary` `upb-transfer-summary/1` (counts by axis×kind×grade,
  axes never pooled).

### 1.4 `experiments/r9/exposure_contract.py` — fail-closed pool gate

- **Computes:** pre-train (from queue entry) and post-train (from run dir)
  reconciliation of entry ↔ trainer defaults ↔ manifests ↔ deployed
  launcher, built for two measured production defects: SEQ46-01 (entry never
  passed `--replay-languages`, trainer default silently excluded the DE
  slice) and SEQ46-02 (launcher hard-coded replay manifest, ignoring
  `UPB_REPLAY_MANIFEST`). Pre-train checks: trainer default parsed from
  acquire3 source (never hard-coded); launcher arg-override refusal;
  manifest exists + sha256 + per-language row/second counts; resolved replay
  languages ⊇ manifest languages (or explicitly declared exclusions →
  `PASS_WITH_EXCLUSIONS`); covered rows > 0; `--max-replay-rows` cap simulated
  exactly (`sha256(filename)` order; stratified per-language quota) — a cap
  that drops a covered language FAILs pre-train; donor manifest exists and is
  single-language matching the resolved donor language; `run_train.sh`
  `REPLAY=` assignment parsing (last-assignment-wins must honour env) + sha256
  pin required (`--expected-run-train-sha256` or map; opt-out only via
  explicit `--allow-unpinned-run-train`). Post-train: manifest coverage in
  `replay_rows_by_language`, sampled languages = `replay_languages ∩
  manifest`, positivity, recorded shas recomputed, no `<missing>` rows,
  advisory telemetry check. `--scan-root` retrospective CSV for the SEQ46-01
  signature (`SEQ46_01_SIGNATURE|SHA_MISMATCH|GARBAGE_ROWS|...|OK`).
- **Outputs:** one JSON object `upb-exposure-contract/1`; verdict
  PASS/PASS_WITH_EXCLUSIONS (exit 0), FAIL (exit 1; any FAIL or any UNKNOWN
  in a required check — fail closed), usage errors exit 2.
- **Scope limit (stated in its docstring):** checks the *effective pool*
  (languages present vs sampled), NOT per-row realised draws (that is
  exposure_replay's job) and NOT share adequacy: a manifest with 1 AR row
  among 3381 passes every check in this tool.

### 1.5 Reusable as-is for capability-based replay vs missing

| Need for capability replay | Reusable today | Missing |
|---|---|---|
| Capability universe (segment/trait/combo × host × context) | atlas rows + coverage joins (`segment_present/combo_present/..._in_language`) | per-capability *retention vulnerability* (atlas grades evidence; it issues no retained/lost verdict, and retention deltas exist only at language level via retention_curves pivot) |
| Row→capability hit matrix | `exposure_replay.Pool.per_row` (exposure_audit2 `scan_row` over all phone fields) | duration/frame weighting (cropping flag only); EOS-tail/context-class annotation of rows |
| Expected draws under sampler | exposure_replay EXPECTED formulas + BOUND from `acq_sampler`; PREREG_V3 v3.1 sampler law | allocator that *inverts* the formulas (choose pool to hit targets) — today exposure is only audited post-hoc |
| Pool-validity gate for a synthesized manifest | exposure_contract pre-train PASS/FAIL + exact cap simulation | share-adequacy check (expected draws per capability ≥ floor) — the KAEJ1 zero-AR failure is invisible to it |
| Retention signal | transfer_matrix retention pivot (`paired_delta_per`, `worst_backward_delta`) | segment-class attribution of ΔPER (exists only as AR confusion counters, `ar_confusion_v2.json`, not as a tool output) |
| Draws accounting | trainer `acq_sampler` state + exposure_replay bounds | per-row realised counter dump in production runs (`--realised` path exists; no evidence KAEJ runs emitted it) |

## 2. Case analysis KAEJ1 → KAEJ2AR2 (exact numbers)

### 2.1 Sampler facts (verified in source, not assumed)

`upbn/acquire3.py:720-729` `draw(name, pool, n)`: epoch sampler — reshuffles
the whole pool when exhausted (`passes` increments), takes rows sequentially
without replacement within a pass. `upbn/acquire3.py:820-826` `draw_replay(n)`:
if `replay_stratified` is False (KAEJ runs: PREREG_V3 v3.1 records
row-uniform, `replay_stratified=False`; the queued entries in
`reviews/20261226_armitigation/ka_armit_entries.json` pass no
`--replay-stratified`) it draws from the single pooled `replay` sampler —
**row-uniform**: every pool row equally likely per draw, language share =
row share. If stratified, it draws languages uniformly then a row within the
language (`replay:<lang>` sub-samplers). Batch composition
(`upbn/acquire3.py:674,834`): `n_donor = int(round(batch_size × donor_share))`;
`--batch-size` default 8 (line 106), KAEJ entries pass no `--batch-size`, and
PREREG_V3 v3.1 states the consequence directly: donor-share .25 → 2 donor +
**6 replay draws/step × 1000 steps = 6000 replay draws** (2000 donor draws
over the 461-row ka donor ≈ 4.34 epochs).

### 2.2 The two arms, number by number

| fact | KAEJ1 (PREREG_V2) | KAEJ2AR2 (PREREG_V3 v3.1) |
|---|---|---|
| Replay pool | `replay_pvdeespt_trim`, 3021 rows over sw/it/cs/pt/de/hi/en/yo/es/xh, **ZERO ar rows** (verified counts, PREREG_V3) | same 3021 + **360 AR train rows** (deterministic stride sample of `ar_train_full_written.jsonl`; overlap audit vs dev panel: filename 0, normalized-text 0, speaker 0; 62 speakers) = 3381 rows; `--replay-languages` adds `ar` |
| Expected AR replay draws | **0** (no rows) | 6000 × 360/3381 ≈ **639** (10.6% of replay draws; ~1.8 epochs over the AR subset) |
| Other languages' expected draws | baseline | ×3021/3381 = **−10.6%** each (fixed 6000 draws reallocated) |
| Donor draws (ka) | 2000 (share .25, 1000 steps) | 2000 (identical) |
| AR retention vs parent (100-item paired) | PER .3132→.3905; **+306 err/3956 ref; paired median dPER +.062** (D250 +.022 →1486 err at D500 +.042; FS0 median 0.000) | PER .3079; **median dPER 0.0000; aggregate −0.0053 (err 1239→1218)**; FS0AR control median 0.0000, aggregate +0.0053 (no masking; flag <−.015 not triggered) |
| ka lab EJ recall (n=16) | .625 (10/16); Δ vs FS0 +.437 (Fisher p=.029) | .562 (9/16) ≥.40 ✓; Δ vs FS0AR +.500 (p=.0059) ✓ |
| ka lab ASP-FA | .077 (2/26) ≤.10 ✓ | **.115 (3/26) >.10 ✗** (+1 token) |
| ka vel EJ recall (n=14) | .500 (7/14) ≥.40 ✓; Δ vs FS0 +.429 (p=.033) | **.357 (5/14) <.40 ✗; Δ +.214 (p=.38) ✗** (−2 tokens) |
| ka vel ASP-FA | .016 (parent .508) | .032 ✓ |
| Collateral PT/DE/ES | median dPER 0 / 0 / 0 at D1000 | medians +.0031 / −.0078 / .0000; aggregates ≤\|.009\|; replay-FA baseline-range; EOS caps 0 |
| Registered verdict | H1 point gates met at D1000 (CI-lo leg open); H2 form NOT TESTED | Mitigation PASS form **NOT MET** (Pareto, pre-registered); no share sweep under this amendment |

AR error decomposition (full counters, `ar_confusion_v2.json`, class sums =
PER totals exactly): excess at D1000 VOWEL +155, STOP +68, PHAR +37, FRIC +18,
UVULAR +13, LIQ +11, NASAL +3, OTHER +3, EMPHATIC 0, INS −2 — broad,
vowel-dominant (half the excess), emphatic realization untouched.

### 2.3 Separating the four candidate effects

- **Donor dose / share — ruled out as the cause of the ka cost.** Donor-share
  (.25), steps (1000), donor manifest (461 rows), parent, seed (23) are
  identical across KAEJ1/KAEJ2AR2; donor draws = 2000 in both. The velar drop
  therefore cannot be a donor-dose reduction. (Dose *does* drive the AR
  damage in KAEJ1: monotone +.022/+.042/+.062 over D250/D500/D1000 with FS0
  flat — that is the interference curve the protection must offset.)
- **Pool-composition / anchoring — confirmed for AR recovery.** AR expected
  draws 0 → ~639 removes the degradation *completely* (median exactly 0.0000;
  aggregate slightly negative), while FS0AR on the same new pool shows no
  improvement (+0.0053) — ruling out both pure continuation drift and
  active-training masking. Protection looks threshold-like at this dose:
  some sufficient anchoring exposure fully offsets D1000 interference.
  Whether the threshold is in draws, frames, or epochs is not separable here
  (see frame-exposure below).
- **Row-share dilution — present, small, and not sufficient alone.** Adding
  360 rows dilutes every non-AR language by −10.6% expected draws. PT/DE/ES
  retention is measurably unaffected (medians ≤ +.0031), so −10.6% dilution
  does not harm *consolidated* capabilities at this scale. It remains a
  candidate contributor for the *frontier* ka acquisition (a capability still
  being learned at D1000 may be more draw-sensitive than retained ones), but
  KAEJ1→KAEJ2AR2 changes dilution and AR anchoring together — the design
  cannot attribute the velar point-drop to either one alone.
- **Gradient competition — indistinguishable from dilution in these two arms.**
  AR rows now occupy ~10.6% of replay gradient steps; whether velar learning
  paid for *fewer non-AR draws* (dilution) or for *AR-gradient interference*
  (competition) is exactly what §4's fixed-dose arm separates.
- **Frame-exposure vs row-exposure — unknown locally, potentially material.**
  The sampler is row-uniform; frames per draw ∝ row duration (post-crop,
  `--max-seconds`). The AR subset's duration distribution and the pool's are
  on the worker (`replay_plusar.jsonl` staging-ka1); no local copy exists
  (§5). If AR rows are longer than the pool mean, AR frame share > 10.6% and
  every other language's frame share drops by more than 10.6%. exposure_replay
  counts segment hits, not frames, and only flags cropping uncertainty.
- **Statistical honesty (binding on §4's design).** The "velar cost" is
  7/14 → 5/14 = −2 tokens (Δ leg p=.38, not significant); the lab ASP-FA
  crossing is 2/26 → 3/26 = +1 token. As *registered point-gate verdicts* the
  Pareto outcome stands (gates are points; PREREG_V3 §Falsifiers anticipated
  it). As an *effect-size claim* ("AR protection costs velar acquisition") it
  is INCONCLUSIVE at n=14–16. The frontier experiment must either enlarge
  token counts or pre-commit to reading point gates as gates, not effects —
  §4 does the latter explicitly and reports Fisher/bootstrap beside points.

**Why zero-AR was invisible before:** exposure_contract passes a pool whose
manifest languages ⊆ resolved `--replay-languages` — the v2 pool satisfied
this with `ar` simply undeclared (PREREG_V2 replay languages list has no
`ar`). The contract checks pool *validity*, never capability *protection*.
Capability-level minima (§3) are the missing check class.

## 3. Scalable capability-based replay formulation

### 3.1 Objects

- **Capabilities** `C`: cells of the atlas universe — (segment | trait |
  combo) × (host) × (context class), optionally × language when the
  capability is language-bound in measurement. Built from
  `capability_atlas` rows/symbolic coverage; each capability carries an
  evidence grade. Only capabilities with a validated measurer
  (`calibrated=true`, atlas MEASURED or an explicit retention diagnostic)
  may enter the critical set — an unmeasured capability gets a floor, never
  a promise (fail-closed, mirroring atlas/contract discipline).
- **Rows** `R`: candidate replay rows from all available manifests, each with
  a hit vector `h_r(c)` (segment/trait hits via exposure_audit2 `scan_row` —
  exactly `exposure_replay.Pool.per_row`), duration `dur_r`, speaker
  `spk_r`, language `lang_r`, EOS-tail flag (row reaches natural stop;
  terminal-context coverage), context classes present.
- **Vulnerability** `v_c ≥ 0`: measured retention fragility of capability c.
  Primary source: paired retention diagnostics decomposed by reference class
  (the `ar_confusion_v2.json` pattern: excess errors by class), falling back
  to language-level paired ΔPER (transfer_matrix retention pivot) spread over
  that language's critical capabilities. FS0-flat evidence sets a *prior*
  floor interaction: a capability that drifts under replay-only continuation
  is vulnerable to drift, not to the donor (different remedy: more replay,
  not donor-side protection). Vulnerability is re-measured per generation;
  it is an input estimate, labelled as such, never a capability verdict.
- **Budgets:** replay draws `D = steps × (batch − round(batch×donor_share))`
  (6000 for the KAEJ recipe at 1000 steps), pool rows `|P| ≤ R_max`
  (`--max-replay-rows`, 4000 in KAEJ), compute `steps × batch`.

### 3.2 Sampler-exposure model (the only law the allocator assumes)

Row-uniform (current KAEJ mode): expected draws carrying capability c under
pool P (row set) —

```
E[draws_c] = D × |{r ∈ P : h_r(c) > 0}| / |P|        (draws with ≥1 hit)
E[hits_c]  = D × Σ_{r∈P} h_r(c) / |P|                (exposure_replay EXPECTED form)
E[frames]  ∝ D × Σ dur_r / |P|  restricted to holders of c (frame proxy; needs dur_r)
```

Stratified mode (available in trainer, unused by KAEJ): per-language draws
are allocated directly (`draw_replay` language-uniform today; a quota
variant is a trainer change and out of scope here). The allocator targets
the row-uniform law; if LAN experiments adopt stratified quotas, replace
`E[draws_c]` accordingly — the greedy skeleton is unchanged.

### 3.3 Objective and constraints

```
minimize   Σ_c v_c · shortfall_c  +  λ · |P|          (cost = pool rows / build cost)
subject to E[draws_c] ≥ m_c        ∀ c ∈ C_critical   (minimum exposure per capability)
           E[hits_c]  ≥ h_c        ∀ c ∈ C_critical   (hit-count floor, where hits matter)
           Σ_{c} m_c ≤ D                              (feasibility identity — fail loud, §3.5)
           ≥ k distinct speakers per language in P    (speaker diversity)
           each critical segment in ≥ 2 context classes in P
           EOS/prosody: pool duration quantiles ≥ parent-pool quantiles;
                        EOS-bearing rows present for every critical language
shortfall_c = max(0, m_c − E[draws_c])  (draws)  [+ analogous hits term]
```

- **Minimum exposure `m_c` calibration.** One measured point anchors the
  scale: AR at D1000 needed ≈639 expected draws/1000 steps (10.6% of replay)
  for full protection, 0 draws gave median dPER +.062, and damage was already
  present at D250 dose (donor-side). `m_c` is therefore set
  vulnerability-proportionally: `m_c = m_base × v_c / v_ref`, with `m_base`
  the protective level for reference vulnerability, to be *measured* by the
  §4 frontier (B1 at ~337 draws locates the midpoint of the AR curve). Until
  §4 reads out, minima are hypotheses with stated provenance, and the
  allocator must emit its assumed `m_c` table beside any pool it builds.
- **EOS/prosody protection is a constraint set, not a loss:** EOS caps are
  gated downstream (≤.02, §4); pool-side, duration-quantile and
  EOS-bearing-row constraints keep the stop head's training distribution
  from silently narrowing when vulnerability-weighted selection favours
  short, dense rows. (Track B oracle S72-09: no threshold-delay headroom
  exists on PT/AR — protection must come from data distribution, which is
  what this constraint guards.)
- **λ·|P| term:** pool rows are not free (manifest build, cache, cap
  simulation in exposure_contract, `--max-replay-rows` interplay). λ trades
  pool size against shortfall; λ=0 recovers pure constraint satisfaction.

### 3.4 Greedy algorithm sketch + complexity

```
POOL ← ∅
repeat:
  r* ← argmin_{r ∉ POOL} [ Σ_c v_c · shortfall_c(POOL ∪ {r}) − shortfall(POOL) ] / cost(r)
  POOL ← POOL ∪ {r*};  retire capabilities with E[draws_c] ≥ m_c from the active shortfall
until all critical minima met or |POOL| = R_max or no improving row
emit: pool manifest + expected-draws report (exposure_replay-compatible labels)
```

- Coverage gain is monotone submodular in the pool under the draws model
  (diminishing returns as `E[draws_c]` approaches `m_c`), so greedy carries
  the standard (1−1/e) approximation for cardinality-constrained monotone
  submodular maximization — cited as a known result, **not** validated on
  real pools here (§6).
- **Complexity:** R rows × C capabilities. Naive rescoring per addition:
  O(B·R·C) for B selected rows. With per-capability running sums and lazy
  greedy (priority queue with stale-gain re-evaluation), practice is
  O(R·C + B·R·avg_hits_per_row); hit matrices are sparse (a row carries a
  handful of critical capabilities), so the R×C dense product is never
  materialized. At KAEJ scale (3381 rows, ~10² capabilities) this is
  milliseconds-to-seconds of CPU — no GPU, no worker needed beyond manifest
  export.
- **Fail-closed infeasibility:** if Σ_active m_c > D, or the candidate row
  set cannot reach some `m_c` even at |P|=R_max, the allocator refuses and
  reports the deficit per capability (same philosophy as
  exposure_contract UNKNOWN→FAIL). It never silently dilutes minima.

### 3.5 Why this scales sublinearly toward 30–100 languages

Pool size must grow with the number of *critical capabilities*, not with
the number of *languages*:

1. **Trait/segment sharing (rows are multi-capability).** A row protects
   every capability it carries. Languages share most of the phonetic
   inventory (union inventory in `phonetics_v2`); a new language adds
   typically a small set of *new* critical capabilities (its marked
   contrasts, its vulnerable classes), and rows covering them usually
   already exist for other languages. Marginal rows per added language
   decline as the shared core saturates coverage.
2. **Vulnerability-weighted floors.** Consolidated capabilities (paired
   ΔPER ≈ 0 at probe doses, FS0-flat) receive only the maintenance floor
   `m_min` (small constant), not a per-language share. Budget identity
   `Σ_c m_c ≤ D` binds only through the *vulnerable* set; adding a language
   whose capabilities are all consolidated adds ≈ |C_new| × m_min, which
   can be absorbed by raising D (steps) sublinearly or by retirement (3).
3. **Capability retirement when consolidated.** A capability that is
   MEASURED-retained across two successive generations *and* survives a
   probe-dose donor challenge (the FS0/donor paired pattern of §2) retires
   to `m_min`. Retirement is evidence-gated (atlas grades + retention
   pivot), reversible if a later diagnostic re-flags it, and recorded —
   the pool is a *derived* artifact with a receipt, never a silent shrink.
4. **Draws are the budget, rows are not.** Under row-uniform sampling the
   binding resource is D (6000/step-budget). Adding languages adds
   candidate rows but does not multiply draws; the allocator spends draws
   where vulnerability is. Contrast with the implicit current policy
   (pool = everything, shares ∝ rows): at 100 languages row-proportional
   shares give a small language ~1% of draws regardless of vulnerability —
   precisely the zero-AR failure mode generalized.
5. **Honest limit:** if the vulnerable set grows so Σ m_c > D at the
   authorised steps, the allocator reports infeasible; the remedies are
   more steps (compute), higher floors' evidence (retirement), or fewer
   simultaneous donors (sequential generations with replay) — a design
   decision for the preregistration, never an allocator silent choice.

## 4. Share × dose frontier experiment (next LAN window, preregistration-ready)

Design rule carried from PLAN §13.32: intermediate AR share / protected
extension, pre-registered before queueing, gates copied from PREREG_V2/V3.1
**forms unchanged** (point gates; the cluster-bootstrap CI-lo leg remains
open exactly as in V2/V3.1 — reported beside points, never substituted).
Parent, recipe, donor manifest, seed (23) identical to KAEJ1/KAEJ2AR2:
`SEQSTEP5D3AAR-S23/checkpoint_003000.pt` EMA, VELDIST8, scope joint,
twin-weight 0, anchor-vel 1.0, anchor-eos .01, flow-batch-multiplier 4,
`--max-replay-rows 4000`, saves 100/250/500/1000 (+1600 on extended arms;
constant-LR caveat as PREREG_V2). Every new donor arm is paired with an
FS0-analog (donor-share 0) at matched steps/pool — the V2/V3 control
discipline. Existing cells are reused, not retrained: KAEJ1-D1000
(AR 0 draws, donor 2000), KAEJ2AR2-D1000 (AR ~639, donor 2000),
KAEJ1FS0/KAEJ2FS0AR controls.

### 4.1 Arms (staged; stop rules §4.3)

| arm | pool | steps | donor draws | expected AR draws | new trainings |
|---|---|---|---|---|---|
| B1 | v2 3021 + **180** AR rows (=3201) | 1000 | 2000 | 6000×180/3201 ≈ **337** | donor + FS0 |
| B2 | same 3201 | **1600** | 3200 | 9600×180/3201 ≈ **540** | donor + FS0 |
| B3 | v2 3021 + **360** AR rows (=3381) | **1600** | 3200 | 9600×360/3381 ≈ **1022** | donor + FS0 |

Separations built in: B1 vs KAEJ2AR2 isolates **share at fixed dose** (337 vs
639 AR draws, donor 2000 both). B2 vs KAEJ2AR2 isolates **dose at ~similar
absolute AR draws** (540 vs 639) with donor 3200 vs 2000. B2 vs B3 isolates
**AR share at fixed donor dose 3200** (540 vs 1022 draws; 5.6% vs 10.6% of
replay). The 180-row subset must be stride-subsampled from the same audited
AR train file with a fresh overlap receipt (filename/text/speaker vs dev
panel + ar500, as PREREG_V3 v3.1) and exposure_contract pre-train PASS before
queueing.

### 4.2 Gates (copied forms, D-primary checkpoint = final step; intermediate saves diagnostic)

- **AR leg (V3.1):** paired median dPER vs parent ≤ +.01 AND vs FS0 ≤ +.01
  AND aggregate dPER (err/ref) vs parent ≤ +.015. FS0 vs parent < −.015
  flags masking → verdict INCONCLUSIVE unless donor-vs-FS0 ≤ +.01 also holds.
- **ka H1 leg (V2/V3.1):** lab+vel EJ recall ≥ .40 each AND Δ vs FS0 ≥ +.30
  points (CI-lo ≥ +.20 leg still open, reported not gated), generation
  ASP-FA ≤ .10, VOI-FA ≤ .10, alignment coverage ≥ .50 with Manski bounds.
- **Collateral (V3.1):** PT100/DE100/ES100 paired median dPER ≤ +.01 each +
  replay-FA on PT/DE/ES; EOS cap rate ≤ .02 and duration-ratio median within
  ±.05 of parent on AR and ka panels.
- **STOP-harm (V2):** EOS-guardrail breach at step 500 → no extension, no
  further arms in that stage.
- **Partial/Pareto (V3.1):** AR dPER in (+.01, +.03] with ka pass, or either
  leg failing at any donor dose → Pareto report, no promotion language, no
  intra-amendment sweep.

### 4.3 Adaptive staging and what each outcome distinguishes

**Stage 1 — B1 pair (~1.5 GPU-h).**
- AR ✓, ka ✓ → protection threshold ≤337 draws at donor 2000: operating
  point exists at half share; §3 allocator takes m_AR ∈ [337, 639] bracket.
  **Stop; B2/B3 not run.** Distinguishes cheap-share protection from the
  KAEJ2 point-drop being noise/high-share cost.
- AR ✓, ka vel ✗ → share axis exhausted for acquisition; dose binding →
  run Stage 2a (B2).
- AR ✗ → threshold ∈ (337, 639] at donor 2000 → run Stage 2a (B2 tests
  whether 540 draws protect at the higher donor dose 3200).

**Stage 2a — B2 pair (~2.2 GPU-h; donor 3200, AR ~540).**
- ka ✓, AR ✓ → extended dose compensates at moderate share ("protected
  extension" of PLAN §13.32 realized). **Stop; B3 not run** unless the
  preregistration pre-commits B3 as ratio confirmatory (recommended: run
  only if B2 passes, as the m_c ∝ donor-dose test).
- ka ✗, AR ✓ → run Stage 2b (B3): at fixed donor 3200, AR 540→1022.
- AR ✗ → required AR draws scale with donor dose (interference ∝ dose,
  S72-07 curve) → B3 preserves the KAEJ2 ratio 639/2000 ≈ 1022/3200 ≈ 1:3.1.

**Stage 2b — B3 pair (~2.2 GPU-h; donor 3200, AR ~1022).**
- AR ✓, ka ✓ → ratio-invariant protection + dose-extended acquisition:
  the frontier's operating point is dose extension at fixed AR:donor ratio.
- ka vel worse than B2 at same donor dose → AR share itself costs
  acquisition (gradient competition / dilution at fixed dose): remedy is
  the §3 allocator with stratified quotas or capability-targeted rows
  (fewer, denser AR rows), not more steps.
- ka ✗ at all (share, dose) cells → Pareto persists across the grid:
  close the ka-line dose/share axis; route per PLAN §13.32 (Amharic
  measurer-first prep unchanged; capability-allocator design with
  stratified sampler becomes the next preregistration, not a sweep).

**Envelope:** Stage 1 ≈1.5 GPU-h, Stage 2a ≈2.2, Stage 2b ≈2.2; worst case
≈5.9 GPU-h (1000-step training ≈0.6 GPU-h from PREREG_V3's "2 trainings
~1.2 GPU-h", 1600-step ≈0.96; generations ~0.15 GPU-h/arm from V3's 0.3 for
two arms) against 157.438 GPU-h remaining at the §13.32 close. Estimates are
extrapolations of the V3 envelope, labelled as such (§6). Readouts run on
the worker chain (generation → scoring → readout), SHA-256 verified per
script per repo rule 10; this Mac window queues nothing.

## 5. Prototype status and LAN-window specification

**Local manifest check (this Mac, 2026-12-26):** no usable replay/donor pool
manifest exists locally. `replay_pvdeespt_trim.jsonl`, `replay_plusar.jsonl`,
`ka_donor.jsonl` are absent (only `...receipt.json` stubs under
`reviews/20261221_trackc_review/export/.../20261219_step4prep/`). Local JSONL
manifests are eval splits (e.g. 100-row pt `eval_manifest.jsonl` with fields
`filename, audio, ipa, language, duration, speaker, split, prompt_audio`) —
schema-compatible examples, wrong split/size/language mix for the KAEJ pool.
The exact missing artifacts for a real-data run are the worker staging files:
`staging-ka1/replay_plusar.jsonl` (3381 rows incl. `duration`), the 360-row
AR subsample receipt, and `staging-ka1/ka_donor.jsonl`. Export path: copy (do
not move) those two manifests + run `train/config.json` files to the Mac, or
run the allocator on the worker via `$STAGE/cpu.sh`.

**Synthetic prototype executed here** (stdin Python, no files written; purely
mechanical): 10 candidate rows (3 AR, 7 other), D=600 draws, budget 8 rows,
minima = expected draws carrying ≥1 hit of each critical capability
(AR caps 60 ≈ 10% mirroring 639/6000 ≈ 10.6%; EOS-tail 120; others 20),
vulnerability AR=3.0, EOS=2.0, others 1.0. Greedy picked `ar_01` first
(highest vulnerability-weighted shortfall reduction), then one row per
remaining language (`de_01, en_01, es_01, hi_01, pt_01, sw_01`); final pool
7 rows, all minima met (AR caps 85.7 ≥ 60; EOS 600 ≥ 120). This validates
mechanics and units only — demands/vulnerabilities were illustrative.

**LAN-window implementation spec** (new pure-stdlib tool, e.g.
`experiments/prosody/replay_allocator.py`, sibling pattern to exposure_replay):
- *Inputs:* `--candidates MANIFEST.jsonl` (rows with `filename, audio, ipa|
  phones fields per exposure_audit2.PHONE_FIELDS, language, speaker,
  duration`), repeatable `--pool NAME=FILE` or one combined candidate file;
  `--config train/config.json` (steps/batch_size/donor_share/max_replay_rows/
  replay_languages — same fields exposure_replay consumes);
  `--vulnerability V.json` = `{capability: {vuln, min_draws, min_hits?,
  source}}` with mandatory provenance string per entry;
  `--constraints C.json` = `{speaker_min_per_language, context_classes_min,
  max_pool_rows}` (defaults: speakers ≥4, contexts ≥2 — values echoed in output).
- *Outputs:* `--out-pool POOL.jsonl` (selected rows verbatim, original order
  preserved) + allocation report JSON (`upb-replay-allocation/1`: assumed
  `m_c` table with sources, `expected_draws`/`expected_hits` per capability
  labelled EXPECTED, shortfalls, `feasible` bool, per-language row/draw
  counts, sha256 of candidate file and selected pool). Refuses (exit≠0,
  report still written with `feasible:false` + deficits) on infeasibility.
- *Acceptance:* (a) on the synthetic fixture above, reproduces the greedy
  trace; (b) on `replay_plusar.jsonl` with vulnerability from the §2 AR
  diagnostics, selects a pool whose expected AR draws ≥639 while PT/DE/ES
  expected draws stay ≥ their v2-pool levels minus a declared tolerance —
  or reports infeasible with the binding constraint named; (c) output pool
  passes `exposure_contract.py` pre-train; (d) exposure_replay run on the
  selected pool reproduces the allocator's EXPECTED numbers exactly.
  Until (a)–(d) pass, allocator output is PROVISIONAL per `REVIEW_POLICY.md`.

## 6. NOT verified

1. **Frame share of AR protection.** Row-uniform draws are verified in
   source; frame exposure (duration-weighted, post-crop) of the 360 AR rows
   vs the 3021-row pool is unmeasured locally (manifests on worker, §5).
   Whether the protection threshold lives in draws, frames, or epochs is open.
2. **Effect sizes at n=14–16 tokens.** Velar .500→.357 (−2 tokens, p=.38)
   and lab ASP-FA .077→.115 (+1 token) do not establish a real Pareto cost;
   the frontier (§4) reads point gates as gates. Paired sentence-cluster
   bootstrap CI-lo legs (V2 H1 Δleg) remain unestablished since the screen.
3. **H2 registered form still NOT TESTED** (500-item dual-bulk
   DE/ES/PT/AR/PV conjunctive, AR q|k + ʕ|ħ legs, PV panel outstanding);
   all retention statements here are 100-item diagnostics. Seed-2 discipline
   (H1+H2) unchanged.
4. **Capability-level vulnerability attribution.** Only language-level ΔPER
   and one AR confusion decomposition (vowel-dominant excess) are measured;
   per-segment/per-trait `v_c` for the allocator is a design input to be
   built from those diagnostics, not yet a tool output. Manski bounds over
   the 43% unaligned ka items (coverage .57) remain outstanding.
5. **Allocator properties.** Greedy (1−1/e) is cited theory, unvalidated on
   real pools; the synthetic run (§5) tests mechanics only. Retirement
   criteria (two generations + probe-dose survival) and `m_min` values are
   design proposals with no measured instances yet. Stratified-quota
   allocation is untested (KAEJ ran row-uniform).
6. **Frontier cost estimates.** 1600-step arm GPU-h extrapolate PREREG_V3's
   envelope (0.6 GPU-h per 1000-step training); not measured. Token counts
   at extended doses (coverage ≥.50 assumption) unverified.
7. **EOS/prosody pool constraints** (duration quantiles, EOS-bearing rows)
   are motivated by S72-09's no-headroom oracle, but no pool-side EOS
   retention effect has been measured; caps ≤.02 remains a downstream gate.
8. **Single-seed, single-panel scope everywhere:** seed 23, ka_panel single
   pseudo-speaker, letter-route IPA (not MIT frontend) — inherited from
   V2/V3 ceilings, unchanged by this design. Nothing here promotes,
   publishes, or queues anything.

## 7. Coordinator amendment after Neon review (2026-12-26, binding for LAN window)

Neon High verdict on §4: **HOLD**. Accepted in full; §4 staging is
superseded by this amendment (original text kept for provenance):

1. **Panel enlargement first (Stage 0, CPU).** Point gates at
   n=14-16 tokens have ~1/3 false-branching rates (Neon binomial
   arithmetic: true .45 -> P(<=5/14)=33.7% false fail). Before any
   B-arm training: build enlarged ka panel (target n>=50-80
   alignment-covered EJ tokens per place across contexts/speakers)
   and re-score EXISTING checkpoints (KAEJ1/KAEJ2AR2 dose saves
   100/250/500/1000 + FS0/FS0AR) — fractions of a GPU-h, legacy
   57-item panel kept as historical anchor. This also tests the
   500->1000 slope premise of any 1600-step extension.
2. **Branching logic corrected.** B1 (337 AR draws/2000 donor) and
   B2 (540/3200) share AR:donor ratio 0.1685~0.1688: on B1 AR-fail,
   next is B3 (known-safe ratio 1:3.1 at donor 3200), NOT B2.
   B3 is never run on (ka fail, AR pass) at fixed donor dose
   (dominated cell). B2-pass falsifies the need for 1022 draws;
   B3 after B2-pass only as over-allocation cost check, pre-committed
   or not run. Split B1 AR-fail by ka outcome (ka pass -> threshold
   reading; ka fail -> noise/non-monotonicity reading).
3. **Continuation over retrain.** Under constant LR (verify in
   trainer config: schedule independence from total_steps) +
   resumable optimizer/EMA/RNG state, B2 = 600-step continuation of
   B1 and B3 = 600-step continuation of KAEJ2AR2-D1000, saving
   ~40-60% GPU-h. Verify on worker before queueing; if LR depends
   on total_steps, the confound must be declared and retrains used.
4. **Stratified arm deferred** to next preregistration (zero
   acquire3.py changes for this probe); 180-row repetition confound
   (~3.0 epochs vs 1.8) recorded explicitly.
