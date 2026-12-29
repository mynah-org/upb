You are Helium XHigh, an independent scientific reviewer. Challenge the causal design and historical conclusions below — do not approve by default. Context: UPB TTS. Pilot control arm C0 (500 steps from D3A3000-EMA on unfiltered pool) measured battery trail p90 6.26s, capped 10/188. C2 control arm A0 (same parent/recipe/seed, progress weights 0, on a rebuilt CTC-filtered + D1-trimmed pool) measured p90 3.10s, capped 4/188, trail>2s paired -6.91pp. Nobody knows which factor caused the gain. A LAN design (L0 raw replica / L1 trim-only / L2 filter-only / L3 size-matched; A0 reused) is proposed in C0A0_DIFF.md. A separate audit (PREPROCESS_AUDIT.md) claims a ninth confound: UPB's ramped EMA has parent retention ~1.7e-18 after 500 steps vs upstream constant-0.999's 0.606, so battery 'EMA' checkpoints are effectively recent-raw — cheapest discriminator: evaluate A0-raw.

Confirm in your first line that you received the END OF INPUT marker and how many FILE sections you received. Address specifically: (1) Is the L0/L1/L2 (+contingent L3) design causally sound? What is still confounded (dose/coverage, EMA delivery, optimizer continuation, generation-bundle drift)? (2) Reorder the experiment set by information-per-GPU-hour, including the A0-raw evaluation and the Gate-0 C3 capture audit already planned. (3) Which historical conclusions in these documents are overclaimed or underclaimed? (4) The smallest decisive experiment set and its preregistered falsifiers. (5) Anything that would change the permanent preprocessing contract. Distinguish measured facts from hypotheses; end with a ranked verdict (no GO granted). Read-only review; do not edit anything.


===== FILE: reviews/20261229_h3/C0A0_DIFF.md =====
# C0 vs A0 — exact-difference reconstruction and matched LAN controls (2026-12-29)

Mac-only reconstruction (zero SSH/GPU) from committed receipts, builders and
battery JSONs in `reviews/20261229_night/stage0/`. Parent task: separate the
candidate factors between pilot control C0 (`SEQSTEP6C0-S23`, trail p90
6.26 s, capped 10/188) and C2 control A0 (`N28C2A0-S23`, progress weights 0,
p90 3.10 s, capped 4/188), then design the smallest LAN experiment set that
isolates each factor without changing multiple variables.

**Headline:** C0 and A0 are *not* two runs of one recipe on one pool. They
share parent, steps, seed, batch geometry and readout panel, but A0 trains
on a rebuilt pool that differs from the pilot pool in two measured ways —
target-end trimming (1281 rows) and CTC-alignment row exclusion (1698 rows
rejected) — plus at least two unrecorded ways (pilot donor-pool size and
pilot replay-language flag; see Factors 3–4 gaps). The observed C0→A0
battery gain (trail>2s 40→27/188, −6.91pp paired; recomputed below from the
committed JSONs) is therefore **unattributed**: no existing arm isolates
trimming from filtering. The preregistered intent was that alignment-failed
rows be "excluded from the progress loss only (never from flow/EOS)"
(`SHOOTOUT_PREREG.md`), but the pool builder excludes them from the pool
entirely, so A0's flow/EOS training rows are filtered whether or not the
progress weights are zero.

## 0. The two arms as receipted

| | C0 (pilot control) | A0 (C2 control) |
|---|---|---|
| Parent | D3A3000-EMA: `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`, EMA weights | same checkpoint, `--parent-weights ema` |
| Steps / batch | 500 steps, batch 8, `donor_share 0.25`, `flow_batch_multiplier 4` | 500 steps, batch 8, `donor_share 0.25`, `flow_batch_multiplier 4` |
| EOS supervision | `eos_weight 0.1`, guided off | `eos_weight 0.1`, guided off (default 0), progress/ending weights 0.0 |
| Anchors | `anchor_vel_weight 1.0`, `anchor_eos_weight 0.01`, `anchor_z_weight 0` | identical, plus `--anchor-vel-null-prob 0.0` explicit |
| LR | constant backbone 1e-5, encoder 2e-4 (prereg) | entry passes no LR flags → `acquire3.py` defaults 1e-5 / 2e-4, `lr_min_ratio` default 1.0 (constant) |
| Seed | 23 (train), battery seeds 11+29 | 23 (train), battery seeds 11+29 |
| Trainer revision | r10 / GUIDED10 (20-file pin) | r11 / C2PROG11 (21-file pin) |
| Donor pool | pilot pool = `staging-step4/ar_donor/R1.jsonl` (10074 rows source; subset size **GAP**, Factor 4) | `N28C2POOL/donor_labeled.jsonl`: seeded 4000-row subset of R1 → **2541 kept** (63.5%) |
| Replay pool | `staging-step4/replay_pvdeespt_trim.jsonl` (3021 rows source; language flag **GAP**, Factor 3) | `N28C2POOL/replay_labeled.jsonl`: full 3021 → **2782 kept** (92.1%) |
| Battery | preserve `panel_test8`, EMA, seeds 11+29, 188 gens, STIT `speech_bounds` sha `afe2ca24…` | identical panel/seeds/weights, same STIT sha |
| Result | trail median 0.52 s, p90 6.26 s, capped 10/188 | trail median 0.34 s, p90 3.10 s, capped 4/188 |

Sources: `PILOT_M0_PREREG.md`, `PILOT_RECEIPT.md`, `C2_ARMS_RECEIPT.md`,
`C2POOL_RECEIPT.md`, `C2_READOUT_RECEIPT.md`, `build_c2arm_entries.py`,
`build_pilot_gens.py`, `build_c2_gens.py`. Parent baseline for scale:
D3A3000-EMA itself measures median 0.88 s / p90 6.08 s / capped 11/188
(`PILOT_RECEIPT.md`) — i.e. 500 steps on the pilot pool (C0) barely moves the
tails, while 500 steps on the C2 pool (A0) halves p90. The effect to explain
lives in the pool/trainer delta, not in continuation per se.

Paired C0→A0 recomputed Mac-only from `pilot_battery.json` + `c2_battery.json`
(common keys 188/188, paired by (filename, seed)): trail>2s 40→27 (−6.91pp),
trail>5s 23→12 (−5.85pp), capped 10→4 (−3.19pp), `dur_ratio<0.6` proxy 10→11
(+0.53pp, flat — no premature-stop signal). Per-item trail: A0 better on 107,
worse on 53, tied (±0.01 s) on 28. C0 caps concentrate in `yo` (8/10); A0 caps
4/188 all `yo`. These recomputations are mine; the receipts report only the
within-study paired contrasts (D3−C0, A1−A0), never C0−A0.

## Factor 1 — D1-clean target-end trimming

**What changed (MEASURED).** `build_c2_pool.py` step 2: for every attempted
row it runs STIT `speech_bounds` on the 24 kHz `convert_audio` wav the
trainer will encode; if trailing silence `dur_s − speech_end_s > 0.25 s` it
writes a new wav cut at `speech_end + 0.1 s` and trains on that. **1281 rows
trimmed** (`C2POOL_RECEIPT.md`; 1281/5323 kept = 24.1%, 1281/7021 attempted =
18.2%). The task brief's "0.2 s margin?" is wrong on the receipted numbers:
threshold 0.25 s, retained tail 0.1 s. Rows with trail ≤0.25 s keep their
original file untouched.

**What stayed identical.** Trimming uses the trainer-identical encode path
(24 kHz, `UPB_TRIM_SILENCE` unset in both arms — no trainer-side edge trim in
either). STIT `speech_bounds` sha `afe2ca24…` is the same file hashed in the
pool receipt and both battery JSONs.

**Gaps.** (a) The 1281 trims are not split donor vs replay in any receipt
(the builder keeps one shared counter). (b) The pilot-side trailing-silence
distribution is unrecorded: pilot replay is already the step-4
`replay_pvdeespt_trim.jsonl` (an earlier trim build whose rule is not in
these receipts), while pilot donor R1 rows are presumably untrimmed Common
Voice. How many pilot *training frames* were trailing silence is therefore
unknown Mac-only. (c) Trimmed rows are shorter in latent frames, so at fixed
draws the silence-frame dose per step falls even where the step count is
identical (Factor 4 accounting).

**Evidence strength:** change MEASURED (rule + count); causal effect on
tails INFERRED only — no trimming-only arm exists. Plausible mechanism:
untrimmed rows teach "content complete ⇒ silence continues", directly
feeding free-running hangover; trimming removes exactly those EOS-slot
contexts.

## Factor 2 — CTC-alignment row selection / filtering

**What changed (MEASURED).** Builder steps 4–6 run XLSR CTC forced alignment
(STIT `map_phones` + `viterbi_states`, full target) on every row and reject
the row outright — from the *pool*, not merely from the progress loss — on:
unmapped phones (1666), no speech found (31), Viterbi infeasible (1),
label-length mismatch >1 frame (0). Total rejected 1698/7021 (24.2%). Kept:
donor 2541/4000 (63.5%), replay 2782/3021 (92.1%). Receipt notes "Arabic
inventory gaps dominate donor" rejections, i.e. the donor mix loses
disproportionately its unmapped-phone (hard/atypical-IPA) Arabic rows. Kept
rows additionally carry `progress_remaining` + `acoustic_done` label fields;
A0 ignores them (weights 0, checkpoint has no `progress_heads` key — by
construction, receipted).

**What stayed identical.** For kept rows the audio is the original file
unless Factor-1 trimming fired; IPA/text fields pass through unchanged
(`{**r, "audio": …, labels…}`).

**Deviation worth naming.** `SHOOTOUT_PREREG.md` specifies alignment-failed
rows are "excluded from the progress loss only (never from flow/EOS)" and
that D1-clean hygiene is "held constant, not tested here". The implemented
builder + `C2_ARMS_RECEIPT` ("A0/A1 use identical labeled pools") instead
make filtering a pool-level intervention that A0 fully experiences. So the
C2 shootout's A1−A0 contrast is clean, but any C0−A0 contrast confounds
filtering with trimming.

**Evidence strength:** change MEASURED (itemised reject counts per class);
causal effect INFERRED only.

## Factor 3 — Replay composition (donor/replay mix, languages)

**What stayed identical (MEASURED).** Mix geometry: batch 8 ×
`donor_share 0.25` = 2 donor + 6 replay rows/step in both arms (prereg +
entry agree). Source files are the same: `C2POOL_RECEIPT` states inputs are
"pilot pools (SEQSTEP6C0 config)" — donor `ar_donor/R1.jsonl`, replay
`replay_pvdeespt_trim.jsonl`. A0's entry pins
`--replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt`, `--max-donor-rows 100000`,
`--max-replay-rows 4000`, donor dev manifest `ar_donor/dev.jsonl`, donor
language `ar`.

**What may have changed (GAP — becomes LAN preflight check P1).** The pilot
training entry JSON is not committed in `stage0/` (only the pilot *generation*
builder is; the train entries `SA-N28-TR6C0S23R2R3R5` were queued from the
worker). Two composition facts therefore cannot be verified Mac-only:

1. **Replay-language flag.** If the pilot entry omitted
   `--replay-languages`, the trainer default (`en,it,hi,xh,yo,sw,cs` — the
   SEQ46-01 defect pattern, where DE/ES/PT rows silently never entered
   training) would make pilot replay a 7-language subset while A0 trains on
   10 languages. `PILOT_M0_PREREG` says only "identical to the D3A recipe".
2. **Donor receipt pointer.** A0 uses a derived `UPB_DONOR_RECEIPT`
   (`N28C2POOL/donor_receipt.json`) vs presumably the staging receipt for
   C0. Likely provenance-only, but not proven inert from receipts.

Filtering (Factor 2) also *changes effective composition* even at identical
flags: donor keeps 63.5% (Arabic-gap rows removed) vs replay 92.1%, so the
Arabic donor slice A0 sees is a selected subset of C0's.

**Evidence strength:** mix geometry MEASURED identical; language-set
identity UNRESOLVED (gap). Do not assume Factor 3 is dead until P1 is read.

## Factor 4 — Exposure / dose (rows seen, epochs, steps)

**What stayed identical (MEASURED).** 500 steps × batch 8 = 4000 row draws
in both arms: 1000 donor draws + 3000 replay draws (the arithmetic is stated
in `C2POOL_RECEIPT` for A0 and follows from batch/share in the pilot
prereg). `flow_batch_multiplier 4` both. Sampler (`acquire3.py` `draw()`) is
shuffle-without-replacement passes, reshuffling on exhaustion, in both
revisions.

**What changed (partly INFERRED, pending P1).** Unique-row coverage and
repeat rate differ because pool sizes shrank:

| pool | C0 source size | A0 kept size | 500-step consequence |
|---|---|---|---|
| donor | 4000 (if pilot used the same seeded subset) or 10074 (source full) — **GAP** | 2541 | 1000 draws = 25% unique (vs 39% of A0 pool), or 9.9% if full R1 |
| replay | 3021 | 2782 | 3000 draws: C0 ≈ one pass (99% of pool seen once); A0 = full pass + 218 repeats |

`C2POOL_RECEIPT` describes the donor input as "seeded subset 4000/10074
(seed 23)" under the heading "pilot pools (SEQSTEP6C0 config)", which is
consistent with the pilot having used that same 4000-row subset — but the
receipt does not distinguish "pilot config" from "builder `--n-donor 4000`",
and the builder's `subset()` re-draws with `default_rng(23)`. The pilot
entry's donor manifest/cap is the deciding record (P1). Trimming (Factor 1)
further reduces frames-per-row at fixed draws, so frame-dose is *not*
identical even where draw-dose is — this is intrinsic to the trimming
intervention, to be reported as frames-seen, not controlled away.

**Evidence strength:** draw-dose MEASURED identical; unique-coverage delta
INFERRED conditional on the unresolved donor-subset question.

## Factor 5 — Optimizer continuation (fresh vs resumed, LR schedule)

**What stayed identical (MEASURED at code level).** Both arms are fresh
500-step continuations from the same EMA parent checkpoint (no `--resume` in
the A0 entry; pilot prereg describes the same fresh continuation). A0 passes
no LR flags, so `acquire3.py` defaults apply: backbone 1e-5, encoder 2e-4,
`lr_min_ratio 1.0` ⇒ `lr_factor` is constant after warmup — matching the
pilot prereg's "lr constant (backbone 1e-5, encoder 2e-4)". EMA parent
weights (`--parent-weights ema`) both arms. The r11-only code delta
(`d3b03f7a` + `fd47c191`: progress/ending heads in `objective3.py`/
`acquire3.py`/`train.py`, new `progress_labels.py`) is inert at weights 0 by
construction *and* by test: `acquire3.py` creates the heads parameter group
only `if a.progress_weight > 0 or a.ending_weight > 0`, and
`test_c2_off_is_bit_identical_and_unreported` pins loss value, RNG stream
and telemetry-key absence at weights 0 on a labelled toy world. `C2_ARMS`
receipt confirms A0's checkpoint carries no `progress_heads` and its
telemetry has no C2 terms. Collate still slices label fields when present
(`train.py`), but with no heads nothing consumes them.

**Gaps.** (a) Warmup length is stated in neither receipt (both arms share
`run.sh train` defaults presumably; pilot entry uncommitted). (b) The
bit-identity test is CPU/toy-scale; no GPU 500-step r10-vs-r11 weight-0
equivalence run exists. (c) Whether C0's run restored any optimizer/RNG
state beyond EMA weights is unverifiable Mac-only (entry + `config.json`,
P1). None of these is a *known* difference; all are "not proven identical".

**Evidence strength:** LR/EMA/fresh-start MEASURED from prereg+entry+code;
full numerical equivalence of the two 500-step trajectories INFERRED
(test-pinned at loss level only).

## Factor 6 — Seed / panel / readout differences

**What stayed identical (MEASURED, verified from the committed JSONs).**
Train seed 23 both. Battery: preserve `panel_test8`, EMA weights, seeds
11+29, 188 generations/arm in all of C0/C2/D3/A0/A1; STIT `speech_bounds`
sha256 `afe2ca24…` identical in `pilot_battery.json` and `c2_battery.json`;
paired keys (filename, seed) match 188/188 between C0 and A0 with identical
row schema. Readout endpoints (trail>2s/>5s, capped trace, dur_ratio proxy)
computed by the same `analyze_battery.py` trail definition in both studies.

**What differs (GAP).** Generation entries pin the evaluator bundle to
git HEAD *at builder run time* (`REV_FULL = git rev-parse HEAD` in both
`build_pilot_gens.py` and `build_c2_gens.py`), i.e. different bundle
revisions for the C0 and A0 batteries, each clone-guard-verified against
its training-time encoder. The serving-loop diff between those two HEADs is
not recorded in any receipt (the r11 commits touch trainer files, but the
bundle also carries the evaluator). STIT measurement identity makes a
pure-measurement artifact unlikely; a generation-loop artifact cannot be
excluded Mac-only (preflight P4: diff the two bundle revs'
`eval_upb_native.py`).

**Evidence strength:** panel/seeds/measurement MEASURED identical;
generation-code identity UNRESOLVED (gap), expected small.

## Summary — attribution status

| Factor | Changed? | Identical? | Attribution today |
|---|---|---|---|
| 1 Trimming | YES: 1281 rows cut to speech_end+0.1s (thr 0.25s) | encode path, no trainer trim | MEASURED change, effect INFERRED |
| 2 CTC filtering | YES: 1698 rows removed pre-pool (1666 unmapped) | kept-row text/IPA | MEASURED change, effect INFERRED |
| 3 Replay composition | source files same; language flag & donor subset UNKNOWN | 2+6 mix/step | GAP (P1-instrumentable) |
| 4 Dose | draws identical; coverage/repeats differ via pool shrink; frames/row fall with trimming | 500×8 draws, fbm 4 | draw-dose MEASURED; coverage INFERRED |
| 5 Optimizer | r10→r11 code; inert at w=0 (test-pinned) | parent EMA, lr 1e-5/2e-4 const, fresh | MEASURED (code), GPU equivalence INFERRED |
| 6 Seed/panel/readout | gen bundle rev differs (HEAD-pinned) | seed 23, panel, seeds 11+29, STIT sha | MEASURED identical; gen-code GAP |

The C0→A0 gain (−6.91pp trail>2s) is real as a paired battery fact. Its
cause is currently a three-way confound of Factors 1+2 (+ possibly 3/4),
with 5/6 as smaller uncontrolled residuals. No receipt supports crediting
any single factor.

## Matched LAN controls — smallest isolating set

Design rule: one factor per contrast, everything else byte-identical —
same parent checkpoint, same trainer revision (r11 for all LAN arms, so
Factor 5 is held at the A0 value), same seed 23, same 500 steps / batch 8 /
share 0.25 / fbm 4 / eos 0.1 / anchors, same single pinned generation bundle
rev for every LAN battery (kills the Factor-6 rev drift inside the LAN set),
same preserve panel + seeds 11+29 + readout. Pools are rebuilt CPU-side from
the *identical source rows* (donor R1 seeded-4000 subset, seed 23, exactly as
`build_c2_pool.subset()` draws it; replay full 3021) with one builder switch
flipped per pool variant. Progress/ending weights stay 0 in every LAN arm
(labels, where computed, are ignored — pool identity is the only treatment).

### Pools (2×2 over Factors 1×2, identical source rows)

| Pool | Trim (F1) | CTC filter (F2) | Contents |
|---|---|---|---|
| P_raw | off | off | 4000 donor + 3021 replay, original wavs (pilot-equivalent reconstruction) |
| P_trim | on | off | all 7021 attempted rows; 1281 tails cut to speech_end+0.1s; unmapped rows KEPT (no labels needed) |
| P_filt | off | on | 2541 donor + 2782 replay (the A0 kept-row *identities*), original untrimmed wavs |
| P_both | on | on | = `N28C2POOL` as deployed; hash-verified, **not rebuilt** |

P_trim needs no CTC pass (cheap). P_filt needs the CTC pass but writes no
trimmed wavs. Row-identity lists (kept filenames) for P_filt must hash-match
the deployed `donor_labeled.jsonl`/`replay_labeled.jsonl` filename sets —
that hash check is what licenses reusing A0 as the fourth cell.

### Arms (priority order; stop rules below)

| Arm | Pool | Parent/opts | Status |
|---|---|---|---|
| L0 | P_raw | D3A3000-EMA, r11, seed 23, 500 steps | NEW — C0 replica + linchpin control |
| L1 | P_trim | identical | NEW — isolates Factor 1 (L1−L0) |
| L2 | P_filt | identical | NEW — isolates Factor 2 (L2−L0) |
| A0 | P_both | as deployed (r11 already) | REUSED — fourth cell, no new GPU-h |
| L3 (contingent) | P_raw subsampled to 2541/2782 rows (seed 23, no trim/filter) | identical | NEW only if L2 fires — separates "which rows" from "pool-size/repeat-rate" (Factor 4) |

L0 is not optional: it is the only arm that can detect a Factor-5/6 residual
(r11 trainer or LAN gen-bundle vs historical C0). If L0 does not reproduce
C0, no LAN contrast below it is interpretable until the residual is found.

### Endpoints and preregistered falsifiers (freeze before queueing)

Primary: paired trail>2s rate diff vs L0 (item bootstrap 95% CI, n=188,
same `c2_readout.py` machinery). Secondary: trail>5s, capped, trail
p50/p90. Guardrail: `dur_ratio<0.6` proxy (breach = +2pp with CI>0 rejects
the arm as a clean win, per pilot prereg convention). Reference effect to
decompose: C0→A0 = −6.91pp trail>2s / −3.19pp capped.

- **F5/F6 linchpin:** L0 vs historical C0 paired trail>2s CI must include 0
  (equivalence-minded: point within ±2pp). If excluded → STOP: trainer-rev
  or gen-bundle confound is live; resolve via P1/P4 records before any
  attribution. (Factors 5/6 are thereby tested, not assumed.)
- **Factor 1 (trimming) credited** iff L1−L0 trail>2s point ≤ −3pp (≈half
  the C0→A0 effect) **and** CI excludes 0. **Falsified** iff point > −1pp
  or CI includes 0 with point > −3pp. Intermediate (CI excludes 0, point
  −1…−3pp) = partial contributor, reported as such.
- **Factor 2 (filtering) credited/falsified** symmetrically on L2−L0.
- **Decomposition check:** if exactly one of L1/L2 credits and its point
  estimate captures ≥80% of the L0→A0 gap (A0 battery reused as endpoint),
  the other factor is unnecessary at this dose. If both credit partially
  and their points sum to the A0 gap within CI overlap → additive. If
  neither credits but A0-vs-L0 replicates the gap → interaction or pool
  reconstruction mismatch: halt, audit P_both hashes and P1 config before
  any new arm.
- **Factor 4 follow-up:** only if L2 credits, run L3. L3−L0 ≈ L2−L0 →
  effect is pool-size/repetition, not row selection; L3−L0 ≈ 0 → row
  identity (hard-row removal) is the active ingredient.
- **Factor 3** is settled by preflight P1, not by an arm (see below). If P1
  shows the pilot replay-language set differs from A0's 10-language flag,
  L0/L1/L2 must be built on the *pilot* flag set to remain C0-replicas, and
  language-set becomes a named fourth factor requiring its own single-flag
  arm (replay-languages 10 vs pilot-set on otherwise identical P_raw).

### Preflight checks (CPU/read-only on worker; zero GPU) — run before queueing

- **P1 (decides Factors 3+4 gaps):** read
  `SEQSTEP6C0-S23/train/config.json` (+ queue entry if retained): donor/
  replay manifest paths and row caps, `replay_rows_by_language`,
  `--replay-languages` value, LR/warmup, seed, resume/optimizer fields.
  Also read A0's `config.json` the same way. Any mismatch vs the table in
  §0 must be frozen into the LAN prereg before pools are built.
- **P2:** SHA-256 of deployed `N28C2POOL/{donor,replay}_labeled.jsonl` and
  the trimmed-wav set; LAN P_filt/P_trim builders must reproduce the kept-
  filename sets and the 1281-trim set exactly (report donor/replay split of
  trims and rejects — the split missing from `C2POOL_RECEIPT`).
- **P3:** trailing-silence distribution of pilot source pools (CPU STIT
  pass): frames-of-silence per row, donor vs replay. Quantifies the actual
  Factor-1 dose removed.
- **P4:** diff `eval_upb_native.py` between the pilot-gen bundle rev and the
  C2-gen bundle rev (Factor 6). If non-identical in the generation loop,
  regenerate the LAN batteries for L0 *and* re-read C0 under the LAN bundle
  before comparing across studies.

### GPU-h estimate (precedent-based, not measured for LAN)

Precedent: pilot prereg budgets ~0.25 GPU-h per plain 500-step arm + ~0.3
GPU-h battery generation ≈ 0.55 GPU-h/arm end-to-end (entries carry
`UPB_STAGE_ESTIMATE_H=0.3` each). Three new arms (L0/L1/L2) ≈ **1.7 GPU-h**
(A0 reused free); contingent L3 adds ≈0.55. Pool builds are CPU (`cpu.sh`):
precedent full trim+CTC build took 7997 s wall on dgx1 for 7021 rows;
P_trim (no CTC) should be well under that, P_filt (CTC, no wav writes) close
to it. Do not queue L1/L2 until their pool receipts pass P2 hash checks.

## NOT verified (explicit)

- Pilot train entry JSON, `config.json`, telemetry and pool manifests for
  C0 — absent from the repo; Factors 3/4/5 gaps above stay open until P1.
- Pilot donor pool size (4000-subset vs full 10074) and pilot
  replay-language flag — the two facts that decide whether Factors 3/4 are
  real confounds or dead.
- Donor/replay split of the 1281 trims and of each reject class (receipt
  gives totals + kept counts only).
- Generation-loop identity between pilot-gen and C2-gen bundle revisions
  (Factor 6) — only encoder identity was clone-guard-verified.
- GPU-level r10-vs-r11 weight-0 numerical equivalence (Factor 5) — pinned
  only by a CPU toy test.
- C0−A0 paired CIs quoted here (−6.91pp etc.) are my Mac recomputation from
  the committed battery JSONs, not a receipted readout; bootstrap CI for
  that cross-study contrast was not computed (L0 linchpin supersedes it).
- No worker state was inspected (Mac-only mandate): deployed pool hashes,
  checkpoint identities and queue entries are taken from receipts as written.

## Sources

`reviews/20261229_night/stage0/`: `PILOT_RECEIPT.md`, `PILOT_M0_PREREG.md`,
`C2_ARMS_RECEIPT.md`, `C2POOL_RECEIPT.md`, `C2_READOUT_RECEIPT.md`,
`SHOOTOUT_PREREG.md`, `build_c2_pool.py`, `build_c2arm_entries.py`,
`build_c2smoke_entry.py`, `build_pilot_gens.py`, `build_c2_gens.py`,
`pilot_readout.py`, `c2_readout.py`, `pilot_battery.json`, `c2_battery.json`;
repo code `upbn/acquire3.py`, `upbn/train.py`, `tests/test_objective3.py`
(commits `d3b03f7a`, `fd47c191`, `880739a9`, `a085cb52`).




===== FILE: reviews/20261229_h3/PREPROCESS_AUDIT.md =====
# H3 preprocessing audit — UPB vs Kyutai Pocket TTS target construction

**Date:** 2026-12-29. Mac-only (zero SSH/GPU). **Question:** why did control arm
A0 (plain flow+EOS continuation, no progress loss) improve terminal silence on
the C2 shootout battery (p90 trail 6.26→3.10 s, caps 10→4, per `PLAN.md:2427`
citing S74-29) — and which preprocessing divergences could explain the chronic
5–20 s terminal-silence failure at all?

**Revisions pinned (re-verified this pass unless marked)**

- UPB HEAD `6cc95f15f7c5c7e327163a4575b3049196990566`.
  SHA-256 prefixes: `upbn/train.py 99233a49…`, `upbn/objective3.py ff22e296…`,
  `upbn/acquire3.py 2a2bdb64…`, `upbn/progress_labels.py 36d0c812…`,
  `runtime/cpe/bin/train_cpe_distill.py 0766ec88…`,
  `build_c2_pool.py 65e9ea9a…`.
- Kyutai `kyutai-labs/pocket-tts` `main` @ `cf3c1807c2d78b9776cb99c77f4186665a07041f`
  (clone `/tmp/upb_upstream_main/repo`). Line numbers below were read off this
  clone this pass. v4.0.2 trainer identity is carried from
  `reviews/20261229_night/upstream2/UPSTREAM2_AUDIT.md` §header, not re-derived.
- Fork `dpm63/pocket-tts-timestamped` @ `dd0beb98…`: **not re-read this pass**;
  cited only via the two prior audits.

**Relation to prior audits:** extends `../20261229_night/upstream/UPSTREAM_AUDIT.md`
(D1–D10), `../20261229_night/upstream2/UPSTREAM2_AUDIT.md` (D11, guided-EOS
update) and `../20261229_c3/UPSTREAM_SYNTHESIS.md` without repeating them. New
or sharpened here (P-ids): P2 (D1-clean ≠ Kyutai trim), P3 (pool reselection
confound), P4 (codec rounding), P5 (encode context), P6 (duration drop vs
crop), P8 (prompt construction detail), P9 (EMA ramp arithmetic, sharpens D10),
P10 (continuation semantics). P1=P1 of prior D1 restated with UPB-side primary
lines. Cross-references to D2/D3/D8/D11 (serving stop rule, guided EOS,
teacher-forcing) are pointers only — serving is out of this audit's scope.

**Evidence classes:** MEASURED = in-repo receipt/number, cited not re-run;
code-verified = read in source this pass at the pins above; computed = arithmetic
on code-verified constants (script run this pass, Mac); hypothesis = inference,
named falsifier owed.

## 1. The two pipelines, side by side (code-verified)

| Stage | UPB | Kyutai (`cf3c180`) |
|---|---|---|
| Target audio extent | Whole file as encoded; optional env trim only (P1) | Last aligned word + 0.2 s (`loader.py:109,190-198,211-214,239-246`) |
| Over-long rows | **Dropped** if file > `max_s` (20 s) (`train_cpe_distill.py:165-168`) | **Cropped** to `max_duration_sec` (30 s, `args.py:19`) via `_load_window` min-duration (`loader.py:202,213`) |
| Codec encode | Per row, alone (`train_cpe_distill.py:175`) | Per padded batch (`encode.py:36-41`) |
| Frame count / mask | `n = latents.shape[0]` from encoder output; mask = first `n` (P4) | `frames = int(len·12.5/24000)` floor (`loader.py:408`); mask `< frames` clamped to encoded `T` (`encode.py:39-40`) |
| Batch padding | Zeros to `max(n)+1` — unconditional +1 terminal slot (`train.py:183,187-197`) | Zeros to batch-max samples/frames, **no +1** (`loader.py:403-408`, `encode.py:29`) |
| EOS positive | First invalid slot `n` — every row incl. longest (`train.py:268-272`; `objective3.py:96-102`) | First invalid slot — longest row in batch has **none** (`model.py:124-131`) |
| EOS loss | softplus BCE, mean over shifted mask, weight 0.1 (`train.py:84,272`; `objective3.py:101-102`) | Identical formula/weight (`model.py:130-131,151`; `args.py:177`) |
| Voice prompt (train) | Other utterance, same speaker+lang, first 5.0 s raw, untrimmed (P8) | Same-utterance prefix to a word-boundary cut, cap 5 s + uniform tail trim ≤0.5 s (`loader.py:145-180,207-208,111-119`) |
| Batch duration mix | Random shuffle, no bucketing (`train.py:628-630`; `acquire3.py:793-802`) | Length-sorted pools, `num_bucket_batches=5` (`loader.py:372-382`; `args.py:41`) |
| Fork/continue | Parent **EMA** weights, fresh AdamW, warmup 100 + constant LR (`acquire3.py:80,529,146-147`) | `init_from_use_ema=True` default (`args.py:235`; `builders.py:131-142`) |

The single largest structural fact: **UPB's standard path never looks at where
speech ends inside the file.** Everything else in this audit is second-order
next to that — except for explaining A0 specifically, where three confounds
ride along with the one deliberate change (D1-clean pools).

## 2. Divergence register

### P1 — Terminal silence in targets: whole file (UPB standard) vs last-word+0.2 s (Kyutai) [= prior D1, UPB lines new]

- **UPB:** `cache_audio_rows` (`runtime/cpe/bin/train_cpe_distill.py:162-179`)
  encodes the entire recording. The only end-trim is `trim_edges` (:141-159),
  gated on env `UPB_TRIM_SILENCE="lead,trail"` (20 ms frames, 5%-of-peak RMS);
  unset ⇒ identity. `upbn/train.py:363-365` forbids the env only for
  receipt-backed prosody runs; ordinary `acquire3` runs rely on entry scripts
  leaving it unset (C2POOL_RECEIPT: "UPB_TRIM_SILENCE unset, as in the pilot
  entries"). No word-alignment end exists anywhere in the UPB training path.
- **Kyutai:** `TRAIL_SEC = 0.2` (`training/dataloader/loader.py:109`), applied
  in `_sample` (:190-198, rationale comment :191-194: "12% of utterances carry
  >1s of trailing silence, and training on it teaches the model to emit silence
  instead of EOS"), the no-cut fallback (:211-214) and the latent path
  (`_latent_target_frames`, :239-246). Fallbacks fail long: unaligned last
  spoken word ⇒ keep file end (:130-143, #394); punctuation-only trailing
  words skipped (:140, #397).
- **Intentional or accidental:** Kyutai side deliberately designed (comment is
  a stated causal claim). UPB side: **accidental-by-omission, later made
  explicit** — the env-gated `trim_edges` shows the mechanism was known, but
  default-off and outside the checkpoint contract (recorded as
  `trim_silence_env` in `train.py:443,558` only when resuming `train.py`).
  No UPB code comment states a reason to train on whole files.
- **EOS/duration consequence:** every trailing silent frame is a flow target
  the model must *generate* before EOS can fire; the first-invalid-slot
  positive sits after all of them. The duration prior learned is
  "speech + file's trailing silence," whose variance across files is seconds.
- **Measured evidence:** prior audit (MEASURED): SEQTRIM prevention SUPPORTED
  (caps 5→0 ×3 seeds), cure INCONCLUSIVE; upstream #353 data swap fixed
  end-repeats where stop-loss/threshold/EMA/LR-cooldown did not (#347).
  C2POOL_RECEIPT (MEASURED): 1281/5323 pool rows had >0.25 s trail.
- **Smallest causal test:** matched 500-step continuations from one parent on
  identical row sets, wav files differing only by end-trim (see P2 test);
  read raw trail/caps on the permanent battery, controller OFF.

### P2 — D1-clean trim ≠ Kyutai trim (the A0 treatment, precisely)

- **UPB (A0's actual data):** `build_c2_pool.py:77-87` — STIT `speech_bounds`
  energy estimate; if `dur − speech_end > 0.25 s`, rewrite wav cut at
  `speech_end + 0.1 s`; else keep original file untouched. Labels and the
  trainer then encode *that* wav (:88). Lead silence is never removed.
- **Kyutai:** cut at last-aligned-word end + 0.2 s regardless of trail length
  (no 0.25 s dead-band); end from forced alignment, not energy bounds.
- **Intentional or accidental:** deliberate UPB design (SHOOTOUT_PREREG:
  "the hygiene variable is held constant"), but it is a *different operator*
  than upstream's: (a) dead-band keeps up to 0.25 s of trail on ~76% of rows;
  (b) cut point is energy-based speech_end (+0.1 s), which can clip low-energy
  final consonants the alignment-based cut keeps, or stop earlier/later by
  the bounds estimator's calibration; (c) no unaligned-word fail-long rule —
  rows without detected speech are rejected outright (:78-79).
- **Consequence:** A0 learned "EOS after ≤0.25 s trail, usually ~0.1 s after
  energy-end." That is close enough to Kyutai's 0.2 s to plausibly capture the
  P1 effect; residual dead-band predicts a small remaining trail floor
  (~0.1–0.25 s), not seconds. Cannot explain residual p90 3.10 s alone.
- **Measured evidence:** C2POOL_RECEIPT (MEASURED): 1281 rows trimmed;
  acoustic_done positives median 2.0/row — after trimming, the "content done,
  still sounding" tail is ~2 frames, i.e. the operator does what it claims on
  its own terms.
- **Smallest causal test:** three-way matched continuation on the *same kept
  row set*: (i) original wavs, (ii) D1-clean wavs, (iii) word-aligned
  last+0.2 s wavs. (i)-vs-(ii) isolates the trim; (ii)-vs-(iii) isolates the
  operator. 500 steps each is the established local scale.

### P3 — Pool reselection: A0 trained on a filtered population (new)

- `build_c2_pool.py:98-111` hard-drops rows: unmapped phones, no-speech,
  Viterbi-none, label-length mismatch >1. The labeled pools *are* the training
  manifests for A0/A1 (C2POOL_RECEIPT: "A0/A1 use identical labeled pools").
- **MEASURED (receipt):** kept donor 2541/4000 (63.5%), replay 2782/3021
  (92.1%); rejects dominated by `reject_unmapped` 1666 (Arabic inventory).
  S74-31 (PLAN §13.46) already flags "pool hard-dropped unaligned rows; r12
  adopts mask-not-drop" — for the *progress loss*; the flow/EOS loss also saw
  only kept rows in A0.
- **Intentional or accidental:** accidental side-effect of fail-closed label
  building applied to the manifest itself, not a designed duration filter.
- **Consequence:** A0's duration/content prior is the *kept* subpopulation's:
  rows CTC-alignable with the XLSR inventory, speech-detectable, ≤20 s after
  trim. If rejected rows carry longer tails (plausible: unmapped-phone rows
  are Arabic donor rows, a language with known tail problems), part of A0's
  gain is population shift, not trimming. Duration distribution of kept vs
  rejected was not reported in the receipt.
- **Smallest causal test:** P2's (i)-vs-(ii) on the kept set already separates
  trim from reselection; add (iv) original full pools, same steps/seed. If
  (iv) ≈ parent and (i) ≈ (ii) > (iv), reselection is the active ingredient.
  CPU-only pre-test (no training): compare trail-duration distributions of
  kept vs rejected rows from pool-build logs — if identical, P3's prior
  effect is near zero and the test can be skipped.

### P4 — Codec frame rounding: encoder-padded partial frame (UPB) vs floored frame count (Kyutai)

- **Shared base:** Mimi 12.5 fps (`frame_rate: 12.5`, e.g.
  `pocket_tts/config/english_2026-09_24l.yaml:34`); `frame_size = 24000/12.5 =
  1920` samples (`models/mimi.py:67-69`). `encode_to_latent` pads input to a
  full final window via `pad_for_conv1d(x, frame_size, frame_size)`
  (`mimi.py:115-121`; `modules/conv.py:21-35` — zero-pad at end so the last
  window is full). Frame *t* therefore covers samples `[1920t, 1920t+1920)`,
  frame-start aligned, with the final frame zero-extended.
- **UPB:** encodes the exact wav alone → `n_lat` includes the partial final
  frame (ceil). EOS positive sits at slot `n_lat`, i.e. after a frame that may
  be mostly encoder zero-padding. Prompt likewise: 5.0 s → ceil(120000/1920) =
  63 frames.
- **Kyutai audio path:** batch wav zero-padded to max sample length, encoded
  jointly; mask length `frames = int(len(w)·frame_rate/sample_rate)`
  (`loader.py:408`) **floors** — a 100 ms partial tail frame is encoded but
  masked out of flow and EOS. Prompt frames also floored:
  `max(1, int(n·12.5/24000))` (`loader.py:413-416`) → 62 for 5.0 s. Latent
  path truncates identically: `int(min(…)·frame_rate)` (`loader.py:245`).
- **Intentional or accidental:** both deliberate on their own terms (Kyutai
  floor is an explicit length computation; UPB inherits encoder output shape).
  The *divergence* is unremarked in UPB code — no comment acknowledges the
  extra partial frame.
- **Consequence:** UPB's EOS positive is on average ~0.5 frame (40 ms), at
  most 1 frame (80 ms) later than Kyutai's convention for the same wav, and
  the last flow target can be a frame whose content is ≥50% zero-padding.
  **Magnitude falsifies P4 as a primary cause** of 5–20 s trails: it predicts
  O(0.1 s) shifts. It matters only for sub-100 ms trail accounting and for
  C2 label alignment (below).
- **Label-side rounding (C2 only):** `progress_labels.py:34` groups CTC frames
  (50 fps assumed, ratio 4) with `ceil(len/4)` latent frames; `fit_len`
  (`build_c2_pool.py:64-68`) truncates or last-value-pads labels to `n_lat`;
  collate tolerates ±1 and slices (`train.py:209-213`). `remaining_fraction`
  is frame-start (:51-58: phones consumed in frames < t), matching causal
  `z[t]`; `acoustic_done[t] = 1 iff t ≥ ceil(end_s/0.08)` (:112-113) is also
  frame-start. Both conventions are internally correct; the ±1 slack absorbs
  the P4 rounding difference between builder-side and trainer-side encodes
  (they are the same wav, so in practice exact).
- **Smallest causal test:** none needed for the failure question (magnitude).
  For completeness: recount EOS-positive slot minus `speech_end/0.08` over a
  pool under both conventions on CPU; expected difference ≤1 frame.

### P5 — Encode context: per-row (UPB) vs zero-padded batch (Kyutai)

- UPB encodes each wav alone (`train_cpe_distill.py:175-176`), then zero-pads
  latents in collate. Kyutai encodes the zero-padded batch jointly
  (`encode.py:37,41`); the Mimi encoder transformer (`mimi.py:123`) attends
  over pad frames too, so valid-frame latents of short rows are computed in
  the presence of trailing zero frames.
- **Intentional/accidental:** Kyutai structural (batch encode); UPB structural
  (cache per row). Neither documents it.
- **Consequence:** hypothesis-level only: encoder-context leakage could shift
  short-row latents near their ends. UPB's per-row latents are the cleaner
  object (and match single-utterance serving encodes). Direction, if any,
  favours UPB; cannot explain UPB trails.
- **Smallest causal test:** CPU encode of one short wav alone vs in a padded
  batch with a long row; max latent difference on valid frames. Minutes of
  CPU on a worker; no training.

### P6 — Duration handling: drop >20 s (UPB) vs crop at 30 s (Kyutai)

- UPB: `sf.info.duration > max_s` (default 20.0, `train.py:93`,
  `acquire3.py:170`) ⇒ row dropped, counted (`dropped_long` in config,
  `train.py:554-555`). D1-clean trimmed files are re-measured at their new
  duration, so trimming can *rescue* rows into the pool.
- Kyutai: `_load_window(..., min(end−cut, max_duration_sec))` crops the
  target at 30 s (`loader.py:202,213`; `args.py:19`) — the row survives with
  its EOS positive at the crop boundary (mid-speech EOS supervision on such
  rows, a known upstream wart, bounded by the 30 s cap).
- **Consequence:** UPB's drop biases the trained duration distribution short
  and removes exactly the longest-tail rows from supervision — wrong direction
  to explain long trails; if anything it should shorten outputs. Its H3
  relevance is interactional: in A0, pool = P3-filtered *and* ≤20 s-after-trim.
- **Smallest causal test:** CPU recount of pool durations before/after trim
  and drops (receipt data + manifests on worker); training test not warranted.

### P7 — Terminal slot and EOS loss weighting (prior D7, quantified)

- UPB collate unconditionally allocates `t_max = max(n)+1` (`train.py:183`);
  the extra slot carries `mask=False`, zero latent, and `shifted` mask makes
  it the EOS positive for **every** row. Kyutai pads to batch-max `T` with no
  +1 (`encode.py:27-29`): the longest row of every batch has no positive and
  its last valid frame is trained as EOS-negative only (`model.py:124-131`).
- Loss formula and weight are byte-identical in effect: softplus BCE over the
  shifted mask, `eos_weight=0.1` both sides (`objective3.py:96-102` =
  `train.py:268-272` = upstream `model.py:130-131`). Flow loss touches valid
  frames only on both sides (`objective3.py:202-206`; `model.py:133-149`).
- **Consequence:** UPB's convention is strictly more favourable (every row
  teaches one positive). One positive per row diluted over `Σnᵢ + B` shifted
  slots means longer batches-rows have smaller per-row EOS gradient share —
  identical upstream. P7 cannot explain UPB tails nor the A0 gain (constant
  across C0/A0). Listed for completeness; prior audit concurred ("Low").
- **Falsifier:** none owed — direction is wrong for the failure. If a future
  change removed the +1, expect one fewer positive per batch (the max row).

### P8 — Voice prompt construction

- **UPB training:** `assign_independent_prompts` (`train_cpe_distill.py:120-138`)
  picks another recording of the same (language, speaker), deterministic by
  `seed:filename`; rows with no mate are **dropped**. `cache_audio_rows`
  encodes `pwav[..., :5.0 s]` (:171-173) — first 5 s of that file, **no
  `trim_edges` on the prompt** (trim applies to target only, :170, when env
  set), hard cut wherever 5 s lands (mid-word possible), leading silence of
  the prompt file included. Frames: 63 at 5.0 s (P4). `self_prompt` rows keep
  their manifest prompt (:126-128; the prompt≠target guard at
  `train.py:418-420` / `acquire3.py:567-569` still applies).
- **Kyutai training:** prompt is the same utterance's prefix up to a random
  word-boundary cut ≥1 s from both ends (`_choose_cut`, `loader.py:145-180`),
  capped at `max_voice_prompt_sec=5` (`args.py:25`) plus
  `prompt_trim_max_sec` uniform 0..0.5 s tail trim (`loader.py:111-119`;
  default 0.5 at `args.py:31` — code-verified value, plumbing from args into
  the loader not traced this pass). No-alignment fallback: random window of
  the same file (:216-223). Latent path mirrors this in frames (:248-266).
- **Intentional or accidental:** UPB's independent-prompt rule is deliberate
  (anti-copy; `train.py:418-420` hard-fails prompt==target). The untrimmed
  first-5s prompt is unremarked. Kyutai documents the copy-risk rationale
  (`loader.py:150-155`).
- **Consequence for EOS/duration priors:** indirect. A prompt containing
  leading silence or a mid-word cut changes the voice-prefix distribution the
  backbone conditions on; any duration effect would act through general
  conditioning shift, not target structure. Prior audit measured prompt-tail
  effects as small speaker-confounded shifts (STATE receipts) and rated the
  matched 5 s train/serve regime nil (D6). No mechanism here produces
  multi-second *terminal* trails specifically.
- **Smallest causal test:** reuse P5-style probe — battery items re-generated
  with edge-trimmed prompts (serving-side, generation only). Prior audit's
  E-B A/B remains the owed form; not repeated here.

### P9 — EMA semantics: ramped decay (UPB) vs constant 0.999 (Kyutai) [sharpens prior D10]

- **UPB:** `ema_decay_at(step, decay) = min(decay, (1+step)/(10+step))`
  (`train.py:176-177`), used by `EMA.update` (:325-328). At step 1 the decay
  is 0.18 — the shadow jumps 82% toward live weights in one step.
- **Kyutai:** constant `self.decay` every update (`training/checkpointing.py`,
  class `EMA.update`; `args.py:207` default 0.999).
- **Computed this pass (Mac, from the code-verified formula):** parent-weight
  retention in the shadow after N fork steps = Π d(s). UPB ramp: N=100 →
  2.2e-12; N=250 → 7.7e-16; **N=500 → 1.7e-18**; N=1000 → 3.4e-21. Kyutai
  constant: 0.999^500 = **0.606**. Effective averaging window of UPB shadow at
  step 500: `1/(1−d(500)) ≈ 57` steps.
- **Intentional or accidental:** the ramp is a deliberate from-scratch warmup
  (shadow starts at init weights). Its interaction with **short forks** —
  where the delivered "EMA" checkpoint contains essentially none of the
  parent — is undocumented in UPB code. On a fresh `acquire3` fork the shadow
  is cloned from live params loaded from parent EMA (`acquire3.py:529,704`);
  the resume-only restore (:725-726) does not apply. (`train.py` forks do
  restore the parent shadow, :540-541 — the two trainers differ here.)
- **Consequence:** the shootout battery evaluated **A0-EMA** (C2_ARMS_RECEIPT:
  `SA-N28-C2BATT{A0,A1}-EMA`). Under P9, "A0-EMA" ≈ average of roughly the
  last ~57 raw steps of A0 — i.e. close to A0-raw — while the parent reference
  D3A3000-EMA is a long-run average. The C0→A0 comparison therefore conflates
  "500 steps on D1-clean pools" with "delivery switched from long-average to
  recent-average." If the raw trajectory's tail behaviour improved during
  those 500 steps for *any* reason (including P10 continuation), the ramped
  EMA delivers it unattenuated, whereas a constant-0.999 EMA would have kept
  ~61% parent and shown a much smaller gain.
- **Smallest causal test (generation-only, no training):** evaluate A0-**raw**
  on the identical battery. Raw ≈ EMA ⇒ delivery mechanism inert, P9 ruled
  out for H3. Raw ≪ EMA ⇒ P9 is load-bearing and the "EMA" labels in past
  short-fork readouts need reinterpretation. Second probe: replay the ramp
  arithmetic on logged checkpoints is impossible post-hoc (needs per-step
  raw weights) — the raw/EMA battery pair is the cheap discriminator.

### P10 — Continuation semantics: fresh optimizer + warm restart (both arms)

- A0 is a fork (`acquire3`): parent EMA weights loaded (:529), **fresh AdamW**
  (no moment carry-over; resume would restore, :719), LR warmup 100 steps then
  constant (`lr_min_ratio` default 1.0, `acquire3.py:146`; `lr_factor`
  `train.py:165-173`), seed 23 start (:487-489), 500 steps × batch 8.
- Kyutai fine-tuning shares the shape (`init_from_use_ema`, `builders.py:131-142`)
  but nothing forces a 500-step constant-LR restart to be tail-neutral:
  continued training on *any* fixed pool sharpens that pool's duration prior.
- **Consequence:** "plain continuation" is itself an active treatment. C0
  (parent, no extra steps on these pools) vs A0 confounds continuation with
  data. This is the null hypothesis P2/P3 must beat.
- **Smallest causal test:** the P3 test's arm (iv)/(i) — 500 steps on original
  wavs of the same kept rows. If that alone recovers most of the gain, P1/P2
  are not the explanation for H3 (they may still explain the chronic failure).

## 3. What the priors predict, in one paragraph each

**Terminal-silence duration prior.** The flow head learns to emit silence
frames because targets contain them (P1); EOS can only fire after them (P7
slot placement). Trail length in generations should then track the *target
trail distribution* of the training pool: heavy right tail (files with
multi-second trails) ⇒ occasional 5–20 s generated trails and caps when the
sampled trail exceeds `max_frames`. This predicts exactly the observed
signature (p90 seconds-scale, caps, per-language worsening where files trail
more) and predicts P4/P7/P8-scale effects (≤0.1 s, prompt conditioning) are
invisible at this scale. Code-verified structure; the trail-distribution
tracking itself is MEASURED only via SEQTRIM/#353-style interventions cited
in P1, not via a UPB trail-distribution↔generation-trail join (owed, CPU).

**Why A0 improved.** A0 changed three things at once vs C0's history:
trimmed targets (P2, deliberate), filtered population (P3, accidental),
and delivery via ramped-EMA-after-500-fresh-steps (P9+P10, structural).
All three point the same direction (shorter trails). The shootout as run
cannot attribute the gain among them; §4's tests can, cheaply.

## 4. Ranked divergences for the 5–20 s terminal-silence failure

Ranked by plausibility as causes of the *chronic* failure (not the A0 delta),
each with its falsifier. Prior D3 (guided-EOS mismatch) and D8/D11
(teacher-forcing amplification) remain cross-referenced candidates from the
prior audits; they are serving/objective-side, outside this preprocessing
audit's evidence, and are not re-ranked here.

1. **P1 — whole-file targets (no end trim in standard UPB path).**
   Predicts seconds-scale trails tracking pool trail distribution.
   *Falsifier:* matched continuation (P2 test arm i) on original wavs shows
   the same gain as D1-clean (ii) ⇒ P1/P2 not active; or CPU join shows pool
   trail distribution has no >1 s mass while generations trail 5–20 s.
2. **P2-residual — D1-clean dead-band/operator (for the post-A0 residue,
   p90 3.10 s).** Keeps ≤0.25 s trail and cuts on energy-end+0.1 s.
   *Falsifier:* arm (iii) word-aligned +0.2 s shows no further gain over
   (ii) ⇒ operator choice inert, residue lives elsewhere (D3-class).
3. **P9+P10 — EMA-ramp delivery after short fresh-optimizer continuation.**
   Explains delivery/attenuation of gains, not their origin; ranked here
   because it governs every short-fork readout's meaning.
   *Falsifier:* A0-raw battery ≈ A0-EMA battery (generation-only test).
4. **P3 — pool reselection (36.5% of donor dropped, Arabic-heavy).**
   Plausible contributor to yo/Arabic tails specifically.
   *Falsifier:* CPU kept-vs-rejected trail distributions identical, or
   arm (iv) full-pool continuation matches arm (i).
5. **P8 — untrimmed first-5 s independent prompts (leading silence, mid-word
   cut).** Conditioning-side only; no terminal-specific mechanism.
   *Falsifier:* prompt-trimmed regeneration A/B (prior E-B) leaves trails
   unchanged.
6. **P6 — drop->20 s instead of crop.** Biases duration prior *short*;
   wrong direction for tails, listed to close the register.
   *Falsifier:* CPU duration recount shows negligible dropped mass.
7. **P4 — codec partial-frame rounding (≤80 ms).** Ruled out as primary by
   magnitude; relevant only to label/EOS slot accounting at frame precision.
   *Falsifier:* recount shows >1 frame systematic offset (would indict the
   label builder instead).
8. **P5 — batch-encode context leakage (Kyutai-side wart, absent UPB).**
   Wrong direction; UPB is the clean side.
   *Falsifier:* CPU encode probe shows zero valid-frame difference.
9. **P7 — missing +1 slot / longest-row-no-positive (Kyutai-side).**
   UPB already favourable; constant across arms.
   *Falsifier:* none owed (direction wrong); removing UPB's +1 is predicted
   to slightly worsen EOS supervision, testable if ever proposed.

**A0-gain sub-ranking (why the control improved):** P2 (deliberate trim) >
P10 (plain continuation) ≈ P9 (delivery) > P3 (reselection). The P2/P3 test
arms (i)/(ii)/(iv) plus the A0-raw generation test jointly discriminate all
four at a cost of two 500-step continuations and one battery generation —
within established local scales, GPU work for the coordinator to queue.

## 5. NOT verified

1. **Worker-side facts:** vendored pocket-tts tree identity/hash on DGX,
   foundation Mimi config actually loaded there (`frame_rate=12.5` verified
   only in upstream yamls + the ratio-4 assumption in `progress_labels.py:6-8`;
   CTC 50 fps from the wav2vec2 stride was not re-measured), pool manifests'
   trail distributions, A0/A1 checkpoint payloads. All Mac-only scope.
2. **A0 battery numbers** (p90 6.26→3.10 s, caps 10→4): taken from
   `PLAN.md:2427` / STATE S74-29 summary; battery JSONs not re-analyzed here.
3. **SEQTRIM primary receipt** not re-read this pass; cited as MEASURED via
   UPSTREAM2_AUDIT §3.3. No UPB trail-distribution ↔ generation-trail join
   exists in evidence read here.
4. **Kyutai plumbing:** `prompt_trim_max_sec` args→loader wiring (value read
   at `args.py:31`, call chain not traced); `training/train.py` EMA update
   cadence beyond grep hits (:315-316); RL/distill rows carried from prior
   audits, not re-read (out of preprocessing scope).
5. **STIT `speech_bounds` calibration** on these pools (energy-end bias vs
   word alignment) — the P2 operator question is empirical and unmeasured.
6. **Serving-side prompt prep** (Kyutai `end_on_pause` vs UPB raw prompt at
   serve time): only spot-checked via `factorial_branch_gen.py` prompt
   capture (:298-309); full serving parity is prior-audit D5 territory.
7. **Fork mechanism** (`dd0beb98`): not re-cloned or re-read this pass.

*Ownership: this file only. No other files written; no SSH/GPU; no commit.*


===== FILE: reviews/20261229_h3/SILENCE_PRIOR.md =====
# H3 silence-prior analysis — do training targets teach pathological duration/silence? (2026-12-29)

Role: silence-prior analyst. Mac-only quantitative analysis; zero SSH/GPU,
no model loads, no waveform measurement. All computed numbers below come
from `analysis_c.py` (this directory, pure stdlib) run over local JSON;
receipt numbers are quoted from `C2POOL_RECEIPT.md`; code claims cite
`upbn/train.py`, `upbn/progress_labels.py`,
`runtime/cpe/bin/train_cpe_distill.py` (`cache_audio_rows`/`trim_edges`),
and `reviews/20261229_night/stage0/build_c2_pool.py`.

**Verdict in one paragraph.** The strong form of the hypothesis —
"targets systematically place EOS many frames after acoustic end, teaching
a high P(silence) at completion" — is **refuted for the D1-clean C2 labeled
pools** (MEASURED: acoustic-done gap mean 1.59–1.69 frames, trails bounded
≤0.25 s by construction) and **bounded but not fully measurable for ordinary
training targets** (MEASURED bound: ≥81.8% of pilot-pool attempts had STIT
trailing silence ≤0.25 s, i.e. EOS gap ≤4 frames; the remaining ≤18.2%
kept their full tails in ordinary training and their gap distribution is
BLOCKED-LAN). Batch padding is **refuted** as a silence teacher (code:
masked out of both losses). The live mechanism that survives is narrower:
ordinary targets retain trailing-silence *latents as flow targets* plus a
1:~70–97 EOS-positive prevalence inside an EOS loss already downweighted
×0.1, so free-running must traverse trained silence→silence transitions
while a rare, weak EOS signal fires — consistent with the observed
heavy-tailed generated trails (median 0.34 s, mean 1.32 s, 14.4% >2 s,
capped traces), but local evidence does **not** prove causation, and the
median generated trail already exceeds the ≤0.25 s median bound of the
training pools, which a pure "copy the target histogram" story cannot
explain.

## Hypothesis chain under test

- **L1 (targets contain trailing silence):** after `speech_end`, target
  wav/latents continue with silence frames before the sequence ends.
- **L2 (EOS sits late):** the `is_eos` positive sits `gap = n − t0` frames
  after the first acoustic-done frame (`t0 = ceil(speech_end/0.08)`), so
  the model must generate `gap` silence latents before EOS is correct.
- **L3 (learned bailout):** free-running generation therefore learns
  P(silence) high at completion and, when EOS does not fire on time,
  iterates silence latents to the frame cap instead of stopping.

Each link is judged separately below. MEASURED = computed/quoted with
denominator; PROXY = panel recordings (not training rows); SIMULATED =
code structure + empirical durations; HYPOTHESIS = mechanism inference.

## 1. What the training code actually does (MEASURED from source)

### 1.1 Ordinary targets: no edge trim unless the env says so

- `cache_audio_rows` (`train_cpe_distill.py:162-179`) reads each row's wav,
  drops rows with `duration > max_s` (default `--max-seconds 20.0`,
  `train.py:93`), converts to 24 kHz, calls `trim_edges`, encodes targets
  with Mimi (`encode_to_latent`), and encodes the prompt truncated to its
  first `prompt_s` seconds (default 5.0 s).
- `trim_edges` (`train_cpe_distill.py:141-159`): if `UPB_TRIM_SILENCE` is
  unset/empty it returns the wav **unchanged**. If set to `"lead_s,trail_s"`
  it cuts to `[first_active_frame − lead, last_active_frame + trail]` using
  20 ms energy frames at 5% of peak RMS.
- `train.py:363-365` records `trim_silence_env` in the checkpoint and
  **requires it unset** for the receipt-backed prosody recipe. The C2 pool
  builder states the pilot entries ran with it unset
  (`build_c2_pool.py:5-6`: "no edge trim"). **Therefore ordinary pilot/
  lineage targets retain their pools' natural lead and trail silence in
  full** (bounded only by the 20 s duration filter). Whether any given
  historical run set the env is checkpoint-recorded but not locally
  readable for the D3A3000 parent — see BLOCKED-LAN.

### 1.2 C2 labeled pools: D1 retrim bounds the tail (MEASURED)

`build_c2_pool.py:77-87,112-113`: STIT `speech_bounds.measure` on the exact
24 kHz wav; if `duration − speech_end_s_est > 0.25 s`, the wav is rewritten
trimmed to `speech_end + 0.1 s` and that trimmed wav is what gets encoded
and labeled. `acoustic_done[t] = 1 iff t ≥ ceil(speech_end_s/0.08)`
(frame-start, 12.5 fps). Receipt (`C2POOL_RECEIPT.md:14-25`):

- attempted 7021 (donor 4000 seed-23 subset + replay 3021), kept 5323
  (donor 2541/4000 = 63.5%, replay 2782/3021 = 92.1%; kept rate 75.8%);
- `trimmed_tail = 1281` rows retrimmed, hence **1281/7021 = 18.2% of
  attempts (1281/6990 ≈ 18.3% of speech-found attempts) had STIT trailing
  silence >0.25 s**; the other ≈81.8% had ≤0.25 s and kept their tail.
  The builder increments `trimmed_tail` before later unmapped rejects
  (`build_c2_pool.py:82-87` before `:98-99`), so the kept-and-trimmed count
  is ≤1281 and the share of *kept* rows trimmed is ≤24.1% — exact value
  LAN-only. The 18.2% figure itself is exact for attempts.
- `acoustic_done` positives **after** D1: donor mean 1.59, median 2.0,
  94.1% of 2541 rows ≥1; replay mean 1.69, median 2.0, 96.4% of 2782 rows
  ≥1. Implied mean post-D1 trail ≈ 1.59×0.08 = 0.127 s (donor) /
  0.135 s (replay), ±1 frame rounding. By construction every kept C2 row
  has trail ≤0.25 s (gap ≤4 frames incl. rounding; retrimmed rows exactly
  0.1 s → gap 1–2 frames).

### 1.3 Collate, padding, and the EOS slot (MEASURED from source)

- `collate` (`train.py:180-220`): `t_max = max_n + 1` — exactly **one
  terminal EOS slot** per batch-length grid beyond the longest row.
  Latents are zero-padded to `t_max`; `mask` is True only on real latents
  `t < n_i`. C2 labels are sliced to real frames only (`:202-213`), with
  the EOS slot and padding masked out of progress/ending supervision.
- Flow loss (`train.py:273-277`): computed **only on `mask`True frames**
  (`sel_z, target = z[mask], normalized[mask]`). Zero padding never
  appears as a flow target.
- EOS loss (`train.py:267-272`): `shifted[t] = mask[t−1]`,
  `is_eos = ~mask` (first slot forced False). Per row this yields exactly
  **1 positive** (at `t = n_i`, the EOS slot, predicted from history
  through the last real latent) and `n_i` negatives (`t = 0..n_i−1`);
  every padding slot beyond that row's EOS slot has `shifted = False`
  and contributes nothing. Loss = mean BCE-style softplus over shifted
  slots, added as `total = flow + eos_weight × eos` with
  **`eos_weight = 0.1` default** (`train.py:84,250`). The same structure
  is duplicated in `upbn/objective3.py` (`_eos_loss`), including guided/
  anchor variants; C2 progress/ending losses there are masked to real
  frames (`progress_mask & mask`) and the heads had **no stop authority**
  in the shootout (`SHOOTOUT_PREREG.md:69-71`, via `C2_FORENSIC.md` Q3).

Consequences, stated plainly:

- **Padding fraction does not teach silence.** SIMULATED from diag78
  reference durations (`n = round(duration×12.5)`, 20,000 random batches):
  mean masked-padding ≈24.6% of the padded grid at batch 8 and ≈24.8% at
  batch 16, EOS slots ≈0.79% — but both losses exclude padding (flow by
  `mask`, EOS by `shifted`), and causal attention means post-EOS padding
  cannot affect any loss position at or before the row's EOS slot. The
  exact training padding fraction needs pool durations + the sampler
  (BLOCKED-LAN); the simulation only shows padding is large *and inert*.
- **Trailing-silence latents DO teach silence** in ordinary training:
  trail frames have `mask=True`, so Mimi silence latents are flow targets
  the model is trained to generate, and the EOS positive sits after them.

### 1.4 Frame rounding at 12.5 fps (MEASURED bound + panel computation)

Latent frame = 0.08 s. `t0 = ceil(end/0.08)` starts `acoustic_done` at the
first frame-start ≥ speech_end, overshooting the true end by
`ceil(end/0.08)×0.08 − end ∈ [0, 0.08)` — at most one frame late, mean
+0.04 s under uniform fractional parts (panel computation: mean overshoot
0.0335 s, max 0.075 s, n=78 fallback ends). Done-count for trail τ is
`ceil((end+τ)/0.08) − ceil(end/0.08) = τ/0.08 ± 1 frame`. Rounding is
therefore ±1 frame noise on the EOS gap: material relative to the C2
ending lane (median 2 frames) but **incapable of producing multi-second
trails**. Progress labels (`progress_labels.py:7-9,51-58`) hold remaining
constant over blank/silence frames — silence consumes nothing — with

===== FILE: reviews/20261229_h3/ARABIC_ITALIAN_PREPROCESS.md =====
# Arabic pronunciation / Italian expressive timing vs preprocessing — hypothesis audit (2026-12-29, Mac-local)

Role: arabic-italian analyst. Scope: whether UPB audio preprocessing or temporal
supervision could plausibly contribute to (a) Arabic pronunciation infidelity and
(b) Italian expressive (tense/angry) impressions. Zero SSH, zero GPU, read-only
except this file. The frozen packs were not modified; the listening zip was
listed only (`unzip -l`, 566 files, 136,436,763 B — corroborates
`ARABIC_AUDIT.md` §1.3).

Evidence classes used below: **MEASURED** (recomputed locally in this audit),
**CODE** (read in source, cited by file:line), **RECEIPT** (worker-side fact
taken from a dated receipt), **SPECULATION** (plausible mechanism, no local
evidence discriminates it yet), **UNVERIFIED** (decidable only on a worker).
Owner listening notes are qualitative screens, explicitly "not MOS and not
emotion labels" (pack identity) — they motivate hypotheses, they are not
annotations and are never used below as measurements.

Local assets read: `reviews/20261229_c3/ARABIC_AUDIT.md`,
`reviews/20261229_c3/C2_FORENSIC.md`,
`reviews/20261229_night/arabic/{AR_RECEIPT,ARABIC_EVAL_RECEIPT,SEC_D_RECEIPT}.md`
and both `ar_*_floor.json`,
`reviews/20261229_night/stage0/build_c2_pool.py` + `C2POOL_RECEIPT.md`,
`reviews/20261227_gallery_lan/evidence/{diag_base78.jsonl,expressive_meta.json}`,
`~/Downloads/UPB_diagnostics_internal_20261227/{manifest.json,QC_REPORT.json,audio/}`
(64 files), source in `upbn/` (`train.py`, `train_repa.py`, `objective3.py`,
`progress_labels.py`), the local runtime trainer copy
`runtime/cpe/bin/train_cpe_distill.py`, and the canonical gallery generator
`experiments/prosody/listening_gallery.py`.

## 0. Three hypotheses, kept separate — different signatures, different tests

| Hypothesis | Observable signature if true | Deciding instrument | Status of current evidence |
|---|---|---|---|
| **H-PRON** Arabic segmental infidelity (emphatic/pharyngeal/uvular identity, length/gemination) | Human forced-choice emphatic identification below reference level, twin false-alarm controlled; spread present/absent judged separately | Blinded Arabic-competent listening (owner ARZH pack). **No recogniser is ground truth for ˤ classes** (`ARABIC_AUDIT.md` §2.5; `ARABIC_EVAL_RECEIPT.md`) | INCONCLUSIVE by instrument: emphatics unevaluable on GEN and REF alike (16 instances, `ar_*_floor.json`); representable classes at reference level except a 2-instance uvular anecdote (see §2). Frontend attribution 0/10 complete (§2, competitor hypothesis H-FRONT, not preprocessing) |
| **H-EXPR** Italian expressive timing/voice impression (rushed, tense, aggressive) | Faster rate + shorter/fewer pauses + narrower F0 range on matched prompt-rate conditions, plus blind tense ratings moving with them | Verified slow/fast prompt A/B (prompt word-rate from transcript+alignment) + acoustic endpoints + blind ratings | DESCRIPTIVE ONLY: generations are faster with less pause than references (MEASURED, §3), but the fast/slow manipulation is not encoded in the manifest (`ARABIC_AUDIT.md` §4.2), references are ≈10 s-capped, and prompts are fast in absolute terms. Cause untested (owner note's own wording) |
| **H-EOS** completion/EOS defects (early stop, long trail, cap) | `hit_max_frames`, trail>2 s, capped rate, terminal omission | Battery endpoints (trail/cap/head-at-stop) | SEPARATE domain. Arabic powered panel: cap 0/32, terminal-silence p50 0.16 s, no >0.5 s trails — "no EOS pathology on this panel" (RECEIPT `AR_RECEIPT.md`). Nothing in H-PRON or H-EXPR may borrow evidence from H-EOS, and vice versa: mid-utterance pause shortening (H-EXPR) is not premature stop, and short Arabic generations (9/10 < reference duration) are not pronunciation evidence |

Competitor hypotheses that are **not** preprocessing and must be controlled
before any preprocessing claim: H-FRONT (unattributable `used_ipa`, 0/10 rows
with complete frontend metadata; 3/6 texts undiacritised so every short vowel /
geminate / emphatic reading was guessed — `ARABIC_AUDIT.md` §§2.1–2.3), prompt
mismatch (≥4/10 Arabic prompt triples internally inconsistent, §2.4 — but
`SEC_D_RECEIPT.md` §d.2 shows serving uses `voice_latents(prompt_audio)` only,
`prompt_ipa` is never an acoustic input, so that defect has no acoustic pathway
in the pinned bundle), and general generation-side rate compression (Arabic and
Italian generations both run faster than references, §2/§3 — a model timing
property, not a preprocessing artefact).

## 1. What preprocessing actually exists (code facts)

Three distinct paths must not be conflated. Only path 1 touches what the
flow-matching model learns to say; path 2 is display-only; path 3 supervises
auxiliary progress/ending heads only.

### Path 1 — trainer audio cache: TARGET rows

`runtime/cpe/bin/train_cpe_distill.py:170` (local runtime copy; deployed
identity vs the pack checkpoint is UNVERIFIED on this Mac — see T0 in §4):

```python
wav = trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
```

i.e. mono mean-downmix → resample to 24 kHz → clamp to ±1 → optional edge trim
→ Mimi encode. Wired identically in `upbn/train.py:483-486` and mirrored in
`reviews/20261229_night/stage0/build_c2_pool.py:76` ("trainer-identical path").
Facts, all CODE:

- **No loudness/RMS normalisation anywhere in training.** No gain stage exists
  in `cache_audio_rows` (`runtime/...:162-179`) or the C2 builder. The only
  level operation is the hard clamp.
- **`trim_edges` touches edges only** (`runtime/...:141-159`): energy in 20 ms
  frames, threshold `max(5% of peak frame RMS, 1e-4)`; keeps `lead` seconds
  before the first active frame and `trail` seconds after the last. It is a
  **no-op unless `UPB_TRIM_SILENCE="lead,trail"` is set** in the environment.
  There is no internal-pause removal code path. `upbn/train.py:363-365` refuses
  the env var for the receipt-backed prosody recipe. Whether it was set for the
  pack checkpoint `SEQSTEP5D3BAR-S23R1/checkpoint_003000.pt` is recorded in
  that checkpoint's config (`trim_silence_env`, checked at `upbn/train.py:443`)
  — UNVERIFIED locally, decidable in minutes on a worker (T0).
- **Prompt rows: head truncation, never tail-kept.** `pwav = pwav[..., :int(prompt_s*24000)]`
  (`runtime/...:172-173`), `prompt_s` default 5.0 s (`upbn/train.py:94`). The
  voice prompt heard in training/serving is the **first** 5 s; a longer prompt
  recording is cut wherever it happens to be at 5.0 s, potentially mid-word.
  Targets are never prompt-trimmed (`docs/SUPERVISED_TRACK.md` §19 states the
  same contract).
- **Duration selection:** rows with `info.duration > max_s` (default 20 s,
  `upbn/train.py:93`) are dropped whole (`runtime/...:166-168`). This is a
  row filter, not a cut.
- **`convert_audio` implementation is not in this checkout** (it lives in the

===== FILE: reviews/20261229_h3/EOS_PREPROCESS_CONTRACT.md =====
# EOS-aware preprocessing contract for UPB acquisitions (permanent)

Date: 2026-12-29. Status: **implemented and regression-tested on the
development machine** (`reviews/20261229_h3/preprocess_contract.py`,
`tests/test_eos_preprocess.py`, 12 passed). Detector calibration on real
worker audio is LAN-pending (see "Enforced now vs LAN-pending" below);
until then, pool receipts produced under this contract are valid
*contract* receipts, not calibrated-detector receipts.

This contract governs how the acoustic end of every training row is
derived, trimmed, framed and recorded in every future UPB acquisition
pool build (Track S donor/replay pools and any Track C pools that train
EOS/progress behaviour). It exists because the C2 shootout showed an
unexplained control-arm gain (C0→A0 p90 trail 6.26 s → 3.10 s) whose
candidate causes include the D1-clean target-end construction itself
(`reviews/20261229_c3/helium/HELIUM_RECONCILIATION.md` §1, §4). The H3
matched control (LAN_PLAN step 5) will attribute the gain; this contract
makes the construction explicit, versioned and machine-checkable in the
meantime, whichever way H3 falls out.

## Rules

### R1 — `speech_end_s` comes from acoustic evidence, never from RMS alone

The end detector must be VAD, forced alignment, VAD+alignment, or STIT
`speech_bounds` (allowed set in the validator). RMS/energy-only ends are
rejected (`RMS_ONLY_DETECTOR`): a low-energy tail is not silence. Energy
diagnostics (`rms_end_s`, `tail_rms_dbfs`) may be recorded per row but
never override VAD/alignment evidence. Rationale: quiet final phones
(fricative codas, devoiced vowels, low-level language tails) sit below
energy thresholds; an energy end trims them and teaches premature EOS —
the exact failure already suspected in replay trimming history
(`FILE 5` energy-guard precedent; `C2_FORENSIC.md` Q3 "quiet finals: not
measured").

### R2 — Terminal silence is bounded: ≤ 0.25 s in the encoded target

`duration_s − speech_end_s ≤ 0.25 s` (`TERMINAL_SILENCE_OVER_BOUND`).
Rationale: 0.25 s is the shipped D1-clean invariant — the C2 pool builder
retrimmed iff trail > 0.25 s, to `speech_end + 0.1 s`
(`build_c2_pool.py:82-87`; `C2POOL_RECEIPT.md:14-16`), so every encoded
C2 row satisfied it. 0.25 s ≈ 3 latent frames: enough post-speech frames
for the terminal EOS slot to be learnable, not enough to teach long
silent tails. When trimming is applied it targets a recorded margin
(recommended **0.2 s**, the upstream target-end margin adopted in
`LAN_PLAN.md` step 5; legacy D1-clean 0.1 s cuts remain admissible under
the bound). A 0.2 s margin guarantees ≥2 purely post-speech frames after
rounding at any phase; 0.1 s guarantees ≥1. The margin actually applied
must be recorded (`trim_margin_s`, `trim_applied`) and the realised
terminal silence must match it within one frame
(`TRIM_MARGIN_MISMATCH`).

### R3 — Nothing inside the speech span is trimmed; internal pauses are preserved

No cut may land before `speech_end_s` (`TRIM_INSIDE_SPEECH` via `cut_s`).
Internal pauses inside `[speech_start_s, speech_end_s]` are preserved
verbatim and listed in `internal_pauses_s`: there is **no pause budget
and no duration cap** — a 3 s breath pause is content structure the
backbone must learn to hold through (progress labels already hold
remaining constant over blanks, `upbn/progress_labels.py`). The validator
checks only structural validity of the pause list
(`INTERNAL_PAUSE_INVALID`: positive durations totalling ≤ the span).

### R4 — Quiet final phones are protected by alignment evidence

When forced-alignment evidence exists, the aligned final-phone end
(`alignment_final_end_s`) must not lie more than half a latent frame
(0.04 s) after `speech_end_s` (`QUIET_FINAL_AT_RISK`). A detector end
that precedes the aligned final phone is presumed to have clipped a
low-energy tail; the row is quarantined for end re-derivation, not
silently trimmed. This is the machine-checkable form of R1.

### R5 — Frame rounding at 12.5 fps is explicit

Latent frame period is 0.08 s. The first frame lying entirely after the
acoustic end ("end frame", frame-start semantics identical to
`build_c2_pool.py:112-113` `acoustic_done` and `progress_labels.py`) is

```
end_frame = ceil(speech_end_s * 12.5 − 1e-9)
```

An end exactly on a boundary maps to that boundary index: end 2.0 s →
frame 25, which covers [2.0, 2.08) and is the first purely post-speech
frame (not 26). Just above the boundary (2.001 s) the straddling frame
25 still contains speech, so end_frame = 26. Declared `end_frame` /
`eos_frame` must equal this value (`END_FRAME_MISMATCH`).
`eos_frame` is defined as that same first post-acoustic-end frame index.
The trainer's terminal EOS slot is index `n_frames` (one past the last
encoded frame); the contract requires `end_frame ≤ n_frames` so the
terminal slot always follows the acoustic end. `n_frames` itself is
checked against `ceil(duration_s * 12.5 − 1e-9)` with the documented
±1 builder/collate tolerance (`N_FRAMES_MISMATCH`).

### R6 — Unaligned rows are masked, never dropped

Rows whose phones cannot be aligned (unmapped/infeasible, e.g. xh clicks,
pt nasals, ar emphatics — `C2_FORENSIC.md` Q7/Q8) stay in the pool with
`progress_mask=False` (`alignment_status` records why). Hard-dropping
them biased the C2 donor pool to 2541/4000 phonetically skewed rows
(`C2POOL_RECEIPT.md:19-21`; `HELIUM_RECONCILIATION.md` §5 adopts
mask-not-drop before any new pool build). The trainer collate already
supports all-False masked rows (`upbn/train.py:199-213`), so no trainer
change is needed. Mask/status inconsistency is a violation
(`MASK_INCONSISTENT`), and the mask must be explicit per row
(`MISSING_PROGRESS_MASK`) — never inferred by absence of labels.

### R7 — Provenance is per-row and complete

Every row records: IPA frontend id + hash (`frontend_id`,

===== END OF INPUT =====
