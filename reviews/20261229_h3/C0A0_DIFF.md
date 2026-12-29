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


