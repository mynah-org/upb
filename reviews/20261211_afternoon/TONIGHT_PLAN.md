# Evening of 2026-12-11: what to read, validate and run, in order

Written on the Mac, off the LAN, before any of today's worker results was read. Nothing below is queued, staged or
installed. Every queue entry mentioned is generated HELD (`experiments/r9/next/make_tonight_entries.py OUT_DIR`).
Budget: ceiling 60 GPU-hours, 33.8 consumed at 09:35 UTC; today's autonomous queue was estimated at about 15.5 h.
**If that estimate holds, about 10-11 h remain: read the budget guard first.** One GPU job per worker; no gate is
bypassed to keep a GPU busy.

## 0. First five minutes

1. Reload the ledger (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, 320 findings; the workers still hold the
   260-finding one). 2. `date -u` on each worker, both queues (`qstat`), `budget_guard.py`, disk (≥ 100 GB reserve).
3. Nothing else is started before part 1 is read.

## 1. Today's autonomous results (read, do not re-run)

| what | where | read with |
|---|---|---|
| Replication of the composition result: hybrid seen / held-out, seeds 2 and 3 (REPH); shuffled and flat controls (REPS) | `summaries/day_20261211/day_final.json`, `zx2_contrasts_all.*` | recall AND twin false alarm per seed, paired differences on common tokens, coverage and missing-token bounds; **the shuffled arms with `NDR01_SHUFFLED_CONTROL.md` open** (seeds 2 and 3 share one parent and one map: acquisition noise only) |
| Second held-out segment sˤ (XSH, XSF) | `sx2_contrasts_all.*` | 42 medial tokens: a same-neighbourhood replication, not generality (ledger NRA-06) |
| Analogical atomic control (0.27), atomic arms | `runs/XZ2/ATOM-*` | with `unk_drift` (part 3) before any sentence about the atomic floor (NR5-04) |
| Cross-voice reuse panels of the hybrid arms | `runs/REUSE/HYBRID-*` | donor cell first; a smaller gap from a worse donor cell is not independence; no verdict without probe drift and speaker similarity (NDR-08) |
| EOS at threshold −3 | `R10-HYBRID-XZ/eval_eosthr_m3` | caps, and truncation by `eos/truncation_check.py`; exploratory |
| Listening laboratory entries, reference retrieval | `R10r-LAB-*` | did they finish; pack `listen_v1` |

Decision after part 1: **3 of 3 hybrid seeds above their controls** → continue with parts 2-4 as written;
**mixed** → report the variance, run part 2 and the causal minimal table, hold UNSH / XQH / XJH for a decision;
**not replicated** → the composition line stops; the EOS line (4c) is independent and can still run.

## 2. Validation of the package completed this morning (unchanged: `../20261211_gap_cycle/VALIDATION_RUNBOOK.md`)

`stage.sh dgx` (now also copies the five new pure test files) → `run_validation_cpu.sh` → the four HELD smokes
`R10v-GAP-BASE / PARITY / CAUSAL / EOSDUMP` (0.85 GPU-h; the causal smoke now runs seven interventions and requires
every touched recording to change). Findings LIR-*, NFR-*, OWN-45, NP2-* move to VERIFIED only with these results.

## 3. Validation of what was written this afternoon (CPU only, after part 2's CPU step)

`run_prep_cpu.sh` on the worker (output `gap_cycle_20261211/runs/PREP`, about 20 CPU-minutes). It runs the new pure
tests there and produces the inputs of part 4. **Paths to confirm before running** (the script fails by name if one
is missing): the parents' training manifest (read from `W2-HYBRID/train/config.json`), the atomic parent and arm
checkpoints (`ATOMP`, `ATOMA`), the existing head-fit tool for part 4c.

| step | what a failure means |
|---|---|
| `unshared_map`, `unshared_parent` | no five unused modifiers, or a tensor differs in the derived parent: the UNSH stage cannot run |
| `map_relational_*`, `map_full_*` (two seeds each, real inventory) | REFUSED is a finding to read (which segments, which check), not a tool failure; the first inventory given is the pretraining corpus |
| `expo_zx`, `expo_zx_dx`, `expo_q` | hits in the PARENTS' corpus, or under another spelling / in the orthography anywhere, forbid a READY holdout |
| `panel_twin_z`, `panel_q` | too few rows or speakers: the holdout gate says INCONCLUSIVE |
| `mod_norms`, `unk_drift_raw` | reading aids: lane against interaction path size; drift of the atomic `<unk>` row |

Not validated by this step, by construction: the shell wrappers `run_iv_panel.sh`, `run_eos_dump.sh` (first GPU use
is their test: run ONE entry of each and read its directory before releasing the rest), `train_parent_map.py`
(only its pure parts are tested; its first use is a 20-step run with `--stop-at`), `eos_fit_adapter.py` with the
real fit tool.

## 4. New experiments (all HELD; release in this order; estimates as the budget guard counts them)

### 4a. Minimal causal table — 0.9 h, worker 1, after `R10v-GAP-CAUSAL` passed
Six interventions on the hybrid zˤ-held-out arm, whole held-out panel: feature removed; the modifier's lane
contribution removed; interaction term off; norm-matched random vector on the token; output vector of the token
replaced by plain z's; neighbours' output vectors replaced.
- **Hypothesis**: the held-out segment is carried by the pharyngeal modifier at the token.
- **Supports**: feature removal brings the marked rate to the plain twin's false-alarm level; the random vector
  does not. **Refutes** (stop 4b, 4d and every new parent): the marked rate stays well above the false-alarm level
  after feature removal — the segment is read from context, not from the modifier.
- **Reading rule**: rates are "judged marked at the expected position" under the intervention, with the unread rate;
  the consonant-identity cells are NOT calibrated yet, so no statement about which consonant is produced.
- Then, only if supported: extended table (1.05 h) and the sufficiency cells on the plain-z panel (1.05 h:
  injection with and without the interaction term against three random seeds and the untouched panel).

### 4b. Unshared-modifier control (stage UNSH) — 2.4 h, worker 1
The hybrid parent, every emphatic re-coded as its true core plus a modifier no other core uses and nothing trained.
Seen arm and zˤ-held-out arm, seed 1, same recipe as `R10-HYBRID-A4K / -XZ`.
- **Supports composition**: held-out at the floor (recall − false alarm not above the parent's, interval included)
  while the seen arm acquires zˤ (as the hybrid seen arm). **Refutes**: held-out clearly above the floor.
  **Inconclusive**: the seen arm does not acquire (an untrained modifier row is not learnt in 1,000 steps).
- Does not decide whether the base must be phonetically true: that is the relational parent (4e).

### 4c. EOS head refit — 1.2 h of dumps on worker 1, then CPU
Dumps of `R10-HYBRID-XZ` and `R10-FLAT-A4K` (Kabyle rows + preservation panel, head silenced), labels by the D1 rule
(`eos_replay.label_item`; needs the recogniser's alignments of the dumped audio: CPU), fit with the EXISTING tool
through `eos_fit_adapter.py`, offline screen against the bias-only baseline on the replay split.
- **Acceptance of the screen** (not of the fix): late + never falls by at least three quarters on the replay split
  with early + empty ≤ 2 % overall and ≤ 5 % per language, and the refit beats the bias shift. Then, and only then:
  derived checkpoints and a free-running confirmation on items in neither split (standard readout: caps, truncation
  check, recall and twin false alarm, preservation) — about 0.6 h per arm, to be queued after the screen is read.
- **Failure reading**: no separation in the state → the cue is not in the backbone state after continuation:
  trimmed-target parents (RV-07) are the next question, not the head.

### 4d. Holdouts that test something else — worker 2
- **XJH (1.2 h)**: zˤ and ðˤ held out together. Recall on the zˤ panel near the single holdout's → interpolation
  from the nearest trained emphatic does not explain the result; a clear drop → it explained part of it.
- **XQH (1.5 h)**: q held out (uvular place and stop manner both trained elsewhere; the modifier lane is not
  involved). Above the parent with a low k false alarm → the factorised core composes too; at the floor → what
  composes is the modifier lane only.
Both need their exposure audit READY-compatible (part 3) and are read with recall AND twin false alarm against the
parent and the seen arm of the same seed.

### 4e. Overnight conditional branches (each needs an owner decision; none is in the generated entries)

| condition | branch | cost |
|---|---|---|
| 4a supports, 4b at the floor, budget extended | **relational parent** (`train_parent_map.py`, map seed 1) on worker 2, then seen + held-out arms; the full parent only if the relational one is near the hybrid | 3.5 h + 2.2 h; full parent +5.5 h |
| the hybrid parent's 4,000-step checkpoint exists | held-out arm from it (0.6 h); if it reproduces the result, the three-way comparison at 4,000 steps | 0.6 h, then about 6 h |
| 4a shows the interaction term carrying or blocking the segment | acquisition with the interaction modules frozen, against the same seed | 1.0 h |
| 4c's screen passes | derived checkpoints + free-running confirmation of two arms | 1.2 h |
| part 1's cross-voice cells still show a donor-host gap AND real host-condition recordings of the contrast exist | measure probe drift and speaker similarity first (CPU); only then a timbre-perturbed donor arm | CPU, then 1.5-2 h |

Total of the generated entries: about 10.2 GPU-h with part 2 — the whole remaining budget on the morning's estimate.
If less remains: 2 → 4a minimal → 4c dumps → 4b, and the rest waits.

## What is NOT to be claimed tonight, whatever the numbers

- That the realised held-out segment is a voiced alveolar fricative (identity not calibrated).
- That "features must be phonetically true" or the contrary (no relational parent exists).
- Equivalence or absence of an effect from an interval that contains zero.
- Cross-voice independence from a smaller donor-host gap.
- That any of this afternoon's tools is VERIFIED before its worker evidence exists.
