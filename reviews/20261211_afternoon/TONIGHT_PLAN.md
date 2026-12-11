# Evening of 2026-12-11: what to read, validate and run, in order

Written on the Mac, off the LAN, before any of today's worker results was read. Nothing below is queued, staged or
installed. Every queue entry mentioned is generated HELD (`experiments/r9/next/make_tonight_entries.py OUT_DIR`).
Budget: ceiling 60 GPU-hours, 33.8 consumed at 09:35 UTC; today's autonomous queue was estimated at about 15.5 h.
**If that estimate holds, about 10-11 h remain: read the budget guard first.** The core of this plan needs about 6.65 h. One GPU job per worker; no gate is
bypassed to keep a GPU busy.

## 0. First five minutes

1. Reload the ledger (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, 346 findings after the third review round; the workers still hold the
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

Decision after part 1 (recall − twin false alarm per seed, false alarm reported beside it; "above" = the paired
interval against the same seed's control excludes zero):
- **3 of 3 hybrid held-out seeds above flat and atomic** → parts 2-4 as written.
- **mixed** → report the variance; run part 2, 4a and 4a-bis only; hold the training stages for a decision.
- **not replicated** → the composition line stops; 4c (EOS) is independent and can still run.
- **sˤ holdout (XSH) fails while zˤ replicates** → the claim narrows to one segment; XJH / XQH gain priority.
- **the analogical atomic control reaches the hybrid level on a seed** → learned rows carry the offset: the hybrid
  advantage is not capacity to compose; read `unk_drift` before anything else.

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

Order changed after the focused final review (`NEON_FOCUSED_FINAL.md`): necessity, then sufficiency, then the two
holdouts and the EOS dumps; the unshared-modifier stage is optional and last. Core: about 6.65 GPU-h with part 2.

### 4a. Necessity: minimal causal table — 0.9 h, worker 1, after `R10v-GAP-CAUSAL` passed
Six interventions on the hybrid zˤ-held-out arm, whole held-out panel: feature removed; the modifier's lane
contribution removed (feature still read by the interaction term); interaction term off; a norm-matched random
vector ADDED to the token with its modifier intact; the token's output vector replaced by plain z's; the
neighbours' output vectors replaced.
- **Necessity supported** when ALL hold: feature removal brings the marked rate to the plain twin's false-alarm
  level AND the unread rate does not rise (a destroyed token also scores "not marked"); the added random vector
  leaves the marked rate near the untouched arm's (the drop is not fragility to any perturbation of that size).
- **Where it sits** (reported, not a pass / fail): lane removal against interaction removal (feature removal wipes
  both); target against neighbours at the output (if replacing the neighbours also collapses the rate, context is
  co-necessary).
- **Refuted** (stop every training stage and every new parent): the marked rate stays well above the false-alarm
  level after feature removal — the segment is read from context, not from the modifier.
- Rates are "judged marked at the expected position" under the intervention; identity is NOT calibrated, so no
  statement about which consonant is produced. Minimal necessity does not license "composition": it licenses 4a-bis.

### 4a-bis. Sufficiency on the plain-z panel — 0.6 h, worker 1
Untouched panel through the launcher (null), the modifier injected on plain z, the same with the interaction term
off, a norm-matched random vector on plain z.
- **Supported**: injection raises the "judged marked" rate on plain z well above the untouched panel and above the
  random vector. **Not supported**: injection ≈ random vector ≈ untouched.
- With and without the interaction term: which path carries it (read with `mod_norms`).

### 4d. Holdouts that test something else — worker 2 trains, worker 1 reads the panels
- **XJH (1.35 h)**: zˤ and ðˤ held out together. Read recall AND z false alarm on the zˤ panel against the single
  holdout's three seeds (one seed here: inside their spread = no evidence of a drop). Scope: with ðˤ gone no VOICED
  OBSTRUENT emphatic is trained (sˤ, tˤ voiceless, rˤ a sonorant), so a drop means "needs a voiced-obstruent
  emphatic neighbour", which is wider than "interpolates from ðˤ".
- **XQH (1.75 h)**: q held out (uvular place and stop manner both trained elsewhere; no modifier involved). First
  the parent and the seen arm on the q panel: if the seen arm does not separate q from k there, INCONCLUSIVE; if the
  PARENT already realises q there, a held-out arm near the parent is not a floor. Then: held-out above the parent
  with a low k false alarm → the factorised core composes too; at the parent's level → what composes is the
  modifier lane only.
Both need their exposure audit (part 3). The trainer's exclusion strips length, so geminates of a held-out segment
are excluded with it (read in `acquire3.py`).

### 4c. EOS head refit — 1.2 h of dumps on worker 1 (after `R10v-GAP-EOSDUMP`), then CPU
Dumps of `R10-HYBRID-XZ` and `R10-FLAT-A4K` (Kabyle rows + preservation panel, up to 60 items per language, head
silenced). Items are split into fit / replay / confirm BY SPEAKER (`eos_fit_adapter.split_of`); labels by the D1
rule (needs the recogniser's alignments of the dumped audio: CPU); fit with the EXISTING tool through the adapter
(both dump directories in one call; L2 fixed at the D1 value before the run; first use is a dry run of the fit tool's
file format); offline screen on the replay split against the bias-only baseline.
- **Acceptance of the screen** (not of the fix): late + never falls by at least three quarters on the replay split,
  early + empty ≤ 2 % overall, and the refit beats the bias shift. Per language: ≤ 5 % early with at least 20 replay
  items, otherwise that language is INCONCLUSIVE.
- **Before a refitted head is called a fix**: free-running on the CONFIRM speakers only (a manifest of those rows,
  to be queued after the screen is read; about 0.6 h per arm): caps down by three quarters and better than the bias
  shift; `truncation_check.py` clean on Kabyle and on every preservation language with enough items; Kabyle recall
  and twin false alarm (the zˤ panel included) unchanged on paired common tokens; parent-language content preserved;
  every non-head tensor proved equal and the head used only with the weight set and guidance it was fitted for.
- **Failure reading**: no separation in the state → the cue is not in the backbone state after continuation:
  trimmed-target parents (RV-07) are the next question, not the head.

### 4b. OPTIONAL, LAST: unshared-modifier stage (UNSH) — 2.4 h
The pharyngeal modifier row is at its random initialisation in the hybrid PARENT too (the parents have no
emphatic) and zˤ is absent from the held-out arm's training, so no gradient reaches that row except through the
other emphatics: once 4a shows necessity, a floor here is nearly implied; and an untrained random row can garble
the token, which the pair probe cannot tell from a plain z. Release only if budget remains after everything above,
and then read it with the unread rate and against the hybrid arm's other emphatics. The relational parent is the
more informative use of the same hours.

### 4e. Overnight conditional branches (each needs an owner decision; none is in the generated entries)

| condition | branch | cost |
|---|---|---|
| 4a and 4a-bis support, budget extended | **relational parent** (`train_parent_map.py`; first a 20-step run with `--stop-at`, then `--check-only` on its first checkpoint) on worker 2, then seen + held-out arms; two maps before a relational result is read; the full parent only if the relational one is near the hybrid | 3.5 h + 2.2 h per map; full parent +5.5 h |
| the hybrid parent's 4,000-step checkpoint exists | held-out arm from it (0.6 h); if it reproduces the result, the three-way comparison at 4,000 steps | 0.6 h, then about 6 h |
| 4a shows the interaction term carrying or blocking the segment | acquisition with the interaction modules frozen, against the same seed (needs a trainer option: new revision) | 1.0 h |
| 4c's screen passes | derived checkpoints + free-running confirmation of two arms on the confirm speakers | 1.2 h |
| part 1's cross-voice cells still show a donor-host gap AND real host-condition recordings of the contrast exist | measure probe drift and speaker similarity first (CPU); only then a timbre-perturbed donor arm | CPU, then 1.5-2 h |

Generated entries: about 6.65 GPU-h core (with part 2), 1.5 h of later causal cells, 2.4 h optional.
If less remains: 2 → 4a → 4a-bis → 4c dumps → XJH → XQH.

## What is NOT to be claimed tonight, whatever the numbers

- That the realised held-out segment is a voiced alveolar fricative (identity not calibrated).
- That "features must be phonetically true" or the contrary (no relational parent exists).
- Equivalence or absence of an effect from an interval that contains zero.
- Cross-voice independence from a smaller donor-host gap.
- That any of this afternoon's tools is VERIFIED before its worker evidence exists.
