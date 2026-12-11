# First execution of the code of 2026-12-11 on a worker (evening of 2026-12-11)

Worker 1, staging `~/fable-upb-staging/gap_cycle_20261211` (one staging = one revision; failed stagings are kept
beside it as `gap_cycle_20261211.failed_rev*`). Evidence copied here: `validation_cpu/`, `validation_gpu/`, `prep/`.
Ledger findings HW-01 … HW-08. The ledger has no registered evidence id for these runs, so the findings they close
are PATCHED there, with what ran in the note.

## CPU validation (`run_validation_cpu.sh`, 18 steps)

| run | revision | result | what failed |
|---|---|---|---|
| 1 | `86ad941` | FAILED (11 of 18 steps) | two tensor tests contradicted guards added after they were written (HW-01); the compatibility check crashed on the hybrid and shuffled arms (HW-02); the shuffled parent was named by its path on the other worker, six steps (HW-03); the flat check's texts held no sˤ (HW-04); the identity extractor took the references' files too (HW-05) |
| 2 | `55f4de0` | FAILED (1 step) | identity extractor (HW-05) |
| 3 | `7e7b822` | **COMPLETE** | — |

None of the failures was in the intervention arithmetic. What run 3 establishes, on real checkpoints:
- 267 unit tests pass on the worker, the tensor suite included (null intervention bit-identical in three arms,
  locality at the front, component scales, refusals).
- The `upbn` sources beside the evaluator are the ones the training run recorded (three file hashes equal).
- Hybrid held-out checkpoint: null and non-selecting specifications bit-identical; the two identity specifications
  (factors 1, dose 0) change nothing on 34 selected tokens; each of the 19 active specifications selects tokens,
  changes the encoder output of the texts that hold them, stays finite and leaves unselected tokens' front
  bit-identical. Flat checkpoint: both flat specifications likewise.
- The shuffled parent's map equals the acquisition arm's, byte for byte. Audit on the Kabyle inventories: for zˤ|z the
  marked member keeps its true vector, the plain member has another segment's (z → ʁ): the minimal pair does not
  survive (NDR-01 as measured, `validation_cpu/shuffle_audit_*.json`).
- Derivation tools: a head with bias + 1 is written as given, every other entry of the checkpoint equal; the
  derived shuffled parent with the consistent map likewise.
- Identity extractor: 146 files, 738 tokens, none missing. Format and coverage only — identity is NOT calibrated.

## GPU smokes (queue entries `R10v-GAP-*`, 8 rows, hybrid held-out checkpoint; all PASS, content read)

| entry | result |
|---|---|
| BASE | pinned evaluator alone, contract checks PASS, 8 records |
| PARITY | null, front recomputed with factors 1, output site with dose 0: each **bit-identical** to BASE (audio hash, EOS traces, frames), 8 of 8 records |
| CAUSAL | seven interventions: the 4 recordings that hold zˤ change, the 4 that do not are bit-identical, in every one; checkpoint unchanged |
| EOSDUMP | head-silenced dump contains the served traces of 8 of 8 records and replays to the served stops (all 8 stopped before the cap) |

Limits, unchanged from the runbook: 8 rows; the flat arm, the gate and interaction operations and the language
override ran on CPU with real checkpoints, not on GPU; the quarantine path was not provoked on a real run.

## CPU preparation (`run_prep_cpu.sh`, 18 steps, COMPLETE)

- **Exposure (second audit)**: zˤ — parents' corpus 0 hits in 11,412 rows; kept donor rows 6 sequences `z ʕ` in 3
  rows of 8,894. Joint holdout {zˤ, ðˤ} — 24 `ð ʕ` and 2 `z ʕ` in 13 rows of 6,251. These are a plain consonant
  followed by the pharyngeal consonant, not another spelling of the emphatic (no ẓ / ḍ in those rows' orthography):
  a coarticulation limit shared by every arm. **q — 13 rows of the parents' corpus hold q: the uvular holdout is not
  a held-out segment for the parents and its stage (XQH) is not released** (HW-08). The base model's own
  pretraining data is not audited in any case.
- **Atomic `<unk>` row**: the 26 rows the atomic arm added for Kabyle start as copies of `<unk>` (cosine 0.996-0.999
  with it in the parent) and are still at 0.991-0.997 after 1,000 steps; `<unk>` itself moved 0.41 (three times the
  median move of the 229 shared rows). So in the atomic held-out arm zˤ is read through a row that is nearly the
  trained emphatics' rows: its 0.42 is "a generic new Kabyle segment", not a no-information floor, and the atomic
  SEEN arm (0.40) barely separates its rows in 1,000 steps.
- **Sizes on the hybrid held-out arm** (zˤ against z): core 3.51, gated modifier lane 5.28 (gate 0.88, scale 0.78),
  interaction term 0.05 on the marked segment: the lane's contribution is about 110 times the interaction term's.
  An untrained modifier (labialised) gives the same lane size (5.38): size alone says nothing about training.
- Plain-twin panel: 104 rows, 118 plain z tokens, 89 speakers, no emphatic in the sentence (51 prompts hold one).
- Relational shuffled maps (two seeds) and full maps (two seeds): COMPLETE, no identity unit, no token with a true
  vector; relational keeps the modifier lane true on every token. Unshared-modifier map and derived parent: COMPLETE.

## Released after this validation
Worker 1: canaries of the causal table and of the EOS dump, then the necessity / sufficiency chain. Worker 2: joint
holdout XJH through its ledger gate (the hybrid parent copied there and verified, HW-06).
