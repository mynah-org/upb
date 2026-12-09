# Verification of the 2026-12-06 Neon review (campaign R9, started 2026-12-09)

Each finding was checked against the source that actually ran on the workers (hashes below), the checkpoints
and the manifests. Status: CONFIRMED / PARTIAL / CONTRADICTED / UNRESOLVED. Original results and verdicts are
kept; this file appends corrected readings.

Executed sources (both workers, identical): `neon-experiments-fixed/exp2_contextual_factorized_encoder`
`neon_cpe/encoder.py` 925ce3e1, `phonetics.py` de73c8d7, `distill.py` 52b61497, `serving_bridge.py` 2dd0c588,
`bin/eval_cpe_free_running.py` 5f7cf981 (equal to the hashes recorded by the training runs in
`import_source_hashes.txt`). Trainer `train_upb_native.py` 7a64253f. Parent `english24l/model.safetensors` 778b53db.

## 1. Inference and evaluation

| # | Finding | Status | Evidence |
|---|---|---|---|
| 1.1 | Morning 2026-12-06 free-running readouts used the encoder only, on the unmodified English parent | CONFIRMED | `run_upb_native_freerun.sh` passes `cpe_checkpoint_*.safetensors` (keys `cpe.*` only) and `--model-dir english24l`; the evaluator's `install_layers` copies only `transformer.*` keys found in that file: none. Affected: all `UPB-NATIVE-{B,C}-FREERUN-*`, `-LR-FORK-FREERUN-*`, `-FREERUN-4K-ITALIAN-*`, the five recognition readouts per arm, the STIT observations and the listening pack built from them. |
| 1.2 | The same runner imported the schema-v1 encoder tree (`neon-orig`) | CONFIRMED (path) | `EVAL=.../cross-audit/neon-orig/...`, `CPE_ROOT` likewise. The checkpoints were trained with `feature_version=2`. Effect size not measured separately: 1.1 already invalidates those runs. |
| 1.3 | The corrected runner (`run_upb_native_joint_freerun.sh`) loads the backbone | CONFIRMED | strict `load_state_dict` of the `flow_lm.*` tensors inside `install_layers=True`. |
| 1.4 | Target-audio prompt leak in the corrected runner | CONFIRMED | The evaluator ignores `self_prompt` / `prompt_audio` and takes a same-speaker row with a different FILENAME; base / replace rows of one recording share speaker and audio. On the real manifests: `controllability_20261206/eval_manifest.jsonl` 8 / 8 rows and `tamil_access_manifest.jsonl` 8 / 8 rows have only the target recording as candidate prompt. All 2026-12-06 `UPB-CONTROL-*` and `UPB-DONOR-ACCESS-*` generations are therefore prompt-contaminated; their verdicts (INCONCLUSIVE) stand, their numbers must not be reused. |
| 1.5 | Full checkpoint at valid inference is intelligible (H1a) | CONFIRMED on the 16-row smoke; full panel in `RECOVERY_READOUT.md` | C 2K, cfg 2, backbone identity verified (266 / 271 tensors differ from the parent, 0 from the checkpoint): en PER .24, cs .16, sw .39 against real-speech floors .19 / .19 / .32 and the parent reading English text .17. The invalid morning tables had en .78 - .98. |
| 1.6 | cfg 1 beats cfg 2 because training had no conditional dropout (H1b) | CONTRADICTED at 2K (full panel); later checkpoints in `RECOVERY_READOUT.md` | Smoke: not decided (2 rows per language). Full panel, 404 generations per condition: cfg 2 beats cfg 1 by .10 - .13 mean PER in both arms (B .254 vs .385, C .268 vs .372) with fewer runaway generations. The missing dropout (2.1) remains a contract defect; the inherited unconditional branch is still usable at 2K. |

Repair: `scripts/eval_upb_native.py` (schema `upb-native-eval/2`), one fail-closed evaluator reading everything
from the full checkpoint; contract and regression cases in `tests/test_eval_upb_native_contract.py`.

## 2. Training contract

| # | Finding | Status | Evidence |
|---|---|---|---|
| 2.1 | No text / voice dropout during joint training while inference uses guidance | CONFIRMED | `native_loss` always assembles the full prefix; `make_model` passes `text_dropout=0, voice_dropout=0` but those arguments are not even read by this loss. The parent's own trainer drops each prefix per row (0.2 / 0.2), so 4 % of rows train the `[bos_before_voice]` branch that guided inference uses. |
| 2.2 | 2,528 rows, 8K steps x 8 = 25.3 passes | CONFIRMED | run `config.json`: `train_rows` 2528; dev minimum at 3K (.2698), 8K .3536. |
| 2.3 | lr 1e-5 backbone vs 5e-4 encoder; batch 8; one flow draw; no weight decay; no EMA; constant rate | CONFIRMED | trainer lines 70-73, 179, 252-253. Reference recipe: lr 2e-4, batch 64, 4 flow draws, EMA .999; the reference default weight decay is 0.1 (the review said it was unspecified). |
| 2.4 | One joint gradient-norm clip over backbone + encoder | CONFIRMED | line 372. |
| 2.5 | The bypassed 4.1M-row embedding table stays in the optimiser | CONFIRMED, harmless as run | no gradient reaches it and weight decay was 0; it becomes harmful with weight decay, so revision 2 freezes it. |
| 2.6 | Arm B loses word boundaries, maps unseen segments to the padding zero, no base fallback | CONFIRMED | `encoder.py`: `atomic_embed(seg_ids)` only; `seg_to_id.get(tok.text, 0)` with `padding_idx=0`; the vocabulary contains the stress-free keys but the lookup never uses them. |
| 2.7 | B and C enter step 1 with different noise streams | CONFIRMED | different initialisation draws before the first step; revision 2 reseeds before step 1. |
| 2.8 | EOS supervision is sound (one positive per row) | CONFIRMED | `make_cpe_batch` adds the terminal slot, `check_e4_mask` enforces it. |
| 2.9 | Exact resume | NOT EXACT (new, measured) | Two unsaved generators. (a) The Python RNG that draws the next sampling order. (b) The LSD flow loss keeps a private `torch.Generator` (`_skip_rng`) for its distillation skips; no checkpoint carried it and every in-training evaluation advanced it. Measured with the revision-2 trainer before the fix, 4 arms: an identical rerun differs by at most 1e-6 on tensors and 3e-7 on loss, a resumed run by 4 - 6e-4 on tensors and about 0.01 on the first post-resume losses. The historical `--resume` (and the LR forks' parents) therefore never reproduced a straight run exactly; forks were explicit warm starts, so their results stand. Fixed in revision 2 (`rng_flow`, evaluations restore it); smoke history: `R9-V2-SMOKE{,2}-*` FAIL (kept), `R9-V2-SMOKE3-*` = the fixed code. |

Repair: `upbn/train.py` (checkpoint schema `upb-native-full-checkpoint/2`). Contract repairs and recipe
variables are separated in its docstring and isolated one at a time in wave 1 (`experiments/r9/v2/queue_wave1.py`).

## 3. Representation and schema

| # | Finding | Status | Evidence (reproduced with the trained `phonetics.py`, `tests/test_schema_v3.py`) |
|---|---|---|---|
| 3.1 | Affricate drops the closure place: p͡f == t͡f, t͡ʃ == c͡ʃ, d͡ʒ == ɟ͡ʒ, t͡ʂ == ʈ͡ʂ | CONFIRMED | equal 87-D vectors. |
| 3.2 | ᵑǀ == ǀ̃ (click accompaniment mapped to `nasalized`) | CONFIRMED | |
| 3.3 | k͡p == p͡k, ɡ͡b == b͡ɡ | CONFIRMED as code, NOT a defect | one doubly articulated stop written in two orders; v3 keeps them equal on purpose and separates them from k and p. |
| 3.4 | Tone keeps only start and end: a˥˧˩ == a˥˩ | CONFIRMED | |
| 3.5 | 0 conflates absent, unknown and inapplicable | CONFIRMED | vector initialised to zeros, no state channel. |
| 3.6 | (new) devoicing overwrites the base voicing: b̥ == p̥ | CONFIRMED | found by the v3 refinement test. |
| 3.7 | (new) a tied vowel pair keeps the first vowel only: a͡ɪ == a | CONFIRMED | `v = vows[0]`. |
| 3.8 | The compositional encoder bypasses the parent's embedding lookup; five paths still depend on the tokenizer | CONFIRMED for the four research paths | model construction, `target_norm` initialisation, `cache_audio_rows` (unused teacher tokens), evaluator baseline. The production engine path was not re-inspected in this campaign. |
| 3.9 | Fixed language table blocks new languages | CONFIRMED | `nn.Embedding(len(languages)+1, d)` for gamma and beta, strict load. |

Repair: `upbn/schema_v3.py`, `upbn/encoder.py` (four arms sharing one back end, low-rank expandable language
FiLM); tests `tests/test_schema_v3.py`, `tests/test_upbn_encoder.py` (40 cases on CPU on worker A).

## 4. Not verified in this campaign (stay as the review labelled them)

Voice-gating localisation, the A20 / A20P readings, the G2P pack defects, licence and provenance debts, and the
STIT measurement defects of section 8 were not re-derived here. They are used as stated hypotheses only.
