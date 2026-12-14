# Neon High decision memo: G1.1 MIT frontend and prosody block

Date: 2026-12-14. Review mode: read-only, based on the actual frontend audit,
frontend policy, prosody proposal and prosody-duration evidence supplied to
Neon High. The reviewer did not edit files, launch jobs, grant GO, or approve
publication.

## Decision

- **Full seven-language MIT G1.1: HARD NO-GO.** No verified MIT IPA routes
  exist for `cs`, `en`, `hi` or `it` (7,325/11,412 rows). Generic locale,
  number and rewrite JSON files are not IPA tables and must not become silent
  fallbacks.
- **Three-language MIT diagnostic (`sw`, `xh`, `yo`): deferred.** The current
  tables have no verified upstream lineage or immutable tool pin; 612 rows are
  unsafe and two fail word alignment. The label changes are large enough to
  confound prosody and EOS, and no acoustic adjudication has been completed.
- **Prosody A0/A1: the only cumulative training proposal currently worth a
  GO.** It must remain separate from frontend relabeling and use the exact
  historical G1 pool, foundation, order, prompts and seed.

## Required zero-GPU gates

1. Pin and license-audit the candidate table/tool lineage; add import-isolation
   and mutation tests that fail closed on unsafe routes and all fallbacks.
2. Complete the stored-audio CPU re-audit and a small human-labelled completion
   fixture before interpreting pause, rate or EOS changes.
3. Finish the append-only typed-boundary contract: `boundary_known`, typed
   boundaries, preserved `word_final`, function-preserving zero-init loading,
   and persisted `UPB_TRIM_SILENCE`.
4. Produce byte-identical train/dev receipts and run the worker torch smoke
   before releasing any full training entry.

## Inference recommendation

Reuse stored G1 renders first. The current evidence is exploratory but points
to guidance as the main cause of the fast, pause-poor output: guidance 2 has
about 0.87 generated/real speech-span ratio, about 17% higher articulation
rate, and 0.15 versus 0.42 pauses of at least 160 ms per item; guidance 1 is
near the real rate but has more caps and recorded intelligibility concerns.
The next minimal new panel should cross only CFG/temperature, raw versus EMA,
prompt rate and a raised cap on matched common samples, with `missing="attempted"`
and calibrated completion bounds. Do not change the G1 default or add
punctuation-split audio.

## Cumulative training proposal

After the gates and inference panel, run fresh matched A0/A1 anchors from the
original G1 foundation: A0 boundary-free, A1 typed boundary sidecar, same
11,412 rows and recipe. Ceiling: **4.40 GPU-h aggregate** (about 0.20 for
Stage-0 inference allowance, 3.80 for the two 8k-step arms and 0.40 readout).
Require step-0 function parity, calibrated paired non-regressions, and at
least one preregistered boundary/tempo/completion improvement before calling
the result a provisional Track S candidate. A successful result is still not a
public/release claim until blinded listening and the full release gates pass.

This memo is scientific review input, not authorization for training,
upload, deployment, or a new budget.
