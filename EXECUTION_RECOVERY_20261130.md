# Execution recovery milestone — 2026-11-30

- C06 DeepSeek B1: implementation failure. After device-safe check fixes, the 4-row CUDA smoke hit an asynchronous gather index assertion. No measurement; C07 is skipped. See `integration/agentB_repr/DEEPSEEK_B1_FAILURE_REPORT.md`.
- C08 Neon Exp1 retry: serialization fixed and 448 WAV/PT records completed. Effective decoder was CFG 2 / EOS -1, not historical validated guided parity; retain as a confounded diagnostic and do not start on-policy training.
- D06 Fable P5a: completed on four verified DoReCo speakers (32 types; 545/621 fit/test tokens; best layer 21). Zero-shot exceeded chance, but shuffled control was also above chance; no layer-selection or causal claim.
- E01 Fable P1: actual-model dry-run passed parity, mask/EOS and gradient-path checks on 290 rows with 4,133,888 trainable parameters.
- E02 control is running on DGX2; E03 mixed and E04 all-compact are queued behind it. DGX1 is running C08. Both queue workers are alive.

Next gate: inspect E02–E04 artifacts, then run independent free-running retention under the effective serving configuration before any phonetic promotion or P2/P5b continuation.

- C01 recovery: `results_recovered.json` contains all 448 paired WAV/PT records with finite measurements and complete provenance checks, but the source run remains `FAILED` because final JSON serialization failed. Its CFG 2 / EOS -1 regime is confounded and does not support rollout distillation.
- G01/G02 Neon Exp3a: G01 was an import-path integration failure; G02 is the corrected CUDA retry and is running on DGX1. Its two Alba prompts are mechanism diagnostics, not independent-speaker evidence.
- DS0/DS0R DeepSeek: DS0's only failure was a false `cuda` versus `cuda:0` comparison in the supplied preflight. DS0R passed actual CUDA model, Mimi, sampler, control-row and finite-training checks. DS1R's 4-second queue timeout was an integration failure; DS1R2 is the corrected B1 smoke retry.
- Long-term references preserved in full, including appendices: `~/upb-independent-reviews/neon-experiments/NEON_RESEARCH_BLUEPRINT.md` (including §§2.8, 6.2–6.4) and `~/upb-independent-reviews/deepseek-experiments/PROPOSALS.md`. These are registered research directions, not validated architecture claims or current prerequisites.
- G02 completed 336 Exp3a records. On two Alba prompt variants, z-space `pos_uncond_cfg` at one step matched stock while velocity arms reduced the cue and increased duration; this is a bounded mechanism diagnostic, not independent-speaker phonetic evidence.
- DS1R2 reproduced the v2 B1 CUDA gather assertion after the PASS device preflight; full B1 remains blocked pending package-side sequence/vocabulary assertions. DSA0 segment-level migration dry-run passed all implementation checks and created a verified contract; DSB2 correctly stopped because the two-language contract has at most three native pairs per feature, below the preregistered minimum four.
- Fable's second-generation CPU/real-model staging is now verified identically on both workers at `~/fable-upb-staging/fable-experiments/WORKER_READY.md`: P1/P3/P4/P5 contracts, real MLS manifests and decoder paths pass, but no learning arm exceeded five steps. P3a is running on DGX1; P5a and the genuine P1 MLS training sequence are queued on DGX2 behind the active DeepSeek free-running retention evaluation.
