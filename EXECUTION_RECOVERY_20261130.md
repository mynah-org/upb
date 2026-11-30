# Execution recovery milestone — 2026-11-30

- C06 DeepSeek B1: implementation failure. After device-safe check fixes, the 4-row CUDA smoke hit an asynchronous gather index assertion. No measurement; C07 is skipped. See `integration/agentB_repr/DEEPSEEK_B1_FAILURE_REPORT.md`.
- C08 Neon Exp1 retry: serialization fixed and 448 WAV/PT records completed. Effective decoder was CFG 2 / EOS -1, not historical validated guided parity; retain as a confounded diagnostic and do not start on-policy training.
- D06 Fable P5a: completed on four verified DoReCo speakers (32 types; 545/621 fit/test tokens; best layer 21). Zero-shot exceeded chance, but shuffled control was also above chance; no layer-selection or causal claim.
- E01 Fable P1: actual-model dry-run passed parity, mask/EOS and gradient-path checks on 290 rows with 4,133,888 trainable parameters.
- E02 control is running on DGX2; E03 mixed and E04 all-compact are queued behind it. DGX1 is running C08. Both queue workers are alive.

Next gate: inspect E02–E04 artifacts, then run independent free-running retention under the effective serving configuration before any phonetic promotion or P2/P5b continuation.
