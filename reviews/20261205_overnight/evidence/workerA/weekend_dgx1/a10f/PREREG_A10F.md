# A10F — repeatability of the frozen U7 mixtures at a new training seed (pre-registered 2026-12-05 00:58 UTC, before any A10F job)
Plan § A10F ("ready fallback"), run here as rolled-over capacity after A40F (plan: "roll unused time into already specified
paired replications"; coordinator: no idle GPU). Not a substitute for A10 (A10 ran and FAILED by its rule).
Arms: existing run/u7_{a,b,c}/{plan.json,train.jsonl} (U7 core1, worker-A copies, shas as in U7 PREREG), identical clean replay,
train_r1.py lora recipe of A10/U7, 1,500 steps, **--seed 20261202** (U7 used 20261201); ckpt 500/1000/1500.
Evaluation and readout identical to A10 (a10_eval / a10_score / a10_readout; U7S2 s11/12, strict held-out host panel s11+s12,
preservation gate), outputs a10f/A10F.{txt,json}. Decision rule = the A10 rule (copied). Interpretation limited to repeatability of
those mixtures (historical U7 confounds: k 215/300/279 unmatched); compared descriptively with U7 seed-1 sentinel (U7S2: a .515,
b .497, c .375) and with A10 (core2). No continuation.
