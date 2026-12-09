# Recovery readout of the historical UPB-native checkpoints (campaign R9)

Valid free-running inference of the 2026-12-06 full checkpoints with the fail-closed evaluator
(`scripts/eval_upb_native.py`, schema `upb-native-eval/2`, deployed copy sha 3dde28ad): backbone tensors read from
the checkpoint and verified against it and against the parent, encoder from the same checkpoint, prompt taken from
a different recording of the same speaker (never the target), language id true or null, cfg 1 and 2.

Panel: `panels/panel_test8.jsonl`, 202 rows x 2 seeds = 404 generations per condition, 8 languages. Recognition:
XLS-R espeak CTC (`score_recognition.py`). The recogniser's real-speech floor fails for hi, rw and yo: those
columns are exploratory (`*`) and are excluded from the mean. `unseen` = rows whose sentence is not in the
training corpus. `parent_text` = the unmodified English parent reading English text (60 generations), the
reference for English.

These numbers replace the 2026-12-06 morning tables (encoder-only overlay on the unmodified parent, finding 1.1
of `NEON_VERIFICATION.md`). The old tables and the listening pack built from them stay on disk, labelled invalid.

## 2K (complete, both arms)

| run | condition | mean PER (cs,en,it,sw,xh) | unseen | cs | en | it | sw | xh | hi* | rw* | yo* | cap | long | dur ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| parent | parent_text_cfg1 |  |  |  | .204 |  |  |  |  |  |  | .017 | .017 | 0.89 |
| parent | parent_text_cfg2 |  |  |  | .177 |  |  |  |  |  |  | .000 | .000 | 0.75 |
| B-2K | upb_true_cfg1 | .385 | .381 | .362 | .253 | .314 | .333 | .663 | .559 | .503 | .438 | .047 | .171 | 1.22 |
| B-2K | upb_true_cfg2 | .254 | .254 | .243 | .171 | .210 | .206 | .442 | .514 | .375 | .371 | .005 | .037 | 0.91 |
| B-2K | upb_null_cfg1 | .392 | .389 | .374 | .276 | .314 | .324 | .675 | .566 | .503 | .439 | .042 | .171 | 1.22 |
| B-2K | upb_null_cfg2 | .255 | .255 | .235 | .176 | .201 | .206 | .454 | .514 | .375 | .380 | .005 | .035 | 0.91 |
| C-2K | upb_true_cfg1 | .372 | .370 | .336 | .255 | .253 | .368 | .648 | .567 | .490 | .442 | .062 | .200 | 1.28 |
| C-2K | upb_true_cfg2 | .268 | .269 | .255 | .167 | .215 | .244 | .457 | .516 | .388 | .400 | .005 | .035 | 0.93 |
| C-2K | upb_null_cfg1 | .364 | .365 | .327 | .247 | .221 | .368 | .660 | .575 | .490 | .453 | .064 | .200 | 1.26 |
| C-2K | upb_null_cfg2 | .264 | .266 | .237 | .173 | .208 | .230 | .469 | .516 | .388 | .401 | .005 | .035 | 0.93 |

Readings (2K only; later checkpoints are appended below as their jobs finish):

1. H1a holds. With the backbone actually loaded, both arms are intelligible: English .17 at cfg 2, equal to the
   parent reading English text (.177); Czech, Italian and Swahili .21 - .26. The invalid morning tables had
   English .78 - .98.
2. H1b ("cfg 1 beats cfg 2 because training had no conditional dropout") is CONTRADICTED at 2K. cfg 2 is better
   than cfg 1 by .10 - .13 mean PER in both arms, with fewer runaway generations (cap .005 vs .05 - .06, long
   .04 vs .17 - .20). The missing dropout is still a contract defect (finding 2.1): the unconditional branch was
   never trained by these runs, it is inherited from the parent and still usable after 2K steps. Whether it
   degrades with more steps is what the 4K / 8K rows decide.
3. The language id carries no measurable information at 2K: true vs null differ by at most .008 mean PER, inside
   seed noise. The models read the phone sequence; language FiLM is not yet doing work.
4. Seen vs unseen sentences: no difference (at most .004). The recovery numbers are not memorisation of FLEURS
   repeats.
5. B vs C: B .254, C .268 at cfg 2; C better on Italian at cfg 1 only. No arm is ahead beyond noise at 2K.
   The two arms were not trained symmetrically (findings 2.6, 2.7), so this is not an architecture comparison.
6. Xhosa (.44 - .47) is far above the others; its real-speech floor passes, so this is a model weakness
   (clicks), not a scorer artefact.

Limits: one recogniser; two seeds; hi / rw / yo not decidable; durations at cfg 1 are 22 - 28 % long, which
inflates PER through insertions, so part of the cfg 1 deficit is a stopping problem rather than a phone problem.

## 4K, arm C (appended 2026-12-09 11:50 UTC; arm B 4K is being re-run)

| run | condition | mean PER (cs,en,it,sw,xh) | unseen | cs | en | it | sw | xh | cap | long | dur ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-4K | upb_true_cfg1 | .328 | .327 | .286 | .232 | .222 | .300 | .602 | .027 | .121 | 1.12 |
| C-4K | upb_true_cfg2 | .280 | .279 | .258 | .187 | .224 | .243 | .491 | .002 | .037 | 0.93 |
| C-4K | upb_null_cfg1 | .329 | .328 | .279 | .227 | .242 | .298 | .601 | .032 | .126 | 1.13 |
| C-4K | upb_null_cfg2 | .276 | .271 | .248 | .186 | .216 | .245 | .483 | .000 | .040 | 0.94 |

7. From 2K to 4K in arm C, cfg 1 improves (.372 -> .328) while cfg 2 gets slightly worse (.268 -> .280): the gap
   shrinks from .10 to .05. cfg 2 is still ahead at 4K. The direction agrees with the weaker form of H1b (the
   conditional branch keeps learning while the untrained unconditional branch drifts); the 6K / 8K rows say
   whether the curves cross.
8. Language id: still no effect at 4K (at most .004).

Operational note: `R9-RECOVER-B-ORIG-4K` was killed by its 7,200 s limit while generating (three lanes on one
GPU). The failed entry is kept in the queue history; the limit of the remaining recovery jobs is 14,400 s and the
job was re-queued. No partial numbers from the killed run are used.

## 8K, arm B (appended 2026-12-09 13:00 UTC)

| run | condition | mean PER (cs,en,it,sw,xh) | unseen | cs | en | it | sw | xh | cap | long | dur ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B-8K | upb_true_cfg1 | .361 | .359 | .294 | .256 | .243 | .403 | .608 | .002 | .040 | 1.00 |
| B-8K | upb_true_cfg2 | .345 | .339 | .287 | .227 | .310 | .406 | .494 | .002 | .010 | 0.87 |
| B-8K | upb_null_cfg1 | .359 | .357 | .318 | .271 | .257 | .349 | .603 | .002 | .047 | 0.99 |
| B-8K | upb_null_cfg2 | .332 | .327 | .298 | .226 | .295 | .361 | .478 | .002 | .005 | 0.88 |

9. Arm B at 8K is worse than at 2K at cfg 2 (.254 -> .345) and slightly better at cfg 1 (.385 -> .361): the
   25-pass run overfits its 2,528 rows (finding 2.2) and the guidance gain shrinks from .13 to .02. cfg 2 is
   still not worse than cfg 1 on the mean; Italian and Swahili are already better at cfg 1 or equal. The
   stopping behaviour at cfg 1 is repaired by 8K (long .17 -> .04, duration ratio 1.22 -> 1.00).
10. Three milestones over two arms (B 2K, 8K; C 2K, 4K) agree on the direction but are not a series for one
    arm. The remaining readouts (1K, 4K, 6K, both LR forks per arm) and the bounded guidance sweep
    (`R9-CFGSWEEP-{B,C}`: cfg 1.25 / 1.5 / 1.75 on the best and the latest checkpoint, rule fixed in
    `experiments/r9/r3/run_cfg_sweep.sh`) decide whether there is a crossing and where the optimum lies.

## Evaluator used from 13:00 UTC on (resumable build)

Readouts that had not started by 12:56 UTC run with `r3/eval_upb_native.py` (sha 7b0f8a08): the same generation
code plus a journal of finished generations (resume after a time limit) and a pause between rows while
dependency-critical evaluations of other lanes run. Equivalence was measured, not assumed
(`R9-R3-RESUME-SMOKE2-{B,C}`, SMOKE_OK on both workers): 36 / 36 generations bit-identical to the evaluator used
before (3dde28ad), and a run killed after 10 generations and resumed is bit-identical to a straight run (11 - 12
reused, 24 - 25 generated; a further resume regenerates nothing). The first smoke on worker A
(`R9-R3-RESUME-SMOKE-C`) stays SMOKE_FAILED: its reference had been made by an earlier evaluator build without
the two Italian rows, so the record sets could not match; the generations it shared were bit-identical.

GPU contention behind this change (measured on the queue history of 2026-12-09): generation runs at 67 frames/s
alone, 48 - 51 with one other GPU job and 18.5 with two; two evaluations side by side total about the solo rate,
so concurrency buys no generation throughput. Training loses about 15 % (13 -> 15 min per 1,000 steps) from a
second neighbour. Scoring is about 2 min of a readout and stays on the GPU.

## Original series 2K / 4K / 8K, both arms (appended 2026-12-09 14:00 UTC)

True language, mean PER over cs, en, it, sw, xh; 404 generations per cell.

| arm | step | cfg 1 | cfg 2 | cfg 2 - cfg 1 | long rate cfg 1 | dur ratio cfg 1 / cfg 2 |
|---|---:|---:|---:|---:|---:|---|
| B | 2K | .385 | .254 | -.131 | .171 | 1.22 / 0.91 |
| B | 4K | .341 | .281 | -.060 | .193 | 1.14 / 0.91 |
| B | 8K | .361 | .345 | -.016 | .040 | 1.00 / 0.87 |
| C | 2K | .372 | .268 | -.104 | .200 | 1.28 / 0.93 |
| C | 4K | .328 | .280 | -.048 | .121 | 1.12 / 0.93 |
| C | 8K | .354 | .335 | -.019 | .025 | 0.98 / 0.86 |

11. Best historical checkpoint is 2K at cfg 2 in both arms (B .254, C .268); cfg 2 degrades monotonically over
    the three milestones (B .254 / .281 / .345, C .268 / .280 / .335), cfg 1 is best at 4K. 8K is worse than 2K
    in both arms at cfg 2: the runs overfit (finding 2.2).
12. The guidance gain shrinks at every milestone in both arms (-.13 / -.06 / -.02 and -.10 / -.05 / -.02) but
    does not change sign on the mean up to 8K. H1b as stated ("cfg 1 beats cfg 2") is CONTRADICTED at 2K, 4K
    and 8K on the mean; it holds for single languages at 8K (Italian in both arms). Three milestones per arm,
    one training run per arm: the shrinking gain is a consistent observation, not yet a fitted trend; 1K, 6K
    and the guidance sweep are pending.
13. At cfg 2 durations get shorter with training (ratio .91 -> .87, .93 -> .86): part of the cfg 2 degradation
    at 8K may be early stopping / deletions rather than phone quality. To be checked on the insertion /
    deletion split of the recogniser before it is called a guidance effect.
14. B vs C: within .015 of each other at every milestone and setting. Descriptive only (asymmetric training).
