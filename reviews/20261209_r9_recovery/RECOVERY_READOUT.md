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
