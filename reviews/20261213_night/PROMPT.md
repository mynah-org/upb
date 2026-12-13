READ-ONLY PRE-QUEUE REVIEW (no tools; answer from the text). Two experiment blocks are pre-registered and would be
queued for tonight on two GPU workers (about 5 GPU-hours each as estimated; budget is available). Review them as
an adversarial methodologist. Be proportionate: these reuse recipes, panels and evaluators that already ran today;
the question is whether the DESIGN and the READING RULES are sound and whether anything must change BEFORE
queueing. For each block give: GO / GO WITH FIXES (list the fixes, each one concrete and small) / DO NOT QUEUE
(why, and what to queue instead tonight on that worker).
Check in particular:
A. Block F2 (French curve): is the question worth 5 GPU-hours for choosing the step count of a consolidated run?
   Are rules 1-4 decidable from the stated measurements, without post-hoc freedom? Is the rerun check (rule 1)
   sound? Are the saved steps / generated steps right (step 3,000 saved but not generated)? Is anything confounded
   (FX3 shares FR3's seed; raw primary; anchor comparison uses the EMA panel for error and the raw panel for cap
   counts)? Is rule 3's cap criterion sensible? Would a cheaper design answer the same?
B. Block C1 amendment (two more seeds before the first two are read): is the four-seed reading rule sound and
   free of forking paths? Is queueing replication before the outcome defensible? Any issue with running seeds 3-4
   on one worker while seeds 1-2 ran on two?
C. Specifications: any entry that would write into an existing arm's directory, a wrong dependency, a missing
   environment variable, an EMA arm name without its variable (the runner requires `UPB_GEN_WEIGHTS=ema` together
   with an arm named *-EMA), a `preserve` step whose arm directory collides with another step's.


===== docs/SUPERVISED_TRACK.md section 17 =====
## 17. Block F2: the French learning curve at three hours, 4,000 steps, two seeds (PRE-REGISTERED 2026-12-13, before any of its entries is queued; no French readout at more than 1,000 steps exists)
**Why this, now.** A consolidated generation (G2) trains Kabyle and French in ONE run. Kabyle needs steps: plain
supervision marks the emphatics far better at 2,000 than at 1,000 (`K0L` against `K0`). French, with ONE hour, was
acquired at 500 steps and was WORSE at 1,000 in all four one-hour arms (`FINDINGS.md`). Nothing says what French
does at 2,000-4,000 steps, nor whether three hours behave like one. The step count of G2 cannot be chosen without
it. This block is the French counterpart of block N2 (section 16), with the same structure.
**Arms** (no new code; `FR3`'s recipe exactly — anchor W2-HYBRID EMA, `--scope joint --max-donor-rows 100000
--max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema`, stage `R6P`, donor `R3`
= 722 rows, 2.92 h, 72 readers, licence receipt recorded — with `--steps 4000 --save-every
500,1000,2000,3000,4000`): `FX3` (seed 20261209: the seed of `FR3`, so its first 1,000 steps repeat `FR3`) and
`FX3b` (seed 20261210). 4,000 steps draw 16,000 French rows: about 22 passes over the three hours (one hour at
1,000 steps: 17 passes — the same order of exposure per row is reached near step 3,000).
**Generations** (pinned evaluator; RAW weights primary, as in the French round): the French panel (100 held-out
sentences × seeds 11 and 29) at 500, 1,000, 2,000 and 4,000 steps; on EMA at 2,000 and 4,000; the parent-language
panel at 2,000 and 4,000 (raw) and at 4,000 (EMA). Step 3,000 is kept for a later reading and is not generated
now. Specification `reviews/20261213_night/specs/spec_w1_f2.json` (20 entries, 5.3 GPU-hours as estimated;
generations have taken a third to a half of their estimates today).
**Measurements**: French phone error rate against the recogniser's real-speech floor on the same 100 recordings
(0.178; calibrated: rule 1 of section 11 holds); differences between steps PAIRED by sentence and seed (STIT
paired interval); per calibrated parent language (cs, en, it, sw) the error against the anchor's; the three stop
numbers of section 14.2c per panel and seed (generations at the cap, trailing non-speech after a normal stop,
share at a seed-shared frame). Every generation enters a table only if its entry is VERIFIED by the execution
audit.
**Rules** (both seeds must agree for a verdict; otherwise "seed-split", reported as such):
1. **Rerun check first**: `FX3` at 500 and 1,000 steps against `FR3` at the same steps (same seed, same recipe).
   They are NOT expected to be bitwise equal (a same-seed rerun differed for Kabyle); if the French error differs
   by more than 0.03 at either step, the run-to-run spread is that large and rules 2-3 use 0.05 instead of 0.03.
2. **French across steps.** SUSTAINED: the error at 2,000 AND at 4,000 is within 0.05 of the floor. DEGRADES: the
   error at 4,000 is above the arm's own lowest earlier value by at least 0.03 with a paired interval excluding
   zero. Both can hold (degrading but still at the floor): then both are stated.
3. **Parents across steps.** RETAINED at a step: no calibrated parent language worse than the anchor's EMA panel
   of 13 December by more than 0.05, and at most 4 more generations at the cap than the anchor's raw panel (34 of
   188) on raw weights. The EMA line is reported beside it and decides nothing here (section 14.2 is open).
4. **What it decides for G2** (written now): SUSTAINED and RETAINED at 2,000 → a consolidated run of 2,000 steps
   with three French hours is admissible on these two counts. SUSTAINED at 2,000 but not at 4,000, or parents
   lost at 4,000 → G2 stays at 2,000 and the 4,000-step Kabyle result is not a reason to go further. NOT
   SUSTAINED at 2,000 → the languages need different exposure: the next block designs a schedule (French rows
   capped per step or added late), not a longer joint run.
**What it is not**: one language, one data draw, two seeds, one recogniser; no listening; French trained ALONE
with replay — the joint run with Kabyle can differ. It promotes nothing and no French checkpoint becomes a
release candidate (`docs/RELEASE_PROCESS.md`).
**Predictions, before any file exists**: (i) `FX3` reproduces `FR3` within 0.03; (ii) with three hours the error
at 1,000 is NOT worse than at 500 by 0.03 (the one-hour arms were), and French is SUSTAINED at 2,000; (iii) at
4,000 French degrades slightly (0.01-0.04) and stays within 0.05 of the floor; (iv) parents are retained on
error at both steps, and stopping on raw weights is worse at 4,000 than at 2,000; (v) the share of generations at
a seed-shared frame does not fall below the anchor's 0.32.

===== section 14.2c (the three stop numbers) =====
### 14.2c Observation: G1's stop frame partly follows the seed (13 December; `reviews/20261213_release/STOP_FRAMES.md`)
MEASURED on VERIFIED generations: 32 % of G1-EMA's normally stopped generations of the parent-language panel end at
a frame shared by five or more sentences of the same seed (G0 13 %, Mixed23 5 %, same sentences); those carry a
median 1.7 s of trailing non-speech against 0.9 s; the shared frames differ between seeds. The count at the cap
alone did not see this. **Consequence for item 3 (stopping) and item 4 (gates): a stop gate reports three numbers
per seed — generations at the cap, trailing non-speech after a normal stop against real recordings, and the share
of generations at a seed-shared frame.** The threshold calibration (pre-registration owed) is read on all three.


===== section 11 (the French round and its rules; background) =====
## 11. French, first round: `FS0`, `FR1`, `FP1` (pre-registered 2026-12-12, before any of the three runs)
Built on CPU by `experiments/s1/build_dose.py` with STIT `04d042e` (`stit.select`): 125 training readers, 16 held-out
readers; evaluation panel 100 sentences of the held-out readers (no reader, row or text of it in any training
subset: checked by the builder). Subsets, each 24 readers × at most 150 s, rows of 2-20 s:
| subset | rows | hours | phones covered (of the pool's) | phones with fewer than 5 tokens | contexts (ordered phone pairs) |
|---|---|---|---|---|---|
| `R1` random (one seeded draw per reader) | 238 | 0.97 | 66, 7 missing | 13 | 1,145 |
| `P1` coverage-selected, same readers, cap and seconds | 235 | 0.97 | 73, none missing | 9 | **1,433** |
| `R3` random, 72 readers (contains `R1`) | 722 | 2.92 | 72, 7 missing | 10 | 1,437 |
CPU finding before any training: at equal hours, readers and duration profile the selected hour covers 25 % more
contexts than the random hour — as many as three random hours. Selection therefore HAS headroom at 1 h on this
corpus (the review expected it might not); whether that helps a model is what `FP1` against `FR1` tests.
Arms, all from W2-HYBRID (EMA), plain objective (`--twin-weight 0`), joint scope, 1,000 steps, seed 20261209,
checkpoints at 500 and 1,000, trainer revision 6 with its options off (bit-identical to revision 5), stage `R6P`,
each donor manifest with its licence receipt (Multilingual LibriSpeech French, CC BY 4.0, recorded):
`FS0` = no new speech in the batch (replay only; the French row exists and stays untrained) — the zero of the
curve and the recipe's own drift; `FR1` = half of each batch from `R1`; `FP1` = half from `P1`.
1,000 steps draw 4,000 new-speech rows: about 17 passes over one hour.
Readouts: French panel (100 sentences × seeds 11 and 29) at 500 and 1,000 steps, phone error rate against the
recogniser's real-speech floor on the same 100 recordings; the parent-language preservation panel at 1,000 steps
with generations at the cap per language. About 1.35 GPU-hours for the three arms.
Rules:
1. **Calibration first**: if the recogniser's real-speech floor on the French panel exceeds 0.30, French is
   UNCALIBRATED and rules 2 and 4 give no verdict.
2. **Acquired**: `FR1` (or `FP1`) within 0.05 of the floor at 1,000 steps, AND better than `FS0` by at least 0.05
   (otherwise the model already read French without French speech and nothing was acquired by the data).
3. **Retained / stopping**: against `FS0` and against the anchor — no calibrated parent language (cs, en, it, sw)
   worse by more than 0.05; generations at the cap per language not more than 2 above `FS0`'s. French's own cap
   rate is reported.
4. **Selection**: paired bootstrap over the 100 sentences of the error-rate difference `FP1` − `FR1`; "selection
   helps" only if the 95 % interval excludes zero AND the difference is at least 0.02, and then only after a
   second seed of BOTH arms; otherwise "no advantage shown at 1 h" (which is not "no effect").
5. **Next arm by the sequential rule**: `FR1` fails rule 2 → `R3`; passes at 500 steps already → a smaller dose
   (20 min) or a distant language, not more French.
Not measured in this round (stated): the sounds new to the model one by one (needs a calibrated rule per sound),
speaker similarity and cross-lingual cloning, listening.
Predictions: (i) `FS0` reads French far above the floor (by 0.15 or more); (ii) `FR1` meets rule 2 at 1,000 steps;
(iii) `FP1` is not worse than `FR1` and the difference stays under the margin of rule 4; (iv) stopping is worse in
`FR1` / `FP1` than in `FS0` (the French rows are long: median 14.7 s against the parent pool's 4-6 s).


===== docs/NEXT_CYCLE.md Block C1 with its amendment =====
## Block C1 — does PLAIN supervision compose a held-out pair? Joint holdout {zˤ, sˤ}, two seeds (PRE-REGISTERED 2026-12-13, before anything is queued)
**Why this, now** (independent review of Track C, effort extra high: `reviews/20261213_trackc/`): every holdout arm
read so far was trained WITH the twin term. Track S now acquires SEEN segments with plain supervision at 2,000
steps (`K0L` / `K0Lb`: zˤ marked 121 / 111 of 150 and joint 108 / 92; sˤ marked 26 / 27 of 57 and joint 23 / 22,
when they are in the rows). Whether plain
supervision also COMPOSES a combination it never heard is not known, and it decides what Track C is for: if it
does, the twin term is not what produces composition and the track's question becomes the encoder (hybrid against
flat) and the backbone; if it does not, the twin term (or its targeted draws) is doing something plain training
does not. No new trainer code.
**Arms** (trainer of revision 6 as pinned, stage `R6P`; `K0L`'s recipe — `--scope joint --max-donor-rows 3000
--max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema`, 2,000 steps, saved at
1,000 and 2,000 — with **`--exclude-donor-segments zˤ,sˤ`**: 1,218 of 9,793 rows removed, the count the twin-term
joint holdout recorded; in revision 6 an unmarked item removes the segment at every length; the manifest holds no
second spelling of the modifier): `PXZS1` (seed 20261209, worker 1), `PXZS2` (seed 20261210, worker 2).
Partners that exist (twin term, 1,000 steps, three seeds, RAW weights, the same two panels; readout sections 16
and 22): held-out zˤ marked 104 / 108 / 121 of 150, decoded z 117 / 41 / 76, joint 80 / 25 / 65; held-out sˤ
marked 0.33 / 0.53 / 0.60, joint 18 of 57 in seed 1; the parent marks 38 and 8. Seen with plain supervision:
`K0L` / `K0Lb` above.
**Readouts — RAW weights are primary** (the partners are raw, and the EMA weights of the plain arms stop later:
`docs/SUPERVISED_TRACK.md` 14.2); the zˤ panel is also generated on EMA as a secondary line. At 2,000 steps: zˤ
panel (150 held-out tokens, 24 plain z; the same table reads the SEEN ðˤ — 27 tokens — and tˤ), sˤ panel (57
held-out, 45 plain s), the ħ / q sub-panel (seen), parent languages. At 1,000 steps (the partners' step count):
zˤ and sˤ panels. **Strength sweep** on the 2,000-step checkpoint (`derive_modscale.py`, row 22 =
pharyngealised; diagnostic files, removed after their generation): the pharyngealisation vector scaled by 0, 0.5,
0.75, 1.25, 1.5 on the zˤ panel, and by 1.5 on the sˤ panel. Evaluator revision pinned. About 2.6 GPU-hours per
seed as estimated (training 0.45).
**Gates, both seeds, at strength 1** (a failed gate makes the outcome below "not readable", it is not ignored):
G1 stopping — at most 8 of 146 zˤ-panel generations at the frame cap (`K0L` raw: 0); G2 plain twins — plain z
judged marked ≤ 5 of 24 and decoded z ≥ 20 of 24 (the gated tool's plan, `experiments/nc1/plan_n2.json` values),
plain s judged marked ≤ 4 of 45 and decoded s ≥ 36 of 45; G3 a SEEN new segment was acquired, on a VALIDATED cell of the probe — q judged marked ≥ 40 of the 109 scored
on the ħ / q sub-panel with plain k judged q ≤ 2 of 16 (parent 10; `K0` / `K0b` at 1,000 steps 27 / 29; `K0L` /
`K0Lb` 58 / 58; real speech 108; table `reviews/20261212_nc1/tables/c8_hx_*.json`). The seen ðˤ (27 tokens on the
zˤ panel's table: parent 4 marked, `K0L` 22, `K0Lb` 24, `c8_zx_*.json`) is reported beside it and decides
nothing: its pooled cell was rejected at calibration (`docs/evaluation.md`). G0 coverage — at every strength
used by an outcome, at least 0.9 of the target tokens and of the plain twins are scored (the tables' own
`target_scored / target_read`, `twin_scored / twin_read`), and the training record shows 1,218 rows removed.
**Outcomes** (L = lane effect = zˤ marked at strength 1 minus at strength 0; joint = marked AND decoded as the base;
counts are the two-seed MEAN unless said):
The outcomes are tried IN THIS ORDER and the first that holds is the outcome: NOT READABLE, A, C1, B, C2.
- **NOT READABLE**: a gate fails in a seed at strength 1 (stated with the gate); an outcome that uses strength
  1.25 or 1.5 also needs G0 and G1 at that strength.
- **A — plain supervision composes**: gates pass in both seeds; held-out zˤ joint ≥ 60 of 150 with L ≥ 60, and
  neither seed under 45; held-out sˤ joint ≥ 20 of 57.
- **B — it does not, although it learned a seen new segment**: zˤ joint < 30 at strength 1 AND at strength 1.5,
  AND sˤ joint < 12 at strength 1 and at 1.5 (two-seed means; L is reported, it does not trigger B).
- **C1 — it composes at a higher strength**: not A at strength 1, but at 1.25 or 1.5 zˤ joint ≥ 60 with decoded z
  ≥ 100 in both seeds.
- **C2 — in between or seed-split**: anything else with the gates passed (zˤ joint 30-59, or one seed under 45
  and one over 60, or zˤ and sˤ disagreeing).
**What follows, written now.** A → the next Track C block is the same holdout with the FLAT encoder under plain
supervision (hybrid against flat at equal plain data), and the twin term leaves the track's baselines. B → one
plain zˤ-only holdout (is the joint holdout the difficulty?) and a twin-term joint holdout TRAINED to 2,000
steps on these rows (the existing twin arms stop at 1,000); the track keeps the twin term as its object. C1 → a longer plain holdout (4,000
steps) and the flat arm swept the same way. C2 → a third seed before anything else. In every case the result is
two seeds of one parent, one language, an exploratory decode and a probe calibrated on these contrasts: it is
not a statement about composition in general, and "plain cannot compose" is not concluded if G3 fails or if
strength 1.5 recovers the pair.
**Matchedness, and what the comparison with the twin arms is.** Parent, scope, row caps, panels, evaluator and
raw weights are the same; steps (2,000 against 1,000), the twin term WITH its four targeted rows per step, and
the seeds are not. The comparison with the twin-term holdout is between two recipes as bundles on one parent and
language: it cannot say that the twin term is inert or necessary. The 1,000-step save inside a 2,000-step run is
not a matched 1,000-step run. The sweep scales the pharyngealisation vector for EVERY pharyngealised segment of a
sentence (the sweeps of readout 15 scaled one token): the two are compared in direction, not in size.
**Checked before queueing (13 December, both workers):** the anchor's SHA-256 is equal on both; the donor and
replay manifests are equal on both; by PARSED segments (base z or s with the pharyngealised feature, the encoder's
own parser) 1,218 donor rows hold one — spellings zˤ 787, sˤ 258, zˤː 137, sˤː 88 — and the revision-6 exclusion
removes all 1,218; the replay pool (11,412 rows, seven languages) holds none; the three panels have equal hashes
on both workers. The dev rows are not filtered and are not trained on.
**Readout.** Worker 1, `experiments/nc1/readout_arms.sh c1 …` with the arms `PXZS1`, `PXZS2`, their `-1k`,
`-M000`, `-M050`, `-M075`, `-M125`, `-M150` and `-EMA` arms (joint tables per panel; parent-language recognition
for `PXZS1`, `PXZS2`); verification before quoting: `reviews/20261213_trackc/MUSE_VERIFY.md`.
**Predictions, before any file exists** (the coordinator's; the reviewer's own, in its report, are close):
(i) both seeds pass G1-G3; (ii) at strength 1 plain marks the held-out zˤ LESS than the twin arms (55-95 of 150)
and keeps the base BETTER (decoded z ≥ 110 in both seeds — no seed loses the base as twin seed 2 did); joint
45-80; (iii) held-out sˤ joint 8-18; (iv) outcome C2 — prediction (iii) keeps sˤ under A's 20 — or C1 if (v) lifts zˤ joint to 60 with the base kept; (v) from strength 1 to 1.5 marking
rises by at least 15 tokens in both seeds and decoded z stays ≥ 95 (the twin arms lost the base there);
(vi) L ≥ 40 in both seeds: the marking comes through the modifier lane, not from the context.

### Block C1, amendment of 13 December: third and fourth seed queued before any C1 outcome is read
The outcome rules above name "a third seed before anything else" for outcome C2, which is also the outcome
predicted. Every earlier holdout result of this track turned on ONE seed (twin seed 2 lost the base). So the third
and fourth seed are queued now, before `PXZS1` / `PXZS2` are read, on worker 2: `PXZS3` (seed 20261211) and
`PXZS4` (seed 20261212) — the specification of `PXZS2` with only the seed and the arm name changed (same anchor,
rows, exclusion, steps, panels, sweep, evaluator pin; `reviews/20261213_night/specs/spec_w2_c1b.json`, 48 entries,
5.2 GPU-hours as estimated).
**How they are read (fixed now).** (1) The two-seed outcome of `PXZS1` / `PXZS2` is stated first, exactly by the
rules above, and is not revised. (2) The four-seed reading uses the SAME gates and thresholds on the four-seed
mean, with "neither seed" read as "no seed"; it is reported beside the two-seed outcome. If the two disagree, the
four-seed reading decides which follow-up is run and the disagreement is stated as the block's seed sensitivity.
(3) A gate failing in `PXZS3` or `PXZS4` makes the four-seed reading "not readable" for that outcome and leaves
the two-seed outcome standing. No rule is added and no threshold moves. Prediction: the four seeds agree within
25 tokens on held-out zˤ joint, and none loses the base (decoded z ≥ 100 of 150 in all four).


===== reviews/20261213_night/specs/spec_w1_f2.json =====
{
 "tag": "f2",
 "hypothesis": "Block F2 (docs/SUPERVISED_TRACK.md section 17): the French learning curve at three hours, plain supervision, 4,000 steps, two seeds; checkpoints at 500, 1,000, 2,000, 3,000, 4,000.",
 "entries": [
  {
   "id": "FX3-TRAIN",
   "step": "train",
   "args": [
    "FX3",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
    "--scope",
    "joint",
    "--max-donor-rows",
    "100000",
    "--max-replay-rows",
    "3000",
    "--flow-batch-multiplier",
    "4",
    "--seed",
    "20261209",
    "--twin-weight",
    "0",
    "--parent-weights",
    "ema",
    "--steps",
    "4000",
    "--save-every",
    "500,1000,2000,3000,4000",
    "--no-initial-save"
   ],
   "gpu_h": 1.3,
   "env": {
    "UPB_GATE_STAGE": "R6P",
    "UPB_DONOR_MANIFEST": "$HOME/upb-runtime/exp/s1/fr_dose/R3.jsonl",
    "UPB_DONOR_DEV_MANIFEST": "$HOME/upb-runtime/exp/s1/fr_dose/dev.jsonl",
    "UPB_DONOR_LANGUAGE": "fr",
    "UPB_DONOR_RECEIPT": "$HOME/upb-runtime/exp/s1/fr_dose/R3.receipt.json"
   },
   "timeout_s": 10800
  },
  {
   "id": "FX3-FR4000",
   "step": "gen-lang",
   "args": [
    "FX3",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_004000.pt",
    "fr4000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3-FR2000",
   "step": "gen-lang",
   "args": [
    "FX3",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_002000.pt",
    "fr2000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3-FR1000",
   "step": "gen-lang",
   "args": [
    "FX3",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_001000.pt",
    "fr1000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3-FR0500",
   "step": "gen-lang",
   "args": [
    "FX3",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_000500.pt",
    "fr0500",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3-EMA-FR4000",
   "step": "gen-lang",
   "args": [
    "FX3-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_004000.pt",
    "fr4000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3-EMA-FR2000",
   "step": "gen-lang",
   "args": [
    "FX3-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_002000.pt",
    "fr2000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX34k-PV",
   "step": "preserve",
   "args": [
    "FX34k",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_004000.pt"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX32k-PV",
   "step": "preserve",
   "args": [
    "FX32k",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_002000.pt"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX34k-EMA-PV",
   "step": "preserve",
   "args": [
    "FX34k-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3/train/checkpoint_004000.pt"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3-TRAIN"
   ]
  },
  {
   "id": "FX3b-TRAIN",
   "step": "train",
   "args": [
    "FX3b",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
    "--scope",
    "joint",
    "--max-donor-rows",
    "100000",
    "--max-replay-rows",
    "3000",
    "--flow-batch-multiplier",
    "4",
    "--seed",
    "20261210",
    "--twin-weight",
    "0",
    "--parent-weights",
    "ema",
    "--steps",
    "4000",
    "--save-every",
    "500,1000,2000,3000,4000",
    "--no-initial-save"
   ],
   "gpu_h": 1.3,
   "env": {
    "UPB_GATE_STAGE": "R6P",
    "UPB_DONOR_MANIFEST": "$HOME/upb-runtime/exp/s1/fr_dose/R3.jsonl",
    "UPB_DONOR_DEV_MANIFEST": "$HOME/upb-runtime/exp/s1/fr_dose/dev.jsonl",
    "UPB_DONOR_LANGUAGE": "fr",
    "UPB_DONOR_RECEIPT": "$HOME/upb-runtime/exp/s1/fr_dose/R3.receipt.json"
   },
   "timeout_s": 10800,
   "depends": [
    "FX34k-EMA-PV"
   ]
  },
  {
   "id": "FX3b-FR4000",
   "step": "gen-lang",
   "args": [
    "FX3b",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_004000.pt",
    "fr4000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b-FR2000",
   "step": "gen-lang",
   "args": [
    "FX3b",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_002000.pt",
    "fr2000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b-FR1000",
   "step": "gen-lang",
   "args": [
    "FX3b",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_001000.pt",
    "fr1000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b-FR0500",
   "step": "gen-lang",
   "args": [
    "FX3b",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_000500.pt",
    "fr0500",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b-EMA-FR4000",
   "step": "gen-lang",
   "args": [
    "FX3b-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_004000.pt",
    "fr4000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b-EMA-FR2000",
   "step": "gen-lang",
   "args": [
    "FX3b-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_002000.pt",
    "fr2000",
    "$HOME/upb-runtime/exp/s1/fr_dose/eval.jsonl",
    "fr"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b4k-PV",
   "step": "preserve",
   "args": [
    "FX3b4k",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_004000.pt"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b2k-PV",
   "step": "preserve",
   "args": [
    "FX3b2k",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_002000.pt"
   ],
   "gpu_h": 0.15,
   "depends": [
    "FX3b-TRAIN"
   ]
  },
  {
   "id": "FX3b4k-EMA-PV",
   "step": "preserve",
   "args": [
    "FX3b4k-EMA",
    "$HOME/upb-runtime/exp/nc1/FX3b/train/checkpoint_004000.pt"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "FX3b-TRAIN"
   ]
  }
 ]
}
===== reviews/20261213_night/specs/spec_w2_c1b.json (first arm's 24 entries; the second arm is identical with PXZS4 / seed 20261212 and its training depends on PXZS3-EMA-ZX) =====
[
{
"id": "PXZS3-TRAIN",
"step": "train",
"args": [
"PXZS3",
"$HOME/fable-upb-staging/regression/upb_native_r9/runs/FROM-PEER/W2-HYBRID/checkpoint_008000.pt",
"--scope",
"joint",
"--max-donor-rows",
"3000",
"--max-replay-rows",
"3000",
"--flow-batch-multiplier",
"4",
"--twin-weight",
"0",
"--parent-weights",
"ema",
"--seed",
"20261211",
"--steps",
"2000",
"--save-every",
"1000,2000",
"--no-initial-save",
"--exclude-donor-segments",
"zˤ,sˤ"
],
"gpu_h": 0.45,
"env": {
"UPB_GATE_STAGE": "R6P"
},
"timeout_s": 7200
},
{
"id": "PXZS3-ZX",
"step": "gen",
"args": [
"PXZS3",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-SX",
"step": "gen",
"args": [
"PXZS3",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"sx",
"$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
"c89b99e"
],
"gpu_h": 0.1,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-HX",
"step": "gen",
"args": [
"PXZS3",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"hx",
"$HOME/upb-runtime/exp/nc1/panels/kab_hx.jsonl",
"c89b99e"
],
"gpu_h": 0.12,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M000-DERIVE",
"step": "modscale",
"args": [
"PXZS3-M000",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"22",
"0"
],
"gpu_h": 0,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M000-ZX",
"step": "gen",
"args": [
"PXZS3-M000",
"$HOME/upb-runtime/exp/nc1/PXZS3-M000/chimera.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-M000-DERIVE"
]
},
{
"id": "PXZS3-M000-CLEANUP",
"step": "cleanup",
"args": [
"PXZS3-M000"
],
"gpu_h": 0,
"depends": [
"PXZS3-M000-ZX"
]
},
{
"id": "PXZS3-M150-DERIVE",
"step": "modscale",
"args": [
"PXZS3-M150",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"22",
"1.5"
],
"gpu_h": 0,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M150-ZX",
"step": "gen",
"args": [
"PXZS3-M150",
"$HOME/upb-runtime/exp/nc1/PXZS3-M150/chimera.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-M150-DERIVE"
]
},
{
"id": "PXZS3-M150-SX",
"step": "gen",
"args": [
"PXZS3-M150",
"$HOME/upb-runtime/exp/nc1/PXZS3-M150/chimera.pt",
"sx",
"$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
"c89b99e"
],
"gpu_h": 0.1,
"depends": [
"PXZS3-M150-DERIVE"
]
},
{
"id": "PXZS3-M150-CLEANUP",
"step": "cleanup",
"args": [
"PXZS3-M150"
],
"gpu_h": 0,
"depends": [
"PXZS3-M150-ZX",
"PXZS3-M150-SX"
]
},
{
"id": "PXZS3-M050-DERIVE",
"step": "modscale",
"args": [
"PXZS3-M050",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"22",
"0.5"
],
"gpu_h": 0,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M050-ZX",
"step": "gen",
"args": [
"PXZS3-M050",
"$HOME/upb-runtime/exp/nc1/PXZS3-M050/chimera.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-M050-DERIVE"
]
},
{
"id": "PXZS3-M050-CLEANUP",
"step": "cleanup",
"args": [
"PXZS3-M050"
],
"gpu_h": 0,
"depends": [
"PXZS3-M050-ZX"
]
},
{
"id": "PXZS3-M125-DERIVE",
"step": "modscale",
"args": [
"PXZS3-M125",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"22",
"1.25"
],
"gpu_h": 0,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M125-ZX",
"step": "gen",
"args": [
"PXZS3-M125",
"$HOME/upb-runtime/exp/nc1/PXZS3-M125/chimera.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-M125-DERIVE"
]
},
{
"id": "PXZS3-M125-CLEANUP",
"step": "cleanup",
"args": [
"PXZS3-M125"
],
"gpu_h": 0,
"depends": [
"PXZS3-M125-ZX"
]
},
{
"id": "PXZS3-M075-DERIVE",
"step": "modscale",
"args": [
"PXZS3-M075",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"22",
"0.75"
],
"gpu_h": 0,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-M075-ZX",
"step": "gen",
"args": [
"PXZS3-M075",
"$HOME/upb-runtime/exp/nc1/PXZS3-M075/chimera.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-M075-DERIVE"
]
},
{
"id": "PXZS3-M075-CLEANUP",
"step": "cleanup",
"args": [
"PXZS3-M075"
],
"gpu_h": 0,
"depends": [
"PXZS3-M075-ZX"
]
},
{
"id": "PXZS3-1k-ZX",
"step": "gen",
"args": [
"PXZS3-1k",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_001000.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-1k-SX",
"step": "gen",
"args": [
"PXZS3-1k",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_001000.pt",
"sx",
"$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
"c89b99e"
],
"gpu_h": 0.1,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-PV",
"step": "preserve",
"args": [
"PXZS3",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"c89b99e"
],
"gpu_h": 0.15,
"depends": [
"PXZS3-TRAIN"
]
},
{
"id": "PXZS3-EMA-ZX",
"step": "gen",
"args": [
"PXZS3-EMA",
"$HOME/upb-runtime/exp/nc1/PXZS3/train/checkpoint_002000.pt",
"zx",
"$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
"c89b99e"
],
"gpu_h": 0.2,
"env": {
"UPB_GEN_WEIGHTS": "ema"
},
"depends": [
"PXZS3-TRAIN"
]
}
]