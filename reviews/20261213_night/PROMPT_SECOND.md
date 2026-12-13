READ-ONLY PRE-QUEUE REVIEW (no tools; answer from the text). Two small blocks are pre-registered for tonight, one per GPU worker (about 1.6 h and 2 h measured; budget 45 GPU-hours free). Both reuse recipes, panels and tools that ran today. As an adversarial methodologist, for each give GO / GO WITH FIXES (concrete, small) / DO NOT QUEUE (why, and what to run instead tonight on that worker). Be proportionate.
A. Section 16.2 (third seed `K0Xc` of the plain Kabyle curve): is replicating after a favourable first reading handled honestly? Is the three-seed statement decidable and free of forking paths? Is it the best use of the worker tonight for the supervised track, given 16.1 and 14.1 (raw / EMA) — or would another already-specified arm teach more?
B. Block C1-F (flat-encoder plain holdout): is it sound to queue the comparator before block C1's outcome is known? Are the gates and the three readings decidable? Is "one parent per architecture" handled correctly? Is dropping the strength sweep right? Any confound from using the flat parent with a recipe tuned on the hybrid one?
C. Specifications: wrong dependency, shared arm directory, EMA arm without its variable (`UPB_GEN_WEIGHTS=ema` must go with an arm named *-EMA), an argument that the smoke should not carry, anything that differs from the cloned recipe besides seed / parent.

===== docs/SUPERVISED_TRACK.md 16.1 and 16.2 =====
### 16.1 Block N2 — first reading (13 December, 12:40 UTC; EMA weights; zˤ panel only; the rest of the block is still being scored)
Generations and trainings behind these numbers are VERIFIED entries of the execution audit on both workers (run at
12:35 UTC). Table `n2_zx_20261213T120141Z.json` on worker 1; gated verdicts by `verdicts.py` with the plan, the
control row `B` taken from its existing raw readout of cycle NC1 as the block prescribes (joint 5 of 150, twin
22 of 24 kept: evaluator SUPPORTED). All arms: 150 of 150 targets and 24 of 24 twins scored.
| arm (EMA) | steps | zˤ joint of 150 | plain z judged marked / kept (of 24) | gated verdict |
|---|---|---|---|---|
| `K0X` (seed 1) | 3,000 / 4,000 | 116 / 110 | 0 / 24 · 0 / 24 | ACQUIRED, twin OK (both) |
| `K0Xb` (seed 2) | 3,000 / 4,000 | 121 / 117 | 0 / 24 · 1 / 24 | ACQUIRED, twin OK (both) |
| `A0` (stage 1 of the chain; q, ħ, ʕ never seen) | 2,000 | 113 | 2 / 24 | ACQUIRED, twin OK |
| for reference: `K0L` / `K0Lb` (EMA, 14.1) | 2,000 | 86 / 101 | — | — |
| real recordings | — | 121 | 1 / 24 | — |
**What this shows (PRELIMINARY until the block's own rules are applied to the full tables):** at 3,000 and 4,000
steps both seeds pass the bar of 100 on the EMA weights with intact twins — the first two-seed pass of plain
supervision on this contrast, at the level of real speech (121). Rule 1 (the curve 2,000 → 4,000, paired) is NOT
applied yet: the 2,000-step EMA panels of `K0X` exist on worker 2 and those of `K0Xb` were queued at 12:17 UTC;
"plateau" is not stated (3,000 is above 4,000 in both seeds by 4-6 tokens: reported, no rule reads it).
OWED: q (rule 2), stopping against steps (rule 3), sˤ, parent languages, the paired tests.
**Rule 4 applied: `A0B0` is ADMITTED** (`A0`: gated ACQUIRED, joint 113 ≥ 86, twin OK, coverage met). Queued on
worker 2 at 12:40 UTC as `SA-n2-A0B0-*` (specification `reviews/20261213_n2/specs/spec_w2_n2_a0b0.json`, written
from the block's table: `A0`'s EMA at step 2,000 — checkpoint hash equal to its training's index — 2,000 steps,
`--exclude-donor-segments ðˤ,tˤ,rˤ,zˤ,sˤ --allow-existing-language`, saved at 1,000 and 2,000; EMA panels as the
block lists them). The second seed `A0b` is being scored (chain `upb-n2b-readout`, worker 1); its second stage
is admitted by the same rule and is not queued yet.

### 16.2 Block N2, amendment: a third seed of the curve (PRE-REGISTERED 13 December, after the first reading 16.1 of the zˤ panel on EMA and before q, stopping, sˤ and the paired rules are read; nothing of it exists)
**Why.** 16.1 is the first two-seed pass of plain supervision on the emphatic (both seeds ACQUIRED at 3,000 and
4,000 steps on EMA), and the 2,000-step reading changed with the weights and split by seed (86 / 101, section
14.1). The step count of a consolidated generation will rest on this curve; two seeds of one parent are thin for
that, and a third seed costs one training.
**Arm**: `K0Xc` — `K0Xb`'s specification with seed 20261211 and nothing else changed (worker 1; 4,000 steps, saved
at 2,000 / 3,000 / 4,000; EMA panels as the block lists them, the 2,000-step panels included);
`reviews/20261213_night/specs/spec_w1_n2c.json`, 13 entries, about 1.6 h by today's measured times.
**Reading (fixed now; the block's rules 1-3 are unchanged and are first stated on the two registered seeds).**
(a) The two-seed reading of the block stands as registered. (b) Three-seed statement, same gates and thresholds by
the gated tool: "ACQUIRED at step t in all three seeds" or the count of seeds that are, per step; rule 1's
CLIMBING / FALLING for three seeds needs all three with the same sign and each p < 0.05, or pooled p < 0.01 with
the same sign in all three; otherwise NOT SHOWN. (c) A VERIFIED run that fails a twin or coverage gate is stated
with its gate; it is never dropped. (d) It was added after seeing 16.1: it is a replication of a favourable
first reading, and is labelled so wherever it is quoted.
**Prediction**: `K0Xc` is ACQUIRED with intact twins at 3,000 and 4,000 steps (joint 105-125) and is under 100 or
split at 2,000.


===== 14.1 FORMAL READING (background) =====
### 14.1 FORMAL READING (13 December, 12:30 UTC; tables `reviews/20261213_ema/tables/formal/`)
Scope: the Kabyle panels (pair probe and greedy base decode — the registered measures; calibrated identity is not
tested here, independent review finding 07) and the parent-language panels. The generations are VERIFIED entries
of the execution audit; the chain's scoring ended complete for the Kabyle panels. The parent-language table was
missing because the paired tool refused "partial" recognition readouts (fixed, re-run: `ema_paired_pv_*`).
**OWED: the gated verdict per arm on each side (rule f: `verdicts.py`), and the French pairs (rule c: the EMA
French recognitions are not scored yet).** "First" = raw, "second" = EMA below.
**(b) EMA CHANGES THE READING (paired p < 0.01)** for:
| arm, contrast, outcome | raw | EMA | discordant raw-only / EMA-only | p |
|---|---|---|---|---|
| `K0L` zˤ joint (of 150) | 108 | **86** | 29 / 7 | 0.0003 |
| `K0L` zˤ marked | 121 | 107 | 18 / 4 | 0.0043 |
| `K0L` plain k kept (of 72) | 51 | 40 | 12 / 1 | 0.0034 |
| `K0b` q marked (of 430) | 144 | 119 | 51 / 26 | 0.0059 |
| `AB6n` q marked (of 433) | 353 | 378 | 24 / 49 | 0.0046 (EMA higher) |
| `B6d` zˤ identity (of 150) | 119 | 131 | 3 / 15 | 0.0075 (EMA higher) |
| anchor G1, q marked (of 432; q is not a sound of the anchor) | 78 | 39 | 55 / 16 | < 0.0001 (fewer spurious marks) |
Pooled over the arms: zˤ marked p 0.0019 and q marked p 0.0005 (EMA marks LESS); zˤ joint p 0.023, q joint p
0.013 (under 0.05, not under the rule's 0.01); no outcome moves in the same direction in six arms with a sign test
under 0.05. Not flagged: `K0Lb` zˤ joint 92 → 101 (p 0.15), `K0` 85 → 69 (p 0.023), `K0b` 72 → 71.
**Consequences (rule b: the statements of readouts 29-35 are restated on EMA before they are used):**
- zˤ joint on EMA: 1,000 steps 69 / 71 (`K0` / `K0b`), 2,000 steps **86 / 101** (`K0L` / `K0Lb`). "More steps
  help" holds on EMA in both seeds (+17, +30). The LEVEL does not: the raw headline "108 and 92, bar of 100 met in
  one seed" becomes "86 and 101, bar met in one seed — the OTHER seed". Neither weight set gives a two-seed pass.
- `K0L`'s EMA weights damage the plain k twin (40 of 72 kept against 51): a twin cost that the raw reading did
  not show.
- The direction of the raw / EMA difference is not constant across arms (`K0L` loses 22 joint tokens, `K0Lb`
  gains 9): the weights to fork from and to export cannot be chosen by a rule of thumb — section 14 item 2 stays
  open, and every later readout names its weights.
**(d) Parent languages** (94 sentences × 2 seeds; error = mean per sentence; EMA against raw):
| arm | error, all languages | error, calibrated languages | at the cap EMA / raw |
|---|---|---|---|
| anchor G1 | +0.009 [−0.003, 0.021] | 0.250 against 0.244: +0.006 [−0.007, 0.020] | **10 / 34** (sentences better 23, worse 2; p 0.00002); calibrated 2 / 22 |
| `K0` | −0.005 [−0.019, 0.008] | +0.003 [−0.013, 0.018] | 21 / 22 |
| `K0L` | −0.003 [−0.013, 0.006] | −0.003 [−0.013, 0.007] | **20 / 9** (worse 10, better 1; p 0.012) |
| `K0Lb` | −0.007 [−0.017, 0.002] | −0.013 [−0.025, −0.0002] | 9 / 6 |
Phone error does not differ between raw and EMA in any arm beyond one interval that barely excludes zero
(`K0Lb`, calibrated, EMA better by 0.013). Stopping does: the anchor's EMA stops far better than its raw weights,
`K0L`'s EMA stops worse — the reversal of section 14.2c, now with its paired test.
**For the release** (G1): raw and EMA have the same automatic phone error (difference +0.006, interval −0.007 to
+0.020 on the calibrated languages) and EMA stops better: the selection of the EMA weights stands, now with the
error table that the release review asked for.


===== docs/NEXT_CYCLE.md Block C1-F =====
## Block C1-F — the plain joint holdout with the FLAT encoder (PRE-REGISTERED 13 December, before any outcome of block C1 is read; nothing of it exists)
**Why now.** Block C1's written follow-ups name "the same holdout with the flat encoder under plain supervision"
for outcome A, for outcome C1 (swept) and for a four-seed C2 of cause (a): it is the comparator that says whether
whatever plain supervision does for a held-out pair needs the hybrid encoder. It needs no C1 result to be
specified, and worker 2 has no other reviewed Track C work for the night. Under outcome B (no composition) it is
reported as the flat reference of a negative result and decides nothing.
**Arms**: `PFZS1` (seed 20261209), `PFZS2` (seed 20261210), worker 2 — block C1's recipe exactly (`--scope joint
--max-donor-rows 3000 --max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema
--exclude-donor-segments zˤ,sˤ`, 2,000 steps, saved at 1,000 and 2,000, stage `R6P`) from the flat control
anchor **W2-FLAT** step 8,000 (sha256 `43d28723…`, `docs/MODEL_REGISTRY.md`) instead of W2-HYBRID. A 6-step
smoke of the same recipe runs first and the trainings depend on it (the standalone runner has not trained a flat
parent before: if it refuses, the block stops there and nothing is concluded). No strength sweep: the flat
encoder has no modifier vector. Panels, RAW primary as in C1: zˤ, sˤ, ħ / q at 2,000; zˤ, sˤ at 1,000; parent
languages; zˤ on EMA. `reviews/20261213_night/specs/spec_w2_c1f.json`, 17 entries, about 2 h measured.
**Gates** (block C1's G0-G3 at strength 1, same thresholds, each seed): coverage ≥ 0.9; at most 8 of 146 zˤ-panel
generations at the cap; plain z judged marked ≤ 5 of 24 and decoded z ≥ 20 of 24, plain s ≤ 4 of 45 and ≥ 36 of
45; the seen q ≥ 40 of 109 with plain k judged q ≤ 2 of 16. A failed gate in a VERIFIED run makes the block NOT
READABLE, stated with the gate (a flat parent that does not acquire the seen q is itself a result about the
recipe, not about composition).
**Reading (fixed now).** Held-out zˤ joint (marked AND decoded z, of 150) and sˤ joint (of 57), two-seed means,
beside block C1's hybrid four-seed means on the same panels:
- **FLAT COMPOSES TOO**: zˤ joint ≥ 60 with neither seed under 45 — then block C1's outcome A or C1, if it
  holds, is not a property of the hybrid encoder.
- **FLAT DOES NOT**: zˤ joint < 30 in both seeds — then a hybrid result of 60 or more is tied to the encoder (on
  one parent of each kind: a difference between two parents, not yet between two architectures).
- **IN BETWEEN**: anything else; reported, no architectural statement.
The hybrid − flat difference is read only when both blocks pass their gates; each architecture has ONE parent, so
parent-to-parent variance is not estimated (stated with every use). Earlier evidence of the same contrast with the
twin term: flat 7 / 26 / 17 joint against hybrid 80 / 25 / 65 (three seeds, 1,000 steps).
**Prediction**: flat passes the gates and the seen q; held-out zˤ joint 10-35 (FLAT DOES NOT or IN BETWEEN); the
flat arm marks the held-out pair in under 40 of 150.


===== Block C1 (background: gates and outcomes) =====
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
the seeds are not. The comparison with the twin-term holdout is between two
===== spec_w1_n2c.json =====
{
 "tag": "n2c",
 "hypothesis": "Block N2, amendment of 13 December (docs/SUPERVISED_TRACK.md 16.2): third seed of the plain Kabyle curve, identical recipe and panels.",
 "entries": [
  {
   "id": "K0Xc-TRAIN",
   "step": "train",
   "args": [
    "K0Xc",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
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
    "4000",
    "--save-every",
    "2000,3000,4000",
    "--no-initial-save"
   ],
   "gpu_h": 0.8,
   "env": {
    "UPB_GATE_STAGE": "R6P"
   },
   "timeout_s": 10800
  },
  {
   "id": "K0Xc4k-EMA-ZX",
   "step": "gen",
   "args": [
    "K0Xc4k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_004000.pt",
    "zx",
    "$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc4k-EMA-QX",
   "step": "gen",
   "args": [
    "K0Xc4k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_004000.pt",
    "qx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_qx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.25,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc4k-EMA-SX",
   "step": "gen",
   "args": [
    "K0Xc4k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_004000.pt",
    "sx",
    "$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc4k-EMA-HX",
   "step": "gen",
   "args": [
    "K0Xc4k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_004000.pt",
    "hx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_hx.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.12,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc4k-EMA-PV",
   "step": "preserve",
   "args": [
    "K0Xc4k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_004000.pt",
    "c89b99e"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc3k-EMA-ZX",
   "step": "gen",
   "args": [
    "K0Xc3k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_003000.pt",
    "zx",
    "$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc3k-EMA-QX",
   "step": "gen",
   "args": [
    "K0Xc3k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_003000.pt",
    "qx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_qx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.25,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc3k-EMA-PV",
   "step": "preserve",
   "args": [
    "K0Xc3k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_003000.pt",
    "c89b99e"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc2k-EMA-ZX",
   "step": "gen",
   "args": [
    "K0Xc2k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_002000.pt",
    "zx",
    "$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc2k-EMA-QX",
   "step": "gen",
   "args": [
    "K0Xc2k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_002000.pt",
    "qx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_qx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.25,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc2k-EMA-SX",
   "step": "gen",
   "args": [
    "K0Xc2k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_002000.pt",
    "sx",
    "$HOME/fable-upb-staging/regression/upb_native_r9/panels/acq_xz/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  },
  {
   "id": "K0Xc2k-EMA-PV",
   "step": "preserve",
   "args": [
    "K0Xc2k-EMA",
    "$HOME/upb-runtime/exp/nc1/K0Xc/train/checkpoint_002000.pt",
    "c89b99e"
   ],
   "gpu_h": 0.15,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "K0Xc-TRAIN"
   ]
  }
 ]
}
===== spec_w2_c1f.json =====
{
 "tag": "c1f",
 "hypothesis": "Block C1-F (docs/NEXT_CYCLE.md): the plain joint holdout of the two pharyngealised sibilants with the FLAT encoder's parent, two seeds; the comparator of block C1.",
 "entries": [
  {
   "id": "SMOKE-PFZS",
   "step": "smoke",
   "args": [
    "PFZS",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt",
    "--scope",
    "joint",
    "--flow-batch-multiplier",
    "4",
    "--twin-weight",
    "0",
    "--parent-weights",
    "ema",
    "--seed",
    "20261210",
    "--exclude-donor-segments",
    "zˤ,sˤ"
   ],
   "gpu_h": 0.05,
   "env": {
    "UPB_GATE_STAGE": "R6P"
   },
   "timeout_s": 1800
  },
  {
   "id": "PFZS1-TRAIN",
   "step": "train",
   "args": [
    "PFZS1",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt",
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
    "20261209",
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
   "timeout_s": 7200,
   "depends": [
    "SMOKE-PFZS"
   ]
  },
  {
   "id": "PFZS1-ZX",
   "step": "gen",
   "args": [
    "PFZS1",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_002000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-SX",
   "step": "gen",
   "args": [
    "PFZS1",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_002000.pt",
    "sx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-HX",
   "step": "gen",
   "args": [
    "PFZS1",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_002000.pt",
    "hx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_hx.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.12,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-1k-ZX",
   "step": "gen",
   "args": [
    "PFZS1-1k",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_001000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-1k-SX",
   "step": "gen",
   "args": [
    "PFZS1-1k",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_001000.pt",
    "sx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-PV",
   "step": "preserve",
   "args": [
    "PFZS1",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_002000.pt",
    "c89b99e"
   ],
   "gpu_h": 0.15,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS1-EMA-ZX",
   "step": "gen",
   "args": [
    "PFZS1-EMA",
    "$HOME/upb-runtime/exp/nc1/PFZS1/train/checkpoint_002000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS2-TRAIN",
   "step": "train",
   "args": [
    "PFZS2",
    "$HOME/fable-upb-staging/regression/upb_native_r9/runs/W2-FLAT/train/checkpoint_008000.pt",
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
    "20261210",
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
   "timeout_s": 7200,
   "depends": [
    "PFZS1-TRAIN"
   ]
  },
  {
   "id": "PFZS2-ZX",
   "step": "gen",
   "args": [
    "PFZS2",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_002000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-SX",
   "step": "gen",
   "args": [
    "PFZS2",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_002000.pt",
    "sx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-HX",
   "step": "gen",
   "args": [
    "PFZS2",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_002000.pt",
    "hx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_hx.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.12,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-1k-ZX",
   "step": "gen",
   "args": [
    "PFZS2-1k",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_001000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-1k-SX",
   "step": "gen",
   "args": [
    "PFZS2-1k",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_001000.pt",
    "sx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_sx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.1,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-PV",
   "step": "preserve",
   "args": [
    "PFZS2",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_002000.pt",
    "c89b99e"
   ],
   "gpu_h": 0.15,
   "depends": [
    "PFZS2-TRAIN"
   ]
  },
  {
   "id": "PFZS2-EMA-ZX",
   "step": "gen",
   "args": [
    "PFZS2-EMA",
    "$HOME/upb-runtime/exp/nc1/PFZS2/train/checkpoint_002000.pt",
    "zx",
    "$HOME/upb-runtime/exp/nc1/panels/kab_zx2.jsonl",
    "c89b99e"
   ],
   "gpu_h": 0.2,
   "env": {
    "UPB_GEN_WEIGHTS": "ema"
   },
   "depends": [
    "PFZS2-TRAIN"
   ]
  }
 ]
}