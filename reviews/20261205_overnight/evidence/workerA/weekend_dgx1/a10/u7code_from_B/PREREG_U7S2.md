# U7S2 — standalone fresh-panel sentinel: pre-registration (2026-12-04, written before any U7S2 generation)

Status of earlier looks, unchanged and permanent:
- `out/U7S.*` (U7-S-eval): **NO_GO**. Stays the decision of record for the original sentinel.
- `out/U7S_A150*` (U7-SA150-eval): **EXPLORATORY** (second look at an expanded copy of the same q-enriched panel).

U7S2 is the decision instrument for buying the U7 full training. It is a new, fixed-size test on a panel that was never
used. A GO is **reported only**: it does not unlock, edit or reorder the `U7-F-*` queue entries. Unlocking them is a
separate, recorded coordinator decision.

## Why
The original panel's /k/ false-alarm term rested on 9 plain tokens that all co-occur with q in q-selected sentences.
It measured "k next to q", not plain /k/. U7S2 measures false alarms on sentences with plain /k/ and no q at all, from
speakers disjoint from everything used before.

## Checkpoints and systems (frozen)
- base = Mixed23 hf_v3 (sha 08d0698a) + own table.
- a, b, c (core, all required) and d (optional): the 1,500-step sentinel deltas
  `U7-S-train-{a,b,c,d}-*/train/delta_001500.safetensors`.
  - The file shas are recorded in `U7S2_FROZEN_sha256.txt` and checked by the job.
  - No new training.

## Panel (frozen file `u7s2_items.json`, sha in `U7S2_FROZEN_sha256.txt`; builder `u7_evalsets.py --u7s2`)
- **Pool.** `run/kab1b/kab_eval.jsonl` (cv17-test), rows 2–15 s.
  - Excluded: every speaker of `eval_items.json` (any role, 403 speakers), every speaker named in `selection_frozen.json`
    (160), and every speaker of kab1b `train.jsonl` (1,379; zero overlap with cv17-test anyway).
  - Remaining pool: 643 rows, 138 speakers, all with 4–5 recordings.
- **Row classes.**
  - Marked: ≥ 1 unflagged q.
  - Plain-only: ≥ 1 unflagged k and no q segment at all, flagged or not.
  - Unflagged means the same kab_g2p flag rule as the scorer: OK_FLAGS, plus spirant twins.
- **Same-context plain.** A plain-only row with ≥ 1 unflagged k whose key (word position, left neighbour, right
  neighbour) occurs among the unflagged q tokens of the pool's marked rows. The key set is pool-level and fixed before
  selection.
- **One item per speaker** over the whole panel, so units are independent.
  - Allocation follows the salted hash order `u7s2spk`:
    - a speaker with only marked rows goes to marked;
    - a speaker with only plain rows goes to plain;
    - a speaker with both goes to the role further below its quota ratio (marked 60, plain 40); ties go to plain.
  - Row choice uses the hash `u7s2row`; plain prefers a same-context row.
- **Prompt.** Another recording of the same speaker: `assign_prompts` over the whole kab_eval, seed 20261201, exactly
  as the kab_q role of `u7_evalsets.py`. No prompt is a target item.
- **Result of the frozen build (feasibility):**

  | role | items = speakers | q tokens | k tokens | of which same-context k |
  |---|---|---|---|---|
  | kab2_q (marked) | 69 | 72 | 12 (co-occurring, descriptive only) | 8 |
  | kab2_kctx (plain, same context) | 31 | 0 | 36 | 34 |
  | kab2_k (plain, other context) | 15 | 0 | 15 | 0 |

  - 46 independent plain units (51 plain k tokens per seed) against 9 tokens before.
  - 69 marked units.
  - 23 pool speakers had neither class.
  - The plain floor of ≥ 40 independent units is met. No speaker contributes twice.

## Generation and scoring (unchanged code paths)
- **Generation.** `u7_gen.py`: the serving table path, `--cond host`, seeds **11 and 12**. Both seeds of an item belong
  to one unit.
- **Scoring.** `u7_score_inlang.py --roles kab2_q,kab2_kctx,kab2_k`: the unchanged Kabyle L12 neutral probes through
  h1_core.Scorer; judged marked = score > 0.
  - The token export now carries `tok` (the phone index) and `speaker`, so tokens pair across systems by
    (item, seed, tok, pair).
- **Readout.** `u7_readout.py s2`.

## Estimand and decision rule (same numerical bar as the original sentinel)
- **Hit.** The q tokens of marked items judged marked.
- **False alarm (primary).** The k tokens of plain-only items (kab2_kctx ∪ kab2_k) judged marked.
- d = hit − FA. The interval comes from a stratified cluster bootstrap:
  - 2,000 resamples, seed 0;
  - marked units and plain units resampled separately;
  - the **same resample for every system**, so the comparison is paired;
  - unit = item = speaker.
- **GO (status COMPLETE)** iff **every core arm a, b, c** meets all of:
  - Δd vs base ≥ .15;
  - the lower 95 % bound of Δd > 0;
  - FA rise (arm − base) point ≤ .15.
- Otherwise **NO_GO**.
- If generation is not complete (budget, crash), the status is **INCONCLUSIVE**.
- **Reported, not deciding:**
  - the one-sided upper 95 % bound of the FA rise per arm;
  - pairwise b − a, c − a, b − d (and b − c), with paired intervals;
  - an **all-item sensitivity readout**: expected token set = union over systems of scored (item, seed, tok, pair). A
    system's missing token (missing or empty generation, alignment failure) counts as a failure: a marked token as a
    miss, a plain token as a false alarm;
  - descriptive cells: the co-occurring k inside marked items (the original estimand), each plain role separately, and
    ħ|χ, ʕ|ħ, zˤ|z, ðˤ|ð;
  - generation counts (records, < 0.2 s, max-frame caps) per system.

## Power (approximate, stated before data)
- **Basis.** Independent-binomial approximation using the original sentinel's rates (base hit .23; arm hit ≈ .4–.6;
  FA ≈ .05–.10), 69 marked and 46 plain units, two seeds.
  - SE(Δhit) ≈ .055 and SE(ΔFA) ≈ .04, so SE(Δd) ≈ .07. With seed clustering, take ±.13–.16 as the 95 % half-width.
- **What that means.**
  - A true Δd of about .35 (a, b on the original panel) passes almost surely.
  - A true Δd of about .20 passes with about 70–75 % probability.
  - c's original +.28 lies in between.
  - The FA rise is bounded to roughly ±.10 (95 %), against ±.33 before.
- The marked pool is exhausted: 85 speakers had any q row; 69 are used and the rest went to the plain role.
  - The panel cannot be enlarged without reusing speakers or the old items. This is the fixed size of the test.

## Safety
- Outputs: `out/U7S2.{txt,json}`. The job refuses to start if either exists.
- Run directory: `U7S2-eval-*`, worker B main lane.
- Every input is sha-checked against `U7S2_FROZEN_sha256.txt`: items, this file, gen, scorer, readout, job script and
  the four checkpoints.
- A CPU smoke ran before this file was frozen, to test the code path only. It used MAX_FRAMES 25, one item per role,
  and the scratch directory `u7s2_scratch/`. Its numbers are meaningless and were not used for anything.

## Limits
- One training seed and one core draw.
- Checkpoints at 1,500 steps, so learning is still under way.
- The probes are validated on Kabyle speech. There was no listening.
- Effective fed speakers and h exposure differ across arms (39.7 / 37.7 / 68.0 / 48.2; h 470 / 2,627 / 927 / 2,334
  draws). Any b − a or b − d reading carries these bundled differences.
- Not covered: Arabic text, Arabic voices and third-voice transfer (left to a later preregistered panel).
