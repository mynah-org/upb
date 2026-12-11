# UPB — Integration plan toward a stronger candidate (2026-12-04)

Track: **worker B (DGX2), stabilisation and integration.** Basis: Sol §B, Opus §B, `reviews/20261204/CROSS_REVIEW.md`.

Rules:
- The frozen gates stay unchanged (`regression/adapt_gate.py`, rule sha dd3d752c; `regression/preserve_gate.py`).
- Mixed23 and UPB-23 stay immutable.
- No release.
- A gate PASS is reported together with its NOT_MEASURED dimensions.

## Principle

Two successive candidates, one frozen panel, a few factorial cells. No new isolated experiments.

- **C1, the generation candidate:** Mixed23 + UPB-23 S1 with fixes only at generation time. It needs no new training
  except the head refit.
- **C2, the acoustic candidate:** C1's generation policy on top of an acquisition backbone (Tamil + Kabyle) that has
  passed the full gate.

## Step 0 — finish what is running on worker B (no change)

PX-ta-eval → PX probes → PX-{kab,k1,ta}-fullgate → selectors → CUM3 (only if both selectors PASS) → readouts → costs.

Read the results with the decision table in `overnight/power_and_reconnect.md`. INCONCLUSIVE does not unlock.

Housekeeping: mark TAE-fit / eval / gate / fullgate as SKIPPED, with a note "superseded by TAE2-fit + PX". Never
delete them.

## Step 1 — freeze one shared panel (CPU, ~1 h)

- Disjoint calibration / selection / final partitions.
- Strata, each labelled separately:
  - fresh ≤ 16-phone words;
  - the same words in carriers;
  - ordinary sentences;
  - independent same-speaker prompts;
  - aligned continuations;
  - a stratum of the reproducible echo cases.
- Deciding content panel: the 6 calibrated languages. Integrity / EOS is recorded for every covered language.
- Reuse the PX extended items.
- Add independent short Tamil speakers if any exist; otherwise the Tamil short stratum stays explicitly LOW_POWER.
  Today's 50 short items come from 2 speakers, and 44 of them have training-set sentences.
- Run `stit training-contract` on every manifest used, and `stit coverage-loss` on the cleaned builder. The clean
  builder must stop losing hours: use independent same-speaker prompts where start/rest splitting loses coverage.
- Pre-register the readout before any generation.

## Step 2 — C1 generation factorial (worker B, ~3 GPU-h)

On S1 (UPB-23 seed1), a 2 × 2 × 2 factorial:
- prompt window + gain, vs the same with a pause-aware boundary;
- joint 2×4→3 vs tv3;
- stock head vs refit-2.

That is 8 cells, plus two anchor rows: raw legacy and SHORT_SAFE. Then:
- on Mixed23: the anchor + the two finalists + the winning policy with the stock head;
- winner vs anchor on the normal-sentence panel.

Measure:
- active-speech emptiness separately from unrecognised speech;
- last phone / word;
- echo, with known positive and negative clips;
- caps and trail;
- speaker similarity;
- cost per second.

This decides prompt × guidance and guidance × EOS. Owner decision afterwards: which policy becomes the research
default.

## Step 3 — post-adaptation procedure (Q2), on adapted backbones

On each adapted candidate (B11 Tamil, KC-1500, plus K1 as the known-bad control), a 2 × 2: guidance (joint vs tv3)
× head (frozen vs refitted on that backbone).

The generation script with deltas plus dual guidance is still to write. It merges the `dualcfg.py` logic into the
acquisition generation path.

Reading:
- both steps help on all backbones → the standard post-adaptation procedure (playbook + STIT `eos_calibration`
  default);
- only the refit helps → EOS-specific;
- neither helps → short-item data issue.

**Also explain replay-only damage** (cross-review §5.1). Do the replay-only arms recover with a head refit?
- If yes, the frozen `out_eos` + state drift is the second mechanism, and the head refit becomes mandatory after any
  backbone training.
- If no, look at the replay set's size and dose.

## Step 4 — C2 acoustic candidate

1. **Cheapest composition test first (DeepSeek E7):** merge the KC-1500 delta + the Tamil lora1500 delta additively,
   without training (CPU merge + a forward check).
   - Stop rule: if any acquired cell loses > .10 hit rate, or content fails, additive composition is rejected and
     CUM3-joint is the route.
2. EOS head refit on C2's own free-running states, clean prompts only.
3. One encoder realignment for both acquisitions, holding out one emphatic. This doubles as Q5 on a two-language
   backbone.
4. Run the full gate on the final partition, plus the H1 reuse panel, plus the 5c original-language contrasts wherever
   a validated probe exists. The first is the Hindi ʈ / ɖ after Tamil, once the Tamil probes are validated on real
   Hindi.

## Interactions that must be measured (and where)

| interaction | why plausible | where measured |
|---|---|---|
| guidance × EOS head | the head was fitted on the trajectories of specific rules | steps 2, 3 |
| prompt preprocessing × guidance | onset errors sit at the prompt boundary | step 2 |
| adapter × frozen EOS head | Tamil empties from a frame 1–2 EOS spike; replay-only empties | step 3 |
| encoder × backbone adaptation | a realigned encoder is specific to its backbone | step 4.3 |
| short utterances × speaker conditioning | Tamil short items come from 2 speakers; H1 shows the voice changes the phones produced | step 1 (speaker strata), step 4 |
| acquisition × preservation of earlier acquisitions and original contrasts | 5c never measured | CUM3, step 4.4 |

## Budget and order (estimate)

| step | worker B GPU | start condition |
|---|---|---|
| 0 | already queued | — |
| 1 | CPU | now (worker B CPU or worker A CPU) |
| 2 | ~3 h | after PX gates (the GPU is busy until then) |
| 3 | ~2 h + script | after step 2 |
| 4 | ~1.5 h | after CUM3 readout or selectors |

Total ≈ 6–7 GPU-h on worker B over ~1.5 days.
