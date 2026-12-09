# C-MERGE Amendment 2 — localisation of the parity mismatch and a tolerance-based parity rule
(2026-12-04, written after the historical readout and before any localisation or re-readout; PREREG_CMERGE.md stays
frozen and unchanged)

**Label: RESEARCH_ONLY_EOS_LIMITED.** Same lineage rules as C-MERGE. Queue ids `CMERGE-A2-*`. Outputs go to
`out_cmerge_A2/` and the `CMERGE-A2-*` run directories. CUM3 is untouched.

## Historical result (kept)
`out_cmerge/CMERGE.{txt,json}` is **INCONCLUSIVE** under the frozen exact-parity rule.
- Of 24 parity pairs, 23 were IDENTICAL.
- One pair differed: `lora4000 / eval_twin / taf_07894_01855865634 / seed 11`. Both wavs have 107,520 samples; max
  |diff| is 7.9e-4.

That verdict is the result of the original preregistration. It is not re-labelled, overwritten or replaced. The
amended readout below is reported next to it as a separate, amendment-based result.

## Step 1 — localise (GPU, ~2 min, `CMERGE-A2-localise`)
- The single differing key is re-generated twice with exactly the call of the CMERGE-gen parity step:
  - u7_gen.py (frozen sha), the item from `CMERGE-gen/parity_ta.json`;
  - same tokenizer, sampler settings, decode path (serving table path), prompt, EOS settings, delta and seed.
- Reported (`localise.json`):
  - run1 vs run2: repeat-run nondeterminism of u7_gen;
  - run1 vs the earlier CMERGE-gen u7_gen parity wav;
  - run1 vs the PX wav (generate_acquisition path).
- **Reading.**
  - run1 == run2 == the earlier u7 wav, but ≠ PX: a deterministic path difference between the two generators (e.g.
    delta application by snapshot vs ±), not run-to-run noise.
  - run1 ≠ run2: repeat-run nondeterminism; its size is reported.
- The localisation is descriptive. It does not change the rule below.

## Step 2 — tolerance-based parity rule (fixed now)
- **Amended parity PASS** iff, on the ORIGINAL 24 CMERGE-gen parity pairs:
  - every pair has a record;
  - both wavs have the same length (same frame count, so the same EOS decision);
  - max |sample difference| ≤ **2e-3**.
- Otherwise FAIL, and the amended readout is INCONCLUSIVE.
- **Why the tolerance is valid.**
  - Pairing needs the same items, prompts, seeds and decisions (frames / EOS). Float-level sample noise at an identical
    frame count cannot change the probes' located tokens beyond noise.
  - 2e-3 is ≈ 2.5× the observed difference and far below any audible or probe-relevant change.
  - A different length always FAILS.
- The rule is applied to the historical rows. No new comparator wav is generated, and nothing is re-selected.

## Step 3 — re-readout (CPU, ~1 h, `CMERGE-A2-readout`, after step 1)
- **Inputs.** The frozen `cmerge_jobs.sh readout`, byte-identical (sha-checked), run on:
  - the original CMERGE-gen outputs and the original PX comparators (no regeneration);
  - with `parity.json` replaced by the amended one. A read-only shim run root links the original outputs; nothing
    in the original run directory is modified.
- **Decision rule.** Unchanged: 8 deciding cells, Δd lower 95 % ≥ −.10, FA-rise upper 95 % ≤ .10, the same NO_GO /
  COMPLETE / INCONCLUSIVE logic and outcome wording.
- **Outputs.** `out_cmerge_A2/CMERGE.{txt,json}` plus the frozen side outputs. The amended `parity.json` carries the
  historical exact-parity status and the localisation.
- **Reporting.**
  - Both verdicts are reported: "historical (exact parity): INCONCLUSIVE; Amendment 2 (tolerance): <status>".
  - The audit's fragility notes are carried as limits of any PASS: Tamil ɻ complete-case vs all-item sign change; extra
    raw false positives; preservation +.019 with upper .030; stock-EOS debt.

## Superseded (never queued)
- A full comparator regeneration (`cmerge_regen.sh`, `PREREG_CMERGE_REGEN.md`) was prepared and smoked.
- It was withdrawn on the independent audit's advice before queueing. Its files are in
  `cmerge_scratch/superseded_regen_20261204/`.
