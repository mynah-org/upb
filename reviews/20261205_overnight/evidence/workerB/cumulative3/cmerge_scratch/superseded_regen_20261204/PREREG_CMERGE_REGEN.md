# C-MERGE-R — matched-generation comparators for C-MERGE: pre-registration
(2026-12-04, written before any regeneration; amends nothing in `PREREG_CMERGE.md`, which stays frozen)

**Label: RESEARCH_ONLY_EOS_LIMITED.** Same lineage rules as C-MERGE: own queue ids `CMERGE-R-*`, own outputs
`regression/cumulative3/out_cmerge_regen/` and the `CMERGE-R-*` run directories. CUM3, its selector, its files and
queue entries are not touched. The merged delta is never a training parent or a production candidate.

## Why
`out_cmerge/CMERGE.txt` is **INCONCLUSIVE**: the generation parity check failed. u7_gen.py did not reproduce the PX
comparator wavs on 1 of 24 pairs (`lora4000 / eval_twin / taf_07894_01855865634 / seed 11`: same length, max |diff|
7.9e-4). By the frozen rule the PX comparators cannot be reused as paired controls. That readout is kept as it is and
is not re-labelled.

This run removes the cause instead of relaxing the rule: it regenerates every comparator with the generator that made
the merged arm.

## What is regenerated (GPU, worker B lane 2, queue id `CMERGE-R-gen`)
- **Generator.** `u7_gen.py` (frozen sha 69dc2e43…), serving table path, Mixed23 hf_v3. Effective config must equal the
  merged arm's (temp .3, cfg 2, eos_threshold −1, eos_countdown 1, n_steps 1, max_frames 375, voice_sec 5). The job
  checks this and writes INCONCLUSIVE otherwise.
- **Items, prompts and seeds.** `cmerge_items.json` (frozen) split by language, so each comparator covers exactly the
  items the frozen combine takes from it. Seeds 11 and 12.
  - Tamil items (680 utterances per system): `base` and `lora4000` (B11, frozen sha a65b2fed…);
  - Kabyle + replay items (2,692 utterances per system): `base` and `t4000` (KC, frozen sha 1a900715…).
  - In total 6,744 utterances, ≈ 1.5–1.9 GPU-h at the measured 0.8–1.0 s per utterance, plus recognition.
- **Merged arm.** It is not regenerated. It is the CMERGE-gen run `CMERGE-gen-20261204T164756Z`, whose delta sha must
  equal 76faf5a6… (checked).
- **Recognition.** `score_recognition.py`, the same recogniser.

## Determinism check (replaces "reproduce the PX wavs"; fixed now)
The merged arm is re-generated on the C-MERGE parity subset with the same u7_gen call: the first 3 eval_twin + 3
eval_seen_word items per language, seed 11, 12 wavs. Each wav is compared with the CMERGE-gen wav using the frozen
`cmerge_parity.py` comparison.
- **PASS** iff every pair exists, has the same length (same frame count, so the same EOS decision) and max |sample
  difference| ≤ 2e-3. The counts IDENTICAL and NUMERIC_ONLY are reported.
- Anything else is **FAIL**, and the readout is INCONCLUSIVE (the frozen readout's rule on `parity.json`).

Why this is a valid criterion:
- Pairing validity needs the comparators and the merged arm to come from the same generator, settings, items, prompts
  and seeds. With regenerated comparators this holds by construction; it no longer depends on reproducing a different
  script's (generate_acquisition) wavs.
- The remaining risk is run-to-run drift of u7_gen itself. That is what the check measures.
- The tolerance only admits float noise at an identical frame count. It cannot hide a changed EOS decision or a
  different item, prompt or seed.

The frozen readout prints this result on its line "generation parity (u7_gen vs PX wavs)". In this lineage that line
means the determinism check above. `results.json` records `parity_kind`.

## Readout (CPU, detached at the end of `CMERGE-R-gen`, so the GPU lane is released)
- The frozen chain of `cmerge_jobs.sh readout`, called by `cmerge_regen.sh readout`, with exactly two changes:
  - comparators: base / ta_orig / kab_orig come from the regenerated runs instead of PX-ta-eval / PX-kab-eval;
  - `parity.json`: the determinism check above.
- Every frozen tool is unchanged and sha-checked (`CMERGE_FROZEN_sha256.txt`): cmerge_combine, preservation,
  preserve_gate, stit_prep, ssl_probe_score + kab_probe_score with token export, adapt_gate (information only),
  cmerge_readout.
- The cross-voice host panel reuses the CMERGE-gen `h1/` generations. base / kab_orig / cmerge were generated together
  there, so they are already matched.
- **Decision rule.** Unchanged from `PREREG_CMERGE.md`:
  - 8 deciding cells;
  - pass = Δd lower 95 % ≥ −.10 and FA-rise upper 95 % ≤ .10;
  - NO_GO / COMPLETE / INCONCLUSIVE as frozen, with the same outcome wording.
- **Outputs.** `out_cmerge_regen/CMERGE_REGEN.{txt,json}`, `out_cmerge_regen/adapt_gate_info.*`,
  `out_cmerge_regen/preserve_gate.json`, `out_cmerge_regen/combined/`. The job refuses to start if any of them exists.
- **Reporting.**
  - Both readouts are reported side by side: CMERGE (INCONCLUSIVE, PX comparators) and CMERGE_REGEN.
  - A cell whose verdict changes between them is named.
  - The single PX/u7 mismatch item is listed.

## Limits
- Those of C-MERGE: EOS-limited parents, one merge rule, probes validated on Tamil / Kabyle speech only, no listening.
- The merged arm and the comparators come from two GPU jobs on the same host. The determinism check covers the
  difference.
- The fallback ladder (PREREG_CMERGE.md Amendment 1) is still not queued automatically. It runs only after a NO_GO from
  this readout.
