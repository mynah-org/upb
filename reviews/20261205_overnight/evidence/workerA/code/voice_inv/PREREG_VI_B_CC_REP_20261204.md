# PREREG VI-B CC replication — second training seed, and the realigned-encoder path — 2026-12-04

Written before any training or generation of these jobs. Source result: `regression/night/VI_B.txt`. There, arm CC
(two independent same-speaker prompts + w = 1 relative-MSE consistency, 1,500 steps) reached **SUCCESS** on the TABLE
path with one seed:
- host d +.204 [.12, .289] vs Kabyle-voice d +.214;
- host − floor +.163 [.074, .252];
- in-language retention 1.039 vs RS;
- preserve PRESERVED.

The limits of that readout list "one seed per arm" and "table path only". This preregistration covers both.

## (a) Seed replication: CC2 (table path)
- **Training.** `vib_train.sh {run_dir} CC 20261202`: the CC recipe exactly (plan run/kab1b, LoRA r16 + table, 1,500
  steps, batch 8, target share .5, lr 1e-4 / 2e-4, `--two-prompt consistency --w-consistency 1.0`), with
  `--seed 20261202` instead of 20261201.
  - In train_vi.py the seed drives the LoRA init, the row-sampling RNG, the same-speaker prompt assignment
    (`assign_prompts`) and the second-prompt draw. All four change together. This is the whole training randomness of
    the recipe; the data, plan, steps and loss stay the same.
  - The only code change is an optional third argument of `vib_train.sh`. Without it the script is unchanged.
- **Evaluation.** `vib_eval.sh {run_dir} CC2 TRAIN:VI-B-CC2-train`: table path, same H1KV-x texts / voices / seed 11,
  same KR4 access items, same preserve rows; output `voice_inv/out/CC2`.
- **Readout.** `vib_summary.py` unchanged in rule, on a label root `voice_inv/out_cc2/`:
  - base, K1 and RS are links to the existing evaluations; CC is a link to CC2;
  - the probe model name is read from each directory's `source.json` (`CC2+table`);
  - output `regression/night/VI_B_CC2.{txt,json}`.
  - Check of the summary change: on a root with base / K1 / RS / CC links it reproduces the published VI_B lines for
    base, K1, RS, CC and the CC / RS verdict lines exactly (`smoke_rep/sumtest_VI_B.txt`).
- **Replication rule (fixed now).** The replication holds iff CC2 meets the same SUCCESS rule as CC (PREREG_VI_B
  decision rule, REF = RS):
  1. host d ≥ .5 × Kabyle-voice d;
  2. host − floor lower 95 % > 0;
  3. in-language retention ≥ .8 vs RS overall, and q|k and zˤ|z each ≥ .8 × RS;
  4. preserve not DEGRADED.
- **Other outcomes.**
  - CC2 PARTIAL / NOT SUPPORTED / FAIL → "CC SUCCESS not replicated with a second seed". The verdict is quoted, together
    with the paired seed-1 vs seed-2 host d (same pairs) for descriptive comparison.
  - CC2 INCONCLUSIVE → INCONCLUSIVE.
- The comparison is between the two seeds' verdicts, so there is no multiplicity adjustment.

## (b) Realigned-encoder path for CC (seed 1)
- **Backbone.**
  - The CC seed-1 delta (`VI-B-CC-train-20261204T164303Z/train/delta_001500.safetensors`) merged into a new research
    directory `checkpoints/vib_cc_merged/hf_v3_cc1500` by `kab_realign/mk_kab_merged.py DELTA DST 1500`. The arguments
    are new; with no arguments the K1 merge is unchanged.
  - The script runs its CPU forward-equivalence check (merged == Mixed23 + in-memory delta), which must PASS. This
    preparation is CPU only and runs before queueing.
- **Realignment (`VI-B-CC-realign`).** `jobs/kr_realign.sh` with `KR_MODEL=<merged CC>`: the KR2 recipe unchanged.
  - Released UPB-23 seed1 continued 800 steps by distillation, lr 3e-4, batch 8, layers 4 and 12, trim .10 / .15,
    seed 20261201.
  - Data: `data/kab_realign` (2,296 Kabyle rows + 2,300 corrected-contract replay rows).
  - Only the teacher backbone differs from KR2.
- **Evaluation.** Three labels, all on the ENCODER path. `vib_gen.py` with env VI_ENCODER uses the same items / prompts
  / seed as the table path through generate_with_cpe, with the language-tag rules of the existing encoder evaluations:
  - H1KV-x: the host text's language tag in both conditions (h1kvx_gen "hosttag_kabvoice");
  - KR4 access: null tag (kab_access.py);
  - preserve: the row's language (kab_preserve.py).

  The three labels:

  | label (out/) | backbone | encoder | role |
  |---|---|---|---|
  | `base_enc` | Mixed23 | released UPB-23 seed1 | floor (= H1KV-x `base+upb`) |
  | `K1_enc` | Mixed23 + K1 | KR2-kab-realign800 | reference (= H1KV-x candidate `kab+realign`) |
  | `CC_enc` | Mixed23 + CC (seed 1) | VI-B-CC-realign | arm |

  `base_enc` and `K1_enc` are regenerated with this script, not reused from H1KV / H1KVX, so that every label shares one
  generation path.
- **Readout.** `vib_summary.py` on the label root `voice_inv/out_enc/` (base → base_enc, K1 → K1_enc, CC → CC_enc).
  - `VIB_REF=CC=K1`: RS has no encoder-path realignment, so the retention reference and the PARTIAL comparator for CC are
    K1 on this path. This is stated here, before any data.
  - `VIB_PATH="realigned-encoder path"`.
  - Output `regression/night/VI_B_CC_enc.{txt,json}`.
- **Reported with the same metrics** as the table path:
  - host d, Kabyle-voice d, VE, host − floor, host − K1, VE − K1;
  - in-language hit / FA per validated contrast and retention;
  - preserve verdict;
  - the SUCCESS / PARTIAL / NOT SUPPORTED / FAIL / INCONCLUSIVE verdict of the same rule.
- **Reading (fixed now).**
  - CC_enc SUCCESS → the CC voice-invariance holds on the encoder path too.
  - CC SUCCESS on the table path but not on the encoder path → the encoder realignment (trained on Kabyle-voice data)
    re-introduces or does not transfer the invariance. That is a path-specific result, and it is reported as such.
  - The paired table-vs-encoder comparison (CC vs CC_enc, same pairs) is descriptive.

## Queue (worker A main lane, in order)
1. `VI-B-CC2-train`
2. `VI-B-CC2-eval`
3. `VI-B-CC2-summary` (CPU)
4. `VI-B-CC-realign`
5. `VI-B-enc-base-eval`
6. `VI-B-enc-K1-eval`
7. `VI-B-enc-CC-eval`
8. `VI-B-CC-enc-summary` (CPU)

GPU ≈ 22 + 15–25 + 20 + 3 × (15–25) min ≈ 2.2–3 h; CPU scoring runs inline in the eval jobs.

## Limits
- Kabyle probes are validated on Kabyle speech only; host-language readings are exploratory.
- Two seeds for CC on the table path; one seed on the encoder path.
- One realignment per backbone (seed 20261201).
- No listening.

## Amendment A1 (2026-12-04, after the independent audit; before CC2 training finished, before any CC2 / N15 / encoder-path data)
The SUCCESS rule and the replication rule above are unchanged. Added to both readouts (reported, not deciding):
- **Absolute endpoints.** Each arm vs K1, VD, RS and N15, on the same pairs with a unit bootstrap: Δ host d, Δ
  Kabyle-voice d, Δ VE, and the difference in in-language d (hit − FA) for q|k and zˤ|z.
- **Donor-competence floor.** Each arm vs K1. Met iff Kabyle-voice d ≥ .8 × K1's, and in-language d of q|k and zˤ|z
  ≥ .8 × K1's.
- **Decomposition vs K1.**
  - "host gain with donor-voice competence kept": Δ host lower 95 % > 0 and Δ Kabyle-voice upper 95 % not < 0;
  - "gap closed by LOSING donor-voice competence": Δ Kabyle-voice upper 95 % < 0 without a host gain;
  - "mixed": both;
  - "neither": no host gain and no donor-voice loss shown.
- **New control arm N15** (`VI-B-N15-train` / `-eval`). The K1 recipe at 1,500 steps, with no second prompt, no prompt
  resampling and no consistency loss. It is steps- and compute-matched to RS / CC. Its own verdict uses REF K1, and it
  enters the cc2 readout as an extra reference.
- Applied to the existing seed-1 data as a code check (`smoke_rep/rep2_VI_B.txt`; CC2 / N15 not yet present), the new
  section already reads: CC vs K1 host +.071 [−.019, .162], Kabyle-voice −.296 [−.396, −.198]; donor floor NOT MET
  (Kabyle-voice ratio .42, zˤ|z in-language d ratio .67); decomposition "gap closed by LOSING donor-voice competence".
  This is a re-analysis of published numbers, recorded here so that the CC2 / N15 readout is read against it.
