# Conditional continuation: CUM2 bound to the h-balanced Kabyle run, plus a contrastive h/ħ branch (worker B, 2026-12-04)

This was an unattended agent session on worker B (`ssh dgx2`), from 03:41 to 04:10 UTC. Everything is wired into
`persistent_dgx2.json`, so the queue decides what runs next. The evidence is recogniser and probe readouts only; nobody
listened to any audio. Paths below are under `~/fable-upb-staging/` on worker B unless written in full. Only new files
and directories were created. Nothing existing was edited, reordered or deleted, and nothing was pushed or published.
Before and after the session, `regression/adapt_gate.py` has the sha `dd3d752c…` (the frozen rule, unchanged).
`train_r1.py` and `regression/cumulative/cum_jobs.sh` are unchanged. The old `CUM-*` entries stay PENDING and will never
unlock.

## 0. State found at the start (verified in the queue file, 03:56 UTC)

- `AG11-ta3-lora4000-fullgate` ended **INCONCLUSIVE**. The deciding model was lora4000. Completeness was INCONCLUSIVE:
  empty outputs +.0097 [+.0016, +.021] against the .01 limit, and replay frames +.5 % [−9.1, +11.7]. Onset was also
  INCONCLUSIVE: 0.0 [−.146, +.167], 24 items. Content was PASS, Tamil twins PASS, leakage NOT_DETECTED (lower bound).
- `AGTA-select-fullgate` ended **INCONCLUSIVE**. lora4000 was not PASS, so the fallback selected lora1500 (B9). That
  checkpoint's own gate is INCONCLUSIVE only on completeness: empty +.0081 [.000, .019], limit .01. Everything else is
  PASS or NOT_DETECTED.
- `AGK2` ended FAIL, as previewed. `K2-kab1c-lora` started at 03:51 UTC. Then come K2-eval → GK3 → AGK3 → K2-costs.

**Consequence: AGTA-select is terminal INCONCLUSIVE, so `CUM2-prep` can never run, whatever AGK3 gives.** This is the
intended behaviour, and I did not work around it. CUM2 is appended and verified, but it stays blocked. It can only
unlock if the owner appends a new Tamil gate or selection entry and a CUM2-prep variant that depends on it. The 1–2-frame
empty Tamil outputs are what keeps the Tamil gate open.

## 1. Deliverable A: CUM2, the cumulative chain bound to K2 (`run/kab1c`)

New files:
- `regression/cumulative2/`: `mk_cum2.py`, `cum2_jobs.sh`, `combine2.py`, `costs2.py`, `cum2_summary.py`,
  `mk_entries2.py`, `entries_cum2.json`, `cum_tk2_FROZEN_sha256.txt`, `queue_before_append.json`, `test_pf/`.
- `run/cum_tk2/{seqR,seqN,joint}/{plan,train,eval}.json[l]`, `run/cum_tk2/build_summary.json`, `run/cum_tk2/dry/`.

Design. The three arms match `run/cum_tk`, except that every Kabyle role comes from `run/kab1c` (the h-balanced
selection, with h-bearing rows drawn 3×):
- **seqR**: the merged Tamil backbone, then Kabyle. Replay is the kab1b replay plus the same 700 Tamil rehearsal rows
  (same seed). 4000 steps.
- **joint**: Mixed23 to one adapter. The target pool is the Tamil rows listed twice plus the kab1c rows (Tamil share of
  target draws 4542/12080 = 37.6 %; it was 42 % with kab1b because the Kabyle pool grew). Steps = Tamil steps + 4000.
- **seqN**: the kab1c roles verbatim on the merged Tamil backbone, with no rehearsal.

`mk_cum2.py` also asserts that kab1c's eval, replay and train_target roles are identical to kab1b's. So the K1, K2 and
CUM2 readouts use the same items. The independent references are `ta_orig` and `kab_orig`:
- `ta_orig` is the selected Tamil checkpoint (the base of the sequential runs).
- `kab_orig` is **K2 c4000** taken from `K2-kab1c-eval`; it replaces K1 lora4000.

`cum2_jobs.sh` is a copy of `cum_jobs.sh` with these differences:
- It reads `AGTA-select-fullgate` and `AGK3-kab1c-c4000-fullgate`.
- Prep refuses to run unless both are PASS and the Kabyle gate decided `c4000`. It also checks that the K2 eval and delta
  exist and that the run/cum_tk2 plan sha is unchanged.
- It merges into a NEW `run/cum_tk2/models/` directory.
- `RUNS` is pinned to the dgx2 lane.
- The readout is a separate queue job, so the gate verdict becomes a queue status. In queue order, the readouts sit
  after all CUM2 GPU jobs, so they do not delay the GPU arms.
- Readout: combine2 → preservation → STIT → Tamil and Kabyle probes → full gate with
  `--prior ta:ta_orig --prior kab:kab_orig`. That covers cumulative forgetting and twin confusion in both languages,
  including h/ħ against K2. Then costs2 and the summary.
- Outputs: `regression/night/adapt_gate_cum2_<arm>.*`, `cumulative2_summary.*`, and
  `acquisition_costs2.*` (with the `cum2_per_arm` GPU seconds).

Checks done before appending (CPU, `run/cum_tk2/dry/`):
- Plans built with status PASS. Construction asserts passed: no eval filename or eval speaker in training, every row
  present in the manifests, replay contains no Kabyle rows and Tamil rows only as rehearsal.
- `check_rows.py`: the same 88 inherited unresolved rows as before (87 replay with no same-speaker mate, 1 Kabyle twin).
  The trainer drops these.
- STIT preflight on all three arms: rc 0, verdict WARNING. The warnings:
  - Median-duration outliers in the MLS replay groups de, es, fr, it and pt (robust z ≈ 4.1–4.3).
  - 182 validation rows share a transcript with a training row (different audio).

  Both are inherited from the source manifests and are acceptable for read speech (a CV / MLS prompt is read by many
  speakers).
- `train_r1.py --dry-run --device cpu` (24 + 24 rows) on all three arms: DRY_RUN_OK, step-0 parity 0.0, restoration PASS.
  seqR and seqN ran on the existing merged B9 copy (read-only); joint ran on Mixed23.
- A 1-item CPU generation with the seqR dry-run delta: COMPLETE (8 records: base and seqR × 4 roles).
- Failure paths tested by hand: prep with no gates, train with no selection, and readout with no selection each give
  PREFLIGHT_FAILED with rc 0.

Estimated GPU time (same as the prepared chain): seqR ~38 + 45 min, joint ~50–70 + 45, seqN ~35 + 45, for a total of
≈4.2–4.6 GPU-h, which is within the 5 GPU-h budget. The readouts are CPU (timeout 6 h each).

## 2. Deliverable B: the contrastive branch KC (runs only if K2's balancing fails)

### Diagnosis that chose the term (CPU, `regression/kab_contrast/table_drift.{py,json}`)

- Tokenizer (Unigram, 4006 pieces): ħ is its own piece (1221). h appears in the pieces `h`, `ha`, `hi`, `hu`, `▁h`,
  `▁ha`, …; Kabyle counts are ħ 2069 and h 972.
- **The text table is not where the drift is.** In K1-kab1b-lora at step 4000:
  - The h-piece rows moved by 1.5–2 % of their norm, which is the same as every other trained row.
  - The projection of Δ(h row) onto the direction (ħ − h) is ≈ 0 or negative (−.04 … +.02).
  - The cosine between the mean h row and the mean ħ row is .047 before and .050 after.

  So a table-row anchor or margin would not act on the drift. The drift sits in the contextual (LoRA) path, which fits
  the earlier finding that replay h does not move.
- Frame alignment between tokens and audio does not exist in the trainer. That rules out per-phone weighted flow loss
  without a new alignment pass.

### The term (`regression/kab_contrast/train_r1_twin.py`, a copy of `train_r1.py`; the original is untouched)

The term is a twin-contrastive conditional-likelihood margin. It is built as follows:
1. For every Kabyle TARGET row in the batch whose text contains h or ħ (43 % of the kab1c target pool), build a swapped
   text by exchanging h and ħ at every occurrence.
2. Run both texts teacher-forced on the same real audio: text always present, the same voice prompt, the same noise e
   and the same t per frame. The term's RNG is isolated with `fork_rng` and a per-step seed.
3. Compute `Delta = Σ_frames[err(swapped) − err(true)] / n_swapped`, where err is the instantaneous flow-matching
   (LSD "diag") error.
4. Loss: `total += w · mean relu(margin − Delta)`.

Delta > 0 means the audio is explained better by its true h or ħ than by the swapped symbol. That is, the conditioning
separates the two categories in both directions: h rows push h away from ħ, and ħ rows keep ħ.

Weight and margin were fixed before any GPU run:
- **margin 6.0**: K1's ħ rows reach Delta median 5.85. Calibration on 8 + 8 rows × 2 seeds, `twin_check.json`:

  | model | h rows: mean / median | ħ rows: mean / median |
  |---|---|---|
  | Mixed23 | +2.8 / +3.8 | −5.7 / −3.4 |
  | K1 lora4000 | +2.1 / +2.9 | +5.6 / +5.9 |

  So K1 learns ħ and h's separation shrinks slightly; per-row noise is large, with a range of about ±15–20.
- **w 5e-4**: from `grad_scale.json`. At w = 1 the gradient norm of the twin term is 380–2400× that of the main loss
  (9–56 vs ≈ .025). w 5e-4 puts it at about 0.2–1.2× the main loss, and the norm stays far below clip 1.0.

Verification:
- Unit check (`twin_check.json`): status PASS.
  - The hinge is non-zero (11.95) when margin > Delta.
  - Rows without h or ħ never get the term.
  - Text-table gradient appears only on token rows of the true and swapped texts of the twin rows (42 of 42 allowed),
    including the swapped pieces (262, 366 `ha`, 398 `hi`, 466 `h`).
  - LoRA receives gradient: 96 of 192 tensors, i.e. the B factors at init; this is expected with B = 0.
  - RNG isolation holds.
  - 57–94 % of the |diff| mass falls in the top 25 % of frames, so the term localises implicitly.
- CPU dry runs on run/kab1c (24 + 24 rows):
  - Reference `train_r1.py` and the copy at `--w-twin 0` are bit-identical at steps 1 and 2: flow .40597 / .37369,
    eos and grad equal.
  - The run arguments (w 5e-4, margin 6) give the same step-1 flow and eos (RNG isolation), a twin hinge of 3.75,
    Delta h +3.1 and Delta ħ +1.4.
  - All three: DRY_RUN_OK, restoration PASS.

**What it cannot do.** It is a teacher-forced margin on training audio. It does not constrain free-running generation
(CFG, sampling, exposure). It localises frames only implicitly. It never sees the h of other languages (replay rows are
never swapped). The Delta estimate is noisy per row. Whether generated h moves away from ħ is decided only by the probe
and the frozen gate.

### Matched design and chain (`regression/kab_contrast/entries_kc.json` → appended)

- The arm is K2 exactly: run/kab1c, lora r16 on all layers plus the table, 4000 steps, seed 20261201, the same replay,
  `UPB_TRIM_SILENCE=0.10,0.15`, checkpoints every 500. The only addition is the term. **K2 is the control.** The
  evaluation also regenerates K2 c4000 (`k2c4000`) in the same run on the same items, so KC vs K2 is paired within one
  run. A second arm at another weight does not fit the 2.5 GPU-h cap, so it was not added.
- In-job preflights in `kc_train.sh`; any failure writes PREFLIGHT_FAILED and exits 0. In order:
  1. AGK3 is a real gate readout: it decides c4000, its status is FAIL or INCONCLUSIVE, and it has dimension data. A
     plumbing INCONCLUSIVE does not spend GPU.
  2. **AGK3's c4000 5a (twin confusion) is not PASS.** If K2 fails only on content or completeness, the h/ħ objective is
     not the open problem.
  3. The run/kab1c sha and the trainer sha (`kc_FROZEN_sha256.txt`) are unchanged.
  4. The plan status is PASS.
  5. STIT preflight passes.
  6. A GPU dry run with the run's own arguments passes.
- Estimated GPU time: train ≈ 47 min (+43 % compute on the target half) plus an eval with 4 models ≈ 48 min, ≈ 1.6
  GPU-h. The train timeout of 5400 s caps the worst case at ≈ 2.3 GPU-h.

## 3. Entries appended (worker B `persistent_dgx2.json`, 04:06 UTC; 237 → 253 entries; prefix verified unchanged; copy of the queue before the append in `regression/cumulative2/queue_before_append.json`)

| id | depends | allow | pass / fail statuses |
|---|---|---|---|
| CUM2-prep | AGTA-select-fullgate, AGK3-kab1c-c4000-fullgate | PASS | COMPLETE / PREFLIGHT_FAILED, INCOMPLETE |
| CUM2-seqR-train | CUM2-prep | PASS | same |
| CUM2-seqR-eval | CUM2-seqR-train | PASS | same |
| CUM2-joint-train | CUM2-prep, CUM2-seqR-eval | PASS FAIL INCONCLUSIVE FAILED (in-job: selection.json must exist) | same |
| CUM2-joint-eval | CUM2-joint-train | PASS | same |
| CUM2-seqN-train | CUM2-prep, CUM2-joint-eval | any terminal (as above) | same |
| CUM2-seqN-eval | CUM2-seqN-train | PASS | same |
| CUM2-{seqR,joint,seqN}-readout | CUM2-<arm>-eval | PASS | PASS / FAIL (= the full gate verdict) |
| CUM2-costs | the three readouts | any terminal | COMPLETE |
| KC-kab1c-twin-lora | AGK3-kab1c-c4000-fullgate | **FAIL, INCONCLUSIVE** | COMPLETE / PREFLIGHT_FAILED, INCOMPLETE |
| KC-kab1c-twin-eval | KC-kab1c-twin-lora | PASS | PARTIAL, COMPLETE, PASS / PREFLIGHT_FAILED |
| GKC-kab1c-twin-gate | KC-kab1c-twin-eval | PASS, INCONCLUSIVE | PASS / FAIL |
| AGKC-kab1c-twin-t4000-fullgate | GKC-kab1c-twin-gate | any terminal | PASS / FAIL (frozen rule; t4000 decides; t1500 and k2c4000 reported) |
| KC-kab1c-twin-costs | AGKC | any terminal | COMPLETE → `regression/kab_contrast/kc_costs.{json,txt}` |

## 4. Decision table: gate outcome → what the queue will do

| AGTA-select (Tamil) | AGK3 (K2 c4000) | queue action |
|---|---|---|
| **INCONCLUSIVE (actual, terminal)** | PASS | Nothing further on GPU: CUM2 is blocked by AGTA and KC is not allowed. K2-costs runs. Owner decision needed on the Tamil empty-output issue. |
| INCONCLUSIVE (actual) | FAIL, 5a not PASS | KC chain: train → eval → GKC → AGKC → costs (≈1.6 GPU-h). CUM2 blocked. |
| INCONCLUSIVE (actual) | FAIL, 5a PASS (fails only on content or completeness) | KC-lora writes PREFLIGHT_FAILED (no GPU); the KC chain stops. |
| INCONCLUSIVE (actual) | INCONCLUSIVE (real readout, 5a not PASS) | KC chain runs. |
| INCONCLUSIVE (actual) | INCONCLUSIVE from plumbing (no `decides` / `models`) | KC-lora PREFLIGHT_FAILED; nothing on GPU. |
| any | FAILED (rc ≠ 0 or timeout), or the K2 chain stops before AGK3 | Nothing runs (both branches stay PENDING). |
| (hypothetical, needs a new owner entry) PASS | PASS | CUM2: prep → seqR → joint → seqN (≈4.2–4.6 GPU-h) → readouts with full gate → costs. |

If KC's AGKC ends PASS, **no cumulative rebinding happens automatically** (owner decision). To bind the cumulative chain
to the contrastive arm, the owner would need:
- a `CUM3-prep` entry depending on a Tamil gate that is PASS and on `AGKC-kab1c-twin-t4000-fullgate`, allow `["PASS"]`;
- a copy `cum3_jobs.sh` that reads AGKC (`kab_orig_model` = `t4000` from `KC-kab1c-twin-eval`);
- arms rebuilt with the twin trainer (CUM3 train stages calling `train_r1_twin.py` with the same `--w-twin 5e-4
  --twin-margin 6.0`) in a new `run/cum_tk3`;
- CUM3-{seqR,joint,seqN}-{train,eval,readout} entries mirroring CUM2;
- `combine` reading `K` from `KC-kab1c-twin-eval`.

The Tamil side needs its own owner decision first. AGTA is INCONCLUSIVE, so no CUM2 or CUM3 chain can start under the
current rule.

## 5. NOT VERIFIED and limitations

- No GPU run of anything new. CUM2 and KC are verified by CPU dry runs, a 1-item CPU generation (CUM2), a CPU unit check
  and calibration (KC), and hand-tested failure paths. `cum2_jobs.sh readout` / `combine2.py` / `cum2_summary.py` /
  `costs2.py` were not run end to end. They are path and id copies of scripts whose earlier versions were only
  smoke-tested.
- The KC step-time overhead (+43 %) and the 1.6 GPU-h figure are estimates. The actual seconds will be written by
  `KC-kab1c-twin-costs`.
- The KC calibration used 8 h rows and 8 ħ rows × 2 seeds; per-row Delta is noisy. The margin and weight are reasoned
  choices, not tuned. Only one weight is tested (budget).
- The twin term cannot be validated as fixing generation except through the Kabyle probe. The probe is validated on
  Kabyle speech only, and its h cell has 22 sentences; with that power, a PASS needs h ≤ ~.30.
- Every gate keeps `leakage_evaluator_uncalibrated` and `contrast_original_languages_not_measured`. Leakage is a lower
  bound only. The contrasts of the 23 original languages are NOT_MEASURED. There was no listening.
- AGK3 and the K2 outcome were not known when the session ended (K2 training was RUNNING).
- CPU processes this session left running: none. The single waiter has ended.
