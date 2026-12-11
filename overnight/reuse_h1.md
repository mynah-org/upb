# H1: cross-lingual and novel-context reuse of Kabyle-acquired phones (worker A main lane, 2026-12-04)

Evidence type: calibrated Kabyle hidden-state probes plus the wav2vec2 espeak recogniser. **Nothing was listened to.**
Generation only; no training. All new files are in `~/fable-upb-staging/regression/reuse_h1/` on worker A.
Results land in `regression/night/H1_reuse.{txt,json}`; the probe scores are in `H1_scores.{json,log}`.

## 1. Status at hand-off

- Queued on worker A's main lane (`persistent_dgx1.json`, appended at 07:40 UTC):
  - `H1-reuse-gen`: GPU. Its run dir is `worker-runtime/dgx1/runs/H1-reuse-gen-20261204T084040Z`. I checked that it
    started: the in-job GPU preflight passed (`PREFLIGHT_OK`, items/realcal/prereg hashes printed) and generation is
    running.
  - `H1-reuse-summary`: CPU only. It waits up to 240 min for the detached scoring, then applies the pre-registered rule.
- Measured rate at 07:46 UTC: 200 generations in 265 s (≈1.3 s each, GPU shared with lane 2). At that rate:
  - All ≈ 3,100 planned generations (all phases) take ≈ 67 min, inside the 80-min budget. The budget stops the job
    cleanly if lane 2 slows it down.
  - CPU scoring of ≈ 3,100 records (wav2vec2-large, 6 threads) is estimated at 60–90 min.
  - Expected result around 10:00–10:30 UTC. NOT VERIFIED.
- Results: see section 7 (filled in only if available before I stopped).
- Lane 2, the workers, tmux and existing entries were not touched.

## 2. Pre-registration (written before any H1 audio)
The full text is `regression/reuse_h1/PREREG_H1_20261204.md` (sha256 7163ca74…). It also has a revision log: the nonce
pools were enlarged before generation, after a synthetic smoke showed they were under the rule's minimum. The reading rule
was not touched.

### Items
`items.json`, sha256 924d8c94…: 573 texts and 322 pairs. Builder: `h1_build.py`, deterministic.

**Host pairs**
- Source sentences: `data/eval_clean/clean/test.jsonl` (condition clean), plus the `data/mls23clean/dev.jsonl` rows that
  have a separate prompt (continuation splits). Windows are ≤ 8 words.
- Each pair edits exactly one plain phone into its marked Kabyle member: k→q, z→zˤ, ð→ðˤ, h→ħ, ʁ→ʕ.
  - The phone is word-medial, in a word that is neither first nor last in the window.
  - The edit is checked with stit `expected_phones`: the two phone lists differ at that index only.
- A sentence gives at most 2 edits per contrast. The unedited window is a shared control, and the unit for every interval
  is the sentence.
- Host voice: the row's clean prompt. Host language tag.

| contrast | calibrated pool (cs de en es fr it) | exploratory (nl pl pt ru) | nonce |
|---|---|---|---|
| q\|k | 60 (10 per language) | 24 | 22 (16 medial + 6 final) |
| zˤ\|z | 52 | 24 | 22 (16 medial + 6 initial) |
| ʕ\|ʁ | 32 (fr) | 2 | 16 |
| ðˤ\|ð | 41 (es 30, en 11) | – | 4 (descriptive) |
| ħ\|h | 15 | 4 | 4 (descriptive) |

The data do not reach 40 pairs everywhere: the evaluation rows hold only ~30 sentences per language.

**Nonce frames**
- Word shapes: `lˈV1 P V2` (medial), `ˈP V1 la` (initial, zˤ), `lˈV1 P` (final, q).
- Vowels are host vowels (it / es / fr / de). Each frame was chosen so that its vowel context does not occur with that phone
  in the 9,793 Kabyle rows of `run/kab1b/train.jsonl`. Every q nonce frame has both bigrams unseen (e.g. *lˈøqy*,
  *lˈɛqɔ*).
- The frame is inserted after word 2 of a 5-word host carrier. The control is the same frame with the plain phone.

**Host-sentence novelty**
- Of the 254 host edits, only 35 put the marked phone in a (left, phone, right) trigram that occurs in Kabyle training
  words.
- The readout splits the candidate's d by this flag.

**Kabyle ceiling**
- Taken from KR4 (`night/KR4_probes.json`), kab+realign, medial cell, d = hit − plain judged marked:

| contrast | hit | plain judged marked | d |
|---|---|---|---|
| q\|k | .78 | .07 | .72 |
| zˤ\|z | .94 | .08 | .87 |
| ʕ\|ʁ | .92 | .00 | .92 |
| ðˤ\|ð | .96 | .10 | .86 |
| ħ\|h | .99 | .59 | .40 |

**2 × 2 sub-sample**
- 40 calibrated pairs: 20 q|k and 20 zˤ|z, taken only from languages whose cell is usable.
- Kabyle voice: a held-out Kabyle evaluation recording, cycled over speakers.
- "Kabyle tag" means the null language id. That is what the Kabyle rows received during realignment, because `kab` is not
  one of the encoder's 23 languages.

### Systems
All systems use the same texts, prompts, seed 11 and serving settings:
- kab+realign: the candidate (KR2 encoder).
- kab+table: this path has no language tag.
- kab+upb: the released UPB-23 encoder.
- kab+realign_replay: the KR3 replay-only control.
- base+upb: Mixed23 + UPB-23, the floor.

The candidate also runs three extra conditions on the 2 × 2 sub-sample: null tag × host voice, host tag × Kabyle voice,
and null tag × Kabyle voice.

The adapted backbone is Mixed23 plus the K1 delta, applied in memory. It is bit-identical to `kab1b_merged`. Switching
backbones restores a snapshot of the original parameters, so there is no ± float drift.

There is a 4,800 s generation budget, counted from job start on the shared GPU. Work runs in this fixed priority order:
1. Candidate and floor on the calibrated pool.
2. Candidate and floor on the nonce frames.
3. The 2 × 2 sub-sample.
4. Table, upb and replay on the calibrated pool.
5. The rest.

Anything left out is listed in `results.json` under `not_generated`.

### Measures (separate columns)
- Probe hit of the marked member at the edited index.
- False alarm at the same index in the control.
- d = hit − false alarm, with a 95 % bootstrap over sentences.
- Rest-of-sentence PER: edited − control, with the edited word removed from the reference by character alignment.
- Control texts: system vs floor PER.
- First-phone error, empty, frame cap, and voice_cos against the row's real recording.

### Reading rule (fixed)
For each usable contrast × pool:
- **INCONCLUSIVE**: no usable host cell, fewer than 15 scored pairs, or no ceiling.
- **BOUND**: d(candidate) < .15.
- **REUSED**: d(candidate) ≥ .5 × d_kab and ≥ .15, and the floor's d < .15.
- **PARTIAL**: everything else. The reason is printed (for example, the floor also responds).

Host content:
- **PRESERVED**: the paired rest-of-sentence PER delta for the candidate on the calibrated pool has an upper 95 % bound
  ≤ +.03.
- **DEGRADED**: the lower bound is > 0 and the mean is > +.03.
- Otherwise INCONCLUSIVE.

2 × 2 (candidate, ≥ 15 pairs that are complete in all four cells):
- Tag effect = d(null tag) − d(host tag), averaged over voices.
- Voice effect = d(Kabyle voice) − d(host voice), averaged over tags.
- A factor "carries the binding" if its effect is ≥ .15 and its lower 95 % bound is > 0.

## 3. Evaluator check on real host speech (done before generation; `realcal.json`, `h1_realcal.py`)
- Data: 470 real recordings (eval_clean + mls23clean dev) in 10 host languages.
- Measure: the Kabyle probes' false alarm on the **plain** phones, medial cell.
- Usable means FA ≤ .15 on ≥ 20 tokens from ≥ 5 recordings.

| contrast | usable | not usable / too few |
|---|---|---|
| q\|k | all 10: cs .00, de .04, en .03, es .00, fr .03, it .00, nl .02, pl .00, pt .00, ru .00 | – |
| zˤ\|z | de .05, fr .00, it .04, nl .00 | cs .29, pl .24, pt .17, ru .33; en 11 tokens |
| ʕ\|ʁ | fr .01 (174 tokens) | pt .31 |
| ðˤ\|ð | none | **es .26 (85 tokens)**; en 13 tokens |
| ħ\|h | none | de .30 (10 tokens), cs .00 (16 tokens), nl .13 (8 tokens). Prior evidence: German h judged ħ .71 |

Consequences, pre-registered:
- **ħ|h and ðˤ|ð are INCONCLUSIVE in every pool.** They are generated for host-content and descriptive values only.
- zˤ|z can be decided only in de / fr / it (and nl, exploratory).
- ʕ|ʁ can be decided only in fr.
- Probe validity cross-language is still EXPLORATORY. A low false alarm on real plain phones is a necessary condition,
  not a validation of hits.

## 4. Token-interface finding (table path, CPU, in items.json)
- Every marked phone requested in a host word gets its own table row:
  - q: id 1051.
  - ħ: id 1221.
  - ʕ: id 3977.
  - Emphatics are the plain letter followed by the shared modifier row `ˤ` (id 3970). zˤ is z + ˤ; ðˤ is ð + ˤ.
- All of these rows are among the 1,364 rows the Kabyle delta changed. No `<unk>` and no byte fallback anywhere.
- So the table path is not blocked for any host language: the table is shared, and it has no language tag.
- The edit does change the BPE segmentation of the neighbours in most host words. Example: control `ko` (one merged piece)
  becomes `q`, `o` in the edited word. The affected shares are:
  - zˤ: 98 of 98.
  - ðˤ: 45 of 45.
  - q: 57 of 106.
  - ħ: 13 of 23.
  - ʕ: 2 of 50.
- Consequence: on the table path the edited and control texts differ by more than one token, so table-path differences
  confound the phone with re-segmentation.
- The encoder path does not have this problem: it works from per-phone features.
- Side note: in the table, `ˤ` is a single shared row. The table interface is therefore compositional for pharyngealization
  in the same way as the encoder's `pharyngealized` column.

## 5. What was run, and the CPU smokes
STIT first: `stit capabilities --search probe|paired` returned `hidden_state_probe_runner`, `contrast-validate` and
`stit.paired`. The H1 scorer re-uses the existing Kabyle probe code (`kab_probe.py`, `stit.ctc_tail`) and does not
duplicate it. Possible STIT case: "a probe validated on language X has a high false alarm on real speech of language Y",
e.g. ðˤ|ð on Spanish ð .26 and zˤ|z on Czech / Russian z — not yet filed.

Smokes:
- `h1_realcal.py`: smoke on 4 recordings, then the full run.
- The exact job scripts `h1_reuse_gen.sh` (SMOKE=1 DEVICE=cpu) and `h1_reuse_summary.sh`:
  - Preflight OK.
  - 18 phases × 1 text generated.
  - Detached scoring reached `H1_SCORE_DONE`.
  - The summary reached `JOB_DONE`.
- `h1_summary.py` on synthetic scores for all 573 texts. This exercised the bootstrap, rest-of-sentence PER, the 2 × 2
  and the verdict branches. It also found the nonce LOW_POWER design flaw, which was fixed before generation.
- GPU: the job's own preflight passed and generation started.

## 6. Limits (to state with every number)
- The probes are validated on Kabyle speech only, so every cross-language and nonce reading is EXPLORATORY. Usability was
  checked only through false alarms on real plain phones; no host has natively marked phones to check hits.
- The recogniser is calibrated for cs de en es fr it only.
- One seed. No listening.
- The GPU is shared with lane 2, so GPU seconds are wall seconds.
- ðˤ|ð and ħ|h cannot be decided cross-language with these probes.
- The 2 × 2 tests only tag and voice. Phonetic context is tested separately by the nonce pool.

## 7. Results
NOT AVAILABLE at the time of writing. Read `~/fable-upb-staging/regression/night/H1_reuse.txt` on worker A once
`H1-reuse-summary` is PASS (status COMPLETE). If the summary is INCONCLUSIVE, check
`regression/night/H1_scores.log` (scoring) and the gen run's `results.json` (`stopped`, `not_generated`).

## 8. Tamil version (not queued). **Correction to the brief: the Tamil assets needed are ALREADY on worker A**
On worker A:
- `checkpoints/ta2_deltas/lora/delta_004000.safetensors`: the B3 adapter.
- `checkpoints/ta2_merged/hf_v3_ta_lora4000`.
- The realigned Tamil encoder `worker-runtime/dgx1/runs/B5b-realign-ta800-20261203T175627Z/` and its replay-only control
  `B5b-realign-replayonly800-20261203T181240Z/`.
- Tamil probes `regression/ta_acq/ssl_probe_v2/` (`probe_{ʈ_t,ɖ_d,ɻ_r,ɭ_l,ɳ_n}_L{3,6,9,12,18,24}.npz` + `calibration.json`; the B5b readout used L12 — `regression/ta_acq/B5b_L12.json`), with the
  scorer `regression/ssl_probe_score.py`.
- `run/ta2/{plan.json, ta_train_fixed.jsonl, ta_eval_fixed.jsonl}`.
- Hindi rows: eval_clean `hi` 30, `mls23clean/dev` `hi` 23.

The newer Tamil candidate B11 (ta3, `K…`/`B11-ta3-lora4000-*`) exists only on worker B. With worker A's assets, the Tamil
H1 tests the older ta2 / B5b pair.

Exact steps (≈ 35–45 GPU-min; the CPU parts can run now):
1. **Hindi real-speech calibration first.** Copy `h1_realcal.py` → `h1_realcal_ta.py`, changing only these:
   - Probe dir `regression/ta_acq/ssl_probe_v2` with its `calibration.json` layer per pair.
   - Pairs `ʈ|t`, `ɖ|d`, `ɻ|r` and `ɭ|l`.
   - The marked/plain table.
   - The Tamil alignment rules, i.e. the `ssl_probe_score.py` token mapping.

   Run it on `hi` (eval_clean + mls23clean dev) and on `en`.
   - Hindi has ʈ / ɖ natively. On Hindi you can measure **hits** on real ʈ / ɖ as well as false alarms on t / d. This is
     the cross-language validation Kabyle could not have.
   - Usable: FA ≤ .15 and, for Hindi ʈ / ɖ, a hit ≥ .70 on ≥ 20 tokens.
2. Items: `h1_build.py` with `PAIRS = {ɻ|r (r/ɹ/ɾ→ɻ), ɖ|d, ʈ|t, ɭ|l}`, `CAL=["en"]`, `EXP=["hi"]`.
   - Hindi is exploratory content-wise: the recogniser is not calibrated for hi.
   - Edits in en (d→ɖ, t→ʈ, l→ɭ, ɹ→ɻ). For hi, use only the l→ɭ and r→ɻ edits; ʈ / ɖ are native there, so the hi test of
     those is the real-speech calibration.
   - Seen contexts from the Tamil rows of `run/ta2` (the training manifest the B3 adapter used; `run/ta2/spec.json` names only the ɭ|l target, so take every phone from the Tamil rows of `run/ta2/ta_train_fixed.jsonl`, plus `train.jsonl` if present on worker A — NOT VERIFIED which file the B3 trainer read).
3. Generation: `h1_gen.py` with `ENC = {upb, realign: B5b-realign-ta800-…, realign_replay: B5b-realign-replayonly800-…}`
   and `DELTA = checkpoints/ta2_deltas/lora/delta_004000.safetensors`.
   - Same phases and priority, with a budget of 2,400 s.
   - The Kabyle voice becomes a Tamil voice (`run/ta2/ta_eval_fixed.jsonl` prompts).
   - Tamil is also not one of the 23 encoder languages, so its tag is likewise null.
4. Scoring and summary: replace `h1_core.Scorer` probes with the Tamil ones; take the ceiling from the B5b readout
   `regression/ta_acq/B5b_L12.json` (lora4000+realign_ta cells).
5. Queue on the main lane as `H1ta-reuse-gen` / `H1ta-reuse-summary`, with the same job-script pattern (pinned RUNS,
   in-job preflight, detached scoring).

Not done tonight: none of the Tamil files was written. I prioritised getting the Kabyle H1 running within the time box.

## Files (worker A, `~/fable-upb-staging/regression/reuse_h1/`)
`PREREG_H1_20261204.md`, `items.json`, `realcal.json` (+ `realcal.log`), `h1_core.py`, `h1_build.py`, `h1_realcal.py`,
`h1_gen.py`, `h1_score.py`, `h1_summary.py`, `h1_reuse_gen.sh`, `h1_reuse_summary.sh`, `queue_entries.json`,
`smoke/` (CPU smokes, synthetic summary, superseded item builds).
