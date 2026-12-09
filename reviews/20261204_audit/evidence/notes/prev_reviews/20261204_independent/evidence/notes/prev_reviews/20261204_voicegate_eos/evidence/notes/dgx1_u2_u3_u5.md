# Worker A: U2 (voice-prompt decomposition), U3 (= Q5 held-out emphatic), U5 (K2-clean + shared-symbol design) — 2026-12-04

**Evidence type.** Calibrated Kabyle L12 hidden-state probes (validated on Kabyle speech only) and the wav2vec2 espeak
recogniser (calibrated for cs de en es fr it). Nothing has been listened to. Every job has one seed per system / encoder;
K2-clean has two.

**Where the files are.** Everything new is on worker A under `~/fable-upb-staging/regression/{reuse_u2, holdout_u3,
shared_symbol_u5}/`. Run dirs were created by the queues. No existing file, checkpoint or queue entry was modified.

**Times** are UTC.

## 0. Input read first: H1KV-x (U1) finished before U2 was queued
`regression/night/H1KVX.txt`: 96 complete pairs, 83 units (q|k 59, zˤ|z 37).

| system | VE (Kabyle voice − host voice) |
|---|---|
| candidate kab+realign | +.271 [.16, .382] |
| floor base+upb | −.042 [−.11, .021] |
| kab+table | +.365 [.255, .479] |

- **DID (candidate − floor) = +.313 [.182, .442]. Pre-registered reading: V1 supported.** The voice effect is specific
  to the acquired backbone.
- The encoder needs realignment under the Kabyle voice: DID vs replay +.260 [.13, .39].
- The new-pairs-only sensitivity agrees.
- The floor again shows the hit AND false-alarm rise (.05/.02 → .15/.16), so the probes stay voice-biased.
- So U2 has an effect to decompose.

## 1. U2 — voice-prompt decomposition (main lane, RUNNING)

### Pre-registration
- File: `reuse_u2/PREREG_U2_20261204.md`, sha256 `765df16bc95d…`.
- Readout: `u2_summary.py`, sha `9aac0eb6b49b…`.
- Amended once, BEFORE queueing / generation, with an amendment log in the file:
  - The synthetic smoke showed a problem. On ~85 usable complete pairs, the floor-controlled four-cell CNT / HPR have
    95 % half-widths of ≈ .2. So the original "CNT absent" condition could never be met, even with a true effect of 0.
  - CNT and HPR are now within-candidate two-cell differences, with the voice kind matched within each pair of cells.
  - SPEAKER / CONTENT are now one-sided readings.
  - The four-cell versions are descriptive.

### Design (generation only)
- Pairs: every usable `sub2x2` pair of `reuse_h1kv/items_x.json`: q|k and zˤ|z, 183 texts, host tag throughout.
- Prompt kinds:
  - Kabyle intact and host intact: re-used from `H1_scores` / `H1KV_scores` / `H1KVX_scores`.
  - Kabyle scrambled and host scrambled: the exact 5 s conditioning window, speech-active interior cut into 40–80 ms
    random segments, re-ordered by a derangement, 2 ms fades, interior RMS matched, edge silences kept in place
    (`u2_scramble.py`).
  - A 15–25 ms "fine" level: descriptive only.
- Systems: kab+realign (candidate) and base+upb (floor) are primary; kab+table and kab+realign_replay are secondary.
- Generation: ≈ 2,196 generations in a fixed priority order, budget 3,300 s.
- Scrambler source: the existing neon `exp3b` voice-prefix scrambler permutes Mimi latent frames (80 ms blocks) inside
  its own pipeline. A waveform-level scramble on the exact conditioning window was simpler to verify and document.

### Manipulation checks, measured BEFORE generation (`manip.txt`)
- **M1 (content destroyed).** Phone-string edit distance between the scrambled and intact window, against the distance
  between two different intact windows:

  | group | scrambled vs intact | unrelated windows | M1 |
  |---|---|---|---|
  | Kabyle | .814 | .857 | PASS |
  | host | .786 | .817 | PASS |

- **M2 (timbre proxy kept).** Log-mel nearest neighbour is the window's own: Kabyle 1.00, host .93 → PASS.
  - At the fine level, host M2 is .71 → FAIL. That level is therefore descriptive only, as fixed before generation.
  - M2 is weak by construction (the long-term spectrum is preserved). Worker A has no speaker-verification model.
- **M3** is measured after generation (the generated voice must follow the scrambled prompt). It gates the reading.

### Terms and readings
| term | definition |
|---|---|
| SPK | VE_scr(cand) − VE_scr(floor) |
| CNT | d(cand, Kab intact) − d(cand, Kab scrambled) |
| HPR | d(cand, host scrambled) − d(cand, host intact) |

- P0: VE_int(cand) ≥ .15 with lower > 0 (an effect exists to decompose).
- SPEAKER: SPK holds and CNT does not.
- CONTENT / ACCENT: CNT holds and SPK lower ≤ 0.
- BOTH: SPK and CNT hold.
- HOST-PRIOR: HPR holds.
- Otherwise INCONCLUSIVE.
- "Holds" = point ≥ .15 and lower 95 % > 0. Bootstrap over units.
- Caveat: 40–80 ms segments keep segment-level cues, so "speaker" means speaker plus voice quality plus local segmental
  cues.

### Smokes
- The exact job script ran on CPU (SMOKE=1, 1 text per phase, MAX_FRAMES 40): preflight → generation (12 phases) →
  H1 scorer → summary → `JOB_DONE`.
- Synthetic readout (`u2_synth.py`, `smoke/syn/`): every branch is reachable (SPEAKER, CONTENT / ACCENT, no-effect
  INCONCLUSIVE, HOST-PRIOR).

### Queue and ETA
- Queue id `U2-voice-prompt-decomposition` (`persistent_dgx1.json`); started 11:01, run dir `dgx1/runs/U2-…-20261204T120108Z`.
- Generation measured at 1.3–2.1 s per item with U3 training and the CPU smokes sharing the machine. The 3,300 s budget
  will probably cut the lowest-priority phases (fine level, descriptive); they are then listed in `not_generated`.
- Then synchronous CPU scoring, ≈ 45–60 min.
- **Result ≈ 12:45–13:00 in `regression/night/U2.txt`.** GPU ≤ 55 min.

## 2. U3 = Q5 — held-out emphatic composition (lane 2, RUNNING)

### Pre-registration
- File: `holdout_u3/PREREG_U3_20261204.md`, sha `1480230e1a19…`.
- Readout: `u3_an.py`, sha `258a4ae8f5fc…`.

### Choice of held-out phone
**ðˤ** (both ðˤ and ðˤː).

| candidate | why |
|---|---|
| ðˤ (chosen) | 80 / 59 KR4 tokens in a validated medial cell |
| sˤ | not measurable (< 20 tokens) |
| tˤ | no validated cell |
| zˤ | only 24 tokens |

- Removing ðˤ costs 662 of KR2's 2,296 Kabyle rows.
- In the neon segmenter, gemination is a separate segment key, and the trainer's `--holdout-segments` matches exact
  keys. So rows were filtered by substring in `mk_u3_data.py`. The trainer must report `removed_train_rows = 0`.

### Arms (KR2 recipe unchanged; row- and step-matched)
| arm | definition |
|---|---|
| HO | 2,296 Kabyle rows without ðˤ (1,634 of KR2's + 662 refilled from the adapter pool with KR2's filters); ≈ 700 rows still carry zˤ / tˤ / sˤ / rˤ |
| SH | same data; released weights copied into a config with the existing `contextual_shuffled_features` arm (library derangement over all 324 segment keys) |
| NE (my addition, secondary) | no pharyngealised segment in any row, so the `pharyngealized` column stays untrained |

- All three arms use KR2's replay (2,300 rows) and dev rows.
- Ceiling = KR2 (KR4r probes). Floor = the released encoder on the adapted backbone (KR1 probes). Both use the same
  items, seed and scorer.
- Note: the floor cells are in `KR1_probes.json`, not in KR4.

### Rule
- Preconditions: d_C ≥ .5; ≥ 20 tokens in every cell; the HO arm learned the emphatics it was trained on
  (d_HO(zˤ|z) ≥ .5 × ceiling).
- **COMPOSITIONAL**: d_HO ≥ .5 × d_C, lower (d_HO − d_F) > 0, and upper d_SH < .5 × d_C.
- **MEMORISATION**: upper d_HO < .5 × d_C and upper (d_HO − d_F) < .15.
- **PARTIAL**, **CONTROL_FAILED → INCONCLUSIVE**: as pre-registered.
- NE qualifies a COMPOSITIONAL reading: if NE also reaches ðˤ, the access did not come through the column trained by
  other emphatics.
- Honest limit: SH ≈ floor is almost guaranteed by construction. NE is the stronger control.

### Smokes
- CPU smokes of the exact training script (2 steps) for HO, SH and NE: all COMPLETE with `removed_train_rows = 0`.
- CPU smoke of the eval job with the smoke encoders: generation → probe scoring → readout → `JOB_DONE`.
- Synthetic readout from real KR cells: COMPOSITIONAL, MEMORISATION, PARTIAL, CONTROL_FAILED and the sanity-fail path
  were all reached.

### Queue and ETA
- Queue ids (`persistent_dgx1b.json`, lane 2; worker alive, `/tmp/lane2.sh` restarts it for another 8 h cycle):
  `U3-ho-realign800` (started 11:01) → `U3-sh-realign800` → `U3-ne-realign800` → `U3-holdout-eval`.
- Estimated 3 × 20–27 min training + ≈ 12 min generation (≈ 70–90 GPU-min), then ≈ 30–45 min CPU scoring.
- **Result ≈ 13:00–13:30 in `regression/night/U3_holdout.txt`.**

## 3. U5 — K2-clean queued (smoke passed); shared-symbol probe designed, NOT queued

### K2 provenance
K2 ran `jobs/cpe_eval2.sh` on `data/ctrl/<sub>` (worker A: s→ʃ, p→b; worker B: l→r, b→p). Every row was prompted with a
window of its OWN unedited recording (`self_prompt`, `mls23prompt/prompts/<file>.wav`), so the prompt contained the
original word.

### K2-clean pre-registration and data
- File: `shared_symbol_u5/PREREG_K2C_20261204.md`, sha `db2ffb5144b4…`.
- Readout: `k2c_compare.py`, sha `6c786f269421…`; job script `k2c_job.sh`.
- Amended once, before queueing, with an amendment log in the file. At Δ = 0 the 95 % half-width with ~74 item-seeds is
  ≈ .15, so a ±.15 equivalence band was unreachable. K2_HOLDS now uses ±.20; PROMPT_LEAK is unchanged.
- Data: `k2clean/<sub>/test.jsonl` (`k2c_build.py`). Each row gets an independent recording of the same speaker (≥ 5 s,
  never its own nor any K2 test recording). The edited row and its twin share the prompt.

  | substitution | rows kept |
  |---|---|
  | s→ʃ | 94 / 134 |
  | l→r | 76 / 118 |
  | p→b | 84 / 98 |
  | b→p | 38 / 84 |

- en, sw and tr rows have no speaker identity and are dropped, so **English, the low K2 cell, cannot be re-run clean**.
- The ITEMS setting reproduces the original per-language cap, so the clean run scores the same sentences per language.
- The l→r original `recognition.json` was copied B → A into `k2_orig_from_b/`.
- Readout `k2c_compare.py`, on upb23_s1:
  - **PROMPT_LEAK**: Δwant ≥ +.15 with lower > 0, or Δavoid ≤ −.15 with upper < 0;
  - **K2_HOLDS**: both CIs inside ±.20;
  - otherwise INCONCLUSIVE.

### Shared-symbol probe
- Design: `shared_symbol_u5/DESIGN_U5_20261204.md`.
- Contrast: aspiration of word-initial p / t / k. The G2P writes no `ʰ` in any of the six calibrated languages, while
  real en / de aspirate and cs / es / fr / it do not.
- Design: tag {L, P, null} × voice {own, P-language}; Mixed23 + UPB-23 and the table.
- **Not queued: the instrument does not exist.**
  - `stit capabilities --search vot|aspiration` returns nothing.
  - A VOT extractor must be added to `stit.dsp_features` and validated with `contrast-validate` on real held-out speech
    (within-language: initial vs s-cluster stops; cross-language: en+de vs the others; shuffled control) before any
    generation.

## 4. K2-clean smokes and queue
- Smoke: the exact job script ran on CPU (s→ʃ, 2 items per role, 40 frames): generation → recogniser scoring →
  compare → `JOB_DONE`.
- Readout checks:
  - the original K2 compared with itself reads K2_HOLDS (teacher);
  - a fabricated +.3 / −.2 shift reads PROMPT_LEAK;
  - the l→r original from worker B parses (de, es, fr, pt valid; 70 item-seeds).
- Queued on the main lane after U2 (any status): `K2C-s-to-sh-clean` (ITEMS 70 → cap 10 per language, as in K2), then
  `K2C-l-to-r-clean` (ITEMS 60 → cap 12).
- Each takes ≈ 12–15 GPU-min.
- **Results ≈ 13:15 and ≈ 13:30 in `regression/night/K2C_s_to_ʃ.txt` and `K2C_l_to_r.txt`.**
- Coverage of the clean run: de / es / fr / it / nl / pl / pt for s→ʃ, de / es / fr / pl / pt for l→r. nl / pl / pt
  count only where the in-run real-speech floor marks them valid.

## 5. Limits and what was not done
- One seed per encoder / system in U2 and U3.
- U2's intact cells come from earlier processes (same code, seed and scorer).
- U3's ceiling and floor are cross-run.
- Probe hits on host voices are unvalidated: the floor's hit and false alarm both shift with a Kabyle voice.
- STIT cases not yet filed:
  - "scrambled-prompt manipulation check" (M1 / M2 method);
  - "self-window prompt contaminates substitution benchmarks" (K2).
- No new workers were started. No existing entries were touched.

## 6. Queue ids and state at hand-off (11:10)
| lane | id | state | output |
|---|---|---|---|
| main (`persistent_dgx1.json`) | `U2-voice-prompt-decomposition` | RUNNING since 11:01 (preflight OK, 200 / ≈ 2,196 generated) | `night/U2.{txt,json}`, `U2_scores.json` |
| main | `K2C-s-to-sh-clean` | PENDING (after U2) | `night/K2C_s_to_ʃ.{txt,json}` |
| main | `K2C-l-to-r-clean` | PENDING | `night/K2C_l_to_r.{txt,json}` |
| lane 2 (`persistent_dgx1b.json`) | `U3-ho-realign800` | RUNNING since 11:01 (preflight OK) | encoder in `dgx1b/runs/U3-ho-…` |
| lane 2 | `U3-sh-realign800` → `U3-ne-realign800` → `U3-holdout-eval` | PENDING | `night/U3_holdout.{txt,json}`, `U3_probes.json` |

GPU committed: U2 ≤ 55 min; U3 ≈ 70–90 min; K2C ≈ 25–30 min. No result had landed when this was written. Read
them with the pre-registered rules in the PREREG files; do not re-interpret.

Reading order for the coordinator:
1. `U2.txt`: check M3 and P0 first, then SPK / CNT / HPR.
2. `U3_holdout.txt`: check the zˤ sanity precondition first, then the verdict, then the NE qualifier.
3. `K2C_*.txt`.

If a job is INCONCLUSIVE, read in order: its run dir's `results.json` (note / `not_generated`), then `gen.log`, then
`score.log`.
