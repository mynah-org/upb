# Voice invariance of an acquired phone (worker A) — 2026-12-04

**Goal.** Make a capability acquired from one donor (Kabyle q, zˤ, ħ, ʕ, emphatics; adapter K1) usable with ANY
voice. H1KV-x showed that it is gated by the donor voice inside the adapted backbone (candidate d .146 with a host
voice → .417 with a Kabyle voice; DID vs the floor +.313 [.182, .442]).

**Evidence type.** Calibrated Kabyle L12 probes, validated on Kabyle speech only (host-language readings are
exploratory). One seed. voice_cos is a coarse log-mel proxy. Nothing has been listened to.

**Paths and times.** Everything is on worker A under `~/fable-upb-staging/regression/voice_inv/` (new directory)
plus the queue run dirs. No existing file, checkpoint or queue entry was modified. Times are UTC.

**State at writing (11:55 UTC).** Everything is queued and smoked. No result has landed: U2 is still running, so
there is no U2 reading yet.

## 1. Mechanism hypotheses

Pocket conditions generation on one prefill, `[bos, voice prompt, text, bos_latent]`. This fills a per-layer KV cache,
and every generated frame reads it. The CFG null branch is bos only. The voice can therefore gate the acquired phones
in three places:

| id | where the gate acts | measured by |
|---|---|---|
| H-text | The voice is mixed into the TEXT positions' states during prefill, so the marked phone's text state is "Kabyle-flavoured" only under a Kabyle voice. | VI-A T_* patches |
| H-voice | Generated frames read the gate directly from the voice-prefix K/V. | VI-A V_* patches |
| H-train | Training made the prompt predictive of the marked phones, because they were always trained together with a Kabyle prompt. | VI-B arms |

The H-train hypothesis has three variants, each tested by its own arm:

| variant of H-train | what the prompt carries | arm |
|---|---|---|
| presence / class | that a (Kabyle) prompt is there at all | VD |
| content / accent | the prompt's phonetic content or accent | CC vs RS |
| layer location | the gate is written in specific layers | FZ |

U2's SPEAKER / CONTENT reading is complementary:

- **CONTENT**: predicts CC > RS and VD ≈ K1.
- **SPEAKER**: predicts CC ≈ RS.
  - VD can still work under SPEAKER, because it removes the prompt altogether.

## 2. Programme and order (by information per GPU-hour)

### 2.1 VI-A: where is the gate? Generation only, about 1 GPU-h. Co-review V2.

- Pre-registration: `PREREG_VI_A_20261204.md` (sha `ea988c19`).
- Code: `via_gen.py`, `via_summary.py`, `via_job.sh`.
- Candidate: kab + KR2 encoder, host tag.
- Items: the 183 texts of the H1KV-x sub2x2 pairs. The two prompts are cropped to a common length.

**How the patch works.** Forward pre-hooks replace layer inputs (= that layer's K/V) in the prefill only, in the
conditional row only.

**Conditions (22):**
- References: R_host, R_kab.
- Text-position patches: T_all and T_w1–T_w4 (6-layer bands).
- Voice-position patches: V_all and V_w1–V_w4, with text pinned to host.
- Reciprocal swaps: RT_all and RV_all (Kabyle-voice run with host states).
- Floor-donor: T_floorK / T_floorH (Mixed23 weights, same encoder).
- Marked segment ±1 vs a wrong window: T_mark / T_wrong.
- T_rand: norm-matched random noise.
- Latent intervention:
  - Method: a mean (Kabyle − host) direction, cross-fitted by unit fold.
  - Placement: added at the marked positions only (D_mark1, D_mark2 for α 1 and 2) or at every text position (D_all).
  - Check: does it open the gate while keeping the host timbre?

**Readout.** E(c) = d(c) − d(R_host), recovery = E / E(R_kab), unit bootstrap. Readings fixed in advance:
- TEXT-PATHWAY / DIRECT-VOICE-PATHWAY.
- LOCALISED / DISTRIBUTED per family.
- RECIPROCAL.
- SPECIFIC (vs random).
- FLOOR-SIGNAL.
- LOCAL (marked vs wrong window).
- STEERABLE (with the host timbre kept or not).

**Layer choice for FZ.** `VI_A_layers.json` lists the bands whose single-band patch holds: top 2 by E, frozen in FZ.
If none holds, layers 0–5 are frozen.

### 2.2 V0: pharyngealized-column toggle (co-review). About 0.3 GPU-h. Lane 2, after U3-holdout-eval.

- Pre-registration: `PREREG_V0_20261204.md`.
- Code: `v0_gen.py`, `v0_an.py`, `v0_job.sh`.
- System: the U3-ho encoder on the adapted backbone, KR4 items containing ð / ðˤ.

| condition | change |
|---|---|
| TOG-ON | `pharyngealized` set to 1 at plain ð only |
| TOG-OFF | `pharyngealized` set to 0 at ðˤ only |
| SHUF | same-marginal column shuffle (control) |

- Readings: COLUMN-SUFFICIENT / COLUMN-NECESSARY.
- U3's own chain had no such step.

### 2.3 VI-B: training arms. Table path, so no realignment per arm.

- Pre-registration: `PREREG_VI_B_20261204.md` (sha `766c32f2`).
- Trainer: `train_vi.py`, a copy of `train_r1.py`. Only added options; row sampling RNG unchanged.

| arm | change vs the K1 recipe (plan run/kab1b, r16 + table, batch 8, seed 20261201, same 7,513 rows) | steps |
|---|---|---|
| K1 | baseline, existing adapter, regenerated eval only | (4000) |
| VD | extra voice dropout on target rows (total ≈ .6) | 4000 |
| FZ | LoRA excluded from the VI-A-implicated layers (fallback 0–5) | 4000 |
| RS | 2 independent same-speaker prompts per target row, resampled per step (control) | 1500 |
| CC | RS + consistency: relative MSE between z with prompt A and with prompt B on target rows, w = 1 (co-review V4, simplified to whole-utterance z) | 1500 |

**Evaluation of every arm.** Floor = Mixed23 table. Three parts:
1. H1KV-x host voice vs Kabyle voice.
2. KR4 in-language access.
3. Calibrated-language preserve (`kab_preserve_an.py` rule).

**SUCCESS** requires all four:
- host d ≥ .5 × the arm's Kabyle-voice d;
- host d − floor host d, lower bound > 0;
- in-language hits ≥ .8 × the reference, overall and for both q|k and zˤ|z;
- preserve not DEGRADED.

**Other outcomes.** PARTIAL when host d or VE improves vs the reference. The reference is K1, or RS for CC.

**XS (cross-speaker prompts) was implemented and smoked, then dropped.** The co-review's V4 keeps the cloning contract,
and XS does not. The `stit training-contract` result (STIT 06ba2d8, copied to `voice_inv/stit_06ba2d8`, reports in
`voice_inv/contract/`):

| row set | target rows | twin rows | replay rows | verdict |
|---|---|---|---|---|
| K1 | 1,843 `independent_same_speaker` | 4,350 `independent_same_speaker` | 1,320 `independent_same_speaker` | WARNING (transcript-rate heuristics only) |
| XS | `different_speaker` | `different_speaker` | `independent_same_speaker` | FAIL, by design (target voice ≠ prompt voice breaks the cloning objective) |

**Not run (budget).**
- Co-review V3: the content-poor pooled speaker prefix.
- The V2 follow-up: selective restoration of the BASE attention vs MLP weights in an implicated band. It needs
  VI-A first.

## 3. Queue (append-only, atomic)

| lane | entries in order | depends on |
|---|---|---|
| Main, `persistent_dgx1.json` | VI-A-voicegate-patching → VI-B-FZ-train → VI-B-FZ-eval → VI-B-summary | K2C-l-to-r-clean |
| Lane 2, `persistent_dgx1b.json` | VI-V0-pharyngealized-toggle → VI-B-base-eval → VI-B-K1-eval → VI-B-VD-train → VI-B-VD-eval → VI-B-RS-train → VI-B-RS-eval → VI-B-CC-train → VI-B-CC-eval | U3-holdout-eval |

- VI-B-summary is CPU only: it waits ≤ 300 min for every `out/<label>/source.json`.
- Every dependency allows any status.
- Every job has its own GPU preflight and refuses to overwrite its outputs.
- Copies of the entries are in `voice_inv/queue_entries.json`.

**Lane-2 worker.** The current worker run reaches its 8 h limit at about 12:47. `/tmp/lane2.sh` then restarts it for
its 3rd and last run, which lasts until about 20:47. That covers the chain. The main lane is kept alive by
`/tmp/keep.sh`.

**Rough ETAs:**

| output | ETA (UTC) |
|---|---|
| VI-A starts | ≈ 13:30 |
| `night/VI_A.txt` | ≈ 14:50 |
| VI_V0 | ≈ 13:00 |
| VD | ≈ 15:00 |
| FZ | ≈ 16:15 |
| CC | ≈ 16:35 |
| `night/VI_B.txt` | ≈ 16:40 |

**Budget.**

| item | estimate |
|---|---|
| Generation + training job wall | ≈ 4.1 GPU-h |
| CPU scoring inside the jobs | ≈ 1 h more lane time |
| Total job wall | ≤ 5 h |

## 4. Smokes (CPU, exact scripts, MAX_FRAMES = 40)

| what | result |
|---|---|
| `via_gen.py`, 4 texts | Every condition kind runs. NOOP identity is **exact** (max \|Δwave\| = 0.0). Patches fire on 24 layers; reciprocal conditions run. |
| `via_summary.py`, synthetic (H1/H1KV-x cells mapped onto conditions) | Every reading, the B2 rule and the reciprocal lines are exercised. |
| `train_vi.py` dry runs (VD, XS, FZ layers, CC; 24/16 rows) | `DRY_RUN_OK`. Restoration PASS (merged Δz 2.8e-6). 6,193 / 6,193 target rows reassigned (XS) / with a second prompt (CC). Consistency term ≈ .1–.2. |
| `vib_eval.sh` SMOKE, K1 | All three parts generate and score, COMPLETE. |
| `vib_summary.py`, synthetic | Reproduces H1KV-x exactly from the existing scores (K1 table: host d .135, kabvoice d .500, VE +.365). Arm verdict logic exercised. |
| `v0_gen.py` + scoring + `v0_an.py` | Toggle counts as expected (on 5, off 2, shuffle 10 values). Readout runs. |

## 5. Listening pack (ready)

- Location: worker A, `regression/voice_inv/listen/index.html` (24 clips, 3.9 MB, `index.json`).
- Content: 6 edited H1KV-x texts (3 q|k, 3 zˤ|z), seeded random selection fixed before listening.
  - Systems: candidate (kab+realign) and floor (base+upb), each with the host voice and the Kabyle voice.
  - Each clip shows the probe's marked/plain judgement at the consonant, so the ear can check it.
- Copy it to the Mac only for listening; do not commit it.

## 6. Results

None yet.

| result | expected at (UTC) | where |
|---|---|---|
| U2 | ≈ 12:15 | `night/U2.txt` |
| VI_V0 | ≈ 13:00 | `night/VI_V0.txt` |
| VI_A | ≈ 14:50 | `night/VI_A.txt` |
| VI_B | ≈ 16:40 | `night/VI_B.txt` |

The readings are pre-registered and are read as written. Three kinds of conclusion are kept apart:

| kind | question |
|---|---|
| Scientific | Where is the gate, and does a mechanism remove it? |
| Engineering | Which recipe to use for the next donor (Arabic, combinable: every arm is an option of `train_vi.py` and composes with `--use-donor` / a multi-donor plan). |
| Release | None. This is research only, and no gate is involved. |
