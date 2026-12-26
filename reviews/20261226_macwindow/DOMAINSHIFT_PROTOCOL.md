# REAL→GEN domain-shift protocol — why RT-trained phone heads invert on generated latents (2026-12-26, Mac-only, diagnostic design)

Scope: protocol only. No SSH/network/DGX from this session; no new captures. Execution is a
later CPU LAN window on dgx1 reusing existing FREECAP/REAL_RT captures. Sources read in full:
`reviews/20261225_eosinv/M3_GAP_SOFTDP_NOTE.md` (+ addenda), `M3_FEASIBILITY.md`,
`m3_gap.py`, `m3_gen_train.py`, `m3_complete_head.py`, `m3_phone_emission.py`, `level2_cpu.py`,
`LEVEL2_FEASIBILITY_PREREG.md`; `FINDINGS.md` Pocket-Duplex transfer bullets; Pocket Duplex
`OVERNIGHT_REPORT_2026-12-26.md`, `UPB_TRANSFER.md` (read-only; nothing written there).

## 1. Evidence recap (exact numbers)

Phone-granularity broad-class emission heads: ridge (λ=10) on 96-d windows `[z(t−1),z(t),z(t+1)]`
of normalized Mimi latents (32-d), speaker-disjoint (even speakers train). Gate reference ≥0.80.

| setting | receipt | VOWNAS-vs-VOW | STOP-vs-FRIC | VOW-vs-STOP | NAS-vs-VOW |
|---|---|---|---|---|---|
| REAL_RT → REAL_RT test (pt196, 196 items, 35,611 frames, 28 spk) | `m3_phone_v1.json` | **0.877** | **0.942** | **0.890** | **0.932** |
| REAL_RT head → GEN (FREECAP/pt, 100 items, 13,944 frames) | `m3_gap_v1.json` | 0.675 | **0.429** | **0.357** | **0.392** |
| GEN-trained → GEN test (train 7,443 / test 6,501 frames) | `m3_gen_train_v1.json` | **0.896** | **0.907** | **0.835** | **0.890** |

- Three of four cross-domain contrasts fall **below chance** (inversions 0.357–0.429), one degrades
  (0.675). Random label noise regresses AUC toward 0.50; it does not invert. The pattern requires
  a systematic feature-space shift, a systematic label-alignment bias on generated audio, or both.
- Completeness (GEN domain): discriminative head on 10 Viterbi-path features, paired
  full-vs-TRUNC25 AUC **0.720** (frac full>trunc 0.933, 45 test items; `m3_complete_head_v1.json`).
  Alignment-likelihood functionals sit at 0.522 / 0.433 (per-token) / 0.616 (tail) — all below
  any usable verifier bar (~0.80).
- Label sources differ by domain. REAL: fixed-phone-index Viterbi on real pt audio
  (`m3_phone_emission.py`, recognizer frames /4 → codec frames, 1-frame erosion). GEN: oracle_v1
  `nat_align.end_frame_by_phone` spans from forced alignment of the *generated* wav
  (`eos_oracle_analyze.py`), same /4 tiling + erosion (`m3_gap.py`, `m3_gen_train.py`).
- Class priors shift hard. REAL (35,611 fr): OTHER 42.7%, VOW 30.3%, STOP 8.2%, FRIC 8.1%,
  NAS 5.3%, LIQ 3.3%, VOWNAS 2.0%. GEN (13,944 fr): VOW 34.1%, STOP 22.6%, FRIC 17.2%,
  NAS 9.4%, LIQ 7.2%, OTHER **7.7%**, VOWNAS 1.8%. OTHER collapses — on GEN, nearly every
  frame is phone-labelled.

Pocket Duplex cross-corpus evidence (LibriSpeech-trained student → FLEURS; W348/W355, PD
`639136b`): FLEURS WER 0.853; own-statistics renormalization 0.867, per-item centering 0.877,
CORAL 0.873 — all null-to-harmful. Joint domain shift is **large: separability 0.985 utterance /
0.767 frame** (the earlier "small shift" wording was retracted in W355). Contributors: length
(WER 0.738→0.897 across length buckets), 27% slower speaking rate, +21.5% BPE fertility.
Split clocks (W360 run2, genuine 50 Hz Mimi taps): phoneme PER 0.271 native-50 vs 0.476 pooled;
BPE pooled 0.736 vs native-50 0.818 vs lat32 0.783. Generative progress (W378/W381/W396): frame
MAE favors lat+z but event-crossing favors the causal clock; a prompt-aware phone-count clock
(MAE 0.044) beats lat+z (0.102) and z adds zero over it. **CKA: no CKA findings exist in the
Duplex docs** (grep over `research/`, `UPB_TRANSFER.md`, overnight report; hits were substrings).
CKA below is new, not a replication.

## 2. Hypotheses for the REAL→GEN collapse — each with a distinguishing prediction

| # | hypothesis | distinguishing prediction (what must be observed if true) |
|---|---|---|
| H1 | Covariate shift in Z (mean/covariance/scale differ RT vs GEN; phonetic directions survive up to an affine map) | Domain AUC ≈0.99 (utterance); GEN per-dim std ratios ≠1; a linear map (diag/CORAL/Procrustes) fit on **train speakers only** restores cross-domain AUC ≥0.80 without test labels |
| H2 | Normalization-path difference: RT `Z_rt=(raw−emb_mean)/emb_std` via Mimi encoder (`real_rt_capture.py`) vs GEN flow-emitted Z in input_linear space; possibly wrong stream (`Z[:,0,:]` of `[step,2,32]` in `m3_gap.py:152`) | A purely **diagonal** per-dim affine (train-stats renorm) recovers most of the gap; stream `Z[:,1,:]` behaves differently from `[:,0,:]`; residual inversion after diagonal rules H2-pure out |
| H3 | Temporal misalignment of GEN labels (oracle spans /4-tiled onto generated audio with different rate/articulation; uniform lag/lead) | Lag sweep (±1,±2 codec frames) shows a peaked cross-AUC at lag≠0; short-phone contrasts (STOP) invert most, long-phone (VOWNAS) least — **already matches**: STOP contrasts 0.357/0.429 vs VOWNAS 0.675. GEN-trained heads stay high because train/test share the bias |
| H4 | Recognizer label noise on generated (sometimes babble) audio, correlated with acoustics | Per-item cross-AUC correlates with recognizer confidence/coverage (`nat_align.reached_idx`); high-confidence GEN subset recovers above chance while low-confidence inverts; uniform lag sweep (H3) cannot explain item heterogeneity |
| H5 | Speaker/context leakage inflates the GEN-trained recovery (0.835–0.907) | Text-grouped split (same sentence never in train+test) or strict prompt-speaker join drops GEN→GEN AUC materially; shuffling speaker keys (keeping item split) leaves AUC unchanged ⇒ split was effectively item-level |
| H6 | Class-prior shift (OTHER 42.7%→7.7%, STOP 8.2%→22.6%) | Pure prior shift **cannot** invert AUC (rank statistic); prior-matched resampling leaves cross-AUC unchanged. If instead OTHER-boundary frames drive the inversion (silence phone-labelled on GEN), excluding ±2 frames around OTHER boundaries recovers AUC ⇒ contamination variant of H6 |

### H5 verification from `m3_gen_train.py` logic (read, not assumed)

- Key per item: `row["speaker"] or row["voice"] or row["prompt_speaker"] or filename` (:148).
- Split gate: `"key"` iff the **first manifest row only** carries `speaker`/`voice` (:153;
  `prompt_speaker` is *not* checked by the gate). If key-branch and ≥4 unique keys: train =
  `uniq[::2]` (`speaker/voice-disjoint`, :155-157); else item-parity fallback (:159-163).
- Receipt `m3_gen_train_v1.json` records `split_mode="speaker/voice-disjoint"`, train 7,443 /
  test 6,501 frames ⇒ the key branch **was** taken on the recorded run. So the split was
  speaker/voice-disjoint *as keyed by that manifest field*, conditional on (a) the first-row
  gate passing (it did, per receipt) and (b) the manifest `speaker`/`voice` field being the
  generation prompt voice. (b) is **not verified** locally (manifest lives on the worker).
- Residual leakage channels even under a true speaker split: identical texts rendered by
  train/test speakers (text leakage); recognizer failure modes shared across speakers.
  `m3_complete_head.py:207` keys on `speaker or voice or filename` (no `prompt_speaker`
  fallback) and its receipt carries no `split_mode` field — the 0.720 split is therefore
  **unverifiable from the receipt alone** if the manifest used `prompt_speaker`.

## 3. Runnable LAN protocol (CPU, existing captures, no new captures)

Run on dgx1 in a LAN window (queue/CPU wrapper per `docs/STANDALONE.md`; CPU jobs via
`$STAGE/cpu.sh`). Record SHA-256 of every input + script before running (AGENTS rule 10).
Reuse `m3_gap.py`/`m3_gen_train.py` functions (`windows`, `ridge_fit/pred`, `auc_q`, `broad`)
by import — do not reimplement the label tiling.

### Inputs (resolve absolute paths on the worker; cell names are exact, roots are not in this repo)

- REAL_RT pt196 (cell `REALRT-PT196`): `item_*.npz` with `Z_rt [T,32]` (normalized) +
  sibling `pt196_traces.jsonl` + manifest (`filename→speaker,ipa,audio`). Optional secondary:
  pt100 cell `REALRT-PT6` (needed for item-matched CKA, S5).
- FREECAP/pt (D3A3000): `tf/probe/item_*.npz` (`Z [step,2,32]`, `Z_steps`) +
  `ev/eval_manifest.jsonl` + `ev/eos_traces.jsonl`. Item pairing is by trace order (zip by
  index in both scripts) — the join must be re-verified by `filename`, fail closed on mismatch.
- GEN labels: `oracle_v1.json` (`rows[].nat_align.end_frame_by_phone`; local copy
  `reviews/20261225_eosinv/oracle_v1.json`). RT labels: sidecar `m3_phone_v1_labels.npz`
  (worker copy; regenerate via `m3_phone_emission.py` procedure if absent — record which).
- Pinned recognizer vocab + STIT `expected_phones`/`viterbi_states` (historical pin
  `~/stit-integration/src` as in `m3_gap.py:94`; record commit).
- Worker discovery (run **on dgx1**, not from this Mac): locate the two cells under
  `$UPB_STAGE`/runtime by receipt/cell name, e.g.
  `find $UPB_STAGE ~/upb-runtime -maxdepth 6 -name 'pt196_traces.jsonl'` and
  `find $UPB_STAGE ~/upb-runtime -maxdepth 6 -path '*FREECAP*probe/item_*.npz' | head`.
  Expected internal layout is fixed by the scripts above; absolute roots are NOT-verified here.

### Steps and metrics

- **S0 Integrity.** Hash all inputs; assert counts (RT 196 / GEN 100 items), `Z_rt`/`Z` dims,
  trace↔npz filename join, `speaker` field present on **every** manifest row (fixing the
  first-row gate), speaker-set overlap RT∩GEN reported explicitly.
- **S1 Distribution diagnostics.** Per-dim mean/std (overall, per broad class, OTHER-only),
  frame-norm quantiles + histograms, covariance eigenspectra, mean-vector distance, per-item
  norm-vs-length slope. Output one table; no modelling choices downstream may cherry-pick dims.
- **S2 Domain classifier.** Ridge (λ=10) REAL-vs-GEN: frame-level and utterance-mean AUC,
  speaker-disjoint (even speakers train in both domains). Control S2b: within-RT
  speaker-held-out "domain" AUC (speaker-set confound baseline). If RT/GEN speaker sets are
  disjoint, S2 AUC mixes speaker-set and domain effects — S2b bounds the speaker part.
- **S3 Separability matrix.** 2×2 {train RT, train GEN}×{test RT, test GEN} × 4 contrasts,
  identical tiling/erosion, test speakers unseen in either train split. Replica gate first
  (below). Report with utterance-cluster bootstrap CI (frames within an item are correlated;
  frame-count CIs are anti-conservative — see §5 shuffled-control anomaly).
- **S4 Alignment maps (train speakers only; test labels never seen).** Fit on train-split
  frames only: (a) mean-shift, (b) diagonal renorm to target train stats, (c) CORAL
  (whiten source train cov → recolor target train cov), (d) orthogonal Procrustes on
  train-split class-mean pairs (labelled, train only). Apply GEN→RT with frozen RT heads and
  RT→GEN with frozen GEN heads. Metric: mapped cross-domain AUC per contrast.
- **S5 CKA (item-paired subset only).** Utterance-mean vectors for filenames present in both
  REALRT-PT6 and FREECAP/pt: linear CKA on centered Gram matrices + shuffled-pair control
  (≈0 expected). Fallback if pairing fails: class-mean Gram CKA (labelled means, train split).
- **S6 Controls.** Utterance-level shuffled domain labels; shuffled phone labels; GEN label
  lag sweep {−2,−1,0,+1,+2} frames; high-confidence GEN subset (top half by `reached_idx`);
  text-grouped GEN→GEN split; prior-matched GEN test resampling; OTHER-boundary (±2 fr)
  exclusion; GEN stream `Z[:,1,:]` repeat of S3 cross cell.

### Gates (pre-registered, fail-closed)

- **Replica gate (run first, STOP on failure):** RT→RT within ±0.02 of `m3_phone_v1.json`
  (0.877/0.942/0.890/0.932) and GEN→GEN within ±0.03 of `m3_gen_train_v1.json`
  (0.896/0.907/0.835/0.890) under identical splits. Failure ⇒ pipeline/label drift; no
  cross-domain number from this run is interpretable.
- **"Mapping recovers transfer"** requires ALL of: mapped cross-AUC ≥0.80 on ≥3/4 contrasts
  with none <0.65; mapped AUC ≥ (within-domain AUC − 0.05) per contrast; post-map utterance
  domain AUC ∈ [0.40, 0.60]; shuffled controls ∈ [0.45, 0.55]. Domain-AUC→0.5 **alone never
  counts** (Duplex W348: CORAL nulls domain separability yet WER stays 0.873 vs 0.853;
  reproduced locally in §5).
- **Failure interpretations.** Map recovers ⇒ H1/H2 (affine shift; GEN-domain training or a
  train-fit map is the fix — §4 boundary still applies). Lag peak at ≠0 recovers ⇒ H3 (fix
  GEN labels; the published gap is then partly a labelling artefact and must be re-measured).
  Confidence subset recovers ⇒ H4. Text-grouped GEN→GEN collapses ⇒ H5 (0.835–0.907
  overstated; completeness 0.720 inherits the doubt). No map recovers + low CKA ⇒
  non-affine representational shift (GEN-domain training required; no affine serving fix).
  No map recovers + high CKA ⇒ label-side failure (H3/H4), latents are fine.

## 4. Serving relevance boundary

A diagnostic PASS here (map recovers, or GEN-domain heads suffice) authorizes **only** a
GEN-domain verifier *training proposal under its own preregistration*. It does not authorize a
causal serving-time verifier, for reasons fixed by `LEVEL2_FEASIBILITY_PREREG.md`:

- Claim ceiling there is learnability only ("Zero EOS-efficacy, serving, or promotion claims";
  "A PASS here licenses only a future EOS-coupled design preregistration gated on R_oracle +
  owner GO"). Gates G1/G2 demand elapsed-time-matched deconfounding (clock = 0.50 by
  construction; ≥ f(t) baseline + 0.25) and free-running AUC ≥0.75 — none of which the M3
  screens satisfy (windows `[t−1,t,t+1]` even use **one frame of lookahead**, non-causal).
- The maps/labels in §3 are offline: GEN labels need the finished generated wav + recognizer;
  CORAL/Procrustes stats are corpus-level. At serving time only causal frames exist.
- Duplex W381/W396: internal-state progress must never gate interruption; a prompt-aware
  clock is the bar any progress signal must beat. A serving verifier inherits that bar.
- Completeness is at 0.720 in-domain with mismatched-split doubt (H5) — below the ~0.80 bar
  before any causality or elapsed-matching requirement is imposed.

What *would* authorize a serving-candidate design: causal-window (≤t) GEN-domain heads +
elapsed-matched AUC ≥0.80 (lo95 ≥0.75) + free-running transfer ≥0.75 + R_oracle + owner GO,
per the Level-II prereg. What a §3 PASS buys is narrower: it identifies *which* failure
(labelling vs affine shift vs representation) to fix first, and whether RT supervision can
ever transfer or GEN-domain labels are mandatory.

## 5. Local cache check — what exists on this Mac, and cheap diagnostics run NOW

Searched `reviews/` (maxdepth 4), repo root (maxdepth 3), home shallow dirs, `/tmp`. No downloads.

- **`reviews/20261225_eosinv/`: zero `.npz`/`.npy`.** The UPB M3 latents are **not on this Mac**:
  no REAL_RT `Z_rt`, no FREECAP `Z`, no `m3_phone_v1_labels.npz` sidecar (only
  `m3_phone_v1.json` + scripts). The REAL→GEN diagnostics in §3 therefore **cannot run locally**;
  blocker is exact: captures live on dgx1, unreachable under this task's zero-SSH constraint.
- `reviews/20261221_eosmech/dump_R1/dump/`: 100 files (94 MB), keys `z [240,1024]` float32 +
  `logit [240]` — the old EOS-mechanism 1024-d state dump (sample-10: mean frame norm 13.68,
  per-dim std mean 0.382; logit range −15.9…4.1). Single-domain, no phone labels, wrong space:
  **unusable** for REAL↔GEN questions. `parent*.npz`/`d3a*.npz` there hold only `W,b` weights.
- `/tmp/w348/` (Pocket Duplex derived assets, regenerable): `w348_diag.npz` (6.3 MB;
  `fl_lat_*` 490 items/82,904 frames + `ls_lat_*` 300 items/23,251 frames, 32-d) used below as a
  **protocol smoke test on Duplex cross-corpus data — not evidence about the UPB M3 gap**.

Smoke-test numbers (item-disjoint split, same ridge recipe; probe kept in `$TMPDIR`, not repo):
FL mean-norm 5.32 vs LS 5.62; per-dim std mean 0.88 vs 0.96; mean-vector distance 1.18.
**Frame domain AUC 0.843; utterance domain AUC 0.996** (Duplex reports 0.767/0.985 — same
conclusion, different split/classifier details; exact values not reproduced). **After train-fit
CORAL: 0.526; after diagonal renorm: 0.522** — affine alignment *does* erase domain
separability, yet Duplex WER does not recover (0.873/0.867 vs 0.853). Hence the §3 gate:
domain-AUC→0.5 is necessary, never sufficient; only downstream phonetic AUC counts.
Shuffled-label frame control read 0.617 (not 0.50): frames cluster in 395 utterances, so
effective n is utterance-count — §3 therefore mandates utterance-cluster bootstrap CIs.

## NOT verified

- Absolute FREECAP/REAL_RT paths on dgx1 (cell names + internal layouts verified from code;
  roots require an on-worker lookup — forbidden from this Mac session).
- Manifest `speaker`/`voice` semantics = generation prompt voice (H5b); text overlap across
  speakers in FREECAP/pt; `m3_complete_head` split key actually used (no `split_mode` receipt).
- Identity of GEN stream `Z[:,0,:]` vs `[:,1,:]` (guided/conditional?) — S6 tests it.
- Whether the worker still holds `m3_phone_v1_labels.npz` or it must be regenerated.
- Duplex 0.985/0.767 exact classifier/split (local reproduction: 0.996/0.843).
- Shuffled-control 0.617 cause (intra-utterance correlation is the inferred explanation).
- CKA pairing overlap (pt100 filenames present in both REALRT-PT6 and FREECAP/pt).
- `eosmech/dump_R1` provenance beyond keys/shapes/stats quoted above.

Path: [DOMAINSHIFT_PROTOCOL.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261226_macwindow/DOMAINSHIFT_PROTOCOL.md)
REAL→GEN collapse is an inversion (0.357–0.429), not noise; GEN-trained recovery (0.835–0.907) stands.
Six hypotheses (H1–H6) each carry a distinguishing prediction; H3 already fits the STOP-vs-VOWNAS pattern.
LAN protocol: replica-gated 2×2 separability matrix + train-only CORAL/Procrustes recovery + CKA + controls.
No UPB M3 latent cache exists on this Mac — §3 must run on dgx1 captures; Duplex smoke test (§5) ran locally.
A §3 PASS never authorizes a serving verifier (non-causal windows, offline labels, Level-II prereg ceiling).

## Amendment after Neon review (2026-12-26, binding)

Neon verdict: PROCEED WITH CHANGES. Binding additions:
1. **Decisive control first:** re-encode FREECAP/pt generated audio
   through the Mimi encoder (Z_mimi(GEN_audio)); score frozen RT
   heads with the exact oracle GEN labels. Recovery >=0.85 =>
   latent-path shift (H1/H2); continued inversion => label-side
   (H3/H4/tiling). Frame-paired (Z_flow[t], Z_mimi[t]) regression
   and stream identification come free on the same 100 items.
2. **Label-pipeline parity:** same labelling pipeline on both
   domains (m3_phone_emission pipeline on GEN audio and vice versa).
3. **Recovery gates restricted to unsupervised maps** (diag scale,
   CORAL; symmetric RT->GEN and GEN->RT) with lag=0 confirmed;
   supervised Procrustes demoted to diagnostic (class-permutation
   inspection mandatory); mean-shift removed as recovery candidate
   (AUC-invariant constant shift).
4. **Code-fact inspection first:** Z [step,2,32] axis semantics,
   pre/post input_linear + normalization, Z_steps<->WAV frame-0
   offset in the FREECAP hook.
5. Lag sweep widened to {-6..+6} codec frames; utterance-mean and
   4-class CKA interpretations hedged (speaker dominance / H3
   contamination). Re-verify m3_complete_head split (prompt_speaker
   fallback missing, no split_mode receipt) in S0.
