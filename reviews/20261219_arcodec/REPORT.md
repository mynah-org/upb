# Arabic U6 codec tier (P4 completion) — 2026-12-19 (CPU-only subagent report)

**Question.** Per `reviews/20261219_arprobe/REPORT.md` §3.1: produce the missing codec
tier for the four Kabyle-U6 probes (`q|k, ħ|h, ʕ|ħ, sˤ|s`) on CV17-ar held-out speech —
Mimi roundtrip of the held-out items carrying U6 tokens, rescore with the unchanged
Kabyle probes, recompute AUC/BA/recall/twin-FA with speaker-cluster CIs at the frozen
threshold 0, compare drops vs the Real→Real numbers, verdict per pair. **No GPU, no
training, no queueing.**

**Method and evidence classes.** **MEASURED** = computed/read this session (2026-12-19,
dgx clock `sab 19 dic 2026, 04:57–05:29 UTC`) via ssh; every worker Python job ran through
`~/fable-upb-staging/cpu.sh` over scripts in `/tmp/arcodec` scratch, **removed and verified
removed on dgx after use** (`ls /tmp/arcodec*` → absent; §5). **DOCUMENTED** = cited
repo/worker record. **HYPOTHESIS** = labelled interpretation. No audio left the worker;
no listening performed.

**Verdict (read this first).**

> **Codec tier (Real→Codec, frozen thr=0, Mimi roundtripped real speech):**
> `ʕ|ħ` **QUOTABLE (codec tier)** — AUC drop 0.0046, every CI bound passes.
> `q|k` **PROVISIONAL (codec tier)** — point gates + drop (0.0175) pass, but recall
> drops 0.913→0.819 and its cluster-CI lower bound (0.766, B=10,000 refined 0.765)
> stays below 0.80 in every seed tried; the codec compresses marked `q` scores
> (median 23.77→11.86) toward the frozen boundary.
> `ħ|h` **REJECTED (codec tier)** — AUC drop is small (0.0109) but twin FA rises
> 0.121→**0.176** (point gate ≤0.15 fails outright; initial-`h` FA 0.243→0.311,
> medial FA doubles 0.061→0.122). Codec degradation is FA-specific and
> position-uniform (§3).
> `sˤ|s` **REJECTED (codec tier)** — already rejected Real→Real; codec worsens it
> (AUC 0.912→0.871, recall 0.737→0.575).
> Under the weaker PT point-only PASS form (drop ≤0.05 + point gates), PASS = {q|k,
> ʕ|ħ}; the QUOTABLE label above additionally requires all CI bounds + both halves,
> which is what demotes q|k. Coverage is 100% (identical token counts per cell,
> zero abstentions codec-side), so none of this is survivor bias.

---

## 1. Tooling located, reused exactly, device handling verified (MEASURED)

- **Roundtrip:** deployed `experiments/prosody/codec_ceiling.py` step 1 (the PT-nasal
  precedent tool, `reviews/20261218_ptnasal/REPORT.md` §2.4/appendix). Worker copy
  sha256 `685975094e72b3a5…` **== local repo copy == arprobe §3.1 record** (verified
  this session, both sides). Foundation `english24l`, pocket/phoneme roots as in the
  §3.1 spec commands — all present on dgx (verified `ls -d`).
- **Device pitfall handled and evidenced three ways:** (i) invocation passed
  `--device cpu` explicitly (tool default is `cuda`, `codec_ceiling.py:721`); the full-run
  `receipt.json` records `"device": "cpu"` (copied locally as
  `codec_roundtrip_receipt.json`). (ii) `cpu.sh` exports `CUDA_VISIBLE_DEVICES=""`
  (read on dgx); a `cpu.sh` python probe printed `torch 2.10.0+cu130, cuda.is_available()=False`.
  (iii) `nvidia-smi` showed 0% GPU before the run and 0% after cleanup. No queue entry
  was created; 0 GPU-h by construction (no GPU process launched).
- **Rescore:** unchanged `~/fable-upb-staging/regression/ar_donor/ar_probe_score.py`
  (sha256 `acaae40d…145efb` on dgx), the exact scorer that produced the Real tokens;
  same Kabyle L12 probes. Probe-sha identity between the Real and Codec summaries is
  checked in-script and **matches for all 4 pairs** (`q|k 0b0b8bff…`, `ħ|h 8e019833…`,
  `ʕ|ħ 2821aae6…`, `sˤ|s 5b2a3cbe…` — `results.json` inventory `probe_sha_check`).
- **Schema compatibility** (the §3.1 NOT-VERIFIED item) resolved by a **one-file smoke
  first** (one-entry-first rule): 1 row roundtripped in 3.3 s (`smoke_receipt.json`,
  device cpu, 24 kHz out) and rescored cleanly (5 token rows incl. all 3 tasked-pair
  probes for that item; ħ|h score real 18.41 → codec 16.75, same judgement). Only then
  was the full chain released.
- **Recompute:** `arcodec_recompute.py` (this directory) ports `auc_rank`/`pct_ci`/`half`/
  `best_threshold`/`rates` verbatim from `arprobe_recompute.py`; **regression gate PASS**
  — its Real-side point AUC/BA/recall/FA reproduce arprobe REPORT §3 with max abs diff
  **4.4e-05** (fail-closed exit 5 armed, not triggered). Selftests PASS locally and on dgx.

## 2. Subset, execution, cost (MEASURED)

Subset (`build_subset.py`, `subset_inventory.json`): distinct CV items appearing in
`u6/prereg/tokens.jsonl` with pair ∈ {q|k, ħ|h, ʕ|ħ, sˤ|s} — exactly the items feeding the
Real→Real primary cells. **1,478 of 1,500** CV items (1,478 rows, 195 speakers,
manifest sha256 `28ed36cb…`); only **22 items carry none of the four pairs' tokens** and
were excluded. No further capping was needed or applied: the subset retains **6,539/6,539**
tasked-pair tokens (q|k 1,868, ħ|h 1,753, ʕ|ħ 1,844, sˤ|s 1,074), so CIs compare like-for-like
with the Real tier. Rows taken verbatim from `prereg_set.jsonl` (cv17-test only); 0 missing
audio, 0 `codec_ceiling` row-skip reasons.

Execution (dgx, via `cpu.sh`, scratch `/tmp/arcodec`):

| stage | wall (MEASURED) | rate | §3.1 spec estimate |
|---|---|---|---|
| Mimi roundtrip, 1,478 files, `--device cpu` | 15m29s | 0.63 s/file | ≈52 min @ PT-dgx2 2.07 s/file |
| Rescore (`ar_probe_score.py --threads 5`) | 13m32s | 0.55 s/item | ≈26 min |
| Recompute (both sides, B=2,000 + nulls) | 23 s | — | 12 s (real only) |

Total ≈29 min CPU, 0 GPU-h (dgx rates measured; the spec's linear extrapolation from the
dgx2 PT precedent overestimated — worker difference, not a method change). Roundtrip
receipt: 1,478/1,478 WAVs, uniform 24 kHz, per-file source/dest sha256 in
`codec_roundtrip_receipt.json`. Codec scorer stats: `items 1478, tokens 8519` with **no
abstention counters incremented** (same absent-counter form as the Real summary) — no
unmapped/alignment/unlocated/flagged losses on the subset. Codec token counts per tasked
cell are **identical** to Real (872/996, 682/1071, 1162/682, 327/747; coverage 1.000
everywhere, `summary.csv`).

## 3. Results (MEASURED, CV17 held-out subset, frozen thr=0; B=2,000 seed 12345/pair/side)

| pair | codec AUC [95% CI] (drop) | BA [CI] | recall [CI] | twin FA [CI] | codec verdict |
|---|---|---|---|---|---|
| q\|k | 0.9735 [0.9585, 0.9847] (−0.0175) | 0.8918 [0.8640, 0.9168] | 0.8188 [0.7661, 0.8642] | 0.0351 [0.0238, 0.0472] | **PROVISIONAL** |
| ħ\|h | 0.9795 [0.9716, 0.9856] (−0.0109) | 0.8978 [0.8784, 0.9149] | 0.9721 [0.9562, 0.9856] | 0.1765 [0.1453, 0.2115] | **REJECTED** |
| ʕ\|ħ | 0.9938 [0.9894, 0.9972] (−0.0046) | 0.9680 [0.9586, 0.9758] | 0.9639 [0.9519, 0.9745] | 0.0279 [0.0160, 0.0417] | **QUOTABLE** |
| sˤ\|s | 0.8713 [0.8443, 0.8971] (−0.0405) | 0.7587 [0.7216, 0.7958] | 0.5749 [0.5043, 0.6452] | 0.0576 [0.0419, 0.0740] | **REJECTED** |

Real→codec point deltas: q|k BA −0.060, recall −0.094, FA +0.025 · ħ|h BA −0.034,
recall −0.013, FA **+0.055** · ʕ|ħ BA −0.015, recall −0.013, FA +0.016 · sˤ|s BA −0.077,
recall −0.162, FA −0.008. All four AUC drops ≤0.05 (largest sˤ|s 0.0405) — ranking mostly
survives the codec; the failures are operating-point failures at the frozen threshold 0.
Within-position permutation nulls codec-side: means 0.504–0.525, p99 ≤0.561 (no pooled-AUC
context confound introduced by the codec). Halves BA@0 codec: q|k 0.911/0.876, ħ|h
0.902/0.895, ʕ|ħ 0.965/0.970 (all ≥0.85), sˤ|s 0.779/0.740 (both <0.85).

**Per-pair reading.**

- **ʕ|ħ — QUOTABLE (codec tier).** Every gate and CI bound passes on roundtripped audio;
  smallest drop (0.0046). The one Real→Real QUOTABLE that stays quotable through the codec
  at the frozen threshold, usable for codec/generation claims within the §5 limits.
- **q|k — PROVISIONAL (codec tier).** Point gates pass (recall 0.8188 ≥ 0.80) and the AUC
  drop is modest, but recall's CI lower bound fails 0.80 robustly: B=2,000 seed 12345
  0.7661; B=10,000 refined 0.7653; seeds 777/20261219 0.7615/0.7646 (`*_qk_summary.csv` —
  stable, unlike the Real ħ|h graze). Mechanism-visible pattern (**MEASURED**): marked-`q`
  median score compresses 23.77→11.86 toward the boundary while plain-`k` median barely
  moves (−20.76→−18.19), so ranking (AUC) survives but the thr=0 operating point loses
  recall (misses 76→158, 110 recognised `k`; final-position recall 0.875→0.670 is a
  diagnostic stratum, n=112). Sensitivity only: at the frozen Kabyle registry threshold
  (−4.37) codec BA/recall/FA = 0.916/0.890/0.058 — a different operating point, not a
  verdict change. Usable form: q|k codec recall/FA as **diagnostic with CI**, not as a
  quotable generation claim at thr=0.
- **ħ|h — REJECTED (codec tier); FA behaviour under codec (the tasked special note).**
  FA 0.1214→**0.1765** (+0.0551, +45% relative; 130→189 FA tokens of 1,071) breaches the
  ≤0.15 point gate outright — not a CI graze (CI [0.1453, 0.2115]; B=10,000 [0.1444,
  0.2107]; point value is bootstrap-independent). The rise is **position-uniform**, not
  carried by the known initial-`h` stratum: initial 0.243→0.311 (57→73/235), medial
  0.061→0.122 (34→68/559, doubled), final 0.141→0.173 (39→48/277); recall stays ≥0.921 in
  every stratum. Scores shift toward the boundary on the plain side (plain-`h` median
  −10.44→−7.59; marked median 13.23→11.70). The recogniser still hears `h` on most FA
  tokens (141/189 recognised `h`, cf. Real 105/130) — as on real speech, the probe, not
  the recogniser, drives the error. Registry-threshold sensitivity is worse (FA 0.193).
  Consequence: ħ|h pooled numbers are quotable **only as Real→Real diagnostics** (and even
  there PROVISIONAL per arprobe); any codec/generation ħ|h FA claim at thr=0 is rejected.
  An Arabic-/codec-refitted threshold would be a different claim (§3.2-style refit), not
  this transfer reading.
- **sˤ|s — REJECTED (codec tier), consistent with Real→Real.** Codec worsens every
  marked-side number (marked median score 2.39→0.61; misses 86→139, 130 recognised `s`).
  AUC drop 0.0405 is inside the 0.05 tolerance yet absolute AUC 0.8713 < 0.90 — the pair
  was already sub-gate on real speech; the codec does not rescue or materially change that
  reading. Stays unquotable until an Arabic-fitted probe passes (arprobe §3.2, still spec only).

## 4. What this closes and what it does not

Closes arprobe §3.1: roundtripped posteriors now exist (receipt + summary copied here;
token-level file was scratch-only and deleted, §5 — regenerable by the §Appendix commands),
schema compatibility is verified, and Real→Codec drops are measured per pair at the frozen
operating point with 100% token coverage. It does **not** validate generated speech
(roundtripped *real* speech ≠ generated speech; the TTS domain gap remains, per
`codec_ceiling.py`'s own limits), and it does not cure the CV17-ar licence openness
(arprobe §4 — donor still not authoritative; these numbers inherit that status).

## 5. NOT verified (explicit)

- **Generated-speech tier:** codec tier here is roundtripped real speech only. Any
  generation claim inherits the unmeasured TTS domain gap.
- **Per-token pairing:** token schema has no token index (arprobe §1 schema limit, unchanged);
  coverage equality is count-level per cell (identical n), and duplicate same-phone tokens
  in one item cannot be matched 1-to-1 between sides. Score-shift statements use aggregate
  quartiles/medians, not matched-token deltas.
- **Mechanism of score compression / FA rise:** the codec's effect on ħ|h plain-`h` scores
  and q|k marked scores is measured; *why* (spectral smoothing of pharyngeal/uvular cues vs
  level effects) is **HYPOTHESIS**, not measured here. No listening, no acoustic audit.
- **Codec-loader deviation inherited:** `codec_ceiling.py` loads with `n_bins=0` (tool
  docstring deviation); weight-identity of the loaded Mimi vs the pinned evaluator's is
  UNVERIFIED there and not re-verified here. Sample-rate path also differs by construction
  (real 32 kHz→16 kHz in scorer; codec 24 kHz→16 kHz) — precedent-consistent (PT tier) but
  part of the measured roundtrip, not separable here.
- **Independent review:** `build_subset.py`/`arcodec_recompute.py` are this subagent's —
  **PROVISIONAL** pending the independent review the policy requires. Mitigations executed:
  pure-function selftests (local + dgx), Real-side regression gate vs arprobe §3 (4.4e-05),
  probe-sha identity check in-script, verdict rule stated in the script docstring before
  codec tokens existed.
- **Worker symmetry:** run on dgx only. dgx2 deployment/hash of `codec_ceiling.py` was not
  re-verified this session (PT precedent ran there); no dgx2 claim is made.
- **Licence:** CV17-specific licence text still outstanding (arprobe §4/P1 OPEN) — this tier
  changes nothing about donor authority.
- **FLEURS cells:** excluded as in arprobe (audio absent on dgx, 1 speaker); no FLEURS claim.
- **Arabic-fitted thresholds/probes:** not evaluated as verdicts (registry-threshold rows are
  frozen-Kabyle sensitivities, diagnostic only). Arabic-fitted sˤ probe remains spec-only.
- Token-level codec posteriors (`tokens.jsonl`, 11,045 rows) lived only in `/tmp/arcodec`
  scratch and were **deleted after copying aggregates** (task instruction); regeneration
  commands are in the Appendix. Scratch verified absent post-cleanup; GPU 0% post-cleanup.

## Appendix — files, commands, hashes

| file | what |
|---|---|
| `REPORT.md` | this report |
| `build_subset.py` → `subset_inventory.json` | subset definition + counts (1,478 items; manifest sha256 `28ed36cb…` in inventory) |
| `arcodec_recompute.py` → `results.json`, `summary.csv`, `halves.csv`, `positions.csv` | Real-vs-codec recompute (B=2,000, seed 12345; regression gate PASS) |
| `b10000_qk_summary.csv`, `b10000_hh_summary.csv`, `seed777_qk_summary.csv`, `seed20261219_qk_summary.csv`, `seed777_hh_summary.csv` | CI sensitivity runs (verdicts stable) |
| `codec_roundtrip_receipt.json` | roundtrip receipt (1,478 jobs, device cpu, per-file shas) |
| `codec_summary.json` | codec-side `ar_probe_score` summary (cells, probe shas, stats) |
| `smoke_receipt.json`, `smoke_summary.json` | 1-file smoke chain receipts |

Commands (dgx, all Python via `~/fable-upb-staging/cpu.sh`, scratch `/tmp/arcodec` only):
```
$C build_subset.py /tmp/arcodec/subset.jsonl /tmp/arcodec/subset_inventory.json        # 0.1 s
$C ~/upb/experiments/prosody/codec_ceiling.py --manifest /tmp/arcodec/subset.jsonl \
   --out-dir /tmp/arcodec/smoke_rt --model-dir ~/upb-runtime/foundation/english24l \
   --pocket-root ~/upb-remote-evacuation-20261129/upb-pocket-tts \
   --phoneme-root ~/upb-remote-evacuation-20261129/upb-remote --device cpu --limit 1   # smoke, 3.3 s
$C ~/fable-upb-staging/regression/ar_donor/ar_probe_score.py \
   /tmp/arcodec/smoke_rt/roundtripped.jsonl /tmp/arcodec/smoke_scored --threads 5      # smoke, 2.9 s
$C ~/upb/experiments/prosody/codec_ceiling.py --manifest /tmp/arcodec/subset.jsonl \
   --out-dir /tmp/arcodec/full_rt …same roots… --device cpu --limit 0                 # 15m29s, 1478 files
$C ~/fable-upb-staging/regression/ar_donor/ar_probe_score.py \
   /tmp/arcodec/full_rt/roundtripped.jsonl /tmp/arcodec/full_scored --threads 5       # 13m32s
$C arcodec_recompute.py /tmp/arcodec/recompute_main --real-tokens …/u6/prereg/tokens.jsonl \
   --codec-tokens /tmp/arcodec/full_scored/tokens.jsonl --real-summary …/u6/prereg/summary.json \
   --codec-summary /tmp/arcodec/full_scored/summary.json                              # 23 s, gate PASS
# sensitivities: same recompute with --only-pair q|k / ħ|h, (--nboot 10000 --seed 12345) | (--seed 777 | 20261219)
```
Hashes (sha256, this directory): `arcodec_recompute.py 1e83742d…`, `build_subset.py
c4ea6b70…`, `results.json d9993dde…`, `summary.csv 2a165738…`, `halves.csv ba72af1d…`,
`positions.csv 0cee948b…`, `codec_summary.json 007d6d4f…`, `codec_roundtrip_receipt.json
c7e6da14…`, `subset_inventory.json ba546cda…`, `smoke_receipt.json d66e24a0…`,
`smoke_summary.json 44db16be…`, sensitivity CSVs `b10000_qk 7c3a048f…`, `b10000_hh
9c3dc621…`, `seed777_qk 81ba8279…`, `seed20261219_qk 10c763b2…`, `seed777_hh 8d113509…`.
Worker tooling: `codec_ceiling.py 68597509…` (local == worker), `ar_probe_score.py
acaae40d…` (dgx). Codec tokens sha256 `5cb42f54…` (in `results.json` inventory; file
deleted with scratch). Total worker CPU ≈30 min across jobs; zero GPU-seconds. Nothing
committed; no edits outside this directory and `/tmp/arcodec` scratch (removed).
