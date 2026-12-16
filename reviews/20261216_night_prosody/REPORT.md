# Night prosody/boundary thread — discriminants #1 (prevalence by recipe/seed) and #2 (EOS-threshold traces)

Date: 2026-12-16. Ownership: this directory only. CPU-only, 0 GPU-h, no queue entry, no new generation, no listening.
Starting points: `reviews/20261216_prosody_audit/REPORT.md` (read fully) and `docs/PROSODY_AND_DURATION.md`.
Executed tonight: `quantify_gen.py` **unchanged** (sha256 `d586e867…42865`, worker copies verified identical) on the five
existing PV generation sets; the unchanged `recog_join.py` for PER-by-class; a new pure-JSON `eos_thresholds.py` (this
directory) for discriminant #2; a copy of `boundary_trace.py` re-run locally (collisions equal to the prior audit's,
verified by JSON comparison); small manifest samples and an executed `stit.alignment` probe on the workers.
Worker runs went through `$UPB_STAGE/cpu.sh` after sourcing `standalone/env.sh` (STIT pin `8b9631f` at
`~/upb-runtime/stit/8b9631f/src`); scripts were executed from `/tmp/night_prosody/` on each worker. Raw outputs beside
this report are listed with sha256 at the end.

**Instrument rule (applies to every trail/gap/effective number below):** all trail, gap and effective-speech values are
pinned STIT **`speech_bounds` energy estimates** (`stit.speech_bounds` at `8b9631f`), never VAD ground truth; gap runs
are `quantify_gen.py` glue over `speech_bounds` frame levels. PER values are from the existing preserve
`recognition.json` readouts joined by the unchanged `recog_join.py` (PER = edits/ref_len); the recogniser cells were
not re-derived tonight. Evidence classes: MEASURED = executed tonight; DOCUMENTED = cited prior record.

---

## Sets measured (all: 188 records = 94 PV items × generation seeds {11, 29}, same panel)

| Label used here | Generation dir (worker) | Checkpoint | Preserve recognition.json |
|---|---|---|---|
| W2 | dgx `~/upb-runtime/exp/nc1/R0G0-W2-EMA/gen_pv` | W2-HYBRID step 8000 (provenance file checked) | `R0G0-W2-EMA/preserve/recognition.json` |
| CTRL@2k | dgx `~/upb-runtime/exp/nc1/B1CTRL11PV2000-EMA/gen_pv` | B1CTRL-11 step 2000 | `B1CTRL11PV2000-EMA/*_preserve/recognition.json` |
| B3@500 | dgx `~/upb-runtime/exp/nc1/B3DONOR25PV500-EMA/gen_pv` | B3DONOR25 step 500 | `B3DONOR25PV500-EMA/*_preserve/recognition.json` |
| ANCHORXL2K@500 | dgx `~/upb-runtime/exp/nc1/ANCHORXL2KPV500-EMA/gen_pv` | ANCHORXL2K (train seed 11) step 500 | `ANCHORXL2KPV500-EMA/*_preserve/recognition.json` |
| ANCHORXL2K@500 train-seed23 | dgx2 `~/upb-runtime/exp/nc1/ANCHORXL2KS23R1PV500-EMA/gen_pv` | `ANCHORXL2K-S23/train/checkpoint_000500.pt` | `ANCHORXL2KS23R1PV500-EMA/*_preserve/recognition.json` |

Naming trap, measured: the last set's **training** seed is 23; its **generation** seeds are still {11, 29} (records
checked). "Caps" below are the `hit_max_frames` flag (240-frame cap) pooled over both generation seeds — a different
observable from the prior seed-11 calibrated-cap counts (e.g. "W2 = 2 caps"); do not mix the two.

**Re-confirmation:** tonight's ANCHORXL2K@500 quantify summary is identical to the prior audit's `pv500.json`
(`summary.overall`, paired ratio and `hit_max_frames` compared equal programmatically), including classes 10/17/32/129
below. The prior Task-B numbers therefore reproduce exactly under the unchanged instrument.

---

## #1 — Late-stop prevalence by recipe and seed (`quantify_gen.py`, `speech_bounds` throughout)

Classes: cap = `hit_max_frames`; late_stop = non-cap & trail_s_est > 5 s; trail2_5 = non-cap & 2 < trail ≤ 5 s;
normal = non-cap & trail ≤ 2 s. PER medians from `recog_join.py` on the preserved readouts beside each set.

| Set | cap | late_stop >5s | trail 2–5s | normal | trail median (all) | max-gap median | gaps ≥0.3s /item (mean) | eff. ratio gen/ref median | PER median cap / late / 2–5 / normal |
|---|---|---|---|---|---|---|---|---|---|
| W2 | 10 | 8 | 43 | 127 | 1.14 s | 0.08 s | 0.160 | 0.833 | 0.444 / 0.297 / 0.265 / 0.282 |
| CTRL@2k | 12 | 7 | 24 | 145 | 0.98 s | 0.08 s | 0.218 | 0.865 | 0.511 / 0.306 / 0.352 / 0.259 |
| B3@500 | 24 | 5 | 24 | 135 | 1.12 s | 0.08 s | 0.112 | 0.837 | 0.301 / 0.340 / 0.266 / 0.247 |
| ANCHORXL2K@500 | 10 | 17 | 32 | 129 | 1.16 s | 0.06 s | 0.138 | 0.841 | 0.460 / 0.200 / 0.312 / 0.259 |
| ANCHORXL2K@500 train-seed23 | 30 | 16 | 35 | 107 | 1.47 s | 0.06 s | 0.138 | 0.851 | 0.396 / 0.359 / 0.244 / 0.259 |

Paired effective ratio n = 186/188 in every set (2 reference refusals by `speech_bounds`, same items). Total trail > 5 s
incl. caps: W2 18, CTRL@2k 19, B3@500 29, ANCHORXL2K@500 27, train-seed23 46.

By **generation seed** (cap / late_stop / trail2_5 / normal, n = 94 each):

| Set | gen seed 11 | gen seed 29 |
|---|---|---|
| W2 | 0 / 5 / 27 / 62 | 10 / 3 / 16 / 65 |
| CTRL@2k | 3 / 5 / 13 / 73 | 9 / 2 / 11 / 72 |
| B3@500 | 9 / 4 / 13 / 68 | 15 / 1 / 11 / 67 |
| ANCHORXL2K@500 | 2 / 6 / 19 / 67 | 8 / 11 / 13 / 62 |
| ANCHORXL2K@500 train-seed23 | 7 / 12 / 20 / 55 | 23 / 4 / 15 / 52 |

Classification (MEASURED):

1. **Late stops are not XL2K-specific.** They occur in every recipe including the parent W2 (8/188 = 4.3%),
   CTRL@2k (3.7%) and B3@500 (2.7%), but at roughly half the ANCHORXL2K rate (17/188 = 9.0% train-seed11;
   16/188 = 8.5% train-seed23). B3@500 shifts its >5 s mass into caps (24) instead of late stops (5).
2. **Caps are generation-seed dominated:** gen-seed29 caps exceed gen-seed11 in every set (10 vs 0, 9 vs 3, 15 vs 9,
   8 vs 2, 23 vs 7). Training-seed23 ANCHORXL2K triples pooled caps vs training-seed11 (30 vs 10) at identical
   generation seeds — a training-seed effect on stopping, separate from the generation-seed lottery.
3. **Item×seed lottery is shared across recipes** (paired panel, same items/seeds): late_stop union = 29
   (item, gen-seed) keys, 14 present in ≥2 sets, 2 in all 5; cap union = 37 keys, 23 in ≥2 sets, 4 in all 5.
   ANCHORXL2K∩W2 late = 7 of W2's 8. Stopping failure is substantially an item×generation-seed trajectory property;
   the recipe modulates its rate. Late stops by language (pooled seeds): ANCHORXL2K en 5, sw 3, it/rw/xh/yo 2, cs 1;
   caps concentrate in yo in every set (W2 7, CTRL 7, B3 9, XL 8, XL23 10).
4. **Late stop ≠ content failure in any set:** late-class PER medians are at or below the normal class in
   ANCHORXL2K (0.200 vs 0.259) and close elsewhere (0.30–0.36 vs 0.25–0.28). Cap PER is worse under W2/CTRL/XL
   (0.44–0.51) but not under B3 (0.301) — bounded reading: B3 caps more often contain complete content plus a
   silence tail (cap trail median ≈16 s by `speech_bounds` in all sets). PER is recogniser-readout evidence, not
   listening.
5. **No recipe fixes under-pausing or speed:** max-gap median 0.06–0.08 s and 0.11–0.22 gaps ≥0.3 s/item in every
   set (PV references: 0.18 s / 0.54 per item, DOCUMENTED prior audit), and generations run at 0.83–0.87× reference
   effective speech (`speech_bounds`) in every set.

---

## #2 — EOS-trace threshold analysis (`eos_thresholds.py`, existing traces, energy end as reference)

Method: for each saved `eos_traces.jsonl` trace, first frame with logit > T for T ∈ {−1 (serving), −2, −4, −6};
offset vs the `speech_bounds` energy speech end (frame = 0.08 s, as in `quantify_gen.py`). Bins (predefined):
early = cross < end − 0.5 s; timely = [end − 0.5, end + 1.0] s; late = cross > end + 1.0 s; never = no cross.
The energy end is **not** a verified end (no `eos_margin` verdict). First-cross at a lower threshold is the exact
counterfactual stop frame for a countdown-1 serving rule if the EOS head is a read-only observer of the trajectory;
it is sensitive to single-frame spikes (see case item).

ANCHORXL2K@500 (primary set; late_stop n=17, cap n=10):

| Class | T=−2 timely / median Δ | T=−4 timely / median Δ | T=−6 timely / median Δ | Verdict counts |
|---|---|---|---|---|
| late_stop | 0/17, +6.72 s | 3/17, +2.12 s | 11/17, +0.90 s | rescuable@−4: 3 · only@−6: 8 · never-timely@−6: 6 |
| cap | 0/10 timely, +2.70 s (6 crossed late, 4 never) | 2/10, +1.86 s | 4/10, +1.14 s | @−4: 2 · only@−6: 2 · never-timely: 6 |

B3@500 (late_stop n=5, cap n=24): late — T=−4 timely 1/5 (median Δ +1.88 s), T=−6 timely 2/5 (+1.12 s),
never-timely 3. Cap — T=−4 timely 8/24 (+1.58 s), T=−6 timely 16/24 (+0.70 s), never-timely 8.

Controls (same method, extra sets): W2 late (8): timely@−4 2, @−6 4, never 4. CTRL@2k late (7): 1 / 4 / 3.
ANCHORXL2K train-seed23 late (16): 3 / 9 / 7; cap (30): 6 (@−4 timely; 1 early@−4) / 18@−6 timely / 11 never-timely.

Post-energy-end plateau (median of per-item post medians, excl. final frame): XL late −5.14, XL cap −4.06,
B3 late −4.04, B3 cap −5.38, CTRL late −6.74 — the trajectory hovers in the −4…−7 band after speech ends.

Normal-class safety at lower thresholds (ANCHORXL2K normals, n=129): median Δ at T=−1/−2/−4/−6 =
+0.92/+0.78/+0.60/+0.38 s; fraction crossing −6 before the energy end 4.7% (early bin 3/129 = 2.3%; at −4 early 0/129).
CTRL@2k normals cross −6 before the energy end in 11.7% of cases. A −6 operating point would stop most normals
~0.5 s earlier (median) but truncates speech in a few percent.

Case item `en__14449439516409895989` (XL): seed 29 first crosses −4 at +0.86 s (timely bin) via a rare spike
(post-end fraction >−4 = 1.9%, post median −6.26); seed 11 crosses −6 at +1.10 s (just outside timely). First-cross
rescuability here is spike-driven and would not survive a sustained-crossing (countdown >1) rule unchanged.

**Verdict #2: neither pure hypothesis.** "Threshold simply too high" is rejected at −2/−4: at −2 zero XL late stops
are timely (median cross +6.72 s after the energy end) and at −4 only 3/17 are timely. "Trajectory never approaches
stopping" is also rejected: the post-end plateau sits near −5…−6.5 and 11/17 XL late stops cross −6 timely
(median +0.90 s). What the traces support is a **stall below −4 (mostly below −2) with spiky excursions**, plus a
substantial minority that never crosses −6 timely (XL late 6/17, XL cap 6/10, B3 cap 8/24). Lowering the serving
threshold to −4 rescues a minority; −6 timelily rescues most late stops but only a minority-to-half of caps, at a
small normal-truncation cost that trace analysis alone cannot price in PER. This is consistent with the prior
rejection of −2/−3 as a cap fix (DOCUMENTED §28); −6 is untested as a serving point and is **not** authorised by
this analysis.

---

## (i) Word timings / pauses in G1 manifests, and boundary-pause measurer feasibility

Executed samples (worker CPU, `manifest_sample.py`; full counters in the `*_sample.json` files):

- **G1 pool** `~/fable-upb-staging/data/r9pool7s/train.jsonl` (sha256 `44005561…2e86bd09`, 11,412 rows): **no
  `words[]` anywhere** (0 top-level, 0 in split). 11,012 rows carry `split` with `prompt_s`, `target_start_s`,
  `pause_s`, `words_prompt`, `words_target`, `source_audio`, `ipa_full` (all 11,012). `split.pause_s` is the
  **prompt/target cut pause only**: median 0.28 s, p90 0.72 s, max 4.727 s, 5,234 rows > 0.3 s. It is not an
  internal-pause label.
- **Boundary sidecar** `~/fable-upb-staging/prosody/g1-a01-0f9ba44/train.sidecar.jsonl` (sha256 `ffc45c66…92153`,
  11,412 rows): fields are `boundary_events`, `boundary_known`, `boundary_state` (annotated 7,536 / unannotated
  3,876), counts and hashes — **no timing or pause fields** (0 `words[]`, 0 `pause_s`). The builder
  (`experiments/prosody/build_g1_sidecar.py:211-240,354-376`) validates the source `data_N` `words[]` count/identity
  against IPA for every row but exports none of the timings.
- **STIT at pin `8b9631f`** (`stit/alignment.py`, 59 lines; copy beside this report): exports only `check_words`,
  `last_spoken_end`, `is_spoken`, `TOL_SEC`. Executed probe (`alignment_probe.py`): `check_words` reports
  missing/inverted/out-of-bounds/non-monotonic counts (its `aligned` flag stays true with defects present, so counts
  must gate, not the flag); `last_spoken_end` returns the last spoken word end. There is **no boundary-gap measurer**.
  The module docstring warns the upstream aligner ends words late by ~+0.4…0.5 s on Common Voice clips.

Feasibility verdict: a **reference-side** boundary-pause measurer is buildable as new glue from existing fields —
source `data_N` `words[]` (start/end per IPA word, joined by `split.source_audio`, the builder's existing join)
× sidecar `boundary_events` (target-aligned) → inter-word gap at labelled sites vs non-boundary sites, with
`check_words` defect counts as an inclusion gate. A **generation-side** measurer is not buildable from manifests
alone: generated audio has no `words[]`; it needs a forced-alignment/recogniser-times step (proxy, runner-dependent,
with the aligner end-bias above), after which the same gap math applies. Gaps below ~0.3 s are at alignment
resolution; only continuous, paired site-vs-control differences calibrated on references should be reported.
The PV panel manifest itself (94 rows, sha256 `9324d514…`, sampled) likewise has no `words[]`, and **0/94 panel
items appear in the train sidecar** (`panel_boundary_count.py`) — panel boundary labels must be derived with the
same builder (fail-closed) before any boundary panel is run; panel source wavs exist on dgx under
`~/frankenstein-lab/phon/...` (spot-checked), but the panel source JSONL join was **not** verified tonight.

## (ii) Consented slow/fast prompt pair for discriminant #5 — inventory only

No ready pair found in the searched locations: `find` for `*slow*`/`*fast*`/`*cc0*`/`*consent*`/
`*prompt_variant*` under `~/upb-runtime/exp/prosody` and `~/fable-upb-staging/prosody` on dgx, and
`*slow*`/`*fast*`/`*prompt_variant*` (depth ≤3) on dgx2 — only `build_prompt_variants_pack.py` and the
A0/A1 prompt-trim/prompt-swap panel directories (dgx `exp/prosody/next-checkpoint-20261215/`: `A0-prompt-{trim,swap}-r4`,
`A1-prompt-{trim,swap}-r7`). Those panels derive prompts from corpus panel rows (edge-trim; deterministic
language-matched donor swap with speaker confounding recorded — `experiments/prosody/build_prompt_variants.py:1-10`);
they are not consented, not same-speaker, and not rate-selected. `~/upb-runtime/foundation/english24l/` contains model
files only (no voice-prompt wavs). Discriminant #5 therefore still needs a consented slow/fast pair assembled and
consent-recorded; the search was bounded (roots/depths above) and is **not** an exhaustive proof of absence.

---

## Cheapest NEXT experiment (design only — nothing queued, nothing run)

**N1. Stopping: truncation-first threshold readout on existing audio (0 GPU-h, CPU), then a small seed grid.**
(a) Truncate the existing XL/B3 late+cap wavs at their would-be −4/−6 first-cross frames (`eos_thresholds.py`
output has the frames) and re-score PER with the preserve readout on the truncated audio, plus the same truncation
applied to matched normal items as the truncation-risk control. Pre-register before looking: e.g. a threshold is
PER-safe only if truncated late/cap PER ≤ their untruncated PER + 0.02 median **and** normal-item PER degradation
≤ 0.01 median with no item losing its final word (tail-deletion check). This prices the −6 operating point that
trace analysis cannot.
(b) Generation-seed grid on the XL late-stop items (17 item-seed keys; unique filenames in `summary.json`) ×
gen seeds {11, 23, 29, 47} × checkpoints {ANCHORXL2K@500, W2} (matched panel/seeds), read by trail class
(`speech_bounds`, quoted) + PER. Tonight's overlap (14/29 late keys recur across recipes) already shows an
item×seed component; N1(b) sizes the seed lottery within one checkpoint. Small inference ask — budget-guard
estimate and queue entry are the coordinator's, not tonight's.

**N2. Boundary: inference-only panel on the typed A1 checkpoint (the prior audit's discriminant #3 remainder).**
Step 0 (CPU, prerequisite): build the PV-panel boundary sidecar with the existing fail-closed builder and calibrate
the reference gap measurer of (i) (source `words[]` × events; retain only items whose reference has a ≥0.2 s gap at
an internal annotated boundary and clean `check_words` counts). Step 1: items = retained panel items; checkpoints =
A1 typed (exists on the workers, e.g. dgx2 `A1-full-3870183` — identity to be hash-verified by the coordinator)
vs none-mode ANCHORXL2K@500; conditions on A1 = identity / events-removed / event-shifted-late (prior causal design);
gen seeds {11, 29, 47}. On the none-mode checkpoint, boundary **type** perturbation is provably vacuous
(bit-identical streams, collision proof re-executed tonight: `boundary_trace.json` equal to prior), and
presence-vs-absence is an off-manifold channel probe (adds a punctuation token never seen in training IPA; historical
policy steals `word_final`) — include it only as a labelled sanity probe, never as a prosody readout. Measurer:
continuous inter-word gap at the manipulated site and a matched control site (paired within item×seed) from forced
alignment of the generations, validated with `check_words`; alignment coverage reported with missing = attempted.
Acceptance/falsifier to be pre-registered (e.g. relocation requires shifted-site gap − original-site gap > 0.15 s
median across seeds with PER guard intact; anything less replicates the prior NEGATIVE-for-tested-form).

**Future lightweight-boundary training arm — what it would require (no training proposed):**
Sidecar fields for the typed lane **exist today** for the train pool (`boundary_events`, `boundary_known`,
`boundary_state`; 7,536 annotated / 3,876 correctly-unknown rows in `train.sidecar.jsonl`), and the typed contract
itself exists and is fail-closed (`hybrid_v3`, events on the word-final token only — prior audit A1). Missing are:
(1) trainer/collate wiring that feeds events in the current acquisition path (none-mode featurizes without them)
plus receipt recording of the boundary contract — a substantive trainer change needing independent review;
(2) a target policy that does not teach fragment-end stops (most pool targets are mid-utterance suffix fragments;
complete multi-clause targets are listed in `docs/PROSODY_AND_DURATION.md` as not yet present);
(3) the panel sidecar + calibrated gap measurer above as the evaluation gate (energy bounds alone cannot gate);
(4) a serving contract that accepts boundary events (release inference is IPA-only and A1 fails closed without
sidecars); (5) a matched none-mode control (same parent, recipe, seeds, budget) and an explicit choice of lane
width (full typed 4-way was already relocation-NEGATIVE — repeating it needs a new hypothesis, not a rerun).
Unknown-state rows must remain `boundary_known=false`, never negatives.

## What NOT to conclude

- Not that a −6 serving threshold is safe or authorised: trace timeliness is not PER safety, first-cross bins are
  spike-sensitive, and the energy end is not verified. Caps are majority-unrescued timely at −6 in XL/W2/CTRL.
- Not that late stops are an XL2K defect to be fixed in XL2K alone: W2/CTRL/B3 all produce them; XL2K produces
  about twice the rate, and B3 converts the mass to caps.
- Not that "seed23" generation is worse: train-seed23 worsens caps; generation seeds {11,29} drive the
  cap/late lottery in every set.
- Not that calibrated-cap history (§26/§28 seed-11 numbers) contradicts tonight's pooled `hit_max_frames` counts:
  different observables (seed-pooled flag vs calibrated-cell count).
- Not that internal under-pausing differs by recipe (all sets 0.06–0.08 s median max-gap by `speech_bounds`), and
  not that the FR-vs-PV pause contrast is a language effect (confounded, prior audit).
- Not that a boundary-pause number exists yet for generations: no packaged measurer at the pin; alignment is a
  proxy with a documented ~+0.4…0.5 s end bias on CV material.

## Reproduction (worker CPU unless noted)

```bash
# dgx (worker 1) and dgx2 (worker 2), after sourcing standalone/env.sh; scripts in /tmp/night_prosody/
$UPB_STAGE/cpu.sh /tmp/night_prosody/quantify_gen.py --gen-dir <GEN_PV> \
  --stit-src ~/upb-runtime/stit/8b9631f/src --out /tmp/night_prosody/<set>.json \
  --recognition <PRESERVE_DIR>/recognition.json
$UPB_STAGE/cpu.sh /tmp/night_prosody/recog_join.py <PRESERVE_DIR>/recognition.json \
  /tmp/night_prosody/<set>.json /tmp/night_prosody/<set>_recog.json
$UPB_STAGE/cpu.sh /tmp/night_prosody/eos_thresholds.py --quantify /tmp/night_prosody/<set>.json \
  --gen-dir <GEN_PV> --out /tmp/night_prosody/<set>_thr.json
$UPB_STAGE/cpu.sh /tmp/night_prosody/manifest_sample.py <MANIFEST.jsonl> <OUT.json>
$UPB_STAGE/cpu.sh /tmp/night_prosody/alignment_probe.py ~/upb-runtime/stit/8b9631f/src <OUT.json>
$UPB_STAGE/cpu.sh /tmp/night_prosody/panel_boundary_count.py <train.sidecar.jsonl> <eval_manifest.jsonl> <OUT.json>
# dev machine (pure JSON / pure python):
python3 reviews/20261216_night_prosody/summarize.py   # -> summary.json (classes, seeds, PER, thresholds, overlap)
python3 reviews/20261216_night_prosody/boundary_trace.py  # copy; -> boundary_trace.json (same collisions as prior audit)
```

Worker-side raw copies: dgx `/tmp/night_prosody/{xl2k_pv500,w2_pv,ctrl2k_pv,b3_500_pv}{,_thr,_recog}.json`,
`g1pool_sample.json`, `mitsidecar_sample.json`, `g1sidecar_sample.json`, `panel_sample.json`,
`panel_boundary.json`, `alignment_probe.json`; dgx2 `/tmp/night_prosody/xl2k_s23_pv500{,_thr,_recog}.json`.
Local sha256 (prefixes; full values in the session log / recompute with `shasum -a 256`):

| File | sha256 prefix |
|---|---|
| xl2k_pv500.json / _thr / _recog | `d224535f…` / `836e4d29…` / `75906fd8…` |
| xl2k_s23_pv500.json / _thr / _recog | `2157222f…` / `55885b9f…` / `326fd041…` |
| w2_pv.json / _thr / _recog | `2d1a8887…` / `331dc252…` / `75c23914…` |
| ctrl2k_pv.json / _thr / _recog | `45f9d64a…` / `bd685677…` / `13725f85…` |
| b3_500_pv.json / _thr / _recog | `92d15b59…` / `bed38ba4…` / `1c0545bb…` |
| summary.json | `bd94c3ad…` |
| g1pool_sample.json | `6f0a7923…` (manifest itself `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`) |
| g1sidecar_sample.json | `7b04b87f…` (sidecar itself `ffc45c66e1297ca7cd04fba08a8b37121433cd8a9bf038f18f03f83b7eb92153`) |
| mitsidecar_sample.json / panel_sample.json | `4419a60e…` / `9324d514…` |
| panel_boundary.json | `9f8162dc…` |
| alignment_probe.json / stit_alignment_8b9631f.py | `a4ccc23a…` / `a783e1a2…` |
| boundary_trace.json | `26257e28…` |
| eos_thresholds.py / summarize.py / manifest_sample.py / alignment_probe.py / panel_boundary_count.py | `98ffb993…` / `6ff6f069…` / `73ed7788…` / `dc6ef216…` / `9617d6ed…` |

## NOT verified

- No listening; no new generation; no GPU job; no training. All generation-side numbers are from saved
  generations/traces/wavs on the workers and pre-existing preserve recognition readouts.
- `speech_bounds` classes are energy estimates: the late-stop/cap/normal boundaries, every trail median, gap
  statistic and paired ratio in #1, and every Δ in #2 would move under a calibrated VAD or a different instrument
  (the prior audit shows `stit.acoustic` classifying the case item differently). Quote `speech_bounds` with them.
- PER joins: `quantify_gen.py`'s own `--recognition` join matched rows but left `per=None` (items carry
  edits/ref_len, not a `per` field); PER-by-class therefore comes from the unchanged `recog_join.py`, whose XL
  output reproduces the prior audit exactly. Recogniser calibration per language was not re-derived tonight.
- Threshold counterfactuals assume countdown-1 first-cross serving and a read-only EOS head; sustained-crossing
  rules and any serving-code change are untested tonight. Truncated-audio PER (proposal N1a) does not exist yet.
- `summarize.py`/`eos_thresholds.py` are tonight's new glue, not independently reviewed; results are PROVISIONAL
  under `docs/REVIEW_POLICY.md` until a second reviewer checks them. (Their XL inputs reproduce the prior audit's
  numbers exactly, which checks the quantify path, not the new glue.)
- (i) Panel source JSONL for the 94 PV items was not located/joined tonight (source wavs spot-checked on dgx);
  the reference-gap measurer is a feasibility design, not built or calibrated. Train-sidecar/MIT-sidecar samples
  are key/field counters, not per-row audits.
- (ii) The consented-prompt search covered the listed roots/depths only; absence elsewhere (e.g. foundation voice
  trees outside `english24l/`, release sample dirs) was not verified. A1 checkpoint identity on the workers was
  listed by directory name only, not hash-verified.
- Worker script copies lived in `/tmp/night_prosody/`; canonical copies are in this directory. The one-line
  `split`-type handling in `quantify_gen.py` is the prior audit's canonical copy, unchanged tonight.
