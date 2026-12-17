# M2 boundary-aligned pause/gap measurer — build + smoke report

Date: 2026-12-17. Ownership exercised: `experiments/prosody/boundary_gaps.py` (new),
`tests/test_boundary_gaps.py` (new), one appended section (§29b + table row) in
`docs/RESEARCH_TOOLS.md`, and this report. No other file touched; no GPU job queued;
no worker tree modified (script executed from `/tmp/m2/` on dgx via `$UPB_STAGE/cpu.sh`).

Tool sha256 (local == worker copy, verified): `fe4fa4cd…b33`. Tests: 24 passed
(`python3 -m pytest -q tests/test_boundary_gaps.py`).

## What was checked at STIT pin 8b9631f (worker trees, read-only)

- `stit.alignment`: validates existing `words[]` only (defect counts); no gap measurer. Docstring
  documents a +0.4…0.5 s word-end bias of the upstream aligner on Common Voice clips.
- `stit.recognition` runner (`examples/runners/phone_recognizer_runner.py`): greedy CTC decode;
  `times` are spans of *heard* phones in 20 ms frames, not forced alignment to a request. The
  preserve `recognition.json` on the worker carries no `times` at all (items: hyp/ref/edits only).
  Deriving word gaps from greedy times would require exact-match words and would refuse nearly
  every multi-word item at calibrated PER levels — assessed, not used as the primary path.
- `stit.ctc_tail`: `expected_phones` (per-word segmentation), `map_phones` (rules + unmapped
  fail-closed list), `viterbi_states` (best CTC state path for a target sequence given frame
  log-posteriors), `verify` (prefix posterior; thresholds explicitly NOT calibrated). No packaged
  wav→word-times function ("STIT never runs a model"); UPB already wires these pieces in
  `fr_nasal_export.py` / `completion_calib.py` (wav2vec2-xlsr-53 logits → log_softmax → Viterbi).
- `stit.speech_bounds`: `frame_levels` + level-invariant span estimate (EXPERIMENTAL proxy).

**Decision:** a defensible forced-alignment path exists by composition of pinned primitives, so
generation side implements it (`--mode forced`, coverage gate 0.95, recogniser identity recorded)
plus the energy fallback (`--mode proxy`, unattributed). The instrument still missing for a
*packaged* generation-side measure at the pin is exactly that composition inside STIT (a
wav→logp→word-times utility with a calibrated fit gate); this file is UPB glue over the pin,
labelled Experimental.

## Design (as built)

- Pure core (stdlib only at import): `classify_gap_s` (B0 <0.10 / B1 [0.10,0.30) / B2 ≥0.30 s,
  Neon #3 Q2 as specified), `validate_word_times`, `measure_gaps` (continuous gap_s + class +
  boundary label + `prev_sec_per_phone_ratio` = (dur/phones)/(Σdur/Σphones)), `target_word_times`
  / `reference_item` (row words, else split-suffix of joined source), `words_from_viterbi` /
  `forced_gaps` (word aligned iff all phones ≥1 frame; coverage < gate ⇒ abstained, no gaps),
  `energy_gaps_from_levels` (speech_bounds threshold rule replicated purely; internal runs only).
- Sidecar contract generalised after smoke: `boundary_known` bool **or** per-word bool list
  (g1-a01 format). Unknown ⇒ label null, never a negative. Labels never enter gap math
  (label-swap test-pinned, mirroring `gem_interval.py` conventions).
- CLI: `reference` (optional `--source` indexed by exact `path`, `--sidecar` by `filename`,
  `--no-segment`) and `generate --mode {forced,proxy}` (forced needs `--model-dir` snapshot;
  torch/transformers/scipy lazy, worker-only). Schema `upb-boundary-gaps/1`, refuse-overwrite,
  exit 0/4/6 (+2 usage). STIT import fail-closed (`--stit-src`/env/pin candidates), module path
  recorded.

Two defects found by the real-data smokes (fixed + regression tests added):
1. Bounds clock: pool-row `duration` is the cut target fragment; joined source word times live
   on the full-recording clock → first smoke abstained `out_of_bounds`. Bounds now use the
   source duration for joined rows (`test_joined_source_times_use_source_clock`).
2. Sidecar `boundary_known` is a per-word list in g1-a01, not a bool → `bad_boundary_events`.
   Both shapes accepted (`test_sidecar_known_list_format`).

## Smoke evidence (dgx, `$UPB_STAGE/cpu.sh`, script from `/tmp/m2/`, STIT pin src explicit)

Reference (full join chain): one G1 pool row extracted from
`~/fable-upb-staging/data/r9pool7s/train.jsonl`, run with
`--source ~/fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl
--sidecar ~/fable-upb-staging/prosody/g1-a01-0f9ba44/train.sidecar.jsonl`:

```
{"status": "COMPLETE", "mode": "reference", "summary": {"rows": 1, "measured": 1, "abstained": 0,
 "abstain_reasons": {}, "gaps_by_class": {"B0": 3, "B1": 1}}, ...}   RC=0
cs__common_voice_cs_36650783 measured, n_words=5, boundary_label_source=sidecar,
timing_source=source_join; gaps 0.08(B0) 0.10(B1) 0.08(B0) 0.10(B1);
word0 pˈaːkistˌaːnskeː [2.48, 3.08] sec_per_phone_ratio 0.816
```

Generate proxy + forced on ANCHORXL2KPV500 item `en__14449439516409895989` seed 11
(requested IPA 13 words; manifest built from `gen_pv/results.json`, wav on worker):

```
proxy:  measured, speech_span_s [0.0, 3.62], total 6.64, gaps B0x8 B1x2 (unattributed,
        vad_ground_truth=false, boundary_attributed=false)          RC=0
forced: measured, coverage 1.0 (13/13 words), gaps B0x10 B1x2,
        last word tˈaɪɾəlz ends 3.58 s; align_extra fit -0.2554, p_complete 0.3823,
        k_hat 51/51, verdict "missing" (recorded, not gated)        RC=0, wall 4.8 s CPU
```

Cross-check: proxy speech end 3.62 s vs forced last-word end 3.58 s vs the prosody audit's
independent `speech_bounds` effective end 3.62 s for this item/seed — three readings agree.
Whisper-free, no listening claimed.

## NOT verified

- No human labelling / listening; no calibration of any threshold (B-edges, coverage 0.95,
  proxy levels) on labelled pauses. Alignment bias is stated, not measured: data_N aligner
  word-end bias (+0.4…0.5 s on CV, per `stit.alignment` docstring) vs CTC frame-span
  compression on generations — the two sides' raw gaps must not be pooled without stating source.
- Forced mode ran on ONE English item (en is a calibrated cell for the preserve recogniser;
  per-language calibration for other languages not re-derived). `verify` verdict "missing" with
  p_complete 0.38 on this item shows the fit gate cannot be used uncalibrated — recorded only.
- Reference smoke is one cs row through the full join; no pool-wide rate, no boundary-site vs
  control comparison, no pause-relocation claim of any kind.
- GPU path untouched (none needed). Independent review still required before results from this
  tool are authoritative (`docs/REVIEW_POLICY.md`): status Experimental/provisional.

## Reproduction

```bash
# dev machine (pure)
python3 -m pytest -q tests/test_boundary_gaps.py        # 24 passed
python3 experiments/prosody/boundary_gaps.py --help

# dgx (worker 1), CPU only; script copied to /tmp/m2/, worker tree untouched
cd ~/upb && . standalone/env.sh
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py reference /tmp/m2/pool1.jsonl --out /tmp/m2/ref_join.json \
  --source ~/fable-upb-staging/reproducibility/G1/data_N/train_ipa.jsonl \
  --sidecar ~/fable-upb-staging/prosody/g1-a01-0f9ba44/train.sidecar.jsonl \
  --stit-src ~/upb-runtime/stit/8b9631f/src
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py generate /tmp/m2/gen1.jsonl --out /tmp/m2/gen_proxy.json \
  --mode proxy --stit-src ~/upb-runtime/stit/8b9631f/src
$UPB_STAGE/cpu.sh /tmp/m2/boundary_gaps.py generate /tmp/m2/gen1.jsonl --out /tmp/m2/gen_forced.json \
  --mode forced --model-dir ~/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398 \
  --stit-src ~/upb-runtime/stit/8b9631f/src
# /tmp/m2/pool1.jsonl and gen1.jsonl are one-row extracts (pool row; results.json record->manifest)
```

## Addendum (coordinator, 2026-12-17): Neon #4 fixes

The smoke evidence above is from revision fe4fa4cd… and is SUPERSEDED for
classification purposes (Neon #4 Q1.1/Q1.2: float-edge B-class flips and a
words_target identity bypass). Fixed revision e2779e1f… (33 tests, 9 new
regressions failing on the old code) re-smoked on dgx: reference join
measured (gaps 0.08/0.10/0.08/0.10 → B0×2/B1×2), forced generation measured
unchanged (B0×10/B1×2). See reviews/20261217_neon4/RECONCILIATION4_20261217.md.
