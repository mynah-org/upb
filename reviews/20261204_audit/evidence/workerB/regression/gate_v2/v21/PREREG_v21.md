# Gate v2.1 detector: pre-registration (coordinator decision within the owner's v2 GO, 2026-12-04)

Written and hashed (`V21_FROZEN_sha256.txt`) BEFORE the validation is run. The v2 detector's failed validation
(`regression/gate_v2/detector_validation/validation.json`, NOT_VALID) stays on record unchanged. The gate rule file
`regression/adapt_gate_v2.py` and its thresholds are NOT changed; v2.1 only supplies a different `--bounds` file and
`--detector-validation` file.

## 1. Mechanism (content-aware hybrid boundary; `stit.speech_bounds.measure_hybrid`, byte copy here)
- (a) content span: first / last 20 ms frame in which the gates' CTC phone recogniser (wav2vec2-xlsr-53-espeak-cv-ft,
  the model of score_recognition; `ctc_span.py`, no new model) emits a non-blank phone token.
- (b) energy boundary: `stit.speech_bounds.measure` (as in v2).
- end = max(a_end, min(b_end, end of the run of CONTIGUOUS frames above (p10 of the clip's own frame levels + 6 dB)
  starting at a_end)); start symmetric. No recognised content -> no speech (counts -1 in the v2 length check).
- Energy can no longer cut inside recognised content; added noise can only shorten the contiguous extension.

## 2. Criterion change, with its justification
The v2 criterion D6(i) (a single missing final phone must shrink effective speech by > 10 %) is REMOVED. A one-phone
loss is about 2-5 % of an utterance, inside the ±.10 band of any duration rule, so no duration detector can meet it.
That failure is covered by the UNCHANGED, still deciding completeness check `last_phone_missing_calibrated` (and by
`empty`). No v1 dimension is dropped. Gross truncation stays a detector criterion (D3 cut, D6 ii).

## 3. Reference and fresh items
Independent reference end of speech = Silero VAD v5 (ONNX, `stit-integration/examples/runners/vad_runner.py`,
default settings) — the recogniser reference used in v2 is circular for a hybrid built on the same recogniser; it is
not used to decide. Items are disjoint from the v2 validation: real rows not in v2 D1; generated replay items not in
v2 D5 (by filename); quiet generated outputs and <= 3-frame outputs from evaluation runs / models not used in v2.
Pairs without a VAD reference (no speech found by VAD) are excluded and counted.

## 4. Acceptance (thresholds as in v2)
- D1 real recordings (20 per cs de en es fr it, 40 kab, 40 ta): early cut (end < VAD end - 0.10 s) <= 3 %; median
  (end - VAD end) within [-0.05, +0.40] s; final voiceless consonants early <= 5 % when n >= 20 (else reported).
- D2 quiet: -20 / -30 dB gain, (a) clean: found 100 %, end within 0.04 s of the original on >= 97 %; (b) + white
  noise at -75 dBFS: found >= 97 %, end within 0.10 s on >= 90 %.
- D3 synthetic: appended low-level noise 0.5 / 1 / 3 s raises the trail by L ± 0.06 s on >= 95 %; a cut at VAD end
  - 0.5 s gives end <= cut + 0.06 s on >= 95 %.
- D4 quiet generated outputs (STIT v1 active = 0, >= 3 recognised phones): speech found >= 95 %.
- D5 generated replay outputs (PX-kab base / t4000, PX-ta base / lora4000; up to 150 each): early cut <= 3 %, median
  within [-0.05, +0.40] s; early-cut rate per model reported.
- D6 (ii) <= 3-frame outputs vs base: effective ratio < -.10 on >= 90 % (n >= 5).
VALID iff all pass. If NOT_VALID: stop, report the failing component; no further iteration without the coordinator.

## 5. If VALID
Hybrid bounds of the replay rows of the 8 historical evaluations (`bounds21.py`), then `adapt_gate_v2.py`
(unchanged) with `--bounds bounds21.jsonl --detector-validation v21/validation/validation.json`, outputs
`regression/gate_v2/<eval>/adapt_gate_v21_*.{json,txt}`. Every v1 FAIL must stay FAIL; any change is explained.
The efficiency block then covers replay rows only (bounds computed there only); this is stated in the report.
