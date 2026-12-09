# Adaptation gate v2: rule and pre-registration (owner GO 2026-12-04; written and hashed BEFORE any v2 run)

Files: `regression/adapt_gate_v2.py` (rule in its docstring), detector `regression/gate_v2/speech_bounds.py` (byte copy
of `stit.speech_bounds` from the STIT integration branch), `regression/gate_v2/bounds.py` (per-output measurement),
`regression/gate_v2/validate_detector.py` (detector validation), `jobs/adapt_gate_v2.sh`. Hashes:
`regression/gate_v2/V2_FROZEN_sha256.txt`. v1 (`regression/adapt_gate.py`, sha dd3d752c) is untouched and stays the
archived v1 rule; every v1 verdict on record is preserved; v2 verdicts are written only to files named
`adapt_gate_v2_*` and are labelled v2.

## 1. What changes (the only rule change)
Completeness check `frames_rel_replay` (replay rows of non-adapted languages, paired model / base - 1, item-cluster
bootstrap, FAIL if |mean| > .10 and the interval excludes 0, PASS if the interval lies inside [-.10, +.10], else
INCONCLUSIVE: thresholds unchanged) is computed on the EFFECTIVE SPEECH DURATION of each output
(`effective_speech_s_est` = end of speech - start of speech, internal pauses included) instead of total generated
frames. Pairs: both outputs measured; base must have speech found and >= 0.3 s of effective speech (else the pair is
dropped and counted); a model output with no speech found while base has speech counts as -1.0 (complete loss; an
empty output is never excused). The v1 quantity is kept as `frames_rel_replay_total`, REPORTED, not deciding.
Reported per output and per model (not deciding): total frames, total duration, leading silence, trailing silence,
effective speech; the serving benefit of less trailing silence = mean (base - model) total duration and trailing
silence, in seconds, frames (12.5 frames / s) and % of base duration, over all rows and over replay rows.
Everything else (content, empty, cap, long trailing silence on STIT trail_s_est, last phone, leakage, onset,
contrast / twins, prior acquisitions, verdict logic, flags) is byte-identical in logic to v1.

## 2. Why the revised criterion is valid (correction of a measurement, not a relaxation)
`frames_rel_replay` exists to catch lost or rushed content on the replay languages. Total frames mixes that content
with the silence a system appends after speech. Mixed23 (the reference) trails silence: long trailing silence > .6 s
on .28-.46 of outputs in the v1 gates. The v1 dimension `long_trail` already treats that silence as a defect.
Trailing silence carries no content. Measured on KC t4000 (`overnight/eos_repair.md` §9; the rule was pre-registered):
74 % of its −1.03 s total change is trailing silence; the trail-trimmed ratio is −.006 [−.027, +.016]; recognised
phones / reference phones +.011; last phone reached +.027. So v1 penalised removing a defect. v2 measures what the
check exists for, with the same thresholds. Truncation still shows up in three places: a shorter effective speech span,
last_phone_missing (unchanged), and empty (unchanged). Restoring silence to satisfy v1 is explicitly not a fix.

## 3. Detector validation (pre-registered acceptance; the v2 length check is NOT_MEASURED -> INCONCLUSIVE unless VALID)
Reference end of speech: recogniser (wav2vec2 espeak CTC, `listening_pack.locate`) time of the phone aligned to the
LAST reference phone, accepted only if aligned and the phone error up to that time is < .5 (EOS-playbook labels).
Error e = speech_end_s_est - reference end. Final-consonant items: last reference phone in
{p t k q ʔ f s ʃ x χ h θ ħ ç c ʈ ts tʃ}. Sets (CPU, existing audio only):
- D1 real recordings: eval-manifest audio, up to 20 rows per language for cs de en es fr it, 40 kab, 40 ta.
  Accept: early cut (e < −0.10 s) <= 3 % of accepted items; on final-consonant items <= 5 % with n >= 20 (else
  reported, not deciding); median e within [−0.05, +0.40] s. Late errors (breaths, room noise) are reported.
- D2 quiet: every D1 clip at −20 dB and −30 dB gain (a) clean and (b) with stationary white noise added at −75 dBFS
  after the gain. Accept: speech found on 100 % (a) and >= 97 % (b); |end shift vs the original clip| <= 0.04 s on
  >= 97 % (a) and <= 0.10 s on >= 90 % (b).
- D3 synthetic: D1 clips + appended low-level noise (at the clip's own p10 frame level) of 0.5 / 1 / 3 s: the trail
  estimate rises by the appended length ± 0.06 s on >= 95 %; D1 clips cut at reference end − 0.5 s (last phones
  removed): speech_end_s_est <= cut + 0.06 s on >= 95 %.
- D4 generated quiet outputs: PX-kab and PX-ta outputs that the STIT v1 estimator calls silent (active_s_est = 0)
  while the recogniser finds >= 3 phones: speech found on >= 95 %.
- D5 generated audio (use domain): base + t4000 replay outputs of PX-kab-eval and base + lora4000 of PX-ta-eval
  (up to 150 each): early cut <= 3 %, median e within [−0.05, +0.40] s.
- D6 known premature stops: (i) lora4000eh replay pairs where lora4000eh misses the last phone and base reaches it;
  (ii) <= 3-frame outputs of B9 replay1500 / K1 replay4000 / B11 lora4000: effective-speech ratio vs base < −.10 on
  >= 90 % of (i) and (ii) each.
Detector VALID iff D1-D6 all pass. Otherwise: v2 is not used for any decision, and the failing set is reported as
an estimator limitation. A changed detector needs a new pre-registration.

## 4. Re-reads (CPU, existing evaluations only; v1 re-run unchanged on the same inputs for a strict comparison)
B9-ta3-eval (lora1500, replay1500), B11-ta3-eval (lora4000), PX-ta-eval (lora4000, lora4000eh), K1-kab1b-eval-2
(lora4000, replay4000), PX-k1-eval (K1 lora4000: known-bad control, twins must FAIL), K2-kab1c-eval (c4000),
KC-kab1c-twin-eval (t1500, t4000, k2c4000), PX-kab-eval (t4000, k2c4000). Expected before reading: the defective
arms (lora4000eh, replay-only arms, K1 twin) still FAIL; any v1 FAIL -> v2 PASS is explained individually.
If KC t4000 passes v2 on PX-kab, it is reported as the PROPOSED Kabyle candidate with every unmeasured dimension
listed (tˤ cell, 5c original-language contrasts, leakage calibration, listening). Selectors and CUM3 entries are not
touched.
