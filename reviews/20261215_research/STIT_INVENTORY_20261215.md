# STIT inventory at the UPB pin — 2026-12-15

Coordinator takeover (P2). Source of truth: STIT commit
`8b9631f3df872982909d914f60b2b949442844ff` (paired v3), deployed at
`~/upb-runtime/stit/current` on both workers (`docs/PINS.md`). The local
dev checkout (`mynah-stit`, HEAD `dbc3e51`) is ahead of the pin; nothing
below relies on unpinned features. Inventory method: module/function scan
of the pinned tree (`git ls-tree`/`git grep` at `8b9631f`), no code run.

## Verdict

Almost everything P2 asked for already exists in STIT at the pin. The only
real gaps are (a) no speaker-embedding evaluator and (b) no HTML/ZIP
listening-pack writer — the pack builders stay on the UPB side and consume
STIT measures. No new loudness/QC code is commissioned.

## By area

| area | STIT at pin | status / use |
|---|---|---|
| Loudness & level | `audio.level_stats` (peak/RMS dBFS, clip rate, `CLIP_LEVEL=0.999`); `acoustic.measure` (`peak_dbfs`, `rms_dbfs`, `clip_frac`, `active_level_dbfs`, `noise_floor_dbfs_est`, `snr_db_est`, `silent`); `prompt_quality.measure` (peak/RMS/clip, `active_rel_s_est`, `active_abs_s_est`, `silence_ratio_est`, dynamic range; LOW/HIGH screen sides) | **Exists.** Reuse as-is via direct measurement or `scan`. UPB `stage0_audio` remains an exploratory energy instrument; STIT `acoustic`/`speech_bounds` are the calibrated-claim path. |
| Silence / speech bounds | `audio.speech_mask`, `silence_profile`; `speech_bounds.measure` (lead/trail estimates, `peak_dbfs_p99`, `noise_floor_dbfs_p10`, `speech_found`); `segmentation`, `segcheck` | **Exists**, explicitly energy estimates, not VAD truth. Gate-2 calibration still required for claim-level use. |
| EOS / stopping | `eos_margin` (`item_facts`, `analyze`, `summarize`); `ctc_tail`; `gross` (stop-state accounting, `state`); profiles `pocket_eos_fix`, `pocket_eos_positives` | **Exists.** E1 teacher-forced traces feed `eos_margin` format; M2b stop classes remain UPB-side reporting over these facts. |
| ASR / transcript | `asrtext` (`wer_cer`, `extra_head`, `prompt_leak`, `observe`, `calibrate`); runners in `examples/runners/` (`omni_asr_runner.py`) | **Exists** as observation schema + runners; UPB CTC PER path (`preserve_score`) is the campaign instrument, cross-checked against `asrtext` where transcripts exist. |
| IPA / phone error | `recognition` (`compare`, `ref_segments`/`hyp_segments` with recogniser equivalences, `last_phone_missing`, prompt `leak`) | **Exists.** Note: recogniser inventory limits are explicit (clicks cannot be emitted — Xhosa click checks need acoustic inspection, not PER). |
| Identity / contrast calibration | `identity.calibrate` (speaker-disjoint halves, AUC/threshold fitting — the R0 Gate-2 rule), `contrast`, `calibration` | **Exists** and is the correct Gate-2 implementation for Kabyle/French cells. |
| Speaker similarity | **No embedding evaluator at the pin** (no wavlm/ecapa/xvector code). `regress`/`suite` only map an externally produced `speaker_sim` measure into verdicts. | **Gap.** Any speaker-preservation number must come from a named external runner recorded in the receipt, or stay unmeasured. Do not fabricate one inside STIT ad hoc. |
| Audio QC / integrity | `integrity` (missing/unreadable audio, duplicates, overlap), `preflight` (speaker overlap), `faults`, `lock`/`verify` (manifest byte-change BLOCK), `profile`/`validate` with pocket profiles | **Exists, stable class.** First line for training/eval/pack QC. |
| Paired statistics | `paired.compare` (v3; percentile bootstrap ≥30 units else t; sign test), `gross.compare` (MDE), `suite.evaluate` | **Exists.** `experiments/nc1/paired_recognition.py` is the UPB adapter; keep using it. |
| Reports / export | `report.render` (text/markdown, `stit.report/1`), `export.export_worst` (JSON + optional per-item WAV clips) | Text reports exist; **HTML/ZIP pack writers do not exist in STIT** — UPB builders (`experiments/prosody/build_milestone_pack.py`, `tools/release/build_g1_public_listening_pack.py`, `experiments/r9/listening/build_pack.py`, verified by `releases/v0.2.0-preview.1/verify_pack.py`) own pack assembly and must embed STIT measures per row. |
| Scan at scale | `scan.scan`/`summarize` over manifests with resumable records | **Exists** — the way to measure whole panels (training clips, eval generations, pack rows) instead of ad-hoc scripts. |

## Consequences for the active tracks

- **R0 closure:** Gate-2 = `stit.identity.calibrate` rules on real+codec
  cells; paired French/Kabyle tables via `paired_recognition` (done for
  R0R5-French). Parent baseline (R0P7) readouts reuse the same path.
- **Audio quality (owner P2):** three separate checks, three existing
  paths — training clips: `prompt_quality`/`acoustic` scan of the pool
  manifests; evaluation generations: STIT post-hoc measures + CTC PER;
  listening packs: per-row STIT measures embedded by the pack builder,
  with `verify_pack` integrity. References are never level-normalised in
  packs (normalisation hides exactly the defects P2 wants visible);
  near-silent references and broken players are pack-integrity failures,
  caught by builder + `verify_pack`, not by new tooling.
- **Single-model packs (future):** builder extension only — rows carry
  text, effective IPA + route, prompt source, human reference, TTS audio,
  ASR transcript where a runner exists, and the STIT measure set above
  with warnings; HTML/ZIP assembly stays UPB-side as today.
- **Pin discipline:** experiments record `8b9631f…`; adopting newer STIT
  (local HEAD has continuation/eos work) is a separate pin decision with
  its own smoke, per `docs/PINS.md` — not a silent checkout move.
