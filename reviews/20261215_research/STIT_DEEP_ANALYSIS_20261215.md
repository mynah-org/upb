# STIT deep analysis at the pin — 2026-12-15 (coordinator receipt)

Subagent deep analysis (read-only, git show/grep at pin `8b9631f3…` +
UPB usage audit); full report in session transcript. Coordinator summary
of load-bearing findings; numbers/hashes below are from that analysis and
spot-checked where noted.

## Pin vs local HEAD — they are divergent lineages, not ahead/behind

Merge-base `986d853…`; pin lineage `feature/dataset-receipt` (adds
`identity/select/receipt`, paired v3, suite attempted-bound) vs local HEAD
`research/phonetic-backends` (adds `continuation/independence`, phonetics
features, ZIPA/Allophant runners). A direct pin bump to HEAD would *delete*
identity/select/receipt + paired v3. "Available if pin bumps" means only
after a merge. Two UPB files already assumed the merged tree against
`docs/PINS.md`: `run_causal_readout.py` defaulted to a `dbc3e51` package
path and `experiments/r9/eos/content_frames.py` imports `stit.continuation`
(absent at pin). Both fixed at takeover (pin default + fail-closed
`BLOCKED_ON_PIN` guard; deployed symmetrically, hashes verified).

## Capability posture at the pin (condensed)

- **Stable:** lock/verify, row integrity, pocket_tts_phonemic profile,
  `paired.compare` v3 (but NOT calibrated on real checkpoint pairs:
  6–8% false FAIL at margin), `report/gate`, `phonemes` inventory.
- **Experimental but usable:** `acoustic` (rel+abs floors; quiet-output
  defect class known — use `speech_bounds` for spans), `prompt_quality`
  (screen vs caller reference only), `speech_bounds` (energy estimates,
  not VAD), `scan`, `genaudio`, `eos_margin` (research; needs verified
  two-estimate ends), `recognition`/`asrtext` (believe only with
  per-language calibration cells; clicks UNSUPPORTED by inventory),
  `identity.calibrate/joint` (speaker-disjoint halves, validated status),
  `select`/`receipt`/`atlas`/`coverage_loss` (label-only, no acoustics),
  `suite`/`regress` (exploratory until cells exist).
- **Absent at pin:** speaker-embedding evaluator in-package (research
  runners exist: direct RawNet3 + VERSA, measure named `spk_similarity`
  while `regress` expects `speaker_sim` — a real pin defect, runner-side
  fix proposed P1); HTML/ZIP listening-pack writer (UPB-side stays);
  trained/calibrated thresholds for most measures.

## Duplication verdicts (UPB side)

| UPB file | verdict |
|---|---|
| `stage0_audio.py` measure | Divergent thresholds/semantics vs STIT — replace measure layer with `speech_bounds`+`acoustic` behind adapter, keep G1 split/self-prompt parser (no STIT equivalent); schema bump + shadow run |
| `audit_cap_waveforms.py` | Flux/ZCR/periodicity have no STIT equivalent — keep UPB-side provisional, optionally donate as versioned STIT extractor later |
| `audit_causal_saved_outputs.py` | Not an audio reimplementation; its EOS summaries are NOT `eos_margin` — keep, never promote to margin claims |
| `run_causal_readout.py` measure() | Duplicates stage0 — delete in favour of STIT observations (P0 done for pin default) |
| `paired_recognition.py` | Correct reuse of `stit.paired` (fail-closed); policy divergences documented (no margin, both-present pairs, floor-based calibration vs STIT cells) — keep as adapter |
| `preserve_score.sh` + staging scorers | No STIT at all; affricate-splitting diverges from STIT contract — dual-run old vs `recognition/0` before any migration |
| Kabyle `run_score.sh` probe | Historical STIT tree (`~/stit-integration`), pinned for reproducibility — freeze; new cells via `stit.identity` |
| 4 listening-pack builders | UPB-internal duplication, no STIT writer exists — consolidate to one builder consuming a measures JSON (contract sketched in analysis §4) |
| 3 generation-manifest adapters | Adopt `nc1/stit_manifest.py` (strictest) as the single `stit.generation/0` adapter |

## Plan adopted

- **P0 (UPB-side, done at takeover):** pin hygiene (above), record STIT
  commit in outputs, use `lock/profile/validate/preflight/receipt/select`
  for datasets and `scan` for QC triage as-is, dual-run recognition before
  any scorer migration.
- **P1 (STIT-side proposals, separate repo, no pin change until reviewed):**
  speaker runner with measure-name alignment + per-language `pair_cell`
  calibration; optional pause-run measures (evaluator v2 bump); optional
  `audio-measures` batch CLI. Each with tests/smokes; core stays
  numpy+soundfile only.
- **P2 (merge + pin bump):** merge phonetic-backends into pin lineage
  (conflict expected only in `capabilities.py`), full test suite, CHANGELOG,
  push to STIT origin, then UPB pin bump on idle workers only with
  rollback trees retained, `PINS.md` updated in the same commit, contract
  smokes re-run. Only then `content_frames`/`independent_per` become legal.
- **Explicitly not built:** HTML/ZIP pack writer or licence policy in STIT,
  torch/model deps in STIT core, new UPB energy-VAD clones, level
  normalisation in packs, any gate without a per-language calibration cell.

No STIT file was changed by this analysis; nothing was deployed beyond the
two UPB-side P0 fixes above (mirrored to both workers with equal hashes).
