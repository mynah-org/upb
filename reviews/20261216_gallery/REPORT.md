# Listening gallery consolidation — report (2026-12-16)

## Inventory: what existed, what was reused

| artefact | state found | reuse decision |
|---|---|---|
| `tools/listening_lab/` (lab/render/render_simple/words, packs `day_20261212`, `focus_20261211`) | Worker-local research packs; simple view already had filters, human-vs-model players, licence-gated references (`references.py` REDISTRIBUTABLE list) | **Reused as design precedent** (filters, licence gating, prompt-as-details); not extended — its spec/case model is lab-specific and generation-coupled |
| `experiments/prosody/build_milestone_pack.py` (176 lines) | Milestone pack builder (cards, blind A/B); copies audio, checks HTML refs only; prompt always included; no QC, no licences, no per-language quota | **Superseded by the new tool for new packs**; historical packs unchanged. Its copy+sha256 pattern kept |
| `experiments/prosody/build_prompt_variants.py` | Prompt trim/swap diagnostic panels (exploratory energy bounds, refuses overwrite, staging+rename) | **Reused** as-is for diagnostics; its atomic-build pattern adopted. Not a gallery builder |
| `experiments/prosody/stage0_audio.py` | Exploratory 20 ms energy audit, `vad_ground_truth=false` hardcoded | **Reused by reference** (documented as the uncalibrated predecessor); the gallery QC uses STIT instead where available |
| `experiments/prosody/audit_cap_waveforms.py` | CPU cap-waveform forensics (descriptive, no completeness verdict) | **Reused by reference**; gallery carries `hit_cap` through instead of re-diagnosing waveforms |
| STIT pin `8b9631f` on dgx (`~/upb-runtime/stit/8b9631f/src`) | `audio.level_stats/analyze`, `speech_bounds.measure_file`, `prompt_quality.measure/screen`, `eos_margin` (needs logits + verified ends), `recognition` (needs recogniser records). No `audiomeasures` module at this pin | **Reused directly** for level/clip/silence/speech-span/prompt-window. EOS/ASR not invoked by the pack tool (inputs absent per-file); per-row caps/PER pass through labelled |
| Prior packs `reviews/20261215_research/` + worker `exp/prosody/` | `UPB_PROSODY_MILESTONE_PACK_20261214_v2`, `UPB_PROSODY_PROMPT_DIAGNOSTIC_PACK_20261215_v1` (build_milestone_pack outputs); G11 MIT compat pack `g11-mit-compat-20261215-r1` (32 CPU renders, 2 MIT rows/language for sw/xh/yo) | **Reused as sources**: A0 matched generations and the MIT compat renders enter Pack A; old packs themselves untouched |
| Release staging on dgx | `~/upb-runtime/releases/v0.2.0-preview.2-rev3-staging-20261215/candidate/` (A0 root, A1 variant) + `g11-staging-20261215/` (G1.1-main frontend tables/provenance, same weights) | **Reused**: identity/hashes from `RELEASE.json`; CPU MIT renders use the rev3 candidate inference tree in its tested env `cleanenv.matched` |

Rewrite-vs-reuse conclusion: the HTML/ZIP pack writer did not exist in
STIT (per the 2026-12-15 STIT inventory) and the UPB builders lacked QC,
licence, quota and fail-closed verification. Exactly one new tool was
written (`experiments/prosody/listening_gallery.py`); all measurement code
is STIT's.

## Tool design

`listening_gallery.py --manifest POOL.jsonl --identity ID.json --out PACK
[--per-lang 10] [--seed] [--target-rms-dbfs -20] [--stit-src] [--require-stit]`
(see `docs/RESEARCH_TOOLS.md` §27 for the full contract). Highlights:
candidate-pool in → QC of every role → dispositions (main / challenge /
diagnostic / excluded) → deterministic quota (held-out first, category
round-robin) → raw copies + separate loudness-normalised playback copies
→ static offline HTML → fail-closed verification → `SHA256SUMS` → ZIP.
Build is atomic (staging dir, rename on success; verification failure
removes staging and exits non-zero).

## QC gate table (pack hygiene, not capability gates)

Applied per audio role; thresholds recorded verbatim in `QC_REPORT.json`.

| check | instrument | FAIL | WARN |
|---|---|---|---|
| decodability | soundfile decode | undecodable / missing | — |
| duration | header+decode | ≤ 0.05 s | < 0.3 s |
| silence | RMS dBFS (STIT `audio.level_stats`) | ≤ −60 dBFS | — |
| clipping | clip rate ≥0.999 (STIT) | > 1% samples | — |
| speech presence | STIT `speech_bounds` (energy estimate) | no speech found | — |
| leading silence | STIT speech_bounds | reference > 2 s | generated/prompt > 2 s |
| trailing silence | STIT speech_bounds | reference > 3 s | generated/prompt > 2 s |
| dynamic range (SNR proxy) | STIT `prompt_quality` (ref/prompt) | — | < 6 dB |

Role consequences: reference FAIL → diagnostic section; generated FAIL →
challenge/failures section (playable only if decodable and >0.05 s);
prompt FAIL → no prompt player (row stays). Without STIT the same gates
run on labelled internal energy fallbacks and the pack is marked
`FALLBACK_UNCALIBRATED`.

## Packs

Both packs were built on dgx through `$STAGE/cpu.sh` with
`--require-stit --stit-src ~/upb-runtime/stit/8b9631f/src` (all three STIT
modules active), transferred to this machine, and re-verified locally
(`verify_pack` returns no errors on either; ZIP SHA-256 match the worker
values; `sha256sum -c SHA256SUMS` passes on the worker). Packs live
OUTSIDE git at `~/Downloads/upb-gallery/`; only `manifest.json` /
`QC_REPORT.json` / identity / summaries were copied here (sanitised of
absolute home paths; no audio files — verified: 0 audio/ZIP files under
`reviews/20261216_gallery/`).

### Pack A — `packA-g11-a0/` (public G1.1 A0)

- Identity: G1.1-main A0, weights of v0.2.0-preview.2-rev3 (source
  checkpoint `e6732da1…`, export `213c5def…`, verified equal in
  `RELEASE.json`). No EXPERIMENTAL label (public release checkpoint).
- Routes: cs/en/hi/it historical retained route (matched-panel EMA
  generations, seed 11 cfg2 temp0.3); sw/xh/yo MIT-only rows — 2/language
  pre-existing compat CPU renders + 8/language new CPU renders
  (`gen_mit_panel.py`: 24/24 PASS, 0 unknown-symbol rows, 4 frame caps;
  release file hashes match `RELEASE.json`). sw/xh/yo historical matched
  rows deliberately excluded (no route mixing).
- Pool 101 rows → main 62 (cs 10, en 10, hi 10, it 10, sw 10, xh 6, yo 6 —
  xh/yo lost rows to caps/QC, see below), challenge 7, diagnostic 2,
  excluded-not-selected 30. QC verdicts: reference PASS 69 / FAIL 2;
  generated PASS 48 / WARN 18 / FAIL 5; prompt PASS 69 / WARN 2 (no prompt
  players: corpus rights). 137 loudness-normalised playback copies.
- ZIP `packA-g11-a0.zip` SHA-256 `f3adb27d…` (66.7 MB; dir 91 MB).
- Receipts: `packA_manifest.json`, `packA_QC_REPORT.json`,
  `packA_identity.json`, `packA_mitgen_SUMMARY.json`.

### Pack B — `packB-anchorxl2k-exp/` (EXPERIMENTAL)

- Identity: ANCHORXL2K-11 `checkpoint_000500.pt` EMA
  (`0ee1781e…`, re-hashed on worker; §28 λ=0.03 arm) — labelled
  EXPERIMENTAL in the pack header, manifest and ZIP name.
- FR: new queue generation `SA-GALLERY-DGX-XL2KFR500E-GEN` COMPLETE
  (100/100 records, cfg2 temp0.3 seed11, 3 frame caps — all three land in
  the challenge section). Parent panel: existing
  `ANCHORXL2KPV500-EMA/gen_pv`, builder-trimmed to 5/language
  (recorded in `build_manifests.py`).
- Pool 140 rows → main 46 (fr 10, cs 5, hi 5, it 5, rw 5, sw 5, xh 5,
  en 3, yo 3), challenge 5 (3 FR caps + 2 PV yo caps), diagnostic 3
  (reference QC fails), excluded 86. QC: reference PASS 51 / FAIL 3;
  generated PASS 36 / WARN 18 / FAIL 0. 102 normalised playback copies.
- ZIP `packB-anchorxl2k-exp.zip` SHA-256 `5db130f4…` (47.0 MB; dir 65 MB).
- Receipts: `packB_manifest.json`, `packB_QC_REPORT.json`,
  `packB_identity.json`, `FR500_ENTRY.json` (exact queued entry).

## Operational record

- Budget guard read on dgx before queueing: 130.989 GPU-h used / 248.711
  remaining under the 380 ceiling (identical both workers).
- One GPU queue entry: `SA-GALLERY-DGX-XL2KFR500E-GEN` (template of
  `SA-E1-DGX-ANCHORXLFR500E-GEN`; ANCHORXL2K-11 checkpoint_000500.pt EMA,
  fr500e panel = FX3 eval manifest, rev e58f996, 0.3 GPU-h estimate).
  Preflight PASS (`entry_preflight.py`), added via `add_entries.py`
  (queue backup `standalone.json.bak-20261216T124035Z`).
- Pack A MIT rows: CPU renders via the release inference tree in
  `cleanenv.matched` (the release's tested env; `cpu.sh`'s venv lacks
  `pocket_tts` — recorded deviation, same nice/thread limits applied).
  First attempt failed closed on boundary args for the none-mode A0
  release; attempt preserved as `packA-mit-gen.failed-boundary-args`,
  call fixed (omit boundary args), rerun.
- Tool deployed symmetric: `listening_gallery.py` sha256
  `89222b21…` on dgx and dgx2 `~/upb/experiments/prosody/` (hash-verified
  after scp on both). dgx2's seed-23 chain started 12:38 UTC during this
  session; the newly copied file is not imported by any running job
  there, and no dgx2 tree file was modified.
- Nothing published to HF; no audio committed to git (packs live in
  `~/Downloads/upb-gallery/`; only manifest/QC/report JSONs copied here).

## Unverified

- **No listening was performed by the author of this report.** Pack
  contents are numerically verified (decode/duration/checksums/refs), not
  human-audited. WARN rows (long silences, low dynamic range) are listed
  in `QC_REPORT.json` for the listener.
- ASR/PER and EOS-margin verdicts are **not** in these packs: the tool
  does not run recognisers, and no recognition records were merged into
  the manifests. Caps are carried from generation records only.
- Pack A cs/it MIT-route identity is exactly the G1.1 declaration
  (historical route retained, `NO_MIT_TABLE`); no all-MIT claim is made.
  sw/xh/yo MIT rows are serving renders (strict IPA, 0 unknown symbols),
  not acoustic-equivalence evidence — click/phonetic adjudication stays
  open per the release provenance.
- Licence mapping follows path/name conventions from the release
  `DATA_LICENCES.md` 2026-12-13 row check; licence *texts* were not
  re-downloaded (same limitation as that record states).
- MIT panel voice prompts: pool prompt files where present, else the
  row's own reference recording (recorded per row on the worker in
  `packA-mit-gen/records.jsonl`); some prompts are shorter than 5 s
  (release warning observed in the render log).
- `text` is null for MIT train-pool rows (sidecar carries IPA + hashes,
  no orthography) — shown as IPA-only in the gallery, marked not hidden.
- Independent review of the new tool by a second model was not run in
  this session (no changed trainer/objective; pack tooling only). Worker
  deployment of `listening_gallery.py` is hash-verified on both workers
  but the deployed copies were not re-executed there beyond Pack A/B
  builds on dgx (dgx2 execution of the tool remains unverified).
