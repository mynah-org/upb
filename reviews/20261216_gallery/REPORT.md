# Listening gallery consolidation — report (2026-12-16)

## ⚠ OWNER-FOUND DATA-INTEGRITY ISSUE — root cause (sw_36003676) and survey

**Symptom (owner listening):** in Pack A, row
`A0MIT-sw__common_voice_sw_36003676`: the human reference speaks two
sentences, the TTS only the last. **The model, the dataset and the pool
splice are innocent; our gallery builder selected the wrong reference
audio.** Evidence chain (all values measured/read on dgx, 2026-12-16):

1. **Dataset audio** (Common Voice sw, `common_voice_sw_36003676.wav`):
   5.328 s, two clauses. Orthographic transcript (`data_N/train_ipa.jsonl`,
   `transcript_orig`): *"lakini inatarajiwa pengine kwenye masaa kama
   ishirini na nne yajayo"* (10 words) with word timings (word 6 `kama`
   starts 2.92 s).
2. **Pool preprocessing** (`mls23clean/train.jsonl`): documented self-split
   at 2.86 s — prompt = words 1–5 (2.86 s wav), **target = words 6–10**
   (`ipa` target-only; `split.ipa_full` full; target wav 2.468 s). Correct.
3. **Sidecar-v2 / MIT derivation:** `historical_ipa` = target IPA (5 words)
   ✓; `mit_ipa` likewise target-only ✓.
4. **TTS:** fed target IPA → 2.16 s output speaking only the last clause ✓.
   The compat listening pack's own `__reference.wav` is the 2.47 s target
   wav ✓ correct.
5. **Our Pack A builder (v1, defect):** compat rows — filename pattern
   mismatch fell back to the panel `source_path`; newly generated MIT rows
   — reference := sidecar `source_path`. Both are the **full 5.328 s
   recording** (verified in the shipped pack: reference player 5.33 s),
   paired with target-only IPA. Hence the symptom. It predates the packs
   in origin (the full-vs-target ambiguity of `source_path`), but the
   compat pack itself avoided it; our builder introduced the exposure.

**Survey of the defect class across both packs (all 241 pool rows,
structural join pool-row × reference path):**

- **Pack A: 30/30 sw/xh/yo MIT rows affected** (every MIT row is a
  self-split pool row; reference contained prompt sentence(s) + target).
  71 cs/en/hi/it rows used the pool target wav — unaffected.
- **Pack B: 0 affected.** FR references are full eval segments with an
  independent prompt (no self-split); all 40 PV references are pool
  target-segment wavs (35 × `wav/target/…`, 5 × MLS-it segments).
- Systematic display defect also found: v1 packs showed
  "(no orthographic text recorded)" on **62/62 Pack A main rows** and
  likewise Pack B (builder text lookups failed). Text was recoverable
  (see builder v2); now recovered for 241/241 pool rows.

**Impact on prior scientific readouts — assessed, no invalidation found
(flagged for coordinator/Neon escalation as instructed):**

- Training pool splice: correct and documented (target wav + target IPA).
- A0 matched readout (127 dev): caps/durations from generation records;
  no full-source reference involved.
- PV/FR recognition floors: `recognition_input.json` references point at
  pool **target** wavs with target IPA (`mls23clean/wav/target/…`) — real-
  speech floors score the right audio. FR floor (0.178) likewise on eval
  segments. PER/cap conclusions are **not** affected by this defect.
- The G1.1 MIT compat *scientific* summary (serving PASS, frames, unknown
  symbols) is numerical and unaffected; its listening pack used target
  references correctly.
- **What is invalidated:** any *human-listening impression* drawn from
  our v1 Pack A MIT section (30 rows) — reference/TTS content mismatch
  makes those comparisons meaningless as presented. V1 packs are
  superseded by the rebuild below; v1 ZIP hashes are recorded in the
  Pack A/B sections as-built and must not be cited for listening.

**Permanent fix:** builder v2 references the pool target segment,
recovers orthographic text (reference transcript vs target text vs
prompt text), and the tool's new content-alignment gate
(`content_match` FAIL → diagnostic, separated from audio QC; uncalibrated
→ INCONCLUSIVE) makes this class visible instead of silent. No frozen
scientific panel was modified.

## Rights audit (2026-12-16 pass on the v2 packs)

Every emitted row of both pack manifests was audited against its recorded
licence and the ZIP contents directly (`unzip -l`):

| pack | reference players | by licence | prompt players |
|---|---|---|---|
| A (`049b24ac…`) | 71/71 emitted rows | FLEURS CC-BY-4.0 ×47 · Common Voice 17 CC0-1.0 ×14 · MLS CC-BY-4.0 ×10 | **0** (101 rows `corpus_not_public`, metadata-only; 0 prompt files in ZIP) |
| B (`23d661d4…`) | 54/54 emitted rows | FLEURS CC-BY-4.0 ×22 · CV17 CC0-1.0 ×13 · MLS-French CC-BY-4.0 ×14 · MLS CC-BY-4.0 ×5 | **0** (140 rows `corpus_not_public`, metadata-only; 0 prompt files in ZIP) |

- **No missing/unknown/non-redistributable licence among embedded
  references; no removals required.** Recorded licences verified against
  `data/datasets/sources.json` (FLEURS slice CC BY 4.0 verified; CV17 CC0;
  MLS slice CC BY 4.0 verified; FR donor receipt on worker: MLS-French
  CC BY 4.0, `licence_status: RECORDED`) and the release
  `DATA_LICENCES.md` published-terms line (FLEURS CC BY 4.0 / MLS
  CC BY 4.0 / CV17 CC0). Corpus mapping is by path/name convention from
  the 2026-12-13 row check (same limitation as that record: licence
  *texts* not re-downloaded). CC-BY attribution is present per row in
  `ATTRIBUTION.md` + manifest; CV rows carry no speaker identification
  beyond pool utterance ids (Mozilla ask noted, not violated).
- **Voice prompts:** zero prompt audio in either ZIP; prompts are
  metadata-only (speaker/text/IPA/rights shown). No voice-cloning consent
  is inferred from corpus licences.
- **TTS generated audio:** Pack A — release weights CC BY 4.0 + Kyutai
  foundation CC BY 4.0 as recorded in `DATA_LICENCES.md`/identity;
  Pack B — experimental checkpoint, terms unstated/not released: treat
  the Pack B ZIP as internal/listening-only, not redistributable as a
  model output bundle (its human references remain CC-BY/CC0 as above).
- **Builder hardening (permanent):** the tool previously accepted any
  non-empty licence string. It now enforces a fail-closed allowlist
  (`licence_redistributable`: CC0/PD/CC-BY/CC-BY-SA only; NC/ND/ARR/
  unknown/unrecognised → diagnostic metadata-only, no ZIP embedding),
  applies the same check to a recorded `prompt_licence`, and emits a
  share-alike notice for CC BY-SA material. Tests: 23/23 (allowlist
  table, NC reference, SA notice, NC prompt licence). Tool sha
  `e0dceeed…` deployed symmetric both workers.
- **Rebuild proof:** both packs were rebuilt to a scratch directory with
  the hardened tool (`rebuild-check/` on dgx) — ZIP SHA-256 **byte-
  identical** to the shipped packs (`049b24ac…`, `23d661d4…`),
  dispositions unchanged. Shipped packs therefore stand unchanged; no
  player removals were needed.

Residual unverified (rights): licence texts not re-downloaded (recorded
terms relied on, as in the release record); per-file upstream revision
is dataset/pool-level in the manifests (pool row-check receipt cited in
`DATA_LICENCES.md`), not per-row URLs; speaker-consent/voice-cloning
rights for corpus prompts are *not* established by corpus licences and
are therefore never used for prompt players — a dedicated consent record
would be required before any prompt audio could be embedded.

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

## Builder changes (v2, 2026-12-16 refinement)

Permanent changes in `listening_gallery.py` (sha `f611422e…`, deployed
symmetric both workers) + `build_manifests.py` v2:

1. **Transcript recovery + distinction.** Builder joins pool rows to
   transcript indexes (`data_N/train_ipa.jsonl`, recipe_eu/africa
   `*ipa*.jsonl`, `mls_frv` train/valid) by source path; prompt/target
   portions derived from split word counts / word timings vs
   `target_start_s` (derivation recorded per row). Recovered target text
   for **241/241** pool rows (was 0/241 displayed). Rows/manifest/HTML now
   show reference transcript, target text, expected IPA, used IPA and
   recognised IPA as distinct fields.
2. **Content-alignment gate with separated verdicts** (`audio_qc` /
   `content_match` / `prompt_qc` / `tts_completion` in manifest +
   `QC_REPORT.json`, badges in HTML): structural transcript identity
   (extra/missing content → FAIL → diagnostic, direction recorded);
   recognised-reference WER via STIT `asrtext.wer_cer` only when the row
   records calibration, else INCONCLUSIVE with metric; TTS completion
   FAIL on frame cap, recognised PER judged only when calibrated
   (exact → PASS, error → WARN + metric, uncalibrated → INCONCLUSIVE).
   Missing evidence is INCONCLUSIVE, never PASS.
3. **Reference selection fixed**: MIT rows now reference the pool target
   segment wav (`audio`), not the full source recording. Crop mechanism
   added for the general case (`reference_crop` with mandatory
   `alignment_evidence`, fail-closed; raw full copy always retained) —
   not needed for these packs since correct target audio exists.
4. **Prompt provenance always displayed** (speaker/text/IPA/rights/QC);
   player only when redistributable (unchanged rule, now visible).
5. **Tests**: 19 synthetic (content mismatch → diagnostic with AUDIO
   PASS separated, structural PASS, uncalibrated → INCONCLUSIVE,
   calibrated exact → PASS, missing transcript → INCONCLUSIVE, documented
   crop recorded, undocumented crop fails closed, prompt metadata shown).
6. **Browser verification** (`browser_verify.py`, headless Chrome over
   CDP): every player force-loaded, duration/readyState/error recorded,
   filters exercised. Method/results in the packs section below.

## Tool design (v1, retained)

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

## Packs (v2 rebuild, 2026-12-16 refinement — supersedes v1 below)

Both packs rebuilt with the v2 gated builder (same checkpoint identities;
FR500/MIT generations reused), transferred to `~/Downloads/upb-gallery/`
(v1 moved aside as `*.v1-superseded*`, preserved on worker and locally),
and verified three ways: tool `verify_pack` at build, worker
`sha256sum -c SHA256SUMS` + `unzip -t`, and **headless-Chrome browser
verification** (`browser_verify.py`: every player force-loaded over
`file://`, duration/readyState/error recorded; language filter and
search exercised). Browser results: Pack A **142/142 players PASS**,
Pack B **108/108 PASS**, 0 bad players (`browser_packA_v2.json`,
`browser_packB_v2.json`).

- **Pack A v2** — ZIP SHA-256 `049b24ac…`. Pool 101 → main 62, challenge 7,
  diagnostic 2, excluded 30 (same dispositions as v1; references now
  target segments). Verdicts: audio_qc PASS 99/FAIL 2; **content_match
  PASS 101/101** (structural); prompt_qc PASS 100/WARN 1; tts_completion
  FAIL 4 (caps) / INCONCLUSIVE 97 (no recogniser records for A0 rows —
  never silent PASS). Owner row `sw_36003676`: reference 2.47 s target
  wav, reference transcript = target text *"kama ishirini na nne
  yajayo"*, prompt text *"lakini inatarajiwa pengine kwenye masaa"*
  displayed metadata-only, all separated verdicts recorded.
- **Pack B v2** — ZIP SHA-256 `23d661d4…`. Pool 140 → main 46, challenge 5,
  diagnostic 3, excluded 86. Verdicts: content_match PASS 140/140;
  tts_completion FAIL 5 (caps) / WARN 25 (PV recognised IPA, calibrated,
  PER recorded) / INCONCLUSIVE 110 (FR rows pending the FR500 preserve
  scoring launched in tmux on dgx during this session — still running at
  rebuild time; PV recognised merged from existing recognition.json).
  FR recognised merge is a follow-up re-run of `build_manifests.py` +
  tool once that scoring completes; the gate already handles the rows
  honestly as INCONCLUSIVE until then.

Receipts in this directory are the v2 `packA/packB_manifest.json` +
`pack*_QC_REPORT.json` (v1 receipts remain in git history at `ff0b5e6f`).

## Packs (v1 as built — SUPERSEDED, do not cite for listening)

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
- FR500 preserve scoring (for FR recognised IPA) was still running in a
  dgx tmux session at rebuild/commit time (session `gallery-fr500-score`:
  `preserve_score.sh ANCHORXL2KFR500-EMA@…/gen_fr500e`, log
  `~/upb-runtime/exp/gallery/fr500-score.log`); FR `tts_completion` is
  INCONCLUSIVE (caps FAIL) until `build_manifests.py` is re-run and Pack B
  rebuilt. PV recognised IPA is merged and calibrated.
- Content gate's primary evidence here is structural (pool transcript
  metadata vs target text), not ASR of the reference audio; the
  recognised-reference path (STIT `asrtext`) exists in the tool but no
  reference-audio ASR records were supplied for these packs.
- Browser verification proves loading/durations/filter behaviour in
  Chromium, not audible quality; no human listening was performed.
- The `reference_crop` mechanism is implemented and unit-tested but not
  exercised by these packs (correct target-segment audio existed).
- Prompt orthographic text for MLS-it A0/Pack-B rows is partly null
  (prompt portion derivation needs a split; independent prompts have no
  pool split) — prompt speaker/metadata still shown.
