# UPB Listening Gallery v3 — receipt (2026-12-21)

## Deliverable

- Build: `build/UPB_listening_gallery_v3/` (579 files: `index.html`,
  `audio/` ×573, `manifest.json`, `QC_REPORT.json`, `ATTRIBUTION.md`,
  `README.md`, `SHA256SUMS`) and `build/UPB_listening_gallery_v3.zip`
  (112 MB, SHA-256 `5412308559557735fadee33d9a59179b31f79b05f015640ecb776b20c3cbbbf3`).
- **Downloads copy blocked by sandbox** (`Operation not permitted` on
  `~/Downloads/UPB_listening_gallery_v3*`): coordinator copies with
  `cp build/UPB_listening_gallery_v3.zip ~/Downloads/` and
  `cp -R build/UPB_listening_gallery_v3 ~/Downloads/` (or unzip).
  Previous galleries untouched.
- Self-contained: relative paths only, no external refs (verified),
  works from `file://` and after moving (tested, below). Phone layout:
  single-column cards, sticky filters, blind/hide-metrics toggle.

## Counts (100 cards)

Sections: acquisition 28, lineage 22, failure 18, prosody 14,
compositional 10, EOS 6, contrasts 2.
Languages: sw 11, en/it/es/de 9–10… (full table in `manifest.json`:
ar 9, pt 4, de 7, es 9, fr 6, it 9, en 9, cs 7, hi 8, xh 7, yo 9, ha/rw/
ko/ta/tr/zu 1 each).
Variants: 239 generated renders, all playable (0 missing players).
Human references: 49 players, 6 withheld (licence/QC gate), 45 absent
in source (marked per card, never invented).

## Sources and reuse

Prior tooling reused, not restarted: QC/verdicts/licence gate imported
from `experiments/prosody/listening_gallery.py` (20261216 audited tool);
design precedents and the content-alignment lessons (target-segment
references, separated verdicts) from `reviews/20261216_gallery/REPORT.md`.
Local sources (ZIPs in `~/Downloads`, read-only; per-file ZIP+entry+
SHA-256 in manifest, source-manifest SHA checks all match,
`integrity_flags: []`):

| source pack | cards | role |
|---|---|---|
| `UPB_PROSODY_MILESTONE_PACK_20261214_v2.zip` | 17 (ms-) | G1/A0/A1 EMA prosody, paired |
| `UPB_G11_MIT_INFERENCE_PACK_20261215_r1.zip` | 10 (mit-) | G1 vs A0 historical route, paired |
| `UPB_PROSODY_PROMPT_DIAGNOSTIC_PACK_20261215_v1.zip` | 3 (pdiag-) | prompt trim/swap interventions |
| `UPB_G1_public_listening_20261214.zip` | 12 (pub-) | cross-lingual donated voices (CC0 players attached) |
| `UPB_G1_v0.2.0-preview.1_LISTENING_PACK.zip` | 7+5 (prev-/prevfail-) | real/raw/EMA EOS triples (1/lang cap) + at_cap pathologies |
| `UPB_Research_Listening_Pack_v2.zip` | 32 (res-/resW-/resX-) | Mixed23 vs UPB-23, minimal pairs, holdouts, words, held-out X |
| `audio_inbox/` worker relay (dgx+dgx2) | 18 (ar62/ar-dose/pt-/de-ret/es-ret) | §62 AR parent vs D3a@3000 (q\|k, ʕ\|ħ), AR dose ×4, PT nasal/retention/early-stop, DE ç retention, ES anchors |

Selection is deterministic (documented per card): whole source samples,
hash-order `sha256(20261221, filename)` caps where space forced choices.
FAILURE routing by rule only: frame cap, generated-QC FAIL, PER ≥ 0.85,
recorded PT duration_ratio < 0.55, documented C3 limit. No subjective
picks; EOS pathologies untrimmed.

Requested content: AR q|k + ʕ|ħ parent-vs-3000 ✓ (7 §62 cards + 2 dose);
PT nasalization + retention ✓ (3 paired cards) + premature-stop ✓
(1 rule-found case, ratio 0.442–0.470 across checkpoints — only one PT
item met < 0.55 outside the nasal picks); DE ç ✓ as retention-through-AR
(2 ç cards + 1 x control; true parent-vs-acquired DE gen not relayed —
see NEEDS.md). Short/medium/long + isolated words ✓ (research W/X,
@500-step panel items). Paired labels state comparability per card;
non-paired items explicitly marked.

## QC

Instruments: STIT via local `~/source/personal/mynah-stit/src`
(modules recorded per file in `QC_REPORT.json`; note: local HEAD, not
the worker pin `8b9631f` — same guarded APIs). Four separated classes
per card: integrity (decode/duration/SHA), content alignment
(transcript vs target; INCONCLUSIVE when uncalibrated/missing — never
silent PASS), prompt integrity (metadata always shown; corpus prompts
metadata-only, CC0 donated voices playable), model completion
(frame cap FAIL; recognised PER only where source recorded it, 62
variants, labelled uncalibrated). Generated verdicts: PASS 198 /
WARN 37 / FAIL 4. Raw byte-identical copies retained; FLAC→WAV and
loudness-normalised playback copies labelled, metrics on raw only.

## Validation performed

- Builder fail-closed `verify_pack` (audited v2 logic) + independent
  validator (`validate_v3.py`, no builder imports): 295 HTML refs all
  resolve, 288 unique player srcs decode with duration > 0, 573 audio
  files decode, 578 `SHA256SUMS` entries match — ALL PASS.
- ZIP integrity (`unzip -t` clean); deterministic ZIP (fixed timestamps).
- Moved-directory test: pack copied to a fresh temp dir, full validator
  re-run there — ALL PASS (relative paths proven).
- HTML parsed clean (100 cards, 288 `<audio>`, no unclosed tags);
  inline JS passes `node --check`.
- Headless browser render: **NOT verified** — Chrome aborts and Firefox
  headless produces nothing inside this sandbox. Coordinator/owner
  should open `index.html` once in a real browser (filters + blind
  toggle + a few players) before citing the gallery visually.

## NOT verified / gaps

- Browser playback/render (above); audio content was NOT human-listened
  in this build — QC is instrumental only (energy bounds ≠ VAD/ASR).
- Human references for the 18 relay cards were not relayed (worker pool
  paths recorded, marked missing); PT/DE/ES licences for those items
  rest on corpus records in `ATTRIBUTION.md` notes, no ref audio embedded.
- §62 D3B23/B3B23 cells, DE parent gen, PTACQ panel: see `NEEDS.md`.
- Sizes: pack dir 162 MB / ZIP 112 MB (raw + playback copies). Acceptable
  for desktop/phone-on-Wi-Fi; trim `raw__*.flac` copies if a lean pack is wanted.
- `UPB_G1_release_samples_20261213.zip` examined, not used (duplicates
  public-pack items/voices; punctuation-split variants noted as future work).
