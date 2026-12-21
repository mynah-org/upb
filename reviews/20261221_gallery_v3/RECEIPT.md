# UPB Listening Gallery v3 — receipt (2026-12-21)

## Deliverable

- Build: `build/UPB_listening_gallery_v3/` (624 files: `index.html`,
  `audio/` ×618, `manifest.json`, `QC_REPORT.json`, `ATTRIBUTION.md`,
  `README.md`, `SHA256SUMS`) and `build/UPB_listening_gallery_v3.zip`
  (128 MB, SHA-256 `9896853b9f650dbc683731b2439ce6fb0c0398c9ccbd451a3cf521b45639cd35`).
  Supersedes the first-pass ZIP `54123085…bbbf3` (100 cards, 239 variants).
- **Follow-up relay (same day):** §62 R1 cells (D3B23R1, B3B23R1), seed11
  cells (PARENT11, R1_11), root `s62_eval_manifest.jsonl`, and 345 human
  reference wavs in `audio_inbox/refs/` were relayed and built in.
  All six §62 panels verified to share the identical 150-item set and
  config (cfg 2.0/seed 11/temp 0.3), so every §62 card is fully paired.
  Note: R1_11 `results.json` records checkpoint_step **2000** (card
  labels use the recorded step, not the relay shorthand).
- **Downloads copy blocked by sandbox** (`Operation not permitted` on
  `~/Downloads/UPB_listening_gallery_v3*`): coordinator copies with
  `cp build/UPB_listening_gallery_v3.zip ~/Downloads/` and
  `cp -R build/UPB_listening_gallery_v3 ~/Downloads/` (or unzip).
  Previous galleries untouched.
- Self-contained: relative paths only, no external refs (verified),
  works from `file://` and after moving (tested, below). Phone layout:
  single-column cards, sticky filters, blind/hide-metrics toggle.

## Counts (100 cards)

Sections: acquisition 31, lineage 22, failure 18, prosody 14,
compositional 8, EOS 5, contrasts 2.
Languages (full table in `manifest.json`): ar 12, sw 11, es 9, it 9,
yo 9, en 8, cs 7, de 7, xh 7, fr 6, pt 4, hi 8, ha/ta/tr 1 each.
Variants: 248 generated renders (+9 vs first pass), all playable
(0 missing players). §62 seed23 cards now carry 4 arms (parent,
B3b@2000, D3a@3000, D3b@3000); seed11 cards 2 arms (parent, R1).
Human references: 63 players (+14), 6 withheld (licence/QC gate, local
packs), 31 absent (marked per card, never invented). Relay refs: 17
adapter-F cards matched in `refs/` (ar 12/12, de 3/3, es 2/2 selected
items; PT 4/4 deliberately unrelayed → marked missing).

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
| `audio_inbox/` worker relay (dgx+dgx2) | 21 (ar62/ar62s11/ar-dose/pt-/de-ret/es-ret) | §62 AR 4-arm seed23 (parent/B3b/D3a/D3b) + seed11 pair (q\|k, ʕ\|ħ), AR dose ×4, PT nasal/retention/early-stop, DE ç retention + refs, ES anchors + refs |

Selection is deterministic (documented per card): whole source samples,
hash-order `sha256(20261221, filename)` caps where space forced choices.
FAILURE routing by rule only: frame cap, generated-QC FAIL, PER ≥ 0.85,
recorded PT duration_ratio < 0.55, documented C3 limit. No subjective
picks; EOS pathologies untrimmed.

Requested content: AR q|k + ʕ|ħ parent-vs-3000 ✓ (7 §62 seed23 cards ×4 arms + 3 seed11 cards + 2 dose);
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
variants, labelled uncalibrated). Generated verdicts: PASS 206 /
WARN 38 / FAIL 4. Raw byte-identical copies retained; FLAC→WAV and
loudness-normalised playback copies labelled, metrics on raw only.

## Validation performed

- Builder fail-closed `verify_pack` (audited v2 logic) + independent
  validator (`validate_v3.py`, no builder imports): 330 HTML refs all
  resolve, 312 unique player srcs decode with duration > 0, 618 audio
  files decode, 623 `SHA256SUMS` entries match — ALL PASS (re-run on
  this rebuild; first-pass numbers in git history of this file's build).
- ZIP integrity (`unzip -t` clean); deterministic ZIP (fixed timestamps).
- Moved-directory test: pack copied to a fresh temp dir, full validator
  re-run there — ALL PASS (relative paths proven, re-run this build).
- HTML parsed clean (100 cards, 323 `<audio>`, no unclosed tags);
  inline JS passes `node --check` (re-run this build).
- Headless browser render: **NOT verified** — Chrome aborts and Firefox
  headless produces nothing inside this sandbox. Coordinator/owner
  should open `index.html` once in a real browser (filters + blind
  toggle + a few players) before citing the gallery visually.

## NOT verified / gaps

- Browser playback/render (above); audio content was NOT human-listened
  in this build — QC is instrumental only (energy bounds ≠ VAD/ASR).
- Human references: relay `refs/` now attached for ar/de/es selected
  items (basename match; 17 cards). PT refs deliberately not relayed
  (licence unrecorded) — 4 PT cards marked missing. Local-pack withheld
  refs (6) unchanged, licence gate fail-closed.
- Remaining gaps: PT reference licence, PTACQ nasal panel dir (not
  located on workers), DE parent FS0 gen (not located) — see `NEEDS.md`.
  First-pass empty `SEQ62D3B23-EMA`/`B3B23-EMA` dirs superseded by R1 dirs.
- Sizes: pack dir 175 MB / ZIP 128 MB (raw + playback copies). Acceptable
  for desktop/phone-on-Wi-Fi; trim `raw__*.flac` copies if a lean pack is wanted.
- Panel pairing: no §62 panel failed to pair (all six filename sets
  identical, verified in builder before card creation). Space trims for
  the +3 seed11 cards: promptdiag 3→2 samples, research X_rw/X_zu dropped.
- `UPB_G1_release_samples_20261213.zip` examined, not used (duplicates
  public-pack items/voices; punctuation-split variants noted as future work).
