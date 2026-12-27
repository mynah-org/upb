# Listening-gallery UX overhaul — receipt (2026-12-27, Mac-only)

Status: IMPLEMENTED + VERIFIED on the development Mac (browser + automated
checks below). NOT committed (coordinator commits after verification).
No SSH/GPU/downloads were used. Mockups in `~/Downloads/mockup UX upb listen/`
were viewed as visual references only; no mockup data/metrics were copied
(the diagram mockup's prompt-through-IPA topology was explicitly not
followed — see fix 1).

## Deliverable preview

`~/Downloads/UPB_listening_20261227_preview/` (new dir; the source
`~/Downloads/UPB_listening_latest/` was never modified):
`index.html`, `audio/` (456 files copied), `manifest.json` (78 rows carried
verbatim + `html_rebuild` provenance + identity overlay recorded),
`QC_REPORT.json`, `ATTRIBUTION.md`, `SHA256SUMS`,
`UPB_listening_20261227_preview.zip` (96 MB, outside the pack dir),
`gallery_coverage.json/.md`, `VALIDATION.json`, and four screenshots
(desktop, mobile, cloning card, prosody section — all inspected).
Built in ~7 s by the canonical generator in offline HTML-only mode:

```
python3 experiments/prosody/listening_gallery.py \
  --from-pack ~/Downloads/UPB_listening_latest \
  --identity-overlay /tmp/upb_gallery_overlay.json \
  --out ~/Downloads/UPB_listening_20261227_preview
```

## Problems fixed (in the canonical generator only)

1. **Intro diagram + wrong topology risk.** New “How UPB works” diagram:
   input text → IPA frontend → UPB → generated speech; voice prompt →
   voice conditioning → UPB (explicitly *not* through the IPA frontend,
   with the sentence “The voice prompt may contain entirely different
   words…”); human reference as comparison-only.
2. **Cloning groups.** Target text + sent IPA + human reference once at
   the group head; per-voice containers pair that voice’s prompt player
   (now first, with waveform) with its generated player. Prompt
   transcript/IPA expandable only when recorded in the manifest
   (ar rows carry `prompt_ipa`; `prompt_text` is absent everywhere and
   is never invented). A group whose rows disagree on text/sent IPA now
   splits into per-row cards instead of silently showing the first row’s
   text/IPA as if shared.
3. **Same-voice generalization.** Grouping now requires a verified
   identical prompt (prompt-audio SHA-256 from the new
   `prompt_audio_sha256` manifest field / pack manifest, plus compatible
   recorded prompt speakers); the shared prompt renders once at the head
   with per-sentence cards. Speaker-name equality alone never groups.
   Held-out is labelled “(manifest flag)” only. In the current data every
   generalization/prosody prompt is distinct, so zero groups render —
   verified, not faked (the two cross-section prompt-SHA duplicates,
   it prosody ↔ it cloning altB and pt, stay ungrouped by capability).
4. **Prosody/completion honesty.** Per-example observed lines only
   (recorded lengths generated vs reference, measured long lead/tail
   silence, frame-limit record). The old “may have stopped early”
   inference from shortness is gone (“length alone does not prove an
   early stop”); no automatic premature-EOS classification. Owner
   listening context (2026-12-27) is rendered as a clearly unvalidated
   qualitative note in the prosody section via identity
   `owner_listening_note` — no emotion labels are asserted per row.
5. **Metrics readability.** The three repeated “not measured” chips per
   voice are replaced by exactly one discreet line per generated
   recording (78 lines for 78 players); measured records show
   recognised IPA/PER/ASR with provenance and an ASR-based
   possible-missing-words proxy when derivable. File paths are
   CSS-hidden in standard mode and shown under Research/Advanced;
   hashes/seed/frontend/route/licences stay in collapsed per-generation
   Technical details.
6. **Playback/waveform integrity.** One-audio-at-a-time JS (starting any
   player pauses all others, verified in Chrome). Waveforms already
   rendered from `audio[player]`; now regression-tested and verified
   for all 198 players against independent recomputation from the
   played files. `verify_pack` additionally checks every manifest
   player resolves. Dark navy/cyan theme, language/demo filters,
   responsive layout and `file://` offline operation preserved (no
   external references).
7. **Separable pipeline.** New `rebuild_html()` + `--from-pack`
   (offline, no model/re-measurement, fail-closed SHA checks) beside the
   unchanged full `build()`; `--identity-overlay`, `--no-zip` added.
   New `experiments/prosody/gallery_coverage.py` audits the 12 expected
   languages and emits the missing-generations manifest
   (reusable / missing reference / missing prompt / new generation /
   compute metrics / licence & route blockers). No language is ever
   marked validated.

## Tests (verbatim output)

```
$ python3 -m pytest -q tests/test_listening_gallery.py tests/test_gallery_coverage.py
48 passed in 0.95s
```

Baseline before changes: `34 passed`. New regression tests cover:
cloning IPA-mismatch split, prompt↔generated pairing per container,
same-voice grouping only on identical prompt hash (and never on speaker
name), no invented prompt transcript / no EOS-from-shortness wording,
`verify_pack` missing-manifest-player detection, waveform-from-played-file,
diagram topology + one-audio JS + hidden paths, HTML-only rebuild
round-trip, and coverage absent/licence/route cases.

Independent validation (`VALIDATION.json` in the preview): `verify_pack`
`[]`, 0 cloning-association violations (18 multi-row groups), 0 pairing
problems, 0 same-voice cards (correct for this data), 198/198 waveforms
match their files, 78 not-measured lines / 78 generated players, 0
premature-EOS claims, 0 external refs, Arabic text verbatim + `dir=auto`.

## Browser verification (extent)

Real Google Chrome (headless, CDP via Node) on `file://`:
42 demo cards, 198 `<audio>` elements, 0 errored players; playback probe
played player 1 then player 6 → first paused, exactly 1 playing,
duration/readyState sane; language filter `it` → 6 shown, all Italian,
reset → 42; Research/Advanced toggle → `.srcnote` display `none`→`block`;
Arabic request text rendered with `dir=auto`; owner note present;
mobile 390 px → no horizontal overflow. Screenshots (desktop/mobile/
cloning/prosody) saved in the preview dir and visually inspected.
NOT verified in a browser: Safari (no headless Safari run; the page uses
only standard `<audio controls>`, CSS flex and ES features already in the
prior pack — treat Safari playback as unverified), real audio *listening*
quality (no human listened to the preview audio in this task), and
screen-reader behaviour beyond labels/aria on the diagram.

## Data still missing (coverage summary: 9/12 languages present)

- **SW / XH / YO: absent** — no rows, prompts, references, generated audio
  or metrics at all (`new_generation_needed`). Pool selection
  (licence-clean) must precede any generation; they are not validated by
  genealogy or by this audit.
- **All 78 present rows:** no recogniser record (`compute_metrics`) — an
  ASR/PER pass is needed before any measured pronunciation/completion
  wording; until then the single not-measured line applies.
- **All 78 rows:** row-level `frontend_id`/`ipa_route` absent in the source
  manifest (`route_not_recorded`; the pack identity carries only a generic
  frontend string) — worker pool enrichment needed for per-row provenance.
- **7 cs rows:** target text absent (sent IPA only).
- **`prompt_text` absent on all rows** (10 ar rows carry `prompt_ipa`);
  IT prosody prompt speaker identity still null in the source manifest.
- **`expected_ipa` absent on all rows** (sent/used IPA shown instead).
- 71/78 rows are `reusable` as-is; 0 rows need new generation among the
  9 present languages.

## Exact LAN regen command (coordinator/worker side)

Generation itself is outside this tool (unchanged interface: pool JSONL
with `reference_wav`/`prompt_wav`/`generated_wav` + identity JSON).
For the missing SW/XH/YO rows once licence-clean pools exist there:

```
$STAGE/cpu.sh python3 experiments/prosody/listening_gallery.py \
  --manifest POOL_WITH_SW_XH_YO.jsonl --identity IDENTITY.json \
  --out ~/Downloads/UPB_listening_next --per-lang 10 --seed 20261224 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --require-stit
python3 experiments/prosody/gallery_coverage.py \
  --manifest ~/Downloads/UPB_listening_next/manifest.json --out coverage.json --md coverage.md
python3 -c "from experiments.prosody.listening_gallery import verify_pack; from pathlib import Path; print(verify_pack(Path.home()/'Downloads/UPB_listening_next'))"
```

HTML-only presentation regen from any finished pack (no GPU):
`listening_gallery.py --from-pack PACK --out NEWPACK` (see above).

**Estimated GPU-hours for the missing generations only: ≤ 1 GPU-h.**
Basis (estimate, not measured on a worker): parity with the present
9-language panel is ~10 generations/language (2 cloning groups × 3
voices + 2 generalization + 2 prosody) → ~30 generations for SW/XH/YO;
at a conservative ≤60 s all-in GPU time per generation (synthesis + IO,
checkpoint already resident) that is ~0.5 GPU-h, rounded up to a 1 GPU-h
envelope. Excludes pool selection/licence audit (CPU/human), the
separate ASR/PER metrics pass over all rows, and full-build QC (CPU).

## Files changed (not committed)

- `experiments/prosody/listening_gallery.py` — rendering/grouping honesty,
  diagram, one-audio JS, `prompt_audio_sha256`, `verify_pack` manifest
  check, `rebuild_html()`/`--from-pack` pipeline mode.
- `experiments/prosody/gallery_coverage.py` — new coverage audit +
  missing-generations manifest.
- `tests/test_listening_gallery.py` — 2 assertions updated to the new
  plain-language wording, 9 regression tests added.
- `tests/test_gallery_coverage.py` — new (5 tests).
- `docs/RESEARCH_TOOLS.md` §27 — canonical pipeline stages/commands,
  updated test count. `AGENTS.md` listening-gallery rule — one sentence
  on the separable stages (minimal).

## NOT verified

- Safari playback/rendering; human listening judgement of preview audio.
- Worker-side full build with the new template (only Mac HTML-only rebuild
  + synthetic full builds in tests were run); STIT-present path on the
  preview (QC carried verbatim from the source pack).
- Same-voice group rendering against real pack data (no verified group
  exists in current data; covered by synthetic tests only).
- The ≤1 GPU-h estimate (no worker timing was measured in this task).
