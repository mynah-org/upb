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

---

# ADDENDUM — Round 2 (owner rejected v1 presentation; structural layout)

Owner verdict on v1 (committed `b964a8b3`): labels improved but the page
was still a vertical sequence of players — no structural reorganization.
Round 2 implements the mockup LAYOUTS structurally in the same canonical
`experiments/prosody/listening_gallery.py` (no parallel generator, no new
audio). Round-1 history above is unchanged.

## Preview v2

`~/Downloads/UPB_listening_20261227_preview2/` (+ `.zip` alongside),
built offline via `--from-pack` from the same source pack with the same
identity overlay; v1 preview dir preserved (its `index.html`/audio were
never modified; its screenshots were briefly overwritten by a misdirected
capture and then re-rendered byte-identical from the v1 page).

## Structural changes

- **Page container:** `<main class="page">`, `max-width:1240px` (measured
  1280px incl. padding at a 1470px viewport), killing the 920px centred
  column. Mobile (≤760px) stacks columns vertically inside the same
  bordered containers (voice-box/sentence/player-row grids → 1 column).
- **Intro diagram:** compact CSS grid with ONE UPB node (`grid-row:1/3`):
  Input text → IPA frontend → UPB → Generated speech on row 1; Voice
  prompt → Acoustic conditioning → merges into the same UPB node on
  row 2 (`does NOT pass through the IPA frontend`); Human reference as a
  slim comparison-only strip. Measured height 291px — the first screen
  also shows controls and the first cloning card. The old two-UPB-box
  diagram is gone (exactly one `<b>UPB</b>` node; test-pinned).
- **Players are horizontal rows everywhere:** grid `label cell | native
  controls | waveform + duration chip`. The duration chip is the
  recorded QC `duration_s` of the played file (198/198 present), never a
  mockup value. Generated rows carry the cyan tone (mockup highlight).
- **Voice cloning (“one sentence, different voices”):** group head is now
  a two-cell target strip (Target text | IPA badge + sent IPA), one
  full-width human-reference strip, a centred info strip, then bordered
  voice boxes: left identity rail (person icon + voice label, vertical
  divider) and right stacked prompt/generated player rows with a
  `Target: …` reminder line. 18 target strips, 54 voice boxes/rails.
- **Same-voice / sentence cards (“one voice, different sentences”):**
  two-column grid — left: example chip, Input text, Input IPA chip;
  right: prompt (unless shared at head) / human / generated player rows;
  footer: observed+measured lines left, Technical details right.
  Evidence-only attention chips (frame-cap FAIL, reference content
  mismatch, ASR possible-missing-words) appear in sentence cards and
  voice boxes; in the current data zero chips render (no such evidence
  recorded) and shortness alone never earns one.
- Semantics from round 1 are preserved: grouping fail-closed rules,
  one not-measured line per recording, hidden paths in standard mode,
  one-audio-at-a-time, waveforms from the played files.

## Tests (verbatim output)

```
$ python3 -m pytest -q tests/test_listening_gallery.py tests/test_gallery_coverage.py
51 passed in 0.99s
```

New round-2 tests pin: full-width page + no 920px column, target/human
strips, voice-box count/rails, player-row tones + duration chips,
two-column sentence structure (`Sentence i of N` chips), single-UPB
diagram, and issue-chip-only-on-evidence (incl. the shortness negative).
Two round-1 assertions updated for the new structure (voice-box class,
“Acoustic conditioning” label).

## Browser verification (extent, round 2)

Real headless Chrome (CDP) on preview2 `file://` at 1470px and 390px:
page width 1280px measured; diagram height 291px; 1 UPB node; player-row
3 columns / sentence-grid 2 / voice-box 2 on desktop, voice-box 1 column
on mobile with no horizontal overflow; 42 cards, 198 audio elements,
0 broken, 198 duration chips; playback exclusivity re-verified (second
`play()` paused the first, exactly 1 playing); IT filter → 6 cards.
Screenshots `screenshot_desktop/cloning/prosody/mobile.png` in preview2
were visually inspected and match the mockup hierarchy (wide container,
horizontal rows, rails, two-column sentence cards).
NOT verified (unchanged from round 1): Safari, human listening
judgement, worker-side full build, same-voice rendering on real data
(still no verified group in the source data; synthetic tests cover it).

## Files changed in round 2 (not committed)

- `experiments/prosody/listening_gallery.py` — layout restructure only
  (render/CSS; pipeline, verdicts, grouping semantics unchanged).
- `tests/test_listening_gallery.py` — 2 assertions updated, 3 structural
  tests added.
- `docs/RESEARCH_TOOLS.md` §27 — layout described, test count 48 → 51.
- This addendum. `AGENTS.md` unchanged in round 2 (round-1 sentence stands).

## Round-2 coordinator fixes (2026-12-27, after owner rejection of v1 layout)

Owner verdict on v1: NOT APPROVED (labels only, no structural
reorganization). Round 2 implemented the mockup layouts (full-width
1240px page, single-UPB-node compact diagram, bordered voice boxes,
two-column sentence cards). Coordinator screenshot review of preview2
found three residual standard-mode leaks, fixed surgically in the
canonical generator: (1) normalisation gain values moved to Advanced
only (.srcnote); standard normnote is gain-free. (2) Owner-listening
note CSS-hidden outside Advanced (body:not(.advanced) .owner-note).
(3) preload="none" -> "metadata" so durations render before play
(0:00/0:00 fix; duration chips already present). New regression test
test_round2_standard_mode_hides_gains_and_owner_note_player_metadata.
Preview2 index.html regenerated offline via --from-pack (no new
audio); standard/research screenshots re-verified by coordinator in
headless Chrome. Known remaining deviation vs brief §2 text: voice
pairs render as stacked rows with a left identity rail (as in mockup
2 itself) rather than literal left/right columns.

## Owner approval + canonical baseline consolidation (2026-12-27)

Owner verdict on preview2: **UX/UI APPROVED** (browser-verified by the
owner). preview2 is recorded as the permanent canonical UX baseline;
AGENTS.md gallery rule updated accordingly. Small final refinements
(no redesign), implemented in the canonical generator only:
normalisation gains already Advanced-only (verified); generalization
blurb/chips now distinguish held-out corpus sentences from custom demo
sentences (manifest flag per card); duration observations render with
the neutral len-note class, separate from measured notes (shorter
never implies premature EOS); voice-prompt wording everywhere is now
"conditions voice and prosody — does not define the target text".
Anti-hardcoding audit: LANG_NAMES is display-only with code fallback
(_lang_name), no checkpoint/sample constants in the renderer; new
regression test builds a pack with a novel language code "zz".
Suite: 53 passed (gallery + coverage), coordinator re-ran.

### Exact LAN backlog (from gallery_coverage.json on preview2)

- Languages expected 12; present 9 (ar cs de en es fr hi it pt);
  absent: sw, xh, yo — each `new_generation_needed`, blocker
  `no_rows_in_manifest` (licence-clean pool selection + worker
  generation required; no language is validated by genealogy).
- Rows: 78 total; 71 reusable as-is; 0 rows need regeneration;
  78 need compute_metrics (ASR/PER pass); 78 route_not_recorded
  (frontend_id/ipa_route absent per row — record at generation);
  7 missing_text.
- Missing-generation estimate unchanged: ≤1 GPU-h for ~30 SW/XH/YO
  generations (arithmetic estimate, unmeasured on worker).
- Tonight's LAN regen: full build from the selected research
  checkpoint via the canonical command in docs/RESEARCH_TOOLS.md §27
  (generation -> scoring -> manifest -> HTML -> ZIP -> verify);
  HTML-only refresh of any finished pack via --from-pack (0 GPU-h).
