# Listening gallery rework — round 1 (2026-12-24)

Builder (gallery-builder subagent). Build output:
`~/Downloads/UPB_listening_latest_BUILD/` (`pack/` + `pack.zip`, inputs in
`inputs/`, browser screenshots in `shots/`). This pack is NOT named final:
naming (`UPB_listening_latest.zip` + extracted folder) is the coordinator's
at delivery.

## Model identity — PLACEHOLDER, read this first

Round 1 is built with a clearly marked placeholder identity
(`inputs/identity.json`): "UPB research candidate — placeholder (round 1)",
status badge "Placeholder identity · round 1", checkpoint SHA-256 = SHA-256
of the placeholder string (no real checkpoint is claimed). The page header
says this plainly. The final identity is TBD by the coordinator (best-
candidate matrix): replace the identity file and rebuild with the same
command. Consequently the current/historical `generation_era` assignments
below are provisional relative to the placeholder and must be re-confirmed
for the final identity.

## Canonical-generator compliance and lineage (verified in git history)

- Claim in `listening_gallery.py`'s docstring ("consolidates
  `build_milestone_pack.py`, `tools/listening_lab/`") is **true**:
  `git log --follow` shows `experiments/prosody/listening_gallery.py`
  created in `5093f3e8` (2026-12-16, "Add verified listening gallery pack
  builder with STIT QC gate"), whose commit message states the same
  consolidation. Predecessors: `build_milestone_pack.py` (`319e7b83`,
  2026-12-14) and `tools/listening_lab/` (from `db1c78dc`, 2026-12-11).
  The canonical generator is therefore `listening_gallery.py`; all changes
  below were made there. No new builder script was created.
- Later duplication identified: `reviews/20261221_trackc_review/r2/export/
  reviews/20261221_gallery_v3/build_gallery_v3.py` built gallery v3
  (schema `upb-listening-gallery-v3/1`, cards × variants). It imports the
  canonical QC functions but carries its own template/selection — exactly
  the ad-hoc pattern the permanent rule in `e394adfd` (2026-12-24) now
  forbids. Round 1 does **not** use it; v3 is used only as an audio source
  (its `audio/raw__*` byte-identical relays; spot-check: mit-cs G1 HIST
  raw SHA-256 identical between v3 and `UPB_G11_MIT_INFERENCE_PACK_
  20261215_r1.zip`). Full byte-equality of all relays was **not** verified.
- Reused unchanged: STIT QC gate + thresholds, content-alignment verdicts,
  licence fail-closed allowlist, prompt-rights rule, identity fail-closed
  check, disposition precedence, raw/normalised copy handling,
  `verify_pack`, ZIP writer, attribution. All 23 pre-existing tests pass
  unmodified except two heading-string assertions updated to the new UX
  (disposition assertions unchanged).
- Changed (presentation/selection only): grouped demo cards
  (`demo_group` etc. are additive optional pass-throughs), capability
  routing with fail-closed allowlist validation, group-aware selection
  quota (singleton-group behaviour identical to before), new renderer
  (capability sections, two selectors, Advanced toggle, waveform SVGs,
  plain-language notes/tags, Technical details). QC/licence/identity/
  verification logic was not weakened; e.g. all 24 missing-reference rows
  remain `diagnostic` in `manifest.json` — they render in their capability
  section with an explicit generated-only banner, placement only.

## UX changes vs gallery v3

- Fixed title "UPB — Universal Phonetic Backbone", subtitle, two badges
  (identity status from `--identity`, "Offline audio demo"); no checkpoint
  dropdown (checkpoint text lives in Technical details only).
- Capability order, not experiment order: 1 Multilingual synthesis,
  2 Voice cloning, 3 New sentences/generalization, 4 Phonetic control,
  5 Prosody/pauses/completion, 6 Current limitations; historical
  comparisons/diagnostics behind a collapsed Research/Advanced toggle.
- One Language selector + one Demo-type selector (sticky, 44px targets).
- One card per requested text: text primary (explicit N/A when the source
  pack recorded none — 11 of 32 round-1 demos), then Human recording /
  cloned voice / alternative voices, each a compact player + static peak
  waveform; Pronunciation · Completeness · EOS chips per voice;
  plain-language notes instead of PASS/FAIL badge walls; collapsed
  Technical details per card (provenance, hashes, seed, verdicts, paths).
- Sent/expected/recognised IPA and ASR stay distinct; recognised/ASR shown
  only when recorded. Missing values are explicit N/A, never invented.
- Failures: frame-cap / long-tail / premature-stop-candidate / high-PER /
  documented-limitation notes derived from recorded evidence. EOS is
  never declared solved; completeness is "measured" only on a calibrated
  exact recogniser PASS, otherwise "not measured — listen". Historical
  at-cap renders sit in Advanced, labelled historical, and are not
  presented as current defects.

## Round-1 contents (from v3 audio on this Mac; blind packs untouched)

- 73 pool rows → 32 demo cards (30 main + 2 standalone Advanced);
  12 languages (cs de en es fr hi it pt sw ta xh yo);
  21 demos with requested text, 11 with explicit text N/A (IPA recorded);
  142 manifest players (49 reference rows, 73 generated, 20 prompt),
  255 audio files in pack (raw + normalised copies);
  texts/voices per language vary (cloning: 2 donated CC0 voices × 10 texts).
- Sections: S1 multilingual 6 demos (cs/en/hi/sw/xh/yo; A0 row current,
  G1/MIT twins Advanced — Italian excluded here because both mit-it
  renders hit the frame cap, shown in Advanced instead); S2 cloning
  10 demos (cs×1 en×2 hi×2 it×2 xh×1 yo×2, human ref + voices 0a67/1410 +
  voice-prompt players); S3 generalization 4 (de/es/fr/it fixed sentences,
  UPB-23 shown, Mixed23 twin Advanced); S4 contrasts 2 (es n/ɲ, fr ʃ/ʒ);
  S5 prosody 3 (cs/en/hi boundary cards, A1 shown); S6 limitations 5
  (ta retroflex, it voicing, it length, fr bonjour PER 1.4, pt premature-
  stop candidates); Advanced standalone 2 (mit-it frame-cap pair,
  prevfail at-cap en).
- Excluded deliberately: swahili pub cards (v3 text literally
  "NOT AVAILABLE"), ms-it prosody cards (reference licence unverified →
  would be diagnostic/metadata-only), `upb_a2_listening` (blind — not
  read, not reused), `upb_es_oracle_listening` (not touched).

## Licences

Fail-closed allowlist enforced by the generator (unchanged): reference
players only for CC0/PD/CC BY/CC BY-SA (round 1: FLEURS CC BY 4.0,
Common Voice CC0/CC BY per v3 attribution); prompt players only for the
two donated CC0 voices (`prompt_rights=redistributable` + CC0 licence);
all other prompts metadata-only. Per-recording dataset/licence/basis in
`ATTRIBUTION.md` and each card's Technical details.

## QC results (generator's own verification, `--require-stit`)

STIT src `~/source/personal/mynah-stit/src` passed with
`--require-stit` satisfied (see `QC_REPORT.json` for modules; that label
is authoritative).
Build: `{"status": "COMPLETE", ...}` — dispositions main 47 /
diagnostic 24 (all missing-reference-only) / challenge 2 (mit-it pair,
Advanced); generated QC PASS 53 / WARN 20; content PASS 20 /
INCONCLUSIVE 53; TTS completion INCONCLUSIVE 69 / FAIL 4 (frame caps);
no calibrated PASS claimed anywhere. `verify_pack` passed inside the
build (refs resolve, audio decodes, SHA256SUMS match). Independent
re-checks: all 142 manifest players exist and decode with duration > 0;
zero external references in `index.html`; ZIP has 260 entries and its
`index.html` hash matches the pack directory; pack 77 MB, ZIP 55 MB,
ZIP SHA-256 `122432454d45a8f90b4e6aa83d4ef6fd075d4c3c5348799b0eff71c460103583`.

Tests: `python3 -m pytest -q tests/test_listening_gallery.py` →
33 passed (23 pre-existing + 10 new UX tests: grouping, group quota,
advanced routing, missing-reference labelling, capability derivation,
fail-closed validation, explicit N/A, frame-cap honesty).

## Browser verification (actually rendered, Chrome headless via CDP)

Screenshots in `~/Downloads/UPB_listening_latest_BUILD/shots/`
(`mobile_top_final.png`, `mobile_cloning_final.png`,
`mobile_advanced2.png`, `desktop_limitations2.png`,
`desktop_techdetails.png`) were inspected visually. Findings fixed during
verification: mobile horizontal overflow (scrollWidth 553 → 390 after
`overflow-wrap:anywhere` + select `min-width:0` fixes; final measurement
scrollWidth = worst right edge = 390). Interactions exercised through the
real DOM controls: language filter fr → "3 demos shown" (generalization/
phonetic/limitations cards), demo filter cloning → "10 demos shown",
Advanced toggle on → "32 demos shown", Advanced section displayed, 15
in-card comparison blocks visible. Playback: first generated player and
first human-reference player both reached `readyState 4`, reported
duration 2.96 s and advanced `currentTime` while playing (headless,
muted; speed/audibility not judged). 0 broken audio elements.

## Rebuild (one command)

Round 1 exactly as built:

```
python3 experiments/prosody/listening_gallery.py --manifest ~/Downloads/UPB_listening_latest_BUILD/inputs/pool.jsonl --identity ~/Downloads/UPB_listening_latest_BUILD/inputs/identity.json --out ~/Downloads/UPB_listening_latest_BUILD/pack --zip ~/Downloads/UPB_listening_latest_BUILD/pack.zip --per-lang 50 --seed 20261224 --stit-src ~/source/personal/mynah-stit/src --require-stit
```

(`--out` must be absent or empty — remove the old `pack/` first.)
For the final pack: drop the coordinator's manifest + identity (fresh
generations in `~/Downloads/upb_gallery_handoff/`) in place of the two
`inputs/` paths, keep the same flags/seed, `--out` a fresh directory.

## NOT verified

- By-ear listening quality: no human judged pronunciation, completeness,
  EOS behaviour, or voice similarity. Machine playback only (2 sampled
  players). Waveforms are static peak envelopes, not interactive.
- Final model identity and current/historical era assignments (placeholder).
- Orthographic text for the 11 N/A demos (source packs record IPA only);
  the final handoff should supply text where it exists.
- Full byte-equality of v3 raw relays against G11/source packs (one file
  spot-checked identical).
- Real iPhone/Safari/Firefox rendering (Chrome headless + 390 px emulation
  only); Technical-details expanded state only inspected at the fold.
- Blind packs were not read or tested against, per instructions.

---

# Round 2 — final pack (UPB D3b@3000, same day)

Build output: `~/Downloads/UPB_listening_latest_BUILD/pack_final/` +
`pack_final.zip` (round-1 `pack/` kept intact). Inputs:
`inputs2/pool.jsonl` + `inputs2/identity.json`. Coordinator copies to
`~/Downloads/UPB_listening_latest.zip` + extracted folder after inspection.

## Identity (final, no longer placeholder)

`UPB D3b@3000`, label "UPB D3b@3000 — research candidate", badge
"Latest research candidate", weights EMA, step 3000, checkpoint
`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`. Full SHA-256
`ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1`
taken from `results.json` `contract.checkpoint.sha256` in the handoff
(verified: 64 hex chars, starts with the coordinator's verified prefix
`ee831b2b9434078d`; the `.pt` file itself is not on this Mac).
Generation config from `results.json` `effective_config` (cfg 2.0,
temperature 0.3, seed 11, max_frames 375, eos_threshold −1.0,
eos_countdown 1, n_steps 1, voice_sec 5.0). Homepage subtitle carries the
plain-language limitations line (Arabic experimental; EOS/completion
defects remain, some renders stop early or run long; not a stable
release). EOS is nowhere claimed solved.

## Pool construction and reference mapping

Sources (all joins by `filename`, verified 78/78 between `results.json`
and `eval_manifest.jsonl`; IPA identical in both): generated wavs from
`gen/wav/` (78, 25 MB), orthographic text from `texts.jsonl` (71/78;
all 7 Czech rows null → explicit "Requested text: not available (N/A)"),
sent IPA from `results.json` `ipa`, measures (duration_ratio, frames,
hit_max_frames, durations) from `results.json`; `eos_traces.jsonl` was
inspected but not embedded (per-frame traces stay in the handoff).

Reference/prompt files: `eval_manifest.jsonl` paths are worker-absolute;
every file was mapped to the local mirror
`~/Downloads/upb_gallery_handoff/refs_root/` + path (leading `/`
stripped) per coordinator instruction. Coverage verified on disk:
42/42 reference paths and 76/76 prompt paths present (118 files total in
`refs_root/`). Mapping recorded in each row's Technical details
(`reference licence … attribution: worker path … (local mirror
refs_root/ in handoff)`).

Licence outcome (unchanged fail-closed rules): the source manifest
records **no licence** for any reference (78/78), so no reference or
prompt player is embedded. Pool rows therefore carry `reference_source`
(dataset label from the worker path, licence "unknown — not recorded in
source manifest") without `reference_wav`, and prompt files with rights
unrecorded (prompt IPA/speaker/policy shown in Technical details).
Effect on dispositions: all 78 rows are `diagnostic` with the single
reason `missing_reference_marked_not_substituted` (recorded honestly in
`manifest.json`/`QC_REPORT.json`); by the round-1 placement rule they
render in their capability sections with a licence banner on every card
(count verified in browser: 42 banners) instead of being buried in
Advanced. Unlock path for a follow-up rebuild: supply a licence audit
(per-dataset licence strings) and include `reference_wav` — the human
players then appear automatically; no template change needed.

Demo mapping: the 18 triples sharing one reference audio (manifest
labels: base row `synthesis`, `_altA`/`_altB` rows `clone`) were grouped
into single cloning cards per the round-2 brief (base voice + alternative
prompts A/B; alt prompt speakers differ from the target speaker in
36/36 alt rows). Singletons keep their manifest demo:
`generalization` → New sentences, `prosody` → Prosody/pauses/completion.
Consequence: no standalone "Multilingual synthesis" section in this pack
(its rows are the base voices of the cloning cards); multilingual
coverage is shown by the 9-language cloning cards and the language
selector. Counts: 42 demos = 18 cloning (54 rows) + 14 generalization +
10 prosody; per language rows ar10 cs7 de10 en10 es10 fr7 hi7 it10 pt7;
71 of 78 rows carry text, cs (3 demos, 7 rows) explicit N/A.

## QC results (`--require-stit`, canonical generator)

Build `COMPLETE`; ZIP SHA-256
`1b27f948b26aa79caf0b0e0d2e4336a85aa9481fbef0e6c097f33859aa444fa1`
(159 entries, `index.html` hash matches pack dir; pack 52 MB, ZIP 37 MB).
Generator summary: dispositions diagnostic 78 (single missing-reference
reason, see above); generated QC PASS 74 / WARN 4 (all
`long_trailing_silence_warn`: en base 16210715020770514211, en altB
14488108519968749412, en 14918418536177250557, hi 17453553043152000948 —
each shows the plain-language long-tail note + "EOS · long silent tail"
chip); prompt QC PASS 77 / WARN 1 (leading-silence warn on one altA
prompt, metadata-only anyway); content/TTS verdicts INCONCLUSIVE 78/78
(no calibrated recogniser record in the handoff — tags read
"not measured", never a pass).

Duration/clipping verification (independent of the generator): all 78
generated players decode, durations match `results.json`
`duration_s` within 0.05 s (0 mismatches), minimum duration 1.76 s (no
zero-duration or empty renders), no generated QC FAIL and no clipping
FAIL. `hit_max_frames` is **false for all 78 rows** (results summary
cap_rate 0.0 caps at 375 frames; max observed 348), so no frame-cap rows
exist to surface — instead the recorded length extremes carry
plain-language notes in their cards: ar `common_voice_ar_19532641`
ratio 0.547 ("may have stopped early" candidate wording), en altB
`14488108519968749412` ratio 1.71 and fr `4336_3731_000004` ratio 2.78
("much longer … listen for a long silent tail, repetition, or extra
content"). Small hardening was added to the generator for this:
`duration_ratio > 1.5` plain note, licence-banner routing for
reference-source-only cards, and `prompt_speaker`/`prompt_policy`
pass-through to Technical details (34/34 tests pass, incl. 2 new).

## Browser verification (Chrome headless via CDP, screenshots inspected)

`shots/final_desktop_top.png`, `final_desktop_cloning.png`,
`final_desktop_cs.png`, `final_desktop_long.png`, `final_mobile_top.png`,
`final_mobile_cloning.png`. Observed: badges "Latest research candidate"
+ "Offline audio demo"; sections cloning:18 / generalization:14 /
prosody:10; "42 demos shown"; language filter cs → "3 demos shown"
(N/A text + sent IPA + licence banner visible); long/short-ratio notes
present in page text; first player plays (duration 2.64 s, readyState 4,
`currentTime` advancing); mobile 390 px emulation scrollWidth =
clientWidth = 390 (no horizontal overflow).

## Exact final rebuild command

```
python3 experiments/prosody/listening_gallery.py --manifest ~/Downloads/UPB_listening_latest_BUILD/inputs2/pool.jsonl --identity ~/Downloads/UPB_listening_latest_BUILD/inputs2/identity.json --out ~/Downloads/UPB_listening_latest_BUILD/pack_final --zip ~/Downloads/UPB_listening_latest_BUILD/pack_final.zip --per-lang 50 --seed 20261224 --stit-src ~/source/personal/mynah-stit/src --require-stit
```

(`--out` must be absent/empty first. To unlock reference players later:
add the audited licence to each row's `reference_source.license` and set
`reference_wav` to the `refs_root/`-mapped path, then re-run.)

## Round-2 NOT verified

- By-ear quality of the 78 new renders (pronunciation, completeness,
  EOS behaviour, voice similarity) — machine decode/playback only, one
  sampled player played in-browser this round.
- Reference/prompt perceptual comparison — players withheld (licence
  unrecorded); reference WAVs exist locally (`refs_root/`, coverage
  verified) but were not embedded or QC'd as players. Prompt audio was
  QC-measured by the generator (see WARN above) but not embedded.
- Czech orthographic text (7 rows N/A by source data, shown explicitly).
- Whether `texts.jsonl` strings equal the reference transcripts
  word-for-word (not asserted; content verdicts stay INCONCLUSIVE).
- EOS trace interpretation (traces inspected for presence only; helper
  claims about EOS remain "not measured" in tags).
- Real iPhone/Safari/Firefox (Chrome headless + emulation only).
