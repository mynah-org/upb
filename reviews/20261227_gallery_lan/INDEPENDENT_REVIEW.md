# Independent review — UPB listening gallery (pack of 2026-12-27)

Reviewer role: independent gallery reviewer with no project history. Judgement
is from the pack alone: `index.html` opened in default mode (Research/Advanced
off; toggled only to check what it reveals), plus `manifest.json`,
`QC_REPORT.json` and `ATTRIBUTION.md` beside it. No network, no audio
regeneration, nothing in the pack modified.

Method: rendered the page in headless Chrome at desktop width in default mode
(header and cloning cards inspected visually), then audited the full DOM/CSS
of all 54 cards (visibility rules decide what "default mode" shows), and
checked every embedded audio `src` against the files on disk and every
displayed duration against the WAV headers. Playback/sound quality was NOT
verified (see "Not verified" at the end).

Pack as presented: title "UPB — Universal Phonetic Backbone", subtitle claims
twelve languages and lists known limits (Arabic experimental; ending/completion
defects). Controls show "54 demos shown". Actual embedded players: 245
`<audio controls>` elements (see Q6 on the "287 players" claim in About).

## (1) What enters the model, and how each input is shown

Three inputs/outputs are distinguished, consistently, at three levels:

- **Header diagram ("How UPB works")**, visible before any card: an upper row
  `Input text → IPA frontend → UPB → Generated speech`, a lower row
  `Voice prompt → Acoustic conditioning →` the same UPB node, with the note
  "joins the same UPB node directly — does NOT pass through the IPA frontend".
  Below it, a separate strip: "Human reference — Separate recording of the
  target sentence — comparison only, never an input to generation." And the
  closing line: "The voice prompt may contain entirely different words from
  the target sentence; it only conditions the voice and its prosody. The words
  spoken always come from the input text, via the IPA frontend." A first-time
  reader gets the full contract here without opening anything.
- **Target text and IPA, per card.** Cloning cards use a two-cell target strip:
  left cell labelled "Target text (input)" with the quoted sentence, right cell
  badged "IPA" and labelled "Phonetic input (IPA) — sent" followed by the IPA
  string in code type. Example, English cloning card "often the backdrop to
  many photos of the ruins.": IPA shown as `ˈɔfən ðə bˈækdɹɑːp tə mˈɛni …`.
  Generalization/prosody cards use a left column with "Input text" + quoted
  sentence and "Input IPA" + an IPA pill (example, English generalization card
  "scene at the time of the explosion were treated for symptoms of shock.").
  So both the orthographic target and the exact phonetic string sent are
  visible in default mode on every card. What is *not* shown in default mode
  is which frontend produced that IPA: the collapsed "Technical details" says
  "frontend not recorded · route not recorded" and "expected IPA: N/A — not
  recorded" on the cards I sampled, so the visible IPA is asserted as "sent"
  without visible provenance.
- **Voice prompt, per card/voice.** A labelled audio player (see Q2) plus a
  collapsed disclosure "What the prompt says (recorded in manifest)" whose
  body (e.g. cloning English card above: prompt transcript "Towering above
  the north end of Machu Picchu is this steep mountain,") shows that the
  prompt words differ entirely from the target. The transcript is one click
  away but collapsed by default; in 8 donor-prompt cases the visible line
  there is instead "Prompt transcript not recorded in the manifest."
  (all SW/XH/YO donor prompts sampled).

Verdict on (1): pass. Text, IPA and voice prompt are each shown, labelled,
and explicitly assigned their roles; the human reference is correctly
presented as comparison-only.

## (2) Can the three audio roles be told apart without technical details?

Yes — on all three card types the player labels carry the distinction on
their own. Every player row shows a bold role label, a one-line sub-label, a
native player, a waveform and a duration pill; generated rows are additionally
tinted cyan (`tone-generated`).

- **Cloning** — English card, target "often the backdrop to many photos of
  the ruins." (3.5 s human). Order: a full-width "Human reference — Natural
  recording of the target sentence" strip first, then an info strip ("All
  voices below generate the same sentence…"), then one boxed voice at a time.
  In each box: "Voice prompt — speaker reference / Conditions voice and
  prosody — does not define the target text" (4.3 s) followed by cyan
  "UPB generated speech / Model output (same target sentence)." (5.1 s),
  with an italic "Target: …" line. No technical reading needed.
- **Generalization** — English card, target "scene at the time of the
  explosion were treated for symptoms of shock." Order in the right column
  is different: "Voice prompt — speaker reference" (4.1 s) first, then
  "Human reference" (4.8 s), then "UPB generated speech" (6.1 s). Labels are
  identical to the cloning card, so roles remain unambiguous, but a reader
  moving between sections must re-learn the order (reference-first in
  cloning, prompt-first here).
- **Prosody** — English card, target "was more style than substance."
  Same two-column sentence layout and same three labels in the same
  prompt → human → generated order (4.8 s / 2.5 s / 2.3 s). Roles are clear;
  what is *not* visually distinct is the prosody claim itself: beyond the
  section title/blurb ("Pauses and phrasing: what the sent IPA asks for, and
  how the ending actually lands") and the generic "Recorded lengths:
  generated 2.3 s, human reference 2.5 s." line, nothing on the card marks
  pauses or completion specifically (this card has no silent-tail note).
  The prosody cards are structurally indistinguishable from generalization
  cards except for their title.

Verdict on (2): pass for role identification; note the order change between
cloning and the other sections, and that prosody-specific evidence is thin
on the card face.

## (3) Pairing in groups

**Same text, different voices (cloning, 21 cards).** Each card holds three
voiced boxes, each box pairing exactly one prompt player with its own
generated player under a left rail label ("UPB voice — same speaker (self
prompt)", "UPB voice — alternative prompt A (different prompt speaker)",
"UPB voice — alternative prompt B …" on the English card above). Pairing is
visually enclosed, not merely sequential. One exception breaks the pattern:
the Xhosa cloning card ("ukonzakala okubangelwa zezi zinto kule ndawo
kunqabile.") — its third box contains the text "Voice prompt audio not
embedded (rights/metadata — see Technical details)." followed by an unpaired
generated player (3.9 s). That file is genuinely absent from the pack's
`audio/` folder, so this is a missing pairing, honestly labelled in place
rather than a dead player.

**Single-voice cards (generalization/prosody).** Each card shows its one
prompt exactly once; there is no duplication within a card.

**SW/XH/YO generalization pairs.** For each of these languages the pack
shows two consecutive cards with the *same* target text and the *same* human
reference recording (byte-identical: e.g. Swahili "vya sumu ndani ya maji."
reference SHA-256 prefix `dc83265bc293`, same size, in both cards), but a
different prompt and a different generated render. The shared reference is
therefore shown twice (once per card), and the two cards are titled "New
sentence" then "Same voice, new sentence" — although the sentence is the
same and the prompt voice differs. Nothing in default mode explains what
"same voice" refers to; the titles actively misdescribe the relationship.
These pairs are also the only place where a same-text/two-voice comparison
is split across two cards instead of one cloning card.

Verdict on (3): pass for cloning pairing (one labelled exception) and for
single-voice cards; the SW/XH/YO pair presentation is misleading as labelled.

## (4) SW / XH / YO presence and structural identity

Present: all three appear in the language filter and in every section —
cloning 1 card each (the other nine languages have 2), generalization 2 cards
each, prosody 1 card each. (`QC_REPORT.json` summary likewise covers 96 rows
across the 12 languages; prosody itself contains only ar/de/en/es/it/sw/xh/yo.)

Structurally they use the same player-row system, target/IPA presentation and
labels as the other languages, with four deviations visible in default mode:

1. Cloning title: SW/XH/YO cloning cards are headed "New sentence" instead of
   "Same text, different voices" (the eyebrow still says "2 · Voice cloning —
   same text, different voices", so title and eyebrow contradict each other).
2. Voice-box rail labels: boxes 2 and 3 are both labelled identically "UPB
   voice — donor prompt" on all three cards (e.g. Swahili "amani baada ya
   kushinda upya Danelaw."), whereas other languages distinguish "alternative
   prompt A" vs "alternative prompt B". In default view the two donor voices
   are indistinguishable except by order.
3. The Xhosa cloning card is the one with the missing third prompt (Q3/Q6).
4. Generalization: the paired second cards titled "Same voice, new sentence"
   exist only for SW/XH/YO (Q3), and the first Xhosa generalization card has
   the unique title "Clicks — listen" where every other generalization card
   is titled "New sentence". A first-time reader cannot tell from the pack
   what "Clicks" refers to without listening (which this review did not do).

Minor related inconsistency outside SW/XH/YO: the first voice box is called
"UPB voice — original prompt" for ar/de/es/fr/it/pt/sw/xh/yo but "UPB voice —
same speaker (self prompt)" for cs/en/hi — same role, two names.

Verdict on (4): present in all sections; structurally near-identical, with
the labelling deviations above.

## (5) What default mode shows that belongs in Research/Advanced

The Advanced toggle's actual effect (CSS + JS audited) is narrow: it reveals
`.srcnote` lines (245 player paths with per-player gain in dB) and one
`.owner-note` in the prosody section (owner listening impressions; correctly
hidden by default). There are no `.adv-block` or `#advanced-section` elements
in the page, so those two hiding rules currently guard nothing. Conversely,
the following is fully visible in default mode, no click required:

- **Raw recognizer dumps under generated players.** Every generated player
  (96 in total: 63 cloning + 20 generalization + 13 prosody) is followed by a
  "Recognised IPA: ['ɔ', 'f', 't', 'ə', …] (error rate …, source
  zipa-small-crctc-500k (onnx, ctc-greedy) via stit.phonetics; Gallery27
  scoring pass (STIT 8b9631f); calibrated: True/False)" paragraph — 96 dumps
  in default view, 54 of them marked `calibrated: False`. Confirmed visually
  on the Arabic and English cloning cards.
- **Repeated uncalibrated warnings.** 77 "Heard by automatic recognition: …"
  ASR lines and 59 "Possible missing words (automatic-recognition comparison,
  uncalibrated): … — listen to confirm." lines sit in default view, plus red
  "Pronunciation differs somewhere — recognised IPA does not fully match the
  sent IPA. Listen to this one." notes (52) and amber "Possible missing words
  (ASR) — listen to confirm" chips on cloning voice boxes. The uncalibrated
  qualifier is repeated per player rather than stated once.
- **Per-player loudness boilerplate.** 234 visible "loudness-normalised
  playback copy; raw retained" lines (one under nearly every player; the 11
  `raw__*` players correctly show an empty, hidden line). The detailed gain
  version is properly hidden in `.srcnote`, but the repetition itself is
  default-mode clutter.
- **"Technical details" is not gated by Advanced.** Each of the 54 cards has
  a collapsed-by-default "Technical details" disclosure (checkpoint SHA-256,
  generation config, row ids, per-file paths, licence strings mentioning
  "(worker path)", verdicts, and a raw measures JSON blob). Collapsed is
  good; but it expands in default mode without the toggle, so Advanced is
  not the boundary it appears to be. The same applies to the 87 "What the
  prompt says" prompt-transcript disclosures.
- **Implementation jargon on card faces:** chips reading "Custom demo
  sentence (manifest flag)" / "Held-out corpus sentence (manifest flag)".

Correctly hidden in default mode: audio file paths and dB gains (`.srcnote`),
the owner-note, and the contents (not the summaries) of both disclosure
types. No hashes appear in default-visible text; the checkpoint hash occurs
only inside collapsed Technical details / About.

Verdict on (5): the recognizer-dump block is the largest default/Advanced
leak — by volume it dominates the cloning cards (each voice box carries
length lines, the red pronunciation note, the IPA token list with source and
calibration flag, the ASR line and the uncalibrated missing-words line).
Useful listening cues ("listen for dead air", recorded lengths) are mixed
into the same block, so the fix is separation, not deletion (see Top fixes).

## (6) Broken/missing players, durations, unclear labels

- **No dead embedded players found.** All 245 `<audio src>` targets exist on
  disk and are non-zero; no `<audio>` lacks `controls`; no duplicate `src`.
  Displayed duration pills contain no `0.0 s`/`0:00` values, and every
  displayed duration matches its WAV header within 0.15 s (244 WAVs checked;
  the single FLAC below was not header-checked). The native controls'
  initial "0:00 / 0:03" readout is standard browser chrome before metadata
  plays, not a defect — the adjacent duration pill shows the true length.
- **One genuinely missing prompt** (Xhosa cloning, third voice; Q3): no
  player, no file in the pack, explained in place. Its generated output is
  present but unpaired.
- **Player-count mismatch:** the About panel claims "287 audio players";
  the page embeds 245. The difference is the 42 alternative-voice human
  references counted in the manifest but not embedded as players in cloning
  cards (plus the one missing prompt). The claim should match the page.
- **One non-WAV, unnormalised reference:** French cloning card "il en
  aurait dit davantage…" embeds `raw__…__reference.flac` (10.0 s) where every
  other player is a normalised WAV. Playback compatibility (notably Safari)
  could not be verified here; at minimum it is inconsistent loudness handling
  with no default-visible explanation (its normnote is empty).
- **11 `raw__*` players** (concentrated in Arabic cards, plus one reference
  each in en/es and the fr FLAC): these play unnormalised audio while
  neighbours play normalised copies, silently. Default view gives no hint.
- **Unclear labels:** identical "donor prompt" rails (Q4); "Same voice, new
  sentence" pair titles (Q3); "New sentence" cloning titles for SW/XH/YO
  (Q4); "Clicks — listen" (XH); "(manifest flag)" chips; the duplicated
  model name in the header line ("UPB D3b@3000 — UPB D3b@3000 — research
  candidate"); section numbering "2 ·", "3 ·", "5 ·" with no 1 or 4 anywhere
  in the pack to explain the gaps.

## Not verified

- Actual playback and sound quality: no audio was listened to. Whether
  generated speech matches the prompt timbre, whether the Xhosa card contains
  clicks, whether silent tails/long renders are audible as described, and
  pronunciation accuracy are all unverified by this review.
- FLAC playback in Safari and any browser other than the headless Chrome
  used for rendering.
- Rendering below desktop width (a mobile media query exists in CSS but was
  not screenshot-tested) and the generalization/prosody card layouts
  visually (verified from DOM/CSS; cloning layout verified visually).
- Anything behind the Advanced toggle beyond confirming what it reveals
  (paths/gains and the owner-note); licence correctness of the underlying
  recordings (`ATTRIBUTION.md` was read as presented, not audited);
  correctness of IPA strings, transcripts, QC verdicts or measures in
  `manifest.json`/`QC_REPORT.json` (spot-read for identity/counts only).

## Verdict

**PASS-WITH-NOTES**

The core listening contract holds: inputs are explained up front and per
card, roles are identifiable without technical reading on cloning,
generalization and prosody cards, prompt↔output pairing is enclosed and
labelled, SW/XH/YO are present throughout, and no embedded player is broken
or zero-length. The notes are the default/Advanced separation, one unpaired
Xhosa voice, and a handful of misleading labels.

Top 3 fixes:

1. **Move the recognizer block behind Advanced** (or into Technical details):
   the 96 "Recognised IPA: […] (error rate …, source …, calibrated: …)"
   dumps, "Heard by automatic recognition" lines, and per-player uncalibrated
   missing-words warnings currently fill default view. Keep in default only
   the short listening cues (lengths, silent-tail note, one possible-missing-
   words chip) and state calibration status once, at section level.
2. **Repair the Xhosa cloning pairing and SW/XH/YO labelling:** embed the
   missing altB prompt or drop that generated box; label the two donor boxes
   distinctly (Donor A / Donor B, as other languages do A/B); give SW/XH/YO
   cloning cards the same "Same text, different voices" title; retitle or
   merge the "Same voice, new sentence" generalization pairs so the shared
   text/reference and differing prompt are stated plainly.
3. **De-clutter and correct default text:** state loudness normalisation once
   (header/section level) instead of 234 times; correct "287 audio players"
   to the embedded count (245) or embed the counted references; unify
   "original prompt" vs "same speaker (self prompt)"; fix the duplicated
   model name in the header line.

