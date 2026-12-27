# Overview final recheck — 27 December 2026 snapshot (Mac-only)

Mac-only. Zero SSH, zero GPU, zero downloads, no publication, no commit.
Working copy: `build_overview_final.py` + `gallery_stats.json` in this
directory (copied from the canonical morning generator
`reviews/20261227_overview/build_overview_v3rev.py`; edits only here).
Deliverable: `~/Downloads/UPB_project_overview_20261227_final.pdf`.

## Build receipt

```
python3 reviews/20261227_overview_final/build_overview_final.py html
(wrote UPB_project_overview_final.html, 50417 bytes)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --disable-gpu --no-sandbox --print-to-pdf-no-header \
  --print-to-pdf=.../UPB_project_overview_final_raw.pdf .../UPB_project_overview_final.html
572844 bytes written (escalated; Chrome cannot run sandboxed on this Mac)
python3 reviews/20261227_overview_final/build_overview_final.py stamp
stamped 8 pages -> UPB_project_overview_final.pdf
copied -> ~/Downloads/UPB_project_overview_20261227_final.pdf
```

Page count: **8** (A4, `pdfinfo`). Final PDF sha256
`5d5889e07ef82fa8bfbad60d9e41af6a380776ac72f6e676e4a883edfe4a0355`.
Preserved, sha-verified untouched before/after every build step:

- `~/Downloads/UPB_project_overview_v3rev_final.pdf`
  `2a767f3f42f417f51c2e590761f6ea8d1206a5976cb1410255d4928a695b2d26`
- `~/Downloads/UPB_project_overview_20261227.pdf` (morning build)
  `bb8b8d4a13ea823617aba756429da1ff386a63839dab4d4c353a37d586af2fcf`

The final builder's `DEST_PDF` points only at the new `_final` path;
the canonical morning generator was not edited or re-run.

Visual verification: all 8 pages rendered to PNG (`pages/p01.png` …
`p08.png`, 130 dpi via the stamp step) and inspected as images —
cover/IPA strip (p.1, /ɑ̃/ and /sˤ/ intact), Fig. 1 (p.2), Fig. 2 +
§3 dose/trait text (p.3), Figs. 3–4 + §4 (p.4), Fig. 5 + Table 1
(p.5), §6 four-way split + Fig. 6 (p.6), EOS scoped paragraphs
(p.7), gallery/§9/Refs (p.8). No cut or overflowing text, no
near-empty page (white space at feet of pp. 2/4/5 is figure/table
avoidance, as in the morning build). First build spilled to 9 pages
(References alone on p.9); recovered to 8 by layout only (body
10.1pt/1.40 → 10.0pt/1.34, Fig. 3/5/6 widths 52/58/68% → 50/50/58%,
h2 margins tightened) — no required content cut. Fig. 5 legend
offsets fixed (`natural dose` above / `PT-context replay` below the
convergence point; previously both labels carried the same offset).
Text-layer greps on the final PDF: no internal IDs
(PLAST|KABIG|D3a|D3b|FS0|S72|S69|KAVEL|GENmimi|TAMIL1), no removed
bad phrases (see items 3/5/7).

## Per-item verdicts

### 1. Cover/abstract anchor vs acquired vs gallery — FIXED

Cover now says “7 anchor languages” everywhere: subtitle (“from
seven anchor languages chosen for phonetic coverage”), stat strip
(“7 anchor languages / 11,412 rows (≈22 h) in the G1 anchor pool”),
Fig. 2 box, §3 first paragraph (“seven anchor languages — the G1
anchor pool: Czech, English, Hindi, Italian, Swahili, Xhosa and
Yoruba”). Later-acquired DE/ES/PT, Arabic and single traits are
never counted in the seven. Gallery coverage is stated separately
as 9 present of 12 targeted (§8, Ref 5, item 9). §2 sibling fix:
backbone “≈316M parameters, ≈317M including the encoder” removes
the 316M/317M cover mismatch.

### 2. Genealogy three-way distinction — FIXED

Public line (English foundation → G1 anchor → G1.1 public preview),
cumulative DE→ES→PT experimental lineage, and Arabic/single-trait
research candidates/screens are now distinguished in Fig. 2 caption,
§3, §4, §5 intro/Table 1 and §9. §4 singular “The 3,000-step …
checkpoint remains a research candidate” pluralised to both
3,000-step arms as research candidates (natural-dose recipe first —
the simpler candidate basis per the dose/context tie-break —
context variant second; receipts: `docs/SUPERVISED_TRACK.md` §62,
`reviews/20261221_trackc_review/export/reviews/20261220_s61prep/D3_REPORT.md`,
PLAN §13.29 D3b@3000-R1 research candidate). Added explicitly
(Fig. 2 caption, §3 closing, §9): Georgian/Tamil single-trait
screens and plasticity arms are diagnostics/screens, not steps in
the cumulative chain, not parents of the Arabic checkpoints, and
not parents of G1.1. No internal IDs printed.

### 3. French “few hundred steps” generalisation — FIXED (claim scoped, universal form REMOVED)

Morning Fig. 3 caption (“Acquiring a language is a matter of
hundreds of steps…”) and §3 (“the operating point is early, which
is what makes per-language additions cheap”) generalised one
panel. Now: §3 scopes to “controlled French experiment (seed 11),
500 steps … 0.104 on the 100-item panel … On this French panel the
best measured point is early (500 steps); that panel-specific
optimum does not set a universal step count — Arabic /q/ below
needed 3,000 steps, Georgian labial 500, Tamil stop 100 on their
own panels.” Fig. 3 caption carries seed/panel/floor and “no
universal step count is claimed.” §8 rewritten the same way
(item 7). §1 hypothesis (“should acquire … quickly”) kept as
hypothesis only. Values verified: FX3 0.104/0.109/0.144, floor
0.178 (`STATE.md` French curve, 100 units).

### 4. Charts/tables vs receipts — VERIFIED, with FIXED labelling

- Fig. 3 values correct (above); seed 11 now printed.
- Fig. 4 enlarged panel (213 marked/81 speakers): parent .042,
  baseline 2,000 steps .343, natural dose 3,000 .446, PT-context
  3,000 .502, seed replicate .343 — exact vs D3_REPORT §62
  (parent .042 | B3b .343 | D3a .446 | D3b .502 | R1(s11) .343;
  FA ≤.038). Caption now states seed-23 arms + seed-11 replicate.
  §4 now gives the primary-comparison form: dose +0.103
  [+0.023, +0.190] and context +0.056 [−0.004, +0.120] at 97.5%
  simultaneous intervals (previously interval form unstated);
  ΔCI-lo +0.338 for D3a unchanged.
- Fig. 5 dose values exact vs D3_REPORT dose table
  (D3a .167/.222/.407/.500/.556; D3b .130/.204/.370/.500/.519).
  Unit FIXED: “54-item panel” → “54 marked tokens (34 items)”
  (panel freeze: 34 unique items / 54 marked rows,
  `docs/SUPERVISED_TRACK.md` §62 freeze).
- Fig. 6 EOS diagnose exact vs D3_REPORT (PV parent .500 → .474 →
  .441 → .424; PT parent .174 → .318 → .238 → .280). Parent
  baselines now printed in caption/prose (item 5) so “from 1,000”
  cannot be read as zero-before.
- Table 1: anchor floor languages, DE/ES/PT 2-of-3 seeds (third
  misses ES absolute by +0.0005 pooled; s23 + S47 pass —
  `docs/SUPERVISED_TRACK.md` STEP3TRIM25P readout), Arabic
  0.04→0.45, trait recalls — all verified unchanged in substance;
  stopping row scoped (item 5/6), Arabic limits pluralised.
- §3 replay: “647 rows” now “647 rows, 629 trainer-effective”,
  scope corrected to the measured step (“Spanish/parent panels
  passing, no caps at that measured step”; CI-upper +0.0081 —
  `FINDINGS.md` scalable replay). §4 pharyngeal 0.969 @500 /
  /q/ 0.074 vs parent 0.056 verified (`FINDINGS.md`).
- §6 numbers verified unchanged: decodability CI-lowers ≥0.968,
  PT 0.772; transplant +1.15 vs clean gap +3.43, distant +0.04,
  wrong-modifier −0.36, layer 12; LOPO steering +0.21 vs floor
  0.86, 12 cells (`FINDINGS.md` Gate-0/A3).

### 5. EOS categorical wording — FIXED (categorical claims REMOVED)

Removed: “the model does track completion”, “completion is already
tracked” (countdown-head rationale), unverified “paired logit
differences around +10”, and Table 1’s unscoped
“completion-contingent response … measured”. Replacement (§7,
receipt: TF v3 paired differential, branch A1, `FINDINGS.md`):
teacher-forced design stated (content-end vs mid-utterance slice,
identical +25 silence frames, clipped excluded); PV firing
51%/48% vs ~1% (discordant 38 vs 0), PT 32%/36% vs 7%; delta-logit
intervals exclude zero at frames 3/6/12 in all four pairings;
scoped reading = differential response under ground-truth history
only; closed-loop vs open-loop timing explicitly undistinguished;
no reliable-free-running-stopping claim. Representation paragraph
kept scoped: codec collapse 0.868 → 0.446 native / 0.511
re-encoded (verified, `reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md`),
Tamil decodability now precisely “wav2vec2-xlsr-53 SSL layer 8”
(external frontend, not backbone taps — the corrected identity in
that receipt), GENmimi anomaly 0.618 > 0.527 kept conditional on
the owed lag sweep. “None of this solves stopping” retained; no
solved-EOS claim anywhere. Cover/§8 “improving” progress wording
also removed (item 7).

### 6. Decodability / causality / acoustic / zero-shot — FIXED

§6 retitled paragraphs (“Decodability (information present)”,
“Representational causality”) and the steering paragraph rewritten
to keep four claims separate in one explicit taxonomy:
decodability (present) ≠ representational causality (transplant /
segment-final steering moves probe score, narrowly — directional
representational leg only, no invented magnitude) ≠ acoustic
realisation (inconclusive as measured: readout failed calibration,
measurement-side defect since superseded, corrected re-evaluation
owed — `docs/SUPERVISED_TRACK.md` §69/§69c corrigendum) ≠
zero-shot composition (cross-language modifier transfer: not yet
run, design conditional on a calibrated acoustic measurer;
supervised acquisition is none of the four by itself). The §4
callout (“Supervised acquisition is not zero-shot composition”)
verified consistent; Table 1 “zero-shot composition not
established” retained.

### 7. Already-executed interventions in future tense — FIXED

- H1 trim: was “The next intervention therefore targets the data:
  trim training audio…”. REMOVED as future work. Now past tense
  with outcome: 1,000-step trimmed-replay test did not improve EOS
  endpoints (PV late unchanged, PT premature point adverse, locked
  verdict inconclusive, no continuation promoted —
  `reviews/20261222_neon_h1/H1_EOS_READOUT_RECEIPT.md`); trimming
  kept only as label hygiene for future pools, EOS-fix claim
  explicitly unproven.
- E4 duration-weighted replay: now stated as tested, no material
  premature-stop reduction in its tested form (`FINDINGS.md` §63
  E4 NEGATIVE for the tested form) — not offered as next step.
- EOS head swap: already past tense in morning text; now scoped
  (“tested parent and child … in that tested form”). Verified
  kept, not future.
- Threshold delays: never proposed in the overview; verified
  absent (no threshold-delay remedy implied by the rewrites).
- dur_prior: correctly absent — the diagnostic residual screen’s
  missing-baseline limit is internal; the public text claims no
  residual-head result and names only the owed readout-side work
  (`reviews/20261227_prep/eos/EOS_PREP.md` BLOCKED form).
- Countdown/progress head: “on hold because completion is already
  tracked” REMOVED; now “does not run under the locked branch
  rule after the teacher-forced differential result”.
- §8 “Stopping … is improving” REMOVED → “remains unreliable
  enough to block promotion”; cover bullet harmonised the same way.

### 8. Sources/licences/lineage — VERIFIED-UNCHANGED (one genealogy clause FIXED, item 2)

Kyutai Pocket TTS attribution preserved verbatim (CC BY 4.0,
`languages/english_2026-09_24l`, revision `db04f0e`; voices CC0;
§9 + Ref 1). Code MIT / weights CC BY, MIT-sourced sw/xh/yo G2P
vs declared historical eSpeak cs/en/hi/it routes, G1.1/G1/rev3/G0
release list, deterministic-build contract — all kept; no
defensive clutter added (edits are scoping sentences only).

### 9. Gallery section — UX VERIFIED-UNCHANGED; counts PARAMETERIZED + FIXED wording

Grouped UX description verified truthful and unchanged in
substance: same-text/different-voices, same-voice/
different-sentences, phonetic contrasts, prosody/pauses/
completion, text + sent IPA per card, human reference vs voice
prompt vs generated distinguished, Research/Advanced mode
(preview2 manifest rows carry `target_text`, `expected_ipa`,
`reference`/`prompt`/`generated` fields). Counts now render from
the sidecar as “targets 12 languages; 9 are present … Swahili,
Xhosa and Yoruba are being added” (§8) and “9 of 12 targeted
languages present” (Ref 5) — previously “9 languages now” with no
targeted total. Builder derives present/pending names from codes
when sidecar names are empty and switches to an all-present
sentence when pending clears, so the final refresh needs no
prose edit (tested: pending branch renders preview2 counts;
`_join_names` checked for 9/3/1-code cases).

Final-manifest watch: `~/Downloads/UPB_listening_20261227/manifest.json`
did **not** exist at recheck start, at HTML build, or at final
stamp (checked three times). Preview2 manifest re-verified
instead: 78 rows, ar/cs/de/en/es/fr/hi/it/pt present, sw/xh/yo
absent — matching the sidecar. SW/XH/YO therefore remain
“being added / not yet present” in this build; no final counts
invented. Refresh instructions below.

### 10. 27 Dec 2026 snapshot discipline — VERIFIED (scoped items kept, nothing unsupported added)

Footer/date retained (“overview updated 27 December 2026”).
Each 25–27 Dec item the morning build legitimately includes was
re-verified and kept scoped: Georgian labial CONFIRMED / velar
INCONCLUSIVE-power 39 tokens/3 clusters (KABIG,
`reviews/20261226_night/NIGHT_NOTES.md`, PLAN §13.36); Tamil
0.880→0.991 research-only with builder-proved zero-Arabic replay
inheritance, retention owed (PLAN §13.37 S74-01,
`reviews/20261227_evening/CURRICULUM_UPDATE.md`); selective
freezing conditional (ES noninferior both seeds, DE superiority
1/2 seeds, encoder-only insufficient both seeds; step-size
screen now named as owed); EOS representation dependence +
GENmimi conditional (item 5). Nothing else from 25–27 Dec
internals was imported (no Amharic route, expressive-fidelity,
owner-listening impressions, allocator/budget specifics);
internal-ID grep clean. Removed as unsupported: the universal
French dose claim, categorical completion tracking, trim-as-next
and “improving” stopping progress (items 3/5/7).

## Final stats-refresh instructions (when the final pack lands)

Numbers that must be refreshed — all in `gallery_stats.json`
only, no builder/prose edit:

1. `languages_present` — codes under the final manifest’s
   `language` field (expect all 12 incl. sw/xh/yo if complete).
2. `languages_pending` — codes still absent (set `[]` if none).
3. `languages_present_names` / `languages_pending_names` —
   update, or leave empty to derive from codes (builder derives).
4. Record fields only: `gallery_pack_label`, `card_count_preview2`
   → final count, `snapshot_date` if the snapshot date moves.
   Card totals are deliberately never rendered as PDF claims.

Rebuild + re-verify:

```
python3 reviews/20261227_overview_final/build_overview_final.py html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --disable-gpu --no-sandbox --print-to-pdf-no-header \
  --print-to-pdf=.../UPB_project_overview_final_raw.pdf .../UPB_project_overview_final.html
python3 reviews/20261227_overview_final/build_overview_final.py stamp
pdfinfo ~/Downloads/UPB_project_overview_20261227_final.pdf   # still 8 pages
shasum -a 256 ~/Downloads/UPB_project_overview_v3rev_final.pdf \
  ~/Downloads/UPB_project_overview_20261227.pdf                # unchanged
```

Then re-inspect `pages/p01.png`…`p08.png` (gallery sentences on
pp. 1/8 move with the counts).

## NOT verified

- Worker receipts not re-opened (Mac-only window): numbers verified
  against repo receipts/documents only (PLAN §13.36–13.39,
  FINDINGS.md, STATE.md, SUPERVISED_TRACK §§62–63/69, D3_REPORT,
  H1 receipt, NIGHT_NOTES, CURRICULUM_UPDATE,
  EOS_DOMAINSHIFT_NOTES, EOS_PREP). TF v3 arm percentages taken
  from FINDINGS.md transcription (TF_V3_ANALYSIS.md not present
  in the local checkout tree at recheck).
- Final gallery pack (build in parallel elsewhere): manifest
  absent throughout this run; §8/Ref 5 counts are preview2-truthful
  with pending wording — refresh per above before any
  “12 present” claim. Gallery audio itself not listened to.
- Segment-final steering directionality stated qualitatively
  (no magnitude printed): sourced from SUPERVISED_TRACK §69
  context (“SUPPORTED-directional on the representation leg”);
  no number invented where the local receipt gives none.
- Print colour fidelity on paper not checked (screen render only).
- Independent/coordinator review of this recheck: pending
  (uncommitted by design; coordinator commits after verification).

## Coordinator correction (2026-12-27 evening, LAN dump audit)

The "39 tokens in 3 sentence clusters" wording (inherited from the
morning build) is wrong against the primary per-token dump
(`staging-ka1/readout_big_fs0_pertoken.jsonl`): 39 aligned velar-EJ
tokens across **31 distinct sentence_id/item_id clusters**. Corrected
in builder §3 text and Table 1 to "39 aligned tokens across
31 sentences". Rebuilt PDF: 8 pages, sha256
`0f2f4c529a772609d971…` (full hash: `shasum -a 256` on the Downloads
file). Morning PDF (bb8b8d4a…) and approved original (2a767f3f…)
remain untouched. The same "3 clusters" error exists in the morning
build on Downloads — superseded by this final build; KAVEL-V1 sizing
uses rho=0.065 / 31 clusters from the dump audit.
