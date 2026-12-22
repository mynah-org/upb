# Editorial change summary — revised UPB project overview (2026-12-22)

Deliverable: `UPB_project_overview_v3rev.pdf` (8 pages, A4), copied to
`~/Downloads/UPB_project_overview_v3rev.pdf` (SHA-256 `c77c9392…`).
Final polished build (below): `~/Downloads/UPB_project_overview_v3rev_final.pdf`
(SHA-256 `2a767f3f…`), previous Downloads version preserved.
Source: `build_overview_v3rev.py` + generated HTML in this directory
(Chrome print + PyMuPDF stamp, same pipeline as the 20-page v3).
The 20-page v3 (`reviews/20261221_overview_v3/UPB_project_overview_v3.pdf`)
is preserved unchanged as the detailed research/evidence report.
Editorial task only: no training, no GPU work, no code changes, no
release/upload, no historical record edited.

## What changed editorially

- **20 pages → 8 pages.** Nine short sections plus references, led by
  the research question; the v2 cover (title, stat strip, IPA strip,
  contents + how-to-read-evidence) restored as page 1 — including the
  contents table, which now fits on page 1 instead of splitting.
- **Governance language removed from the narrative:** no queue
  identifiers, agent/review procedures, owner-approval instructions,
  worker/deployment details, or GPU-budget ceilings. The v3 cover's
  budget cell is replaced by the Arabic /q/ result. Marginal training
  costs are stated as measured steps/rows/doses, which is the
  scientifically relevant unit.
- **Uppercase verdict labels removed** (zero occurrences of PASS /
  FAIL / HALTED / FALSIFIED / REJECTED in the extracted text).
  Limitations are stated as precise prose, e.g. Arabic acquisition
  measured alongside stopping as the obstacle to promotion.
- **Internal identifiers humanised:** DAG arms (D3a/D3b/B3b), section
  codes (§62) and seed names in figure titles/captions replaced by
  recipe descriptions (“natural dose”, “PT-context replay”,
  “seed replicate”). Experiment names in the narrative are descriptive
  (French dose experiment, paired differential), not campaign codes.
- **Lineage kept distinct:** historical Mixed23/G0 line vs UPB-native
  G1 lineage (Section 2), and public releases vs experimental
  candidates throughout — including a capability snapshot table in
  ordinary language (Section 5) replacing the gate-code matrix.
- **Provenance proportionate:** one concise section (foundations,
  per-language dataset receipts, the unrecovered Common Voice / MLS
  archive revisions as a factual note, component licences — MIT code,
  CC BY weights, MIT G2P tables for sw/xh/yo with declared historical
  eSpeak routes for cs/en/hi/it — and two-build reproducibility).
  No warning-box framing, no claim that missing revisions were recovered.
- **Listening gallery:** a short “how to navigate” paragraph; it
  states explicitly that no formal human listening evaluation has been
  completed and claims no naturalness/speaker-similarity score.

## New evidence folded in (since the v3 report was frozen)

- **EOS paired differential (TF v3, 2026-12-22):** content-end slice
  vs mid-utterance control, both + silence — pv firing ~50% vs ~1%,
  delta-logit ≈ +10 at k=3; branch A1 (completion-contingent
  response). Section 7 now presents the stopping investigation as a
  discovery arc ending in a data-side next intervention (speech-bounds
  trimming), with the auxiliary-head alternative explicitly held.
- **`_eos_loss` label audit:** no missing positive stopping frames
  (collate terminal EOS slot) — reported in one sentence, not a box.
- **Composition steering readout (Track C A3):** executed in full,
  small/inconclusive held-out effect (median +0.21 vs 0.86 floor) —
  Section 6 distinguishes decodability (strong), causal localisation
  (narrow), and steering composition (not yet demonstrated).

## Reading defects found in v3 and fixed here

- Contents table split across pages 1–2 with a near-empty page 1
  (v3) → kept together on page 1.
- Table/figure captions orphaned from their objects → captions bound
  inside figure blocks; capability table kept with its caption.
- Figure-internal caption truncated at the edge (new chain diagram)
  → shortened until it fits the viewBox.
- Literal `&mdash` (missing semicolon) printed in body text → fixed.
- Running header/footer printed literal `\u2014`/`\u00b7` escapes in
  the first build → real characters; machine-scanned clean.
- **IPA typography:** pharyngeal pair was typeset with the wrong
  entity (`&#x647;` = Arabic ه U+0647). Corrected to ħ (`&#x127;`)
  and verified by codepoint extraction (ħ ×1, ه ×0) and a 260-dpi
  crop. Pharyngealisation modifier ˤ (U+02E4, ×5) and velarisation
  ˠ (U+02E0, ×1, cited only to distinguish) verified present and
  distinct.

## Headline numbers — verification map

| Claim in revised overview | Source |
|---|---|
| 7 anchor languages, 11,412 rows ≈22 h; ≈317M params, 0.86M encoder | G1 pool receipt / MODEL_REGISTRY (v2/v3 cover values) |
| DE→ES→PT chain, two of three seeds fully qualified; third misses ES by 0.0005 | SUPERVISED_TRACK §54–§56 (TRIM25P sat s23/s47; s11 +0.0005) |
| 25% replay (647 rows) no measurable retention cost (DE CI-upper +0.0081) | FINDINGS (STEP3TRIM25P §56) |
| French 500 steps PER 0.104 vs floor 0.178; 2k 0.109; 4k 0.144 | Gate-0 French dose (v3 Fig. 3 values) |
| Arabic step-4: /ʕ/ 0.969 FA 0.000; /q/ 0.074 vs zero-shot 0.056 @500 | SUPERVISED_TRACK §60 |
| /q/ enlarged panel parent 0.042 → 0.446 (Δ+0.404, lo +0.338), 0.502 variant; dose +0.103 [+0.023,+0.190] | D3_REPORT (reviews/20261220_s61prep) |
| EOS: PV late 0.42–0.47 all doses; PT premature 0.24–0.32 from step 1000 | SUPERVISED_TRACK §62 |
| TF v3 differential: pv 51%/48% vs 1%, Δlogit k3 ≈ +9.6/+9.8 | reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md |
| Replay trail p90 1.0 s vs donor 0.15 s | H1 audit (reviews/20261222_tfsmoke/, §64) |
| Probe AUC CI-lowers ≥0.968; PT marking 0.772 after chain | ptnasal REPORT / SUPERVISED_TRACK §61 |
| Causal patch L12 +1.15 pooled, gap +3.43, distant +0.04, wrong-mod −0.36 | GATE0B_RECEIPT (reviews/20261221_gate0a) |
| Steering readout median +0.21 vs floor 0.86, C9 exact 0 | reviews/20261222_a3impl/A3_READOUT_RECEIPT.md |
| Public export reproduces evaluator 12/12 | G1.1 release check (v3 receipt) |

## QA performed

- Chrome print (escalated, outside sandbox as in v3) + PyMuPDF stamp;
  8 pages A4; every page rendered at 130 dpi and visually inspected;
  IPA line re-rendered at 260 dpi after the ħ fix.
- Extracted-text scan: no PASS/FAIL/HALTED/FALSIFIED/REJECTED, no
  GPU-h/budget figures, no §62/D3a/D3b/B3b/seed identifiers in figures,
  no literal entities or escapes; ħ/ˤ/ˠ codepoints verified.
- Final PDF SHA-256 `c77c93924bda12e9687eb832287ea6ef2dbe41c16e10b24dc12a6761582afcce`
  (repo copy ≡ Downloads copy). HTML `7e225e9e…`, generator `6bf25ff9…`.
- Final polish build: PDF SHA-256
  `2a767f3f42f417f51c2e590761f6ea8d1206a5976cb1410255d4928a695b2d26`,
  HTML `cfb2e9bc…`, generator `64fea06a…`. Previous PDF preserved as
  `UPB_project_overview_v3rev_prev.pdf` in this directory and as
  `~/Downloads/UPB_project_overview_v3rev.pdf`.
- Post-delivery owner correction (2026-12-22): every reference to the
  internal 20-page detailed report removed from the PDF (cover
  paragraph, Section 9 reproducibility paragraph, References item
  dropped and list renumbered). The internal report itself is
  unchanged in the repo but is no longer cited by the overview.
  Extracted-text scan after rebuild: “20-page” ×0, “detailed
  report” ×0, “Project Overview v3” ×0 (the single remaining
  “companion” is the listening gallery).

## Final surgical polish (owner-requested, same day)

Structure, narrative and numbers unchanged; targeted fixes only:

- Cover IPA example corrected to /ɑ/ → /ɑ̃/ (was /a/ → /ɑ̃/).
- Genealogy diagram redrawn branched: public line ends at the G1.1
  anchor release; DE/ES/PT and Arabic continuations hang below the
  anchor as an explicitly labelled experimental branch (previously
  drawn in sequence toward “Public release”, implying descent).
- “Closes most of that gap” replaced by the measured statement
  (0.042 → 0.446 on the enlarged panel, Figure 4).
- EOS limitation mentions de-duplicated (cover, capability rows,
  Section 8 limits) while keeping the Section 7 mechanistic
  investigation intact and framed as progress toward resolving the
  release blocker (data-side intervention next).
- Acronyms defined at first use: PV = multilingual parent-preservation
  panel (panel_test8), EOS = end-of-speech, IPA spelled out,
  Multilingual LibriSpeech spelled out.
- “Two honesty notes” → “Two provenance notes are worth recording”,
  disclosures retained verbatim in substance.
- Explicit Kyutai Pocket TTS attribution added (Section 9 +
  References item 1): `kyutai/pocket-tts`
  `languages/english_2026-09_24l` revision `db04f0e`, CC BY 4.0;
  sample voices `kyutai/tts-voices` CC0 (per release LICENSE /
  MODEL_CARD / DATA_LICENCES records).
- Gallery description corrected against its receipt: human
  references on 63/100 cards where licence/QC allow; Portuguese
  references (licence unrecorded) and 6 gate-held references marked
  missing rather than redistributed.
- Browser print headers removed properly: stamp now redacts the
  header/footer zones (text objects deleted, not covered) before
  stamping. Extracted-text scan: no `file://`, no local paths, no
  timestamps, no duplicate “1/8” numbering; metadata clean.
- All 8 pages re-rendered and visually inspected (IPA strip,
  branched genealogy, PV/EOS definitions, gallery counts, Kyutai
  references, pagination).

## NOT verified / limits of this revision

- Browser-engine variance: verified under Chrome headless only
  (same limitation as v3; no Safari/Firefox print check).
- Human listening: by design not claimed and not performed.
- The 54-item dose panel (Fig. 5) is secondary evidence; the enlarged
  panel (Fig. 4) carries the Arabic headline, as captioned.
