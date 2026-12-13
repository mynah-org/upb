# UPB, STIT and mynah-s2s: responsibilities and interfaces (owner's decision, 2026-12-12)

> **Pins and installed revisions: `docs/PINS.md` is the canonical record (13 December 2026). Where a revision, pin or "installed" statement below differs from it, this file is historical.**

Three independent repositories. One implementation per function; a second copy is a defect. A fresh agent starting in
any of them finds the other two here. The same table is in STIT (`docs/related-projects.md`) and in mynah-s2s
(`docs/related-projects.md`).

| repository | owns | canonical entry points |
|---|---|---|
| **UPB** — https://github.com/mynah-org/upb | phonetic representation learning; training and acquisition; the phonetic encoder's architecture; research checkpoints; model consolidation and releases | `AGENTS.md`, `STATE.md`, `FINDINGS.md`, `docs/INDEX.md`, `docs/RELEASE_POLICY.md` |
| **STIT** — https://github.com/mynah-org/mynah-stit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | its `AGENTS.md`, `docs/capabilities.md`, `stit capabilities` |
| **mynah-s2s** — https://github.com/mynah-org/mynah-s2s | runtime integration; streaming inference; serving and performance; duplex speech-to-speech | its `README.md`, `docs/architecture.md`, `docs/running.md` |

## STIT is a general toolkit; UPB runs two tracks on it (owner's direction, 2026-12-12)
STIT is model-agnostic speech analysis for real datasets AND generated audio: provenance, integrity, quality and
redundancy; phonetic and articulatory coverage; speaker, context, acoustic and prosodic diversity; silence,
segmentation, alignment and completion; objective-driven selection under an audio-hour budget (acquisition sets,
replay sets, matched random baselines); calibrated measurements and regression testing. External recognisers,
aligners and DSP tools stay behind its versioned runner interfaces with their calibration limits. It grows
incrementally from concrete experimental needs — no new framework.
UPB consumes it for Track S (supervised continual learning: `docs/SUPERVISED_TRACK.md`) and Track C
(compositionality: `docs/NEXT_CYCLE.md`) and for the promotion gates of a generation. Every evaluation limitation
UPB finds is a candidate STIT improvement; every validated STIT improvement reaches UPB and mynah-s2s at a pinned
commit. STIT `main` holds `stit.identity` (absolute identity with deletion accounting; the UPB identity tools'
successor) and `stit.select` (budgeted coverage selection with profiles) since 2026-12-12; both were corrected after
independent reviews on 2026-12-13. **The commit UPB uses today is named in `STATE.md`** (one place; a document
that quotes another commit describes the run it reports).

## Interfaces (explicit and versioned; no implicit cross-repository execution)
| from → to | interface | version today |
|---|---|---|
| STIT → UPB | STIT is installed as a package at a recorded commit (`standalone/install_stit.sh`; never imported from a sibling checkout); every job records the commit | new work: `main` @ `986d853`; historical R9 / R10 readouts: `ff68d3d` (kept, pinned, never updated in place) |
| UPB → STIT | a measurement that is not specific to one UPB experiment moves to STIT as a capability with fixtures, a calibration record and a regression case; UPB then calls STIT | candidates listed below |
| UPB → mynah-s2s | ONLY a published release (`docs/RELEASE_POLICY.md`): inference export + model card + reproducible inference example + the IPA input contract. The runtime never reads UPB's training tree | G0 (`pocket-tts-upb` `v0.1.0`): its minimal script uses the runtime's phoneme serving code with the Mixed23 backbone. G1 (UPB-native): no release; a loader for a backbone trained with the UPB encoder is not built in the runtime |
| mynah-s2s → UPB | nothing at run time. The phonetic feature schema (`upbn/schema_v3.py`) is the reference the runtime's G2P tables are checked against | schema v3 |

## When UPB exposes an evaluator limitation
Ask: is the fix reusable for another model or language? If yes it belongs in STIT. State of 2026-12-12:
| UPB-side tool or finding | reusable? | action |
|---|---|---|
| identity rule on recogniser posteriors, speaker-disjoint calibration (`experiments/r9/next/identity_calib.py`) | yes | **IN STIT** since `04d042e` (`stit.identity`: one against the rest, deletion accounting, negative controls, joint reading); UPB's script stays for the readouts made with it until the STIT pin is raised and the readouts are re-run |
| joint reading "marked AND identity" with twin false alarms (`joint_table.py`) | yes | **IN STIT** (`stit.identity.joint`) |
| spectral audit at token positions (`acoustic_audit.py`); every rule failed calibration | partly | STIT calibration case "acoustic place / sibilance rules rejected on Kabyle" (a recorded negative) |
| the q\|k pair probe marks tokens the calibrated rule does not judge q | yes | STIT regression case for the q\|k cell |
| completion rule that fails its controls on Kabyle | yes | the completion control set as a STIT capability (`docs/NEXT_CYCLE.md`, stage 4) |
| ħ\|h: too few plain h tokens to calibrate | data | a larger real-speech h set before any ħ statement |
The capability matrix: `docs/STIT_CAPABILITY_MATRIX.md`.

## Historical pins (never rewritten)
The evaluator bytes (`e1108354…`), the Kabyle probe scorer (`c9eca6c9…`), trainer revisions 3 / 4 / 5 (source lists
`3195989e…`, `b007b630…`, `473ee7de…`), STIT `ff68d3d` for the R9 / R10 readouts. Details: `docs/boundaries.md`,
`docs/reproducibility.md`, `docs/STANDALONE.md`.

## Cross-repository development workflow
A change that touches more than one project is made as separate, independently reviewed commits, in this order:
1. **Measurement first.** A reusable evaluator, calibration or integrity check is added to STIT with fixtures, a
   calibration record and a case; STIT's own tests pass without the other two repositories.
2. **Research second.** UPB raises its recorded STIT commit, re-runs the affected readouts and appends the new
   verdicts beside the old ones (a metric change is a new version; old verdicts stand).
3. **Release third.** UPB publishes a versioned release (inference export, model card, inference example, input
   contract). Research checkpoints never cross the boundary.
4. **Runtime last.** mynah-s2s adds or updates a loader against the published release tag only.
Rules: no import from a sibling checkout; no copied implementation (a second copy is a defect: move it and pin
it); every cross-project reference is a commit or a tag, never "latest"; each repository's tests and documents
must make sense to an agent that has only that repository.
