# UPB Project Overview v3 — build receipt (2026-12-21)

Internal research report, 20 pages A4. Previous version: `~/Downloads/UPB_project_overview_v2.pdf`
(7 pp., untouched; renders in `pages_v2/`). No v2 generator script exists in the workspace (searched
`scripts/`, `reviews/`, `artifacts/`; the Dec-13 report generator `reviews/20261213_report/build_report.py`
establishes the HTML→browser-print lineage) — v3 recreates the v2 visual style (navy/teal, Arial/Helvetica,
stat strip, IPA strip, running header/footer) with a new generator in this directory.

## Generator and build

- Generator: `reviews/20261221_overview_v3/build_overview_v3.py` (modes `html` | `stamp`).
- Intermediate HTML: `UPB_project_overview_v3.html` (inline SVG figures, no external assets).
- Raw print: `UPB_project_overview_v3_raw.pdf` via Google Chrome headless
  (`--no-pdf-header-footer --print-to-pdf`), run escalated outside the sandbox (Chrome cannot run sandboxed
  on this Mac). matplotlib is unusable in every local interpreter (NumPy 2.x ABI break in pyenv 3.10;
  absent in 3.11/3.12), so all charts are hand-built inline SVG in the generator — no installs made.
- Final: `UPB_project_overview_v3.pdf` (PyMuPDF stamp: header/footer/page numbers, margin-band whitening
  as belt-and-braces against Chrome's own bands, metadata title/author set). Page images: `pages_v3/pNN.png`.
- **Final PDF location:** `reviews/20261221_overview_v3/UPB_project_overview_v3.pdf`.
  Copy to `~/Downloads/UPB_project_overview_v3.pdf` was attempted and **blocked by the sandbox**
  (`Operation not permitted`); the coordinator must copy it. v2 was not overwritten.

## Figures (source per figure)

| Figure | Type | Plotted values / source receipt |
|---|---|---|
| Fig. 1 Inference path | Conceptual diagram (labelled) | Architecture as in v2; no measured data |
| Fig. 2 Genealogy | Verified parentage diagram | `docs/MODEL_REGISTRY.md`; `docs/SUPERVISED_TRACK.md` §§34, 49–62 |
| Fig. 3 French dose bars | Measured | FX3 seed-11 100-item panel: 500/2k/4k = .104/.109/.144, floor .178 (`STATE.md`) |
| Fig. 4 Arabic /q/ dose curves | Measured | 54-panel judged recall, D3a/D3b 500–3000 (`reviews/20261220_s61prep/D3_REPORT.md`) |
| Fig. 5 §62 enlarged panel | Measured | 213 marked/81 spk: parent .042, B3b .343, D3a .446, D3b .502, R1 .343 (same receipt) |
| Fig. 6 EOS diagnose rates | Measured | D3a lineage PV late / PT premature 0–3000 steps (same receipt) |
| Fig. 7 Budget bar | Measured | 196.0/380 guard total (`STATE.md` §61/§62); decomposition (`reviews/20261220_budget/RECONCILIATION.md`) |

Capability matrix is a table (§9), compiled from `docs/MODEL_CAPABILITY.md` §§2, 4.1. Panels/seeds/estimands
are labelled on every chart; the seed-11 .593 (54-panel) is never plotted on the §62 (213-panel) axis.

## Claim → receipt mapping (task-supplied numbers, verified before printing)

Full map is printed in the PDF ("Sources and receipt map"). Headlines:

- Budget 196/380 — `STATE.md` §61/§62 outcome ("196.0/380 (guard)"); decomposition 184.43 in RECONCILIATION.
- STEP3TRIM25P 2/3 seeds pass all gates, s11 misses ES absolute by 0.0005 — `reviews/20261218_trim25pread/REPORT.md`
  + `docs/SUPERVISED_TRACK.md` §56 (s23 all PASS; s11 pooled 0.0955 vs 0.095; S47 all PASS, margin 0.0003). ✓ verbatim.
- STEP3TRIM17P not robust; PROP17P positive step-2 two seeds — `STATE.md` day-2 session. ✓
- DE ç|x retention confirmed — EXP+paired form (`FINDINGS.md`; codec FA 4/210, paired ΔFA −0.0048). ✓
- Joint caps gate — **narrowed to the verified referent**: pooled multi-gen-seed caps gate (gen seeds 11+29)
  passed on both TRIM25P checkpoints (s11 3 at bound, s23 2; trim25pread REPORT). The stricter 3-seed joint
  gate (11/29/47, ≤5/180) FAILED on step-4 AR (7/180) and is reported as failing (§7). The task shorthand
  ("both evaluated checkpoints") is not printed without this referent.
- EOS Repair diagnostic-only fail-closed — `FINDINGS.md` + `experiments/prosody/eos_repair.py` (APPROVE-FOR-
  EXPERIMENTAL-USE; validate-FAIL precedents, no export). ✓
- Exposure Contract implemented/reviewed/deployed — `STATE.md` day-2 (FIX-FIRST→fix→APPROVE, symmetric
  a30a5962, pinned-hash mode). ✓
- Arabic §62: 213/81, D3a .446 ΔCI-lo +.338, D3b .502/+.386, extension-only confirms; dose +.103 CI975 excl. 0;
  context +.056 incl. 0 → inconclusive — `D3_REPORT.md`. ✓ verbatim. Seed11@3000 q .593 (54-panel; §62 cell
  NOT generated) — `STATE.md` + `d3s11_corrected2.json` (AR pooled .2645 in JSON). ✓ with estimand label.
- Promotion HALTED; EOS PV late .42–.47 inherited, PT premature .24–.32 from step 1000; head-swap zero effect
  → backbone-trajectory locus — `D3_REPORT.md`; `reviews/20261221_eosmech/EOS_MECH_RECEIPT.md` (cos .9999984). ✓
- Track C: prefill once; 2-token insertions 28/35; anchored-span Neon #18/#19; FT3 off-manifold collapse,
  claims PROVISIONAL — `FINDINGS.md` §61 Track C geometry; `reviews/20261220_trackc/`. ✓
- Chain W2→DE→ES→PT demonstrated — `docs/SUPERVISED_TRACK.md` §§34, 49–62. ✓

## Visual QA (every page rendered and inspected)

Round 1 defects found and fixed: Chrome header/footer bands on all pages (suppressed via
`--no-pdf-header-footer` + margin-band whitening in stamp); Fig. 2 genealogy overlap hiding the G0 box
(coordinates rebuilt); Fig. 1 label clipped at canvas edge (shortened); cover contents-table orphan
(kept together → p2; IPA strip added to p1); §6 two-column block pushing a 1/3-page void (converted to
flow layout); long tables splitting without headers (`<thead>` added to 10 tables — repeats verified);
Fig. 4/Fig. 6 series labels colliding with lines (offsets + white halo). Round 2: all pages re-inspected;
IPA glyphs (ʕ ħ ˤ ŋ ʃ ʒ θ ð ɐ̃ ɛ̃ ɔ̃ ç ː) render in body, tables, and SVG with no tofu; text probes confirm
no Chrome date/URL/page-fraction strings remain. Known cosmetic remainders: §2 source line heads p4;
§6 figure breaks to p7 leaving ~1/4-page void on p6; p20 half-empty (end of document). 20 pages total
(spec 12–20 ✓).

## NOT verified

- Listening/naturalness/speaker-similarity: no such measurements exist; §9/§18 say so (not invented here).
- Seed-11@3000 enlarged-panel (§62) number: cell not generated (recorded limit in PDF); .593 is 54-panel only.
- Caps8 (8-gen-seed) rates on D3 arms: marked NOT verified in D3_REPORT; not claimed in PDF.
- FA cluster CI-up on §62: preregistration fallback (CP bound) per D3_REPORT; PDF quotes FA ≤.038 only.
- PDF links are live URLs in HTML; link targets were not fetched in this build (no network verification).
- Independent scientific review of this overview itself: not performed (this receipt is a build record,
  not a REVIEW_POLICY review); numbers trace to already-reviewed receipts listed above.
