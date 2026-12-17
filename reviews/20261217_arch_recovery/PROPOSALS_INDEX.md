# UPB architectural separation proposals — index (recovered 2026-12-17)

One line per proposal. Full catalogue with verbatim quotes: `REPORT.md` in this folder.
Source shorthand: `NIMR` = `~/upb-independent-reviews/NEON_INDEPENDENT_ML_RESEARCH.md`;
`BP` = `~/upb-independent-reviews/neon-experiments/NEON_RESEARCH_BLUEPRINT.md`;
`NCX` = `~/upb-independent-reviews/NEON_CROSS_analysis_v2.md`;
`FSR` = `~/upb-independent-reviews/FABLE_SCIENTIFIC_REVIEW.md`;
`FNX` = `~/upb-independent-reviews/FABLE_NEON_CROSS_REVIEW.md`;
`DRD` = `~/upb-independent-reviews/DEEPSEEK_RESEARCH_DISCOVERY.md`;
`II` = `docs/IDEA_INVENTORY.md` in this repo. Paths outside this repo are the
originals on the development machine (see REPORT §1); the repo references them at
`docs/history/EXECUTION_RECOVERY_20261130.md:14`.

| id | proposer | date | source path:lines | status |
|---|---|---|---|---|
| ARCH-01 | Neon | 2026-11-30 | NIMR:223-231 (H4) | Shelved by Fable critique + Neon self-demotion; gated form never implemented/tested |
| ARCH-02 | Neon | 2026-11-30 | BP:158-176 (Dir. 6) | Smoke only (cosines ≤.03); PCGrad never implemented on GPU |
| ARCH-03 | Neon (2026-12-11 assessment) | 2026-12-11 | II:208-209 | Never tested; labelled SPECULATIVE |
| ARCH-04 | Fable | 2026-11-30 | FSR:188-193,267-275 (H1/E5) | Tested in encoder-only form; frozen-backbone claim weakened by Fable self-correction |
| ARCH-05 | Campaign C / owner (NEXT) | by 2026-12-04 | II:102,201,160 | Never run |
| ARCH-06 | Campaign (tested scopes) | Dec 2026 | II:160; FINDINGS.md:411 | Tested for q: worse than joint |
| ARCH-07 | Neon | 2026-11-30 | BP:28,109,112,233 (Pkg 1B) | Ungated LoRA tested (P4/R1); localised/z-anchored form partial, drifted |
| ARCH-08 | DeepSeek | 2026-11-30 | DRD:316,591-607 (E7) | Naive/layer merges tested REJECTED (config) / inconclusive; TIES graft form not run to decision |
| ARCH-09 | Campaign/Neon assessment lineage | by 2026-12-11, run 2026-12-16 | II:171; FINDINGS.md:402-406 | Tested (BB-INTERP): falsified, no Pareto knee |
| ARCH-10 | Neon (+R6 form) | 2026-11-30 / 2026-12-12 | BP:109,112; docs/OBJECTIVE_R6.md:38,85 | Function-space anchor INCONCLUSIVE (underpowered) |
| ARCH-11 | Neon | 2026-11-30 | BP:186-191 (Dir. 7-A) | XLS-R rank-64 form never implemented (Dec 6 audit); SPARC form contradicted |
| ARCH-12 | Neon | 2026-11-30 | BP:192-199 (Dir. 7-B) | Corrected form not implemented [NRA-07] |
| ARCH-13 | Neon | 2026-11-30 | NIMR:210-221 (H3) | SPARC teacher contradicted (Nyquist/coverage); shelved |
| ARCH-14 | DeepSeek | 2026-11-30 | DRD:314; deepseek-experiments/PROPOSALS.md:66-84 (E-SUB) | Diagnostic only; partial (feature directions) |
| ARCH-15 | Neon | 2026-11-30 | BP:118-129 (Dir. 4) | Code only, never run (E_lang) |
| ARCH-16 | Fable | 2026-11-30 | FNX:166-181,245-248 | Relabelling/table route tested in pieces; as a complete design, not run |
| ARCH-17 | DeepSeek | 2026-11-30 | DRD:331,744-758 (§7.4) | Never implemented/tested in this form |
| ARCH-18 | Neon | 2026-11-30 | BP:90-97 (Dir. 2, Fx 3B) | Perceiver resampler never implemented; diagnostic supported |
| ARCH-19 | Neon + Fable + DeepSeek | 2026-11-30 | NIMR:233-237 (H5); II:93 | VI-B/A31 tested configs FAIL; prompt-dropout arms inconclusive |
| ARCH-20 | Neon | 2026-11-30 | BP:294-297 (§6.3) | OPEN; never run |
| ARCH-21 | Neon | 2026-11-30 | BP:203-219 (Dir. 8) | Never implemented |
| ARCH-22 | DeepSeek | 2026-11-30 | DRD:339,522-557 (E5) | Never implemented/tested |
| ARCH-23 | Neon/DeepSeek/Campaign | 2026-11-30–12-04 | II:95,199-200 | Multi-donor (U7/A10) tested config rejected; clean form blocked on 2nd donor |
| ARCH-24 | Campaign (replay widens Fable/Neon) | Nov–Dec 2026 | II:47,107-110; DIRECTION:178-183 | Tested: replay-only itself harms; balanced replay insufficient at dose |
| ARCH-25 | Campaign | Dec 2026 | II:57; reviews/20261217_night2/RECEIPT.md:23-29 | SEQ DE→ES tested 2026-12-17: Δ+0.0372 interference |
| ARCH-26 | Neon (LATER, not Nov 30) | 2026-12-12 | reviews/20261212_nc1/review/NEON_DEEP_A.md:185-188,238 | O-LoRA literature import; never run (validates editing) |
