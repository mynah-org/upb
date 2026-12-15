# Neon continuity strategy reconciliation — 2026-12-15

## Review record

- Reviewer: Neon High, model `gemini-4-neon-high`, effort `high`, read-only `--mode plan`.
- Prompt SHA-256: `acb9054df32b74c4195928b0895f76ba001fb0d927c3be50d57c7c0c3764dc26`.
- Answer SHA-256: `84bbefc6af8a429d299c83a6031d5402ba193c3c7faa677f7e0c15ee1a61f06b`.
- Bundle SHA-256: `a9c65372d93d7fab4c5451487b3a380e6bfea3846ea3487d0b4a9339dc720b4a`.
- Marker and file count: confirmed; 3 files were inlined.
- Verdict: `Block R0` scientifically ready for preregistration with three minor pre-lock items; conditional `T1` held pending R0. This is not owner authorization.

## Reconciliation of material findings

| Neon finding | Disposition | Evidence / action |
|---|---|---|
| Legacy UPB-7 and current G1 must remain separate; French was already in legacy UPB-7 | Confirmed | Consistent with `docs/history/memory/04_MODELS_TRAINERS_REPRESENTATIONS.md` and the continuity report |
| FX3/FX3b readout numbers require `PROVISIONAL` / `REQUIRES RE-EVALUATION` wording because of historical freshness and missing parent-retention closure | Accepted | Amend the continuity report wording before the next commit; no new training follows from the curve alone |
| Pin exact parent SHA and EMA/raw basis; remove out-of-bundle A0/A1 dependence | Accepted | Add a short correction to the continuity report; A0/A1 are already documented in current STATE but must not be a gate for R0 |
| B11 is an earlier LoRA diagnostic, not a G1 continuation parent | Confirmed and accepted | Continuity report already says diagnostic-only; future R0 will keep it in a separate appendix |
| Held-out q→k is extrapolation to an untrained value, not a negative result for trained-feature composition | Accepted | Correct the report’s over-broad phrase |
| Continuation is the cheapest immediate strategy, selection is a targeted hypothesis, new anchor is deferred | Confirmed | Agrees with current UPB mission and existing Track S/C evidence |
| R0 needs exact codec-gate thresholds and frozen length/prompt-tail/target-tail strata | Accepted blocker | No queue or training until those three preregistration fields are explicit |
| T1 host/tail-balanced continuation must wait for R0 | Confirmed | No new training is started in this turn |

## Decision

Neon’s substantive recommendation is adopted as the next proposal direction: complete a zero-training
R0 on existing artefacts, then conditionally consider one matched short continuation. This does not
replace the owner’s existing GOs or authorize new training. The current workers remain untouched.
