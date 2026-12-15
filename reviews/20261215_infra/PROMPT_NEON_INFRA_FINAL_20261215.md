# Neon High — final formulations check (2026-12-15, targeted, not a code review)

You already critiqued the gap analysis and formulations for eight UPB
scientific-infrastructure tools (your Q1-Q8). The tools were then built and
patched per your reconciliation. This is a SHORT final check: do the FINAL
formulations (as documented in the inlined docs/RESEARCH_TOOLS.md sections
13-20 and the inlined capability_atlas.py docstring) contain any SUBSTANTIAL
scientific problem that would make results misleading if quoted? Answer per
tool: OK / PROBLEM (state it concretely and what it invalidates). Do not do a
generic code review, do not re-litigate settled points without new evidence,
and do not approve anything: classify residual gaps as BLOCKING,
ACCEPTED-WITH-LABEL (the docs label them honestly), or NEW-PROBLEM.

Final formulations to check (summary; details inlined):
1. Atlas: grades MEASURED / INCONCLUSIVE_SAMPLE / UNSUPPORTED_INSTRUMENT /
   NO_EVIDENCE; Wilson CIs + Manski bounds; calibrated-absent -> SAMPLE (not
   UNSUPPORTED); joint marked_and_identity only; twin_preserved optional gate;
   speaker clustering documented as understating CIs (no cluster bootstrap).
2. Transfer: --parent-checkpoint makes MEASURED forward require a parent row;
   WITHOUT a designated parent, forward rows keep MEASURED grade from the
   atlas but are labelled descriptive-only in docs. Axes never pooled.
   Donor floor via --donor-floor (default unset). Anchor = matched-trait
   Pareto per axis, no scalar.
3. Cost: first_candidate (screening, acquisition PASS + no FAIL) vs
   first_promotion_pass (all PASS, zero INCONCLUSIVE); donor_passes from
   caller-supplied exposure_rows/unique_donor_rows; queue durations are
   wall-clock (labelled).
4. Exposure: EXPECTED and epoch_bounds_from_checkpoint_state only; REALISED
   only from validated counter dumps (none exist yet; trainer counters are
   specified, not built). RNG replay rejected by both sides.
5. Challenge: real-row modes + prompt_pairs implemented; synthetic_ipa
   Experimental and partitioned; scoreability requires a calibrated evaluator.
6. EOS stress: premature_stop (non-cap + deletions) vs budget_truncation_suspect
   (cap + deletions); both abstain without an edits decomposition, which no
   in-repo scorer emits today; silent/spoken tail always abstain (STIT owns).
7. Artifact index: standard/intervened classification mirrors the readout
   guard; records provenance as declared, validates nothing.
8. Activation: Diagnostic-only; contrast-delta Procrustes preferred over global
   CKA; causal localisation deferred to a preregistered GPU diagnostic.

Specific questions: (a) Is transfer-without-parent still MEASURED-labelled in
any output field a reader could quote as transfer? (b) Does the candidate
milestone's "no FAIL + acquisition PASS" definition risk being quoted as a
pass despite the screening tag? (c) Anything in the atlas grade semantics
that lets symbolic coverage masquerade as competence? (d) The single most
important residual gap for cheap incremental acquisition after these eight?
Keep it short and structured; end with a per-tool verdict line each.
