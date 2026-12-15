# Neon High infra consultation — reconciliation (2026-12-15)

Prompt: `../20261215_research/PROMPT_NEON_INFRA_20261215.md`; raw answer:
`NEON_INFRA_RAW_20261215.txt` (marker + 6 files confirmed, verdict present).
Each material finding classified: CONFIRMED / CONFIRMED-WITH-PATCH /
ALREADY-KNOWN / REJECTED-WITH-EVIDENCE. Neon is scientific input, not
approval; implementation follows the patches below, verified by tests.

## Confirmed / patched in the delivered tools

- **Atlas grades regressed behind verdicts.py if read alone** (Q1/Q2):
  CONFIRMED-WITH-PATCH. `capability_atlas.py` now carries Manski
  missing-sample bounds beside every rate with read-counts, an
  `UNSUPPORTED_INSTRUMENT` grade for explicitly uncalibrated cells,
  `n_speakers`/`n_utterances` passthrough with optional `--min-speakers`
  gate, and optional `twin_preserved` with `--twin-preserved-min`.
  Joint `marked_and_identity` was already the only accepted hit definition
  (marking-only refused). Capability *verdicts* stay with `verdicts.py` /
  `retention_curves.py`; the atlas is the evidence join. Wilson CIs remain
  but are documented as iid-token intervals that understate clustered
  uncertainty; cluster bootstrap needs token-level rows (future, not faked).
- **Transfer needs parent subtraction, axes, donor floor; no scalar anchor**
  (Q3): CONFIRMED-WITH-PATCH. `transfer_matrix.py` now requires a
  `--parent-checkpoint` row for MEASURED forward (`delta_vs_parent`),
  carries `transfer_axis` (host_composition / cross_language /
  cross_speaker, never pooled), `DONOR_NOT_ACQUIRED` tagging under
  `--donor-floor`, and emits a matched-trait Pareto summary over the trait
  intersection (min/median Δ, worst backward, twin-damaged cells) instead
  of a scalar `anchor_score` (removed).
- **Cost profiler two milestones** (Q4): CONFIRMED-WITH-PATCH.
  `acquisition_cost.py` distinguishes `first_candidate_step` (screening:
  acquisition PASS + no FAIL; INCONCLUSIVE tagged
  `underpowered_screening_panel`, explicitly not a pass) from
  `first_promotion_pass_step` (all gates PASS, zero INCONCLUSIVE), reports
  the contiguous pass window, `donor_passes`, cumulative eval GPU-s, and
  titration grouping fields. No currency conversion.
- **Exposure bounds labelling + audit2 generalisation** (Q5): CONFIRMED.
  Offline bounds are now labelled `epoch_bounds_from_checkpoint_state`,
  never realised; RNG replay as a realised source REJECTED (both sides
  agree — the delivered auditor never claimed it). `exposure_audit2.py`'s
  hardcoded pharyngealisation spelling table is generalised
  modifier-driven from `upbn.phonetics_v2` tables (existing pharyngeal
  behaviour regression-tested byte-identical in outcomes).
- **Artifact index must mirror the intervened-run guard** (Q1 #7):
  CONFIRMED-WITH-PATCH. `artifact_index.py` classifies runs
  standard/intervened/quarantined using `intervene.py`'s marker names,
  records `recognition.complete` / `source_hashes.sha256` presence.
- **Activation: contrast-Δ alignment, not global CKA** (Q6):
  CONFIRMED-WITH-PATCH. `activation_analysis.py` demoted to Diagnostic-only
  and gains tokenwise Δ(host→host+mod) Procrustes/cosine/norm-ratio — the
  measurement that discriminates "modifier direction preserved downstream"
  from "rotated onto the base axis". Causal localisation (backbone
  layer × flow-timestep probes, cross-attention routing audit, backbone
  patching) remains a preregistered GPU diagnostic, designed below, NOT
  implemented or queued by this consultation.
- **EOS premature-stop fix** (Q7): CONFIRMED. Cap + tail deletions is
  budget truncation, not premature stop. `eos_temporal_stress.py` now
  separates `budget_truncation_suspect` (cap-based) from
  `premature_stop` (non-cap, decomposition-required, abstains on current
  readouts) and measures repetition as excess over the reference.
  Tool stays an Experimental UPB protocol layer; audio-side categories
  abstain to STIT (`speech_bounds`, `ctc_tail`, `eos_margin`).

## Verified against the pin (Neon could not see STIT sources)

- **STIT duplication (Q1/Q2)**: CONFIRMED-WITH-EVIDENCE, no duplication.
  At pin `8b9631f`, `stit.atlas` (`stit.atlas/0`) is a *pool label-exposure*
  atlas of a training manifest; `stit.inventory` audits label-vs-reference
  inventories; `stit.coverage_loss` audits cleaning losses. None is a
  per-checkpoint competence atlas, which is a UPB-layer join over verdicts,
  identity calibration, retention and coverage — exactly the boundary the
  gap analysis drew. UPB atlas does not reimplement pool counting (it
  consumes `phonetic_coverage`/`dataset_profile` outputs).

## Already known / outside this bundle

- **Split-loss epistemic flag** (Neon preamble): the BAL full chain
  (100→500→4000) completed PASS on dgx2 while the bundle was built
  (receipt addendum in `B1_D1_READOUT_20261215.md`); RESEARCH_TOOLS §9's
  "claim no numbers yet" predates it and is updated with the tools doc.
  The classifier constants remain uncalibrated — the BAL reading is
  reported as pattern-classified, magnitudes quoted from the JSONs.
- Probe P2 and `acquire3.py` sampler internals were not inlined; P2
  receipts live on the workers (`p2_probe_{dgx,dgx2}.json`). Sampler
  claims in the delivered exposure auditor were read in source directly
  by the implementer (`draw()` epoch shuffling, checkpoint sampler state).

## Designed backlog (Q8 + Q5b/Q6 GPU parts) — specifications, not built

1. **Voice-prompt invariance protocol** (Neon's top missing instrument):
   matched `{donor-language, parent-language, unseen-speaker}` prompt
   conditions per contrast row, reporting donor/parent prompt recall,
   prompt gap, twin FA/preserved. Panel-builder mode in
   `challenge_generator.py` pending confirmation of the gen-pipeline
   prompt-field convention in code (see its docstring); generation itself
   rides the existing queue/panel machinery under its own preregistration.
2. **Mimi codec-ceiling calibration**: one pass per panel of
   real → Mimi encode/decode → `identity_calib`, closing the
   "real recordings only (no codec condition)" limit. Worker-CPU job via
   the pinned evaluator path; needs its own reviewed entry pattern.
3. **Trainer realised exposure (`--log-exposure`)**: opt-in
   `row_draw_counts` {donor, replay} + cropped/skipped counts in
   `upbn/acquire3.py` (O(batch) overhead; any phonetic decomposition
   derivable offline given `manifest_sha256`). Substantive trainer change:
   preregistration + bit-parity torch test + independent review before
   deploy (AGENTS rule 7). Not implemented here.
4. **Backbone activation diagnostic** (P2 follow-up): layer × flow-timestep
   contrast probes + Δ-alignment (tool above), cross-attention routing
   audit, then backbone patching extending `intervene.py`'s
   marker/quarantine/null-parity pattern. Preregistered separately; the
   free dgx2 slot is its candidate home once preregistered.
5. **Prefix-rollout drift probe**: force k GT Mimi frames, release m,
   measure latent divergence + EOS shift vs horizon — tests the TF-vs-
   free-running retention hypothesis directly. GPU diagnostic, later.
6. **Titration (2D) + multi-hop drift**: grouping fields landed in the
   cost profiler; cumulative-vs-root deltas join when a ≥3-hop chain is
   measured (retention reports are parent-relative today).

## Final formulations check (2026-12-15 evening, `NEON_INFRA_FINAL_RAW_20261215.txt`)

Neon re-checked the final documented formulations (atlas source inlined;
tools 2–8 from their contracts). Five tools OK; three PROBLEM findings,
all fixed before commit with regression tests (206 infra tests green):

- **Transfer (BLOCKING)**: no-parent forward rows kept `MEASURED`.
  Fixed in schema: `evidence_grade` vs `transfer_grade` split,
  `DESCRIPTIVE_NO_PARENT` without `--parent-checkpoint`,
  `donor_floor_applied` per row.
- **Cost**: `first_candidate` admitted never-evaluated gates as screening
  straddles. Fixed: missing-evaluation INCONCLUSIVEs disqualify the
  candidate and are listed separately; only evaluated straddles earn the
  `underpowered_screening_panel` tag.
- **Atlas**: opaque `target_hit_as_supplied`/identity-rule hits could reach
  `MEASURED`, and segment-only profile exposure attached scoped counts to
  every language/checkpoint. Fixed: MEASURED requires a joint hit
  definition (generic-schema contract or explicit joint); segment-only
  exposure now records `exposure_segment_in_pool` with present=false,
  count=null.

Neon's most important residual gap (Qd): **calibrated, trait-general
measurement frontends** — joint marked+identity probes with twin-preserved
beyond pharyngealisation, emitting token/speaker-level rows (cluster-robust
CIs, edit decompositions). The accounting now exists ahead of the
instruments; building those probes is the next infrastructure step after
the donor-share design (STATE next actions), paired with trainer-side
realised counters. Minor activation note also adopted (mean-Δ-vs-host
cosines in `contrast_alignment`).

## Not verified by this consultation

Any GPU path (none built), STIT-side changes (none), trainer counters
(specified only), prompt_pairs generation (convention-dependent),
cluster-bootstrap CIs (needs token-level rows).
