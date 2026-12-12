# UPB plan (priorities; detail and decision rules in the files named)

Everything called "prepared" below lives under `experiments/r9/next/`, is tested on CPU only and has never run on a
worker or a GPU (`STATE.md`).

Earlier plans: `docs/history/PLAN_20261205.md`, `reviews/20261211_morning/NEXT_STAGE_PLAN.md`.

## The two tracks (owner's direction, 2026-12-12)
**Track S — supervised continual learning and generational consolidation**: `docs/SUPERVISED_TRACK.md` (history
recovered from the records, plain baseline recipe, first dose-and-selection pilot on French with its rules, replay
bank and coverage engine, promotion gates). Independent review and its dispositions: `reviews/20261212_track_s/`.
Next actions of Track S, in order: (S1) the French pilot S0 / R1 / P1 / R3 from the anchor, no twin term;
(S2) a Kabyle arm without the twin term, read on the existing panels (is the twin term needed at all?);
(S3) dose and exposure separated (R10 only by the sequential rule); (S4) replay bank v1 against the stratified
pool; (S5) first promoted generation by the gates. **Track C — compositionality**: P1-P3 below, cycle NC1
(`docs/NEXT_CYCLE.md`) and the corrected objective (`docs/OBJECTIVE_R6.md`, pilot staged).
Neither track waits for the other; a release needs Track S's gates, not Track C's success.

## P0 — keep the evidence chain intact (always)
Ledger consistent; every result with its controls, coverage and evidence class; nothing VERIFIED without evidence.

## P1 — is the held-out result composition? (the central open claim) — STATUS 2026-12-12
Decided (details: `FINDINGS.md`, `reviews/20261211_evening/NIGHT_READOUT.md` sections 8-23):
1. Replication on seeds: DONE — held-out zˤ and sˤ replicated on three acquisition seeds by the pre-written rule.
2. Necessity and sufficiency of the modifier: DONE — necessary and sufficient; threshold response to strength.
3. Not interpolation from the nearest emphatic: joint holdouts DONE — the hybrid marks with neither sibilant
   emphatic trained; with {zˤ, ðˤ} out it still marks but the base is not z.
4. Beyond the modifier lane (held-out q): DONE, NEGATIVE — not composed.
5. Base-consonant identity: exploratory decoding only (marking / identity trade-off above the trained strength);
   a calibrated identity measure is still missing.
6. Phonetically true cores (relational parents): DONE, INCONCLUSIVE at parent level (the two maps disagree).
7. Second hybrid parent: DONE — reproduces held-out zˤ.
Anchors (owner's designation of 2026-12-12; research anchors, NOT releases): **W2-HYBRID** primary, **W2-HYBRID-P2**
independent alternative, **W2-FLAT** scientific control (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, `docs/MODEL_REGISTRY.md`).
Open blockers before any consolidated candidate: identity-preserving composition; retention after a second
acquisition; core-lane composition; stopping; cross-speaker access.
Joint reading (marking AND base, 2026-12-12): the seed replication does not hold for zˤ once the base is required;
the seen q arm's q is unverified (FINDINGS, ledger D12-09 / D12-10).
Next: `docs/NEXT_CYCLE.md` (four stages, prepared, nothing launched; nothing large without the owner's approval).
Budget: 68.97 of 80 GPU-hours by the guard (2026-12-12 12:07 UTC: measured use of the campaign lanes and the
standalone queues of both machines, plus the guard's 0.5 h peer margin); **11.0 remain**.

## P2 — stopping (EOS) after any continuation
Frame caps rise after every tested continuation, replay-only included. Head refit on free-running states with the existing fit
tool (prepared: dumps, adapter, derivation with proof). Confirmation free-running on speakers held out of the fit.

## P3 — access to an acquired capability from other voices and languages
Apparent partial access (q marked recall 0.61-0.79 with donor-language voices, 0.26-0.47 with host voices; false
alarms and coverage in the report): INCONCLUSIVE until the probe's validity under voice shift is bounded. Before any training variant:
probe validity under voice shift on real speech and a speaker-similarity readout (`experiments/r9/next/access_gate.py`
refuses a verdict without them). Then, in order: timbre-perturbed donor data; speaker projection frozen; the
same-speaker counterfactual-shift objective (`docs/IDEA_INVENTORY.md`, section 2026-12-11).

## P4 — research without the development machine
Stages and what is untested: `docs/coordinator.md`.

## Not funded now (reasons in `docs/IDEA_INVENTORY.md`)
Representation alignment on seen-language error, one-stage anchor variants, guidance distillation, inference
schedules, language-tag-only calibration on Kabyle, multi-donor acquisition (blocked on an admitted second donor).
