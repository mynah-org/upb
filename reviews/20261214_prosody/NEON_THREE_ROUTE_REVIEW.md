# Neon High review: corrected three-route G1.1 intervention

Date: 2026-12-14. Read-only scientific review after the owner's historical
clarification. Neon saw the current agent instructions, frontend contract,
provenance/audit reports and prosody proposal. No files or jobs were changed.

## Verdict

The corrected design is scientifically valid for a narrow estimand, once its
CPU and provenance gates pass:

> Effect of replacing the historical labels for `sw`, `xh` and `yo` with
> audited owner-authored MIT tables inside the shared seven-language backbone,
> while keeping the historical `cs`, `en`, `hi` and `it` routes unchanged.

It must not be described as “eSpeak versus MIT” for all three languages: the
historical Yoruba route already used a rule table. It is also not an
all-MIT model. The four-language MIT frontend remains a separate workstream
and does not block Track B.

## Non-negotiable gates before GPU

- Pin and license-audit the engine, `sw/xh/yo` tables and rewrites with an
  immutable revision; the current `c3c7bd7+review-fixes` label is not enough.
- Repair the 612 unsafe rows and two Yoruba word-alignment failures. Do not
  admit them, silently use historical labels on them, or exclude them only
  from the treatment arm. The target is zero unsafe and zero alignment
  failures in train, dev and evaluation manifests.
- Add an explicit hashed historical-control route for `cs/en/hi/it`; do not
  leave those rows as an unqualified `NO_MIT_TABLE` status or fabricate a
  per-row eSpeak execution receipt.
- Preserve the exact 11,412-row membership, audio, prompts, split, order and
  seed. Rebuild train/dev/eval twice through the worker CPU wrapper with equal
  bytes and a matching STIT receipt; add import-isolation and mutation tests.
- Run a stratified CPU/acoustic and phonological adjudication before training,
  especially for Swahili stress loss/syllabic changes, Xhosa rewrites and
  Yoruba combining marks/segment-grid changes.

## Required controls and estimand

`H0` is the historical control. Because the current candidate Swahili route
removes all historical stress, add `H0-sw-nostress` unless the repaired table
restores matched stress. `M1` is the three-route treatment. Report every
language separately; do not average away an Xhosa or Yoruba regression. The
primary evaluation must feed each arm its own declared frontend on common
orthographic items and score outputs with frontend-independent, calibrated
acoustic/phonetic measures. Cross-frontend input swaps are secondary only.

The present CPU evidence is not a model result: candidate-clean rows are 3,464
of 4,087; stress, syllabic and segment-grid changes are large; acoustic
faithfulness and licensing remain inconclusive.

## Smallest GPU block after the gates and owner GO

1. Six-step smoke for `H0`, `H0-sw-nostress` and `M1`, checking foundation,
   order, seed, audio/prompt hashes, schema, trim policy and no fallbacks
   (`~0.05 GPU-h`).
2. A resumable 2,000-step futility checkpoint/readout (`~0.20–0.25 GPU-h
   incremental`) can stop catastrophic interference or EOS collapse, but
   cannot establish superiority.
3. If Track B's function-preserving A0 is byte/contract identical, reuse it as
   `H0`. Then the full comparable treatment block is about `4.35 GPU-h`
   including `H0-sw-nostress`, `M1`, smoke and readout. Without A0 reuse, use
   about `6.35 GPU-h` for the standalone three-arm block. These are ceilings,
   not an instruction to spend them.

Track B remains independent and should proceed on historical labels. Its
   A0/A1 proposal remains a separate `4.40 GPU-h` ceiling with its own
   boundary-contract and calibration gates. If both tracks later pass, do not
   assume their effects are additive without a new matched comparison.

## Failure interpretation

Contract or unsafe-row failures are implementation/data defects, not evidence
against MIT frontends. `M1 < H0` only on Swahili versus `H0-sw-nostress`
implicates the tested table/syllabic route; degradation on untouched languages
is evidence of cross-language representation interference. A failed calibrated
cell or interval crossing zero is inconclusive, not equivalence or a negative
claim.

`NEON_THREE_ROUTE_REVIEW_END`
