# CV17-ar licence close (P1) — 2026-12-19 (coordinator pass, supersedes arprobe P1 OPEN)

**Question.** Neon #12 precondition 1 for step-4 GPU: capture of the CV17-ar CC0
licence text, or explicit owner acceptance of the partial receipt
(`reviews/20261219_neon12/RECONCILIATION.md`). Owner instruction 2026-12-19:
resolve autonomously from official sources, preserving provenance; do not
bypass the donor guard; do not assume unverified licences.

**Verdict.**

> **CLOSED as RECORDED.** Mozilla's own legal terms governing the Common Voice
> database at CV17.0 collection close (2024-03-14) and release (2024-03-19)
> state the CC0 public-domain dedication with waiver of all copyrights
> (captured, hashed). The donor receipt `licence_status` is upgraded
> `CLAIMED_TEXT_OPEN → RECORDED` on that evidence (worker originals backed up;
> guard re-probe below). Status is RECORDED, not VERIFIED: no
> CV17-ar-specific licence document exists; the terms govern the
> database/releases generally and are scoped to 17.0 by the captured edition
> timeline + release announcement (`LICENCE_RECEIPT_V2.json`).

## Evidence chain (all captured from dgx, sha256 in LICENCE_RECEIPT_V2.json)

1. **Governing terms.** `mozilla/legal-docs` `en/common_voice_terms.md`
   @1976adb (2018-11-30 edition, 2022-04-14 link update), §2: "We make
   Mozilla's Common Voice database available under the Creative Commons CC0
   public domain dedication... we've waived all copyrights to the extent we
   can under the law... Mozilla may offer all of your Contributions
   (including text, recordings, validations, and feedback) to the public
   under the CC0 public domain dedication."
2. **Edition timeline.** GitHub commits API for that path (11 commits,
   captured): 2021-02-03 restructure → 2022-04-14 link update → nothing →
   2024-06-28. Measured diff 2018→2022 captures: exactly one URL line; CC0
   text identical. No other edition was in force at 2024-03-14/19.
3. **Release.** Mozilla Discourse "Dataset 17 Release" announcement,
   2024-03-19T14:09:39Z (official `discourse.mozilla.org`, captured JSON):
   releasing the 17.0 dataset, data collected through 2024-03-14.
4. **Continuity.** Current terms (effective 2025-10-31, captured) reaffirm
   CC0 for Common Voice datasets (MDC distribution channel). The dedication
   never changed; only the distribution channel/conditions did (2025).
5. **Donor identity.** fixie-ai mirror rev `34f78a4…` = build rev, ar splits
   28,369/10,470/10,480 (v1 receipt, retained unchanged).

## What changed on the workers

`R1.receipt.json` (dgx `staging-step4/ar_donor/`, dgx2 copy): `licence` →
CC0-1.0 naming the governing terms edition + this receipt;
`licence_status` → `RECORDED`; evidence pointer fields added.
`manifest_sha256` (`f06103f3…`), `dev_manifest_sha256` (`ecbbe119…`) and
`language` untouched. Pre-edit originals backed up as
`R1.receipt.json.bak-20261219T2135Z` beside the receipt on each worker.
Guard semantics (`standalone/guards.sh:94`): status must be VERIFIED or
RECORDED — RECORDED is the FR/MLS precedent form. This is satisfying the
guard with captured evidence, not bypassing it: the guard code is unchanged.

Guard re-probe: `upb_guard_donor` on the exact step-4 TRAIN donor inputs
(dgx2) — outcome recorded in §Appendix of the step4prep2 report / queue-time
preflight (`donor_guard_check.txt` v2).

## Limits (explicit)

- RECORDED≠VERIFIED: scope argument is edition-timeline + generic terms, not
  a 17.0-ar-specific licence page (none exists). Any future claim must cite
  this receipt form.
- MDC-era (2025-10-31) distribution conditions postdate this donor's source
  (pre-MDC HF mirror of the 2024 release) and do not alter the CC0
  dedication. UPB does not redistribute corpus audio; step-4 is an internal
  diagnostic training run.
- TSV clip-level cross-check (arprobe §4.2 step 3) still not performed;
  bears on pool-completeness claims only, not licence status.
- Speaker-identity: CC0 terms waive copyright; nothing here adjudicates
  voice-consent for redistribution (none planned) — dataset contract limits
  in `docs/reproducibility.md` still apply.

## NOT verified

- That every clip in the R1 donor pool came from the CV17.0 release (pool
  built from the pinned mirror manifestations via `manifests_g2p_v2`;
  clip-level TSV cross-check outstanding, above).
- Mozilla's internal contribution-level CC0 assurances (terms require them;
  not auditable from public text).
- Any use beyond internal diagnostic training (publication/redistribution
  would need its own rights pass).
