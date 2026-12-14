# Neon High recovery review

Reviewer: `gemini-4-neon-high`, effort high. Mode: read-only plan. Date:
2026-12-14. No files, workers, checkpoints or queues were modified by the
review invocation.

## Verdict

**NO_GO** for authoritative A0/A1 training on the current recovered pool and
working-tree code.

The 10,417-row figure is **PROVISIONAL**, not VERIFIED.

## Blocking findings

1. The current typed lane has four boundary-type bits but no explicit
   `boundary_known` / `unannotated` state. An unannotated row therefore becomes
   indistinguishable from a verified word with no boundary.
2. The current committed builder does not cover the actual EU/Africa/Xhosa
   layouts or the Italian audio fallback that the cross-worker diagnostic used.
3. Equal word counts and target-suffix equality do not establish the join for
   the large source-IPA-mismatch population. The authoritative receipt must
   check source duration, split timestamps, duplicate source identity and
   word-level base-phone correspondence.
4. Punctuation-stripped strata must not silently become all-zero boundary
   negatives. Neon specifically called out the Italian MLS population and the
   low-boundary Swahili CV population for a corpus-level audit.

## Recommended disposition

Preserve all 11,412 rows and all seven languages for the definitive matched
comparison. Add explicit annotated/unannotated state rather than dropping
Italian MLS or Swahili CV. A smaller typed subset is acceptable only as an
`EXPLORATORY` matched diagnostic, stratified by language and source corpus and
using the same byte-identical manifest for A0 and A1.

Keep the historical `mls23clean/dev.jsonl` unchanged and derive only a
receipt-backed seven-language projection if needed. Do not treat its small
filtered slice as a prosody decision panel; use a preregistered held-out
generation panel instead.

## Low-cost scientific suggestion

First audit source timestamp gaps by recovered boundary type and corpus. If
boundary rows show real pause/lengthening differences after the G1 split, the
data contains learnable prosodic supervision. Then compare the original Pocket
English foundation with punctuated and punctuation-stripped text against G1;
this separates missing boundary representation from a backbone/flow limitation
before spending training GPU-hours.

The reconciliation and the full per-language counts are in
`G1_METADATA_RECOVERY.md`.
