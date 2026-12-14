# Neon High review request: corrected G1.1 three-route intervention

Read-only scientific review. Read the actual current files:

- `AGENTS.md`
- `docs/IPA_FRONTEND.md`
- `reviews/20261214_prosody/G1_IPA_PROVENANCE.md`
- `reviews/20261214_prosody/G1_MIT_IPA_COMPARISON.md`
- `reviews/20261214_prosody/NEON_G11_DECISION_MEMO.md`
- `reviews/20261214_prosody/PROPOSAL.md`
- `docs/PROSODY_AND_DURATION.md`

Owner clarification: MIT tables were created only for languages lacking adequate permissive/commercial alternatives.
For `cs`, `en`, `hi`, `it`, historical UPB/Mixed routes normally used declared eSpeak-ng. Do not search for or
invent MIT tables for those four languages. The intended G1.1 frontend intervention is now:

1. preserve the exact G1-original 11,412-row membership, audio, prompts, split, order and evaluation;
2. keep `cs/en/hi/it` on their exact historical labels/routes as explicit controls;
3. replace only `sw/xh/yo` with owner-authored MIT tables, once table lineage, licensing, unsafe transforms and
   word alignment are independently closed;
4. keep this frontend intervention separate from the prosody A0/A1 intervention and from G1-original.

Assess:

- whether this is a valid matched causal design and what exact control arms are needed;
- whether the current 612 unsafe and 2 alignment rows can be admitted, repaired, excluded, or require a hard stop;
- the smallest CPU and GPU block that is scientifically informative before a full comparable anchor;
- whether Track B inference/prosody can proceed independently;
- exact decision gates, costs and failure interpretations.

Do not grant owner GO, launch jobs, edit files, or recommend silent fallback. Distinguish measured facts,
inconclusive evidence, hypotheses and legal/provenance requirements. End with `NEON_THREE_ROUTE_REVIEW_END`.
