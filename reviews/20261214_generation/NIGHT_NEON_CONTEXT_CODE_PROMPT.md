# Neon High — context geometry probe implementation review

Review the exact Python source below before it is run on a worker. This is a
read-only implementation review. Find correctness, statistical, provenance,
and fail-open issues. Do not approve because it is small. Check it against
the required measurement: paired full-utterance `zˤ -> z`, actual EMA
checkpoint, target-only modifier scaling at 1.0/1.25, pre-context and
post-encoder geometry, and neighbour leakage. The result is provisional and
must never be treated as an audio or identity verdict.

Mandatory questions:

1. Does the code preserve token counts and correctly identify the target?
2. Does `scale=1.0` reconstruct the actual marked forward path, and does
   `scale=1.25` alter only the target's modifier lane?
3. Are pre-context and post-context sites computed consistently with the
   encoder implementation, including masks, language FiLM and context blocks?
4. Are the reported locality and geometry summaries sufficient, or are there
   silent failure modes / denominators / missingness errors?
5. List exact fixes required before execution. If no blocking fix exists,
   state what remains unverified.

Do not suggest GPU work. End with `NEON_CONTEXT_CODE_REVIEW_END`.

## Source under review

```python
