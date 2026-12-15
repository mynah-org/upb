# Neon co-investigator prompt — next UPB checkpoint

You are the independent scientific co-investigator. Assess the evidence and
propose the smallest concrete next block; do not merely approve the existing
plan. This is a read-only review. Do not invent measurements that are not in
the evidence and do not promote exploratory findings.

## Decision requested

UPB wants to converge toward a publishable research-preview checkpoint. G1-
original is immutable. A0 and A1 are matched exploratory children with the
same 11,412-row pool, foundation, seed, recipe and 8k steps; A1 additionally
uses typed boundary sidecar inputs where the source orthography is annotated.
A1 is not promoted. A separate G1.1 derivation changes only the sw/xh/yo
frontend routes to the project MIT tables and keeps the other four historical
routes; its current MIT sidecar is fail-closed and not trained.

## Evidence

Human listening (single listener, exploratory): voice cloning is excellent;
Italian is comprehensible; A0/A1 sound slightly better than G1 for rhythm,
pauses and implicit prosody, while the reference has stronger emphasis.

Saved STIT energy estimates for the three listened items:

| item | arm | total | active span | max internal pause | trailing | cap |
|---|---|---:|---:|---:|---:|---|
| cs 103609 | G1 | 19.20 | 3.98 | .08 | 14.84 | yes |
| cs 103609 | A0 | 10.56 | 3.90 | .10 | 6.22 | no |
| cs 103609 | A1 | 10.56 | 3.64 | .44 | 5.80 | no |
| it 000029 | G1 | 9.68 | 9.42 | .08 | .06 | no |
| it 000029 | A0 | 8.88 | 8.58 | .08 | .08 | no |
| it 000029 | A1 | 9.04 | 8.86 | .06 | .08 | no |
| it 000067 | G1 | 10.56 | 10.38 | .04 | .08 | no |
| it 000067 | A0 | 10.56 | 10.44 | .02 | .08 | no |
| it 000067 | A1 | 11.84 | 11.72 | .04 | .06 | no |

Target energy audit (same human audio for all arms):

| item | target total | target active span | internal pause | target trailing |
|---|---:|---:|---:|---:|
| cs 103609 | 7.12 | 6.64 | 2.66 | .48 |
| it 000029 | 11.74 | 10.84 | 1.90 | .50 |
| it 000067 | 11.83 | 11.08 | 2.40 | .39 |

Prompt energy audit:

| item | prompt total | active span | leading | internal pause | trailing |
|---|---:|---:|---:|---:|---:|
| cs 103609 | 4.10 | 1.90 | 2.20 | .24 | .00 |
| it 000029 | 10.73 | 10.34 | .32 | 2.40 | .07 |
| it 000067 | 11.74 | 10.84 | .40 | 1.90 | .50 |

The target/prompt tool is a 20 ms energy heuristic, not calibrated VAD,
alignment, ASR or EOS truth. The saved EOS forensics show real cap rows: seed
29 10/127 and seed 47 8/127, all at 19.2 s; the EOS trace never crossed the
configured -1 threshold. Lowering that threshold is not justified. The EMA
causal suite found typed boundary channels causally active in changed rows,
but no directed relocation to a shifted boundary; type-swap was
unidentifiable.

MIT CPU audit: 3,464 candidate-clean, 9 transform-nonidentity, 612 unsafe,
2 Yoruba word-alignment failures, 7,325 no MIT table. Unsafe rows are mostly
orthography/Unicode/token-boundary issues, not missing audio/IPA. No acoustic
MIT superiority or license conclusion is established.

## Questions

1. What is the strongest defensible interpretation of the A0/A1 listening and
   duration lead? Separate global rate, local timing, pause position, target
   tail, prompt conditioning and EOS hypotheses.
2. What is the minimum matched, generation-only/CPU block that can discriminate
   those hypotheses before training? Include a failure interpretation and a
   gate for calibrated VAD/alignment. Avoid turning this into an endless audit.
3. Is a short matched C0 versus P1 training justified after that block? If yes,
   specify exactly what differs, cost ceiling, controls and promotion criteria.
   If not, say what evidence is missing. Do not request permission to upload.
4. How should the separate G1.1 MIT route proceed without conflating relabeling
   with prosody? Identify the smallest safe acoustic adjudication.
5. Propose one concrete cumulative block that returns to the main UPB research
   (composition, acquisition and generalization) after the EOS/MIT decision.

Classify every conclusion as MEASURED, NEGATIVE-for-tested-form,
INCONCLUSIVE, or HYPOTHESIS. End with a short decision tree and a clear list
of what remains unverified.

CONFIRMATION MARKER: REVIEW THE EVIDENCE ABOVE, NOT A SUMMARY OF IT.
