# Work order: independent scientific reading of the blocks that finished on the workers (13 December, night)

You are the MAIN agent of the project from now on (`docs/agent-workflow.md`, "Permanent arrangement"). This is your
first reading as coordinator; another reviewer reads the same tables independently and the two readings will be
compared, so write what YOU conclude and why, not what the plan expects.

Blocks to read (queues are empty; tags and rules: `PLAN.md` section 3; the runbook: `docs/STANDALONE.md`, "Reading a
block"): **ZS1** (`docs/SUPERVISED_TRACK.md` 20 + 20.1, predictions in `PLAN.md` 13.8-13.9: needs scoring first —
generated AND real audio — and the per-token outcome exact / nearest trained neighbour / other / deleted; record
from the code what each parent's encoder does with an unseen symbol before any table); **R1** (section 18:
`RM1`, `RM2`, whole replay pool; Swahili retention); **C1-F and the C1 extensions** (`docs/NEXT_CYCLE.md`: flat
holdout `PFZS1-4`, second hybrid parent `PYZS1-2`); then, if time remains, A0B0 / A0bB0, the raw curve panels
(with `PLAN.md` 12.2 analysis 1), the French curve.
For each block: (1) markers and the execution audit with the block's prefix — use only VERIFIED entries; (2) the
first lines name panel, languages and item counts actually used; (3) one paragraph in plain terms on what the raw
table shows BEFORE any rule; (4) the block's registered rule applied literally, and where its outcome contradicts
(3) or cannot discriminate, say NOT ACCEPTED BY SELF-CHECK and why; (5) what the result does to the hypotheses of
`PLAN.md` 13.0 / 13.9 and `FINDINGS.md` ("Identifiability…"): supported, weakened, untouched — in particular:
does the FLAT parent compose the held-out emphatic as the hybrid does (the encoders are near-identical additive
maps: prediction — yes)? does the whole replay pool remove the Swahili loss? which unseen ZS1 types are realised
exactly, which snap to a neighbour, and does pair coverage order them? (6) the recogniser-independent signal
measures of `reviews/20261213_research/` (`dose.py`, `realcal.py`, `gen_fast.py`) wherever a claim rests on the
recogniser or the probe alone; the sˤ probe is invalid on real speech — sˤ counts are UNSUPPORTED; (7) the three
most discriminating NEXT experiments in your own judgement, and whether `I9` / `I9-bal` (`PLAN.md` 13.9) is still
the best first training proposal or something else has overtaken it — with reasons.
Limits: workers by `ssh dgx` / `ssh dgx2`; CPU for scoring and analysis (`nice -n 15 ionice -c3`, at most 8
threads, 40 GB free before a model load); a GPU only through the queue, only if scoring needs it and the queue is
empty, with a budget estimate; no training, no new generation, no deployment, no upload, no push; kill only your
own processes; per-item tables stay local, commit aggregates only. Deliver `reviews/20261214_readouts/<BLOCK>.md`
and a `SUMMARY.md` (under 800 words: per block the plain-terms finding, the rule's outcome, the effect on the
hypotheses, your three next experiments). Commit on this branch (English, imperative, what and why, no tool or
assistant names, no hosts or home paths); if the sandbox refuses the commit leave it staged and say so.
