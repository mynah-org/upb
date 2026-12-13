You are an independent adversarial reviewer (science first, then provenance). READ ONLY. Two parts.

PART A — design review before queueing (both GPUs run out of queued work in about two hours; this block is the
candidate for the rest of the day). docs/SUPERVISED_TRACK.md section 14.3, "Block E1", below with sections 14,
14.1, 14.2 and the stop tables it rests on. Facts not in the text: on the SAME generation path the ANCHOR's own
weights stop the other way round — raw 15 of 146 at the frame cap on the zˤ panel, 37 of 407 on the q panel, 34
of 188 on the parent-language panel; its EMA 0, 0 and 10 (the anchor's EMA ran at decay 0.9989 under a cosine
learning rate over 8,000 steps; the arms fork from that EMA and restart their own EMA with decay
min(0.999, (1+step)/(10+step)) at a CONSTANT rate: encoder 2e-4, backbone 1e-5). Raw-to-EMA relative distance in
the arm K0L: encoder tensors 1.6-6.4 %, backbone 0.2-0.4 %, stop head 0.04 %. Real recordings of the panel:
trailing non-speech 0.65 s.
Answer, most important first:
1. Is the cool-down alone (`--lr-min-ratio 0.1`, cosine over the run for BOTH parameter groups) the right single
   factor, or does it confound "the encoder stops moving" with "the backbone stops moving" and with a lower
   total learning-rate integral (less acquisition)? Would a constant LOWER encoder rate (the arm K0Le), a decay
   of the encoder rate only, or simply a larger EMA decay / longer window evaluated on EXISTING checkpoints (can
   it be computed from saved checkpoints? only step-1,000/2,000 saves exist, plus K0X at 2,000/3,000/4,000 soon)
   answer the question cheaper or cleaner? Is there a zero-GPU-training test with existing files that should come
   FIRST (e.g. averaging the raw weights of K0X at 2,000/3,000/4,000; mixing raw and EMA per module — three such
   mixes are already queued, section 14.2; interpolating raw→EMA along a line and reading the stop time)?
2. The anchor fact: the anchor's EMA stops BETTER than its raw weights, the arms' EMA WORSE. Give the mechanisms
   compatible with both and say what E1 can and cannot tell apart; what one extra existing-file readout would.
3. Rules of 14.3: decidable? thresholds (0.25 s, 0.5 s, 1.5 s, 2.0 s) defensible against the tables? anything
   that cannot fail in the predictions? is trailing time by an energy estimate the right measure, or should the
   stop-logit traces the evaluator already writes per generation (eos_traces.jsonl: one logit per frame) be read
   directly (margin at the true end; first crossing)?
4. Cost / value against the alternatives for the same ~5 GPU-hours tonight on Track S (a second seed of the fully
   plain chain; all-rows arm; the step-2,000 panels of the curve). Rank.
5. What must not be concluded.
Verdict for Part A: GO / GO WITH FIXES (exact list) / NO-GO, and if NO-GO what to queue instead.

PART B — provenance (short). An audit found that the raw partners of three pairs (arm K0, zˤ / sˤ / ħ panels) were
generated on 12 December with an evaluator bundle built at a repository revision whose `upbn/acquire3.py` and
`upbn/objective3.py` (trainer files) differ from the revision used for the EMA side today; the pinned evaluator
(same bytes, hash-checked on every call) imports only `upbn.encoder`, `upbn.phonetics_v2`, `upbn.schema_v3`, and
those are byte-identical at both revisions; both sides name the same checkpoint SHA-256, panel SHA-256, record set
and inference configuration. Also: the raw sides were scored inside the generation entry on 12 December, the EMA
sides are scored later by a collection script with the same scorer bytes. Is there any remaining provenance
ambiguity that should stop a paired raw-against-EMA reading of these pairs (what exactly would you check before
accepting them), or is it closed?
