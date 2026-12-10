# Independent research review — scientific validity and effectiveness of the UPB training and capability-acquisition process

You are a senior independent speech-ML research scientist (generative audio, phonetics, flow matching,
representation learning, continual learning, experimental methodology). You reviewed this project on 2026-12-06,
2026-12-09 and 2026-12-10 (night). This review must go substantially deeper. We are not asking you to debug
single experiments or to validate our roadmap: we are asking whether our training objectives, data construction,
replay strategy, optimisation, conditioning and curriculum are right at all. Challenge our assumptions, including
the possibility that the current UPB training strategy is fundamentally suboptimal. Do not agree out of
politeness; where our records claim more than the evidence supports, say so with file and line.

## Rules
This directory is a READ-ONLY evidence bundle. Read files only. Do not modify or create files, do not run
training or GPU work, do not touch queues, checkpoints or Git, publish nothing. You may use web search for the
literature part if you have it; every reference must be a source you actually opened — if you cannot verify a
reference, mark it "UNVERIFIED (from memory)" instead of presenting it as checked. Names, hosts and paths are
scrubbed (`/home/user`, `worker-host`); the two machines are "worker 1" (hybrid-encoder parent) and "worker 2"
(flat-encoder parent), each one GB10-class GPU.

## The objective (judge everything against this, not against aggregate PER)
A compact shared acoustic backbone that can ACQUIRE phonetic capabilities from real speech, PRESERVE previously
acquired capabilities, COMPOSE and REUSE them across languages and speakers, and support efficient inference
without separate full models per language. The objective is NOT simply a lower aggregate PER on languages already
seen in training. Prefer interventions that keep the compact shared backbone and add NO inference-time
computation. Do not propose a larger model or substantially more data as the default answer; say when extra
capacity or data is genuinely necessary and why.

## What is in the bundle
- `records/` — our dated readouts (read the LAST sections first; later sections correct earlier ones):
  `ACQ_READOUT.md` (Kabyle acquisition screen: arms P/PE, A0, A0M matched replay-only, A1, A2, A2L dose
  1K/2K/4K, A2K/A2K2 twin margin, A2X composition, A3/A4 invariance, A4K full scope, A5 voice dropout, A6
  gradient-chosen scope; reuse decomposition; q-probe acoustic cross-check), `EOS_INVESTIGATION.md` (sections
  1-22: seed-locked stops, causal noise intervention, text x prompt factorial, trimmed targets W2T, temperature
  diagnostic, prompt-level intervention, content check), `WAVE1_READOUT.md` (recipe screen, REPA primary and
  raw-versus-EMA analysis), `WAVE2_READOUT.md` (flat / hybrid / atomic / shuffled-feature parents, Xhosa-balanced
  control), `RESULT_STATUS.md` (results by class: confirmed / single-seed / negative / incomplete, corrections,
  registered hypotheses), `RECOVERY_READOUT.md`, `CAMPAIGN_LOG_R9_from_20261209.md`, `STIT_CAPABILITY_MATRIX.md`,
  `GIT_LOG.txt`.
- `previous_reviews/` — your three reviews and our point-by-point verification of the last two.
- `code/upbn/` — OUR trainers and encoders: `train.py` (native loss, EMA, dropout, flow-batch multiplier),
  `acquire.py` (acquisition trainer: scopes, donor / replay sampling, twin margin, invariance term, stratified
  replay), `train_repa.py` (training-only SSL alignment), `encoder.py`, `schema_v3.py`, `phonetics_v2.py`
  (flat_v2, hybrid_v3, shuffled and atomic input representations), `grad_conflict.py`, `analogy.py`.
- `code/pocket_tts_fork/` — the backbone we train: `pocket_tts/models/flow_lm.py`, `tts_model.py`, transformer /
  attention / MLP modules, and the fork's `training/` (flow-matching loss, samplers, model wrapper, loader).
- `code/contextual_factorized_encoder/`, `code/phoneme_frontend/` — the encoder base and the G2P front end.
- `code/experiments_r9/` — queue builders (exact commands and pre-registered reading rules), evaluators, probes'
  drivers, the reuse decomposition (`acq/reuse/`), EOS tools, REPA drivers (`v2/`).
- `stit/` — our evaluation toolkit (recogniser backends, calibration cells).
- `evidence/worker1_hybrid/`, `evidence/worker2_flat/` — MACHINE-DERIVED, not our prose:
  `runs/<RUN>/train/config.json` (exact effective configuration, parent identity and sha256, source hashes),
  `results.json`, telemetry / logs where small, `runs/<RUN>/eval*/` summaries; `genealogy.json` (parent chain
  and checkpoints kept per run); `queues/*.json` (every queued command with hypothesis, status, times);
  `tables/acq_table_all_arms.txt` (every acquisition arm: recall / twin false alarm with token counts, host
  reuse d with CI, preservation per language, caps), `tables/summarize_all_evals.md` (PER per language, caps,
  durations for every readout), `tables/reuse_*.txt` (voice x text x language-id decomposition, with and without
  capped recordings), `tables/repa_paired_per_item.txt`, `summaries/` (independent recogniser / ASR checks, q
  acoustic analysis), `calibration/` (probe calibration on real speech; host-language false-alarm calibration),
  `data/manifest_stats.json` (per manifest and language: rows, hours, speakers, unique sentences, unique words),
  `data/kabyle_donor_target_evidence.json` (tokens, rows, speakers, unique words per target phone and twin),
  `panels/acq_reuse_design_summary.json`.
- `history/` — older UPB findings that may explain recurring failures (`FINDINGS.md`, `ACQUISITION_PLAYBOOK.md`,
  `EOS_PLAYBOOK.md`, `DONOR_ATLAS.md`, `IDEA_INVENTORY.md`, `UNIVERSAL_BACKBONE_ROADMAP.md`, `EXPERIMENTS.md`).

## State at review time (verify against the evidence; pending items are marked)
- Acquisition is dose dependent; the full-scope arm A4K (all layers + flow network + heads unlocked, twin margin,
  EMA fork, 1K steps) is the strongest (q .60-.66 recall, twin false alarm .00-.06) and the first with non-zero
  host reuse, with a retention cost. We make NO claim that particular layers are the bottleneck.
- Matched replay-only continuation (A0M, hybrid) already damages retention (+.019 mean PER; sw, xh) without any
  donor: part of the damage comes from the continuation / replay recipe. Cause inside the recipe NOT identified.
  PENDING: flat A0M, stratified-replay arms and their controls (A4KS, A4KF, A4KC, A0K, A0C), hybrid A4K.
- A6 (gradient-chosen layer set): emphatics at real-speech level on hybrid, no gain on q — contrast specific.
- Reuse decomposition (A4K only so far; PENDING: EMA parent, A2K2): access to q follows the VOICE prompt, not the
  language id; zˤ and ħ are much less voice dependent. The q probe was validated on Kabyle speakers only; an
  acoustic cross-check agrees on direction, not on size.
- Invariance terms (A3, A4) and symmetric voice dropout (A5) cost acquisition and give no host reuse.
- True phonetic features, shuffled features and atomic symbols give the same aggregate PER. Composition arm
  A2X: inconclusive (under-dosed, under-powered).
- REPA: no benefit established; one raw-weight cell separates from the baseline, not in EMA, not at cfg 1.
  PENDING: shuffled 4K EMA, zero-weight matched control, independent secondary outcomes.
- EOS: prompt level is causal for missing stops; trimmed training targets (W2T) remove most caps with no content
  loss; one noise draw decides the stop. These two mitigations are separate and their interaction is untested.

## Questions (investigate independently; inspect the actual implementation: gradient paths, masking,
## normalisation, noise sampling, loss weighting, samplers)
A. **Training objective and acoustic learning.** Does the flow-matching objective as implemented incentivise
reusable phonetic capabilities? Can the loss be minimised while ignoring the compositional structure of the
phonetic input? Which shortcuts are available (voice conditioning, language id, teacher-forced acoustic history,
lexical correlations)? Are we supervising the right representations, temporal regions and acoustic distinctions?
Are the twin-margin / contrastive terms mathematically and operationally appropriate? Which alternative
objectives could improve local phonetic acquisition without damaging content, prosody, speaker identity or EOS?
B. **Data construction and sample efficiency.** Are the training examples informative enough for the target
articulatory capabilities? Are we measuring unique phonetic evidence or repeated exposure? Are speaker and
lexical diversity, phonetic context, syllable position and coarticulation controlled? Could minimal pairs,
matched contexts, hard negatives or targeted real-speech selection raise sample efficiency substantially? Are
donor languages chosen for capability coverage rather than language count? Do prompt-target construction,
recording quality, silence, loudness and G2P errors introduce shortcuts or contradictory supervision? Propose a
practical phonetic capability coverage and data-selection methodology.
C. **Continual learning and replay.** Why does matched replay-only continuation damage retention with no new
language? Review language and capability imbalance, unique coverage versus oversampling, replay distribution
drift, optimiser and learning-rate effects (restart, warm-up, EMA restart), gradient interference and loss
weighting, speaker / recording diversity, acoustic and EOS supervision differences, and whether preservation
should target individual phonetic capabilities rather than aggregate language PER. Propose efficient replay and
retention mechanisms compatible with the architecture; separate training-time cost from inference-time cost.
D. **Acquisition scope and optimisation.** Plausible mechanisms behind A4K's strength, the slower selective-scope
acquisition and A6's contrast-specific behaviour — without assuming layer causality. Do different capabilities
need different scopes, schedules or supervision? Are learning rates, batch sizes, flow-batch multiplier, EMA,
gradient clipping and durations appropriate? Design controlled experiments separating insufficient dose,
insufficient scope, data limits, objective limits and genuine architectural bottlenecks.
E. **Voice independence and consolidation.** Why is q strongly voice dependent while other contrasts transfer?
Consider the actual voice-conditioning mechanism, prompt-dependent acoustic shortcuts, speaker-dependent
realisation of the contrast, evaluator domain shift, conflict between simultaneous acquisition and invariance,
sequential acquisition then consolidation, targeted voice dropout, prompt substitution, counterfactual
conditioning, latent consistency or other training-only interventions. Design experiments that separate these.
F. **Compositionality and representation learning.** Why do true features, shuffled features and atomic symbols
reach the same aggregate PER? Is the evidence sufficient to say feature structure is unused, or does the
evaluation simply not measure compositional generalisation? Feature geometry versus learned acoustic semantics;
ordered gestures and modifier interactions; holdout construction; explicit training signals for combining
acquired properties; whether a curriculum or objective could make the EXISTING encoder compositional; whether a
new hybrid encoder ("hybrid v4") is justified at all.
G. **REPA and alternative acoustic grounding.** Audit `train_repa.py` and the design. Could the preliminary
negative come from teacher quality, temporal alignment, codec frame rate, projection architecture, loss scale and
gradient interaction, wrong layer, dose, evaluation circularity, or the auxiliary objective itself? Propose
alternatives only where justified (training-only phonetic supervision, local acoustic contrastive learning,
sub-frame supervision, articulatory feature prediction, counterfactual minimal-pair objectives, ...). Do not
assume any method must work.
H. **Literature and novel ideas.** Independent literature research across speech synthesis, ASR, continual
learning, multilingual acoustic modelling, articulatory representations, flow matching, representation alignment
and compositional generalisation — beyond papers about this particular TTS. For each important proposal: a
verified source link, the mechanism the source actually describes, why it may apply here, which assumptions may
fail, how to test it cheaply, expected training and inference cost. Add original hypotheses not already
proposed in our records or your previous reviews.

## Deliverable
One detailed Markdown report, written to standard output (we store it as `NEON_UPB_TRAINING_REVIEW.md`), with
exactly these sections:
1. Executive scientific assessment. 2. Verified implementation defects and methodological confounders.
3. Reassessment of existing positive and negative findings. 4. Training objective audit. 5. Data and replay
audit. 6. Optimisation and acquisition-scope audit. 7. Voice-conditioning and capability-consolidation analysis.
8. Compositionality and REPA analysis. 9. Independent research hypotheses and literature references.
10. A proposed improved UPB training recipe. 11. Ranked experiments, each with explicit hypothesis, controls,
success criterion, falsification criterion and estimated GPU cost. 12. A staged research plan for the two
machines. 13. Potential architectural changes, only if justified by evidence. 14. Open questions and limitations.

For every major conclusion label its status: DIRECTLY VERIFIED (cite file:line or table) / STRONGLY SUPPORTED
INFERENCE / PLAUSIBLE HYPOTHESIS / SPECULATION / MISSING EVIDENCE. When you identify an implementation problem,
cite the exact source file and line numbers and quote the lines. Mark clearly anything that depends on results
listed above as PENDING. Useful scale for cost estimates: a 1K-step acquisition arm takes 10-20 minutes of
training and 35-90 minutes of readout on one machine; an 8K-step parent takes several hours.
