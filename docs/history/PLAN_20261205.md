# Universal Phonetic Backbone Campaign

Canonical local research repository: `research/upb`.
Canonical branch: `research/upb`; historical handoff branch
`upb-dual-dgx-research-20261129` remains as a compatibility reference.
The parent release repository is read-only in this environment and is not
modified. Any execution mirror is configured locally; this directory is the
authoritative source and registry.

## Repository boundary decision — 2026-12-06

UPB should become its own official research repository rather than being
absorbed wholesale into `mynah-s2s`. The current `research/upb` checkout is
the canonical local research workspace, but its branch currently mixes
reusable experiment code with private reviews, queue state, evidence and
large artifacts. Create a dedicated remote before treating it as backed-up
research history.

- Keep UPB plans, ledgers, preregistrations, experiment scripts and compact
  provenance in the dedicated UPB repository.
- Keep large checkpoints, datasets, raw audio and private/internal reports
  outside public Git, referenced by immutable hashes and manifests.
- Promote only reviewed, tested and release-appropriate trainer, encoder,
  frontend or inference changes into `mynah-s2s` (or the correct canonical
  runtime repository); never bulk-import the research workspace.
- Preserve the nested repository's commit lineage and untracked evidence
  during the migration. Establish the official remote and an explicit
  public/private file policy before any publication.

## Plan at 2026-12-04 midday (dated block; supersedes the morning block's priorities)

Two tracks (details in the linked documents; deployment gates unchanged, baselines immutable, no release):
- **Worker A — universal backbone** (`UNIVERSAL_BACKBONE_ROADMAP.md`): U1 H1KV-x (power) → U2 prompt decomposition →
  U3 held-out emphatic (Q5) → U4 Tamil/Hindi donor reuse (probe validation on real Hindi first) → U5 shared-symbol
  realisation probe + clean K2 → U6 probe calibration on native Arabic speech → U7 multi-donor redundancy (Kabyle vs
  Kabyle + Arabic vs many speakers) → U8 speaker-invariant objective only if U7 says data is not enough. U6 / U7 need an
  owner decision on the Arabic corpus.
- **Worker B — stabilisation / integration** (`INTEGRATION_PLAN.md`): finish PX → selectors → CUM3; then frozen shared
  panel; C1 generation factorial (prompt × guidance × head); post-adaptation 2 × 2 (Q2) incl. replay-only head-refit
  test; C2 acoustic candidate (additive delta merge test first, head refit, one realignment with an emphatic held out).
- Milestone C (cumulative acquisition) stays BLOCKED until a corrected adaptation passes the full gate (unchanged).

## State at 2026-12-04 morning (dated block; details `ACQUISITION_PLAYBOOK.md` §6, `EOS_PLAYBOOK.md` §7–8, `NEXT.md`)

Evaluator limits (apply to every line): recogniser content calibrated for cs de en es fr it only (others
exploratory); leakage detectors uncalibrated → lower bounds ("not detected", never "absent"); hidden-state probes
validated on their own language and cells only (Kabyle ħ|h probe does not transfer); contrasts of the 23 original
languages NOT MEASURED; **no listening anywhere**. One training seed per arm.

- **Validated (on the evidence above):** corrected replay removes the backbone damage (G9: adapter −.021 [−.037, −.006],
  replay-only +.007; root cause SUPPORTED); Tamil acquisition kept (ɻ .11 → .81); Kabyle acquisition by the adapter
  (ħ|h .37 → .98, ðˤ .06 → .95, q .16 → .72; table-only barely moves → acquisition); full adaptation gate with frozen
  rule (sha dd3d752c) fails both known-bad references; Kabyle realigned encoder PRESERVED (−.007 [−.025, +.011]);
  clean-conditioning retrain: no measurable conditioning effect on calibrated languages → released UPB-23 NOT replaced.
- **Blocked, and why:** cumulative acquisition (CUM / CUM2) — Tamil full gates INCONCLUSIVE only on 1–2-frame empty
  outputs of short items (AGTA +.0081 [.000, .019] vs .01); Kabyle K1 FAIL (h judged ħ +.23), K2 balanced INCONCLUSIVE
  (h −.02 [−.21, +.17], 22 sentences: low power). Not worked around; gates not weakened.
- **Pending:** KC contrastive arm readout (AGKC); TAE Tamil EOS head refit + frozen full gate; Kabyle access through the
  realigned encoder (KR4r / KR9r); extended independent evaluation sets for low-power cells
  (`overnight/power_and_reconnect.md`); extended clean-conditioning A/B (`overnight/eval_recovery2.md`); STIT commits on
  `integration/2026-12` (EOS calibration dimension, coverage-loss, twin confusion, recipes) awaiting owner review / GO.
- **Next gates:** Tamil — TAE full gate (or an extended short-item set) must PASS completeness; Kabyle — AGKC or an
  extended h cell must PASS 5a; only both PASS (frozen rule, flags carried) unlock a cumulative chain bound to them
  (owner GO given 2026-12-04 for that case). Any cleaned manifest: `stit coverage-loss` before training.

## Canonical direction since 2026-12-03 (supersedes the execution order below)

Full assessment, estimates and designs: `DIRECTION_20261203.md`. Dated results: `NEXT.md`.

**Objective (restored).** One compact shared acoustic backbone trained on purpose to represent the widest practical
range of speech sounds; a compositional phonetic interface (UPB) to access and combine them; context-aware G2P; light
optional language components (profile, embedding, FiLM, adapter) for language-specific realisation (allophones,
stress, rhythm, tone, duration); targeted acquisition when a capability is missing, taught once and tested for reuse;
no full backbone per language. Not "Pocket TTS fine-tuned on more languages".

**Five dimensions, never merged into one PER:** acoustic competence, phonetic access, controllability, acquisition,
generation robustness.

**Two tracks.**
- Track A, worker A: consolidation and release readiness of the current generation (Mixed23 + UPB-23). A1 EOS head
  refit (D1) transferred to Mixed23 / UPB; A2 onset guidance schedule; A3 voice-prompt preparation; A4 regression
  suite; A5 release candidate and model-card corrections (staged only); A6 owner listening. Then remaining research
  by value (guidance distillation on the released encoder first).
- Track B, worker B: next-generation acoustic backbone, starting with direct capability acquisition on Tamil
  retroflexes from immutable Mixed23. B0 probe evaluator; B1 re-read of earlier generations; B2 data; B3 staged arms
  (targeted / ordinary / replay-only / table-only, 2–4 GPU-hours, checkpoints, early stop); B4 readout; B5 released
  UPB encoder on the updated backbone, then minimal adaptation; B6 reuse in other languages and rerun of earlier
  negatives; B7 next capability from the atlas.
- Shared CPU: STIT integration, training-data audit, coverage atlas (inventory / labelled / demonstrated), donor
  language ranking, capability-balanced manifests, independent evaluators.

**Track A, second phase (owner brief 2026-12-03 16:25): remaining generation defects, CPU first.** Defects: prompt
leakage, wrong initial phone, premature or missing content, internal pauses, abnormal duration, voice / text
conditioning interference. Method: existing audio, saved trajectories, model inspection, calibrated STIT diagnostics;
then inexpensive localized corrections in the spirit of the EOS repair (conditioning separation, guidance schedules,
targeted projections, small trainable parts, localized adapters), each tested against matched controls and the
regression gates; nothing assumed to work. First hypothesis under test (A7): text and voice guidance can be
separated at inference because training dropped them independently; the served rule amplifies text and voice jointly
against the null branch, and at the first frame the voice term dominates. GPU work is queued behind running jobs with
a budget and gates. Validated repairs become playbooks (`EOS_PLAYBOOK.md` is the first), new defects become STIT cases.
Official documentation: `docs/upb/` on local branch `docs/upb` (publication-ready, no private detail; not pushed).
The experiment ledger is synchronised from the queue files by `scripts/sync_ledger.py`.

**Track S (shared CPU, mandatory): speech data and evaluation quality infrastructure = `mynah-stit`** (owner brief
2026-12-03 13:40). STIT is model-independent research infrastructure, not an optional utility. Rules:
- Before any substantial training or phonetic experiment: dataset integrity, acoustic quality, IPA labels, speaker
  metadata and train / evaluation separation validated; actual phonetic exposure and effective sampling audited; the
  evaluator shown to measure the intended contrast on independent real speech, with its limits recorded.
- Every newly found dataset defect, generation failure or evaluator weakness becomes a reusable diagnostic or a
  regression case. No new disposable scripts where a STIT module exists.
- CPU-first, cached, resumable, modular; optional GPU backends; structured manifests; automatic tagging;
  non-destructive repair (proposals, never edits); targeted human review instead of blanket listening.
- Existing open-source components are evaluated before writing new ones: VERSA (runner prototype exists), TAPA,
  quality estimators (NISQA, DNSMOS, UTMOS), VAD (Silero), forced alignment, phone recognisers, SSL probes.
- Triage and reliable measurement before filtering; rare phones, legitimate variants and originals are preserved.

**S0 DONE and PUBLISHED 2026-12-03:** GitHub `main` of mynah-stit = ed3e347 (fast-forward from 0014fdf, no force; tag
`v0.1.0` unchanged; verified from a fresh clone: 444 tests pass, `stit capabilities` lists 87 entries, pip install
from `@main` works). Local branch `integration/2026-12` (worktree `mynah-stit-wt-integration`); `release/v0.1.0` already contained `mvp` and both research lines, so the statement below that they were
"never merged" was wrong: they were merged on 2026-11-28 but not used. New commands: `capabilities`, `observe-audio`,
`observe-recognition`, `calibrate-recognition`, `regress`, `align-phones`, `contrast-validate`, `scan`, `atlas`.
Results in `NEXT.md`. Still open: S2 remainder, S4 (queue preflight wiring), calibration of content measures (needs
≥ 20 real references per language), speaker and prompt-leak calibration cells, VAD cross-check of energy estimates.

State found 2026-12-03 (the reason for step S0): STIT work lives on four lines — `mvp`
(integrity, EOS, supervision, gates, phonemes), `release/v0.1.0`, `research/phonetic-roundtrip` (`stit.inventory`:
reference inventory and ORTHOGRAPHY-RULE audit of IPA labels with exposure weights; `prompt_quality`, `ctc_tail`,
`gross`, `tolerance`, `nuclei`, `dsp_features`) and `research/versa-adapter` (`contrast`: validation of an acoustic
cue on real speech with word bootstrap, permutation null, unseen-word and unseen-corpus tests, and paired comparison
on minimal pairs; `calibration` registry; `observation` schema; `suite`; `selftest` fault injection; VERSA runner with
a licence whitelist, cache and memory guard). Several scripts written during the UPB campaign duplicate these.

Steps: **S0** consolidate the research lines into one branch (owner decision: it creates merge commits in the STIT
repo). **S1** express today's cases in the existing formats instead of scripts: Tamil orthography rules for
`stit.inventory` (finds the alveolar-geminate → ʈ label defect); the hidden-state retroflex probe as a `contrast`
validation + `calibration` cells; the Mixed23 exposure atlas through `phonemes` / `inventory` exposure. **S2** move in
what STIT lacks, as modules with fixtures: generated-audio timing and stop flags, utterance-initial phone check by
position, chance-level control, prompt-echo metric, EOS-head trajectory labelling, guidance-schedule probe, voice-prompt
preparation check. **S3** training-audio scan of the Mixed23 corpus (level, SNR, silence, clipping, speech share by
language and source), cached and resumable. **S4** gate: `stit` reports are a required input of every queued training
job (preflight), and of every evaluator used for a claim. Adding STIT as a dependency of the public engine still
needs the owner's GO.

**S5 (owner brief 2026-12-03 15:20): the multilingual CTC ASR already on both lab hosts (1B and 3B checkpoints,
existing inference code) becomes an optional STIT backend** — orthographic transcription, WER / CER, missing content,
repetition, truncation, prompt leakage from prompt and output transcripts, dataset audio / transcript consistency,
CTC alignment where reliable; a 1B → 3B cascade for uncertain cases; batching, caching, configurable model paths,
optional GPU. Reuse the local checkpoints and code, no new download. Calibrated per language on independent real
speech (African languages and Pidgin included; advertised coverage is not validated accuracy). Orthographic ASR stays
separate from acoustic phone recognition: ASR text passed through G2P is never an audio-to-IPA measurement. DONE
and published 2026-12-03 (`main` 5f0a405); calibration cells so far: nine African languages + Tamil at n = 10; prompt
leak has no valid detector yet.

**Segmentation contract (2026-12-03 evening).** Phones are compared and counted under `stit.ipa-seg/1` (lossless:
every modifier stays with its base; equivalences are a declared, named layer in the report header). The project's
`upb_iface.ipa.phone_string` is lossy (52 collapsed contrast groups) and is frozen for reproducing past numbers only.
It never touched the backbone's labels or tokenizer; the encoder keeps the marks as features (weakly for
pharyngealised and dental; prenasalisation misattached; ç and click prefixes correct only from feature version 2).
Past retention conclusions stand (differences move ≤ .01); absolute error rates in languages with many marked phones
were optimistic by up to .14; marked contrasts are not measurable with the phone recogniser.

**Evaluator limits in force (2026-12-03; registry on worker B `regression/stit_integration/`, rules binding for every
readout).**
- The phone recogniser's content measures are calibrated on real read speech only for cs, de, en, es, fr, it
  (`content_missing`), and de, en, es, fr, ha, it (`first_phone_bad`). In every other language PER and first-phone
  rates are an EXPLORATORY diagnostic: usable to compare matched arms, never as evidence of improvement or regression
  on their own, and never as an absolute level.
- Not supported by the recogniser: clicks (not in its vocabulary), ɬ (not emitted on real speech). Not calibrated:
  ʎ, Spanish tap / trill, length, stress, tone.
- Retroflex probes (Tamil, layer fixed in advance): ɖ / d and ɻ / r valid; ʈ / t valid word-medially only; ɭ / l valid
  pooled and word-finally; ɳ / n NOT valid. A calibration whose configuration was chosen on its held-out data is void.
- Prompt-echo metric: no false positives, low sensitivity → echo counts are lower bounds; the gate is UNSUPPORTED.
- Energy "near-silent" flags mark quiet speech, not silence (VAD cross-check); speaker similarity is not calibrated.
- A "no effect" conclusion from an evaluator without a valid calibration cell is not allowed (the Tamil acquisition of
  2026-12-01 was misread this way for two days).

**Tamil evaluation sets.** The corpus repeats sentences across speakers: of 257 speaker-disjoint evaluation rows, 174
share their text with a training row. Readouts therefore report (a) speaker-disjoint, by seen / novel word, and (b) the
strictly text-disjoint subset `run/ta2/ta_eval_text_disjoint.jsonl` (83 rows, 11 speakers; plan `run/ta2_disjoint/`,
55 planned items). Future acquisition sets are split by speaker AND by sentence text at preparation time. Earlier
experiments are kept and re-read, not discarded.

**Research opportunity for track S (owner, 2026-12-03; not a validated solution): prompt-leak detection by local
acoustic-content matching.** Frame-level SSL features (WavLM / XLS-R) of the voice prompt matched against the start of
the generated audio with subsequence DTW; calibrated against same-speaker different-content controls (so that voice
similarity alone does not fire it) and planted-echo positives. Motivation: both existing detectors failed
calibration (phone 3-gram overlap: low sensitivity; ASR text overlap: rejected everywhere).

**BLOCKED since 2026-12-03 20:40 (owner): no cumulative acquisition until one corrected backbone adaptation passes the automatic preservation gate (`regression/preserve_gate.py`: paired per-language content, voice, cap; plus contrast preservation, completeness, prompt leakage and speaker similarity before any promotion).**

**Milestone C: cumulative phonetic acquisition (owner, 2026-12-03 19:40; starts when Tamil and Kabyle are each
validated on their own, with a second seed and the evaluator checks).** Question: can capabilities be added one after
another to one backbone without losing the earlier ones, and what does each addition cost on the text side?
- Arms, all from immutable Mixed23, same data, steps and seeds: `independent` (Mixed23 → Tamil; Mixed23 → Kabyle,
  already run), `sequential` (Mixed23 → Tamil → Kabyle: the Kabyle adapter trained on the merged Tamil backbone, with
  Tamil rows in the replay role), `sequential-reversed` (→ Kabyle → Tamil) if the first shows an order effect,
  `joint` (Tamil + Kabyle rows together) only if sequential loses something; `sequential without Tamil in replay` as
  the forgetting control.
- Readouts, each with its calibrated cells only: Tamil probes after the Kabyle step (retention of an ACQUIRED
  contrast: ɻ) and of the ACCESS contrasts (ɖ, ʈ); Kabyle probes; the 23 original languages (voice, timing flags,
  content where calibrated); encoder compatibility = released encoder, Tamil-realigned encoder and a twice-realigned
  encoder on the cumulative backbone; cost of each incremental realignment in steps (curve at 200 / 400 / 800).
- Reference for degradation (owner, 20:20): every later stage is compared with the ORIGINAL single-step acquisition
  checkpoint of each capability (same items, seeds, probes), not only with the immediately preceding stage; reported
  per stage: target rate, twin-phone confusion (twin judged as the marked member and the reverse), and cumulative
  forgetting = original − current, for acquired and for access contrasts and for the 23 languages.
- Gates: no arm is read before its evaluator cells are validated on real speech; retention of an earlier acquired
  contrast below 80 % of its single-step value = FAIL for that arm; any FAIL / long-trail / empty regression on the 23
  languages blocks.
- Budget (estimate from the Tamil and Kabyle timings): about 40 min per adapter stage, 16 min per realignment, 20–30
  min per readout; the sequential + control + readouts ≈ 3 GPU-hours on one machine.
- Access first (owner, same brief): before any backbone stage for a new sound, run the access-only route on the
  UNMODIFIED backbone (table-only, then the encoder realigned to that table; or the encoder alone with the flow loss)
  and adapt the backbone only for what stays below the real-speech rate. Being tested on Tamil (`B7-*`).
- Guidance selection: the final inference rule is chosen on a JOINT table (first phone by position, echo,
  completeness / EOS, speaker similarity, normal sentences), never on one measure.

**Three levels of phonetic coverage (owner, 2026-12-03 19:15; for STIT and the future backbone), never merged:**
(a) symbolic label exposure (the symbol is in the training labels); (b) verified acoustic exposure (independent
evidence that the recordings behind those labels contain the sound); (c) controllable generative capability (the model
produces it on request, measured by a calibrated evaluator). Examples that separate them: Korean `q` (30k label
tokens, probably not a uvular: (a) without (b)); the retroflex lateral ɭ (no label, no token, yet generated in 63–81 %
of cases: (c) without (a)); Tamil ɻ after adaptation ((c) through the adapter's table, not through the frozen encoder
until realigned). Permanent cases to verify before any global correction: the Korean `q` label, and the project
segmenter dropping the pharyngealisation mark (and possibly other modifiers).

**Classification of open work.**
- Release blockers: A1–A6.
- High value on the current backbone: guidance distillation on the released encoder; feature version 2 readout;
  L3 variance seeds (running).
- Direct acquisition: B0–B7.
- Data / STIT: prompt and output audit, timing flags, evaluator validity, onset-by-position check, echo metric, probe
  calibration, exposure atlas, training-audio scan.
- Better on a stronger backbone: more transfer seeds, controllability beyond K2, language-realisation component
  (Neon D4 / DeepSeek E-LANG), clicks / ejectives / tone, multi-teacher consolidation, meta-training, grafting.
- Speculative, low priority: gradient-conflict analysis, monotonic attention prior, occupancy contract, re-keying.

**Gates.** No public change, no reconstruction campaign and no long backbone run without the owner's review of: the
release candidate + listening (track A), the Tamil readout B4 and the training-audio scan (path A evolution vs path B
reconstruction; small comparison designed in `DIRECTION_20261203.md` section 8). Existing public artifacts stay
reproducible; Mixed23 and released encoders are immutable.

Status before 2026-12-03: active recovery campaign after the independent Fable retrospective.
The old C01–C30 sequence is historical evidence, not the current execution
order. Immutable Mixed23 parent: SHA `08d0698a...840d7e`; tokenizer SHA
`d2acc81a...1f7d66`.

The verified reference serving configuration is recorded in
`artifacts/campaign_20261130/serving_reference.json` and is taken from the
actual completed P1 retention result, not inferred from `model.yaml`:
`PhonemeBatchTTS`, bare IPA/no terminal period, temperature `0.3`, CFG `2.0`,
EOS threshold `-1.0`, countdown `1`, one flow step, 375-frame cap and a
5-second voice prompt. Every new free-running result must record this config
or an explicit override.

## Recovery campaign R0–R4

The audit changes the dependency graph. P1 is a bounded positive for canonical
segment interfaces; P4 local-contrast is a bounded preservation negative at
the tested strength; the old P5a values and C24 interpretation are withdrawn.
The two GPU tracks are independent and representation work is not blocked on
R0.

1. **R0 — establish measurable deficits.** Use the recovered P1 phone-
   competence table as the four-language baseline, then evaluate fresh base
   generations in 6–8 languages including coverage outside the base model's
   training set. Add calibrated acoustic measures for Spanish tap/trill and
   Italian length, with real-speech calibration first. Stop if no phone has
   excess error ≥0.15 on ≥30 tokens and is confirmed by listening; do not run
   acquisition without a target.
2. **R1 — acquisition.** For the top R0 phone, matched replay, rank-16 LoRA
   on all layers plus table, and table-only controls; real speech, 5k steps,
   batch 8, flow+EOS. Evaluate with the corrected scorer, acoustics and blind
   listening. Continue only if the full arm halves excess error without
   collateral PER >+0.02 or cap events; otherwise diagnose data/evaluator.
3. **R2 — transfer.** Test the successful R1 arm on novel words, held-out
   readers and one language not used for training. A gain must transfer within
   30% of seen-word/reader gain to count as a phone capability.
4. **R3 — representation.** Independently run Neon Exp2's matched
   `contextual_factorized`, `contextual_atomic_only` and
   `contextual_shuffled_features` arms. Use the corrected wrong-text-scaled
   latent metric and free-running per-language/per-contrast measures on a
   held-out phone. Layers 3–8 are a hypothesis from the corrected P5a, not a
   result; no old P5a/P5b claim survives.
5. **R4 — voice-prompt interference.** Run the fixed Neon Exp3b diagnostic
   with at least three consented voices per target language, native and
   cross-lingual. Test prompt scrambling against phone error and speaker
   similarity; drop the resampler direction if the prompt has no causal effect.

R0's wider generation and calibration can feed R1; R3 and R4 may proceed in
parallel. Existing Neon blueprint, DeepSeek matched arms and Fable/P3
alternatives remain conditional follow-ups, not simultaneous campaigns.

## Standing controls

Use the corrected recognition scorer with validity split by language and
contrast. A failed calibration invalidates only its cell. Preserve paired
audio, recover Omni WER/CER and acoustic measures where valid, and keep the
18-clip blinded Italian P1 set for human ratings. No endpoint battery,
attention audit, interface migration, or diagnostic is repeated unless it
resolves a named blocker and contains its null/control.

## Workstreams

- Worker A: Pocket timeline conditioning, explicit occupancy/progress,
  local preservation/EOS controls. Results must remain under the worker-A
  directory.
- Worker B: factorized phonetic acquisition laboratory, positive control,
  then one held-out composition test. Results must remain under worker-B.
- Coordinator: shared evaluator contract, hashes, matched denominators, GPU
  ledger, cross-worker comparison and consolidation.

## Gates

1. Preflight GPU/storage/runtime and immutable hashes: PASS on both DGX.
2. No new run may modify `hf_v3`, tokenizer or release worktrees.
3. A waveform/latent change is exploratory until independently calibrated;
   promotion requires local contrast evidence plus neighboring-content, EOS and
   held-out checks.
4. Every run records seed, parent hash, data manifest/hash, trainable parameter
   count, effective steps, GPU time, peak VRAM, output denominator and failures.

## Historical queue and completed campaign

The entries below preserve the original queue and its interpretations. Their
`[next]` labels are historical and are superseded by the R0→A→B→C→D→E control
plane above; no new run is implied by this list.

- [done/exploratory] Worker A: contextual Pocket timeline intervention; altered
  trajectories but failed duration/preservation stability.
- [done/exploratory] Worker B: cross-speaker factorized mini-lab; weak
  generalization and no calibrated promotion.
- [done/exploratory] Worker B: same-speaker diagnostic; improved latent error,
  confirming speaker variation as a confound rather than phonetic success.
- [done/exploratory] Worker B: matched 2x2 atomic/factorized ×
  speaker-conditioned/unconditioned mini-lab; explicit speaker factor reduced
  held-out latent error, but decoded short/long controls had identical length
  and no phonetic promotion.
- [done/negative] Worker A: free-running evaluation of EOS-aware timeline arms.
- [done/inconclusive] Coordinator: decoded-audio audit, held-out base-vowel
  quantity composition, speaker-disjoint transfer and synthetic-intervention
  distribution checks are recorded as C06–C08; no promotion followed.
- [next] Worker B: select a new capability only after defining a real-speech
  evaluator and decoded control that preserve neighboring content; do not
  escalate latent loss alone.
- [done/diagnostic] Worker B: CTC posterior calibration on Spanish `r`/`ɾ`.
  Exact aligned-frame AUC was 0.75 (8 `r`, 46 `ɾ`), but local-window AUC
  dropped to 0.639 and 83.3% of spans were one frame; labels remain
  transcript-derived forced-alignment labels. This is not a promotion metric.
- [next] Worker B: choose a contrast with independently inspectable acoustic
  evidence or prepare blind native comparisons; do not escalate Spanish `r`
  on the current one-frame CTC proxy.
- [done/negative] A01 terminal-EOS and A02 EOS-preservation controls: neither
  achieved local quantity control; do not spend further steps on EOS loss alone.
- [done/inconclusive] A03 matched flow-only control: target teacher-forced
  losses decreased, but free-running durations remained unstable and global;
  EOS-aware terms were not the sole source of the drift.
- [done/inconclusive] A06 later flow-hidden injection after `cond_embed`:
  causal and lower-parameter than A03, but free-running duration ordering still
  failed. Do not promote hidden-space trajectory changes as phonetic control.
- [done/inconclusive] A07 causal current-state controller with elementary
  recurrent memory: JVP-compatible and timestamp-free at inference, but still
  unstable across seeds. GRUCell was rejected operationally because fused
  forward-mode AD is unsupported on GB10; the replacement recurrence is saved.
- [done/exploratory] B04 Spanish/Italian microcorpus baseline and blind
  material: 40/40 generations; current CTC calibration remains too weak for
  promotion.
- [done/inconclusive] B03 held-out `h`-context composition: contextual inputs
  improved global MSE but worsened the held-out target metric; no transfer
  claim.
- [next] B05 select a second capability only after defining a real-speech
  calibration/control, rather than optimizing another latent proxy.
- [done/inconclusive] B05 CTC-span Spanish `r` pilot: alignment enabled the
  run, but short-span target aggregation and calibration were insufficient for
  a repair claim.
- [done/diagnostic] B06 repaired empty-target aggregation and re-evaluated B05;
  the target flow loss is finite, while generated CTC remains forced-label
  evidence only.
- [next] B07 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/diagnostic] B07 CTC posterior separation calibration: moderate exact
  separation but weak locality/independence; no Spanish-r promotion.
- [next] B08 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/negative] B08 audit of the existing Italian quantity path: the six
  `kː`/`tː` CTC target spans were all one frame, so this microcorpus cannot
  supply independent duration supervision or promotion evidence.
- [done/negative] B09 Allosaurus IPA calibration on 169 annotated Beja targets:
  the recognizer executed, but its decoded vowel duration gave AUC 0.523
  (123 valid targets), so it is not a promotion evaluator.
- [next] Worker A: only after a usable positive control, compare an EOS/local
  preservation-conditioned timeline; do not repeat static residual or
  unregularized occupancy runs.
- [active] Coordinator: generated-speech evaluator, hashes, matched
  denominators, GPU ledger and consolidated blind material.

Queue manifests: `queues/dgx1.json` and `queues/dgx2.json`. Entries are
dependency-aware; a pending entry is not claimed as executed until its command,
artifacts and evaluation record exist in `EXPERIMENTS.jsonl`.

## Persistent execution infrastructure (active)

The canonical branch contains `scripts/queue_worker.py` and
`scripts/runtime_collector.py`. The persistent manifests configure 12 DGX1
entries and 11 DGX2 entries. Workers run independently in tmux, preserve
historical entries, progress pending entries after PASS/FAIL/INCONCLUSIVE
results, and write per-run provenance, logs, result hashes, resource snapshots,
timeouts and checkpoints. DGX1's collector best-effort merges both ledgers into
one shared JSONL snapshot. This infrastructure status is not an experiment
promotion claim.

## Original scientific objective

Determine whether a compact shared multilingual Pocket-TTS acoustic backbone
can acquire, expose and selectively repair reusable phonetic capabilities
through explicit phonetic identity, language realization and context, without
duplicating a full model per language. The desired UPB endpoint is one shared
backbone with cheap composable capability/language packs, controllable IPA
realization, minimal interference, incremental onboarding from 21 to N
languages, and streaming/mixed-language serving. WER/CER are supplementary;
phonetic claims require independent acoustic or blind/native evidence.

## Completed work consolidated for handoff

- Vast Phases 1–9 established the official Mixed23 loader/training lifecycle,
  direct IPA/tokenizer audits, selective lookup/residual/factorized steering,
  DoReCo supervision, Mimi codec oracles, local-loss tests, LoRA diagnostics,
  dynamic per-frame/oracle conditioning, explicit timeline conditioning and
  XLSR/Allosaurus calibration attempts. See `FINDINGS.md` and
  `EXPERIMENTS.md`; source is committed under `scripts/vast_phase1_9/`.
- Distributed matched controls A01–A12 and B01–B11 are preserved with queue and
  runtime provenance. The queue workers and collector are live but idle; no
  claim of completed phonetic promotion follows from their status.
- The strongest candidate is text-derived explicit timeline conditioning
  (Phase 8 atomic arm), but Phase 9 residual preservation was negative and the
  candidate remains exploratory.

## Prioritized open TODOs for the next session

- [x] Run the evaluator/counterfactual gate on the migrated Beja data. The
  fixed-window and counterfactual controls are inconclusive; C03's ratio
  signal is exploratory only.
- [x] Recover the full phone-span manifest and rerun the counterfactual gate with
   a real non-target-phone control and explicit failure denominator. C04 recovered
   7,980 spans with 104/104 non-target pairs, but local/global responses remained
   inseparable; this does not promote the evaluator.
- [x] Add a duration-neutral synthetic locality positive control. C05 separates
   target from non-target edits with exact total-duration preservation; natural
   and generated-speech calibration remain open.
- [x] Independently audit the historical mini-lab decoded controls. C06 records
   target-window differences and neighboring-context changes without promoting
   them as local quantity realization.
- [x] Run a held-out natural-speech composition probe across five base vowels.
   C07 keeps factorized quantity coding viable as a pooled hypothesis, but
   speaker-disjoint transfer is mixed and decoded/free-running compositionality
   remains unestablished.
- [x] Compare controlled interventions with natural acoustic distributions. C08
   rejects the current resampling edit as validated training supervision while
   retaining it as an evaluator sensitivity control.
- [x] Test a pitch-preserving duration-neutral intervention. C09 reduces
   non-duration artifacts but fails the local duration control; controlled
   supervision remains diagnostic only.
- [x] Independently audit the preserved Phase 9 decoded battery. C10 finds no
   stable target-local waveform change despite prior latent/trajectory effects.
- [x] Generate a fresh immutable-endpoint quantity battery with public voice
  controls. C11 reproduces 64 decoded pairs, but the independent CTC localizer
  collapses every target to one frame; no generated-speech promotion follows.
- [x] Run an isolated quantity ceiling control. C12 finds a CTC token margin
  without a corresponding forced-span or decoded-duration effect; this keeps
  localizer development viable but does not establish acoustic realization.
- [x] Calibrate the CTC quantity margin on real and Mimi-reconstructed Beja
  speech. C13 passes the classification control with speaker-disjoint AUCs,
  but generated local duration and preservation remain unverified.
- [x] Calibrate a temporal CTC-feature localizer on real/codec spans and apply
  it to generated files. C14 passes in-domain frame AUC but produces multiple,
  non-quantity-selective generated runs; the generated gate remains open.
- [x] Run a generated-domain Mimi intervention positive control. C15 shows
  exact 80-ms local edits with zero prefix error and measurable suffix effects;
  this validates waveform sensitivity but not phonetic realization.
- [x] Apply the calibrated temporal localizer to the generated-domain codec
  control. C16 does not cleanly distinguish the known target/control windows;
  the arbitrary duplication is not a phonetic label, so generated quantity
  localization remains unvalidated.
- [x] Calibrate and run an independent stop-voicing endpoint diagnostic. C17
  gives a promising /d/ versus /t/ score shift with near-preserved neighbors,
  but all generated target spans are one CTC frame and duration shifts remain;
  no local phonetic promotion follows.
- [x] Run stop-voicing specificity controls across non-stops and a held-out
  place contrast. C18 finds non-stop energy confounding and no reliable
  `/ɡ/-/k/` transfer; do not promote the C17 score as reusable voicing.
- [x] Run a matched factorized-versus-atomic stop composition probe. C19
  favors factorized place+voicing coding in pooled held-out natural features,
  but speaker-disjoint transfer is mixed and decoded composition remains open.
- [x] Audit matched generated `/t/-/d/` counterfactual locality without oracle
  timestamps. C20 finds broad/nonlocal differences, so the C17 center-window
  shift is not a promotion signal.
- [x] Train and apply a timestamp-free natural/codec stop localizer. C21 has
  strong in-domain AUC but selects generated onset-like regions rather than
  targets; do not tune it on generated outputs or promote this route.
- [x] Test an independent vowel spectral-quality capability. C22 separates
  `/i/` from `/a/` strongly but fails the timestamp-free locality and neighbor
  preservation audit; treat it as property measurement only.
- [x] Capture matched generated flow hidden trajectories and EOS decisions.
  C23 finds broad hidden divergence rather than a compact target-local state;
  use this to guide alignment design, not as phonetic evidence.
- [x] Audit generated-frame causal attention to the requested text token.
  C24 finds low, early-peaking all-layer attention with no compact target-local
  alignment; do not treat token attention as a phonetic localizer.
- [x] Run matched native leave-one-token-out causal ablations. C25 finds only
  marginally greater target-ablation concentration than context ablations, with
  broad peaks and EOS/frame-count changes; do not promote token influence as
  generated-state alignment.
- [x] Test a timestamp-free vowel frame localizer. C26 retains natural/codec
  vowel-quality classification but has weak vowel-presence localization and no
  median generated occupancy; do not promote it as a generated localizer.
- [x] Run a decoded miniature composition test with held-out `/d/` and `/ɡ/`.
  C27 is positive and reproducible across two seeds: factorized place+voicing
  produces target-local decoded counterfactual deltas while atomic controls do
  not. Keep it bounded to oracle timelines; free-running transfer and full
  neighboring preservation remain open.
- [x] Remove oracle timing from the miniature composition test. C28 uses a
  text-only duration predictor and retains the factorized decoded effect, but
  the phone sequence is still front-end supplied; Pocket end-to-end generation
  and language transfer remain open.
- [x] Audit waveform preservation for the no-oracle miniature counterfactual.
  C29 finds target-window effects larger than outside effects but substantial
  outside changes; full neighboring preservation remains an explicit gate.
- [x] Test a framewise factorized locality ablation on held-out `/d/`. C30
  reduces outside leakage while retaining the decoded effect, but leakage is
  nonzero and `/ɡ/` validation remains pending.
- [ ] Establish a robust generated-speech evaluator for at least one capability,
   preferably using speaker-disjoint real/codec calibration plus independent
   local acoustic measures. Keep the XLSR/Allosaurus limitations explicit.
- [ ] Reproduce the Phase 8 atomic timeline battery only after fixing evaluator
   localization and global duration/EOS confounds; include neighboring-phone,
   speaker, context, seed and completeness controls.
- [ ] Replace the failed transcript-forced, natural/codec-only and simple
   text-attention and token-ablation localizers with blind/native comparison or a validated
   generated-state alignment, then repeat C17 with explicit onset/closure and
   EOS controls before treating the voicing signal as learned local realization.
- [ ] If a positive free-running signal survives those controls, test a genuinely
   different preservation/objective mechanism or generated-state alignment;
   do not repeat static residual/gain sweeps or the rejected norm penalty.
- [ ] Integrate the C27/C28 factorized mechanism with a learned phone sequence,
   progress and EOS path, then test an excluded phone/context and donor-only
   cross-language transfer. A route change or latent MSE change is insufficient.
- [ ] If resuming, run the matched `/ɡ/` framewise ablation and a full
   neighboring-content audit before changing the miniature architecture.
- [ ] Decide whether the factorized representation is worth promotion only after
   an acoustic capability is verified. Preserve disabled-path parity and
   serving/streaming measurements.
- [ ] Keep the 21-to-N onboarding procedure scoped to frontend, reusable
   capability, language correction and genuinely missing-capability stages;
   do not claim inventory/tokenizer coverage as acoustic competence.
- [ ] Before each GPU run, add a hypothesis, matched controls, budget and exact
   artifact path to the registry. Update `STATE.md`, `NEXT.md` and this plan
   after completion or failure.

## Execution correction — 2026-11-30

Serving-regime recovery and interface learning are concurrent tracks. A23
supplies the exact historical generic control and A24 supplies the missing
guided CFG/EOS cell. B19/B20 proceed independently: B20 preserves the shared
backbone, compares zero-initialized atomic and factorized residual interfaces,
and uses a masked terminal frame for positive EOS supervision. Teacher-forced
loss is only a learning diagnostic; follow-up free-running, preservation,
held-out and cross-language tests remain mandatory.

The implementation correction is now explicit: B24/B26 used existing tokenizer
spans and remain smoke diagnostics. B30 is the first actual simultaneous
canonical-segment interface. Its contract fixes ASCII/IPA `g`, NFC, tone
identity and boundary leakage, and serializes the learned vocabularies. The
independent prompt-row correction is required for subsequent training; B30
predates that correction. B28's pre-update ID failure
and A25's post-generation serialization failure remain infrastructure records,
not scientific negatives.

## External executable packages — integrated execution policy

DeepSeek, Fable and Neon packages are now READY and have been independently
inspected. DeepSeek's shared vocabulary/data/check suite and B1 re-key ratio
are preferred for compact diagnostic controls; Fable P1 remains the stronger
serialized migration contract and real Pocket dry-run reference; Neon Exp1 is
the primary capability-access oracle, while Neon Exp2 is retained as the
contextual non-linear factorized competitor. Their CPU tests are
implementation evidence only.

Run two owned workstreams concurrently: DGX1 runs the corrected historical
guided capability oracle and only its justified on-policy follow-up; DGX2 runs
the cheapest valid representation diagnostic, then one selected migration or
contextual-composition arm. Every external package must record checkpoint,
tokenizer, Pocket checkout, decoder settings, manifest hashes, prompt
provenance and device/gradient checks. Classify package failures as
infrastructure or implementation before scientific interpretation.

The first DeepSeek B1 data track uses verified DoReCo `eng` and `bej` speakers,
speaker-disjoint train/test rows and <=50-token segment sequences. It is a
bounded two-language re-key diagnostic because the current laboratory corpus
does not provide four verified languages with independent speaker metadata.
FLEURS' first TSV field is excluded as speaker identity after conflicting
gender metadata was observed. No package may silently restore that metadata or
use same-text prompts.

## 2026-12-04 ≈16:30 UTC — owner follow-up directions (binding; executed as capacity frees)

1. **C-MERGE: cumulative acoustic capabilities** (RESEARCH_ONLY_EOS_LIMITED, ids CMERGE-*, DGX2).
   - First: an additive Tamil + Kabyle (KC) delta merge on the exact common backbone.
   - Readout:
     - retention of both languages' acquisitions;
     - multilingual preservation;
     - plain / marked confusion;
     - EOS;
     - cross-voice access;
     - per-layer delta norms, alignment and interference.
   - If naive addition fails or is partial, run the pre-registered ladder:
     - (a) per-delta coefficients (dev-chosen, held-out confirmed);
     - (b) selective layer-wise / conflict-aware merge;
     - (c) a short consolidation fine-tune on clean balanced replay;
     - (d) encoder realignment after the merge.
   - A naive-addition failure never rejects the merging hypothesis.
2. **P-DOSE: parametric compositional control** (DGX1 lane 2, after VI-B).
   - Classify the dose response as monotonic, thresholded or flat, and check context dependence.
   - Measure selectivity against the untreated neighbour and wrong-position / shuffled edits.
   - Use paired seeds and prompts, CPU acoustic measures (F2 / centroid) and neighbour preservation.
   - If selective, replicate on other features that have a calibrated instrument (voicing, retroflexion, aspiration,
     labialization, length).
   - Then: feature-consistency / contrastive training, or distilling interventions, at no extra AR serving cost.
3. **Voice-invariant access** (VI-A, VI-B, V-NAT).
   - If a useful intervention is found:
     - (a) an inference-time diagnostic;
     - (b) distillation into the backbone;
     - (c) learning it through the UPB encoder or a compact fixed-length voice resampler.
   - If they fail: alternative conditioning mechanisms (pooled speaker latents, resampler, text-conditioned access).
     Voice dependence is never declared intrinsic.
4. **Integrated UPB alpha/beta candidate**: a separate workstream, INTEGRATION_PLAN C1 then C2.
   - Combine:
     - clean encoder training;
     - prompt preparation;
     - guidance;
     - EOS repair (F / R / RF once gated);
     - validated acquisition improvements.
   - Measure interactions with a factorial, not only individual gains.
   - Deliver an integrated experimental checkpoint / config plus a blind comparative listening pack vs the public
     release. Research-only capabilities stay excluded where unqualified.
   - Scheduled on DGX2 once U7S2 / C-MERGE free it. The frozen panel and listening-pack sampling are prepared on CPU
     beforehand.
5. **Continuity rules:**
   - every queued job records its dependencies, controls, GPU cost and decision rule;
   - CPU preflights run while the GPUs are busy;
   - justified follow-ups are auto-scheduled;
   - partial positives and alternative hypotheses are preserved;
   - an incremental Sol xhigh review runs at each decision point, mandatory before abandoning a mechanism;
   - deployment gates stay unchanged;
   - scientific and release conclusions stay separate.

## 2026-12-04 evening — G2P / phonetic frontend direction (owner, binding)

**Goal:** an open, independent, commercially usable G2P and phonetic frontend. One shared engine with modular
language packs. Reusable outside Pocket TTS and UPB, including for phonetic ASR.

**Licences and provenance**
- MIT for our engine, rules and tables; CC0 / CC BY for suitable phonetic data.
- Permissive third-party resources are allowed, keeping their own licence and attribution. Licences are verified per
  file.
- Restricted tables are never copied, and nothing third-party is relabelled as ours.
- Provenance is kept per language. Historical checkpoint lineage stays truthful.

**Engine**
- Contextual rules, digraphs, exceptions, morphology hooks and optional lexica.
- Preserve the UPB distinctions: secondary articulation, clicks, implosives, ejectives, aspiration, quantity,
  stress, tone.
- Explicit ambiguity markers instead of invented phonetics.
- Feature-v2 compatibility, with a collision audit.
- Never optimise for agreement with old labels or espeak-ng.

**Validation**
- STIT-first.
- Separate structural validity, phonological correctness, acoustic validation and training effectiveness.
- Maturity per language: experimental → structurally validated → phonologically reviewed → acoustically validated →
  training validated.
- Research does not wait for full coverage.

**Execution**
1. Finish the nine African tables plus the Kabyle and Arabic corrections (agent running, CPU).
2. Matched smoke tests: generation, then a twin micro-training.
3. Reuse the eight untrained tables.
4. Sol follow-up (`reviews/20261204_g2p_coverage2/`): effort reduction via family inheritance and permissive
   resources, a first batch of 16–20 strategic donor languages, and the engine design.

No long infrastructure detour. The GPU research continues in parallel. Changes stay local until the owner approves a
push.

## 2026-12-10 — corrected campaign
Plan of record: `CORRECTED_CAMPAIGN.md` (stages C0-C6, gates G0-G5, 26 GPU-hour ceiling). Release and readout eligibility: audit ledger (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`). Live state: `STATE.md` top section; order of work: `NEXT.md` last entry.
