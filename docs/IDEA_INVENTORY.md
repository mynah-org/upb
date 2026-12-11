# UPB — Idea inventory (2026-12-04)

This merges the two independent audits:
- `reviews/20261204/sol/IDEA_AUDIT.tsv`: 76 rows;
- `reviews/20261204/opus/IDEA_AUDIT.tsv`: 52 rows.

The coordinator's checks are in `reviews/20261204/CROSS_REVIEW.md`. Where the audits disagree, the stricter category
is used.

Sources of the ideas:
- Neon: `~/upb-independent-reviews/NEON_*`, `neon-experiments/`;
- DeepSeek: `DEEPSEEK_*`, `deepseek-experiments/`;
- Fable: `FABLE_*`, `fable-*`;
- the campaign's own notes (C).

Rule: a negative obtained under a defect does not count as a rejection. The defects are:
- the unguided generic path;
- window-of-target prompts;
- the blind Tamil recogniser;
- EOS supervision off;
- defective replay rows.

Path prefixes: `EA/` = worker A `regression/night/`; `EB/` = worker B `regression/night/`.

## Validated (for the specific claim named)

| idea | source | evidence |
|---|---|---|
| Contextual factorised phonetic encoder on a frozen backbone, with shuffled / atomic controls | Neon H2, Fable E5 | `EA/Rx_summary.txt`; `REPORT_20261201.md` |
| Acquisition needs backbone capacity: LoRA + table vs table-only vs replay-only | Fable P4 / R1 | `EB/acquisition_costs.txt` |
| Contrastive margin, true text vs twin-swapped text (KC) — h/ħ only | C (conditional continuation) | `EB/adapt_gate_KC-…txt` |
| Encoder realignment restores access on an adapted backbone (trained phones only) | C | `EA/KR4_kab_realign.txt` |
| Voice-prompt speech window + safe gain | C | `REPORT_20261201.md` §6; `run/prompt_test` |
| Clean-conditioning encoder retrain: no effect on calibrated languages | C | `EA/E4b_clean_vs_ovlctl.txt` |
| Codec reconstruction as the evaluator ceiling | C | `FINDINGS.md` |

## Partially validated

| idea | source | what is missing |
|---|---|---|
| Compositional holdout (phone absent from encoder training) | Fable E8, DeepSeek E10 | held-out *feature never active* (Q5); only existing backbone sounds so far |
| EOS head refit on free-running states | Fable / C, D1 | post-adaptation evaluation (TAE2 / PX); 3–5 % short empties remain |
| Two-branch text guidance (tv) / 2×4→3 schedule | Neon U1, C | not on adapted backbones (Q2); echo non-inferiority |
| Negative / contrastive phonetic CFG | Neon Road A | effect sizes on calibrated cells only |
| Guidance distillation (G7, ɲ) | Neon Road C | clean training prompts; extension |
| Causal feature directions at layers 4–6 (P5C3 steering) | DeepSeek E3, C | full table DOCUMENTED-ONLY; free-running confirmation |
| Prompt = target replay rows as the cause of preservation damage | C | **one cause only**: replay-only still fails completeness / content |
| Stage-U phoneme-aware exposure weighting (Czech ř) | Fable, DeepSeek E8 | never replicated |
| Phonetic coverage atlas | C (DIRECTION §6), Neon §9 | only layer 2 (labels) exists; the q label defect |
| H1 2×2 tag vs voice | C | floor-controlled effect INCONCLUSIVE (H1KV); evaluator on host voices |

## Implemented but not adequately evaluated

| idea | source | next |
|---|---|---|
| Kabyle exposure balancing (h rows ×3, K2) | C | LOW_POWER; superseded by KC for the twin |
| Cumulative acquisition (CUM3 seqR / joint / seqN) | C | queued on worker B, conditional on PX |
| Per-head attention alignment as localiser / training instrument | Neon, Fable×Neon | validate against forced alignment |
| Interface re-keying packages (B1 rekey), occupancy contract, pooled feature directions | DeepSeek pkgA / pkgB | packages exist; never run to a decision |
| Mixed-segmentation migration without a table reset (B37 / B39 / B45) | Fable×Neon | INCONCLUSIVE recovery |
| Explicit language-realisation embedding with dropout | Neon E_lang (code only) | see the next table; motivation changed after H1 |
| PX extended power sets | C | running |

## Tested with invalid or insufficient methodology (re-test before citing)

| idea | defect | re-test |
|---|---|---|
| **K2 controllability: "the language prior overrides the requested symbol"** | all prompts were windows of the unedited recording | clean prompts + DeepSeek E2 shared-symbol probe |
| **Cross-lingual reuse of single-donor phones (H1)** | host positives never calibrated; probe biased by voice (H1KV) | calibrate on real native speech of hosts with the phone (Arabic q / ħ); H1KV-x power |
| Voice-prefix accent disentanglement (Neon H5 / exp3b) | early prompt contract and evaluator | X2 prompt decomposition (scrambled prompt) |
| Selected-rollout distillation (G2) | biased prompt contract | only after on-policy controls |
| Tamil retroflex via UPB / steering on unmodified Mixed23 | blind recogniser | void as a negative; probes exist now |
| Frame timeline / residual controllers for quantity | generic path, no guidance | only with a valid length instrument |
| Palatal-coverage curriculum for ɲ (B1) | overlapping prompts | low priority |
| Beja quantity | no valid length instrument | blocked on instrument |
| Velocity-space guidance / EOS-decoupled guidance | unguided path | low priority |
| Full-backbone tiny-set overfit ceiling | protocol | low priority |
| Balanced Kabyle replay (K2) as a twin fix | LOW_POWER | superseded by KC |
| Clean-conditioning builder (prompt = start, target = rest) | loses hours (rw −74 %) | rebuild with independent same-speaker prompts |

## Tested and genuinely rejected (narrow)

- Feature-analogy loss on the factorised table (P5b).
- Access-first realignment on unmodified Mixed23 for an absent phone (B7). A phone the backbone lacks cannot be
  reached by the interface.
- Static residual / per-frame timeline / norm-penalty gain sweeps (legacy A / C series).
- Timestamp-free CTC phone localiser.

## Never tested — ranked for the universal-backbone goal (not for language count)

| rank | idea | source | why now |
|---|---|---|---|
| 1 | **Speaker vs language disentanglement in acquisition**: X2 prompt decomposition, then cross-speaker margin / prompt dropout | Neon H5 / D4, Fable E6-B, DeepSeek 7.4 | H1 + H1KV put the binding in the voice prompt |
| 2 | **Held-out untrained feature composition** (Q5 / X6: realign without sˤ, test via the `pharyngealized` column) | DeepSeek E10, Fable E8 | the only test of "compositional interface" vs memorisation; ~45 GPU-min |
| 3 | **Multi-donor same-feature acquisition** (X4: Kabyle vs Kabyle + Arabic vs Kabyle with many speakers) | Neon D3, DeepSeek E-XFER, C Q1 | the decisive causal test of "variety with redundancy" |
| 4 | **DeepSeek E2 shared-symbol realisation probe** + clean-prompt K2 | DeepSeek E2 | zero training; does the same symbol sound different per language? |
| 5 | **Task-vector anatomy, merge of the Tamil + Kabyle deltas** | DeepSeek E7 | CPU + inference; cheapest "teach once, add" test |
| 6 | **Init × input 2×2** (English 24L vs Mixed23 × pieces vs factorised) | Fable E7 | the matched design behind extend-vs-rebuild |
| 7 | Shared-noise minimal-pair batching (generalised KC to every twin) | Neon 6.4 | natural acquisition objective |
| 8 | Activation patching / interchange interventions to localise contrasts | DeepSeek E3a | mechanism of binding (which layers carry the voice gate) |
| 9 | Donor set-cover over a three-layer atlas | Neon §9, C | needs layers 1 and 3 + one segmenter |
| 10 | Keep the speaker projection / early voice-sensitive layers frozen during acquisition | C (NEXT) | cheap variant of rank 1 |
| — | Duration-explicit NAR student, interleaved phone tokens, sub-frame conditioning, latent editor, higher-rate codec, SAE dictionary, meta-training for onboarding, REPA / SSL auxiliary, CFG distillation into one branch | DeepSeek, Fable, Neon | diagnostic only once the cheaper tests locate a bottleneck |

## Superseded

- Articulatory (SPARC) / SSL auxiliary grounding, as first proposed: superseded by feature-encoder distillation.
- Alignment-gated capability packs: superseded by LoRA + realignment.
- Encoder transfer to unseen languages (lolo5 / no-Bantu) as evidence of composition: the shuffled control transfers
  equally.

## Update 2026-12-04 afternoon — what the parked negatives actually reject

Source: the independent review, `reviews/20261204_independent/` (MISSED_OPPORTUNITIES.tsv) and its cross-review.

| idea | rejected scope | status now |
|---|---|---|
| Voice-independent access (formerly "accent disentanglement") | the earlier **evaluation** (contaminated prompts) | **reopened**: V-NAT, VI-A / VI-B running |
| Feature analogies / local contrast margins | the tested table mapping (**implementation**); P4 margin strength in Spanish (**configuration**) | **reopened** via V0 → P-DOSE, then P-COMP |
| Access-first (table / realign only) | one simple **configuration** for Tamil ɻ | per-contrast ladder (table → realign → adapter → replay-only) |
| Multilingual EOS refit | one refit **regime** (TAE2 prompt-path mismatch) | ER F / R / RF running; E-POL later |
| Guided-rollout distillation | **implementation** under contamination and recipe drift | parked until a verified guided win (G7 /ɲ/ pilot) |
| Interface re-keying / bundled modifiers (B1, P3b, B24/B25) | **implementation / measurement** failures | parked; needs ID parity and an occupancy audit first |
| Duration-explicit / sub-frame models | bounded legacy **configurations** | parked until a valid quantity / boundary instrument exists (E-ANN) |
| Strategic curriculum / backbone rebuild | not tested (Czech exposure result unreplicated) | after U7S2 / D-CTRL |
| Task-vector merge / cumulative acquisition | blocked by production gates, **not refuted** | C-MERGE under the research-only protocol |

## Update 2026-12-09 — reassessment on the UPB-native parents (campaign R9)

The evaluation and training contracts of 2026-12-05 / 06 were defective (encoder-only overlay, target-audio
prompts, no conditional dropout, inexact resume): every UPB-native negative of those days is void as a
rejection. Ideas re-entered into the queues, with controls and continuation rules: `NEXT.md`, "R9 update
2026-12-09 ≈15:00 UTC". Status changes:

| idea | status before | status now |
|---|---|---|
| Prompt dropout as voice-independence mechanism (VI-B VD) | inconclusive under contaminated prompts | queued as arm A5 against A2K and A3 |
| Gradient conflict / PCGrad, selective scope | smoke only (cosines <= .03, previous backbone) | per-layer anatomy with noise reference queued (GC); data-scope arm A6 conditional |
| Feature analogies | analogy LOSS on the table rejected (P5b) | representation measurement queued; untrained encoder already scores high (inherited geometry) |
| Donor set-cover | ranked against 23 label languages | re-ranked against the 7-language pool: ar, ta, ru, am after kab |
| SSL auxiliary (REPA) | superseded as SPARC; XLS-R variant never run | staged behind an alignment gate |
| Multi-donor same feature | rejected for LoRA mixtures only | blocked on a two-donor trainer and an admitted Arabic manifest |
| Selected-rollout distillation | invalid (prompt leak) | conditional on the host-voice realisation rate of the acquisition readouts |
| Episodic compositional meta-training | never implemented | conditional on the held-out-phone readouts |

## Update 2026-12-11 — ideas of the R9 / R10 campaign (corrected trainer), after an independent research assessment

Sources: `FINDINGS.md` (December), `reviews/20261210_neon_training_review/` (hypotheses L1-L6, RECLASSIFICATION),
`reviews/20261211_morning/NEXT_STAGE_PLAN.md`, `reviews/20261211_gap_cycle/`, and the assessment
`reviews/20261211_afternoon/NEON_RESEARCH_ASSESSMENT.md` (prompt beside it; bundle 119,919 bytes, end marker
confirmed by the reviewer). Each point of the assessment was read against the code before it was accepted; ledger
ids in brackets. Rule unchanged: a negative obtained under a defect, an underpowered arm or a wrong readout does not
reject the idea.

### Genuine negatives (for what was tested, no wider)

| idea | what was measured | what it does NOT reject |
|---|---|---|
| Symmetric twin margin | q −0.33 [−0.47, −0.22] against the one-way margin | frame-local or warmed-up bidirectional contrast: the tested hinge raises the error of the twin text on plain-phone audio [NRA-02]; whether frame selection was on is to be read from the arm's command |
| Head-only / body-only scopes | worse than joint **for q** | the same scopes for the emphatics (an earlier body-only hybrid arm acquired them, revision 2); encoder + flow head + upper layers with the speaker projection frozen: never run [NRA-03] |
| Feature-analogy loss on the encoder table (P5b) | no gain | analogy / equivariance in the backbone's state, where nothing enforces it |
| Access-first realignment for a phone the backbone lacks (B7) | no access | — |

### Negative for one implementation only (the idea is open)

| idea | defect of the tested form | corrected form on record |
|---|---|---|
| Cross-voice invariance (A3 / A4) | gradient into the encoder; donor audio teacher-forced after a host prompt; absolute states matched across speakers | same-speaker counterfactual shift: z(host voice, marked text) − detached z(host voice, plain text) matched to the detached donor shift, on selected frames, no encoder gradient [NRA-07]; not implemented (new trainer revision) |
| Symmetric voice dropout (A5) | dropout never reached the contrast pass (revision 2); dropping the prompt trains unconditional generation, not host-voice access | superseded by matched-timbre consolidation |
| Representation alignment (REPA) | zero-weight baseline not bit-identical; read on seen-language error, where every encoder ties | an independent speech encoder as target, a bit-identical zero-weight arm, read on held-out composition or cross-voice cells |
| Weight interpolation parent → acquired | one path, one seed, ONE coefficient for encoder and backbone together | acquired encoder kept, backbone only interpolated: never run |
| Shuffled-feature control of composition | the map left the acquisition language's new segments with true vectors [NDR-01] | full and relational parents over the whole inventory; unshared-modifier control on the hybrid parent [NRA-05] — prepared |

### No difference shown, underpowered (not evidence of absence)

Function-space anchor on replay (it anchors the backbone state and the EOS logit, not the flow head's velocities),
history noise, consistency term, donor and symmetric voice dropouts, 2,000 steps. One-stage preservation deltas
(−0.02 … +0.03) are the size of the raw / EMA measurement difference: these arms cannot be decided on one stage and
one seed. Not funded now.

### Implemented or prepared, not yet evaluated

| idea | state | cost |
|---|---|---|
| Causal table of the held-out result (feature / lane / interaction removal, injection, specificity, base swap, output site) | launcher reviewed three times, 24 specifications, panel wrapper, HELD entries; needs tonight's validation | 0.9 h minimal, 3.0 h all |
| Unshared-modifier control | map builder, derivation mode, HELD stage UNSH | 2.4 h |
| Relational / full shuffled parents | map builder, parent launcher, two seeds per mode in the CPU preparation | 3-4 h per parent + 2 h of arms |
| Joint holdout {zˤ, ðˤ}; core-lane holdout q | HELD stages XJH, XQH; exposure audits in the CPU preparation | 1.2 h, 1.5 h |
| Base-consonant identity next to the modifier | rule, extractor and calibration code; calibration on real and copy-synthesised speech NOT done | CPU |
| EOS head refit on free-running states | dump, exact replay, adapter to the existing fit tool, derivation with a whole-checkpoint proof, HELD dumps | 1.2 h + confirmation |
| Cross-voice accessibility verdict | decision rule; needs probe validity under voice shift and a speaker-similarity readout [NDR-08] | CPU first |
| Plain-twin panel (false alarms on enough tokens) | builder; panel in the CPU preparation | 0.15 h per readout |

### Never tested (ranked for the objective; the first two are data-side and need no trainer change)

1. **Matched-timbre consolidation**: donor recordings perturbed identically in prompt and target (pitch, formants),
   pre-screened so that the contrast survives; gives the flow head non-donor-timbre targets of the acquired phone.
   Blocked on the cross-voice measurement prerequisites.
2. **Multi-donor acquisition** of one feature (Kabyle + Arabic q, ħ, emphatics). Blocked on an admitted second
   donor manifest (licence, speaker / lexical disjointness).
3. **Speaker projection frozen** during acquisition (an existing trainer option, never used).
4. **Acquisition with the interaction modules, the modifier gate or the context blocks frozen**: only if the causal
   table shows the corresponding path carrying or blocking the held-out segment.
5. **Reverse composition**: a donor-acquired core plus a parent-trained modifier (qː, ħː). Blocked on a validated
   quantity instrument.
6. **Short matched parents** (hybrid / relational / full at 4,000 steps) if the hybrid parent's 4,000-step checkpoint
   still exists and reproduces the held-out result: the three-way comparison at half the cost.
7. **Null-space projection of donor gradients** against a cached covariance of replay activations (retention under
   the joint scope). SPECULATIVE; after the anchor question is powered.
8. Guidance distillation into one pass; inference schedules; language-tag-only calibration for a covered-phone
   language; sub-frame or articulatory supervision: serving or later-stage questions. Not funded now.

### Rejected suggestions of this round (with the reason)

- "The interaction dropout lacks the inverse scaling: a bug" — a description, not a defect: at inference every token
  is in the state it had in 70 % of its training occurrences; rescaling would change every parent [NRA-01].
- "Derange the acquisition language's emphatics on the hybrid parent" as the cheap control — the held-out floor
  would be a tautology (the segment would carry another segment's vector); replaced by the unshared-modifier control,
  which keeps each true core [NRA-05].
- "The base-swap specification may not give sˤ" — checked on the schema: it gives exactly sˤ [NP2-01].
