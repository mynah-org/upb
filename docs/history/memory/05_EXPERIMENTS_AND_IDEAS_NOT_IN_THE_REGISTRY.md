# Experiments and ideas that are not in the UPB registry

`EXPERIMENTS.md` starts on 29 November (rented-GPU phases) and `docs/IDEA_INVENTORY.md` on 4 December. This file
covers what came BEFORE, plus ideas discussed and never run that are recorded only outside this repository.
For anything from 29 November on, use those two documents and `PLAN.md` section 13.

Evidence: the 28 November handoff and capability audit, the 28-29 November takeover folder and the "V3
workspace" (all in the runtime repository's private work folder, `.work/HANDOFF-UPB-2026-11-28.md`,
`.work/reviews/2026-11-28_phonetic_capability_audit.md`, `.work/takeover-20261128/`,
`.work/upb-v3-20261128/`), and the training record of the phoneme line. RECORDED unless marked. None of the
artefacts below is needed by current work; the paths are leads, most on the workers under
`~/frankenstein-lab/phon/` (`langemb_exp/`, `diag_t123/`, `f1_trill/`, `wordcheck_v3/`, `atts_cmp4/`).

## 1. Experiments of 28-29 November on the Mixed line

| id | question | design | outcome | status |
|---|---|---|---|---|
| T1-T3 | is the trill defect input, selection or acquisition? | 63-clip trill grid, native reference cuts, French onset with swapped prompts | trill mechanism confirmed by counts and tokenisation; the French onset artefact follows the PROMPT | T2 confirmed; grids were never rated by the owner |
| language-contract test | does any path carry language? | CPU regression test on the serving code | PASS: it does not | kept as a test on the runtime branch `phon-v2` |
| **B / B′** | does an explicit additive language embedding (zero-initialised, 21 × 1024, text positions only) let the backbone select language-specific realisations without hurting retention? | matched to control arms A / A′ of the Mixed23 pilot: same parent R2@13000 with optimiser, same data, seeds, schedule, 13000 → 14250 | **never trained a valid arm**. Two launches hung at the first validation (validation called without language ids, then loader children that ignore SIGTERM); a production-lifecycle preflight was imposed; three preflights failed on harness and state errors; the fourth was stopped by the owner before its verdicts | NOT TESTED. CPU evidence that remains valid: zero-init parity bit-exact, gradient routing, 345,069 rows mapped. The hypothesis "a language embedding fixes the Spanish trill and Czech ř" was never tested |
| F1 | is the trill in the backbone but not selected by `r` in Spanish? | frozen backbone, ONE additive vector on trill pieces in Spanish rows, 231 of 300 steps | integrity PASS (controls bit-identical); the vector grew like a random walk, loss without trend; 13 of 15 clips changed at the target | INCONCLUSIVE: signal on about 1 % of frames, too few steps, no calibrated trill detector. A null F1 would not have shown the capability absent |
| F2, C | recovery of F1 / F2 / causal evaluation coverage | CPU and short replays | the lab decoder dropped every clip under 8 frames: 142 of 208 F2 attempts had been excluded by that artificial gate; with them restored the denominators are complete | integrity correction; see file 06 |
| F3 | inject after the output norm instead of at the prefix | 300 steps, two seeds, frozen backbone | larger latent changes than prefix routing, but stopping and length change too | sensitivity only |
| F4 | residual at layer 20 | 300 steps, gain probes, 12 blind clips | causal changes, no calibrated reading | exploratory |
| F5, F6, F8 | "semantic span" routing (language-aware phone spans instead of token ids), matched arms, held-out inference | short runs | routing replicated; equivalent to the old route on Spanish items, and it correctly excludes the Italian controls | integrity and safety correction, not a new intervention |
| F9 | Czech ř pilot | frozen residual, two gains | selective routing | exploratory |
| F10 | one shared rhotic residual for Spanish and Italian with a language gate | matched replays | selection only; composition of two residuals preserved the negatives while changing the targets | "a composition / sensitivity result, not a phonetic improvement claim" |
| comparison with the public African model | which label defects are ours? | 18 clips on CPU, blind page | Swahili ng' wrong: introduced by OUR phonemiser; Hausa ejective, Luganda geminate, Zulu click letter: inherited; 14 of 18 items had identical IPA; four of their clips near-silent | recorded; never rated |

Earlier, in the training record (§3.13-3.17 and §7): the phoneme-aware sampling A/B (stage U: no effect on
intelligibility, Czech ř better); data-only EOS target correction (experiment X: no gain over matched controls,
whose run-to-run spread is large); EOS loss weight 0.3 (no gain); R3 (restoring a language's share: no gain).

## 2. What these attempts taught (still applicable)

- **Additive vectors on token rows cannot give phone-level control when tokens are multi-phone pieces**; this
  is one root of UPB's segment-and-feature encoder.
- **A sparse target starves a local parameter**: 1 % of frames, median gradient 9e-5. Any proposal that trains a
  small parameter on a rare phone must state the share of supervised frames first. A word-level weighted flow
  loss was shown FEASIBLE on existing alignments (all 5,173 trill words had word times; a word is about 4 % of
  a row's frames) and was never run on this foundation; the later rented-GPU phases found that local loss
  weighting amplifies gradients and destabilises global duration (`EXPERIMENTS.md` P7, P10).
- **Frozen input-side training was not cheap on these machines** (measured 1.25 s per step, though with a
  synchronous data loop; the CPU cost ratio did not transfer). Do not assume it.
- **Batch order is not reproducible** in the legacy trainer (two interleaving loader processes), even between two
  runs of the same arm: an A/B there is matched at the level of sample multisets, not order. UPB's own trainer
  was written to be order-reproducible and resume-identical.
- **Matched controls need the full state**: parent weights, EMA, optimiser sidecar, loader seed = seed + start
  step, validation at the same steps. A refitted-head checkpoint is never a parent.

## 3. Ideas discussed and never run (recorded outside this repository)

Each is a HYPOTHESIS. They are listed so that nobody proposes them as new; none is a recommendation, and the
mission in `PLAN.md` section 0 decides what is worth a GPU hour.

| idea | origin | why not run | relation to current work |
|---|---|---|---|
| Capability packs: a route `(language, capability, context, occurrence, span)` selecting a shared residual, a language-specific correction, a context / length / stress correction and a gain, summed on the selected rows | 28 November workspace, `COMPOSITION-SPEC.md` | generation 0 replaced residual routing by a feature encoder | the same decomposition reappears as modifier lane + language FiLM; the open part — a language-specific correction trained AGAINST a shared vector — was never built |
| A language onboarding procedure with a phonetic atlas and a regression bank per language | `LANGUAGE-ONBOARDING.md`, `PHONETIC-ATLAS.md`, `REGRESSION-BANK.md` of that workspace | superseded by the donor atlas and STIT cases | `docs/DONOR_ATLAS.md`, STIT `docs/cases.md` |
| Targeted sampling for the trill (factorial arms C / D of the audit) | audit §11 | only B was authorised, and B never ran | exposure and host diversity are now measured first (`PLAN.md` 13.8) |
| Prepended language token instead of an additive embedding | audit §10 (design only) | not chosen: changes sequence positions | — |
| A lower African share (60 %) and deficit-driven language weights for Mixed21 | training record §7 | the line was stopped | only as a recipe note for a comparison baseline |
| Using unused reader-corpus rows to add rare geminates | training record §7 | not run | relevant to any quantity (length) work: more hosts for the same contrast |
| Per-phone and per-context exposure targets with a sampling simulator at fixed language shares | `phone_exposure.py`, `phone_sampling_sim.py` of the phoneme lab | used once (stage U) | the weighted set-cover selection of `PLAN.md` 9 is the successor; STIT's coverage selection (12 December) is the tool |
| Unwritten contrasts as frontend research: Yoruba downstep and nasal vowels, Hausa vowel length and tone, Amharic gemination, Estonian overlong, Zulu implosives and tones | training record §2.4 | each needs its own frontend version and gate | they bound what "supported language" can mean phonemically |
| The same idea (phoneme input, one small model, many languages) for a streaming recogniser | owner, 20 November | parked: the TTS came first | outside UPB |
| Training the phoneme model as a LoRA over the English foundation instead of a full fine-tune | owner, 20 November | full fine-tune was affordable (the model is small) | per-language adapters are today's baseline "L" (`PLAN.md` 8) |

## 4. Withdrawn conclusions of the phoneme line (never reuse)

- Everything concluded from the 24 November "V3 Mixed21" run about mixed-language convergence, an "African
  plateau", interference between groups, model capacity (the run never loaded African audio).
- "The exports hold EMA weights" (they hold raw weights).
- "Stopping failures come from punctuation / from the stop head in teacher forcing / from guidance" (tested and
  excluded; the trained targets' trailing silence and the free-running behaviour were the cause).
- "Frozen conditioning is ineffective" as a reading of F1 (F1 was underpowered; the owner explicitly asked not
  to conclude it).
- Card statements found wrong by the audit: the African model's ancestor did not see FLEURS; English in EU14 is
  FLEURS, not the reader corpus.
