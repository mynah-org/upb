# Models, trainers and phonetic representations: three generations

Hashes, paths and classes of individual models are in `docs/MODEL_REGISTRY.md` and
`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`; this file explains how the generations differ, so that a number or a
name from an old record is attached to the right thing. RECORDED unless marked.

## 1. The three generations at a glance

| | legacy phoneme line (20-28 Nov) | UPB generation 0 (29 Nov - 6 Dec) | UPB generation 1, "UPB-native" (from 9 Dec) |
|---|---|---|---|
| backbone | fine-tuned from the English foundation, all weights | **frozen Mixed23** (arm N@14250) | fine-tuned from the English foundation, all weights |
| text conditioning | table of 4000 / 4006 IPA pieces (multi-phone) | a small feature encoder (3.6 MB) trained to stand in for the table: "drop-in input stage" | `UPBEncoder` (`upbn/encoder.py`): phone segments → feature vector → context blocks; replaces the text conditioning |
| language input | none | none in the backbone; encoder options | low-rank language FiLM in the encoder, dropped 40 % in training, null for an unknown language |
| trainer | the foundation's training code as vendored by a public project, unmodified (`b4508ae`) | encoder trainers of the coordinator tree (`train_cpe_distill.py` and successors; teacher = the frozen backbone's own conditioning) and bounded LoRA for acquisition | `upbn/train.py` (parents), `upbn/acquire3.py` (acquisition); revisions below |
| data | Mixed21 / Mixed23 manifests (file 03) | `data/mls7`, `data/mls23`, then `mls23clean` | `data/r9pool7s` (seven languages) + donor rows |
| languages | 21, then 23 | "UPB-7" and "UPB-23" (see the warning below) | seven: cs en hi it sw xh yo; Kabyle as acquisition language |
| published | EU14, AFR7, Mixed23 N@14250 | encoders `v0.1.0` | W2-HYBRID as `v0.2.0-preview.1` ("G1") |

**Warning about "UPB-7".** The ORIGINAL UPB-7 is a generation-0 encoder over frozen Mixed23, trained on
**de es fr it nl pl pt** (3,071 rows of `data/mls7`, 4,000 steps; `docs/history/REPORT_20261201.md` section 4).
The seven languages of generation 1 and of G1 are **cs en hi it sw xh yo**, chosen on 9 December for phonetic
variety with a usable recogniser floor (the reason is RECALLED, not found in a record). The two sets share only Italian. A sentence about "the seven languages"
must say which.

## 2. What generation 0 established and why it was left

- A feature encoder can replace the piece table on 23 languages without loss (pooled phone error .345 / .344 on
  two seeds against .349; fewer runaway utterances), and reaches some phones removed from ITS training data (ɡ, ʒ;
  ɲ partially; shuffled-feature control near zero). Features are causal handles for voicing and some place and
  manner shifts. Recombination did not produce a phone the backbone had never learned (Tamil retroflexes).
- Limits stated at the time: 16 of 23 languages had no speaker ids, so rows used their own recording as voice
  prompt — retention on training material, not generalisation; the recogniser was formally invalid for eight
  languages.
- **The prompt contract defect** (found 3 December): for every self-prompt row the prompt was the head of the
  target recording, so the model was trained to continue what it had just heard. `mls23clean` fixed the data;
  the inference side was only fully repaired in campaign R9. Results before the fix that depend on generation
  quality were re-read or reclassified (`reviews/20261210_neon_training_review/RECLASSIFICATION.md`).
- Why it was left (decision of 9 December after the review of 6 December; the argument as written here is
  RECALLED, the decision and the review are RECORDED): a frozen multilingual backbone has
  already heard every phone under an opaque piece table, so "access" could not be told from "acquisition", and
  the inference path had an overlay that made evaluations not what they claimed. Generation 1 retrains the
  backbone from the English foundation, which has heard only English: what the encoder never trained on, the
  backbone never heard either. A dependence check on 12 December found no current artefact reading a legacy
  checkpoint.

## 3. Trainer revisions of generation 1

Rows 2, 3, 6 and 8a are RECORDED (`docs/training.md`, `docs/OBJECTIVE_R6.md`, `docs/RECOVERY_CHECKPOINTS.md`); the
descriptions of revisions 4, 5 and 7 are RECALLED — check the pinned directories and the ledger before citing.

| revision | where | what changed | status |
|---|---|---|---|
| 2 | `upbn/train.py` (parents), first acquisition trainer | schema v3, four encoder arms on one back end, expandable language FiLM, conditional dropout restored | parents W2-* trained with it; an RNG defect in resume fixed on 9 December (a private generator of the flow loss was not checkpointed) |
| 3 | `upbn/acquire3.py` | "the corrected trainer": fixed loss weight (a learned weight had made logged losses drift), synchronised twin dropout, margin on the flow term only | the trainer of the acquisition results in `FINDINGS.md` |
| 4, 5 | pinned copies under the campaign tree | twin / contrast objective variants | revision 5 damaged the plain twin; objective work stopped |
| 6 | `docs/OBJECTIVE_R6.md`, branch `r6-objective` | objective proposal with staged pilot | stage 1 run; not continued |
| 7 | branch `trainer-rev7` | integration attempt | superseded by 8a |
| 8a | branch `trainer-rev8a` (`d0fb798`) | resume invariants, atomic checkpoint publication, run lock, numerical-identity tool | reviewed three times, READY FOR WORKER VALIDATION, **not deployed** (`docs/RECOVERY_CHECKPOINTS.md`) |

Each deployed revision is a hash-pinned directory with `SOURCES.sha256`; a change is a new revision with its own
smoke and ledger stage. Facts every reader of a run needs (VERIFIED in code on 13 December, `PLAN.md` 10):
the EMA decay is ramped (`min(decay, (1 + step) / (10 + step))`) and a continuation restarts the ramp at zero;
the learning rate is constant (`--lr-min-ratio` is unused); training rows are self-prompt splits; the exit code
of a parent trainer is 0 even when stopped early.

## 4. Phonetic representations, in order

| representation | where | what it could not do |
|---|---|---|
| IPA pieces, 4000 then 4006, one shared table | legacy line | separate two languages' uses of one symbol; control one phone inside a multi-phone piece |
| additive language embedding (zero-initialised, 21 × 1024) | experiment B, 28 November | never trained validly (file 05) |
| one additive "capability" vector on selected pieces; capability packs and routes | F1 and the 28 November workspace | signal on 1 % of frames; no calibrated detector (file 05) |
| per-frame residuals, flow LoRA, timeline conditioners, causal controllers | rented-GPU phases 3-9 | local teacher-forced learning without free-running effect; global duration side effects (`EXPERIMENTS.md`) |
| feature schema v1 / v2 with a distilled encoder | generation 0 | see section 2; v2 added what click and prenasalisation symbols needed |
| **schema v3**: 129 features in lanes `core`, `modifier`, `tone`, `state`, `unknown`; an emphatic differs from its plain twin by one bit; voicing privative | generation 1 (`upbn/schema_v3.py`; designed 4 December) | current object of study |
| encoder arms on schema v3: `atomic_fixed` (one row per segment), `flat_v2` (features → MLP), `hybrid_v3` (additive core + gated modifier vectors + low-rank interaction), `hybrid_v3_shuffled` (control) | `upbn/encoder.py` | `PLAN.md` 13: hybrid composes on the modifier lane, flat does not; core-lane composition (held-out q) fails |

Two controls that turned out not to be controls, both recorded as ledger findings: the historical shuffled map
left the acquisition language's new segments with their TRUE vectors (NDR-01), and a flat-parent baseline failed
its source contract in the 14 December readouts. Check what a control does to the inputs before reading it.

## 5. Evaluation instruments by generation (what a number means)

| period | main number | instrument | caveat |
|---|---|---|---|
| legacy line | WER / CER per language, native and clone voice | CTC recogniser on FLEURS test sentences, real-speech floor beside it | blind to phonetic substitutions; Amharic needs transliterated scoring |
| generation 0 | pooled phone error ("PER"), runaway rate, probes | phone recogniser (an XLS-R model with espeak labels), per-language validity by real-speech floor | invalid for eight languages; the same checkpoint later served as an SSL teacher, which made one evaluation circular (file 07) |
| generation 1 | identity rules on held-out segments, twin rates, cap and stop rates, retention deltas | STIT-backed probes with calibration cells; evaluator contract checked against checkpoint and panel hashes | a gate whose evaluator has no validated cell for the contrast is INCONCLUSIVE, never a model result |

Listening by the owner decided several questions no instrument could (the trill, near-silent prompts, Italian
runaways, speech rate of G1). Record a listening result as such, with the pack it was made on.
