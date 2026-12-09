# Independent scientific review — UPB (Universal Phonetic Backbone) research campaign

You are an independent scientific reviewer. You have NOT been part of this campaign. Reconstruct the evidence
yourself; do not assume that the campaign has succeeded or failed, and do not take any summary (including the
handoff files) as established fact without checking it against the underlying results.

## Rules
- You are strictly read-only with respect to every repository, checkpoint, worker and queue. Do not modify,
  move, create or delete anything outside your working directory. Do not run git commands that change state.
- You have no network and no GPU. Do not try to reach remote machines. Do not run model code.
- Write all output into your working directory (`~/upb-codex-review/review/`). You may write small helper
  scripts there to tabulate JSON results (python3 standard library only).
- Cite every major claim with a path (file + key/line) to the result, code or document that supports it.
- Use these evidence labels: MEASURED (number in a result file you read), DOCUMENTED-ONLY (claimed in notes,
  underlying result not found), INFERRED, NOT VERIFIABLE FROM SNAPSHOT.
- Distinguish a scientific improvement from a deployment-gate PASS. INCONCLUSIVE is not failure; a promising
  point estimate is not proof. A result produced with an evaluator that was never calibrated for the language /
  contrast is UNSUPPORTED, not negative or positive. Recogniser disagreement alone is not a pronunciation defect.
- Several defects were discovered during the campaign (evaluator calibration, EOS, prompt/target overlap in the
  training and evaluation conditioning, defective replay rows). Re-examine any earlier conclusion that may have
  been produced under one of these defects.
- No names of people or companies in your output.

## Material (all local, read-only)
1. Research notes, chronological: `~/source/personal/mynah-s2s/research/upb/` — start with README.md, AGENTS.md,
   then REPORT_20261201.md (first release, 2 Dec), FINDINGS.md, EXPERIMENTS.md / EXPERIMENTS.jsonl, EVIDENCE.json,
   PLAN.md, STATE.md, NEXT.md (long, chronological), DIRECTION_20261203.md, ACQUISITION_PLAYBOOK.md,
   EOS_PLAYBOOK.md, HANDOFF.md, the earlier SESSION_HANDOFF_* and EXECUTION_RECOVERY_* files, OVERNIGHT_LOG.md,
   `overnight/*.md` (agent reports), `artifacts/`, `integration/`, `queues/`, `scripts/`.
2. Original independent reviews, cross-reviews, proposals and implementation packages from three earlier
   reviewers ("Fable", "DeepSeek", "Neon"): `~/upb-independent-reviews/` (all subdirectories).
3. Snapshot of worker artifacts (text only: result JSON, tables, manifests, job scripts, queue files):
   `~/upb-codex-review/evidence/workerA/` and `.../workerB/` (`regression/`, `run/`, `jobs/`, `queues/`,
   `checkpoint_inventory.txt`). Queue files record every job, its command, dependencies and final status.
4. Historical training record and docs: `~/upb-codex-review/evidence/repo_docs/` (incl.
   phoneme-tts-training.md: Pocket TTS phoneme training, Mixed21, Mixed23), the engine repo
   `~/source/personal/mynah-s2s/` (`.work/` holds older private plans; `.work/atlas` if relevant), and the older
   lab archive `~/source/personal/mynah-s2s-lab/` (history of EOS, phonetic control and encoder experiments).
5. STIT (speech training integrity toolkit), current implementation and known limitations:
   `~/source/personal/mynah-stit-wt-integration/` (README, AGENTS.md, docs/, CHANGELOG.md, `stit/`).
6. Training code used for acquisition: search `~/upb-independent-reviews/fable-experiments/` and the worker
   snapshot `jobs/` (e.g. `r1_acquisition/train_r1.py`, `train_cpe_distill.py`, `regression/kab_contrast/`).

## Original objective (from the owner)
The objective is NOT to maximise the number of supported languages. It is to learn a broad inventory of reusable
acoustic and phonetic capabilities in one compact backbone, accessed through a compositional phonetic encoder,
with minimal language-specific adaptation.

## Questions to answer

### A. What has actually been achieved since the first release (2 Dec)?
Before/after assessment of: prompt leakage and prompt-content copying; voice conditioning and prompt
preprocessing; Mixed23 EOS calibration, premature stops, excessive silence, frame caps; initial-phoneme corruption
and guidance; corrected training and replay contracts; Tamil and Kabyle acoustic acquisition; selective phonetic
control and twin confusion; encoder realignment and compositional access; multilingual preservation;
cross-lingual phonetic reuse. For each: exact checkpoint, runtime configuration, evidence, remaining limitations,
and whether it has been integrated into any usable candidate.

### B. Can a better integrated UPB candidate be assembled now?
Which independently validated improvements can be combined; which interactions must be tested (guidance × EOS
calibration, prompt preprocessing × guidance, encoder × backbone adaptation, short utterances × speaker
conditioning, acoustic acquisition × preservation). Propose a MINIMAL integration + regression campaign, not
another large set of isolated experiments.

### C. Is the campaign still pursuing the universal phonetic backbone?
Assess whether the training methodology is learning (1) language-specific pronunciation patterns,
(2) independently addressable phonetic capabilities, (3) compositional articulatory features, (4) capabilities that
transfer across languages and novel contexts. Investigate why the acquired Kabyle capabilities appear
language-dependent (look at the H1 reuse experiment, encoder conditioning, language tags, voice conditioning,
contextual embeddings, backbone representations, objectives, data diversity). Propose decisive experiments that
distinguish the candidate mechanisms, each with controls and the expected reading under each hypothesis.

### D. Audit of all previous research ideas
Recover every substantial proposal from the three earlier reviewers and from the campaign notes, including ideas
postponed, dismissed, invalidated by implementation defects or never executed. Classify each: Validated /
Partially validated / Tested and genuinely rejected / Tested with invalid or insufficient methodology /
Implemented but not adequately evaluated / Never tested / Superseded. Pay attention to compositional encoding,
language conditioning, activation interventions, contrastive objectives, latent-space interventions, alignment,
acoustic acquisition, distillation, data curriculum, alternative backbone training strategies. Do not assume an
earlier negative result is still valid after the evaluator, EOS, conditioning and replay defects. Name the
highest-value unexplored ideas.

### E. Strategic donor-language campaign
Recover any earlier plan to select ~10–20 donor languages for phonetic/acoustic diversity. Propose a phonetic
coverage atlas (vowel quality/quantity; stress and tone; retroflex, uvular, pharyngeal; aspiration, phonation,
voicing; ejectives, implosives, clicks; secondary articulation and feature combinations; contextual diversity and
cross-language overlap). Distinguish theoretical inventory coverage from capabilities actually demonstrated by the
backbone (cite measurements). Evaluate extending Mixed23 versus rebuilding from the official English 24-layer
backbone, including intermediate options. Recommend donor languages, dataset requirements (note what dataset
coverage and quality evidence exists in the snapshot and what STIT checks would be needed), acquisition order,
replay composition and measurable stopping criteria.

## Deliverables (write in your working directory)
- `SOL_REVIEW.md` — the review, sections A–E, plus "Top 10 claims I could not verify" and "Where the campaign's
  own conclusions look wrong or over/under-stated".
- `IDEA_AUDIT.tsv` — one row per idea: id, source (file), idea, category, evidence path, note.
- `ACHIEVEMENTS.tsv` — one row per area in A: area, before, after, checkpoint, config, evidence, label,
  integrated (yes/no), limitation.
- `OPEN_QUESTIONS.md` — questions you could not resolve from the snapshot and what evidence would resolve them.
Be concrete and quantitative. Prefer fewer, well-supported claims over breadth.
