# Neon High consultation — UPB dependency graph after D2B lock failure (2026-12-24)

You are an independent scientific co-investigator. Read-only review: do not
propose editing files, running commands, or granting approvals. First line of
your reply MUST confirm the END OF INPUT marker and the number of files read.
Separate MEASURED facts from HYPOTHESES. End with a clear verdict section.

## Situation (all measured unless stated)

UPB = one shared phonetic backbone (Pocket-TTS-derived, causal stream with
phonetic prefix, Mimi latents at 12.5 fps) trained multilingually. Two hard
problems remain: (1) EOS/completion behaviour in free-running generation;
(2) acoustic verification of phonetic interventions (Track C).

Last night's results:
- PT completeness recognizer path FAILED its pre-registered lock twice:
  lv60 battery v3 (best tau recall 0.735, DROP_LAST1 false-complete 0.561)
  and a new PT-trained CTC head on frozen XLS-R-300M (VAL PER 0.367 vs gate
  0.25-0.30; battery LOCK_FAILED no_feasible_tau; PT slice recall 0.913 but
  DROP_LAST1 FC 0.827). PT finals are mostly reduced vowels. FLEURS has no
  pt_pt; no verified pt-PT corpus available tonight. D3 (EOS-suppression
  oracle on PT) is therefore gated OFF.
- D4 attention study: terminal-prefix attention patterns track CONTENT
  completion (aligned curves), but causal single-head ablation gives median
  firing shift 0 (real bidirectional perturbation, no directional control).
- Track C A2: representational causal control positive; acoustic leg
  INCONCLUSIVE-measurer-calibration (PT nasalization).

Owner directive now: the PT lock failure must not block ALL EOS/progress/
temporal-supervision research. PT gates stay unchanged; independent
experiments need their own scopes/preregistrations. Candidate directions:
(A) completeness battery + EOS oracle on a language with a calibratable
measurer (EN/IT/DE candidates); (B) omni_align words[] timing screen +
teacher-forced progress probe on frozen backbone (content-vs-clock
controls); (C) Track-C PT acoustic leg via direct acoustic measures /
peak-window / alternative pretrained / contrastive measurer / blind
listening pack before any new recognizer training; (D) distributed-
representation interventions beyond single-head ablation.

## Questions

1. Critique this dependency separation. Which dependencies are real
   (must-block) vs artificial (must-not-block)? What would you merge/split?
2. For (A): what evidence must exist per language before a completeness
   battery is meaningful? Which failure modes of the PT battery generalize?
   Design the minimal discriminating battery + oracle protocol.
3. For (B): is a teacher-forced progress probe (current word / lexical
   progress / residual content / terminal completion from frozen hidden
   states or acoustic latents) identifiable separately from a clock?
   Specify controls (time-stretch, pause insertion, target mismatch,
   speaker-held-out) and what result would falsify content tracking.
   Omni words[] boundary error (short words, PT nasals) — how to bound it
   before trusting supervision?
4. For (C): rank the alternatives for the PT nasalization acoustic leg by
   evidentiary value per GPU-hour. What calibration makes a direct
   acoustic measure (e.g. nasal-band energy ratio in a peak window)
   a valid gate instrument rather than a descriptive statistic?
5. For (D): what distributed/causal intervention design avoids the
   single-head null trap without exploding the search space?
6. Confounders, leakage risks, and "do not do" list. Prioritized roadmap
   P0-P3 with rough GPU-hour costs (budget: 214/380 GPU-h used, dgx1 only).

Files follow. END OF INPUT is the last line.
