# PREREG V-NAT — natural same-speaker prompt crossover (co-review V-NAT) — 2026-12-04

Written before any V-NAT generation. The prompt selection is part of this protocol. It is CPU-only and runs on held-out
real recordings: `vnat_prompts.py`, with its outputs in `vnat/sel/`. Its measured results are appended under
"Selection results" before the job is queued. Code: `u2_gen.py` with `U2_PHASES=vnat` (a flag, default unchanged),
scorer `reuse_h1/h1_score.py` (unchanged), readout `vnat_summary.py`, job `vnat_job.sh` (worker A lane 2, after
P-DOSE).

## Why
U2's pooled "content" term (−.042) hides opposite signs by contrast. Scrambling a Kabyle prompt raised the candidate's
q response and lowered its zˤ response. The split is post hoc, and only 40 prompt files served 96 pairs (cross-review
correction 2). V-NAT asks directly whether the presence of the target-class phone in a natural, intact, same-speaker
prompt changes the host-sentence response. It asks this separately for q and zˤ, so the q vs zˤ contrast is the
falsifier.

## Systems and items (as H1KV-x / U2)
- Systems: candidate kab+realign (Mixed23 + K1 delta 4000 + KR2 encoder) and floor base+upb.
- Items: the H1KV-x sub2x2 pairs (`reuse_h1kv/items_x.json`) with a usable host cell (realcal; ħ|h never).
- Fixed settings: host language tag, seed 11.

## Prompt conditions
Every sentence unit (host row) gets one Kabyle and one Arabic prompt speaker, in hash order, cycling only if there are
fewer speakers than units. The edited and control texts of a pair, and the q and zˤ pairs of a row, therefore share
prompts.
- `vn_kQ`: the Kabyle speaker's recording with ≥ 1 unflagged q and no emphatic.
- `vn_kE`: the same speaker's recording with ≥ 1 emphatic (tˤ sˤ zˤ rˤ ðˤ) and no q.
- `vn_k0`: the same speaker's recording with neither.
- `vn_aQ` / `vn_a0`: an Arabic native speaker's recording with ≥ 1 q (ق) / without q.
- host voice: re-used H1 `host` cells (same code, seed and scorer; not the same process).

Kabyle prompt speakers:
- Source: CV17-kab test rows of speakers never fed to K1 (kab1b plan train roles) and absent from the KR2 realignment
  data.
- Pool: 258 disjoint speakers, of which 99 have all three classes.
- Classes come from labels (kab_g2p IPA + flags) and spelling. An absent class needs no label q / ˤ and no q or ḍṣṭẓṛ in
  the spelling.

Arabic prompt speakers:
- Source: CV17-ar held-out test speakers (`ar_heldout_all`). They are disjoint from every Arabic training row (U6 audit)
  and from all of the candidate's training.
- The q|k probe cell is USABLE on these voices: hit .913, FA .010 (U6 `prereg_cells.json`).
- 180 speakers have both classes.

Acoustic presence check, on the conditioning window (the first 5.0 s):
- a Q prompt needs ≥ 1 q token located in the window and judged marked by the Kabyle q|k probe;
- an E prompt needs ≥ 1 emphatic token in the window judged marked by its validated probe (zˤ|z, sˤ|s, ðˤ|ð);
- absence rests on labels + spelling only. This is a stated limit: no validated detector of "no q" exists.

Matching, per speaker:
- The chosen Kabyle triple (Q, E, 0), and Arabic pair (Q, 0), minimise the summed standardised distance of four window
  measures:
  - window length;
  - active speech (stit.prompt_quality, energy estimate);
  - RMS level;
  - voiced proportion (an autocorrelation ESTIMATE, defined in `vnat_prompts.py`).
- Caps: |Δ window| ≤ 1.5 s, |Δ RMS| ≤ 6 dB, |Δ active| ≤ 1.5 s, |Δ voiced| ≤ .2. A speaker over a cap is dropped.
- The balance table is reported.

Not available, and not faked: bilingual same-speaker prompts. Common Voice client ids are not linkable across locales.

## Generation
- Priority order under GEN_BUDGET_S = 3,900 s from job start:
  - vn_kQ and vn_k0 (C, F), then vn_kE (C, F), then vn_aQ and vn_a0 (C, F);
  - per condition, candidate before floor.
- Anything cut is listed in `not_generated`, never silently dropped.
- Budget ≤ 1.2 GPU-h including load and preflight.

## Readout (`vnat_summary.py`)
Per pair, hit = the edited target judged marked and FA = the control judged marked; d = hit − FA. Each contrast is read
separately.

Kabyle terms:
- W(s) = d(s, with) − d(s, without_k0), where "with" is vn_kQ for q|k and vn_kE for zˤ|z.
- **DID = W(C) − W(F).**
- Mismatched-presence DID (an off-target control): q|k under vn_kE vs vn_k0, and zˤ|z under vn_kQ vs vn_k0.
- Specificity = DID − mismatched DID (descriptive).

Arabic terms:
- DID_ar = [d(C, aQ) − d(C, a0)] − [d(F, aQ) − d(F, a0)].
- It is primary on q|k. On zˤ|z it is an off-target control.

Descriptive terms:
- d(·, k0) − d(·, host), the natural-Kabyle-voice effect, for the candidate and as a DID.
- Every cell's hit / FA / d.

Intervals:
- Two-way (pigeonhole) bootstrap over sentence units and prompt speakers, 2,000 resamples, seed 0.
- Analysis set: pairs complete in all cells of the comparison; incomplete pairs are counted.

Rules:
- **Contrast-specific effect of target-phone presence** for a contrast: DID lower 95 % > 0.
  - It is read for q|k and zˤ|z separately.
  - < 15 complete pairs for a contrast → INCONCLUSIVE.
  - "Specific" in the strong sense additionally needs the specificity interval > 0. With these pair counts this is
    expected to be under-powered, so it is reported, not required.
- **Arabic q-presence effect**: DID_ar(q|k) lower 95 % > 0.
- Interpretation:
  - an effect for q and not zˤ, or the reverse, supports contrast-specific prompt cues;
  - effects for both, with mismatched DIDs near 0, support target-phone presence in general;
  - no effect in either supports identity / voice-quality / channel accounts, i.e. the U2 SPEAKER reading over the
    content reading.

  None of these is an acoustic claim about the generated host speech.

## Limits
- Kabyle probes are validated on Kabyle speech. Host cells are usable by the realcal FA screen only, so positive-class
  calibration on host voices is open.
- One seed, no listening.
- Absence of the target class in a prompt rests on labels.
- The voicing and activity measures are estimates.
- Host cells are re-used from H1.

## Selection results (measured before generation; appended by the operator)
Measured 2026-12-04 with `vnat_prompts.py` (outputs `vnat/sel/`: `selection.{json,txt}`, `map.json`), registered caps.
- Units and pairs: 85 units, 98 usable pairs (q|k 60, zˤ|z 38).
- Kabyle presence check (files): Q 120 pass / 8 fail; E 115 pass / 54 fail (the emphatic not judged marked in the
  window); 0 136.
- Kabyle speakers:
  - 99 disjoint speakers have all three label classes. 15 lose a class at the presence check, and 44 exceed a matching
    cap (window 20, RMS 23, active 18, voiced 14; one speaker can exceed several).
  - **40 matched Kabyle speakers**, all used, so each serves ≈ 2 units.
  - The pool is the limit: cv17-test speakers have ≤ 3 recordings per class. Widening the per-class candidates changed
    nothing, because the pool stayed at 433 files.
- Arabic:
  - presence check: Q 390 pass / 39 fail;
  - **160 matched speakers, 85 used** (one per unit).
- Balance (means over the chosen prompts):
  - Kabyle Q / E / 0: window 3.73 / 3.61 / 3.64 s; active 1.84 / 1.88 / 1.94 s; RMS −22.1 / −21.5 / −21.8 dBFS;
    voiced .33 / .37 / .35.
  - q judged in the window: Q 1.02, others 0. Emphatic judged in the window: E 1.15, others 0. E prompts with a judged
    zˤ: 27.5 %.
  - Arabic Q / 0: window 4.21 / 4.15 s; active 2.54 / 2.46 s; RMS −22.3 / −22.3 dBFS; voiced .43 / .43. q judged in the
    window: 1.26 / 0.
- Diagnostic only, not used: relaxed caps (2.0 s / 8 dB / 2.0 s / .25) would give 55 Kabyle speakers with similar
  means (`vnat/diag_caps_relaxed/`). The registered caps are kept: no post-hoc change of the matching rule.
- Consequence for the readout: the speaker dimension of the two-way bootstrap has 40 Kabyle clusters. This is the same
  count as U2's 40 donor files, but here each cluster is a speaker with three matched natural prompts, and the
  with / without contrast is within speaker.

## Follow-up decision tree (owner, 2026-12-04; fixed before any V-NAT generation)
It applies jointly to VI-A, VI-B and V-NAT. "Useful intervention found" means at least one of:
- VI-A: a forward and reciprocal patch effect on the fixed family cohort;
- VI-B: an arm with an absolute host gain vs its checkpoint-matched control, donor d / FA stable;
- V-NAT: a contrast-specific presence effect.

**A. A useful latent or prompt intervention is found.** The steps run in this order, and each gates the next.
1. **(a) Selective inference-time intervention, as a diagnostic.**
   - Use the found direction / patch / prompt component only at the target text segment (gated by the segment), on
     held-out host texts and fresh prompt speakers.
   - Measure: host d vs the unintervened candidate, donor d / FA, voice preservation, EOS / duration, an acoustic
     estimate, and a mismatched-contrast control.
   - GPU ≈ .5–1 h.
   - Rule: host d gain ≥ .15 with lower 95 % > 0, mismatched-contrast change inside ±.10, voice and EOS non-inferior.
     Otherwise stop at (a) and record a diagnostic-only result.
2. **(b) Distillation into the backbone.**
   - Teach the effect of (a) with no runtime intervention: an adapter / delta on the existing backbone, on the
     marked-minus-plain consistency of seen twins, with replay anchoring.
   - GPU ≈ 1.5–3 h, including the sentinel eval.
   - Rule: it reaches ≥ 70 % of the (a) gain at the same probe cells on held-out texts and speakers, with no
     preservation or EOS regression (the existing gates).
3. **(c) Representation through the UPB encoder or a compact fixed-length voice resampler.**
   - Same prefill length, no extra autoregressive pass or branch.
   - GPU ≈ 2–4 h.
   - Rule: it matches (b) within .05 d at equal decode cost (measured latency).
   - Promotion still needs the frozen deployment gates and a native / blind check.

**B. All of VI-A, VI-B and V-NAT fail.** That means no forward + reciprocal patch effect, no VI-B arm gain, and both
V-NAT DIDs with lower 95 % ≤ 0. Voice dependence is then NOT declared intrinsic. Alternative conditioning mechanisms
follow, each pre-registered with its own control:
1. Pooled speaker latents: an equal-length mean of several same-speaker prompts vs one prompt. GPU ≈ .5 h.
2. A fixed-length voice resampler (prefix factorisation, V-RESAMPLE), vs a length-matched ordinary prefix. GPU ≈ 1–2.5 h.
3. Text-conditioned access: a local correction keyed to the text segment at prefill, with no voice path. GPU ≈ 1–2 h.

Rule for B: a mechanism counts when host d improves vs K1 at stable donor d with lower 95 % > 0. If all three fail, the
result narrows the hypothesis space ("not reached by these mechanisms at this budget"). Before any direction is
abandoned, it goes to an independent co-review (AGENTS.md protocol).

A V-NAT result alone selects the branch as follows:
- a q-only or zˤ-only effect → A with a contrast-specific gate;
- effects for both → A with one shared presence gate;
- neither → V-NAT contributes "no presence effect" to the B evidence. VI-A / VI-B can still trigger A.
