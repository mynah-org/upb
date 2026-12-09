# Focused co-research request — acquired phonetic capabilities and voice conditioning; post-adaptation EOS

You reviewed this campaign earlier today (your review: `evidence/notes/YOUR_EARLIER_REVIEW_20261204.md`). Since then, a
block of experiments has completed. You are asked to act as an independent scientific CO-RESEARCHER: reconstruct what
the new evidence shows, identify alternative causal explanations and overlooked mechanisms, and propose creative,
high-information experiments. Do not assume the current architecture, training recipe or the campaign's readings are
right or final.

## Rules
- Read-only outside your working directory. No network, no GPU, no model execution. python3 standard library only for
  tabulating the provided result files.
- Cite files for every claim; label MEASURED / INFERRED / NOT VERIFIABLE. No person or company names.

## Material (all under `../evidence/` relative to your working directory; text only)
- `workerA/regression/night/`:
  - `H1_reuse.txt` — cross-language reuse of Kabyle-acquired phones.
  - `H1KV.txt` and `H1KVX.txt` / `H1KVX_newonly.txt` — host tag + Kabyle-voice control cells for all systems, 38 pairs
    and then 96 pairs.
  - `KR4_kab_realign.txt` — in-language acquisition and encoder access.
  - `KR5_preserve.txt`
- Pre-registrations and code for these experiments:
  - `workerA/regression/reuse_h1*/`
  - `reuse_u2/PREREG_U2_20261204.md` — prompt decomposition, running now.
  - `holdout_u3/PREREG_U3_20261204.md` — held-out emphatic through the feature column, running now.
- `workerA/regression/ar_donor/` and `notes/arabic_donor.md` — an Arabic corpus was audited. The Kabyle probes were
  tested on native Arabic speakers (U6).
- `workerB/regression/night/adapt_gate_*.txt` — full-gate readouts:
  - B9 Tamil 1500 incl. replay-only;
  - K1 Kabyle 4000 incl. replay-only;
  - KC contrastive margin;
  - B11 Tamil 4000.
- `workerB/regression/ta_eos/` and `notes/tamil_empty_eos.md` — Tamil short-item empties and EOS-logit characterisation.
- `workerB/solsnap/gate.txt` + `results.json` — an extended preservation gate (n 460) comparing B11 with its original EOS
  head vs B11 with an EOS head refitted on its own Tamil free-running trajectories.
- `notes/EOS_PLAYBOOK.md` — how a head refit on Mixed23 was done earlier.
- `code/`:
  - `train_r1.py` — the acquisition trainer: LoRA + table, flow/EOS losses, voice/text dropout; `out_eos` frozen.
  - `encoder.py` / `distill.py` / `serving_bridge.py` — the contextual phonetic encoder, its distillation and its serving
    bridge.
- Previous ideas from three earlier reviewers and the campaign, with their status: `notes/IDEA_INVENTORY.md`.

## Questions
1. What do H1, H1KV, H1KV-x and U6 jointly establish about how an acquired phone depends on the voice prompt, the
   language tag, the access path (table vs encoder) and the evaluator? What alternative causal explanations remain
   open? Which single experiment would best separate them?
2. Mechanisms: given how voice conditioning enters this model (see the code), where could a "voice gate" on an acquired
   capability live? Possible places: prompt latents, prefix attention, specific layers, LoRA placement, the text table,
   training data structure. What does each predict for the experiments running now (U2 prompt decomposition, U3
   held-out feature)?
3. Propose **fundamentally different mechanisms** for voice-independent phonetic acquisition, not parameter tweaks.
   Consider alternative voice representations, conditioning disentanglement, latent / activation interventions,
   multi-donor acquisition, compositional training, objectives and data construction. For each, give: the mechanism,
   the minimal bounded experiment on this codebase (GPU budget ≤ ~1–2 h each), controls, and the expected reading if it
   works or fails. Rank by information per GPU-hour.
4. A three-arm donor-redundancy experiment is being built: Kabyle-only ~40 speakers, Kabyle + Arabic, and Kabyle with
   ~120 speakers, at matched hours and marked tokens. Read `notes/` for the design. Is it informative? What confounds
   remain, and what would you change before ~8 GPU-h are spent?
5. EOS: an EOS head refitted on Tamil-only trajectories FAILS multilingual preservation, while the original head
   passes. Replay-only arms (no target rows) also fail completeness. What mechanisms explain both? Propose alternative
   repairs, e.g. multilingual calibration, residual / constrained correction, guidance-aware calibration, joint
   training. Which tests would discriminate between them?
6. Anything in this evidence that contradicts earlier findings or the campaign's readings, or that the campaign appears
   to be missing.

## Deliverables (in your working directory)
- `COREVIEW.md` — answers 1–6, with a ranked experiment list at the end.
- `EXPERIMENTS.tsv` — rank, id, mechanism, design, controls, GPU estimate, expected readings, prerequisite.
