# Scientific-infrastructure gap analysis — 2026-12-15 (coordinator, vs actual code)

Method: every claim below was read in the current checkout (UPB HEAD
`7233ca13`, STIT HEAD `7f9641f` / pin `8b9631f`). "Exists" means a runnable
tool with tests today, not a receipt or a plan. Neon High was consulted as
co-investigator on the same map (`PROMPT_NEON_INFRA_20261215.md`,
`NEON_INFRA_20261215.md` + reconciliation); formulations marked [Neon Q#]
were open at implementation time and are reconciled before commit.

| # | Capability | Already in code (reuse, do not duplicate) | Genuinely missing | Priority (value/cost) |
|---|---|---|---|---|
| 1 | Phonetic Capability Atlas | `phonetic_coverage.py` symbolic inventory; `dataset_profile.py` gap + expected exposure; `identity_calib.py` calibrated per-segment positive share; `verdicts.py` joint cycle verdicts; `retention_curves.py` PER-level gates | One per-checkpoint artifact joining coverage + exposure + acquisition recall/FA with CIs + evidence grade per segment/host/modifier/context | P0 build (CPU, reuses all five) |
| 2 | Phonetic Transfer Matrix | Implicit in receipts (FX French, Kabyle q/k, PV retention per language) | Trait-level forward/backward matrix; anchor scores from measured forward transfer only | P0 build with #1 (pivot over atlas) |
| 3 | Acquisition Cost Profiler | `retention_curves.py` gates vs step; queue `gpu_h` estimates | Quality/retention/EOS vs unique minutes, exposure, GPU-s in one curve; FIRST checkpoint passing ALL gates (not min PER) | P0 build (CPU; gates format reused) |
| 4 | Phonetic Challenge Generator | `build_twin_panel.py` (real plain twins), `holdouts.py`, `--holdout-combo` in selection | General generator: minimal pairs, unseen combos, phonotactic OOD, direct-IPA, length/pause/stress strata with REAL_ROW vs SYNTHETIC_IPA reliability labels | P0 build (CPU) |
| 5 | Activation & Intervention Toolkit | `intervene.py` (declared encoder interventions, spec+torch tests), `weight_delta.py`, `split_loss_eval.py`, `cfg_tomography.py`, Probe P2 | Activation capture analysis: layerwise similarity (CKA/Procrustes/cosine) over saved activations; patching/norm-clamp as GPU diagnostic (preregistered P2 follow-up, not yet) | P1: pure analysis core now; GPU runner only under its preregistration |
| 6 | Training Exposure Auditor | `exposure_audit2.py` STATIC manifest audit; profile EXPECTED exposure; trainer stores sampler state + RNG in checkpoints | REALISED per-segment sampled counts (not logged today); honest EXPECTED/BOUND labelling for existing runs | P0 offline auditor; trainer counters only as opt-in flag after review [Neon Q5] |
| 7 | Evaluation Artifact Store | Queue `expect` specs, per-run provenance/recognition files, receipts, ledger | One read-only deterministic index over a runtime root (checkpoint hashes opt-in, evaluator pins as recorded) feeding rescoring/listening packs without regeneration | P0 build (CPU, read-only) |
| 8 | EOS & Temporal Stress Suite | `eos_offline_roc.py`, `completion_calib.py`, `cfg_tomography.py`, STIT `eos_margin`/`ctc_tail`/`gross`/`content` | UPB protocol classifying premature/missing stop, truncation, repetition, drift from existing recognition artifacts, abstaining where audio measures are required | P1 build (CPU protocol layer; generic measures stay in STIT) |

Duplication guards adopted: STIT `atlas`/`inventory`/`coverage_loss` stay the
generic layer (pin lineage); UPB atlas is checkpoint-competence, not pool
coverage. Paired statistics are never reimplemented (STIT `paired` via
`paired_recognition.py`). Segment counting is never reimplemented
(`exposure_audit2` / `upbn.phonetics_v2`). Intervention execution stays in
`intervene.py`; the activation tool only analyses captures.

Sequencing vs live GPU work: B2B-11 train + 12 eval entries run on dgx;
split-loss CTRL chain queued behind; dgx2 idle with the activation-patching
diagnostic as its named next GPU item (blocked on preregistration, written
here as the exact blocker per STATE end-of-turn rule). No new training, no
pin changes, no edits to deployed trees under active processes. New tools
deploy symmetrically (hash + fingerprint) only after local verification,
and only when the target worker has no process from the tree being updated.

**Status at delivery (2026-12-15 evening):** rows 1–4, 6–8 built as pure-CPU
tools with tests (202 passed across the nine test files incl. the
`exposure_audit2` generalisation), Neon formulations patched in
(`NEON_INFRA_RECONCILIATION_20261215.md`); row 5 built as the pure
contrast-Δ analysis core only. Deployed identical on both workers
(SHA-256 verified file by file; dgx after its split-loss chain closed).
Real smokes: artifact index over dgx2 `exp/nc1` (274 runs), EOS temporal
stress on BAL PV500 recognition, exposure replay on the B1BAL donor
manifest (722 rows; no REALISED claim), challenge generator on R3
(0 natural minimal pairs — honest negative). Not built, by design:
trainer counters, GPU capture/patching, voice-invariance generation,
codec-ceiling pass (specifications in the reconciliation).
