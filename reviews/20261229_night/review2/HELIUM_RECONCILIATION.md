# Helium XHigh architectural review — reconciliation (2026-12-29)

Reviewer: `gemini-helium-xhigh` via agy (model embodies effort; `--effort` conflicts),
read-only plan mode, 86,245-byte inline bundle, marker + 7 files confirmed.
Prompt/answer in this directory. Verdict: **reject M1 as primary next step**;
layered architecture (fail-safe controller now + D1 target-end hygiene +
z_cond monotonic progress/event shootout). Every material claim checked
against source/artifacts before adoption.

## Confirmed and adopted

1. **Frame-124 (10.00 s) cliff — CONFIRMED, diagnosed same day**
   (`stage0/cliff125_receipt.md`): 5/6 factorial items silent 5.8–7.3 s
   before the jump; battery len==125 items trail median ~6 s. Learned
   duration+silence bailout prior (yo__2150 passes flat while babbling;
   no loop chunking; no flow context window). Latent-norm activity is
   useless (silence latents are large-norm) — measured.
2. **D3 gradient cancellation**: at cfg=2, ∂L/∂z_cond=+2g, ∂L/∂z_null=−1g;
   on shared features net +1g ≈ C0, not C2. Algebraically confirmed in
   `objective3.py`; consistent with the pilot (D3 adverse point estimate,
   C2 parity).
3. **NaN silent runaway in the serving loop pattern**: `eos_val > thr` is
   False for NaN → runs to cap. CONFIRMED in the factorial fork loop;
   the pinned evaluator shares the pattern. Track-A controller adds a
   FAILED_NUMERICAL guard; the pinned bundle itself is not patched
   (recorded limitation).
4. **Release objectives ill-posed as stated**: adopted Helium's split —
   ZERO only for code-enforced invariants; raw vs served rates with
   item-clustered per-language worst-group CIs (n≈300 overall,
   100–150/critical language); p95 needs n≥200–300 items.
5. **Contract amendments adopted** for Track A: graded
   completeness_status (no signal today certifies pronunciation),
   FAILED_NUMERICAL state, global frame bound, no hidden trimming
   (raw/emitted/trimmed_tail reported). LOOPING/NON_SILENT_RUNAWAY and
   NO_ONSET states designed, not yet implemented (v1 covers
   silence-hangover + numerical + bounded cap).
6. **Track A offline replay (executed, `tracka_replay.json`)**: silence
   hangover 12 frames (0.96 s, hysteresis, no EOS gate) → served
   trail>2s 0% (native 17–20%), p95 0.96 s, cut rate 0.53% (1/188, C0;
   internal-pause p99 = 0.8 s in generated audio). EOS-gating the
   silence stop *hurts* (trail>2s only 11–16%): the broken EOS logit
   must not gate the safety controller. Latent→activity linear probe
   unreliable (fold AUC 0.54–0.98) → controller uses decoded RMS.

## Refuted

- **`collate` longest-row zero-positive concern**: refuted —
  `t_max = max_len + 1` (`upbn/train.py` collate) guarantees the
  terminal slot for every row; the shifted positive is counted.

## Risks retained / open

- D3 eligible-row exclusion skew vs donor voice dropout: recorded
  (Neon round-3 already flagged); pilot arms were matched, effect
  bounded by donor_voice_dropout semantics in the recipe.
- Upstream2 audit (parallel subagent) confirms Helium's B1-vs-B2 split:
  the timestamped fork is a causal diagnostic readout (MIT, voicing-gated
  FSM, attended≠pronounced); B2 (trained cursor heads) remains the
  architectural candidate, gated on S0 parity (iii).
- Upstream RL freezes flow_net+out_eos with free-running rollouts —
  supports Track D/E redesign around backbone state + data ends,
  not EOS-head tuning (consistent with the pilot negative).

## Adopted order (supersedes M1-first)

1. t=124 explained ✓ (above). 2. CPU premise repairs R1/R2/R3 +
   NEG-46 forensics (partially existing; R1 strict-coda version owed).
3. Track A controller (replay ✓; in-loop prototype smokes running).
4. Fork audit ✓ (upstream2) + S0 gate (iii) before any attention use.
5. D1-clean matched shootout (plain EOS vs +B2 vs +C2), then the
   two-transition survival test. M1 demoted to secondary.
