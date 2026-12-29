# M0 pilot readout — guided EOS (D3) vs plain EOS controls (2026-12-28 night)

Pre-registration: `PILOT_M0_PREREG.md` (written before any result).
Implementation: Neon-High reviewed (`../review/NEON_D3_RECONCILIATION.md`);
trainer revision r10 / stage GUIDED10 (finding G10-01).

## Arms (500 steps from D3A3000 EMA, D3A recipe, seed 23, anchors identical)

| arm | eos_weight | guided | train entry | checkpoint |
|-----|-----------|--------|-------------|------------|
| C0 | 0.1 | off | SA-N28-TR6C0S23R2R3R5 PASS | SEQSTEP6C0-S23/train/checkpoint_000500.pt |
| C2 | 0.2 | off | SA-N28-TR6C2S23R2R3R5 PASS | SEQSTEP6C2-S23/train/checkpoint_000500.pt |
| D3 | 0.0 | 0.1 @ cfg 2.0 | SA-N28-TR6D3S23R2R3R5 PASS | SEQSTEP6D3-S23/train/checkpoint_000500.pt |

Battery: preserve panel_test8, EMA weights, seeds 11+29, 188 gens/arm
(entries SA-N28-BATT6{C0,C2,D3}-EMA, clone_guard verified against the
deployed-HEAD bundle). Readout: `analyze_battery.py` over raw wavs
(STIT speech_bounds, trail_s), paired by (filename, seed), CIs by item
bootstrap (`pilot_readout.py`). Data: `pilot_battery.json`.

## Paired results (D3 − control, percentage points)

| endpoint | D3−C0 | 95% CI | D3−C2 | 95% CI |
|----------|-------|--------|-------|--------|
| trail > 2 s | +2.13 | [0.00, +4.79] | +1.06 | [−1.60, +3.72] |
| trail > 5 s | +2.13 | [−0.53, +5.32] | 0.00 | [−2.66, +2.66] |
| capped (trace) | +2.13 (10→14) | [0.00, +4.79] | +0.53 (13→14) | [−1.06, +2.13] |
| dur_ratio < 0.6 (proxy) | −1.06 | [−3.19, +1.06] | −0.53 | [−1.60, 0.00] |

Trail medians/p90: C0 0.52/6.26 s, C2 0.56/7.02 s, D3 0.48/7.20 s
(parent D3A3000-EMA baseline: 0.88/6.08 s, capped 11/188).
D3 `eos_null` telemetry flat over 500 steps (first-50 mean 0.0077,
last-50 mean 0.0077): no null-branch drift at this dose. Dev EOS BCE
≈0.0055–0.0063 in all arms: the parent is already converged on this
term, so 500 steps at lr 1e-5 barely move the EOS behaviour.

## Verdict against the pre-registration

- Primary endpoint (trail>2s reduction with CI excluding 0 vs C0, and
  beating/matching C2): **not met** — point estimate is adverse vs C0
  and D3 ties the plain-weight C2 arm everywhere.
- Guardrail proxy (dur_ratio<0.6): no premature-stop signal.
  ASR probe scoring executed (SA-N28-SCO6*-EMA PASS) but the Kabyle
  pair-probe yields **no calibrated cells** on the preserve panel
  (`gen_pv_probe.json` cells empty in all three arms): the ASR
  guardrail component is UNMEASURED on this panel, not passed.

**Classification: NEGATIVE for the tested form** — teacher-forced
guided-EOS supervision at weight 0.1/cfg 2 for 500 steps from a
converged parent. The guided formulation is unnecessary at this dose
because plain `eos_weight=0.2` matches it; and no EOS-weight variant
improves the tails, consistent with the pre-registered reading that
the binding limitation is the teacher-forced/free-running state
distribution, not the logit being supervised. Next mechanism per
preregistration: on-manifold supervision (M1), not more weight tuning.
A larger-dose D3 arm remains scientifically open but is not justified
by this readout alone.
