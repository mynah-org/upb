# Track C Gate-0a receipt — anchored prefill depth/dose on PTACQ pool (2026-12-21, diagnostic-only)

Design: `DESIGN.md` (pre-registered). Builder: `build_gate0a.py`.
Readout: `readout_gate0a.py` (frozen atilde legs; thresholds reproduce
SS57 exactly: probe_frozen -4.857, probe_primary -6.958, posterior_f5
-2.093). Raw: `gate0a_readout.json` (15 pairs x 12 cells x 15 items).

## Integrity (artifacts, not queue labels)

- 13/13 entries artifact-COMPLETE. Capture: 15/15 pair NPZs with L0/L6/
  L12/L18/L23 prefill matrices + extras.
- Every cell: 15/15 items `applied` with recorded applied prefill
  positions. Frames 240 (cap) on 1-3 items/cell excluded from deltas
  below (counted in `cap_excl`); those items are recorded, not dropped.
- Posterior f5 emits a -1e9 sentinel on specific tokens in ALL cells
  including alpha=0 (clean-side exporter artifact, not patch-caused);
  posterior readings below are median-based only.

## Machinery verification (measured)

- Alpha=0 at L12: paired frozen-leg delta vs clean host is exactly
  0.00 (mean and median, n=17 valid tokens) -- identity holds
  panel-wide, not only on the smoke item.
- L23 (alpha 0.5 and 1.0): delta exactly 0.00 panel-wide -- the
  structural final-layer null from smoke R3 reproduces at scale.

## Phonetic readout (paired delta vs own clean condition, frozen leg)

| cell | n | cap-excl | mean D | median D |
|---|---|---|---|---|
| L0 a0.5 creation | 15 | 3 | -2.63 | -0.46 |
| L0 a1.0 creation | 17 | 2 | -2.44 | -0.41 |
| L6 a0.5 creation | 17 | 2 | +0.67 | +0.41 |
| L6 a1.0 creation | 17 | 2 | +0.26 | -0.16 |
| L12 a0.5 creation | 18 | 2 | +0.62 | +0.23 |
| L12 a1.0 creation | 17 | 2 | +0.04 | -0.03 |
| L18 a0.5 creation | 16 | 3 | -2.48 | -0.10 |
| L18 a1.0 creation | 19 | 1 | +0.70 | +0.55 |
| L12AB a1.0 abolition (vs clean mod) | 18 | 2 | -1.06 | -0.56 |

Clean mod-host frozen gap: median +3.1 over 15 pairs (11/15 positive),
but clean HOST scores are all strongly nasal-side (+3..+25 vs threshold
-4.86): binary flips undefined, headroom minimal (SS57 caveat restated).

## Verdict: INCONCLUSIVE (instrument) on the PTACQ pool

Pre-registered localization rule NOT met: no monotone dose response at
any layer (alpha 0.5 >= alpha 1.0 at L6/L12 medians), and mid-layer
alpha=1 medians are ~0 except L18 (+0.55, within instrument noise given
the saturated host baseline). Machinery claims ARE verified (identity,
application, L23 null). This pool was already instrumentally
inconclusive in SS57/FALSIFY1; Gate-0a neither confirms nor falsifies
prefill mediation.

Next discriminating step (owed, not run): the same batch on the TRIM25P
pool (dgx; interpretable creation effects in SS57 legacy patching),
after symmetric deploy when dgx is idle. Distant-suffix and
wrong-modifier falsifiers remain runner extensions owed before any
causal claim. Abolition direction stays diagnostic-only (KV bypass).
