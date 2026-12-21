# Track C Gate-0a — anchored prefill depth/dose localization (diagnostic-only)

Pre-registered before generation (2026-12-21 night, dgx2; PTACQ-S11@500,
15-pair PT nasal panel, 30 rows).

Hypothesis (Neon #18 A1, sufficiency): transplanting the donor (mod)
prefill row at the first symbol after the differing symbol (A1 k=1,
symbol coordinates) into the host generation shifts the target token
toward the donor (nasalised) classification, with effect localized in
mid-to-late layers and monotone in alpha. Reverse direction (abolition)
is a diagnostic readout only (KV-bypass is structural).

Cells (creation, target=host `__base`, donor=own-pair mod):
layers {0, 6, 12, 18, 23} x alpha {0.5, 1.0}; plus alpha=0 at L12
(identity control across the panel) and abolition alpha=1 at L12
(secondary). 12 patch entries x 15 items. Layer 0 is the design's
negative zero-signal falsifier (input substitution level); L23 is the
measured structural null from smoke R3.

Readout: `sweep_readout_falsify.py` pattern (frozen atilde LDA legs on
R1 pools via pt_hidden_export): per-cell target-token posterior/flip
vs clean host/mod generations from the same capture run; integrity
from patch_run records (applied positions, frames, status). Paired
per-item deltas; no pooling across panels.

Decision rules (fixed before results):
- Localization supported: alpha=1 effect at some mid layer (6/12/18)
  exceeds L0 and L23 effects (paired, same items) AND is monotone
  0 < 0.5 < 1.0 at that layer.
- Machinery falsified as mediation: effects only at L0, or sham-level
  effects everywhere, or no effect at any upstream layer despite
  verified application records -> pivot per Neon #18 branch rule
  (equal-length mod_A<->mod_B + AR KV masking), no A3.
- Distant-suffix and wrong-modifier falsifiers are NOT in this batch
  (runner spec extension owed); no causal claim is published from
  Gate-0a alone.

Cost estimate: capture ~0.1 GPU-h; 12 patch entries ~0.2 GPU-h each
(entry-wall estimate 0.2). All diagnostic; promotion unaffected.
