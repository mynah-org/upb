# D3 activation capture first measured readout — 2026-12-16 (DGX2)

Tool: `experiments/prosody/activation_capture.py` (pair mode + attention
routing; single mode validated separately below). Smoke chain on dgx2:
smoke1 (pair capture ok, routing wrap installed but 0 events — singleton
query-dim bug), smoke3 after fix (**11,376 routing events, 0 errors**).
Measured run: 20 Kabyle host/mod pairs (`capture_pairs20_panel.jsonl`,
z→zˤ minimal edits on real zx2 rows) × {W2 parent, K0L child} — K0L PASS
(20 npz, 66,576 routing events, 0 errors); W2 needed two fixes recorded
in queue history: encoder-pin bundle 16ceef2 (parent-trained encoder) and
`--unknown-language null` (parent has no `kab` mapping — its captures use
null-language conditioning, a stated caveat for cross-checkpoint Δ reads).

## Contrast-Δ alignment W2 → K0L (per layer, medians over pairs)

Computed with `activation_analysis.contrast_alignment` on matched
host/mod captures (`capture_delta_k0l_w2.json` on dgx2). Most pairs are
skipped at deeper layers because free-running host/mod frame counts
differ (74 candidate rows → 26 aligned; attrition is itself reported).

| layer | n | Procrustes resid. | ‖Δ‖ ratio K0L/W2 | Δ-vs-host cos (W2 → K0L) |
|---|---:|---:|---:|---|
| encoder_output | 20 | 0.248 | 1.22 | −0.21 → −0.21 |
| flow_net (probe) | 4 | 0.945 | 0.95 | −0.15 → +0.11 |
| transformer.layers.23 | 1 | 0.938 | 0.99 | −0.45 → +0.46 |
| z_pre_eos | 1 | 0.705 | 0.65 | −0.05 → +0.06 |

Reading (descriptive, small-n at depth): at the encoder output the
modifier Δ is preserved up to rotation and amplified ~22% by the child,
with unchanged orientation to the host direction — consistent with Probe
P2 (encoder retains base+modifier). Deeper, where frame alignment
survives, Δ geometry is no longer aligned (residual ≈0.94 on the flow
probe and last transformer block) and the single aligned z_pre_eos case
shows Δ shrinkage (ratio 0.65). This localises the composition failure
downstream of the encoder in favourable cases, but n=1–4 at depth and
the null-language parent conditioning forbid a causal claim; patching
(same-checkpoint counterfactuals first, per Neon F7) is the next step,
not yet built.

## Single-row mode smoke (DGX1, PV items)

`--mode single` validated on dgx: B3@500 captures of 7 PV items (6 capped
+ 1 clean control from the A0 taxonomy; the 18 shared-cap set is the
measured-run target next) — 18,672 routing events, 0 errors, `__single`
keys readable by `activation_analysis.load_capture`. W2 PV captures for
the cross-checkpoint read are the immediate next GPU item on dgx1,
followed by cursor/entropy/final-mass comparison on failing vs clean
items (stall vs skip vs clean-park signatures, §27.1 F7).

Not verified: causal patching localisation, per-head routing (head-mean
stored), encoder-internal attention, any claim from the n=1 deep layers.
