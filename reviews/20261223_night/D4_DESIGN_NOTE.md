# D4 design note — prefix-attention head scan (2026-12-23 night)

Goal (ROADMAP D4): test whether any attention head tracks a content
cursor — centre-of-mass over the text prefix advancing monotonically
with realised content, stalling under TRUNC_ONLY, tracking the
stretched completion under RATE_SLOW — as a candidate localisable
plan variable. Pocket-TTS is a single causal stream with a phonetic
prefix (no cross-attention); "prefix attention" = self-attention from
generated positions onto prefix positions.

## Machinery that exists (verified locally)

- `experiments/r9/eos/eos_factorial_gen.py`: instrumented evaluator
  loop recording per-frame `attn [frames, layers, 6]` (mass on
  bos/voice/text/generated, centre of text mass in [0,1], mass on last
  text segment), **head-averaged**. Free-run only (noise-plan
  interventions; no GT injection). Entry shape in
  `experiments/r9/eos/queue_factorial.py`.
- `scripts/guided_per_head_attention.py`: per-layer/head SDPA capture
  (wraps F.scaled_dot_product_attention, recomputes probabilities,
  production output unchanged) but drives its own small guided cases,
  not panel evaluator rows.
- `experiments/r9/next/tf_eos.py`: TF manipulations (BASE/RATE_SLOW
  via --stretch-kind rate-slow / TRUNC_ONLY via --trim-frac 0.5 etc.)
  wrapping the pinned evaluator with EOS silenced and exact logits
  recorded. No attention capture today.

## Gap and chosen route

Head-averaged factorial capture cannot answer the per-head question,
and factorial gen cannot express RATE_SLOW/TRUNC_ONLY. Route: derive
`tf_attn.py` from `tf_eos.py` by adding a per-head SDPA capture hook
(the guided_per_head_attention wrapper pattern) active during the
main generation loop only (parity-probe call excluded, mirroring
tf_eos arming discipline). Outputs per item: per-frame per-layer
per-head [mass_text, centre_text, mass_last_segment] + layout lengths
from the evaluator trace, alongside tf_traces logits.

Smoke order (one entry first, per worker rules):
1. BASE cell, pt panel, 1 entry (few items) — verify capture installed
   (call count > 0), shapes, and that EOS logits match the tf_eos BASE
   cell values for the same items (capture must not perturb outputs).
2. RATE_SLOW + TRUNC_ONLY cells (§71b kinds: rate-slow; trim-frac 0.5
   family as in S71B entries).
3. CPU head-scan analysis: per head, monotonic-tracking score =
   correlation of centre_text with realised content fraction under
   RATE_SLOW (d_manip ~ 0 criterion from ROADMAP) + stall under
   TRUNC_ONLY + specificity vs early-layer/generic controls.

## Falsifiers / gates (from ROADMAP D4, unchanged)

- Localisation supported only if a head (or sparse head set) tracks
  manipulated completion AND terminal-masking reproduces
  TRUNC_ONLY-scale suppression with >=5x specificity vs controls
  (ABL-TERM/SHIFT-END phase 2, separate entries).
- If masking is inert / no head tracks: plan variable is distributed
  or lives in acoustic KV history -> redirect to D3/D5 verifier route.

## Entry construction

Mirror `make_s71_entries.py` exactly (same evaluator pin, checkpoint
D3A3000, panel manifests/items_gt, doubled-brace TAIL), swapping the
wrapper path tf_eos.py -> tf_attn.py (new file under
experiments/r9/next/ after local tests + independent review) and
adding `--attn-out {run_dir}/attn` own-flag handling in the wrapper.
Budget: GPU minutes per cell (TF generation of 100-item panels was
~2-4 min/cell in S71B). NOT ready to queue until tf_attn.py exists,
is reviewed, and the BASE smoke passes identity vs tf_eos logits.
