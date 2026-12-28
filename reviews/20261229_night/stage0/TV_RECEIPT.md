# Fixed-Tv voice-prefix permutation — readout (2026-12-28 night)

Design: D3A3000 (EMA), seed 11, 16 items, cfg=2 serving. Only the Mimi
voice-prefix latent frame order is permuted (Tv and the exact frame
multiset preserved; wrapper rev2 hashes sorted per-row bytes — the rev1
row-sum hash failed on the worker under layout-dependent float summation,
cells SA-N28-TV-{shuffle,reverse,swap2} preserved as FAILED, retries as
SA-N28-TV2-*).

Paired median duration ratio vs identity (same item/prompt/seed):

| mode    | median ratio | within ±10% | cap hits |
|---------|-------------|-------------|----------|
| shuffle | 0.746       | 3/16        | 0        |
| reverse | 0.851       | 6/16        | 0        |
| swap2   | 0.950       | 10/16       | 0        |

MEASURED: disordering the voice prefix compresses generated duration,
monotonically in permutation severity (full shuffle > reverse > half-swap).
The sequential voice prefix carries temporal information the backbone
uses; coarse block order (swap2) preserves most of it.

NOT verified: content completeness of the shortened outputs (no ASR/WER
pass on these cells yet) — "shorter" could partly be omission. ASR check
owed before any expressive-fidelity claim. Single checkpoint/seed;
16 items. Data: `tv_readout.json`; worker dirs `exp/nc1/N28TV/identity`,
`exp/nc1/N28TV2/{shuffle,reverse,swap2}`; receipts in each `tvout/`.
