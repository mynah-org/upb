# Raw against EMA on existing checkpoints: queue specifications (13 December 2026)

Rules and predictions: `docs/SUPERVISED_TRACK.md` section 14.1, committed and pushed BEFORE the entries are queued
(the commit that adds this file). `experiments/nc1/entries.py` expands the `$HOME/` prefix of an argument and
refuses any other variable. No entry depends on another: a failed panel does not hold the rest.
| file | worker | entries | estimate |
|---|---|---|---|
| `spec_w1_ema.json` | 1 | 25 | 4.1 GPU-hours (upper bound used by the budget guard) |
| `spec_w2_ema.json` | 2 | 22 | 3.6 GPU-hours |

Queueing, on each worker: `python3 experiments/nc1/entries.py reviews/20261213_ema/specs/spec_wN_ema.json |
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json`, then `bash standalone/start_worker.sh`.
Checked before queueing (2026-12-13): every checkpoint of the specifications exists; the four Kabyle panels have
equal SHA-256 on both workers; the anchor's EMA holds encoder (`cpe.*`) and model tensors; no `*-EMA` directory
exists under the experiment root.

Scoring (CPU, worker 1, after both queues are final):
- Kabyle panels: worker 1 scores its own in the `read` step; worker 2 only generates (`gen`), and
  `bash experiments/nc1/collect.sh ema ARM...` on worker 1 fetches `gen_zx / sx / hx / qx` of the named arms and
  writes the tables.
- Parent-language panels (`gen_pv`): `bash experiments/nc1/preserve_score.sh ARM...` on worker 1 (it fetches the
  directories of worker-2 arms itself).
- French (`gen_fr0500`, `gen_fr1000`): the scorer of the French round (readout 32), with the `*-EMA` arm names.
- `retain` is NOT run on a `*-EMA` arm (it has no training directory) and not on a raw partner before the paired
  table exists.

## Localisation of the raw-against-EMA difference (section 14.2), worker 2
`spec_w2_mix.json` (3 generations, 0.6 GPU-hours estimated). The three diagnostic files are derived on CPU first,
by hand, each with its JSON record beside it:
`python3 experiments/r9/next/derive_weights_mix.py ~/upb-runtime/exp/nc1/K0L/train/checkpoint_002000.pt
~/upb-runtime/exp/nc1/K0L-MIXenc/chimera.pt cpe.` — and `K0L-MIXbb` with `model.`, `K0L-MIXeos` with
`model.flow_lm.out_eos`. Reading: `experiments/nc1/stit_manifest.py` with the five systems (`K0L`, `K0L-EMA`, the
three mixes) on `gen_zx`, then `stit regress --exploratory` per mix against `K0L`.

## Change of 13 December 07:30 UTC, worker 1 (queue edited in place, under its lock)
The `read` step generates and then scores on the CPU inside the same queue entry: the GPU waited about ten
minutes per panel while the probe scorer ran (seen on `G1-RAW-QX`). The 19 entries of this chain and of block N2
that were still PENDING on worker 1 had their step changed from `read` to `gen` (same ids, arms, checkpoints,
panels; the generation is identical): scoring is done by the readout chain (`collect.sh` scores what is not
scored). The four `G1-RAW` Kabyle panels had already run as `read`. The specification files show the steps as run.

## Block E1 (section 14.3): NOT queued until reviewed
`spec_w1_e1.json` (`K0Lcb`, `K0Le`: 14 entries, 3.3 GPU-hours estimated), `spec_w2_e1.json` (`K0Lc`: 7 entries,
1.65). Each arm: gated training, then the zˤ and full q panels and the parent-language panel on raw AND EMA
weights (step `gen`; scoring by `experiments/nc1/readout_arms.sh e1 …`; the stop table by
`experiments/nc1/stit_manifest.py`, `stit regress`, `experiments/nc1/stit_stop_summary.py`).
