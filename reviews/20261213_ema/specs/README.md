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
