# A20G matched compositional holdout

Recorded 2026-12-05 from DGX1 (`spark-950f`). The complete machine-side
comparison is `matched_comparison.json`, SHA-256
`55e970617068b84d4ed6599bf71228efe7b788bf2b10a4cef0947f52944b4e55`.

## Contract

All three arms used the same teacher (`sha256:
7c4df57192d06daf5e353981a6278c5c00dd4955afbe4d9fd452574e47c24c4d`),
tokenizer (`d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`),
holdout `/ɡ/`, 1,090 removed training rows, 3,419 retained rows, 305 seen
and 219 held-out evaluation rows, seed `20261201`, evaluation seed `424242`,
800 steps, batch 8, layers 4 and 12, and feature version 1. The source
identity was `canonical_commit=91fa20f`; STIT source check passed.

| arm | checkpoint SHA-256 | final held-out total | z MSE | artifact status |
|---|---|---:|---:|---|
| factorized | `c505eb9d24b7bd966baa3f6f30f9733856eb57423de6b4dcab4865729af6fc3f` | 0.082482 | 0.001208 | READY; scientific INCONCLUSIVE |
| shuffled | `53e006bcad7e3bf3253491d5a9e60794178178da139126a0493a7eb2c27979ea` | 0.092234 | 0.005303 | READY; scientific INCONCLUSIVE |
| atomic | `6c4a2e374a34b489f9ba317f269ec411f4f227ba6a2aa41e232dd8ddc5dc18a7` | 0.092567 | 0.005530 | READY; COMPLETE |

Factorized therefore improves teacher-forced held-out total loss by
`0.009752` versus shuffled and `0.010085` versus atomic. This supports a
representation/objective benefit in this matched cell only. It is not an
acoustic acquisition result, because no free-running calibrated STIT acoustic
readout, preservation readout, or independent contrast evaluation was run.

The original per-run verdicts remain unchanged. The factorized artifact
contract was repaired without retraining: its existing verifier reported no
errors and provenance now records `artifact_state=READY`, `verified=true`.
Factorized and shuffled have 895,233 trainable parameters; atomic has
880,385, so atomic is a capacity control rather than an exact parameter-count
match.

Machine-side run directories:

- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A20G-cpe-contextual-factorized-20261205T171322Z`
- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A20G-cpe-contextual-shuffled-20261205T174019Z`
- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs/A20G-cpe-contextual-atomic-20261205T175125Z`
