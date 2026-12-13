# Rev8A implementation reconciliation

The requested findings were checked against the complete current files, not only the review diff.

| Finding | Disposition | Evidence |
|---|---|---|
| 1 | CONFIRMED+FIXED | `checkpoint_state_problems` distinguishes a missing flow generator from a missing generator state, and `acquire3.py` determines the requirement from the rebuilt model. |
| 2 | CONFIRMED+FIXED | `open_verified_checkpoint` hashes one open handle, and `acquire3.py` passes that handle to `torch.load` before checking the payload step. |
| 3 | PARTLY | The temporary checkpoint is hashed before publication. The two-file publication gap between the `.pt` rename and index rename remains an interruption edge requiring fault-injection validation. |
| 4 | PARTLY | The byte-stream binding was already present: one `raw` buffer is hashed and parsed. Empty/malformed receipt hashes and source lists now fail closed. |
| 5 | PARTLY | The reported fresh-run overwrite path is refuted by the early non-empty-output guard; orphan checkpoint indexes now also refuse reuse. |
| 6 | CONFIRMED+FIXED | All three JSONL logs are truncated on resume; valid unterminated records are normalized; training telemetry is flushed and synced before a checkpoint save. |
| 7 | CONFIRMED+FIXED | Same-step foreign checkpoints are refused, results track the actual checkpoint path/hash, and non-empty cross-directory destinations are refused using resolved paths. |
| 8 | CONFIRMED+FIXED | The host-copy conversion was removed, so `torch.save` receives the original tensor devices and state-dict container types; `save` now returns `dict`. |
| 9 | CONFIRMED+FIXED | Manifest, exact-integer index, EMA type, boolean numeric, recovery-boundary, zero-total, and invalid-interval cases have pure regressions. |

Pure verification: 30 focused tests passed; the STIT-dependent receipt/rebuild modules were skipped because STIT is not installed in this development environment. No worker, GPU, real-checkpoint resume, CUDA serialization, or interruption fault-injection result is claimed here.
