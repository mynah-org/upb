# Storage receipt — night-6 disk-gate recovery (2026-12-17)

Trigger: dgx train entries refused at 22:24 UTC ("free space 374 GB is
under the 350 GB line plus 25 GB needed", SEQREP23C rc=5).

Action (hash-verified deletions of regenerable 6-step smoke checkpoints
only; all JSON results/telemetry/configs retained):
- dgx `R8SMOKE/train/checkpoint_000006.pt` sha256 622deb0790b03983… deleted
- dgx `R8NULLSMOKE/train/checkpoint_000006.pt` sha256 a9f8cd4fd95820f3… deleted
- dgx2 `R8SMOKE2/train/checkpoint_000006.pt` sha256 0960584988b5816a… deleted

Recovered: dgx 374→383 GB free; dgx2 387→392 GB free. Both above the
375 GB train-admission line at recovery time. Smoke checkpoints are
regenerable in ~2 min GPU-steps (6-step recipes on record in
reviews/20261215_research/R8SMOKE_ENTRY_20261217.json and
R8NULLSMOKE_ENTRY_20261217.json); no evidence checkpoint was touched.

Follow-up needed (owner-visible): both workers trend toward the gate
within ~2–4 further training arms. A structural cleanup (hash-verified
duplicates / regenerable gen audio / E1-DERIVED move-aside with receipts,
target ≥450 GB free) is recommended before the next multi-arm block;
not executed tonight beyond the smoke deletions above.
