# Phase 6 disposable checkpoint

The 1.2 GB full-model diagnostic checkpoint is preserved on the Vast lab
machine at:

`/root/upb-remote/artifacts/phase6_full_diag/mixed23_beja_full_100.safetensors`

SHA-256:

`fa7fea3dc7eeb8947fdd0d22fa3b4004b001f71f720723967391269bc267ae43`

The compressed remote copy is adjacent with SHA-256
`50b1c9e4cd30b5d6c35c26edee48f15cf6badc939e3ad681565d44263881aba9`.
The local export contains only marked `.partial` transfer fragments, never a
file named as a complete checkpoint. Recopy from the remote path before use.
