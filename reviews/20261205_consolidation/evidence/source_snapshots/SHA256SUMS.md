# Historical source snapshot manifest

Captured before any synchronization on 2026-12-05. The archives below are
source/configuration snapshots only; datasets and checkpoints were not copied.

| archive | SHA256 | verified members |
|---|---|---:|
| `stit-integration-dgx1-20261205.tar.gz` | `24125a8e38550730d3ce9e75495576be2428aacbabcb98bc555225329982fa2c` | 73 |
| `stit-integration-dgx2-20261205.tar.gz` | `17c12b06c6a6d89ef95b19aad4d873dda2c8b757b7ef6c8c5199a87cd37870b3` | 173 |
| `coordinator-dgx1-20261205.tar.gz` | `bcbfeae9fe7ad15cd92abbd170c7e2585f7530adb5a622732962e66058ec9cb0` | 80 |
| `coordinator-dgx2-20261205.tar.gz` | `a5819e82c1c65e0fe527ebd2b6a86d63e9aa5508f9922d139a18ee7d7f793eb5` | 85 |
| `stit-986d853.tar.gz` | `b4a8569c5d71ccf3135132b71f313eb4734a3806c5342df3bb7f409e8bbadc5c` | 161 |

For every archive, `gzip -t` and `tar -tzf` completed successfully after
capture. The first coordinator capture used an incorrect path list and is not
part of this manifest; it is not treated as evidence. The two corrected
coordinator archives differ because the DGX queue directories contained
different effective queue files.

The historical STIT archives contain the complete files present under each host's
`/home/gabriele/stit-integration` tree, excluding only the virtualenv/cache
material that is not source. DGX1 contains a partial 73-member tree; DGX2
contains the fuller 173-member tree.

`stit-986d853.tar.gz` is the reviewed canonical integration snapshot staged on
both DGXs after those historical trees were preserved.
