# Canonical STIT source-identity manifests

## Current main baseline — 2026-12-05

The current admission baseline is the public `mynah-s2s` `main` commit
`8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`. It is staged independently as
`/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-8b6cc4b` on both
hosts. The older `source_identity_*_final.json` manifests below remain valid
historical admission records for the immutable `c6b6f4b` runtime archive and
are not rewritten.

| host | source manifest | STIT | G2P/frontend smoke | Mixed23 model | tokenizer | capability JSON |
|---|---|---|---|---|---|---|
| DGX1 | `source_identity_dgx1_main_8b6cc4b.json` | `986d853` | PASS; hashes match | `08d0698a…` | `d2acc81a…` | `73879a2a…` |
| DGX2 | `source_identity_dgx2_main_8b6cc4b.json` | `986d853` | PASS; hashes match | `08d0698a…` | `d2acc81a…` | `73879a2a…` |

The full model hash is the immutable Mixed23 `model.safetensors` SHA-256
`08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e`; the
tokenizer hash is
`d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f`.

These manifests pin the reviewed STIT integration snapshot staged on both DGX
hosts after the historical source trees were archived. They are admission
evidence for future runs, not retroactive claims about completed experiments.

| host | source commit | staged path | manifest SHA256 | identity check |
|---|---|---|---|---|
| DGX1 | `986d85379f77aab498ef5d83f3a22edce0c46ca2` | `/home/gabriele/fable-upb-staging/stit-baselines/986d853` | `8b34c9cfa9a91ecc18537a31bccce7007b5950dd4b83a5f609037dbff4247692` | PASS |
| DGX2 | `986d85379f77aab498ef5d83f3a22edce0c46ca2` | `/home/gabriele/fable-upb-staging/stit-baselines/986d853` | `6bea651a61bca5851e6e38664e4add19d8fd4eb17e1fa7c627a16534084b9309` | PASS |

The source archive is `stit-986d853.tar.gz`, SHA256
`b4a8569c5d71ccf3135132b71f313eb4734a3806c5342df3bb7f409e8bbadc5c`. Both
hosts imported the same declared module hashes, produced the same capability
JSON hash, and passed the canonical suite with `490 passed, 1 skipped`.

Future admission must invoke `scripts/check_source_identity.py` with the
host-local manifest and set `PYTHONPATH` to the staged `src` directory. The
historical `/home/gabriele/stit-integration` trees remain preserved for
reproduction and are not overwritten by this baseline.
