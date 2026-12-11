# Repository and execution consolidation — 2026-12-05

This is the bounded reproducibility consolidation performed before new major
training or public release work. No running job was interrupted, no checkpoint
or dataset was copied, and no public push or upload was made.

## Before/after version matrix

| component | before / actual execution | reconciled local state | synchronization state |
|---|---|---|---|
| `mynah-s2s` root | branch `lab-lexdiag`, HEAD `da7e46a13f0b0a74372a11d192f05e1e66490b8c`; dirty `.gitignore` plus untracked research/runtime material | preserved; no unrelated root changes merged | local only |
| UPB research repo | branch `research/upb`, HEAD `3cc0555f10630aa29acc9761f8352dc638372c7f`; tracked and untracked campaign changes | selected consolidation changes are isolated; historical dirty work remains preserved | local only |
| G2P v2 candidate | measured overnight at `3cab5b8`; SW/AM fixes were dirty | committed as `ab7f155` on `g2p-tables-relabel`; 826 tests pass | local only; overnight evidence remains 3cab5b8 |
| official STIT public main | `06ba2d8e3e7204b1a3d68f6aef685325e3a814e8` (verified with `git ls-remote`) | local integration branch `986d85379f77aab498ef5d83f3a22edce0c46ca2` is the reviewed research baseline; 487 tests pass, 4 skipped | no public push |
| official STIT local checkout | branch `mvp`, HEAD `5db1a432da5b569b56d68fdd8a523a4d201f6f54` | retained as a separate historical/local branch; not merged blindly into integration or public main | local only |
| DGX1 STIT | `/home/gabriele/stit-integration/src/stit`; Python 3.12.3, NumPy 2.5.4, SoundFile 0.14.0, Torch 2.10.0+cu130; partial tree, no CLI/tests | immutable source archive preserved; canonical `986d853` staged at `/home/gabriele/fable-upb-staging/stit-baselines/986d853` and imported via its `src` path | old runtime preserved; not overwritten |
| DGX2 STIT | same import root; Python 3.12.16 and same NumPy/SoundFile/Torch; fuller tree, `SOURCE_COMMIT=b48ea48` marker | immutable source archive preserved; canonical `986d853` staged at `/home/gabriele/fable-upb-staging/stit-baselines/986d853` and imported via its `src` path | old runtime preserved; not overwritten |
| coordinator / worker | coordinator HEAD `9970c8e0dd8fa7f4dba5a340b34d3249013ea72c`, dirty; worker command says `--commit 91fa20f`, but `91fa20f` is not a Git object there | active `queue_worker.py` recovered locally at hash `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c`; legacy local copy retained at `25a55e...` | active workers preserved; operational label remains unverified |
| runtime collector | remote and local hash `64c8271b09c86434e359091bff2792184c8d229572230ee538565156727da2cb` | no code drift | parity already present |
| phonetic evaluator | local old hash `e135deb...`; remote path-default fix hash `588b817f16f8ea8ff9cca5fb1537e16abfaca8c4d82f60cdb55043a35d5b8fb2` | one-line path fix applied locally and syntax-checked | local recovery; no GPU rerun |
| UPB/Pocket source | `upb-remote` HEAD `daf8d3e4824ea0ce048f8ecd58d079df26aa6f53`; Pocket-TTS HEAD `9c26eb08dcdc4b2bcec88036f0e97f55db676610` | treated as immutable source anchors; generated remote artifacts remain separate | no source replacement |

The worker's `--commit` argument is currently only copied into provenance by
the worker; it is not verified against Git. It must not be used as evidence of
the source revision.

## STIT semantic reconciliation

The actual DGX trees are a hybrid, not either declared `b48ea48` or the Mac
integration tree:

- `capabilities.py`: DGX2 adds the lossy-scorer/ blind-recogniser case that is
  already present in the Mac integration branch. This is registry/discovery
  metadata, not a metric change by itself. DGX1 lacks that case.
- `rescore.py`: DGX2 matches the Mac integration implementation; DGX1 is an
  older fork. DGX2 removes suprasegmentals from recogniser-blind marks, excludes
  prefix bases from the blind-base set, retains the condition in marked-phone
  aggregation, and reports `UNSUPPORTED` rather than counting an unmeasurable
  marked phone as an exact error. This changes scoring denominators and can
  change verdicts: **high scientific impact**.
- `segmentation.py`: DGX2 matches Mac integration and defines `PREFIX_MARKS`
  from the phoneme prefix inventory. DGX1 has a pre-prefix-mark variant. This
  changes IPA segmentation and the set of bases considered recogniser-blind:
  **high impact for phone scoring and rescore outputs**.

Other important drift is shared by both DGXs: their `regress.py` is the older
`b48` implementation rather than the integration revision with adaptation/EOS
short-stratum gates; `recognition.py`, `genaudio.py`, `atlas.py`, `cli.py`,
`segcheck.py` and `phonemes.py` form a mixed snapshot. The DGX trees do not
contain the integration-only `speech_bounds.py`, `training_contract.py` or
`coverage_loss.py`. These differences are not cosmetic and must be recorded
when interpreting any result that used those code paths.

## Historical experiment qualification

| evidence family | host/implementation evidence | current qualification |
|---|---|---|
| G2P matched adaptation | Worker B/DGX2; STIT output says `0.1.0`, but no source hash or import path is recorded in the JSON | label/replay result remains usable for its declared endpoint; STIT preflight provenance is incomplete and is not a clean reproducibility claim |
| G2P checkpoint × inference-label factorial / AMX | recovered diagnostic readouts contain no decisive STIT evaluator identity | no STIT rescore claim is made; original diagnostic verdicts preserved |
| A20/A20P/B20 | Worker A/DGX1 STIT reports record tool version only; raw source hash is absent | original verdicts preserved; contract/probe interpretation requires evaluator-source qualification before promotion |
| Tamil/Kabyle acquisition and cumulative preservation | reports record STIT `0.1.0` and calibrated cells, but not the imported module hashes | retain verdicts and calibration cells; source-dependent gate results are candidates for bounded retrospective comparison |
| voice-conditioning / host-transfer | evidence includes a copied `stit_06ba2d8` source tree, tied to public main | this subset has the strongest evaluator provenance; do not silently substitute the DGX trees |
| EOS, duration and gross-generation gates | reports contain tool version and raw observations in several runs, but source/import hashes are inconsistent | original verdicts stand; corrected readouts must name the exact evaluator snapshot |

The G2P preflight `tool_version` is not evidence that all STIT source files
were at the same revision. Conversely, the missing source hash does not by
itself invalidate a result; it makes the result **provenance-incomplete**.

## Recovered implementation and tests

- The active remote queue safeguard implementation was copied after review to
  `scripts/queue_worker.py`; the pre-safeguard local implementation remains as
  `scripts/queue_worker_pre_safeguards_20261130.py`.
- `runtime_collector.py` and `evaluate_decoded_audio.py` were byte-identical
  local/remote. The remote `phonetic_evaluator.py` path-default correction was
  applied locally.
- `check_source_identity.py` now provides a small fail-closed admission
  preflight for future manifests: actual imported origins, source hashes and
  dependency versions are checked, rather than trusting `SOURCE_COMMIT`.
- `queue_worker.py` now accepts a `source_identity` manifest field and runs
  that check before any ordinary preflight or main command. A local positive
  smoke test recorded `source_identity_rc=0` and PASS; an interpreter mismatch
  recorded BLOCKED and did not start the main command. The reconciled worker
  (SHA256 `2b77e86d...`) and helper are installed at the already-active
  coordinator path on both DGXs; the pre-change worker (`0cc267...`) is
  preserved under `evidence/coordinator_sources/`.
- Local checks: G2P `826 passed`; STIT integration `487 passed, 4 skipped`; UPB
  Python syntax compilation passed; queue-worker `--help` and `py_compile`
  passed.
- Historical source archives and SHA256/member-count checks are in
  `reviews/20261205_consolidation/evidence/source_snapshots/`. The corrected
  canonical STIT archive is `stit-986d853.tar.gz`, SHA256
  `b4a8569c5d71ccf3135132b71f313eb4734a3806c5342df3bb7f409e8bbadc5c`.
- The DGX-specific source-identity manifests are persisted in
  `reviews/20261205_consolidation/evidence/source_manifests/`: DGX1 SHA256
  `8b34c9cfa9a91ecc18537a31bccce7007b5950dd4b83a5f609037dbff4247692`, DGX2
  SHA256 `6bea651a61bca5851e6e38664e4add19d8fd4eb17e1fa7c627a16534084b9309`.
  Both manifests passed on their target host, with identical imported source
  hashes and capability JSON SHA256
  `73879a2a617497721a52eb121a7c31b9886d4be8b23c7d7e14dc6370dc3ee099`.
- The canonical STIT test suite passed identically on DGX1 and DGX2: `490
  passed, 1 skipped`. This establishes a tested future baseline; it does not
  rewrite the provenance of historical runs.

The broader training/inference/tooling reconciliation is recorded in
`reviews/20261205_consolidation/EXECUTION_SOURCE_MATRIX.md`. It found and
resolved the actionable UPB adapter drift: the local versioned copies now
include DGX2's manifest-path and JSON-serialization fixes, and those four
adapters were synchronized to both coordinator paths with remote compilation
passing. The DGX2-only `pocket-delta` trainer remains an explicitly pinned
experimental exception; it was not silently promoted to the universal runtime.

## Bounded retrospective evaluator comparison

The saved A20 held contract report was replayed against the same DGX1 manifest
without training or audio regeneration. The old imported tree
`/home/gabriele/stit-integration/src` cannot expose the historical
`training-contract` command at all (exit 3: command absent), despite the saved
report's `stit 0.1.0` marker. The canonical `986d853` tree ran successfully.
Its semantic fields exactly matched the saved A20 held report: 2,632 rows;
2,632 independent same-speaker rows; relation PASS; boundary UNSUPPORTED;
transcript WARNING with 261 heuristic rows; speaker/composition/integrity PASS;
overall WARNING. The replay output hash is intentionally not treated as an
historical artifact hash because serialized headers contain runtime paths.

This is a material reproducibility qualification, not evidence that the A20
scientific conclusion is false: the original report is preserved, the old
runtime is preserved, and the same endpoint is reproduced by the canonical
tree. Further retrospective rescoring should use saved raw observations and
be expanded only if a denominator or verdict changes.

## Genuine blockers before declaring the baseline complete

1. Add source-identity manifests to the next queue admissions and verify them
   on both hosts. Existing historical jobs cannot be retroactively given a
   source hash that was never recorded. The worker enforcement is installed,
   but the held historical queue entries remain unchanged by design.
2. Perform the bounded retrospective evaluator comparison on one calibrated
   Tamil/Kabyle raw-observation subset; expand only if a denominator or verdict
   discrepancy is observed. The A20 contract comparison above is complete.
3. Commit this consolidation in the UPB repository and preserve the official
   STIT integration branch. Public main, HF cards and GitHub release material
   remain untouched pending owner approval.
