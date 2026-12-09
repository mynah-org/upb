# Migration plan: the v2 phonetic frontend on the workers (conditional)

Written 2026-12-04. **Nothing here is applied before the matched micro-training passes** (PREREG_MICROTRAIN.md:
decision PASS). FAIL or INCONCLUSIVE → no switch.

## Frozen, whatever the result

- **Released checkpoints and their serving**: Mixed23 `v3-mixed23-n-14250`, AFR7 `africa-a6-11000`, the UPB encoders
  (UPB-23, -seed2, -7) and every archived milestone. Their manifests carry no `g2p_tables`, so the engine serves them
  with `g2p/v1` (frozen, byte-identical to the pre-versioning tables, checked by `test_g2p_versions.py`).
- **The original frontend and manifests**: `pilot_xhsn/data_N/` and its latents, the `code-*` snapshots under
  `~/frankenstein-lab/` (all carry the pre-review tables), `g2p_mit_relabel/` (relabel v7, kept as history).
- **Running experiments** (V-NAT, VI-B, U7, r1 acquisition, the Kabyle / Arabic donors): keep their frozen code and
  labels; none reads v2. The analyses of the released backbone keep pointing at the original labels
  (`regression/eval_recovery/build_eval_clean.py`, `regression/mk_replay_split.py`, `regression/donor_atlas/*`,
  `regression/atlas/mixed23_exposure.json`, `regression/stit_integration/mixed23_scan/scan_meta.json`).
- **The micro-training arms** themselves (`g2p_microtrain/arms/{OLD,NEW}`): read-only after the readout; NEW is an
  experiment, never a release.

## Switched for FUTURE trainings only (after PASS)

On both workers, for new runs only (new directories, never in place):

| item | from | to |
|---|---|---|
| code snapshot | `code-px-28a5f93` (phon-v2) | a new `code-*` snapshot of phon-v2 merged with `g2p-tables-relabel` (contains `g2p/v1`, `g2p/v2`, `ipa_structure.py`, `label_words.py`, the v2 boundary rules); its commit recorded in every arm's FRONTEND.json |
| training manifest of the nine African languages | `pilot_xhsn/data_N` | `g2p_microtrain/manifests/mixed23_data_N_v2_<commit>/NEW` (the exact manifest the micro-train passed with); a different snapshot = a new relabel + new preflight |
| exclusion list | none | the relabel's `EXCLUDED.tsv`, applied to every arm of a comparison |
| profiles | `profiles/africa.json` (sw / am `espeak`, no version) | a NEW profile file declaring `"g2p_tables": "v2"` and `g2p: rules` for zu xh sn yo ha lg rw sw am (the old profile stays as the record of the runs it made) |
| labelling / lexicon / samples / eval | `--g2p rules` (v1) | `--g2p rules --g2p-tables v2` (`ipa_words.py`, `build_lexicon.py`, `smoke_config.py`, `fleurs_eval.py`) |
| freezing a model | `freeze.py` | `freeze.py --g2p-tables v2` → manifest `"g2p_tables": "v2"` (serving then loads v2); ship `g2p/` (v2 tables + pre/rewrites) and a `lexicon/` rebuilt with v2 |
| evaluation sets / lexicons | built with v1 | rebuilt with the same snapshot (v2) for models trained on v2; v1 sets kept for v1 models |
| UPB replay split | original labels | regenerated from the v2 manifest only if UPB is retrained on v2 labels |
| UPB segmenter / features | default v1 in some scripts | `feature_version=2` pinned in segmentation and vectorisation, holdout helper with the configured version (UP2) |

Worker specifics:
- **dgx2 (worker B)**: holds the manifests, the harness and the code snapshots; it is where `finalize.sh` runs.
- **dgx (worker A)**: copy the snapshot and the v2 manifest directory with their SHA256SUMS (verify after copy);
  the latents stores are the same files (paths in the manifest; check they exist on that host before any gate —
  the original Mixed21 failure was missing audio with present latents). `data_gate.py check` on that host, never
  a gate copied from the other machine.

## Before merging `g2p-tables-relabel` into `main` (engine)

- The versioning is in place (serving reads the manifest; default v1), so the merge no longer changes released
  behaviour. Still to carry: the phon-v2 serving code reads a `frontend` key from FRONTEND.json-derived manifests;
  the merge of phon-v2 must keep `g2p_tables` beside it.
- Pre-existing, unrelated to v2 (found by `label_checks.py`): the engine's v1 serving frontend does not strip
  punctuation inside words, the phon-v2 frontend-2 cleaner did; for xh / sn about 3 % / 1.5 % of the training
  utterances differ (e.g. `emininzi,ubunɡanɡamʃa`). This concerns the released models' serving parity: a separate
  fix, versioned, decided by the owner.
- Published docs (`labs/phoneme_tts/README.md` and the model cards): the REFERENCE_AUDIT.md items; card / manifest
  wording on the HF repos is a docs-only change and is not part of this migration.
