# Review reconciliation

| Finding | Classification | Evidence and disposition |
|---|---|---|
| Temporary checkpoint with a crafted sidecar could be accepted | CONFIRMED NEW; FIXED | `_read_checkpoint_index()` now rejects every filename that is not an exact published checkpoint name. `tests/test_resume_checks.py::test_incomplete_save_artifacts_are_classified_but_do_not_block_previous_resume` passes `.pt.tmp`, `.json.tmp`, checkpoint-only, and index-only artifacts as sources and requires refusal. |
| F7 did not kill a child after the index write | CONFIRMED NEW; FIXED | `test_F7_during_and_after_index_write_before_fsync_and_killed_child` now kills at both `during_index_write` and `after_index_write_before_fsync`. |
| P2 did not directly test source refusal for every leftover form | CONFIRMED NEW; FIXED | The same resume-check regression explicitly checks all four incomplete artifact forms and confirms the previous valid checkpoint remains usable. |

The reviewer's positive confirmation of the section 9 order is supporting review evidence, not an independent
runtime or worker verification.
