Verdict: **NO-GO** for the first `--execute`.

### A. Round-2 findings

1. **BLOCKER — NOT CLOSED** — `family_manifest.py:231-255`. The stub rule only rejects files below 50% of the median. With good checkpoints of 100 GiB and a crashed highest-step file of 60 GiB, the crash file becomes `last` and the previous good checkpoint becomes removable.

2. **MAJOR — NOT CLOSED** — `lifecycle.py:418-435`. `_tail()` can require an extra generic-parent component. A live relative command such as `--run-dir model/run` for `/family/model/run` is not matched, so the run may be pruned.

3. **BLOCKER — NOT CLOSED** — `family_manifest.py:175-207`. A child `config.json`, `args.yaml`, or evaluation file under `run/logs/` can name a parent checkpoint, but `own_record()` discards it. `OWN_LINE` also ignores matching trainer text in unrelated logs.

4. **CLOSED** — `lifecycle.py:562`; the supplied equal-size run-swap test demonstrates that the set hash rejects a different eligible set.

5. **BLOCKER — NOT CLOSED** — `lifecycle.py:439-445`. `tree_in_use()` requires the literal root followed by `/`. A pending entry naming `/actual/family` without the slash, or `$STAGE/family`, can leave the whole active tree prunable.

6. **MAJOR — NOT CLOSED** — `family_manifest.py:235-255`. A newest checkpoint classified as a stub is excluded from `newest_f`; its matching optimizer is then classified `optimizer_intermediate` and can be removed.

7. **BLOCKER — NOT CLOSED** — `family_manifest.py:157-164`. A symlink `records/current -> evaluation.json` is skipped because the link name has no text extension. Symlinked reference directories are also not traversed.

8. **CLOSED** — `lifecycle.py:397-414`; non-`PASS` statuses are conservatively live, and malformed queue structures fail closed. The consequence is over-retention, not unsafe deletion.

9. **MAJOR — NOT CLOSED** — `family_manifest.py:110,166`. Exact-name exclusion remains ambiguous: a genuine `weights.json`, `groups.json`, or `refs.json` containing a parent reference is treated as an audit listing and never read.

10. **MAJOR — NOT CLOSED** — `lifecycle.py:598-612`. If the post-unlink `removed` journal write fails but the subsequent `error` write succeeds, the run continues; the report says the file was removed while the journal has no `removed` event. A later `end` write failure can also prevent any output report.

### B. Additional concrete defects

11. **BLOCKER — unlink race** — `lifecycle.py:584-600`. `O_NOFOLLOW` protects only the final directory component. An ancestor can be renamed and replaced by a symlink after `check()`; `os.open()` then follows it, and the tool can unlink a file in a moved-aside or protected tree.

12. **BLOCKER — incomplete reference scans** — `family_manifest.py:146-166`. `os.walk()` errors on unreadable directories are silently ignored and not recorded. A parent reference in such a directory can therefore be missed.

13. **MAJOR — open-file check fails open** — `lifecycle.py:358-380`. Permission or `/proc` enumeration errors for individual processes are ignored, rather than returning unknown. A root-owned backup or worker process holding a checkpoint open may be missed.

14. **MINOR — byte authorization is incomplete** — the set hash excludes allocated blocks, and the final state check does not compare `st_blocks`. A sparse-file allocation change can make the approved byte total differ from the actual freed space.

The “not `PASS` = live” rule introduces no unsafe deletion defect; it may leave stale failed or blocked entries retaining storage.

### C. Required changes

Before execution:

- Replace the size-only stub/newest logic with explicit checkpoint-completion evidence; ambiguous checkpoints must retain their optimizer and prevent that run from being pruned.
- Narrow `OWN_FILES`/`OWN_LINE`, scan configuration and evaluation records, resolve symlinked files/directories, and fail closed on unreadable reference trees.
- Make root/run matching canonical and boundary-safe for relative paths, `$VAR` templates, alternate prefixes, symlink spellings, and roots with or without trailing slashes.
- Add an exclusive tree/queue lock and use descriptor-relative, symlink-safe traversal through the family root; protect against target replacement between the final check and unlink.
- Make incomplete `/proc` inspection fail closed.
- Make journal failures fatal at every stage, distinguish intent from completed removal, and durably create/sync the journal before deletion.

Residual risk remains for dependencies encoded only as `run@step`, unsupported record types, or records on another machine. Queue and filesystem mutation races also remain unless the worker/tree lock is enforced. I did not run worker tests, inspect real manifests or queues, or perform any deletion. Current code is therefore not verified for production removal.