1. **`run_parent_map.sh` — HIGH: matched-recipe parity is conditional.**  
   With a clean environment, recipe, exposure, saves, seed, rolling option, manifests, language order, and trainer arguments match the parent wrappers. However, `run_wave2_train.sh` honors `POOL_OVERRIDE`, `TRAIN_MANIFEST`, `DEV_MANIFEST`, and `LANGS`; this wrapper hardcodes them. A non-default environment can silently train on different data or language order. Use the same resolution logic or refuse overrides.

   **HIGH:** trailing `"$@"` can override the earlier fixed `--out`, allowing writes outside `$G/runs/PARENT/NAME`. `HF_HOME` also deliberately writes outside that directory. Reject invariant option overrides and enforce real-path containment in Python.

   **MEDIUM:** the canary save schedule is for the full 8,000-step run and does not include step 20. The launcher does not require the checked checkpoint to be step 20. Add an explicit final/checkpoint-at-20 requirement. The unquoted `$RECIPE` is fragile, although it matches the existing wrappers.

2. **`train_parent_map.py` — HIGH: the normal map gate is good, but not fully fail-closed.**

   Clean behavior: missing training keys cause the replacement derangement to raise before training; successful runs require exactly one derangement call and a checkpoint whose arm and map match the declared map. A trainer result of `STOPPED` becomes `STOPPED_EARLY`.

   Problems:

   - It trusts the trainer’s result status and never verifies the actual step count. A 20-step run mislabeled `COMPLETE`, or an early full run mislabeled `COMPLETE`, could pass.
   - Coverage is checked only for the segment list supplied to `build_feature_derangement`, not necessarily dev/host manifests or later corpora.
   - `load_map()` accepts any `COMPLETE` map with the right hash and segment count. It does not require relational mode, zero identity units, zero true cores, or a valid permutation.

   Require explicit canary/full step checks, validate all relevant manifests, and require the relational-map invariants.

3. **`make_relational_entries.py` — HIGH: failure statuses are incomplete.**

   The entries are correctly marked `HELD`; that is a sound queue-level release guard if the queue honors it. The canary pass status `STOPPED_EARLY` and parent pass status `COMPLETE` are appropriate.

   But map-coverage failure produces `TRAINER_EXIT_1`, and the fail list does not contain `TRAINER_EXIT_*`. A full run that stops early produces `STOPPED_EARLY`, also absent from the full-run fail list. Such jobs may remain unresolved rather than fail. Normalize all non-pass launcher exits to a single failure status or add these statuses explicitly.

4. **`iv_table.py` — mostly clean, with a coverage-validation gap.**

   It correctly:

   - intersects reference inventories;
   - computes paired differences only on common scored tokens;
   - uses speaker-cluster bootstrap draws shared across systems;
   - reports scored/unread counts, conservative bounds, and unread change;
   - handles an unread reference system without pretending those tokens are paired.

   It can nevertheless silently drop tokens whose filenames are absent from the panel, silently overwrite duplicate reference records, and return success for an empty intersection. Those cases can hide destroyed or missing tokens. Fail or mark the result inconclusive when panel coverage, duplicates, or minimum inventory counts fail.

5. **`identity_extract.py --model` — HIGH: partial extraction can look successful.**

   It correctly errors when no selected-model file records exist and returns nonzero for missing audio when spans are present. But it can still return success with:

   - selected files but zero token records;
   - token records lacking a matching file or spans record;
   - failed file records whose token outputs contain only null features;
   - missing audio when the spans record is absent.

   It also publishes the partial output before returning nonzero for some missing-audio cases. Track expected file/token keys, require every selected token to have an `ok` file, spans, and audio, and publish only after complete validation.

6. **The relational parent is informative, but not a pure “no structure” control.**

   The prepared map is strong: no true core vectors, no identity units, preserved marked/plain relations, and true modifier/tone mechanics. But its core geometry changes (`8.0` mapped distance versus `6.8` true), so a result also reflects altered geometry/distribution. The untrained pharyngeal row is appropriately shared with the hybrid parent.

   Fix these reading rules beforehand:

   - Primary: relational parent, seen arm, and zˤ-held-out arm on the same zˤ|z panel, compared with matched hybrid, flat, and atomic arms.
   - Require a non-separating parent, a separating seen arm, high coverage, controlled plain-twin false alarm, and low unread rate.
   - Support: relational held-out discrimination exceeds flat/atomic and is non-inferior to hybrid under a predeclared margin. This supports reusable relational modifier mechanics, not “features are unimportant,” identity, or composition.
   - Refute: with parent/seen sanity checks passing, relational held-out performance is clearly at parent/flat level and below hybrid. This supports a need for true core geometry or another hybrid-parent property, not specifically phonetic truth.
   - Inconclusive: failed parent/seen sanity, high false alarms/unread tokens, intermediate results, or intervals that do not resolve the predeclared margin. A zero-containing interval is not equivalence.

   Use two relational maps before drawing a parent-level conclusion; the existing NDR-01 shuffled arm is not a valid negative control.

7. **The joint `{zˤ,sˤ}` holdout is the right targeted test, but does not replace `{zˤ,ðˤ}`.**

   `{zˤ,sˤ}` directly removes the nearest trained sibilant emphatic and tests the interpolation hypothesis. `{zˤ,ðˤ}` leaves sˤ trained and instead tests dependence on a broader voiced-obstruent emphatic neighbor. They answer different questions.

   Run the joint holdout in both hybrid and flat, evaluate both zˤ and sˤ panels, and use parent-relative recall-minus-false-alarm with coverage/unread accounting. A hybrid collapse with flat collapse supports nearest-neighbor dependence; hybrid retention with flat collapse supports broader hybrid composition from other emphatics; neither result establishes consonant identity.

   A good ~10-hour allocation is two relational pipelines (each parent plus seen/held-out arms, about 4 hours) followed by the hybrid and flat joint `{zˤ,sˤ}` arms (about 1.8 hours). Read the current `{zˤ,ðˤ}` result; do not run the q holdout because q appears in the parent corpus.

8. **The atomic 0.42 is correctly not a floor.**

   The `<unk>` row drifted substantially, the held-out and seen atomic rates are similar, and the analogical control is lower. This is evidence about a drifting generic row and/or probe behavior, not a no-information baseline.

   Use a detached, norm-matched random or initial-`<unk>` row that is frozen throughout acquisition, with several random seeds and its own plain-twin false alarm. Do not use a zero vector alone; it may be out of distribution.

9. **`READOUT.md` is mostly disciplined, but a few claims should be softened.**

   The shuffled-arm caveat, shared-parent limitation, identity disclaimer, cross-voice inconclusiveness, and lack of base-model exposure audit are clean.

   Change “an untrained row cannot carry the segment” to “this does not show that an atomic row carries the segment identity”; identity is not calibrated. The listed explanations for the atomic result are not exhaustive. “Composition result” should remain “held-out markedness result” until the relational and causal controls resolve mechanism.

   The single feature-removal cell is a strong ablation result: all tokens remained scored and marked detection fell near the plain-twin false-alarm level. It does not alone establish full necessity, because it could reflect output corruption or interaction-path dependence. Wait for the unread, random-vector, lane/interaction, target/neighbour, and plain-z injection cells.

**Verdict**

(i) **The 20-step canary may run only as a diagnostic**, with its entry still HELD and with an explicit step-20 checkpoint/status check added.

(ii) **Do not release the 2.2-hour parent yet.** Require the corrected containment/parity guards, complete status handling, a valid relational-map check, a passing canary, and the completed necessity/sufficiency readout.

(iii) Next experiments, in order:

1. Finish and read the full necessity/sufficiency intervention table.  
2. Run the relational parent control with two maps and matched seen/held-out zˤ arms.  
3. Run the joint `{zˤ,sˤ}` holdout in hybrid and flat.