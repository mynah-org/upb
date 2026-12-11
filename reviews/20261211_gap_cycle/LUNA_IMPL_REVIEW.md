Read-only review complete; no files were modified or executed.

## Findings

1. **BLOCKER — supplied tree paths are inconsistent.**  
   [`next/build_twin_panel.py:13`](next/build_twin_panel.py:13) imports from nonexistent `../acq/xz`; the tree only has `context/build_xz_panel2.py`. Tests similarly target nonexistent `experiments/r9/next` ([`tests/test_eos_replay.py:8`](tests/test_eos_replay.py:8)).  
   Scenario: importing the twin builder or running tests → `ModuleNotFoundError`; the reported 35/35 mutation result is not reproducible here.  
   Fix: make imports/tests match this tree or restore the expected package layout.

2. **MEDIUM — non-finite intervention values are accepted.**  
   [`intervene.py:97`](next/intervene.py:97) and the scale validation accept `NaN`/`inf`.  
   Scenario: `features={"mod_pharyngealized": NaN}` → a nominally valid spec injects NaNs and can still produce a `COMPLETE` run.  
   Fix: require `math.isfinite` for every numeric feature, scale, and seed-derived parameter.

3. **HIGH — `random_vector` is not norm-matched when the reference feature is not 1.**  
   [`intervene.py:278`](next/intervene.py:278) omits `x[..., rv_col]` from the matched norm.  
   Scenario: zero `mod_pharyngealized` and request a random vector matched to it → intended contribution norm is zero, but a nonzero random perturbation is added.  
   Fix: compute the norm from `enc.mod_scale * g * x[..., a:b] * enc.modifier`, isolating `rv_col`.

4. **HIGH — output-site slerp is unstable near antipodal vectors.**  
   [`intervene.py:306`](next/intervene.py:306) only handles near-zero angles.  
   Scenario: `out[t] = -alt[t]`, `alpha=0` or `0.5` → `sin(theta)` is clamped to `1e-8`, producing a huge vector; even `alpha=0` need not return the original output.  
   Fix: normalize directions, detect both near-zero and near-π angles, and fall back to normalized linear interpolation.

5. **HIGH — intervention launcher has a fail-open crash path and no real clean null-parity gate.**  
   [`intervene.py:375`](next/intervene.py:375) catches only `SystemExit`. A killed/crashed evaluator can leave `results.json` beside `INTERVENED.json`; [`kab_probe_score.py:100`](context/kab_probe_score.py:100) does not enforce the marker or schema. The launcher’s parity is also patched-vs-patched, not clean-vs-null.  
   Scenario: evaluator writes a complete result, launcher crashes before rename → a standard scorer accepts the result.  
   Fix: quarantine `results.json` in a `finally` block, make consumers reject markers/schemas, and run an independent clean baseline for null/non-selecting specs.

6. **HIGH — twin panels use substring matching instead of segment matching.**  
   [`build_xz_panel2.py:30`](context/build_xz_panel2.py:30) and [`build_twin_panel.py:29`](next/build_twin_panel.py:29) count characters.  
   Scenario: `plain="z"`, IPA `d͡z a` → the row is counted as containing a plain `z` despite having no plain-z segment. Geminates and emphatics are similarly conflated.  
   Fix: tokenize with the encoder’s segmenter and compare exact stress-free segment keys.

7. **MEDIUM — valid geminate substitutions are rejected.**  
   [`intervene.py:191`](next/intervene.py:191) strips `ː` before looking up the substitution key.  
   Scenario: `{"zˤː":"zː"}` on `zˤː` → text substitution occurs, then `check_substitution` says the token changed unexpectedly.  
   Fix: normalize substitution keys explicitly or support exact geminate keys; otherwise reject them during validation.

8. **HIGH — identity decoding accepts a matching rival symbol.**  
   [`identity.py:97`](next/identity.py:97) treats every `"match"` as valid without checking `decode_symbol`.  
   Scenario: target `z`, classes `{"z":["z"], "s":["s"]}`, strong `z` window score, `decode_op="match", decode_symbol="s"` → identity is `True`.  
   Fix: require matched symbols to belong to `classes[target]`, just as substitutions are checked.

9. **HIGH — calibration can validate underpowered or unread distractor classes.**  
   [`identity.py:129`](next/identity.py:129) checks minimum count only for the pooled distractors; classes below `min_tokens` are not required to pass rejection. Missing readings count as rejected.  
   Scenario: 20 targets, 10 `s` distractors, 10 `ð` distractors, all rival tokens accepted → pooled counts pass and calibration can still be `validated`.  
   Fix: require minimum counts per distractor class and treat unread tokens as inconclusive, not successful rejection.

10. **MEDIUM — calibration threshold is not actually the largest threshold meeting recall.**  
    [`identity.py:126`](next/identity.py:126) uses `int((1-min_recall)*n)`.  
    Scenario: 101 target scores at 85% recall → it selects the 16th-lowest score, retaining 86 tokens; the next score would retain exactly 85 and be a stricter threshold.  
    Fix: select the highest empirical threshold satisfying the required count, with explicit tie handling.

11. **MEDIUM — identity extraction writes only the top eight symbols while scoring expects all symbols.**  
    [`identity_extract.py:103`](next/identity_extract.py:103) truncates `max_post`; [`identity.py:84`](next/identity.py:84) sums missing symbols as zero.  
    Scenario: a target-class symbol ranks ninth → its posterior contribution disappears, changing identity decisions with `--top`.  
    Fix: store all class-relevant symbols or precompute/store class scores.

12. **HIGH — EOS dump always fails with parent-text control.**  
    [`eos_dump.py:104`](next/eos_dump.py:104) requires traces and records to have equal counts. The evaluator’s parent-text records do not carry `eos_trace` ([`eval_upb_native.py:478`](context/eval_upb_native.py:478)).  
    Scenario: `--base-text-control` with any row containing `text` → valid main traces are rejected as incomplete.  
    Fix: restrict record matching to traced records or explicitly reject this option.

13. **MEDIUM — EOS dump’s seed default contradicts its one-seed contract.**  
    [`eos_dump.py:61`](next/eos_dump.py:61) allows no `--seed`; the evaluator then defaults to `[11, 29]` ([`eval_upb_native.py:292`](context/eval_upb_native.py:292)).  
    Scenario: omitted seed → two trajectories are dumped despite the documented “at most one seed” contract.  
    Fix: require exactly one seed or explicitly support and document the two defaults.

14. **MEDIUM — `split_log` can accept a wrong tail alignment, and dump exceptions are not fully quarantined.**  
    [`eos_dump.py:29`](next/eos_dump.py:29) validates only rounded logit values.  
    Scenario: repeated rounded traces plus an unaccounted hook call after the main loop → the wrong slices still compare equal. Runtime exceptions from the evaluator/hook also escape before the post-processing quarantine.  
    Fix: pin and assert the call structure, add phase/call-count evidence, and wrap the entire run in failure cleanup.

15. **HIGH — EOS checkpoint equality proof is incomplete.**  
    [`derive_eos_ckpt.py:46`](next/derive_eos_ckpt.py:46) compares only `model`, `cpe`, and `ema`, while metadata comparison covers only five top-level keys. Optimizer state, other top-level tensors, extra keys, and most non-tensor entries are unverified; non-tensor state entries can crash at `.dtype`.  
    Scenario: a checkpoint contains optimizer tensors or state metadata → the report can still say `COMPLETE`, or proof crashes instead of reporting failure.  
    Fix: recursively compare complete checkpoint key sets and values, allowing only the two declared head tensors.

16. **HIGH — failed derivations remain consumable, and valid-for-weights metadata is not enforced.**  
    [`derive_eos_ckpt.py:77`](next/derive_eos_ckpt.py:77) publishes the checkpoint/index even when the proof status becomes `FAILED`; [`replace_head` also reshapes before checking size](next/derive_eos_ckpt.py:34).  
    Scenario: malformed head → uncaught `RuntimeError`; proof failure → a standard evaluator can still consume the emitted `.pt`; raw-derived directory run with `--weights ema` silently uses the unrefit EMA head.  
    Fix: validate sizes before reshape, publish only after a complete proof, and make the evaluator refuse unsupported derived-weight modes.

17. **MEDIUM — bias selection has no minimum effective fit sample.**  
    [`eos_replay.py:157`](next/eos_replay.py:157) selects a shift whenever at least one fit item is judged, despite censored/rejected items being excluded.  
    Scenario: 99 censored items and one judged item → a shift is selected from one observation.  
    Fix: require pre-registered minimum judged items and maximum censored/ambiguous proportions.

18. **HIGH — holdout gate does not require feature-level exposure evidence.**  
    [`holdouts.py:117`](next/holdouts.py:117) never consumes the `feature_exposure`/`neighbours` results defined immediately above it.  
    Scenario: `q` is absent as an exact segment but `uvular` was never seen anywhere → exact-segment evidence passes and the holdout can be `READY` despite not testing composition.  
    Fix: require lane-specific feature exposure and nearest-neighbour evidence in the gate.

19. **MEDIUM — MDD fixed realisation depends on list order and lacks edge validation.**  
    [`holdouts.py:91`](next/holdouts.py:91) assigns the fixed Bernoulli outcomes by list position.  
    Scenario: reorder the same speaker counts → different speakers receive the successes and MDD changes; zero counts or `draws=0` can divide by zero.  
    Fix: accept stable speaker IDs/sort deterministically and validate positive counts/draws. The stated bootstrap formula itself is otherwise consistent with its conservative all-tokens-correlated model.

20. **HIGH — shuffled-arm control remains scientifically compromised.**  
    [`encoder.py:159`](context/encoder.py:159) builds the derangement from parent rows, while [`encoder.py:279`](context/encoder.py:279) falls back to the true segment for OOV Kabyle symbols.  
    Scenario: Kabyle-only `zˤ` is absent from `shuffle_map` → its true features remain intact in `hybrid_v3_shuffled`.  
    Fix: derive the map over the intended full inventory, or restrict the scientific claim to the weaker control already recorded in NDR-01.

## Missing tests

- Correct imports from the supplied tree and an actual integration smoke for each launcher.
- Intervention tests for random-vector norms, non-finite specs, language override, multi-row output patching, geminates, antipodal slerp, crash cleanup, and clean null parity.
- EOS dump tests for parent-text control, omitted/default seeds, repeated traces, hook exceptions, and call-order validation.
- Derived-checkpoint tests with EMA/raw keys, optimizer/non-tensor entries, malformed heads, proof failure, and wrong `--weights`.
- Identity tests for matching the wrong symbol, per-class minimums, unread distractors, threshold off-by-one, and `--top` truncation.
- Holdout/twin tests for feature-exposure gating, MDD order/edge cases, `d͡z`, emphatics, and geminates.

The EOS `stop_frame` branch order and raw/EMA head key mapping do match the pinned evaluator. However, the replay tests largely compare against a copied version of the same loop ([`tests/test_eos_replay.py:12`](tests/test_eos_replay.py:12)), and the mutation run covers only pure functions—not launchers, workers, extraction, or checkpoint proofs.

## NDR-05 verdict

The rejection of a sibling evaluator is only partially defensible.

The import-order objection in the design review is wrong: repeated `sys.path.insert(0, ...)` calls put `--cpe-root` ahead of the evaluator directory, and the launcher’s shadow check is useful. Avoiding a duplicated generation loop is also reasonable.

But the launcher is not yet equivalent in provenance safety. The pinned evaluator still records passing source/encoder identity for an in-memory monkey patch, the standard scorer does not enforce the marker/schema, crashes can leave `results.json`, and this code contains no independent clean null-parity run. The residual risk is therefore material: the sibling-evaluator rejection is acceptable only after hardening those fail-closed guarantees.

## Verdict per file

- `next/intervene.py` — **needs fixes first**
- `next/eos_replay.py` — **ready for limited CPU replay smoke; needs fixes before selection/promotion**
- `next/eos_dump.py` — **needs fixes first**
- `next/derive_eos_ckpt.py` — **needs fixes first**
- `next/identity.py` — **needs fixes first**
- `next/identity_extract.py` — **needs fixes first**
- `next/holdouts.py` — **needs fixes first**
- `next/build_twin_panel.py` — **needs fixes first**
- `context/encoder.py` and `context/build_xz_panel2.py` — **needs fixes first for the affected scientific claims**
- `tests/` and `context/run_mutations.py` — **needs fixes first**