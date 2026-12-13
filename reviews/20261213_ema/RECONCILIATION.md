# Raw-against-EMA step: two independent reviews and what was done (13 December 2026)

Reviewed: the change of `experiments/nc1/run.sh` (EMA generation), its tests, section 14.1 of
`docs/SUPERVISED_TRACK.md` and the two queue specifications, BEFORE anything was queued. Reviewers, fresh sessions,
same prompt (`PROMPT.md`): Neon, effort high, files inlined (`NEON.md`); Muse through OpenCode, read-only
workspace, enforced (`MUSE.md`; 41 tool calls, all read / glob / grep; workspace hash unchanged). Both: GO WITH
FIXES. The two reports agree on the two blockers.

| finding (N = Neon, M = Muse) | class | what was done |
|---|---|---|
| N1, M1: reading rules name thresholds for three metrics only; the two-seed spread is not a paired null and fails in both directions; rule (b) claimed equivalence | CONFIRMED NEW | section 14.1 rewritten before any generation: gated-verdict flip or exact paired McNemar per arm and panel, pooled and sign rules across arms, paired bootstrap for French, sum over languages for stopping; "(e) not equivalence" |
| N1: no generation-seed control on the Kabyle panels | PARTIALLY CORRECT | the limit is stated; no second-seed control is queued — the pinned launcher always passes seed 11 and the evaluator appends seeds, so a clean single-seed control needs a launcher change; the paired test on identical items is valid under symmetric sampling noise. The two-seed panels (French, parent languages) give the within-weights seed discordance from files that exist |
| N1, M5: French prediction untestable ("`FR3` best" with two arms) | CONFIRMED NEW | narrowed to `FR3` 500 against 1,000 and `FR3` against `FS0` |
| N2, M2: evaluator revision resolved at run time; `gen-lang` could not pin it | CONFIRMED NEW | every entry pins `c89b99e`; `gen-lang` takes an optional revision; `upbn/` is byte-identical at seven of the EIGHT revisions the raw partners recorded. **Corrected by the audit of 13 December (`reviews/20261213_audit/AUDIT.md`, section 3):** the eighth, `9a2c9a4` (K0's zˤ, sˤ, ħ panels), differs in `acquire3.py` and `objective3.py`, which the evaluator does not import; the three files it imports are identical there too. The original sentence said seven and omitted this one |
| N2: anchor EMA may lack encoder tensors | REJECTED WITH EVIDENCE | checked on the checkpoint: 274 `model` and 36 `cpe` tensors in the EMA; the encoder has 36 |
| N2: panels at different paths on the two workers, no checksum | CONFIRMED (no defect found) | SHA-256 of the four Kabyle panels compared on both workers: equal |
| N2: checkpoints may have been removed by `retain` | REJECTED WITH EVIDENCE | all ten exist (checked) |
| N3: `K0-EMA/` reaches an EMA directory with raw weights | CONFIRMED NEW | the arm must be a plain name; lower-case `-ema` refused; tests (6 cases) |
| M3, N6: nothing checks that a `*-EMA` directory holds an EMA generation, also one found complete | CONFIRMED NEW | each generation step reads the evaluator's own record (`contract.checkpoint.weights`) and fails on a mismatch, before scoring; tests |
| N5, M10: unexpanded `$HOME` queued silently | CONFIRMED NEW | `entries.py` expands the prefix and refuses any other variable; test |
| N8, M5: `K0-EMA-QX` has no raw partner | CONFIRMED NEW | raw partner added (`K0-RAW-QX`, 0.25 GPU-hours): K0's q panel is also the 1,000-step partner of the next block |
| N9, M4: tests missed `preserve`, `gen` on EMA, explicit revision, retry, scoring without the variable; skipped below bash 5 | CONFIRMED NEW | 13 more tests; the array expansion is now safe on any bash; the `preserve` cases need GNU `sha256sum` and run on the workers |
| N4, M6: README silent on parent-language and French scoring; `retain` fails on an EMA arm | CONFIRMED NEW (documentation) | README states the scoring steps and that `retain` is not for `*-EMA` arms |
| N6: `preserve` / `gen-lang` have no retry path | ALREADY KNOWN | unchanged: a repeat fails visibly at the launcher's own check; not worsened |
| N10: caveat on seeds of `preserve` / `gen-lang` | REJECTED WITH EVIDENCE | the evaluator's `--seed` is `action="append"`: both 11 and 29 run, as the comment says |
| M7, N11: EMA description imprecise (500-step window, shadow starts from the loaded parent weights) | CONFIRMED NEW (text) | corrected in section 14.1 |
| N11: weight-space distance raw to EMA per module | UNVERIFIED HYPOTHESIS, cheap | owed with the readout (CPU) |
| N12: historical raw partners, window lengths, 12-row panels | ALREADY KNOWN | stated as limits |
No second review round: the fixes are the reviewers' own, each with a test or a recorded check.
