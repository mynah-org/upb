# Readout tools of the raw-against-EMA diagnostic: independent code review and what was done (13 December 2026)

Reviewed at commit `12875a8` (Neon, effort high, files inlined; `PROMPT.md`, `NEON.md`): `paired_weights.py` GO WITH
FIXES, `paired_recognition.py` NO-GO, `readout_ema.sh` NO-GO. The French paired table made earlier the same day
with the first version (`c9_french_paired_*`) used readouts with one condition, every item with its cap field and
every sentence on both sides: none of the defects below changed it (re-made with the corrected tool before it is
quoted anywhere).
| finding | class | what was done |
|---|---|---|
| `paired_weights.py`: only the joint outcome of the target was paired; the pre-registration reads ħ and q by the probe alone | CONFIRMED NEW | outcomes `marked` and `identity` added; a test checks all five counts against `joint_table.py` on the same rows |
| a repeated token key silently overwrote; a missing position was accepted | CONFIRMED NEW | error; tests |
| an empty or unmatched side vanished from the output with exit 0 | CONFIRMED NEW | printed, listed under `unusable_pairs`, exit 4; test |
| the sign rule needs "every arm in the same direction", not the sign p alone | CONFIRMED NEW | `all_arms_second_higher / lower` in the output |
| tokens missing on one side are not counted as failures; token-level and pooled tests ignore clustering | ALREADY KNOWN, stated | in the tool's description and in the readout |
| `paired_recognition.py`: a missing cap field read as "not at the cap" | CONFIRMED NEW (the real files hold the field: checked) | a missing field is an error; test |
| several conditions pooled into one sentence unit | CONFIRMED NEW | refused without `--condition`; test |
| crash on a language present on one side only | CONFIRMED NEW | reported, exit 4; test |
| the two means and the mean change on different item sets; no all-languages total; bootstrap with a dozen sentences | CONFIRMED NEW | means on the items known on both sides; an `ALL` row; the t interval under 30 sentences; tests |
| `readout_ema.sh`: the wait ended at once on an empty or foreign listing; a failed ssh hid the peer's failures | CONFIRMED NEW | the wait reads the two specifications through `queue_final.py` (empty, unreadable or without the entries = not finished); tests of that function |
| a missing arm or panel could still end in `ema.DONE`; notes and markers carried over between runs | CONFIRMED NEW | expected pairs per panel are listed and each missing one is a reason; notes are per run; old markers are moved aside; DONE only with no reason at all |
| log-grep gate | CONFIRMED NEW | replaced by exit statuses and the explicit pair checks |
| no automated test of the shell chain itself | CONFIRMED, open | its decisions are in tested Python (`queue_final.py`, the tools' exit statuses); the chain's first real run is watched |

## Second review (Muse, enforced read-only workspace; `PROMPT_SECOND.md`, `MUSE_SECOND.md`): the small tools added later the same day
| finding | class | what was done |
|---|---|---|
| `readout_arms.sh` could write DONE when the parent-language scorer or the collection skipped an arm (both return 0 then) | CONFIRMED NEW (BLOCKER; the two chains started with it were waiting, none had finished) | the chain now checks, for every generation the two specifications list, that the file its table is made from exists; the waiting chains were restarted with the corrected script |
| `queue_final.py`: a dependency block counted as final although the worker releases it when the dependency passes; an empty specification was "finished" | CONFIRMED NEW | a block is final only when a dependency ended without passing; an empty specification is never finished; tests |
| the wait limit was not validated (a non-number aborted without a marker; a variable name made the wait unbounded) | CONFIRMED NEW | checked as a number in both chains |
| `stit_manifest.py`: systems were not checked to be the same panel; seed and recorded weights not validated; an empty file counted as audio | CONFIRMED NEW | identical (item, seed) sets with the same text and language across systems, integer seed, recorded weights, non-empty file; tests |
| `derive_weights_mix.py`: a prefix matched by characters, not by name parts; an empty prefix list wrote a raw copy under a diagnostic name; the source's EMA stayed in the file, so an evaluation on EMA weights would silently be the pure EMA | CONFIRMED NEW (the three files in use were made with whole-part prefixes and are evaluated on raw weights) | whole name parts only; an empty list is an error; the mix file holds no EMA; tests |
| `run.sh`: the weights record is checked, the checkpoint is not — a complete directory made from another checkpoint under the same arm and panel would be reused | CONFIRMED NEW, OPEN | not changed while both queues depend on the runner; every arm name of the queued chains is new. To be closed at an idle boundary: compare the recorded checkpoint hash with the checkpoint given |
| `collect.sh` / `preserve_score.sh` return 0 with an arm missing; `score` and `export-parity` outside the weights check | CONFIRMED, by design of those tools | the chains no longer rely on their exit status alone |
