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
