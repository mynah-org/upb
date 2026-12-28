# E-B end_on_pause prompt-trim A/B — executed negative (2026-12-28 night)

Design (Neon XHigh Q4 rank 1): battery panel (94 items, D3BAR-EMA) with
prompt audios trimmed to STIT speech_end + 0.08 s (94/94 prompts trimmed;
panel sha in `eb_panel_build` worker log) vs identical battery control.
Entry `SA-N28-EB-TRIM3-D3BAR-EMA` PASS (v1/v2 failures diagnosed:
`--languages kab` gen default, then stale-results stub skip — both fixed,
originals preserved under `*.failed_v1v2_20261228`).

Readout: `battery_v3eb_ar.json` (EB3 rows) paired against
`battery_v2.json` D3BARema rows on (filename, seed11), n=94 pairs:
- terminal-silence diff (trimmed − control): median 0.0 s, mean −0.04 s;
  86/94 ties (|diff| ≤ 0.05 s), 3 improved, 5 worsened.
- tails identical: >2 s 20 vs 20 items, >5 s 9 vs 10, caps 1 vs 1.
- per-language median diffs all 0.0.

Verdict: VALID NEGATIVE for this form — prompt-tail trimming at
speech-end+80 ms does not move serving EOS behavior on the self-prompt
battery panel. Scope limits: battery prompts are recording-head splits
(little/no prompt tail silence to remove — upstream #334 targets fixed
5 s prompt cuts that can end mid-word/in silence, a different prompt
policy than this panel's); single seed (11); D3BAR parent only.
