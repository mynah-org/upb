# Tamil B11 failure stratification — 2026-12-15 (coordinator-verified)

Source artifacts (repo-canonical): `reviews/20261204_audit/evidence/runs/dgx2/B11-ta3-eval-20261204T034926Z/gen/{results,per}.json`
(results: 2,480 records = 310 items × 4 models × seeds {11,12}; per: phone lists).
Join key: `(condition, filename, seed)`. Empty = `len(hyp) == 0` in `per.json`
(the `characterise.py` definition behind the historical 6/620 figure).
All counts below were recomputed by the coordinator from those files.

## B11 lora4000, Tamil rows (412 seed-rows = 206 items × 2 seeds)

- Empties: **6**, all `hit_max_frames=false`, 1–2 frames:
  `taf_06796_00078730005` s11+s12 (ref_len 12, twin), `taf_06796_02020380744` s11
  (10, twin), `taf_06796_00019711287` s11+s12 (6, replay),
  `tag_05632_01741948007` s12 (6, replay).
- By speaker: `ta-taf06796` **5**, `ta-tag05632` **1**, other 9 Tamil speakers 0.
- By shortness: ref_len ≤ 16 phones: **6/46 empty**; ref_len > 16: **0/366**.
  Base model on the same rows: **0/412 empty**.
- Ref-length tertiles (cuts at 39 and 64 phones, ties assigned downward:
  T1 ≤39, T2 40–64, T3 >64): T1 **6/142**, T2 0/140, T3 0/130.
  (An earlier rank-tertile assignment in the scouting note gave
  137/137/138 with the same 6/0/0 split; the empties are far from both cuts,
  so the conclusion is tie-rule invariant.)

## Interpretation limits (binding on any later claim)

- **Speaker and length are confounded in this eval:** only `ta-taf06796`
  (12 unique items) and `ta-tag05632` (11) have any ref_len ≤ 16 rows; every
  other speaker's minimum is ≥ 18 phones. The table therefore cannot
  attribute the failures to speaker vs length. Any sentence of the form
  "short items fail" or "speaker X fails" alone overclaims this eval.
- Length axis here is **reference phone count**, not source seconds
  (no source durations in repo records; `duration_s` in results is generated
  duration = frames × 0.08, circular for this question).
- B11 is a LoRA adapter on an earlier staging base: diagnostic evidence
  about short-item EOS/no-phone behaviour, never a G1-continuation control
  or parent (per `HISTORICAL_CONTINUITY_RECOVERY_20261215.md`).

## What would deconfound

A generation-only panel crossing the two short-item speakers with
length-matched items from other speakers (ref_len ≤ 16 exist only for those
two speakers in this eval, so new items must come from other Tamil speakers'
short utterances in the source pool) — or, cheaper, the same items spoken by
matched prompts swapped across speakers (prompt-factorial logic from R49/E2).
Either is a small inference-only block; neither is launched by this receipt.
Worker-side source files if needed: manifest
`fable-upb-staging/run/ta3/eval.jsonl`, audio under `data/ta_raw/wav/`
(paths documented in the audit evidence provenance).
