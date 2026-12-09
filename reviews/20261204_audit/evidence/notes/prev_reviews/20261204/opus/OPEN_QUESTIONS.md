# Open questions the snapshot cannot resolve, and what would resolve them

Paths: `R/` = `~/source/personal/mynah-s2s/research/upb/`, `EA/` and `EB/` = `~/upb-codex-review/evidence/worker{A,B}/regression/night/`.

## 1. Is H1's "BOUND" a property of the model or of the probe?
- **Why it is open.** The Kabyle probes are validated only on Kabyle speech. The real-speech false alarm in host
  languages is low for q (`R/overnight/reuse_h1.md` §3), but nobody has measured whether the probes *detect* a real q
  produced by a non-Kabyle voice. Low hits on host voices with flat false alarms (the pattern found by
  `h1_2x2_hit_fa.py`) is exactly what a probe that misses non-Kabyle voices would also produce.
- **What would resolve it.** Run the probes on real native q, ħ, ʕ and emphatics from non-Kabyle speakers (Arabic),
  and on the plain twins. Needed: hit ≥ .8 and false alarm ≤ .15 on held-out speakers. Recorded as a STIT
  `contrast-validate` cell, cross-voice. A small listening pack (20 host-voice items, edited vs control) is the
  fallback.

## 2. What exactly in the voice prompt binds the acquired phone: speaker identity or the prompt's phonetic or accent content?
- **What would resolve it.** Experiment X2 in `OPUS_REVIEW.md` §C: Kabyle and host prompts, each intact vs
  content-scrambled, on the H1 2×2 items, with the floor model as control. Generation only, under about 30 GPU-min.

## 3. Would a capability taught by two donor languages (or many more speakers) be reusable?
- **What would resolve it.** X4 (one-donor vs two-donor vs many-speaker arms at equal marked-token counts), read with
  the H1 protocol. Needs an Arabic dataset with emphatics labelled, plus STIT `inventory`, `scan` and
  `training-contract` PASS. Not in the snapshot.

## 4. Does the corrected-replay fix generalise beyond Tamil at 1500 steps?
- **Data.** The corrected Kabyle replay-only arm at 4000 steps: content +.068 [.042, .100], empties +.132
  (`EB/adapt_gate_K1-kab1b-eval-2-20261204T022144Z.txt`). The corrected Tamil replay1500: empties +.106
  (`EB/adapt_gate_B9-ta3-eval-20261203T221345Z.txt`).
- **What would resolve it.** A step sweep of the replay-only arm (500 / 1500 / 4000) on both replay sets, with an
  EOS-head refit cell. If the empties vanish with the refit, the second mechanism is frozen-head drift. If content
  damage grows with steps at equal rows, it is overfitting to a small replay set.

## 5. Is K2's "language / lexical prior overrides the symbol" real under clean prompts?
- **What would resolve it.** Re-run the four K2 sets (`data/ctrl/*`) with independent same-speaker prompts, and with
  continuation prompts that end before the edited word. Same reader, same rule. Until then, the motivation for a
  language-realisation component is UNSUPPORTED.

## 6. Do the Tamil table-only gains on ʈ / ɖ come from the Hindi code in the backbone?
- **What would resolve it.** On CPU, compare the cosine of the learned Tamil table rows (ʈ, ɖ) with the Hindi rows
  against random rows as control, and against ɻ (no donor). Optionally a contrastive check on a copy of the backbone
  with the Hindi-specific directions ablated (expensive).

## 7. Can the encoder compose a feature it was never trained on (pharyngealised) for a held-out phone?
- **What would resolve it.** Q5 / X6: realignment with sˤ or tˤ removed. Needs a validated sˤ or tˤ probe cell first
  (tˤ has none and sˤ is thin, per `EB/adapt_gate_KC-…txt`). Otherwise, hold out zˤ.

## 8. Does adapter merging (Tamil + Kabyle deltas) preserve both acquisitions without joint training?
- **What would resolve it.** The merged-delta candidate (`OPUS_REVIEW.md` §B, I1), read with the full gate in both
  languages and 5b (prior acquisitions). CUM3 results, when they land, answer the trained alternatives.

## 9. Are the 23 original languages' contrasts preserved by acquisitions?
- **Why it is open.** Every gate reports `5c original languages NOT_MEASURED`.
- **What would resolve it.** Validated probe cells for a few original-language contrasts that are adjacent to the
  acquired ones: Hindi ʈ / t and ɖ / d (next to Tamil); French ʁ and German x / h (next to Kabyle ʕ and ħ); Korean
  "q" labels (an audit first).

## 10. How much did window-of-target items shape the EOS refit head?
- **What would resolve it.** Refit with those items swapped to `data/eval_clean/clean` prompts, then the a9 table
  again (`R/overnight/eval_recovery2.md` §5).

## 11. Ejective exposure in Mixed23: 84,404 tokens or none?
- **Why it is open.** `R/DIRECTION_20261203.md` §6 says ejectives are present (am, xh, ha, zu); the snapshot's
  `mixed23_exposure.json` has no kʼ, tʼ or pʼ entries.
- **What would resolve it.** Re-run `stit atlas` on the Mixed23 manifest and record which notation the tokens use.

## 12. Results after the snapshot
- **Not in the snapshot:** the PX full gates and selectors, the TAE evaluation (Tamil head refit) and CUM3. Read them
  before acting on §B.
- **Specifically:**
  - whether the Tamil head refit removes the short-item empties without hurting acquisition;
  - whether KC passes on the extended items;
  - CUM3 per-arm forgetting.
