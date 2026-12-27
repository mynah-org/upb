# Gallery27 metadata backfill — evidence summary (2026-12-27)

Worker CPU only (`$STAGE/cpu.sh`, STAGE=`~/fable-upb-staging`), read-only
sources. Scripts + audit JSONs in `~/upb-runtime/staging-gallery27/`
(`scripts/scripts_assemble_pool.py`, `assemble_audit.json`); mirrors of
key evidence in `evidence/` next to this file. No text was invented:
every backfilled field names its source pool below.

## Checkpoint identity (reuse gate, work item 1)

All 78 reused rows provably come from D3b@3000-R1
`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`
sha256 `ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1`:

- Worker `exp/nc1/GALLERY20261224/gen/results.json` contract checkpoint
  (path + sha256 + step 3000 + weights ema), effective config cfg 2.0 /
  seed 11 / temp 0.3 / max_frames 375 / voice_sec 5.0 / eos -1.0/1.
- Queue entry `SA-E1-DGX-GALLERY20261224` command (pinned bundle
  `eval_0e369e6/upbn_e58f996`, same checkpoint/config).
- Local handoff mirror `results.json` identical contract; per-row sent
  IPA + seed 11 in records (78/78 join on filename).
- Checkpoint sha256 re-verified on dgx1 tonight (`sha256sum`).

Excluded on identity grounds: **none**.

## CS missing_text (7 rows = 3 items) — recovered

Source: `~/frankenstein-lab/phon/recipe_eu/data/cs.cv/train.jsonl`
(and `train_aligned.jsonl` word timings), joined by audio filename —
never IPA inversion, never ASR.

| item | full sentence (cs.cv transcript) |
|---|---|
| 25922309 | Zúčastní se ho také Komise a španělské předsednictví. |
| 22465834 | V dlouhodobém horizontu však může být úspěšná pouze demokratická Evropa. |
| 23963045 | Jediným uživatelem těchto tanků je Rusko prostřednictvím Ozbrojených sil Ruské federace. |

## Split-segment association (cs/en/hi + new SW/XH/YO)

Preview2 showed the full sentence as target text while sent IPA and the
reference player are the post-pause tail segment (self-split rows).
Final pool sets `text = target_text = reference_transcript` = exact tail
words (`full[words_prompt:]`), verified per row: full word count ==
words_prompt+words_target AND sent-IPA word count == words_target
(24/24 split rows; HI1745 needed whitespace-normalised counting — its
pool text contained a double space). Full sentences preserved in
`selection_note`/audit. Independent-reference rows (ar/de/es/fr/it/pt):
`reference_transcript` = whole-utterance transcript (reference speaks
the full text; verified by pool construction).

## Prompt metadata

- `prompt_text` recovered 78/78: self-head prompts = head words
  `full[:words_prompt]`; independent/donor prompts by prompt-audio stem
  in recipe_eu aligned transcripts (donor-alt rows via their mls23clean
  row → source stem → transcript head). Sources recorded per row in the
  assemble audit.
- `prompt_ipa` carried where recorded (ar rows; others null — not invented).
- Prompt players cropped to the conditioned segment: voice conditioning
  uses the first 5.0 s (`inference/upb_tts.py:voice()` truncates after
  resampling; evaluator `voice_sec=5.0`). 46/78 preview2 prompt files
  exceeded 5.0 s (de/es/fr/it/pt independent prompts ~10–13 s). Cropped
  files in `staging-gallery27/prompts5/`; full-source SHA-256 and segment
  SHA-256 recorded per row in `assemble_audit.json`. Same-source crops
  stay byte-identical, so the two same-voice SHA pairs (it, pt) are preserved.

## Held-out flags — corrected

Preview2 flagged 14 generalization rows `held_out=True`. Audit against
mls23clean split membership: only `de__de__2677_2124_000730` (dev) and
`pt__pt__9351_10229_000054` (dev) are proven non-train; 12 flagged rows
are in `train.jsonl`. Final pool: True only where proven (dev/test),
False for train rows, null where membership is unrecorded (ar donor
pool, pt dose panel). New SW/XH/YO rows: held_out=True only for
test-split bases (XH/YO + SW ordinary), False for SW train bases.

## Route/frontend — honestly unverified

`frontend_id`/`ipa_route` are null on all 78 preview2 rows and absent
from every generation record checked on the worker (GALLERY eval
manifest, results contract, handoff texts). No per-language default was
copied in (forbidden by `docs/IPA_FRONTEND.md`). New SW/XH/YO rows:
sent IPA taken verbatim from mls23clean manifest rows, frontend/route
left null with provenance in `selection_note`. Coverage therefore
reports `route_not_recorded` — a visible gap, not a silent fallback.
Fix belongs at generation time in future runs.

## Attribution sanitisation

Pool attribution strings contained worker home paths. Stripped of paths
(dataset + licence + attribution text retained) before the final build;
final pack QA greps for `/home/` and `/Users/` in shipped text files.
