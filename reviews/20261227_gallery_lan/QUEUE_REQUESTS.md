# Gallery27 queue requests for the coordinator (dgx1 UPB only)

Checkpoint for every batch: D3b@3000-R1 =
`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`
sha256 `ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1`
(verified on dgx1 2026-12-27; weights ema). Entries clone the command of
`SA-E1-DGX-GALLERY20261224` (standalone queue, dgx1): pinned bundle
`eval_0e369e6/upbn_e58f996`, cfg 2, seed 11, lang-mode true, weights ema,
min-seconds 0, max-seconds 30, max-frames 375 — identical generation config
to the reused 78-row preview2 generations. Entry JSONs:
`~/upb-runtime/staging-gallery27/entries/entries_gen.json` (mirror:
`reviews/20261227_gallery_lan/entries_gen.json`). Panels:
`~/upb-runtime/staging-gallery27/panels/` (`gal27_sw|_xh|_yo.jsonl`,
`selection.json` with texts/licences/verification).

## Batch A (required) — SW / XH / YO generations, 18 rows

| entry | gpu_h est | expected outputs |
|---|---|---|
| `SA-G27-DGX-SWGEN` | 0.05 | `staging-gallery27/gen_sw/results.json` + `wav/*.wav` ×6 |
| `SA-G27-DGX-XHGEN` | 0.05 | `staging-gallery27/gen_xh/results.json` + `wav/*.wav` ×6 |
| `SA-G27-DGX-YOGEN` | 0.05 | `staging-gallery27/gen_yo/results.json` + `wav/*.wav` ×6 |

Total est. 0.15 GPU-h (measured basis: GALLERY20261224 elapsed 103.19 s for
78 renders; queue/load overhead dominates at this size). Panels select
licence-clean FLEURS rows (CC BY 4.0) BEFORE any listening: per language
short + ordinary + long/articulated, same-text/different-voices ×3 on the
ordinary text, same-voice/different-texts via one shared donor prompt.
Reference segments verified == sent target segments at source (target wav
durations equal mls23clean durations exactly; SW trap avoided by
construction). XH short row carries clicks; YO rows carry tone marks —
listening demos only, no correctness claim.

## Batch C (optional, internal diagnostics only) — expressive prompt-variant

| entry | gpu_h est | expected outputs |
|---|---|---|
| `SA-G27-DGX-EXPVAR` | 0.05 | `staging-gallery27/gen_exp/results.json` + `wav/*.wav` ×2 |

Same IT target (`it__13092_11418_000025`) × two same-reader (it-13092)
prompts differing in measurable rate (10 vs 16 words in first 5 s). Feeds
the internal diagnostics pack only; no emotion labels anywhere. Entry:
`entries_expressive_optional.json`. Skip freely if the window is tight —
the diagnostic section then records the raw-measures comparison without
the controlled pair.

## Budget snapshots

- Before (last coordinator snapshot in `STATE.md`): 227.751 / 380 GPU-h.
  Queue-time guard readings are authoritative; please record the guard
  snapshot before Batch A and after, for the receipt (charged = delta).
- Disk dgx1: 355G free (guard floor 350G per `docs/dgx.md` accounting in
  STATE). This workstream adds <1G on the worker (18 small wavs + panels);
  no checkpoint copies.

## Scoring (CPU, no GPU queue needed)

ZIPA recognised-IPA/PER + Omni ASR pass runs via `$STAGE/cpu.sh` on the
worker (scripts in `staging-gallery27/scripts/`), reusing
`experiments/r9/v2/independent_per.py` / `independent_content.py` patterns
at STIT pin `8b9631f`. Prepared by the gallery workstream after Batch A
outputs land; included in the wake-up handoff.
