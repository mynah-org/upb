# Gallery v3 — worker audio needs (coordinator relay)

## Relay status (2026-12-21, during build)

Received and built in: §62 all six cells (PARENT23, D3A23, D3B23R1,
B3B23R1, PARENT11, R1_11 — R1_11 records step 2000), AR preserve ×4,
PT preserve ×3, DE/ES preserve ×2, PV preserve, root
`s62_eval_manifest.jsonl`, and `refs/` (345 human wavs: ar/de/es
attached by basename; PT deliberately excluded). Adapter F now emits
21 relay cards, 17 with reference players.

**Remaining gaps (still needed):**

1. **PT reference licence** — PT human wavs were deliberately not
   relayed (recipe_eu pt licence unrecorded). Needed: recorded licence
   terms for the PT preserve pool items, then the wavs (basename match
   as for de/es). Until then 4 PT cards show marked-missing references.
2. **PTACQ nasal panel** — generation/preserve dir not located on
   workers (checkpoint `exp/nc1/PTACQ-S11/` known; its gen dir is not).
   Needed: dir name + relay of ≥4 nasal items with twins if they exist.
3. **DE parent FS0 gen** — not located. Current DE cards are
   D3a/D3b retention-through-AR only; a true parent-vs-acquired ç
   comparison needs the parent (FS0/W2) DE generation on the same
   preserve items. Needed: gen dir name + relay (≥2 ç + 1 x items).

Re-running `build_gallery_v3.py` after further relay picks new panels up
automatically where dir names match adapter F.

No PT or AR generated audio exists locally (workspace/ZIP audit 2026-12-21:
0 loose wavs in repo; all 7 Downloads packs are cs/en/hi/it/sw/xh/yo/fr/de/es
G1-era or research-v2). The gallery builds first from verified local audio;
drop relayed files into `audio_inbox/` and re-run `build_gallery_v3.py`.
Each item below names the worker dir (from `reviews/20261220_s61prep/`
builders/receipts) and the minimum subset wanted — not whole panels.

Relay format (per item): the `.wav` files plus one JSONL row per generated
file with fields: `file, language, item_id, text, expected_ipa, used_ipa,
checkpoint, checkpoint_step, seed, cfg, temperature, max_frames, hit_cap,
prompt_id, prompt_text, prompt_ipa, reference_file (if any), recognised_ipa,
recognised_per`. Unknown fields stay empty — never guessed.

## P0 — Arabic q|k + ʕ|ħ, parent vs 3000-step (§62, paired)

- `~/upb-runtime/exp/nc1/SEQ62PARENT23-EMA/gen_s62q/` (dgx) — parent TRIM25P-S23 @500
- `~/upb-runtime/exp/nc1/SEQ62D3A23-EMA/gen_s62q/` (dgx) — D3a @3000
- `~/upb-runtime/exp/nc1/SEQ62D3B23-EMA/gen_s62q/` (dgx2) — D3b @3000
- `~/upb-runtime/exp/nc1/SEQ62B3B23-EMA/gen_s62q/` (dgx2) — B3b @2000 (dose control)
- Manifest: `~/upb-runtime/staging-step4/s62panel/eval/s62_eval_manifest.jsonl`
  (frozen sha256 `31a82930…` per `build_s62_entries.py`); probe token file if present.
- Wanted: 6 q-marked items (same items across parent/D3a/D3b/B3b) + their
  k-twins as false-alarm controls + 4 ʕ-marked items + ħ-twins; each item's
  human reference wav (pool `audio` path from the manifest row).
- Dose curve (optional, if dirs exist): C500/C1000/C2000 gen dirs for D3a.

## P0 — Portuguese nasalization + retention + premature stops

- Retention gens: `exp/nc1/SEQSTEP5A1AR-S23PT-EMA/gen_pt500/` (confirm exact
  name; siblings `gen_de500`/`gen_es500` confirmed) + parent-side
  `exp/nc1/SEQSTEP3TRIM25P-S23PT-EMA/gen_pt500/` (confirm name) — 6 items
  each, same item ids (paired retention).
- Nasalization: PTACQ generation dir (`exp/nc1/PTACQ-S11/` is the checkpoint;
  coordinator: name its gen/preserve dir) — 4 nasal items (ɐ̃/ẽ/ĩ/õ/ũ) +
  oral twins if the panel has them.
- Premature-stop cases: `exp/nc1/EOSDIAG-S61-D3A3000/items.jsonl` (item ids +
  target ends; pt11 premature_rate .28 in `eosdiag_d3a3000_receipt.json`) +
  `exp/nc1/EOSDUMP-S61-D3AR1-C3000/pt11/` generated wavs for 3 premature
  items (coordinator: confirm wav location inside the dump dir) + their
  human references.

## P1 — German ç|x verified generalization

- `exp/nc1/DEACQ-S23/` gen dir (coordinator: confirm) and/or
  `exp/nc1/SEQSTEP3TRIM25P-S23DE-EMA/gen_de500/` — 4 ç items + 4 x-twins,
  parent (FS0/W2) vs acquired, same items (paired).
- EXP ç panel (n=210 x-items, cxreview §6) gen dir + manifest if readily
  available; otherwise the gen_de500 subset above suffices.

## P1 — Spanish retention anchors (optional; local ES exists via research-v2)

- `exp/nc1/SEQSTEP5A1AR-S23ES-EMA/gen_es500/` — 4 items (paired with the
  SEQSTEP3TRIM25P-S23ES-EMA preserve gen if cheap).

## P2 — EOS late-stop (PV) demonstration (optional)

- 2 late/cap items from `exp/nc1/EOSDUMP-S61-D3AR1-C3000/pv11/` + references.
  Local preview-pack caps already cover EOS failure; this would upgrade it
  to the current lineage.
