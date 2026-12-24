# Mac timing-artifact audit — omni_align / words[] (2026-12-24)

Read-only audit of the development Mac for historical UPB temporal-supervision
artifacts from the `labs/phoneme_tts` pipeline (Omni CTC v2 forced alignment,
20 ms frames, `words[]` = [{word, start, end}] in seconds).
No downloads, no SSH, no loads of weight files (paths + sizes only).
This report is the only file written by this task.

## Headline answer

- **Code is local.** `omni_align.py` and its whole pipeline
  (`prepare_*.py`, `ipa_words.py`, `recipe.py`) are in
  `~/source/personal/mynah-s2s/labs/phoneme_tts/`.
- **Usable `words[]` timings are local, but only as review-evidence subsets** —
  never the full training manifests:
  `words_mls23.jsonl` (9,925 rows extracted from `data_N/train_ipa.jsonl`)
  and many copies of the `data_N` *valid* split `valid_ipa.jsonl`
  (2,866 rows, several label-relabel variants; timings identical across
  variants), plus two measurer panels with timings (fr, it; kab has none).
- **Full training manifests and all weights are NOT local** (and, per repo
  docs, were never supposed to be on this machine — see §4):
  no `data_N/train_ipa.jsonl` (469,352 lines), no `data_a70/train_ipa.jsonl`
  (135,833 lines), no `train_aligned.jsonl`, no `train_ipa_latents.jsonl`
  payload, no `omni1b_v2.safetensors`, no `omniASR_tokenizer_written_v2.model`.
  Only their SHA-256 hashes / receipts were synced back as evidence.
- Per-row aligner provenance is **not recorded in the rows**: `recipe.py`
  used Omni for some languages and per-language wav2vec2 CTC models for
  others (§2.1), and local `words[]` rows carry no aligner field. Do not
  assume every local timing is Omni-CTC output without DGX-side receipts.

## 1. Verdict per artifact class

| # | Artifact class | Verdict | Local evidence (short) |
|---|---|---|---|
| 1 | `omni_align.py` + pipeline code (`prepare_*`, `ipa_words`, `recipe`) | **FOUND-LOCAL** | `mynah-s2s/labs/phoneme_tts/` (canonical, §2.1) |
| 2a | `words[]` timings, full train manifests (`data_N`, `data_a70` train) | **NOT-LOCAL** | §3, §6 checklist |
| 2b | `words[]` timings, subsets (mls23 extraction + valid split + panels) | **FOUND-LOCAL** | `words_mls23.jsonl`, `valid_ipa.jsonl` copies, `panel_fr_nasal/it_gem` (§2.2–2.4) |
| 3 | `train_aligned.jsonl` intermediates | **NOT-LOCAL** | 0 by name and 0 by content outside 2b schemas (§3) |
| 4 | `train_ipa_latents.jsonl` payload | **NOT-LOCAL** | only 351 B `.meta.json` + broken DGX symlinks + hashes (§2.5) |
| 5 | Omni CTC v2 weights `omni1b_v2.safetensors` | **NOT-LOCAL** | 0 found; git-ignored; re-downloadable Apache-2.0 (§3, §5) |
| 6 | Omni tokenizer `omniASR_tokenizer_written_v2.model` | **NOT-LOCAL** | 0 found; only unrelated `.model` files (§3) |
| 7 | Receipts mentioning `words[]` coverage / aligner runs | **FOUND-LOCAL (partial)** | `build_clean_mls23.py` + log, `SHA256SUMS`, `twin_*.json`, `REPORT.json` (§2.5). No `OMNI_ALIGN kept/dropped` run receipt found (§3) |
| 8 | Raon-Speech duplex `*.jsonl` in `mynah-s2s/.work/research-src/` | **NOT this pipeline** (false positive) | `turns[].ipus[].words`, sample-based (§2.6) |

## 2. Found local

### 2.1 Aligner code and the scripts that ran it — `mynah-s2s/labs/phoneme_tts/`

Canonical tree: `/Users/gabrielemastrapasqua/source/personal/mynah-s2s/labs/phoneme_tts/`
(33 entries, ~185 KB code + `g2p/` tables 364 KB; **no `data/` directory, no
weights, no manifests** — verified by full listing).

- `omni_align.py` — 5,090 B, 127 lines,
  sha256 `d5e5fb92bf7b71e6b0a1953f7718756f95942c972e25a3d29d33a16fb3135d34`.
  Docstring (lines 1–11): "Word timestamps … with Omni CTC v2 (Apache-2.0,
  1600+ languages, our own Torch model), by CTC forced alignment … 20 ms per
  frame … `FRAME_S = 0.02`"; CLI `--omni omni1b_v2.safetensors
  --tokenizer omniASR_tokenizer_written_v2.model`; input
  `{path, duration, transcript}`, output adds
  `words: [{word, start, end}]`; unalignable rows dropped; GPU
  (`hybrid.asr.omni.torch_model.load_model`). Pure-numpy Viterbi
  `ctc_align` + `word_times` (round to 3 decimals) are CPU-testable.
  Copies: identical sha256 in evidence snapshots
  `…/g2p_microtrain/code-g2p-*/labs/phoneme_tts/omni_align.py`
  (inside `mynah-s2s/research/upb/reviews/…`, `upb/reviews/20261221_trackc_review/export/…`,
  and `upb-wt-*/reviews/…`); one older variant (5,096 B,
  sha256 `c6d60cae…`) at
  `mynah-s2s/.work/moved_aside/wt-v3-integrate/labs/phoneme_tts/omni_align.py`
  and `mynah-s2s/.work/wt-ecosystem/labs/phoneme_tts/omni_align.py` (5,090 B).
  Git: `549e85b Phoneme recipe: our own Omni CTC forced aligner for word timestamps`
  (mynah-s2s `git log -- labs/phoneme_tts/omni_align.py`).
- `recipe.py` — the runner. `data_cmds()` (lines 145–151): if
  `aligner == "omni"` → `[python, omni_align.py, SRC, DST_aligned.jsonl,
  --omni OMNI, --tokenizer OMNI_SPM]`, else trainer
  `training.scripts.align_data` with a wav2vec2 CTC model; then
  `ipa_words.py` → `*_ipa.jsonl`. Defaults are placeholders
  (`omni="OMNI"`, `omni_tokenizer="OMNI_SPM"`, lines 80, 269–270) and
  `missing_paths()` refuses to run without real weight paths (lines 224–229)
  — i.e. weights were always supplied from outside the repo (DGX).
  `verify`/skip logic keys on `*_aligned.jsonl` existence (lines 212–216).
- Profiles (`labs/phoneme_tts/profiles/`):
  - `africa.json`: **all 7 languages `"aligner": "omni"`** (sw, am FLEURS;
    zu, yo, ha FLEURS; lg, rw CV).
  - `eu.json`: it, es, fr, de, en, nl, pt, pl →
    `jonatasgrosman/wav2vec2-large-xlsr-53-*` aligners; **cs, ru, tr, et, hi, ko
    → `"aligner": "omni"`** (lines 76–106).
  So historical eu14 `words[]` for the 8 wav2vec2 languages did **not** come
  from `omni_align.py` in that recipe (Mixed-era builds may have re-aligned;
  local rows do not say). This matches the lab README
  (`labs/phoneme_tts/README.md`, "The recipe"): "word timestamps: our
  `omni_align.py` … or the trainer's `align_data.py` with a wav2vec2 CTC
  model of the language".
- `prepare_mls.py` / `prepare_fleurs.py` / `prepare_cv.py` — heads verified:
  each writes only `{path, duration, transcript}` (`train.jsonl` /
  `valid.jsonl`) into `<out>/audio/`; no timings, no weights. (MLS =
  `facebook/multilingual_librispeech` CC-BY-4.0; FLEURS = `google/fleurs`
  CC-BY-4.0; CV17 mirror `fsicoli/common_voice_17_0` CC0-1.0.)
- `ipa_words.py` (13 KB) — carries timings through: reads `e["words"]`,
  phonemizes each `w["word"]`, writes back `[dict(w, word=p) …]`
  (lines 269–277). Rule-G2P variant: `rule_g2p.py`, tables in `g2p/v1|v2`.
- Omni runtime loader (for re-running alignment): `hybrid/asr/omni/`
  (`torch_model.py`, `torch_asr.py`, `bridge.py`, `chunking.py`, `README.md`)
  in mynah-s2s; conversion scripts `scripts/prepare_omni_safetensors.py`
  (official `.pt` → `omni1b_v2.safetensors` + token table; v2 tokenizer
  10,288 tokens vs v1 9,812) and `scripts/quantize_omni_safetensors.py`
  both exist locally. No weight files sit in `hybrid/asr/omni/`.

Licence clues (code/weights): `omni_align.py:1` "(Apache-2.0 …)";
`mynah-s2s/docs/hybrid-african.md:31` table — Omni CTC v2 300M/1B/3B from
`https://dl.fbaipublicfiles.com/mms/omniASR-CTC-{300M,1B,3B}-v2.pt` +
`omniASR_tokenizer_written_v2.model`, **Apache-2.0**; HF mirror
`gabrione/omniasr-ctc-v2-safetensors` (same doc, "Models"/setup sections).

### 2.2 `words_mls23.jsonl` — largest local timing file (train-pool subset)

- Canonical local path (shortest):
  `/Users/gabrielemastrapasqua/source/personal/mynah-s2s/research/upb/reviews/20261204_audit/evidence/workerA/regression/enc_cond/words_mls23.jsonl`
  — 10,766,674 B, 9,925 lines, 154,411 word entries (every row has a
  `words` list), sha256
  `d9c559352a5e01b0019247eb821915e072e11872a14b0865b7cf2d8df4284d27`.
  Identical copies (same size/hash class) under
  `…/20261205_overnight/evidence/workerA/code/enc_cond/words_mls23.jsonl`,
  `upb/reviews/20261221_trackc_review/{export,r2/export}/reviews/2026120{4,5}_*/…/enc_cond/words_mls23.jsonl`,
  and `upb-wt-{measures,readouts,rev8a}/reviews/20261205_overnight/evidence/workerA/code/enc_cond/words_mls23.jsonl`.
- Format: one JSON object per line, keys exactly
  `path, transcript, duration, words` (`transcript` here is IPA;
  no `transcript_orig`, no `lang`). `path` values are DGX-absolute
  (`/home/gabriele/frankenstein-lab/phon/…`) — audio is **not** on this Mac;
  the timings + IPA are the usable payload for a DGX-side re-join by path.
- Provenance (recorded locally): sibling builder
  `…/enc_cond/build_clean_mls23.py` lines 6–8: "word times from the corpus
  alignment, **data_N/train_ipa.jsonl, copied for these paths to
  regression/enc_cond/words_mls23.jsonl**" — i.e. a path-filtered extraction
  of the DGX `data_N` training manifest, made 2026-12-03 (file mtimes) to
  build `data/mls23clean` (split self-prompt rows at an inter-word pause;
  split rule in the same docstring). `build_clean.log` (local): train
  8,718 rows (5,602 split, 584 `dropped_no_alignment`, 522
  `dropped_no_pause`, 2,010 kept-independent), dev 541 rows, test 666 rows.
  That log is the closest thing to a `words[]` coverage receipt for this
  subset.
- Languages evident from `path` (counts measured):
  `recipe_eu/data`: cs 145 + cs.cv 309, en 454, et 138 + et.cv 316, hi 454,
  ko 454, nl 277 + nl.fleurs 175, pl 103 + pl.fleurs 351, pt 170,
  ru 97 + ru.cv 357, tr 125 + tr.cv 329 (subtotal 4,254);
  `recipe_africa/data`: am/ha/lg/rw/yo 454 each, sw 31 + sw.cv 423, zu 260
  (subtotal 2,984); `pilot_xhsn/data`: sn 454, xh 454 (908);
  MLS reader sets: `mls_itv` 451, `mls_esv` 444, `mls_frv` 439,
  `mls_dev` 445. (23-language mls23 design; per-language caps ≈454.)
- Licence/provider clues: underlying recordings are MLS/FLEURS (CC BY 4.0)
  and CV17 (CC0) per `docs/history/memory/03_DATA_LINEAGE.md:11-13`;
  alignments are derived labels — redistribution follows the pool receipts,
  no new rights assumed (`reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md:85-87`).
  Label provenance of the source `data_N` rows: Mixed23 original labels
  (eSpeak-ng 1.51 frontend-2 for European/sw/am; external research G2P
  historically for zu/yo/ha/lg/rw — yo/sw/xh route inside `data_N` explicitly
  **not verified**, `03_DATA_LINEAGE.md:76-81`).

### 2.3 `valid_ipa.jsonl` evidence copies — valid split only, three label variants

All copies below are the **valid split of Mixed23 `data_N`** (2,866 rows
unless noted), keys `path, duration, transcript, words, transcript_orig`,
2,866/2,866 rows with `words`, 56,113 word entries (full-size variants).
Timings verified identical across variants: OLD vs NEW vs MIT all share the
same 2,866 paths in the same order and **identical `[start,end]` lists on
2,866/2,866 rows**; only the IPA word strings differ (724 rows) — relabelling
never moved a boundary. So any variant's timings can be reused; pick the
label version your pool needs.

Representative distinct contents (canonical shortest paths are in
`mynah-s2s/research/upb/reviews/…`; the same bytes recur under
`upb/reviews/20261221_trackc_review/export/…` (+ `r2/export/` duplicate) and
in each `upb-wt-*/reviews/…` worktree — 31 file copies per worktree tree,
68 in `upb/` counting both export generations):

| Variant (local dir) | Size B | Lines | sha256 (measured) | Source per sibling receipts |
|---|---|---|---|---|
| `…/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/OLD/valid_ipa.jsonl` | 4,340,121 | 2,866 | `0f19ecdf3928c83a367c2af06c6cfd550bfaec74f6c3944c9eb26ae7f507bb53` | DGX `$STAGE/regression/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/OLD/`; src `phon/pilot_xhsn/data_N` (`REPORT.json`); train twin hash `100941d5…` in sibling `SHA256SUMS` |
| `…/mixed23_data_N_v2_3cab5b8/NEW/valid_ipa.jsonl` | 4,423,881 | 2,866 | `0bc6daf96bf07a301aaf27e3a274a67646dc1027a7ae1d2ef26406b3e97c67fe` | same, NEW labels (v2 tables, 9 African langs changed) |
| `…/g2p_mit_relabel/mixed23_data_N_mit/valid_ipa.jsonl` | 4,469,575 | 2,866 | `d921a56b791d9bf30b90f50c22c9966298f9f4297bfddac45b21de3a92d067c3` | DGX `$STAGE/regression/g2p_mit_relabel/mixed23_data_N_mit/` (`SOURCE.txt` in `data_NEW/`); train hash `10c45b34…` in sibling `SHA256SUMS` |
| `…/manifests/smoke_placeholder_a8f8809/{OLD,NEW}/valid_ipa.jsonl` | 4,338,505 / 4,417,122 | 2,865 | `c34ef0e3…` / `8e6b2ba1…` | smoke-placeholder build (1 excluded row) |
| `…/g2p_microtrain/data_NEW/valid_ipa.jsonl` | 309,604 | 192 | `b58c47b1aaaf6fa707b180a2c45b3f815ae1a9ac38d1a7b0a96b0ceeb12d222d` | MIT-relabeled **smoke subset** (192 rows, 3,899 words) |
| `…/g2p_microtrain/arms{,_smoke_placeholder}/{OLD,NEW}/valid_ipa.jsonl` (+ `superseded/…relative_paths/`) | 299,633–306,766 | 192 | (per-copy; sizes differ by label version/path style) | microtrain arm smoke valid files |

Superseded MIT attempts also present (valid only, 4,423,884–4,468,949 B):
`g2p_mit_relabel/superseded/mixed23_data_N_mit_{v1,v2,v3_5langs,v4_unclean,v5,v6_prereview}/valid_ipa.jsonl`.
Languages evident (valid-by-lang, from sibling `twin_valid_ipa.json`):
`?` 400 (MLS reader rows), cs 199, en 100, et 196, hi 98, it 99, ko 99,
nl 198, pl 197, pt 100, ru 185, tr 199, am 99, ha 100, lg 100, rw 99,
sw 198, yo 100, zu 100. By path prefix (measured on OLD): `recipe_eu` 1,670,
`recipe_africa` 796, `mls_esv/itv/frv/dev` 100 each.
**No `train_ipa.jsonl` sits beside any of these copies** — each evidence dir
contains `valid_ipa.jsonl` + `SHA256SUMS` + a `train_ipa_latents.meta.json`
symlink pointing at a DGX path (dead on Mac). The train files exist in those
dirs only as recorded hashes (see §2.5, §6).

Licence clues: OLD = original Mixed23 labels (see §2.2 caveat);
NEW/MIT = owner MIT rule tables relabel for am, ha, lg, rw, sn, sw, xh, yo,
zu (`03_DATA_LINEAGE.md:71-75`; local `RELABEL_REPORT.json` in `data_NEW/`
gives per-language agreement, e.g. sw .9683, ha .9468 on purpose `sh`→ʃ).
Note the UPB registry MIT-relabel entry is narrower
(`docs/datasets/REGISTRY.md:474-495`: candidate tables recovered for sw/xh/yo,
dgx2 only, licence review open) — registry describes the preview.2 candidate
frontend, the December evidence dirs describe the 9-language relabel runs.

### 2.4 Measurer panels with carried `words[]`

Only under `upb/reviews/20261221_trackc_review/{export,r2/export}/reviews/20261216_measurers_panels/`:

- `panel_fr_nasal.jsonl` — 667,319 B, 190 rows, 6,847 word entries, `language=fr` for all rows.
- `panel_it_gem.jsonl` — 654,299 B, 195 rows, 6,298 word entries, `language=it`.
- `panel_kab_gem.jsonl` — 191,323 B, 412 rows, `language=kab`, but **`words` is `None` on every row** (key present, no timings) — Kabyle donor rows carry no `words[]` here.
Keys: `filename, audio, ipa, language, speaker, half, duration, words, tokens`
(derived panel rows; `audio` = DGX-absolute `frankenstein-lab/phon/…` paths).
No other `panel_*.jsonl` with `words` exists in the searched trees
(`reviews/20261221_gate0a/out_wrongmod/panel_wrongmod_*.jsonl` have no direct
originals elsewhere on Mac and were not `words[]` hits in the full scan).

### 2.5 Receipts / hashes found locally (they point at DGX train files)

- `…/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/OLD/SHA256SUMS`
  (recorded, not DGX-verified by this audit):
  `train_ipa.jsonl 100941d559c33fe8d46e02ec28c0e87c9546a8d91a1520c089f9f05ea636497a`,
  `train_ipa_latents.jsonl 4e9c4d26…`, `valid_ipa.jsonl 0f19ecdf…` (= local file, matches).
- `…/g2p_microtrain/data_NEW/SHA256SUMS` + `SOURCE.txt`:
  source dir `/home/gabriele/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit`;
  `train_ipa.jsonl 10c45b342fa502fe9dca9edafd0a8ccaeb845a528f068276f6acd532b0d0bdb7`,
  `train_ipa_latents.jsonl 8cf61d03628a5081db2679eeecc04477772be079fddc9aca54c62117c1899cc7`,
  `valid_ipa.jsonl d921a56b…` (= local MIT valid, matches).
- Sibling `twin_train_ipa.json` / `twin_train_ipa_latents.json` (staging
  OLD↔NEW): 469,301 lines each (51 fewer than the 469,352-line `data_N`
  manifest — exclusions during the staging build), per-language row counts,
  verdict PASS. `twin_valid_ipa.json`: 2,866 lines, PASS. `REPORT.json`
  records src `/home/gabriele/frankenstein-lab/phon/pilot_xhsn/data_N`,
  code commit `3cab5b8`, tables sha256 list.
- `train_ipa_latents.meta.json` (351 B, real file only in `data_NEW/`;
  elsewhere a symlink to
  `/home/gabriele/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa_latents.meta.json`):
  `frame_rate 12.5`, `stitch_frames 36`, pocket-tts weights path + `mimi_hash`
  — latents metadata, **not** latents, **not** timings.
- UPB-side summaries: `reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md:10-17,33-38`
  (words[] verified 2026-12-14 on `data_a70`/`data_N`; re-join plan; DGX
  coverage measurement explicitly NOT verified, lines 89–96) and
  `DATASET_CONTRACT_DESIGN.md:32-36,55-68` (verbatim-copy join contract +
  `timing_rejoin.py` harness; coverage measurement is "P0 companion" on DGX).

### 2.6 False positive (explicitly excluded)

`mynah-s2s/.work/research-src/Raon-Speech/data/duplex/train/duplex_0{0,1,2}.jsonl`
(14,100 / 14,503 / 24,337 B) contain a `"words"` key nested in
`turns[].ipus[].words` with sample-based timings — a third-party duplex
dataset, unrelated to `omni_align`/UPB manifests. Listed here only so the
hit count reconciles (§3).

## 3. Not found, and exactly what was searched

All searches under `~/source/personal/`. "Name search" = walk with
`.venv/.git/node_modules/__pycache__` pruned, no depth cap (the one
depth-capped probe, first pass maxdepth 8, was superseded by the uncapped
name search). "Full-file scan" = every `.jsonl` file's bytes searched for
`"words"` (streaming, whole file — supersedes an initial first-3-lines
probe, which gave identical hit sets on the main roots).
Weight files were never loaded or copied (name/size only).

### 3.1 Name search (artifact filenames)

Patterns: `omni_align.py`, `*omni1b*` (+ weight/result suffixes),
`*omniasr*`, `omni*.safetensors`, `omni*.model`, `train_ipa*.jsonl`,
`*train_aligned*.jsonl`, `train_ipa*` (any suffix).

Trees searched (uncapped depth, pruned as above):
`mynah-s2s` (incl. `.work/`, `research/`), `upb`, `mynah-stit`,
`mynah-stit-wt-ecosystem`, `mynah-stit-wt-integration`, `mynah-s2s-lab`,
`mynah-asr`, `mynah-asr-wt-omni`, `mynah-tts`, `mynah-slm`, `mynah-app`,
`upb-wt-measures`, `upb-wt-readouts`, `upb-wt-rev8a`, `pocket-duplex`,
`rc`, `g2p-cleanroom`.

Results:
- `omni_align.py`: canonical + evidence/worktree copies only (§2.1).
- `train_ipa*.jsonl`: **0 files in every tree.** Only
  `train_ipa_latents.meta.json` matches the `train_ipa*` stem
  (351 B real file under `…/g2p_microtrain/data_NEW/` in each evidence
  generation; broken DGX symlinks elsewhere — `stat` size −1).
- `*train_aligned*.jsonl`: **0 files.**
- `*omni1b*.safetensors`, `*omniASR_tokenizer*.model`, `omni*.safetensors`,
  `omni*.model`: **0 files.** (`omni1b_*.json` hits are 3 small result
  files in `mynah-s2s/.work/history/v3-lab/labs/omni_duplex/results/`
  — 3,470 / 6,654 / 4,311 B, evaluated ASR results, not weights.)

### 3.2 Content scan (any `.jsonl` containing `"words"`)

Full-file scan counts (files scanned → files containing `"words"`):

| Tree | Scanned | Hits | Hit identity |
|---|---|---|---|
| `mynah-s2s` | 1,146 | 34 | §2.2/2.3 copies (31 logical) + 3 Raon false positives (§2.6) |
| `upb` | 1,659 | 68 | same logical files ×2 export generations (incl. 3 panels ×2) |
| `upb-wt-measures` / `upb-wt-readouts` / `upb-wt-rev8a` | 717 each | 31 each | §2.2/2.3 set, direct `reviews/…` paths |
| `mynah-s2s-lab` | 409 | 0 | — |
| `mynah-asr` | 43 | 0 | — |
| `mynah-stit` | 8 | 0 | — |
| `pocket-duplex` | 5 | 0 | — |
| `mynah-asr-wt-omni`, `rc-reviews`, `ft-artifacts`, `release-private-archive-20261205` | 0 `.jsonl` each | 0 | no manifests present |
| `mynah-tts` (1 `.jsonl`), `mynah-stit-wt-ecosystem` (8), `mynah-stit-wt-integration` (8) | first-3-lines probe only | 0 | whole-file scan not run; residual risk limited to these 17 small files |

Consequence: no full training manifest hides under another name — the
largest `words`-bearing `.jsonl` on this Mac is `words_mls23.jsonl`
(10.8 MB / 9,925 rows), two orders of magnitude below `data_N` train
(469,352 rows, 537M — §4). Any full `train_ipa.jsonl` would have been a
full-scan hit regardless of filename.

### 3.3 Weights / tokenizers

- Omni-path weight search (`.safetensors/.model/.pt/.pth/.bin` with
  `omni` in filename **or** path) over `mynah-s2s`, `upb`, `mynah-stit`,
  `mynah-asr`, `mynah-asr-wt-omni`, `mynah-s2s-lab`, `mynah-tts`,
  `pocket-duplex`, `rc`, `g2p-cleanroom`, `ft-artifacts`:
  **0 Omni weight/tokenizer files.** The 24 hits under
  `mynah-asr-wt-omni` are false positives of the path filter (worktree
  name contains "omni"): 23 tiny `third_party/ingot/tests/fixtures/*.bin`
  (1–13 KB) + `reference/nemotron-3.5-asr-streaming-0.6b/tokenizer.model`
  (406,554 B, Nemotron — not Omni). Neither was loaded.
- All `*.model` (SentencePiece) files in `mynah-s2s`, `upb`, `mynah-asr`,
  `mynah-asr-wt-omni`: only
  `mynah-s2s/.work/p6/africa_training/training/recipes/twi/tokenizer/twi_sp4000.model`
  (60,097 B, Twi TTS tokenizer) and the Nemotron tokenizer above.
  No `omniASR_tokenizer*.model` anywhere searched.
- Why absent is expected: `mynah-s2s/.gitignore:32-35` excludes
  `*.pt`, `*.pth`, `*.safetensors`; `recipe.py` takes weights as CLI
  args with placeholder defaults (§2.1).

### 3.4 Receipt text search

`grep -rn "OMNI_ALIGN kept"` over `mynah-s2s/research/upb/reviews/20261204_audit`,
`…/20261205_overnight`, `upb/docs`, `upb/reviews/20261214_prosody`:
hits only at the source line itself (`omni_align.py:123` in each code
snapshot). **No aligner run receipt (kept/dropped counts) was synced to
the Mac** in the searched trees. The `words_mls23`/`build_clean_mls23`
grep over `upb/docs`, `FINDINGS.md`, `STATE.md` finds the lineage/registry
references to `mls23clean` (§4) but no separate coverage receipt beyond
`build_clean.log` (§2.2).

### 3.5 Explicitly NOT searched (UNKNOWN residual)

- Full-disk / home-wide scan (per task bounds): nothing outside
  `~/source/personal/` was walked (no `~/.cache`, HF hub caches,
  `/tmp`, Trash).
- Contents of archives: `~/source/personal/upb-unfiltered-20261211.bundle`
  (96,697,028 B; `git bundle list-heads` only — 2 heads, not unpacked)
  and any `.tar.gz/.zip` payloads (e.g. MLS per-book archives were never
  in the searched trees; `labs/phoneme_tts` contains none).
- `~/source/personal/mynah-s2s-private.git/` (bare mirror: `config`,
  `objects/`, `refs/…`): name probe to depth 3 for `omni_align.py` /
  `train_ipa*` found nothing; packfile *contents* not searched.
  Low risk: it mirrors the already-searched `mynah-s2s` worktree.
- `.venv/` site-packages and `.git/` packfiles in searched trees
  (pruned in every walk); non-`.jsonl` containers of timings
  (e.g. a `.json` manifest array) beyond the manually checked
  `twin_*.json`/`REPORT.json`/`SHA256SUMS` siblings of §2.5.
- `mynah-app`, `mynah-slm` and the `mynah-asr-wt-*` siblings other than
  `wt-omni` received name search only (0 hits), not the full-file scan.

## 4. Where the artifacts lived historically (UPB docs)

Binding lineage: `docs/history/memory/03_DATA_LINEAGE.md` (paths relative
to a worker home; `phon/` = `~/frankenstein-lab/phon/`,
`$STAGE` = `~/fable-upb-staging/`, line 3). Pipeline (lines 26–31):
`prepare_{mls,fleurs,cv}` → `omni_align` → `train_aligned.jsonl` →
`ipa_words` (+ rule G2P) → `train_ipa[_stress].jsonl` (`words[]` carried,
lines 34–37: VERIFIED 2026-12-14 on `data_a70` and `data_N`) → trainer
precompute (Mimi latents 12.5 fps) → `combine_manifests.py`.

| Manifest | DGX location (per docs) | Lines / size (per docs) | sha256 (per docs) |
|---|---|---|---|
| `data_N` train (Mixed23) | `phon/pilot_xhsn/data_N/train_ipa.jsonl` (`03_DATA_LINEAGE.md:61`) | 469,352 lines (`:61`); 537M disk size (`docs/datasets/REGISTRY.md:204`) | `cf7192b1…abf2` (full: `REGISTRY.md:195`) |
| `data_a70` train (Mixed21) | `phon/v3_060/data_a70/train_ipa.jsonl` (`:58`) | 135,833 lines (`:58`) | `75cce25c…86ae` (abbreviated in doc, `:58`) |
| MIT relabel of data_N | `$STAGE/regression/g2p_mit_relabel/mixed23_data_N_mit/` (`:62`; local `SOURCE.txt` agrees) | 469,352 rows (`:62`) | train `10c45b34…` (local `SHA256SUMS`, §2.5) |
| g2p-microtrain staging twins | `$STAGE/regression/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/{OLD,NEW}/` (local `twin_*.json`) | 469,301 lines (`twin_train_ipa.json`) | OLD train `100941d5…` (local `SHA256SUMS`) |
| Per-language train/valid | `phon/recipe_eu/data/<lang>/` (14 langs + `.cv`/`.fleurs` extras, `:54`), `phon/recipe_africa/data/<lang>/` (am ha lg rw sw sw.cv yo zu, `:55`) | per-language `train.jsonl → train_aligned.jsonl → train_ipa.jsonl[_stress] → train_ipa_latents.jsonl` (`:26-31`) | per-language hashes in `reviews/20261214_prosody/G1_METADATA_RECOVERY.md` (cited `:54`, RECORDED there; not re-read here) |
| `mls23` / `mls23clean` pools | `$STAGE/data/mls23`, `$STAGE/data/mls23clean` (builder `…/enc_cond/build_clean_mls23.py`, `:90-96`) | mls23clean 7,612 train (`REGISTRY.md:516`) | — |

Worker-presence discrepancy to resolve on DGX: lineage table says
`data_N` is **worker 2 only** (`03_DATA_LINEAGE.md:61,64`: "absent" on
worker 1, "`data_N` … exists on worker 2 only"), while the registry
coordinator inventory says "**on both workers**"
(`REGISTRY.md:204,207`). `data_a70`: both workers (`:58`).
MIT relabel: worker 2 only on both sources (`:62`; `REGISTRY.md:495`).

### "Never on Mac" vs "was on Mac, moved/deleted"

- **Full manifests + weights: never on this Mac (by design).**
  `03_DATA_LINEAGE.md:4-5`: "No dataset, audio or weight exists on the
  development machine (rule), with the exception of listening packs the
  owner asks for." Corroborated by `.gitignore` weight exclusions,
  `recipe.py` placeholder weight args, and the complete absence found in
  §3. There is no evidence any copy was deleted from the Mac; the design
  says they were DGX-resident from the start.
- **Evidence subsets: synced to the Mac and still here.** `valid_ipa.jsonl`
  copies, `words_mls23.jsonl`, code snapshots (`code-g2p-*`), receipts and
  panels arrived as review evidence (Dec 3–5 audits/overnight,
  Dec 16 panels, Dec 21 track-C review export). They currently live in
  three redundant places: `mynah-s2s/research/upb/reviews/…`,
  `upb/reviews/20261221_trackc_review/{export,r2}` (note: the current
  `upb/` checkout has **no** direct `reviews/20261204_audit/` or
  `reviews/20261205_overnight/` tree — those paths exist in `upb/` only
  under the 20261221 export; the direct-layout copies survive in the
  `upb-wt-measures/readouts/rev8a` worktrees), and the `upb-wt-*` trees.
  Nothing searched suggests deletion; duplication is the risk to manage
  (treat `mynah-s2s/research/upb/…` or an `upb-wt-*` copy as canonical
  per-file, verify by sha256 in §2.3 before citing).

Corpora/licences behind the manifests (`03_DATA_LINEAGE.md:9-16`):
MLS CC BY 4.0 (it/es/fr/de/nl/pt/pl, ≤15 min/reader), FLEURS train
CC BY 4.0 (en/cs/et/hi/ko/ru/tr + extras), CV17 CC0, OpenSLR 65 Tamil
CC BY-SA 4.0 (never in a release). G1 pool composition/licence:
`REGISTRY.md:72-75` (FLEURS 7,621 CC BY + CV 2,583 CC0 + MLS 1,208 CC BY).
Caveat: the full `data_N` manifest itself has **no per-row licence
receipt** in supplied sources (`REGISTRY.md:197,204-207`, status
candidate) — timings inherit the pool receipts, no new rights.

## 5. What is usable on the Mac today for temporal supervision

- `words_mls23.jsonl`: 9,925 train-pool rows (23 langs, §2.2) with
  `{path, IPA transcript, duration, words[]}` — joinable to DGX
  `mls23`/`mls23clean`/`r9pool7s` pools by `path` once those manifests
  are in hand. Coverage vs current G1-native pools is **unmeasured**
  (`DATASET_TIMING_AUDIT.md:91-93`).
- `valid_ipa.jsonl` (any variant): 2,866 valid-split rows with
  `transcript_orig` — usable for aligner-vs-bounds agreement checks and
  join-contract tests, not as training supervision at scale.
- Panels fr/it: small (190/195 rows) measurer panels with timings;
  kab panel has **no** timings (`words=None`).
- Timings everywhere are seconds (float, rounded 0.001 in `omni_align`);
  codec-frame conversion is a consumer operation at 12.5 fps
  (`DATASET_CONTRACT_DESIGN.md:43-46`). Short-word boundary error is
  proportionally large — weight by word duration, do not gate on short
  words (`DATASET_TIMING_AUDIT.md:100-104` corrigendum).
- Re-running alignment locally is **not** possible without weights
  (§3.3) and a GPU/model env; re-running on DGX only needs the
  §6 weights + `omni_align.py` (already local) — no new annotation
  (`DATASET_TIMING_AUDIT.md:81-84`).

## 6. DGX recovery checklist (for NOT-LOCAL classes 2a, 3, 4, 5, 6)

Do this on a worker (dgx2 first for `data_N`/MIT per lineage; check both
workers given the §4 discrepancy). Home-relative paths as documented;
`phon/` = `~/frankenstein-lab/phon/`, `$STAGE` = `~/fable-upb-staging/`.
Verify disk ≥100 GB free per worker rule before copying anything large.
Do not move originals — copy (manifests are immutable once trained on,
`03_DATA_LINEAGE.md:123`); keep `G1-original` genealogy separate.

1. **Primary target — `data_N` train (gives `words[]` for all 469,352 rows):**
   - Try first: `~/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl`
     (dgx2 certain per `03_DATA_LINEAGE.md:61`; dgx1 per `REGISTRY.md:207` — check both).
   - Expect: 469,352 lines, ≈537M disk size (`REGISTRY.md:204`),
     sha256 `cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2`
     (`03_DATA_LINEAGE.md:61`, `REGISTRY.md:195`).
   - Also in same dir expect (do not need for timings, note sizes/hashes):
     `valid_ipa.jsonl` (2,866 lines), `train_ipa_latents.meta.json`,
     `SHA256SUMS` if present (lineage `:61` says the hash *is* its own
     `SHA256SUMS`).
2. **Mixed21 manifest (both workers):**
   `~/frankenstein-lab/phon/v3_060/data_a70/train_ipa.jsonl` —
   135,833 lines, sha256 abbreviated `75cce25c…86ae` in
   `03_DATA_LINEAGE.md:58` (get the full hash from the file's
   `SHA256SUMS`/inventory on the worker; do not trust the abbreviation).
   Siblings `data_b70/`, `data_r2def/` in the same `v3_060/` dir (`:59`).
3. **MIT-relabeled train (dgx2 only):**
   `~/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit/train_ipa.jsonl`
   — expect sha256 `10c45b342fa502fe9dca9edafd0a8ccaeb845a528f068276f6acd532b0d0bdb7`
   (local `data_NEW/SHA256SUMS`, §2.5); ~469k lines. Only needed if pool
   labels use the MIT frontend; timings are identical to `data_N`
   (§2.3, verified on valid split — re-verify on train rows sampled).
4. **Staging microtrain twins (both workers per lineage `:57` for `afr`):**
   `~/fable-upb-staging/regression/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/{OLD,NEW}/train_ipa.jsonl`
   — 469,301 lines each (`twin_train_ipa.json`, local); OLD sha256
   `100941d559c33fe8d46e02ec28c0e87c9546a8d91a1520c089f9f05ea636497a`
   (local `OLD/SHA256SUMS`). Redundant with (1)/(3) for timings; useful
   only for label-version joins.
5. **Per-language intermediates (only if re-alignment provenance needed):**
   `~/frankenstein-lab/phon/recipe_eu/data/<lang>/` and
   `~/frankenstein-lab/phon/recipe_africa/data/<lang>/` containing
   `train.jsonl`, `train_aligned.jsonl`, `train_ipa.jsonl`,
   `train_ipa_stress.jsonl`, `train_ipa_latents.jsonl`
   (`03_DATA_LINEAGE.md:26-31,54-55`). Expect `train_aligned.jsonl` to be
   the pre-IPA spelling manifest (orthographic words + timings);
   `train_ipa_stress.jsonl` is a *different labelling revision* — do not
   join G1 against it (`:47-48`).
6. **Omni weights (only if re-running alignment):**
   `omni1b_v2.safetensors` + `omniASR_tokenizer_written_v2.model`
   (10,288-token v2 tokenizer). Sources: official
   `https://dl.fbaipublicfiles.com/mms/omniASR-CTC-1B-v2.pt`
   (+ tokenizer file) converted by local
   `scripts/prepare_omni_safetensors.py --out omni1b_v2.safetensors`,
   or HF mirror `gabrione/omniasr-ctc-v2-safetensors`
   (`mynah-s2s/docs/hybrid-african.md:31` and setup sections;
   Apache-2.0). Disk context: hybrid-african setup ≈12 GB total with
   Omni 1B int4 (≈17 GB with 3B) per that doc — expect the bf16 1B
   safetensors alone in the low-single-digit GB (record actual size +
   sha256 at recovery; no local byte-size record exists to check against).
   Likely DGX spots to check first: the phoneme_tts runtime tree on the
   worker (`~/frankenstein-lab/…/labs/phoneme_tts/` sibling of `phon/`),
   `$STAGE` model caches, `~/.cache/huggingface` — **not recorded in the
   docs read here; treat as search list, not fact.**
7. **Latents payload (only if a trainer needs it; NOT needed for
   `words[]` supervision):** `train_ipa_latents.jsonl` beside each
   `train_ipa.jsonl` above; hashes recorded locally: MIT
   `8cf61d03628a5081db2679eeecc04477772be079fddc9aca54c62117c1899cc7`,
   staging OLD `4e9c4d26…` (local `SHA256SUMS` files). Size unknown
   locally — record at recovery. Meta (12.5 fps, stitch 36) is already
   local (§2.5).

**Verification step after recovery (all on the worker, before any use):**

1. `sha256sum` each recovered file; must equal the recorded hashes
   above (full hashes) — a mismatch = wrong/stale copy, stop and report,
   do not "fix" the receipt.
2. `wc -l` equals the documented line counts (469,352 / 135,833 /
   469,301 as applicable); valid split spot-check: first rows' `words[]`
   must byte-match the Mac-local `valid_ipa.jsonl` OLD copy
   (sha256 `0f19ecdf…`, §2.3) path-by-path.
3. Schema sanity per `DATASET_CONTRACT_DESIGN.md:47-49`: every row has
   `words` list of `{word,start,end}`, `0 ≤ start < end ≤ duration`,
   monotonic, `len(words)` == IPA word count (punctuation-token
   exception `03_DATA_LINEAGE.md:40-41`); count violations, never
   silently drop rows.
4. Join coverage measurement (the P0 companion): run the fail-closed
   re-join (`reviews/20261223_mac_research/timing_rejoin.py` contract,
   `DATASET_CONTRACT_DESIGN.md:55-68`) from current pool manifests
   (`r9pool7s` 11,412 rows; `mls23clean` 7,612 train) by
   audio-path/sha256, and publish counts per status
   (`joined/no_source/ambiguous/mismatch/no_timings/invalid`) per
   language — this is the number `DATASET_TIMING_AUDIT.md:91-93` lists
   as NOT verified. Include the 9,925-row `words_mls23.jsonl` subset as
   a cross-check (its paths must all be found in recovered `data_N`).
5. Record a recovery receipt (source worker, paths, sizes, sha256,
   date) in the dataset registry flow; keep recovered manifests
   DGX-resident (Mac gets receipts/hashes only, per §4 rule) and keep
   `data_N` (OLD labels) vs MIT relabel as separate manifests — timings
   identical, labels not.

## 7. NOT verified by this audit

- Anything on dgx1/dgx2 (no SSH per task): §6 paths/hashes are
  doc-recorded (2026-12-14 verification) or local-receipt-recorded,
  not re-measured on workers. The `data_N` worker-presence discrepancy
  (§4) is unresolved.
- Per-row aligner identity (Omni vs wav2vec2) for eu8 languages in
  Mixed-era manifests (§2.1) — needs DGX-side receipts/build logs;
  no `OMNI_ALIGN kept` receipts exist on the Mac (§3.4).
- Full-file scan residual: 17 small `.jsonl` in `mynah-tts`/`mynah-stit-wt-*`
  got the first-3-lines probe only; archive contents, `mynah-s2s-private.git`
  packfiles, `.venv`/`.git` internals, and everything outside
  `~/source/personal/` were not searched (§3.5).
- Whether `words_mls23.jsonl` rows' `transcript` (IPA) matches current
  `mls23clean` pool IPA row-for-row — the builder asserted word-for-word
  match for 7,596 self-prompt rows in Dec (`build_clean_mls23.py:7-11`),
  but no pool manifest is on the Mac to re-check against.
- Byte size of `omni1b_v2.safetensors` and `train_ipa_latents.jsonl`
  (no local record; §6 step 6–7 record at recovery).
- `G1_METADATA_RECOVERY.md` per-language hashes cited at
  `03_DATA_LINEAGE.md:54` were not re-read (file not present under that
  name in the current `upb/reviews/20261214_prosody/` listing).

