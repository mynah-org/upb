# Gallery LAN prep — missing text, SW/XH/YO candidates, route recovery (2026-12-27)

Mac-only light prep. Zero SSH, zero GPU, zero downloads, no audio generated, no UX
code touched. Read-only inputs; the only writes are the three files in this
directory. Machine-readable companions: `missing_text.json`,
`swxhyo_candidates.json` (both emitted mechanically from the local records cited
below and JSON-validated).

## Inputs actually used (and one path substitution)

- `~/Downloads/UPB_listening_20261227_preview2/gallery_coverage.json` +
  `gallery_coverage.md` — 78 source rows; 9 languages present (ar cs de en es fr
  hi it pt); sw/xh/yo absent (`new_generation_needed`); actions:
  `missing_text` ×7, `route_not_recorded` ×78, `compute_metrics` ×78,
  `reusable` ×71.
- `~/Downloads/UPB_listening_20261227_preview2/manifest.json` — 78 rows, identity
  `UPB D3b@3000`, checkpoint `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`.
- **Requested** `~/Downloads/UPB_listening_latest/manifest.json` **does not exist
  on this Mac.** The substitute used: `~/Downloads/UPB_listening_latest_BUILD/
  pack_final3/manifest.json`. Its 78 rows are identical to preview2's (0 differing
  rows), and its file SHA-256 (`4b126fd1…9651e4`) matches preview2's
  `html_rebuild.source_manifest_sha256` / `source_pack: UPB_listening_latest`.
  So pack_final3 **is** the source pack locally.
- Build inputs beside it: `UPB_listening_latest_BUILD/inputs/pool.jsonl`
  (round-1, 73 rows, placeholder identity) and `inputs2/pool.jsonl` +
  `inputs2/pool_licensed.jsonl` (78 rows, the current pack's build pool).
- Generation handoff mirror: `~/Downloads/upb_gallery_handoff/gen/`
  (`results.json`, `eval_manifest.jsonl`, `texts.jsonl`, `eos_traces.jsonl`).
- Repo records: `docs/datasets/REGISTRY.md`, `docs/IPA_FRONTEND.md`,
  `docs/DONOR_ATLAS.md`, `reviews/20261225_phonetic/ATLAS.md` + `SELECTION.md`,
  `releases/mit-inference-compat-20261215/` (README, `PANEL_RECEIPT.json`,
  `records_G1_A0.jsonl`, `records_A1.jsonl`),
  `reviews/20261222_neon_h1/phase0/gate_manifest.jsonl`,
  `reviews/20261227_evening/gallery/RECEIPT.md` (read-only; its LAN backlog
  agrees with the coverage counts above).

Join sanity (measured locally): manifest `used_ipa` == handoff `eval_manifest`
`ipa` == handoff `results.json` `ipa` for **78/78 rows** (joined on
`variant_label`). `results.json` reports `elapsed_s` 103.19 for its 78 renders.

## 1. The 7 `missing_text` rows — all Czech, 3 distinct items

Every cs row in the pack is affected (7/7). The missing fields on each row are
`text`, `target_text`, `prompt_text` and `reference_transcript` (all null;
`expected_ipa`/`prompt_ipa` are also null on all 78 rows, but only the text
fields are flagged `missing_text`). What **is** recorded per row: the sent
(`used_ipa`) IPA, speaker label, prompt/reference/generated players, and a
`reference_source` with worker path + licence (MLS clean pool, CC BY 4.0;
prompt licence CC0-1.0 in `inputs2/pool_licensed.jsonl`).

| row id | distinct item | sent IPA (`used_ipa`) |
|---|---|---|
| `cs__cs__common_voice_cs_25922309` | 25922309 | `kˈomise a ʃpˈaɲelskeː pr̝̊ˈet͡sedɲˌit͡stviː` |
| `cs__cs__common_voice_cs_22465834` (+`_altA`, `_altB`) | 22465834 | `fʃˈak mˈuːʒe biːt ˈuːspjeʒnaː pˈoʊze dˈemokrˌatit͡skaː ˈevropa` |
| `cs__cs__common_voice_cs_23963045` (+`_altA`, `_altB`) | 23963045 | `prˈostr̝̊edɲˌit͡stviːm ˈozbrojˌeniːx sˈil rˈuskeː fˈederˌat͡se` |

Local search log (all negative — this is why the status is BLOCKED-absent):

- preview2 / pack_final3 manifest: text fields null on all 7 cs rows.
- `inputs2/pool.jsonl` + `pool_licensed.jsonl`: same 7 ids, text fields null;
  these pool files do not even carry `frontend_id`/`ipa_route` keys.
- handoff `texts.jsonl`: explicit `{"text": null}` entry for every cs filename.
- handoff `eval_manifest.jsonl` + `results.json`: IPA only; no text field, no
  route/frontend keys (key lists in `missing_text.json`).
- Round-1 pool (`inputs/pool.jsonl`) cs rows are *different* items
  (`pub-cs__13856974835316716349…`, `mit-cs__…36650783…`, `ms-cs__…10044796727923260407…`);
  none of the three missing ids appears there. Repo-wide search for
  `22465834|23963045` finds only the round-1 receipt's audio-path mention of
  25922309 (no text).

Recovery source (worker-only): the source pool that produced the reference
audio. `eval_manifest` records, per item, `split.source_audio` =
`/home/gabriele/frankenstein-lab/phon/recipe_eu/data/cs.cv/audio/common_voice_cs_<id>.wav`
(Common Voice 17 cs) and the reference wav under
`/home/gabriele/fable-upb-staging/data/mls23clean/wav/target/cs__common_voice_cs_<id>.wav`.
The orthographic transcript should sit in the cs.cv pool metadata (CV sentence
table) and/or mls23clean transcript sidecars — **exact sidecar filename:
BLOCKED-absent locally** (no local record names it). Do not reconstruct text
from IPA; that would fabricate orthography.

Exact LAN retrieval (read-only; discovery first, then text-only extraction;
`$STAGE` = `~/fable-upb-staging` per `docs/dgx.md`):

```bash
# 1) discovery — confirm transcript sidecars exist and their names (dgx = worker 1)
ssh dgx 'ls ~/frankenstein-lab/phon/recipe_eu/data/cs.cv/; ls ~/fable-upb-staging/data/mls23clean/'
# 2) extraction — text sidecars only, no audio/model load
ssh dgx 'STAGE=~/fable-upb-staging; $STAGE/cpu.sh python3 -c "
import pathlib
ids=[\"25922309\",\"22465834\",\"23963045\"]
roots=[pathlib.Path.home()/\"frankenstein-lab/phon/recipe_eu/data/cs.cv\", pathlib.Path.home()/\"fable-upb-staging/data/mls23clean\"]
for root in roots:
  for p in root.rglob(\"*\"):
    if p.is_file() and p.suffix in (\".txt\",\".tsv\",\".jsonl\",\".json\",\".csv\"):
      for ln in p.open(errors=\"ignore\"):
        if any(i in ln for i in ids): print(p, ln.strip()[:400])
"'
```

Then backfill the 3 distinct texts into a **new** manifest revision (see §3
procedure — never edit the pack in place). The `_altA/_altB` variants share
their base item's text/IPA, so 3 lookups close all 7 rows. Per-row detail,
worker pointers and the local-search log: `missing_text.json`.

## 2. SW / XH / YO candidate inventory (local records only)

Zero sw/xh/yo rows in the current pack: no reference, prompt, generation or
metrics for the current checkpoint. What exists **locally** is records, not
usable gallery rows. Four local record families (full detail in
`swxhyo_candidates.json`):

1. **Round-1 pool** (`UPB_listening_latest_BUILD/inputs/pool.jsonl`, 73 rows):
   sw ×4 — all renders of one item (`mit-sw__sw__common_voice_sw_29859709`,
   G1/A0 × HIST/MIT), **no text, no prompt** (`prompt_wav` null);
   xh ×6 — two `pub-xh` FLEURS rows (same text, prompts `donor-0a67` /
   `donor-1410`, `voice__0a67.wav` / `voice__1410.wav`, prompt licence CC0,
   reference FLEURS CC BY 4.0) + four `mit-xh` renders of item
   `xh__9010459134397514512` (no text/prompt);
   yo ×8 — four `pub-yo` FLEURS rows (two texts × the same two donor prompts,
   same licence pattern) + four `mit-yo` renders of `yo__6713804320134205385`.
   **All referenced audio files are absent on this Mac**
   (`~/Downloads/UPB_listening_gallery_v3/` does not exist; verified
   `prompt_wav_local_exists=False` on sampled rows), and these renders are
   G1/A0-era, not D3b@3000. They cannot be relabelled into the current pack.
2. **MIT-compat panel** (repo, `releases/mit-inference-compat-20261215/`):
   2 items per language — sw `29859709`, `36003676`; xh `9010459134397514512`,
   `2982973636291836064`; yo `6713804320134205385`, `7803682351272351716` —
   all `CANDIDATE_RULE_EXECUTION_CLEAN`, PASS renders on G1/A0/A1. Records
   only: no text, prompt, reference or audio in the bundle (by its README).
   Candidate-clean ≠ MIT-verified: `table_lineage_verified=false`.
3. **Neon H1 gate manifest** (repo, 170 rows; 12 per sw/xh/yo): filename,
   per-utterance speaker label, worker audio path, IPA. No text, prompt or
   licence fields. Shows worker audio pools exist (`mls23clean/wav/target/…`,
   `r9pool7/wav/target/…`, `upb-runtime/staging-trim3/audio/…`) — contents
   unverified tonight (zero SSH by design).
4. **Registry pools** (`docs/datasets/REGISTRY.md`): G1-original pool
   `data/r9pool7s/train.jsonl` on both workers (SHA-256 `44005561…e86bd09`;
   FLEURS rows sw 362 / xh 348 / yo 1,739 CC BY 4.0; CV17 sw 1,638 CC0);
   MIT sidecar **dgx2 only** (`mixed23_data_N_mit`; unsafe quarantined
   sw 32 / xh 119 / yo 230 + 2 yo alignment); `r9pool7s_xhbal` dgx2-only with
   licence `null`; `recipe_africa` (23G, contents/licences unenumerated);
   SLR86 Yoruba CC BY-SA candidate (not downloaded). `DONOR_ATLAS.md`: sw/xh/yo
   are Mixed23 incumbents (unique h 28.18 / 9.33 / 7.51); speakers unknown for
   CV/FLEURS rows (client-id map not on worker).

Per-language gaps (all three): **reference** missing locally (worker audio per
registry/gate paths, unverified); **prompt** missing locally (only round-1
xh/yo donor-prompt *paths*, files absent, SHA unverified; sw has no prompt
record at all); **generation** needed with the current checkpoint;
**metrics** needed (ASR/PER pass exists for none of the 78 present rows
either; xh clicks are recogniser-invisible and yo tone is UNTESTED per
`SELECTION.md`, so PER cannot carry those claims); **licence/IPA blockers**:
FLEURS CC BY 4.0 + CV17 CC0 are pool-clean but per-prompt redistribution rights
must be recorded at selection; HIST routes are eSpeak-family (registry:
yo=`rules`, sw=`espeak`, xh=`espeak`); MIT candidate tables are
execution-clean only — lineage/licence open (`docs/IPA_FRONTEND.md`), and
`r9pool7s_xhbal` must not be used until receipted.

Grouping plan:

- **Present 9 languages (current pack, computed from manifest):** 18
  same-text/different-voices groups of 3 (ar×2, cs×2, de×2, en×2, es×2, fr×2,
  hi×2, it×2, pt×2; each: 1 text/IPA, 3 distinct prompt SHA-256, all players
  present). Same-voice/different-texts: see §4.
- **sw:** no group constructible locally (one text-less item, no prompts).
  Needed: recover one item's text on worker → ≥2 independent prompts → ≥2
  current-checkpoint generations (same-text group); +1 generation for a
  2-text same-voice group.
- **xh:** same-text/different-voices *candidate by prompt path only*
  (round-1 pub-xh item `14542567226151356185`, prompts donor-0a67/1410).
  BLOCKED locally: files absent, SHA unverified, old-era renders. Rebuild =
  verify prompts on worker, regenerate 2 rows. Same-voice: +1 generation
  once a prompt is verified.
- **yo:** both group types exist *by prompt path only* in round-1 records
  (2 texts × {donor-0a67, donor-1410}); same BLOCKED-locally caveats.

## 3. Route metadata recovery (`route_not_recorded`, 78 rows)

Local evidence (all checked): per-row `frontend_id`, `ipa_route`,
`ipa_route_status` are **null on 78/78 manifest rows**; the pack identity
carries only the descriptive string `"true IPA per row (results.json ipa; sent
IPA on each card)"`; `inputs2` pool files lack those keys entirely; handoff
`results.json` / `eval_manifest.jsonl` / `texts.jsonl` have no route/frontend
keys at all. Joining across records changes nothing: `used_ipa` is identical
everywhere (78/78), but no local record states *which frontend/route produced
that IPA per row* for the D3b@3000 generation. The round-1 pool shows the
shape a recorded route takes (`EXACT IPA INPUT TO THE G1 LOADER`,
`CANDIDATE_RULE_EXECUTION_CLEAN`, `NO_MIT_TABLE`) — for different rows/era.
`docs/IPA_FRONTEND.md` forbids inferring routes per language from genealogy;
the G1-receipt language defaults (cs/en/hi/it historical eSpeak) describe the
G1 pool, and these 78 rows arrived via the eval "true IPA" path, so copying
language defaults into rows would be fabrication.

**Status: BLOCKED-absent locally for all 78.** Exact LAN backfill (read-only
extraction → new revision; never edit a pack in place silently):

```bash
# 1) locate the source pack manifest on the worker (path not recorded locally)
ssh dgx 'find ~/Downloads ~/fable-upb-staging -maxdepth 5 -name manifest.json 2>/dev/null'
# 2) read-only extraction, join on variant_label (verified join key, 78/78 IPA-equal)
ssh dgx 'STAGE=~/fable-upb-staging; $STAGE/cpu.sh python3 -c "
import json,pathlib
src=pathlib.Path(\"<FOUND_SOURCE_PACK>/manifest.json\")
rows=json.loads(src.read_text())[\"rows\"]
for r in rows: print(r.get(\"variant_label\") or r.get(\"id\"), r.get(\"frontend_id\"), r.get(\"ipa_route\"), r.get(\"ipa_route_status\"))
"'
```

Procedure: (a) record source path + SHA-256 of every file read; (b) write an
overlay sidecar + `manifest.rev2.json` in a **new** pack directory with a
provenance note (extractor, date, sources); originals untouched; (c) rows the
source does not cover stay null → the fail-closed "route not recorded" label
stays (per `RECEIPT.md`: record at generation — if the upstream generation
records also lack route, the honest fix is recording it at the next licensed
regen, not backfilling by inference); (d) HTML-only refresh via
`listening_gallery.py --from-pack` (0 GPU-h) + `verify_pack` if the
coordinator wants the recovered route displayed.

## 4. Same-voice / different-texts — verdict: 2 true groups exist

Criterion (per task): identical prompt-audio raw SHA-256, different target
texts. Result over all 78 rows (76 distinct prompt SHAs):

| language | prompt SHA-256 | rows |
|---|---|---|
| it | `6d22e59a8a3e6f6b48a6fcb277a0a68144c0bedbe3f45255632ee386bfd064f6` | `it__it__7444_6589_000148_altB` + `it__it__13092_11418_000025` |
| pt | `37078a336cae0acd52fd3b0e9e91fe4ebb8773602afccd6ed37f619d06380c52` | `pt__pt__2961_10229_000120` + `pt__pt__12865_13396_000016_altB` |

Corroborated by re-hashing the local pack prompt files
(`raw__…__prompt.flac`): hashes match the manifest exactly, in minutes, on
this Mac. Both rows in each pair have prompt+reference+generated players
included. The pairs cross demo_groups (each `altB` was borrowed as a prompt
for another text's same-text group), so today they are unlabelled as a
same-voice demo — regrouping needs **zero new generations**. Caveat: the
it pair's texts are long natural sentences, not a minimal pair; and one pair
per language is thin evidence for any voice-consistency claim.

For ar/cs/de/en/es/fr/hi **no** same-prompt multi-text group exists
(prompt-speaker labels also show no shared prompt). Creating one 2-text group
per such language = **7 generations** (reuse one existing prompt per language
with a second text/IPA). Cost class (estimate, not tonight's measurement):
handoff `results.json` measured 103.19 s elapsed / 78 renders ≈ 1.3 s per
render GPU compute (load/queue excluded); the evening receipt estimates
≤1 GPU-h for ~30 generations. Either way: seconds-to-minutes class, ≪0.01
GPU-h expected — but queue/budget rules still govern the actual run.

## NOT verified

- Anything on either worker (zero SSH by design): cs transcript sidecar
  existence/name, source-pack manifest path/route fields, sw/xh/yo pool
  contents, prompt files for round-1 donor prompts.
- Round-1/MIT-panel/gate-manifest audio: files absent locally; existence on
  workers asserted only as recorded paths in local records.
- Whether `results.json`'s 103.19 s elapsed includes load/queue time (cost
  class is an estimate from that number + the receipt's ≤1 GPU-h estimate).
- Coverage `demos` column definition (cs shows 3 while manifest has 6
  same-text rows in 2 groups); grouping above is computed directly from the
  manifest, not from that column.
- Prompt-SHA equality is taken from manifest `raw.sha256` fields, corroborated
  by local re-hash for the 2 same-voice pairs only (not all 78 prompts).

