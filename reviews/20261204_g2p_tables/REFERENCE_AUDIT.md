# Reference audit after the G2P table review (2026-12-04)

Read-only audit. Nothing here was edited on a public artifact; proposed replacements for published cards are in
`proposed_cards/` (full file + `.diff` against the published text). HF repos are named by repo name only (owner
namespace: see `~/upb-release-20261202/release/RELEASE_MANIFEST.json`).

States read: engine repo `origin/main` = GitHub `main` = b060fcb (verified with `gh api`), local `main` a696db2,
`phon-v2` 50dbbc6, `g2p-tables-relabel` 4942555 (local, the fixes of this review); STIT `origin/main` = GitHub `main`
= 06ba2d8, release tag `v0.1.0`; HF refs and raw READMEs / manifests fetched over HTTPS (public).

## 0. The one item that changes code behaviour (fix before merging `g2p-tables-relabel`)

**Serving parity of the released models.** The in-process phoneme talker reads the model's `lexicon/<lang>.tsv` first
and falls back to `labs/phoneme_tts/g2p/<lang>.csv` (current tree) for words a table lacks
(`hybrid/tts/phonemes/inproc_build.py:1-5`, `g2p_plan`), and `frontend.PROFILES["africa"]` maps zu yo ha lg rw to
`rules` (`hybrid/tts/phonemes/frontend.py:30-36`). The released Mixed23 v3 and the African phoneme model were trained
on the OLD labels. Once the reviewed tables reach `main`, out-of-lexicon African words would be phonemised with the
new conventions (ɓ, ŋɡ, ǁ, t͡sʼ, ũ˥ ...) that the released weights never saw. Matters: code path, published model.
Required before merge: version the tables per model, e.g. (a) serving reads `<model dir>/g2p/*.csv` before the repo
tables (v3 already ships `g2p/xh.csv`, `g2p/sn.csv`; add zu yo ha lg rw at the pre-review commit `a696db2` to a
docs/assets-only revision), or (b) freeze the pre-review set as `labs/phoneme_tts/g2p/v1/` and select it by the
model's `manifest.json` `frontend` / G2P version. Not done here (engine change, owner decision).

## 1. Engine repo (GitHub `mynah-org/mynah-s2s`, `main` = b060fcb, PUBLISHED)

africa-g2p is still a real dependency, but only of the AfricaTTS talker (third-party model with its own G2P):
`pyproject.toml:44` (`african` extra, `africa-g2p==0.3.5`), `hybrid/scripts/setup_african.py:81,116`,
`hybrid/tts/africatts/inproc.py:37-63`, `hybrid/server/build.py:126,435-440`. Those references are correct and stay.
It is NOT imported on our phoneme model's default path; it is selectable only as an explicit override
(`frontend.BACKENDS["africa-g2p"]`, `--g2p LANG=africa-g2p`) and in `ipa_words.AfricaG2P` for rebuilding old labels.

| file:line (origin/main) | current text | proposed | matters? |
|---|---|---|---|
| labs/phoneme_tts/README.md:32-34 | "espeak-ng reads only Swahili and Amharic of these languages; for the others our own ... tables give the IPA the model was trained on word for word (agreement .998-.9999)" | see `proposed_cards/mynah-s2s_labs_phoneme_tts_README.md.diff`: tables label every African language of the next model (sw, am included); released models must be served with their own revision's tables | published doc; becomes false once the reviewed tables merge |
| labs/phoneme_tts/README.md:59-60 | "for zu, yo, ha, lg, rw from africa-g2p 0.3.5 at training time, which our tables in `g2p/` reproduce at serving time" | "... at training time for the released models ...; the next model's labels come from our reviewed tables" | published doc; historical part stays |
| labs/phoneme_tts/README.md:77-80 | "`profiles/africa.json`: Swahili (and Amharic) ... with espeak-ng ... Other African languages need `--g2p africa-g2p`" | "the African stages as they were run ...; new runs use `--g2p rules` for every African language" | published doc |
| labs/phoneme_tts/pyproject.toml:29-30 | "# the G2P of the African languages espeak-ng does not read (until our own rule tables replace it)" / `africa = ["africa-g2p==0.3.5"]` | "# only to rebuild the labels of the released African stages (our rule tables replaced it)" | published; comment only |
| labs/phoneme_tts/ipa_words.py:2-3 | "(AfricaTTS's recipe, with espeak-ng instead of africa-g2p for our languages)" | "(the recipe of the AfricaTTS training code; IPA from espeak-ng or our rule tables, africa-g2p only to rebuild old labels)" | published docstring |
| labs/phoneme_tts/profiles/africa.json:3, :88, :116 | "_note": "... the others need africa-g2p ...", "africa-g2p IPA (research use ...; our own tables before a release)" | keep as history (they describe the runs as run); add one top-level `_note` that new runs use `g2p: rules` for sw / am too | history; the `"g2p": "espeak"` of sw / am (lines 15, 21) must switch to `rules` for the next African run |
| hybrid/tts/phonemes/frontend.py:34 | `"africa": {"sw": "espeak", "am": "espeak", "zu": "rules", ...}` | per-model G2P map (from the model's `manifest.json`), see section 0; for the next model sw / am = `rules` and xh / sn added | code path |
| hybrid/tts/phonemes/inproc_build.py:5 | "the African rule tables (ours, MIT) and africa-g2p stay usable as the fallback for words a table lacks" | "the rule tables of the model's revision (ours, MIT) are the fallback ..." | code docstring; behaviour in section 0 |
| NOTICE.md | no G2P / africa-g2p mention | none needed (no third-party table data is shipped) | - |

`phon-v2` branch, `docs/phoneme-tts-training.md` (local branch, not on GitHub `main`; the permanent training record):

| line | current text | proposed | matters? |
|---|---|---|---|
| 101-102 | "Phonemes from espeak-ng 1.51 ... and from our rule tables for zu, yo, ha, lg and rw (section 2)" | "... from africa-g2p 0.3.5 (zu yo ha lg rw, a-stages) and our rule tables (xh sn, and every African language from the relabel of 2026-12)" | record: VERIFIED facts must match |
| 168 | "a3 ... (FLEURS; africa-g2p IPA)" | keep (history) | history |
| 303-305 | "espeak-ng 1.51 for the European languages, sw and am; africa-g2p 0.3.5 rules for zu, yo, ha, lg and rw" | keep (frontend 1 history) | history |
| 309-310 | "Serving rebuilds the same IPA: our rule tables in `g2p/` reproduce africa-g2p's training IPA with word agreement .998-.9999" | "... the PRE-REVIEW tables (a696db2) reproduce ...; the reviewed tables (2026-12) do not, and are for the next model" | record |
| 1763-1767 | "Known open candidates (2026-11-27): Hausa `sh` / `ts` ..., Zulu `x` written ǂ ..., Yoruba onset n written ŋ ..." | mark these as FIXED in the tables (relabel v7, 2026-12-04), not yet in any trained model | record (must be updated with the PLAN per the training-doc rule) |

## 2. STIT (GitHub `mynah-org/mynah-stit`, `main` = 06ba2d8, tag `v0.1.0`, PUBLISHED)

No stale label-source claim. `docs/research/ctc-tail.md:53-54` "Expected IPA: the multilingual TTS frontend
(espeak-ng for 16 languages, rule tables for zu yo ha lg)" describes a past measurement: keep as history, optionally
add "(frontend as of 2026-11; tables revised 2026-12)". `docs/PROVENANCE.md:51` ("Africa TTS fork revision we read
(b4508ae)") is loader attribution, correct. `docs/PROVENANCE.md:65` "Not transferred: Frontend / G2P language tables"
stays true. Suggested follow-up (STIT-first rule): add the review's orthography bundle (`G2P_REVIEW.md` lines 162-176)
as a `case:` inventory fixture.

## 3. Hugging Face (PUBLISHED)

Tags / branches read from the refs API:
- `pocket-tts-phonemes-multilang`: tags `v1-eu14-s9-15000`, `v2`, `v3-mixed23-n-14250`, `v3-wip`; branches `main`
  (95c7076, 14-language card with the Mixed23 notice), `v3` (ebb705d), `v3-wip` (56a57cf). The refs API gives the tag
  `v3-mixed23-n-14250` target 6a176263b2 while RELEASE_MANIFEST.json records ebb705dbc7 (branch `v3` head); the README
  and manifest served at the tag equal those of branch `v3`, so this is probably the tag object id: verify once.
- `pocket-tts-upb`: tag `v0.1.0`; `main` e313f00 (card corrected 2026-12-03 after the release; the local copy
  `~/upb-release-20261202/release/upb_README.md` is older than the published card).

| repo / ref / file | current text | proposed | published? |
|---|---|---|---|
| multilang `v3` README.md, "Input" | "espeak-ng 1.51 with stress for most languages, our rule tables for zu, yo, ha, lg, rw, xh, sn" | state the label provenance (zu yo ha lg rw trained on africa-g2p 0.3.5 output, reproduced by our MIT tables; xh sn labelled with our tables), and that the reviewed mynah-s2s tables must NOT be used with this revision (`proposed_cards/pocket-tts-phonemes-multilang_v3_README.md.diff`) | yes |
| multilang `v3` README.md, "Limitations" | (no list of known label errors) | list the label errors this revision inherits (Zulu ǂ for ǁ, Nguni b, nɡ, Yoruba onset n, Hausa ts / sh, Amharic ጸ / ፀ, Kinyarwanda sh, Luganda nny) | yes |
| multilang `v3` manifest.json `licences.xh_sn_g2p` | "see source project provenance" | "MIT rule tables of mynah-s2s ... the versions shipped in g2p/" + `label_provenance` field (`..._manifest.json.diff`) | yes |
| multilang `v3-wip` README.md (= `.work/hf-v3-wip-README.md`) | "extends the existing Mixed21 ... does not replace the V2 release"; "experimental rules assets included under `g2p/`" | leave: superseded WIP tag (the `v2` tag's manifest lists 14 languages, so "Mixed21" does not match it; at most add a one-line "superseded by v3-mixed23-n-14250") | yes, historical |
| multilang `main` README.md | 14-language model, espeak-ng only | no G2P change needed | yes |
| upb `main` README.md:36 | "`upb_tts.py`, `g2p_espeak.py` ... text → IPA through libespeak-ng" | "... espeak languages only; for zu yo ha lg rw xh sn pass `--ipa` made with the backbone revision's tables" | yes |
| upb `main` upb_tts.py:14 | "Text is converted to IPA word by word with libespeak-ng (the convention of the training data)" | "... the training G2P of the espeak languages only; zu ... sn were trained on rule-table IPA, so pass --ipa" | yes (code) |
| upb `main` README.md:127 | tokenizer attribution to the africa-tts project (MIT) | keep (correct attribution) | yes |

What a corrected release needs:
- Card / manifest wording (rows above): a docs-only commit on branch `v3` of the multilang repo and on `main` of the
  UPB repo. Weights unchanged, so no new model tag; keep `v3-mixed23-n-14250` pointing at the released files (a tag
  is the immutable reference users pinned) and state in the card which commit carries the corrected text. If the
  owner prefers tags to carry the corrected card too, a new tag such as `v3-mixed23-n-14250-card2` on the docs commit.
- Shipping the pre-review zu yo ha lg rw tables beside `g2p/xh.csv`, `g2p/sn.csv` (section 0, option a) is an asset
  addition: same docs-only commit, no weight change.
- A model trained on the relabelled manifest is a new release: new tag (e.g. `v4-...`), its own `g2p/` with the
  reviewed tables (and `ha.pre.json`, `yo.pre.json`), its own `lexicon/` rebuilt with them, manifest `g2p` = `rules`
  for all nine African languages.

## 4. What the workers actually use (read-only check, 2026-12-04)

- No engine / serving process runs on either worker (only static http servers and the dashboard). Frozen code
  snapshots under `~/frankenstein-lab/code-*` (both workers) all carry the PRE-review tables (e.g. zu `b,b`), as they
  should for the models trained with them.
- Running jobs (V-NAT, VI-B, U7 train, r1 acquisition): none reads `g2p_mit_relabel/` or the new v2 donor files.
- Still pointing at the ORIGINAL labels `~/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl` (correct for
  analyses of the released backbone; switch only for analyses of a model trained on the new labels):
  `regression/eval_recovery/build_eval_clean.py:27`, `regression/mk_replay_split.py:16` (UPB replay rows),
  `regression/donor_atlas/run_stit.sh:5`, `regression/donor_atlas/build_donor_atlas.py:32`,
  `regression/atlas/mixed23_exposure.json`, `regression/stit_integration/mixed23_scan/scan_meta.json` (worker B).
- To switch for the next Mixed23 training: manifest `~/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit/`
  (train_ipa.jsonl, train_ipa_latents.jsonl, valid_ipa.jsonl; relabel v7 = tables at 4942555, report
  `relabel_v7/RELABEL_REPORT.json`); a code snapshot that contains the reviewed tables + `*.pre.json` + the
  `words_of(text, lang)` change (any eval / serving that rebuilds IPA); profile `africa.json` sw / am `g2p: rules`;
  eval sets and lexicons rebuilt with the same snapshot; the UPB replay split if UPB is retrained on new labels.
- Kabyle / Arabic donors: running experiments keep `kab_g2p.py` / `ar_g2p.py` and their manifests (sha256 checked
  before and after on both workers: unchanged). The v2 G2Ps and relabelled copies are new paths only:
  `regression/kab_acq/kab_g2p_v2.py`, `kab_orthography_rules_v2.json`, `regression/ar_donor/ar_g2p_v2.py`,
  `regression/g2p_v2_kabar/kab_manifests_v2/`, `~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/` (worker A;
  copies and reports in `kabar_v2/`).

## 5. Results recorded with this audit

Relabel v7 (worker B, tables 4942555), agreement with the ORIGINAL labels (stress ignored): zu 0.686, xh 0.693,
sn 0.808, yo 0.816, ha 0.947, lg 0.980, rw 0.846, sw 0.968, am 0.963; UPB segmenter v2: 0 unknown characters in all
nine languages; every top difference is an intended correction (`relabel_v7/measure_pipe.log`,
`relabel_v7/spotcheck.txt`: 20 words per changed rule, 24 rules).

Kabyle v2 vs v1 labels: IPA identical (word agreement 1.000; no written ʷ in the manifests), flags only: usable ðˤ
targets +51 train / +4 eval (word-initial ḍ no longer flagged); k now `spirant_k_fric` / `spirant_k_stop`. Arabic v2
vs v1: word agreement 0.78-0.82 (connected reading: wasl vowel elided after a word, case endings / construct t read,
pause-final vowel dropped; relative pronouns allaðiː; plural -uː), usable q ħ ʕ sˤ dˤ tˤ ðˤ tokens IDENTICAL in every
manifest, 2 rows rejected for unsupported letters (ڨ, ھ), 0 flag / phone misalignments.
