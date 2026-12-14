# Publication decision report — `v0.2.0-preview.1` (UPB G1, experimental preview)
Prepared 13 December 2026. **Nothing is uploaded. The upload needs the owner's explicit approval of the exact
files listed in section 6.** `v0.1.0` and the hub repository's default branch are not touched by this release.

## 1. Proposal
Publish the EMA weights of the anchor **W2-HYBRID step 8,000** (checkpoint sha256 `0eedf70c…29e5`) as
`v0.2.0-preview.1`, class "experimental preview", in its own directory and tag of the existing hub repository.
Evaluated preview languages (automatic phone recognition only): **Czech, English, Italian, Swahili**. Trained,
not judged by the recogniser: Hindi, Xhosa, Yoruba (Yoruba's stopping is unreliable). **Not in this file and not claimed: French, Kabyle.**

## 2. Was G1 selected, or assumed?
| alternative | considered | outcome |
|---|---|---|
| G1, raw weights of the same step | compared today through one generation path | REJECTED on stopping: 34 of 188 generations at the length cap against 10 for EMA on the parent-language panel; mean trailing non-speech 3.86 s against 2.26 s (on two Kabyle test panels — a language not in this file, quoted as stop counts only — 15 of 146 and 37 of 407 against 0 and 0). Phone error of raw against EMA is not tabulated (records of 10 Dec: "same error rates") |
| a plain Kabyle arm (K0, K0L, K0X, …) or a French arm | checked against the promotion rules | NOT ELIGIBLE: one language added from G1, one or two seeds, read mostly on raw weights; their EMA weights stop later than their raw weights (the opposite of G1), so the weights to ship are undecided; no promotion gate is written for them (`docs/SUPERVISED_TRACK.md` section 14) |
| wait for G2 (consolidated run) | — | not a reason to hold a valid preview (owner's directive); G2 needs decisions that are days away |
| keep `v0.1.0` only | — | G1 covers fewer languages (7 against 23) and stops worse than G0; it is worth publishing as a PREVIEW because it is the first backbone trained jointly with the feature encoder — the line every later generation continues — not because it is a better TTS than `v0.1.0` |
| G1, EMA weights | — | **CANDIDATE** |

## 3. Evidence, by requirement of the directive (labels revised after the reviews)
| requirement | state | evidence |
|---|---|---|
| raw-against-EMA comparison of the candidate | **MEASURED** 13 Dec: stopping (10 against 34 of 188 at the cap; p 0.00002 over sentences) AND phone error (EMA − raw +0.006, 95 % interval −0.007 to +0.020 on the calibrated languages; +0.009 [−0.003, 0.021] on all) | section 2; `docs/SUPERVISED_TRACK.md` "14.1 FORMAL READING"; `reviews/20261213_ema/tables/formal/ema_paired_pv_*`. (The staged `RELEASE.json` still says "not tabulated": true when it was staged; not edited, so the approved hashes stay valid) |
| checkpoint identity | **VERIFIED** | export: every tensor equal to the anchor's EMA (`EXPORT.json`); 12 of 12 generations byte-identical export vs anchor; the staged `model.safetensors` is `0cb301cc…be06`, the manifest's; the loader checks it at load |
| generation provenance, including the directory-reuse defect | **VERIFIED for the generations of 13 Dec only** (stop counts, raw / EMA) | execution audit `reviews/20261213_audit/`. The matched panel of 12 Dec and the table of 10 Dec were NOT audited by that tool: their provenance is their own records (queue entry, parity run). The runner's reuse path still exists; the audit guards it |
| phonetic quality, ordinary multilingual synthesis | **MEASURED** 12 Dec on the exact files through the loader; automatic only | card, table A: at the recogniser's real-speech floor on it, cs, en, sw; hi, xh, yo not judged |
| retention against the earlier generation | **MEASURED** 12 Dec, automatic phone error only | same 94 sentences through G1, G0 and Mixed23: not worse on the four languages; stopping IS worse than both |
| EOS | **MEASURED — weakness** | at the cap: cs 0, it 0, sw 0, en 1, hi 1, xh 1, yo 7 of 24; the stop frame partly follows the seed (`reviews/20261213_release/STOP_FRAMES.md`) |
| trailing silence | **MEASURED — weakness** | all 178 normal stops: mean 1.59 s, median 1.08 s, 26 % above 2 s (real recordings about 0.65 s); the 22 samples 0.9-3.4 s |
| generation failures | **MEASURED** | 10 of 188 at the cap; 5 of 178 normal stops probably incomplete (3 sentences); 0 empty or unreadable |
| standalone loading and inference parity | **VERIFIED, with its scope** | loader vs research evaluator 12 of 12 sample-identical (GPU, 12 Dec, the loader before its input checks); the staged command line regenerates a shipped sample byte-identically (CPU, 13 Dec, the loader as shipped) |
| dataset and weight redistribution rights | **data: every row identified** (7,621 by row against FLEURS metadata, 3,791 by file name); foundation terms read; **weights licence: DECIDED by the owner on 13 December — CC BY 4.0, code MIT (`LICENSE` staged)** | `DATA_LICENCES.md`, `reviews/20261213_release/data_rows_check.json` |
| listening samples with redistribution rights | **DONE; not yet listened to by anyone** | 22 files, two CC0 donated voices, texts identified by corpus |
| languages and limitations recorded | **DONE** | card, `RELEASE.json` (`languages`, `known_weaknesses`) |
| no French / Kabyle claim | **CHECKED** | neither is in the checkpoint; the card and the manifest name both as not in this file |
| independent review | **DONE, reconciled once** | section 5 |

**NOT MEASURED, stated in the card**: naturalness, speaker similarity, language-specific contrasts, utterances
over 19 s, batching, streaming.

## 4. What the four levels say about this release
- Artefact integrity: established for the staged files (hashes, staging self-test).
- Generation provenance: established by the audit for the generations of 13 December; for 10 and 12 December by
  their own records, not by the audit.
- Evaluation completeness: established for the stop counts (13 Dec) and for the matched panel (12 Dec: 94
  sentences × 2 seeds × 3 systems scored); the per-language recognition of the 13 December generations was not
  finished and is not used.
- Scientific validity: "automatic phone error at the recogniser's real-speech floor on four languages, with a
  measured stopping weakness" — one recogniser, 12 sentences per language, no human listening. A preview's claim.

## 5. Independent reviews (`reviews/20261213_release/RECONCILIATION.md`)
Neon (decision and claims): **HOLD, short** — a viable experimental preview once the licences are closed, a human
has listened, the trailing statistics are complete and the card's overclaims are removed; no retraining and no
waiting for G2. Muse (packaging, loader, reproducibility): six must-fix items, among them real loader defects
(unknown symbols generated silently, empty text, short voice prompt, a default device that fails on CPU). Done in
one pass: the loader's checks, the card rewritten, the row-level data check, the foundation's terms, the complete
trailing statistics, a fail-closed staging that runs the shipped command line. **Left open, all the owner's:
listening and the approval (the licence was decided later the same day: section 7).** Done later the same day: the fresh-environment install test and a matched-environment reproduction (section 6). Not done and stated: a lookup
of the Common Voice / MLS rows in those corpora's metadata, a GPU reproduction of the CPU samples.

## 6. Exact files proposed for upload — final staging run (commit `eb5df98`, 13 December 09:24 UTC; worker 1, `upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/v0.2.0-preview.1/`)
39 files. **`SHA256SUMS` sha256 `4d844c2b2a5dd23760ff44436f6bc4bf84812837d82a84ad094abb8339cf569e`.** The staging
reported "READY FOR THE OWNER'S APPROVAL". Destination: the directory and tag `v0.2.0-preview.1` of the hub
repository `pocket-tts-upb`; `v0.1.0`, the existing files and the default branch are not touched.
| file | sha256 |
|---|---|
| `model.safetensors` (1,267,527,004 bytes) | `0cb301cc3dc027a613ceac1c5b4d4f9f7d80f4fff9f1e9a398a8c7fbea4ebe06` |
| `cpe_config.json` | `b6a2b03dc8627f2ef826f9240989eb6eeecfa8f50ab08a16e8b7a090e48f04b9` |
| `model.yaml` | `991f5fd72e55ae6b0be1f8413ea932b558e6ea3dcf91f278f17da0f47d08efee` |
| `LICENSE` (weights CC BY 4.0; code MIT) | `4d051c90d8eb65d792db7c7c83f2d413d2f15eeb93e076cafd312106adb0dba2` |
| `README.md` (the card) | `cccc689aaa3987d4fb15d14a531932700e4a907befd5feb5edb3ace9cc2ec629` |
| `RELEASE.json` | `0d7fed83178f311a7dcba12be74b1fdf4c82e79b2793ce5fd4e822378d48f6f6` |
| `DATA_LICENCES.md` | `2ccc94fdd77b59d31e0baa7d380063bd19a0b0b80cc4cb618e701e3447b08dac` |
| `requirements.txt` | `7c1198ff830e020c6f99051abf64ab4af662313d3aa6f641ece5c117d8ae3b1a` |
| `inference/upb_tts.py` | `6fc66fed9bdb5578c1b365a64fb5d93f82d3deb9593e91fecc93111245aa9210` |
| `upbn/encoder.py` | `e01aa3485a91c457f1dbce4fffade6b959c37a22c7b098a23123228896ce3e6d` |
| `upbn/schema_v3.py` | `b671de1bbfb57d68346d8980d1dddad079916b2e2bb7e9efaea68e5f8b98d24e` |
| `upbn/phonetics_v2.py` | `de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f` |
| `upbn/__init__.py` (empty) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `samples/SAMPLES.json` | `d0230c9d3be67c03e85c8196a995fbb0b0a98324a207af9bb5f4d9db44df803b` |
| `samples/voices/` (2 CC0 prompts) | `32f74a64…07f5`, `5b1bae8b…6a26` |
| `samples/audio/` (22 files) | in `SAMPLES.json` and `SHA256SUMS` |
**Staging self-test (worker's environment): PASS** — manifest hashes equal; 22 samples and 2 voices equal their
records; the shipped command line regenerated `cs_1_voice1.wav` byte-identically from the staged directory alone.
**Clean-environment smoke (a new virtual environment built only from the staged `requirements.txt`; log
`upb-runtime/releases/final_rc_eb5df98.log`, package list `cleanenv_eb5df98.freeze.txt`): the install succeeded
(Python 3.12.3, `torch 2.10.0+cpu` from PyPI, numpy 2.5.5, pocket-tts 4.0.1) and the shipped command line ran:
63 frames, stopped by its own stop, no warning — the same frame count as the shipped sample. The audio is NOT
byte-identical to the shipped sample** (the samples were made with the worker's CUDA build of torch 2.10.0 and
numpy 2.5.4, on CPU): identical bytes hold only in the same environment, as the card says. Whether the two
files differ audibly was not measured.
**Matched environment (13 December 12:36 UTC; log `upb-runtime/releases/matched_env.log`, package list
`cleanenv_matched.freeze.txt`): a second clean virtual environment with the SAME torch build as the samples
(`torch 2.10.0+cu130` from the PyTorch index, numpy 2.5.4, pocket-tts 4.0.1; CPU run) regenerates three shipped
samples (cs, it, en) BYTE-IDENTICALLY through the shipped command line. So the bytes are reproducible outside the
research environment with that build; the PyPI CPU build gives the same frame count and different bytes.**
**Listening pack** (worker 1, `upb-runtime/releases/v0.2.0-preview.1-listening/`, `INDEX.tsv`): the 22 release
samples and the five suspected incomplete generations (research evaluator, corpus-speaker prompts: for listening
only, never published). Not yet served through the listening lab.

## 7. What the owner decides
Decided 13 December: weights CC BY 4.0, code MIT, the original stop configuration stays the default.
1. **Listen** to the listening pack (22 untrimmed samples + the five suspected incomplete generations). No human
   has listened yet: this is a condition, not a courtesy.
2. **Approve — or not — the upload of exactly the 39 files of section 6** (`SHA256SUMS` `4d844c2b…569e`) under the
   tag `v0.2.0-preview.1`. Nothing is uploaded before.

## 8. Refreshed listening pack and release state (14 December 2026)

The owner's feedback on the 13 December pack was incorporated without changing the G1 checkpoint: punctuation-split
is excluded from the main demo; the default path remains the release path; and the faster, under-paused delivery is
recorded as a limitation and as the separate prosody/duration research line. The refreshed pack is a
**PREPUBLISH CANDIDATE**, not a publication.

The worker builder `tools/release/build_g1_public_listening_pack.py` selected 12 rows and 24 default renders from
the available OSS references and wrote the following immutable artifact before owner review:

`UPB_G1_public_listening_pack_20261214.zip` — SHA-256
`399c65532de4567690e32728b2bbe3d4be61ed4f90e5c9544cce666ba5c75e1b`.

Automated checks passed: ZIP integrity; no `private/real` or punctuation-split files; all 36 HTML audio references
resolve; all renders stop by EOS; manifest hashes match; and the 24 HF-style sample WAVs plus two CC0 prompts were
prepared separately. STIT fields are explicitly estimates. ASR, recognised IPA, WER, CER and phonetic error are not
reported because no validated cell was established for this pack. Two Swahili source texts remain `NOT AVAILABLE`;
one retained Xhosa reference carries an automated weak-level warning because no stronger local alternative was
available.

The available source material did not establish a language-tagged, consented native prompt set. Therefore native
voice prompts are not claimed or silently substituted with corpus speakers: the two shipped prompts remain a
separate cross-lingual CC0-donor section. The pack, exact refreshed staging hashes and any HF upload still require
the owner's listening and explicit approval. No upload was performed.

The committed tree `f0153ee` was staged fail-closed on the worker after this refresh. The resulting candidate is
the worker's `UPB_RUNTIME/releases/v0.2.0-preview.1-staging.20261214T070253Z/v0.2.0-preview.1/`, with 41 files;
its `SHA256SUMS` file has SHA-256
`fda2a9494feeda8df7a0fe692b597b356d351a2d1381caf14d432bc64166f04b`. The worker reported manifest equality,
24/24 sample hash checks, and a byte-identical staged-CLI regeneration of the first sample. This is a staging
record, not an upload or owner approval.

## 9. Publication (14 December 2026)

The owner gave explicit GO for the staging SHA
`fda2a9494feeda8df7a0fe692b597b356d351a2d1381caf14d432bc64166f04b` and the separate listening-pack SHA
`399c65532de4567690e32728b2bbe3d4be61ed4f90e5c9544cce666ba5c75e1b`.

The approved 41-file staging directory was uploaded to `gabrione/pocket-tts-upb` under
`v0.2.0-preview.1/` on the `main` revision and tagged `v0.2.0-preview.1`. Hub commit:
`846c73a40092692f89363f4965b639d8d3119a52`.

Post-upload verification through the Hub API found exactly 41 files under the release prefix, no missing or extra
files, and 41/41 content hashes equal to the staging tree (SHA-256 for LFS files and Git-blob hashes for small
files). The pre-existing `v0.1.0` tag remains present at its original commit. No checkpoint, training tree or
worker queue was modified by publication.
