# Incremental release process (how a generation becomes public; written 2026-12-13 for whoever coordinates next)

Policy and classes: `docs/RELEASE_POLICY.md`. What is public: `docs/RELEASE_REGISTRY.md`. What each generation can
do: `docs/MODEL_CAPABILITY.md`. This file is the PROCEDURE and the current pointers. The repository is the memory:
if these pointers and the registry disagree, the registry and the files on the workers decide, and this file is
corrected in the same commit.

## Principle (owner's directive, 2026-12-13)
A useful multilingual model is released on what it does for its SUPPORTED languages. Composition of unseen sounds
(Track C) is research: it does not gate a release, and a release never claims it. One backbone improves
generation by generation; there is not one model per language. A language is "supported" in a card only if that
capability was measured on the EXACT released file.

## Current pointers (update with every promotion)
| what | which | where | state |
|---|---|---|---|
| latest PUBLIC UPB model | `v0.2.0-preview.2-rev3` (A0 recommended root, A1 experimental variant; G1-original retained) | hub repository `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.2-rev3` | published 2026-12-15; 17/17 files and hashes verified before immutable tag creation; `v0.2.0-preview.1` never overwritten |
| previous PUBLIC UPB model | `v0.2.0-preview.1` (G1: W2-HYBRID step 8,000, EMA weights; evaluated preview languages cs, en, it, sw) | hub repository `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.1` | published 2026-12-14; 41/41 files verified; never overwritten |
| latest INTERNAL validated training anchor | G1 = `W2-HYBRID` step 8,000 (sha256 `0eedf70c…29e5`), full resumable checkpoint | worker 1 campaign tree; verified copy on worker 2 (`docs/MODEL_REGISTRY.md`) | every arm of December forks from its EMA |
| active EXPERIMENTAL checkpoints | plain Kabyle arms (`K0`, `K0b`, `K0L`, `K0Lb`, `K0X`, `K0Xb`), plain chain (`A0`, `A0b`), French dose arms (`FS0`, `FR1`, `FP1`, `FR3`, …), contrast and retention arms (`A`, `AB`, `AB6n`, `B6d`, …), plain holdouts (`PXZS1`, `PXZS2`) | `~/upb-runtime/exp/nc1/<ARM>/train/` on the worker that trained them | NONE is a release candidate (see "eligible" below) |
| capabilities per checkpoint | G0, G1: `docs/MODEL_CAPABILITY.md`; arms: the readout sections named in `FINDINGS.md` | — | Kabyle and French exist ONLY in experimental arms: no public file has them |

## What is eligible for promotion, today
- **G1 as an experimental preview**: eligible (its gates are those of `docs/RELEASE_POLICY.md`, "experimental
  preview"; the evidence is in the decision report).
- **Any Kabyle or French arm**: NOT eligible. Each is a single-language acquisition from G1 with one or two seeds,
  read mostly on raw weights; the EMA weights of these arms stop later than their raw weights
  (`docs/SUPERVISED_TRACK.md` 14.1-14.2b), the fork / export weights are undecided (section 14 item 2), and the
  promotion gates of section 14 item 4 are not written. A generation G2 is a consolidated run (section 14, "G2"),
  not one of these arms.

## The procedure, step by step (each step leaves a file; nothing is uploaded before step 9)
1. **Candidate and anchor.** Name the anchor (full resumable checkpoint, hash from its index) and the weights to
   ship. Compare raw and EMA of the anchor through ONE generation path on the supported languages; ship the
   better-stopping set and say which in the card.
2. **Export.** `tools/release/export_inference.py ANCHOR OUT` → `model.safetensors`, `cpe_config.json`,
   `model.yaml`, `EXPORT.json` (every tensor equal to the anchor's chosen weights).
3. **Identity and parity.** The export against the anchor through the pinned evaluator (`run.sh export-parity`),
   and the standalone loader against the evaluator (`run.sh infer-parity`: identical audio).
4. **Evaluation, and what it was run on.** (a) The EXACT export through the shipped loader on the matched panel
   (`run.sh matched`: the release, the previous generation and the legacy model on the same sentences): per
   language the phone error against the recogniser's real-speech floor, generations at the cap. (b) Stopping on
   the larger panel (anchor weights through the evaluator): at the cap, trailing non-speech over ALL normal stops
   against real recordings, the share at a seed-shared frame, STIT's premature-end flags. (c) The execution audit
   (`experiments/nc1/audit_entries.py`, `audit_pairs.py`) covers the queue generations it is run on: say which
   runs it covered and which rest on their own records. The card states, per number, the file and the code.
   A language whose recogniser fails its own floor is "trained, not judged", never "supported".
5. **Rights.** `releases/<tag>/DATA_LICENCES.md`: EVERY training row identified — looked up in the corpus's
   downloaded metadata where the id allows it, by file-name convention otherwise, and the two said apart; the
   foundation's published terms read on the day (licence and any gate statement, carried into the card); the
   weights' licence (owner's choice) and its `LICENSE` file; attribution with links and the changes made. Samples
   use consented voices only (donated CC0 voices), never a corpus speaker; their texts identified by corpus.
6. **Samples.** Generated by the STANDALONE loader from the export, with a `SAMPLES.json` (text, language, voice
   id, hash, settings).
7. **Dataset Reproducibility Contract and Pack.** Apply the two-layer contract in `docs/reproducibility.md` to the
   effective train/dev populations and link the dataset receipt to the run/release receipt. Verify rights,
   incremental identity/delta, two-build equality and the applicable clean-room or historical-exception procedure.
   Keep `G1-original`, `G1-recovered` and `G1-enhanced` separate; do not redistribute audio, text or prompts unless
   the specific permission and speaker-consent checks pass.
7b. **Staging and self-test.** From an export of the committed tree on the worker (`git archive HEAD | ssh WORKER
   tar -x -C DIR`, plus the worker's `config/local.env`): `bash tools/release/stage_release.sh TAG`. It fails if a
   promised file is missing, checks the manifest's hashes, runs the SHIPPED command line from the staging
   directory alone and requires a byte-identical sample, writes `SHA256SUMS` last, and says "not ready" while the
   `LICENSE` is missing.
7c. **A human listens** to the samples before any approval is asked (the owner at least). No listening, no upload.
8. **Independent review** of the candidate (decision and claims) and of the package (loader, reproducibility), by
   two reviewers (`docs/agent-workflow.md`); reconciliation in `reviews/<date>_release/`.
8b. **Dataset & Sources card section.** Before approval, the HF README/model card has a readable `Dataset & Sources`
   section. It distinguishes sources actually used from sources merely evaluated and records, where known, the
   dataset names, languages, direct public URLs, revisions, splits, licences, foundation, tokenizer, codec, G2P,
   frontend route, and links to the UPB tables and preprocessing/training code. It states the exact genealogy of
   G1, A0, A1 and future derivatives, and names every unrecovered revision or licence instead of guessing. It does
   not redistribute restricted audio, transcripts, prompts or tables. Detailed receipts remain linked from the card;
   the main README stays concise.
9. **Release integrity, then owner's approval.** Finalise the README/card, configurations, licence files, receipts,
   examples and every other release artefact first. Only the frozen complete bundle may then generate `RELEASE.json`
   and `SHA256SUMS` (checksums are generated last). Verify the complete bundle before upload: internal manifest
   hashes, checksum pass, clean-environment loader smoke, expected file list, no caches/secrets/private paths and
   the approved script hashes. Record the exact pre-upload directory and its digest. After the upload, verify the
   remote revision's complete file set and hashes against that frozen bundle. Create the immutable Hub tag only
   after this remote verification passes, then verify that the tag resolves to the checked revision and record it in
   `docs/RELEASE_REGISTRY.md`. The default branch and every earlier tag stay untouched; a correction receives a new
   revision/tag rather than mutating an existing one.
   For G1 `v0.2.0-preview.1` this step is already complete and must not be repeated on the immutable tag; the
   registry records Hub commit `846c73a40092692f89363f4965b639d8d3119a52` and 41/41 verified files. A future
   companion Reproducibility Pack uses a separate owner-approved tag/path (for example
   `v0.2.0-preview.1-repro.1`) and never mutates those 41 files. The commands below are a future-upload template;
   check each with `--help` in the installed hub client first. The write token is the owner's — on worker 2 in the
   owner's home, never in a repository or a command line:
   ```
   D=<staging directory>/v0.2.0-preview.1                      # exactly the approved directory
   ( cd "$D" && sha256sum -c --quiet SHA256SUMS ) && sha256sum "$D/SHA256SUMS"   # must equal the approved hash
   huggingface-cli upload gabrione/pocket-tts-upb "$D" v0.2.0-preview.1 --commit-message "Add v0.2.0-preview.1 (UPB G1 experimental preview)"
   huggingface-cli tag gabrione/pocket-tts-upb v0.2.0-preview.1
   python3 - <<'PY'                                             # the hub's file hashes against SHA256SUMS
   from huggingface_hub import HfApi
   info = HfApi().model_info("gabrione/pocket-tts-upb", revision="v0.2.0-preview.1", files_metadata=True)
   print({s.rfilename: (s.lfs.sha256 if s.lfs else s.blob_id) for s in info.siblings if s.rfilename.startswith("v0.2.0-preview.1/")})
   PY
   ```
   (large files report their SHA-256; small text files a git blob id — compare those by downloading them.) The
   default branch's existing files and the tag `v0.1.0` of the earlier release are not touched by these commands.
10. **After publication**: the anchor is never reduced; the generation's manifest (`RELEASE.json`) keeps lineage,
    revisions, data hashes, configurations, raw and EMA identities, capabilities, limitations, panels.

## What the NEXT release needs (G2 = `v0.3.x`), in order
1. Fork and export weights decided (raw / EMA / a calibrated stop threshold): `docs/SUPERVISED_TRACK.md` section
   14 item 2, after 14.1-14.2b.
2. Stopping measured and gated (section 14 item 3) and the promotion gates rewritten (item 4).
3. ONE consolidated run from the immutable G1 anchor on verified data with receipts (Kabyle, French, replay of the
   seven languages), plain objective, reviewed before it starts.
4. Steps 1-9 above on the result; retention of every G1 language against G1 on the matched panel.

## Two tracks, two workers (preference, not a rule; `AGENTS.md`)
Track S (supervised model evolution: acquisition, dose, curves, replay, stopping, consolidation) preferentially on
worker 1; Track C (composition, base / modifier disentanglement, encoder / backbone interaction) preferentially on
worker 2. A diagnostic or a readout goes where the files are. Track C never blocks a Track S release.
