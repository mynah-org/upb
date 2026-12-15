# Cumulative forward proposal — EOS, MIT and core UPB

Date: 2026-12-15. This is a proposal, not a queue authorization. No training,
generation or upload was started from this memo.

The work is deliberately split into three independent milestones. Release
readiness does not wait for causal boundary control; the MIT route does not
wait for EOS/prosody research; and the core UPB research does not wait for
either release or frontend completion.

Independent review: `agy` 1.5.31, model `gemini-4-neon-high`, effort `high`,
read-only. Neon read the source, tests and receipts, ran 64 pure tests, and
returned a forward proposal rather than another generic HOLD. No files were
modified by the reviewer.

## Evidence boundary

Measured facts remain:

- A1 EMA has 10/127 caps at seed 29 and 8/127 at seed 47; all cap rows reach
  240 frames and their EOS logits remain below the fixed `-1.0` threshold.
- Prompt trimming changes trailing estimates, but the prior intervention was
  mostly a leading-silence intervention and the swap was speaker-confounded.
  It does not identify prompt, target-tail or stop-head causality.
- The historical G1 pool joins exactly to `data_N`; G1-original is immutable.
- The MIT route has 3,464 candidate-clean, 9 tie-only, 612 unsafe and 2
  Yoruba alignment-failure rows among `sw/xh/yo`. The four other languages
  retain explicit historical routes.
- G1 currently has no valid zero-shot consonant-composition cell under the
  registered probe contract. Existing ZS1/C1 material remains useful for
  calibrated probes, not as a promoted composition result.

The following are hypotheses or conditional decisions, not established facts.

## Track E — separate prompt, target-tail and stop-head causes

### Phase E0–E3: no backbone training (`<= 1.3 GPU-h`)

Run the following as one dependency chain, with CPU work through the worker
wrapper and generation/readout on a DGX:

1. **E0 calibration:** validate VAD and word alignment on the 12 unique cap
   utterances, their seed-11 twins, the three listened rows and five clean
   controls. Synthetic appended tails must not be classified as speech; speech
   end MAE must be at most 150 ms, pause precision/recall at least 0.85, and
   non-capped alignment coverage at least 95%. A failed calibration blocks
   automated pause claims but does not block EOS-logit and ASR-end diagnostics.
2. **E1 teacher-forced tomography:** compare G1/A0 on full human targets,
   calibrated speech-end plus 250 ms, seed-11 outputs and capped outputs.
   Record EOS logits and the attention cursor. EOS firing only at file end
   indicates target-tail supervision; a final-phone cursor with a low stop
   logit indicates stop-head/free-running mismatch; a stalled cursor indicates
   alignment failure rather than an EOS threshold problem.
3. **E2 within-speaker prompt factorial:** on cap rows and clean controls,
   compare original, calibrated leading trim, level normalization, both, and
   failure-induction controls (15 dB attenuation and two seconds of leading
   silence). Use the same speaker, text, checkpoint and seeds 11/29/47.
   A >=70% reduction of caps and calibrated >1.5 s tails, together with the
   expected failure-induction response and no ASR truncation increase, selects
   deterministic prompt hygiene and skips EOS retraining.
4. **E3 stop-head refit probe:** fit the existing small EOS head only on
   speaker-disjoint free-running states, then confirm on an untouched split.
   A held-out frame AUC >=0.95 and >=70% reduction of caps/tails with <=1 pp
   final-word truncation selects a serving-only head. It must not be used as a
   training parent or as evidence that the backbone learned better stopping.

Do not reuse the raw `UPB_TRIM_SILENCE` recipe: its existing dry-run clips
speech in 97/540 cases. Any target-tail intervention must use calibrated
speech-end plus a fixed margin, preserve audio provenance, and pass a
two-build receipt.

### Conditional E training (`<= 4.8 GPU-h`)

Only if E0–E3 show persistent silent tails on clean prompts and neither prompt
hygiene nor the refit head resolves them, run a matched pair with no boundary
sidecar and no MIT relabel:

- `C0`: fresh matched baseline from the same foundation, pool, seed, optimizer
  and step count.
- `P1-tail`: identical except for verified post-final-phone target-tail
  handling. If E0 instead shows clean targets and E3 fails, use the separately
  registered EOS-supervision arm; never bundle both changes.

Promotion requires paired reductions in cap and calibrated long-tail rates,
ASR final-word truncation non-inferiority, per-language WER/CER and speaker
retention, alignment coverage, and blinded listening. Otherwise retain G1/A0
as diagnostic anchors and investigate alignment/progress states.

## Track M — repair the MIT route, without touching G1-original

This is a deterministic CPU repair, not another aggregate audit.

1. Pin the clean-room Yoruba v2 pack (`yo.csv` SHA
   `54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf`) and
   its provenance. The prior worker derivation used the older 83-rule table
   (`a8e70c378468391225cc4940399b527bfe68f195f9ed24c634331b872ff6f6e7`),
   which lacks several loan-letter and `ę` mappings. Removing the v2 pre-rule
   that silently strips punctuation is mandatory; punctuation must remain an
   explicit audited event.
2. Add a reviewed piecewise hyphen rule: process non-empty hyphen-separated
   pieces independently and concatenate only when word count, source-word
   mapping and IPA sequence are all proven unchanged. Do not delete hyphens
   before longest-match lookup, because that can create spurious digraphs.
3. Reclassify only lossless Unicode/orthography cases: canonical NFD/NFC
   normalization, verified non-ASCII whitespace, standalone punctuation and
   allowlisted outer punctuation, each with raw/normalized hashes and a
   deterministic row receipt. No combining mark may be dropped, no unknown
   symbol may pass through, and no word-internal punctuation or apostrophe may
   be removed without a language-specific rule.
4. Keep tone/diacritic loss, unknown symbols, word-internal punctuation and
   ambiguous word counts quarantined. The two Yoruba alignment rows remain
   quarantined unless an immutable upstream aligned manifest proves the
   30-word mapping and resolves the dropped combining mark; no reconstruction
   from the overwritten `train_ipa.jsonl` field is acceptable.
5. Rebuild twice in fresh directories and produce separate hashes and rights
   records for `sw`, `xh` and `yo`. `sw`/`xh` table lineage still needs the
   same clean-room provenance standard already present for Yoruba v2.

Before considering any MIT training, run an **inference-only compatibility
milestone** on the existing G1 and A0 checkpoints. Feed the repaired MIT IPA
sidecar (and the unchanged historical sidecar as control) through the current
encoder/serving path on a stratified common panel. Require zero undeclared
fallbacks, no unknown-symbol errors, stable word/segment accounting, successful
loading of every admitted row and a receipt linking each generated waveform to
its frontend route. Compare IPA equivalence, canonical Unicode normalization,
and genuine phonetic differences separately. This can produce useful evidence
without changing a checkpoint; it is not a relabelled-training result.

The expected unresolved fraction after the v2/piecewise repair is a hypothesis
of roughly 2.9–4.2%, not a result. If it remains above 5%, do not train a
partial-MIT model. Use `H-full` versus `H-matched` to measure data-drop cost,
or keep the route diagnostic until the remaining rules are repaired.

Only after CPU repair, lineage, licensing and a small real-audio adjudication
pass can a matched GPU comparison run:

- `H-matched`: historical routes on the exact common row set;
- `H-sw-nostress`: historical control isolating Swahili stress handling;
- `M-matched`: v2 MIT routes for `sw/xh/yo`, historical routes for the other
  four languages.

The gate is calibrated contrast recall plus twin false alarm, four-language
retention, EOS non-inferiority and zero silent fallback. The result is never
called “all-MIT”. Conditional cost: `<=4.4 GPU-h` if a verified H0/A0 can be
reused, otherwise `<=6.4 GPU-h`.

## Track U — return to the UPB objective

Run these generation-only probes in parallel with the CPU MIT work (`<=1.7
GPU-h`):

- **U0:** calibrate codec and frozen SSL/ABX probes on real, codec-round-tripped
  and existing ZS1 audio; admit only contrasts with a validated cell and twin
  false-alarm control. A codec ceiling is a result about the instrument, not a
  backbone failure.
- **U1a:** test cross-host graded voicing/place interventions on G1 and W2-FLAT
  with strength zero, signed and orthogonal controls. Measure target recall,
  twin false alarm and base-segment preservation.
- **U1b:** close the existing plain-`z` negative-control timing drift before
  any geodesic interpretation; only then run the registered pre-context
  geodesic controls.
- **U1c:** run the existing `lang=null` versus nearest-trained-language
  cross-speaker G-lang baseline on a family-disjoint held-out panel. Do not
  optimize the representative-language set on the test panel.

Select at most one conditional training branch (`<=4.4 GPU-h`):

- strong geodesic entanglement → `I9-bal` versus `I9`;
- fast-core template snapping with a valid codec cell → masked/interior-phone
  holdout with balanced hosts;
- prompt/language hijacking → `XPrompt` versus the no-language-conditioning
  control.

Every branch uses ordinary UPB training, balanced replay where applicable and
matched controls. Track U is not blocked by MIT and does not require zero-shot
success to promote a supervised acquisition result.

## Milestone RELEASE — A0/A1 preview candidate, independent of boundary control

The release question is narrower than the causal A1 question: can a clearly
labelled research preview provide useful audio, intelligibility, voice cloning
and reproducibility relative to G1 without claiming semantic boundary control?
The failed directed boundary relocation is therefore not a release blocker by
itself.

Current matched EMA readout on 127 rows (`cfg=2`, temperature `0.3`, seed 11)
is mixed rather than a proven improvement: G1 has cap rate `2.36%` and long
rate `8.66%`; A0 has `0.79%` and `11.02%`; A1 has `0%` and `11.81%`.
Human listening is positive but exploratory (`n=3`, unblinded); voice cloning
is strong; ASR/forced-alignment completeness is still unavailable. Thus A0/A1
can be staged as preview candidates, but neither is yet justified as a silent
replacement for G1.

Prepare a dual-variant, owner-review-only HF staging bundle:

- A0 is the conservative default candidate because it has no typed-boundary
  serving contract and is the simpler matched recipe.
- A1 is included as an explicitly labelled research variant, with no claim of
  boundary control and with its typed sidecar contract documented.
- The model card must show the exact G1/A0/A1 matched metrics, the human
  listening limitation, EOS long-tail limitation, checkpoint hashes, trainer
  and frontend lineage, licence matrix, Reproducibility Pack pointer and the
  comparative offline listening ZIP.
- The staging tree must pass clean-load/inference parity, checksum, relative
  path, license and clean-environment checks. It must not be uploaded until
  the owner approves the exact staged files.

The release decision is independent: if the owner accepts a research preview
with the documented long-tail limitation, publish A0/A1 as variants without
promoting the A1 boundary hypothesis. If a stricter no-regression gate is
required, retain G1 as the public default and keep the bundle staged.

## One cumulative block and decision tree

Phase 1 is the unconditional diagnostic block: E0–E3, M0/M1, and U0–U1,
`<=3.5 GPU-h` total, using both DGX with one GPU job per machine and verified
worker script hashes. Phase 2 contains the three conditional training arms,
with a conservative combined ceiling of `<=15.6 GPU-h`; at most one branch
per track is admitted and only after its own gate. Add `0.3 GPU-h` operational
reserve: total proposal ceiling `<=19.1 GPU-h`.

With the live guard value `115.612 GPU-h`, the worst-case proposal remains
below the 140 GPU-h soft cap and well below the 180 GPU-h hard cap. This is a
requestable cumulative block, not an authorization to queue it now.

```text
E0 calibration ─fail─> no automated pause claims; keep EOS-logit/ASR diagnostics
          │pass
          ├─ E2 prompt factorial or E3 refit succeeds ─> serving/prompt fix; skip EOS training
          ├─ persistent clean tails + E1 supports target/stop cause ─> choose exactly one P1 arm
          └─ attention stall/babble ─> no EOS-head training; diagnose alignment/progress

M0 repair ─> unresolved >5%, lineage open or acoustic regression ─> diagnostic only
          └─ unresolved <=5% + rights/adjudication pass ─> H-matched/H-sw-nostress/M-matched

U0/U1 ─> invalid codec/probe cell ─> label CODEC_CEILING and do not train that contrast
       ├─ entanglement ─> I9-bal/I9
       ├─ fast-core snapping ─> masked-phone branch
       └─ prompt/language hijack ─> XPrompt branch
```

The next checkpoint is justified only by a paired, reproducible improvement
with no material phonetic, completion or cross-language regression. Otherwise
the result remains useful but diagnostic, and G1-original remains immutable
and release-eligible.
