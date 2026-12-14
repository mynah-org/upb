# Neon High review — G1 release and prosody line

Date: 2026-12-14

## Scope and invocation

Neon High was invoked through the local `agy` CLI with model `gemini-4-neon-high` and high effort for an
independent, read-only review of the UPB onboarding state and the G1 release/prosody decision. The request asked
for release blockers, alternative explanations for the faster/under-paused speech, cheap discriminating tests and
a recommendation for the next training direction. No login, file edit, training or upload was requested or
performed.

The first headless attempt exceeded its short output window; a second, shorter read-only invocation completed.
The successful invocation read the supplied workspace context and returned a usable assessment. It did not edit
the repository. The command used `--dangerously-skip-permissions` only inside the isolated headless `agy` call so
the reviewer could inspect files; it was not used to grant UPB or SSH permissions.

## Independent assessment

Neon treated the following as measured or directly supported by the current record: G1 is the W2-HYBRID step-8000
EMA export; the training manifest has 11,412 rows / about 22.3 hours / seven languages; no training row contains
IPA punctuation; stopping has a cap/weakness signal; and the owner's listening is informal rather than a formal
score. It recommended that the main demo contain complete text/IPA where available, exclude punctuation-split,
use native prompts only when rights and consent are established, and expose richer per-example metadata.

Neon proposed five competing mechanisms for the prosody symptom rather than treating it as one proven cause:

1. H1 — boundary information is absent or discarded by the representation/preprocessing;
2. H2 — self-prompt continuation or prompt-rate conditioning biases generated speech toward a faster rate;
3. H3 — silence trimming or target construction removes pauses and tail structure;
4. H4 — guidance or EMA behaviour compresses duration variance;
5. H5 — text-to-EOS coupling is weak, producing a separate stopping/completeness failure.

Its suggested low-cost discriminators were a prompt-rate/native-versus-donor comparison, guidance/raw-versus-EMA
comparison, length-stratified completion with human labels, and an audit of internal silence and preprocessing.
For a future Track S training candidate it recommended a plain matched baseline with preserved punctuation/boundary
information, no unintended trimming, complete multi-clause targets and cross-utterance prompts before adding a new
loss, module or adapter. It did not recommend training without a new owner GO.

## Disposition

The review is used as an independent hypothesis source, not as evidence that any H1-H5 mechanism is confirmed.
The release pack records the observed symptom and keeps ASR/IPA/WER/CER/phonetic error out of the main claim when
the corresponding cell is not validated. Prosody and duration remain separate from the segmental compositionality
track; M2b/stopping connections are hypotheses to test, not release claims.
