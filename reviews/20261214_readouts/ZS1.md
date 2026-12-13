# ZS1 — unseen-language probe

## Audit, panel, and blocker

There is no completed ZS1 readout marker and no generated audio table. The
execution audit for prefix `SA-zs1-` finds three FAILED, not VERIFIED, entries:
`ZS1H-EMA`, `ZS1H2-EMA`, and `ZS1F-EMA`. Each failed before generation with a
contract violation: the evaluator’s `upbn/encoder.py` source hash differs from
the training-time source. Each `results.json` has zero records, so neither
generated audio nor the paired real-speech scoring exists.

The prepared panel is `panel.jsonl`: 464 development rows from 23 languages
(am, cs, de, en, es, et, fr, ha, hi, it, ko, lg, nl, pl, pt, ru, rw, sn, sw,
tr, xh, yo, zu), with 7 trained-language controls and 16 unseen languages. It contains 28,068
class-S segment tokens, 1,201 class-C tokens, and 313 class-F tokens, covering
127 S types, 22 C types, and 22 F types. The inventory records 151 training
segment types. No ZS1 item was actually used by a successful evaluator.

## Encoder behavior before any table

The source code makes the flat and hybrid parents open-vocabulary feature
encoders, not symbol-row lookups. `UPBEncoder.featurize_texts` sends a flat
symbol through `v2.segment_feature_vector` and a hybrid symbol through
`v3.segment_feature_vector`; a parseable unseen combination therefore becomes
its feature vector. The flat parent passes that vector through `feat_mlp`. The
hybrid parent splits the vector into additive core and modifier lanes, adds the
gated modifier and interaction residual, then applies the shared context and
output blocks. A truly unparseable character sets the `unknown_symbol` feature;
it is not silently mapped to a trained phone. An unknown language is mapped to
the null language only when the caller requests `unknown_language="null"`, as
ZS1 does. The atomic control’s base/`<unk>` fallback is not the behavior of
either ZS1 parent.

Thus C-core and C-mod symbols should be represented by computed feature
vectors before the backbone sees them; the experiment was intended to test
whether the backbone uses those vectors compositionally. This code reading is
not an acoustic result.

## Registered rule and scientific effect

The literal outcome is **INCONCLUSIVE**: the execution prerequisite failed,
not a language or phone gate. Exact type / nearest trained neighbour / other
substitution / deletion rates cannot be computed, and no T cross-language gap,
sequence-novelty result, or C-core hybrid-versus-flat comparison is accepted.
The real-speech floor and the signal-measure validity gates are consequently
also unreported. The ZS1 predictions (including high-support vowels versus
nearest-neighbour snapping) remain untouched hypotheses. The failed
deployment is an implementation/provenance issue, not evidence against either
encoder or against the UPB objective.

## Next three discriminating experiments

1. Repair the evaluator deployment so the exact training-time encoder source
   is used, then re-run the three generation-only entries through the queue;
   this is a prerequisite, not a new scientific arm.
2. Score generated and real audio on the same rows with the amended four-way
   outcomes, type readability gates, real-speech floor, and recogniser-
   independent signal checks before reading T or C-core.
3. In parallel after valid ZS1, run the pre-registered existing-checkpoint
   feature intervention / plain-z injection; it separates a backbone response
   from a context-conditioned nearest-neighbour explanation without training.

I9/I9-bal remains the best first training proposal provisionally, because no
valid ZS1 evidence has displaced the plan’s stage-0/1 ordering. It is not
    admitted or queued from this readout-only session.
