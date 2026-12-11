# NDR-01: what the shuffled control actually controlled, and a corrected control (2026-12-11)

Status: the defect is CONFIRMED by measurement; the detailed audit is PREPARED, not run. Revised the same day after
the final external review (`NEON_FINAL_REVIEW.md`, section 2): the first version of section 4 attributed the
hybrid − shuffled difference to ONE factor and section 5 presented two map extensions as the corrected control; both
were too strong and are corrected below (the earlier wording is in the git history).
Nothing here is deployed. Tools: `experiments/r9/next/shuffle_audit.py`, `derive_shuffle_ckpt.py` (tests:
`tests/test_shuffle_audit.py`).

## 1. Mechanism (read in `upbn/encoder.py`)

The shuffled arm featurises `shuffle_map.get(key, key)`. The map is built once, by `build_for_corpus`, from the
PARENTS' training rows (`build_feature_derangement` over their segment keys). The acquisition trainer never extends
it. A segment key that first appears in the acquisition language is therefore not in the map and keeps its TRUE
feature vector. The key includes the length mark and the modifiers (only stress is stripped), so `zˤ`, `zˤː`, `lː`
are keys of their own.

## 2. Measured (CPU, read-only, checkpoint `FROM-PEER/R10-SHUF-XZ`, evaluation manifest of Kabyle)

- Map: 158 entries, no identity entry.
- 28 of the 67 Kabyle segment types are not in the map: 12.1 % of the tokens. They are: every emphatic (ðˤ 450, rˤ 155,
  zˤ 131, tˤ 99, sˤ 42 and their geminates), ħ 420, ʕ 368, β 482, ç 372, ʝ 305, and the geminates lː sː nː qː rː χː wː
  fː jː ʒː ħː ʕː hː.
- Covered and deranged, for example: z → ʁ, s → x, t → aːʰ, r → t͡s, q → ä˩, k → r̝̊, a → ã.

## 3. What survives in the shuffled arm (from 1 and 2; the items marked TONIGHT need the full map)

| information | state in the shuffled arm | basis |
|---|---|---|
| pharyngeal modifier bit | intact: every token that is truly emphatic has it; no covered segment can receive it, because the parents' corpus holds no pharyngeal symbol (exposure audit), so no image carries it | measured list + exposure audit |
| emphatic sub-system (sˤ tˤ ðˤ rˤ zˤ) | intact as a set: true cores, true modifier, true differences among themselves | all five are uncovered |
| plain twins of the emphatics (z s t r ð) | deranged | measured for z s t r; ð TONIGHT |
| minimal pairs emphatic / plain | broken: zˤ − z is no longer "one modifier bit" (z has the vector of ʁ) | measured |
| core vector of zˤ (alveolar, fricative, voiced, sibilant) | present on zˤ itself; ALSO given to whichever covered segment maps to z, i.e. trained in the shuffled world as another segment's sound | which segment: TONIGHT (`core_donors`) |
| length | geminates listed above keep the true vector including `mod_long`; whether other geminates are covered: TONIGHT | measured list |
| uvular stop q and its twin k | both deranged (a fully deranged contrast) | measured |
| ħ, ʕ and their probe twins h, χ, ʁ | ħ ʕ true; h χ ʁ deranged or not: TONIGHT | measured list |
| interaction term | reads the same effective vector: everything above applies to it | code |

Two further facts about the shuffled arm, by construction of the derangement (no measurement needed):
- Its PARENT was pretrained on 7 languages with every segment's vector deranged, so no modifier related a segment to
  its plain base there (a long vowel's vector is some other segment's): the modifier lane, its gate and the
  interaction term never learned consistent modifier mechanics before acquisition. The hybrid parent did.
- The four emphatics trained in acquisition (sˤ tˤ ðˤ rˤ) sit on cores (s t ð r) whose vectors the parent learned as
  OTHER segments' sounds, and their plain twins are elsewhere in feature space: the shuffled arm had no minimal pair
  from which to learn "pharyngealisation" as a difference.

Tonight's audit (`shuffle_audit.py audit`, seconds on CPU) writes the full per-feature table (retained / spurious
share per feature, by lane), the status of every probe pair and the core donors of each held-out segment, for the
map of the one shuffled parent (`W2-SHUF`; every shuffled arm, seeds 2 and 3 included, starts from it, so they share
one map: the runner checks the parent's map against an arm's) and both manifests (training and evaluation).

## 4. Impact on existing conclusions

No measured number is withdrawn. Three statements are reworded, and ONE interpretation that this note itself
proposed in its first version is withdrawn (row 3).

| conclusion on record | verdict | reading after NDR-01 |
|---|---|---|
| Parents: hybrid versus shuffled on the 7 parent languages (preservation, content) | UNAFFECTED | the map covers the parents' training vocabulary by construction; evaluation rows with a segment never seen in training keep a true vector (share: TONIGHT, expected negligible) |
| "The shuffled arm also acquires the Kabyle contrasts" (seen arms) | REWORDED | for q \| k the contrast was fully deranged: the statement holds as written. For zˤ sˤ tˤ ðˤ ħ ʕ the new member had its true vector next to a deranged twin: the shuffled arm acquired them from true, mutually consistent vectors; it is not evidence that feature content is irrelevant for those contrasts |
| Held-out zˤ: hybrid 0.73 versus shuffled 0.22, difference +0.51 [0.42, 0.59] | THE DIFFERENCE STANDS; NO SINGLE-FACTOR READING | the two arms differ in several things at once: (a) the hybrid parent was pretrained with true, compositional vectors, the shuffled parent with deranged ones; (b) the hybrid arm had a trained plain z behind zˤ's core, the shuffled arm had that core trained as another segment's sound; (c) the hybrid arm had emphatic / plain minimal pairs in training, the shuffled arm had none. The contrast is "a compositionally pretrained encoder with true bases and minimal pairs" against "an alien base with a pharyngeal bit trained without minimal pairs in a non-compositional parent". It is NOT a structure-versus-no-structure control, and it does NOT isolate the base consonant with the modifier lane held equal (first version of this note: withdrawn) |
| What the shuffled 0.22 measures | NOT A RATE OF zˤ | the probe aligns the recogniser's z at the expected position and asks "pharyngealised?". In the shuffled arm the sound produced there may be another consonant with emphasis, a collapse onto a trained emphatic, emphasis spread from the sentence (0.22 falls to 0.13 in sentences without other emphatics) or an alignment on a backed vowel. Without the core donors and the identity reading it is "judged marked at that position", nothing more |
| Same contrast in sentences without other emphatics (0.66 versus 0.13) | STANDS, same limits | — |
| Shuffled false alarm on z | REWORDED | plain z is a deranged token in that arm: its false alarm is not the false alarm of a "z" the model learned from z's features |
| Atomic, flat and analogical-atomic comparisons | UNAFFECTED | no map involved |
| Seeds 2 and 3 of the shuffled arms (running today) | REPLICATE ACQUISITION NOISE ONLY | one parent, one map, one core donor for z: three seeds are three acquisitions on the same derangement, not three independent controls. Report them as "the partially deranged control (NDR-01)" |
| sˤ holdout in the shuffled arm (running today) | SAME CAVEATS | sˤ is uncovered too (true vector), plain s is deranged; 42 evaluation tokens of sˤ in the manifest, probe validated medially only |

What is NOT yet supported, and needs the corrected control: "the hybrid advantage requires phonetically true
structure" (versus any systematic structure), and "with no systematic relation between zˤ and trained segments the
held-out segment is at the floor".

## 5. Map extensions (prepared as DIAGNOSTICS; not the decisive control)

Revised after the final review. The two extensions below can be built cheaply, but neither separates "systematic
structure" from "phonetic truth", because both start from the shuffled PARENT, which never learned modifier mechanics
(section 3): a low CONSISTENT result would not show that phonetic truth is needed. The decisive control is a NEW
parent pretrained from the start with a structure-preserving derangement (cores deranged, every modifier relation
kept), then the same seen / held-out acquisition arms: one more parent training (cost: that of `W2-SHUF`, to be read
from its record) plus about 1.5 GPU-hours of arms and readouts. That is a decision for the owner; nothing is queued.
Until it exists, the claim to hold back is "the hybrid advantage needs phonetically true features".

Both extend the map by ADDED keys only (`derive_shuffle_ckpt.py` proves every tensor and every old entry equal), so
the shuffled parent's behaviour on its own languages is unchanged and the acquisition arms are trained by the
unmodified trainer from a derived parent.

| control | map of an uncovered segment | question | prediction if the hybrid result is composition |
|---|---|---|---|
| CONSISTENT | image(core + modifiers) = image(core) + modifiers (zˤ → ʁˤ, sˤ → xˤ, …); uncovered cores deranged among themselves | does composition need phonetic truth, or only a systematic relation between a segment and its plain base? | held-out zˤ realised about as in the hybrid arm, in a deranged space |
| SCRAMBLED | uncovered segments deranged among themselves as wholes | the control originally intended: no systematic relation at all | held-out zˤ at the plain / parent level |

What the outcomes would license (final review): CONSISTENT high with SCRAMBLED low: the architecture composes over an
arbitrary consistent relation even without compositional pretraining (strong, provided the SCRAMBLED image of zˤ is
checked: the extension report lists, per segment, the modifiers its image lost; an image without the pharyngeal bit
makes a floor result true by construction). CONSISTENT low: NOT interpretable (parent pretraining and out-of-class
images such as an emphatic stop mapped to a modified vowel explain it as well). SCRAMBLED high: a leak in the map or an
artefact of prompt, context or probe. The extension tool refuses a map with collisions unless told otherwise (the
measured map sends t to a long vowel, so the geminate tː would get its own singleton's vector).

Cost per control: derived parent (CPU) + seen and held-out arm (2 × 0.28 h) + standard readouts (2 × 0.25 h) + panel
readouts (parent, seen, held-out: 3 × 0.15 h) ≈ 1.5 GPU-hours; both ≈ 3 GPU-hours. Collisions (two segments with
one effective vector) are reported by the extension tool and must be read before a map is used.

## 6. Order for tonight (CPU first)

1. `derive_shuffle_ckpt.py export` on both shuffled parents and on one acquisition arm (maps must be equal).
2. `shuffle_audit.py audit` with the training and evaluation inventories and all probe pairs → fills the TONIGHT cells.
3. `shuffle_audit.py extend` in both modes; read the collision report.
4. Report and FINDINGS updated with the full table; the corrected arms are proposed to the owner with the table.
