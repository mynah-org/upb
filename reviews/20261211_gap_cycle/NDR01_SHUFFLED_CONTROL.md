# NDR-01: what the shuffled control actually controlled, and a corrected control (2026-12-11)

Status: the defect is CONFIRMED by measurement; the detailed audit and the corrected control are PREPARED, not run.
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

Tonight's audit (`shuffle_audit.py audit`, seconds on CPU) writes the full per-feature table (retained / spurious
share per feature, by lane), the status of every probe pair and the core donors of each held-out segment, for both
shuffled parents' maps and both manifests (training and evaluation).

## 4. Impact on existing conclusions

Nothing is withdrawn; three statements are reworded. Historical numbers stand as measured.

| conclusion on record | verdict | reading after NDR-01 |
|---|---|---|
| Parents: hybrid versus shuffled on the 7 parent languages (preservation, content) | UNAFFECTED | the map covers the parents' training vocabulary by construction; evaluation rows with a segment never seen in training keep a true vector (share: TONIGHT, expected negligible) |
| "The shuffled arm also acquires the Kabyle contrasts" (seen arms) | REWORDED | for q \| k the contrast was fully deranged: the statement holds as written. For zˤ sˤ tˤ ðˤ ħ ʕ the new member had its true vector next to a deranged twin: the shuffled arm acquired them from true, mutually consistent vectors; it is not evidence that feature content is irrelevant for those contrasts |
| Held-out zˤ: hybrid 0.73 versus shuffled 0.22, difference +0.51 [0.42, 0.59] | STANDS, REINTERPRETED | the shuffled held-out arm had the pharyngeal modifier trained on four true emphatics and the true vector of zˤ at test, but NO trained plain z behind that core (the core vector was trained as another sound). So the contrast isolates the availability of the trained BASE consonant, with the modifier lane held equal. It is not a "structure versus no structure" control. As evidence for composition it is more specific than believed, not weaker: a modifier that was trained did not by itself yield the marked segment |
| Same contrast in sentences without other emphatics (0.66 versus 0.13) | STANDS, same reinterpretation | — |
| Shuffled false alarm on z | REWORDED | plain z is a deranged token in that arm: its false alarm is not the false alarm of a "z" the model learned from z's features |
| Atomic, flat and analogical-atomic comparisons | UNAFFECTED | no map involved |
| Seeds 2 and 3 of the shuffled arms (running today) | VALID AS REPLICATIONS of the same, now correctly described, control | same map by construction (same parent) |

What is NOT yet supported, and needs the corrected control: "the hybrid advantage requires phonetically true
structure" (versus any systematic structure), and "with no systematic relation between zˤ and trained segments the
held-out segment is at the floor".

## 5. Corrected controls (prepared; each needs the owner's GO, GPU time and a ledger stage)

Both extend the map by ADDED keys only (`derive_shuffle_ckpt.py` proves every tensor and every old entry equal), so
the shuffled parent's behaviour on its own languages is unchanged and the acquisition arms are trained by the
unmodified trainer from a derived parent.

| control | map of an uncovered segment | question | prediction if the hybrid result is composition |
|---|---|---|---|
| CONSISTENT | image(core + modifiers) = image(core) + modifiers (zˤ → ʁˤ, sˤ → xˤ, …); uncovered cores deranged among themselves | does composition need phonetic truth, or only a systematic relation between a segment and its plain base? | held-out zˤ realised about as in the hybrid arm, in a deranged space |
| SCRAMBLED | uncovered segments deranged among themselves as wholes | the control originally intended: no systematic relation at all | held-out zˤ at the plain / parent level |

A CONSISTENT result near the hybrid's and a SCRAMBLED result at the floor would show that the encoder composes over
structure; CONSISTENT at the floor would say the advantage depends on phonetically true vectors (for example through
the parent's prior), which is a different and weaker claim.

Cost per control: derived parent (CPU) + seen and held-out arm (2 × 0.28 h) + standard readouts (2 × 0.25 h) + panel
readouts (parent, seen, held-out: 3 × 0.15 h) ≈ 1.5 GPU-hours; both ≈ 3 GPU-hours. Collisions (two segments with
one effective vector) are reported by the extension tool and must be read before a map is used.

## 6. Order for tonight (CPU first)

1. `derive_shuffle_ckpt.py export` on both shuffled parents and on one acquisition arm (maps must be equal).
2. `shuffle_audit.py audit` with the training and evaluation inventories and all probe pairs → fills the TONIGHT cells.
3. `shuffle_audit.py extend` in both modes; read the collision report.
4. Report and FINDINGS updated with the full table; the corrected arms are proposed to the owner with the table.
