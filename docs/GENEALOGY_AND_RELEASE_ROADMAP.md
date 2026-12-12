# UPB model genealogy and release roadmap (2026-12-12)

Owner's direction of 2026-12-12: periodic scientific consolidation and release management instead of an ever-growing
set of experimental checkpoints. This file records the strategy, the state established from evidence, and what is
proposed. Statements are marked VERIFIED (checked on the machines or on the hub today), MEASURED (a recorded
readout), or PROPOSED. Nothing here authorises a training campaign, a deletion or an upload.

## 1. Artifact classes (binding for retention)

| class | what it is | kept as | lifetime |
|---|---|---|---|
| **STABLE_RELEASE** | a validated inference-ready model | inference weights + configuration + evidence; published revision recorded with file hashes | permanent; once published and verified against the hub, ONE local copy at most |
| **RESEARCH_ANCHOR** | a full resumable checkpoint chosen as the foundation of future research | full checkpoint (raw + EMA + optimizer), source revision, data manifests, genealogy | until superseded by a new anchor AND no pending experiment starts from it; then at most its inference weights |
| **EXPERIMENTAL** | acquisition arms, ablations, pilots, hypothesis tests | during the campaign: final checkpoint; after the campaign's consolidation: a compact evaluation snapshot (raw + EMA, no optimizer) only if a scientifically important comparison needs it, otherwise results and evidence only | expires at the consolidation that follows its campaign, unless retained by name with a written reason |

Evidence (results, logs, configurations, manifests, hashes, verdicts, listening packs) is never an artifact class to
prune: it is kept for every class. Protected provenance archives are outside this policy.

## 2. Genealogy

```
OSS English Pocket TTS (kyutai/pocket-tts, revision db04f0e, english_2026-09_24l)        FOUNDATION (public)
 ├─ LEGACY generations (multilingual fine-tunes with per-language text tables; November 2026)
 │    EU14  (recipe_eu  s1 … s9@15000)        published: pocket-tts-phonemes-multilang @ 7066fc3
 │    AFR7  (recipe_africa a1 … a6@11000)     published: pocket-tts-phonemes-africa   @ 8169de4
 │    Mixed21 / Mixed23 (v3_060)   Mixed23 N@14250 inference weights published: pocket-tts-phonemes-multilang,
 │                                 branch v3-wip @ 56a57cf and tag v3-mixed23-n-14250 @ ebb705d;
 │                                 the R2@13000 / B2@10000 references and all training checkpoints are not published
 │    pilots of 20 November, language-embedding experiments, Xhosa/Shona pilot, G2P micro-training
 │    pre-R9 UPB on Mixed23 (30 November - 6 December: deltas, adapters)   inside the protected archive
 └─ CURRENT UPB (UPB-native; from 9 December) — starts again from the English foundation
      parents, 8,000 steps, seven languages (cs en hi it sw xh yo):
        W2-HYBRID (hybrid parent 1), W2-HYBRID-P2 (hybrid parent 2), W2-FLAT, W2-ATOMIC, W2T-FLAT,
        relational parents REL1 / REL2 (gap cycle)
      acquisition arms, 1,000 steps from a parent's EMA, Kabyle donor rows + replay:
        seen arms (A4K …), held-out arms (XZ, XJ, XZS, XQ), seeds 2-3, controls, interventions
```

VERIFIED today:
- **Current parents do not depend on Mixed23.** `W2-HYBRID/train/config.json` loads `upb_native/english24l`, whose
  `model.safetensors` is a link to the hub cache file of `kyutai/pocket-tts` revision `db04f0e…`
  (`languages/english_2026-09_24l`). No current trainer, parent or arm reads a legacy checkpoint.
  Consequence for storage: that hub cache directory is an ACTIVE dependency and is excluded from cache cleanups.
- **Published legacy weights are recoverable from the hub**: the hub's `model.safetensors` of
  `pocket-tts-phonemes-multilang` (revision `7066fc3`, sha256 `1049b3ed…2061`) equals the local
  `phon/frozen/eu14-s9-15000/model.safetensors`; `pocket-tts-phonemes-africa` (revision `8169de4`, sha256
  `d938c4d1…c9bd`) equals `phon/frozen/africa-a6-11000/model.safetensors`. Both revisions are served.
- **Mixed23 (correction, 2026-12-12: an earlier version of this file said "nothing published")**: the exported
  inference weights of Mixed23 N@14250 ARE published in `pocket-tts-phonemes-multilang` — branch `v3-wip` (commit
  `56a57cf`) and tag `v3-mixed23-n-14250` (commit `ebb705d`, also branch `v3`); `model.safetensors` sha256
  `08d0698a…0d7e` in both, equal to the local `phon/hf_upload_v3_wip_20261129/model.safetensors`. NOT published: the
  raw / EMA training checkpoints, the R2@13000 and B2@10000 references and the other Mixed runs. The only consumers
  of the Mixed line are the pre-R9 experiments of the protected archive (finished) and the historical tables.

## 3. Current foundation candidates

"Universal10": **no artifact, configuration or record of that name exists** in the repository or on the machines.
It is treated below as the NAME OF THE GOAL (a consolidated ten-language foundation), not as an existing candidate.
What exists:

| candidate | what it is | validated (MEASURED) | weaknesses / unresolved |
|---|---|---|---|
| **W2-HYBRID** (hybrid parent 1) + acquisition recipe revision 3 | 7-language parent; factorised encoder (core + gated modifier lane + interaction) | seen contrasts acquired in 1,000 steps (q 0.78 against 0.09 for the parent); **held-out zˤ composed: 0.69 / 0.72 / 0.81 on three acquisition seeds, hybrid − flat +0.49 … +0.69**; held-out sˤ 0.33 / 0.53 / 0.60 (replicated by the pre-written rule); pharyngeal feature necessary and sufficient for the mark (causal table); twin false alarms 0-2 of 24 | marking, not identity: above the trained modifier strength the base consonant degrades (decoded z 0.75 → 0.20); joint holdout XJ marks but its base is not z (3 of 150); **held-out q is NOT composed (0.05, parent 0.09)**: no composition in the core lane; stopping regressed on the parents' languages and no head refit passes the controls; access from other voices INCONCLUSIVE; phone preservation underpowered |
| **W2-HYBRID-P2** (hybrid parent 2) | independent second parent, same recipe | held-out zˤ 0.78 [0.72, 0.84], gain over its own parent +0.55; decoded base z 0.76 | one acquisition seed; same open points as parent 1 |
| **W2-FLAT** | features → MLP, no factorisation | seen contrasts acquired | held-out zˤ 0.06 / 0.23 / 0.12 across seeds; one flat parent only |
| REL1 / REL2 (relational parents) | cores deranged, modifier relations kept | REL2 held-out +0.37 over its parent; REL1 +0.08 | the two maps disagree: parent-level verdict INCONCLUSIVE by the pre-written rule |
| W2-ATOMIC | embedding row per segment | baseline | cannot represent an unseen segment by construction |

Improvements that coexist in ONE checkpoint: none beyond a single acquisition. Every result above lives in a
separate 1,000-step arm from a parent: seen-q, seen-emphatics, held-out arms and seeds are different files. No
checkpoint holds "q + emphatics + restored stopping" together, and no checkpoint was tested for retaining an earlier
acquisition after a later one.

## 4. Next research anchor (PROPOSED)

**W2-HYBRID (hybrid parent 1), final checkpoint, as the RESEARCH_ANCHOR; W2-HYBRID-P2 as the one alternative anchor;
W2-FLAT as the control anchor.** Reason: the only design with a held-out composition replicated on three seeds and
confirmed on a second parent, with a causal account of the mark. The relational and atomic parents become
EXPERIMENTAL at the consolidation (results kept; snapshots only if a pending comparison needs them).
Not an anchor yet: any acquisition arm (each holds one capability and a regressed stop head).

## 5. What is missing before a Universal10 release candidate

None of this is met today; a release candidate cannot be named.
1. **A consolidated checkpoint**: the acquired capabilities together in one model, by a method to be validated
   (sequential acquisition with replay of earlier donors, or one joint acquisition; distillation only if those
   fail). Independently trained arms are NOT merged by averaging weights.
2. **Retention**: after each added capability, the earlier ones re-measured on their own panels (target recall AND
   twin false alarms), and the parents' languages re-measured with adequate power (today underpowered).
3. **Identity-preserving composition**: base identity measured, not only the mark (decoding is exploratory today);
   the strength / identity trade-off resolved (base-conditioned gating, per-segment strength).
4. **Core-lane composition**: currently absent (held-out q). Either a design that achieves it or an explicit
   statement that new places need seen data.
5. **Stopping**: a head refit or training change that passes the completion controls on Kabyle and on the parents'
   languages. No refit is released today.
6. **Cross-speaker behaviour**: a probe validated under voice shift, then access from host voices.
7. **Coverage**: ten languages is a target, seven are trained plus one acquisition language; the three to add and
   their data admission (licences, donors) are not decided.
8. **Listening**: a listening pack with successes and failures read by the owner.
9. **Inference compatibility**: an export that the public runtime loads (the UPB encoder replaces the text
   conditioning: a loader and a small runtime change are needed; not built).

## 6. Release gates (minimum evidence)

| gate | reproducibility | evidence | quality / listening | licensing and provenance | inference | limits |
|---|---|---|---|---|---|---|
| **Experimental research checkpoint** | trainer revision pinned, command and seed recorded, gate entry passed | its own readout with controls; failed predictions recorded | none required | data rows from admitted sources | evaluator loads it | — |
| **Internal RESEARCH_ANCHOR** | bit-identical or documented rerun path; data manifests and hashes; genealogy to the foundation | capability replicated on ≥ 2 seeds and ≥ 2 parents or the limit stated; retention of the parents' languages measured with power; ledger stage clean | owner listening of a pack with failures | every training source licensed for research use, recorded | full checkpoint resumes (resume smoke) | written known-weakness list |
| **Public experimental release** | as anchor + export procedure reproducible; hashes of published files | all anchor evidence + cross-speaker and stopping measured (may be weak, must be stated) | listening pack published or described; no systematic failure hidden | licences compatible with redistribution of WEIGHTS; third-party notices; model card with data sources; **owner's explicit approval** | loads in the documented runtime from a clean install | model card states limits and "experimental" |
| **Public stable release** | as above + independent rerun of the export and evaluation | every claimed capability with target recall, twin false alarms, coverage and uncertainty; retention; stopping reliable on every supported language | owner listening sign-off per language | as above, reviewed | clean-install smoke on the supported runtimes | limits documented; **owner's explicit approval** |

## 7. Legacy generations: retention classification and proposal

The owner does not intend to resume EU14, AFR7 or the Mixed models; current UPB does not read them (section 2).
Local weight files still held after today's cleanup (allocated GiB, machine 1 / machine 2):

| family | m1 | m2 | class of what remains | PROPOSED |
|---|---|---|---|---|
| EU14 line (`recipe_eu`) | 95.5 | 2.4 | published inference weights recoverable from the hub (verified); lineage boundaries; final checkpoints with optimizers | keep ONE local copy of the published file and the final full checkpoint s9@15000 on one machine as cold storage; retire every other final, boundary checkpoint and optimizer |
| AFR7 line (`recipe_africa`) | — | 93.2 | as EU14 | as EU14 (a6@11000) |
| Mixed21 / Mixed23 (`v3_060`) | 225.1 | 177.8 | N@14250 inference weights published (see section 2); R2@13000 and B2@10000 are unpublished references of demonstrated value (the pre-R9 findings rest on them) | keep, on one machine each plus one copy on the other: R2@13000 and B2@10000 as inference weights + ONE full checkpoint of R2@13000; retire all other runs' finals, milestones' optimizers and candidates |
| language-embedding experiments | 36.7 | 132.7 | unpublished experiments, concluded | keep results; retire all weights except one exported model per arm that a finding cites |
| pilots of 20 November | 43 | — | superseded by EU14 | retire all weights; keep results |
| Xhosa / Shona pilot, diagnostics | — | 97 | unpublished pilot | keep the best exported model per arm; retire the rest |
| G2P micro-training | — | 70.6 | concluded comparison (OLD vs NEW frontend) | keep the two best exported models; retire checkpoints and milestones |
| `frozen/`, `release_v2/` (exports and frozen checkpoints of EU14 / AFR7 stages) | 25.4 | 19.5 | the published files (kept once) and earlier stages' exports | one copy per published file; earlier stages' frozen pairs retired |

Upper bound of what this proposal frees: about **380 GiB on machine 1 and 520 GiB on machine 2** (exact numbers come
from the allowlist, built with the same manual procedure, when the owner approves the classification). With today's
measured free space (776.7 / 848.9 GiB) that reaches about 1.15 / 1.35 TiB. NOT done: nothing of this table has been
removed; it needs the owner's approval because it retires FINAL checkpoints and unpublished weights.
Before execution, per family: the hub hash check repeated for every published file; a search that no record of the
current campaign names the file; the kept set copied and verified on the second machine.

## 8. Storage requirements under this policy (estimates)

Measured unit sizes: full acquisition checkpoint 4.7 GiB (optimizer 2.3, raw 1.2, EMA 1.2); evaluation snapshot
2.5 GiB; inference export 1.25 GiB; an 8,000-step parent's final checkpoint 4.7 GiB.
- **Permanent** (anchors and releases): foundation 1.3; three anchors in full (≈ 15) with their evaluation audio
  (≈ 10 as FLAC); legacy cold set (EU14, AFR7, Mixed23 incumbent + candidate: ≈ 15); evidence trees (results, logs,
  token exports: ≈ 30 per campaign). **About 75-100 GiB per machine**, plus datasets (unchanged) and the protected
  archive.
- **Peak experimental**, one campaign of about 30 arms per machine with final-only checkpoints: 30 × 4.7 = 141 GiB
  of checkpoints + ≈ 25 GiB of generated audio as WAV (≈ 8 as FLAC) + fetch copies from the peer (≈ 30).
  **About 200 GiB per machine at peak**, falling to about 75 (snapshots of the arms a comparison needs) or less after
  the campaign's consolidation.
- Admission rule: a campaign is released only if free space after its forecast peak stays above the 350 GiB
  restriction line; at today's free space that holds with margin.

## 9. Capability consolidation: design questions to settle BEFORE any training (PROPOSED order)

1. CPU / small-GPU diagnostics first: does a second acquisition from an acquired arm keep the first capability
   (two 1,000-step arms in sequence, with and without replay of the first donor rows)? Cost: about 1 GPU-hour.
2. Joint versus sequential acquisition of {q, emphatics} from the anchor, same budget, both read on all panels.
3. Stopping: refit or joint training of the stop head inside the acquisition, judged by the completion control set.
4. Only then a consolidation candidate: one model, all panels, retention, identity, voices, listening.
The evidence, the proposed design and its GPU and storage cost are presented to the owner before item 2 or any
larger run; the cumulative authorisation stands at 80 GPU-hours (68.66 used by the budget guard's count on 2026-12-12).
