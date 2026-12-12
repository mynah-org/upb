You are an independent scientific reviewer (phonetics, speech synthesis, representation learning). Be critical and concrete. No praise. Do not propose new infrastructure. Total remaining compute: about 6 GPU-hours beyond the cycle already running (one acquisition training = 0.25 GPU-hours; one panel generation = 0.07-0.15; CPU analysis is free). Everything you propose must be runnable inside that, on existing checkpoints and audio where possible.

CONTEXT. UPB: one compact text-to-speech backbone that should acquire, retain, compose and reuse phonetic capabilities. A "hybrid" phonetic encoder gives each segment a core vector (place / manner / voicing features) plus a gated modifier lane (e.g. pharyngealisation) plus an interaction term; a "flat" encoder is the control. Acquisition = 1,000 steps of joint-scope training (whole model) on a donor language (Kabyle) with replay of 7 parent languages, a twin-margin contrast term between marked and plain twins. A pair probe (calibrated on real speech) judges "marked at the expected position"; a phone recogniser's greedy decode at the token gives an EXPLORATORY base identity (no pharyngealised symbols; real recordings are the ceiling).

Below: (1) the consolidated findings, (2) the plan and the cycle now running with its pre-registered rules, (3) raw joint tables of existing arms (system names: parent = anchor before acquisition; seen = all Kabyle segments trained; Bonly-sN = zˤ and sˤ held out, seeds 1-3; qheldout = q held out).

QUESTIONS — answer each in its own numbered section, with (a) your reading, (b) the alternative explanations you consider live, (c) the cheapest experiment that separates them, with its predicted outcomes per explanation:
1. Why does modifier MARKING transfer to a held-out segment while the base consonant's identity is unstable across acquisition seeds (marked AND z: 80 / 25 / 65 of 150; in the bad seed the position is decoded v, a vowel, ð or nothing)? Is this an encoder-geometry problem, a backbone problem, or an evaluation artefact? We can swap encoder weights between seeds (encoder of seed 1 with backbone of seed 2 and the reverse), scale the modifier at inference, zero the interaction term, patch encoder outputs per token.
2. Why does core-lane place composition fail (held-out q realised as k), and is the SEEN q arm a real q? The probe marks 338 of 433 but the recogniser decodes q in 27, p in 121, k in 113; real q is decoded q in 33 of 54; real ʁ is decoded q in 36 of 122; in the seen arm plain k is decoded ɡ in 26 of 73 and plain h is decoded h in 0 of 31 while ħ is decoded h in 50 of 72.
3. How do we distinguish evaluator failure from acquisition failure here, on CPU, with real and generated audio of the same sentences and speakers available? Which acoustic measurements (voicing, burst spectrum / centre of gravity, F2 locus, duration) are worth calibrating on real speech, with what speaker-disjoint protocol, and what would each show for q / k / p and for zˤ / z / s?
4. Is the consolidation design (arms A-only, B-only, A→B, B→A, controls C_A, C_B, A→J) sound for the question "can one checkpoint acquire A, then B, and keep A"? Name its confounds (e.g. A's modifier still trained by other emphatics — we excluded ALL emphatics in B stages for that reason; exclusion drops whole rows; raw vs EMA weights; one seed) and say which single extra arm or readout is the most valuable.
5. Which alternative mechanisms for forgetting / identity loss can be tested within the budget (e.g. restricting the trainable scope in the second stage, freezing the encoder core table, lower encoder learning rate, replay of a small share of A rows, a twin-margin term kept for A's pairs without A's audio)? Rank at most five by expected information per GPU-hour.
6. Anything in our interpretation that is overstated or wrong.
Finish with a list of at most eight concrete next experiments, each with: arm or readout, what it decides, GPU-hours.

==================== (1) FINDINGS ====================
## MEASURED on the night of 2026-12-11/12 (causal cells and joint holdouts; `reviews/20261211_evening/NIGHT_READOUT.md`)
Scope of every line: Kabyle, one parent, the calibrated probe ("judged marked at the expected position": modifier
detection, not consonant identity), whole panels with every token scored, speaker bootstrap; one acquisition seed
unless stated.
- **The pharyngeal feature of the input is necessary for the marking of held-out zˤ** (hybrid arm): 0.73 untouched;
  0.07 with the feature removed at the token, 0.09 with the modifier lane zeroed, 0.07 with the encoder output of the
  token replaced by plain z's; 0.67 when only the neighbours' outputs are replaced; 0.69 without the interaction
  term. An untrained modifier of the same norm (labialisation) gives 0.06; a random vector added on top costs
  0.07-0.17 (three seeds). The effect is local to the token and specific to the pharyngeal direction.
- **It is sufficient on a plain z**: injecting the modifier on 111 plain z tokens in sentences without emphatics
  gives 0.49 against 0.04 for the null edit (+0.45 [0.36, 0.55]); a random vector gives 0.03-0.04 (three seeds).
- **The response to modifier strength is a threshold** between 0.5 and 0.75 of the trained strength, replicated on
  three acquisition seeds of the held-out arm; the arm that saw zˤ responds gradually (0.55 at half strength) and
  still needs the lane (0.16 without it).
- **Flat encoder, sˤ held out**: removing the pharyngeal feature also removes its marking (0.46 → 0.14; hybrid
  0.51 → 0.05). Feature-driven marking is not specific to the modifier lane.
- **Neither sibilant emphatic trained (zˤ and sˤ both held out)**: hybrid zˤ 0.69 [0.62, 0.76] and sˤ 0.33
  [0.21, 0.46]; flat zˤ 0.06 [0.03, 0.10] and sˤ 0.14 [0.05, 0.24]; paired hybrid − flat +0.63 [0.56, 0.71] on zˤ and
  +0.19 [0.09, 0.31] on sˤ, twin false alarms equal. The flat arm's held-out marking in the single holdouts rested on
  the other sibilant emphatic. Seeds 2 and 3: see the next section.
- **Joint holdout {zˤ, ðˤ}, hybrid**: marked rate 0.59 [0.51, 0.67] (−0.13 [−0.22, −0.05] against the single
  holdout). The matched flat arm is trained, its readout pending.

## MEASURED on 2026-12-12 (readout sections 17-23; same scope: marking at the expected position, not identity)
- **Held-out {zˤ, sˤ} REPLICATED over three acquisition seeds** by a reading rule fixed before the results: hybrid zˤ
  0.69 / 0.72 / 0.81 against flat 0.06 / 0.23 / 0.12 (hybrid − flat +0.63, +0.49 [0.40, 0.59], +0.69 [0.62, 0.75]);
  hybrid sˤ 0.33 / 0.53 / 0.60 against flat 0.14 / 0.18 / 0.19 (+0.19, +0.35 [0.20, 0.50], +0.40 [0.28, 0.53]). Twin
  false alarms: hybrid 1 of 24 on z, 4 of 45 on s; the differences from flat have intervals containing zero, which
  with so few twins is not evidence of equal rates. One hybrid and one flat PARENT: acquisition-seed replication.
- **A second, independently trained hybrid parent** reproduces held-out zˤ: 0.78 [0.72, 0.84], +0.55 [0.47, 0.62]
  over its own parent, twin false alarm 1 of 24 (one acquisition seed).
- **Every parent before acquisition** judges about a quarter of the held-out zˤ tokens marked and as many or more of
  the plain twins (hybrid 0.25 / 0.23, flat 0.35, relational 0.25 / 0.23): parents do not separate the pair; every
  acquisition removes the twin false alarms.
- **Relational parents** (cores deranged, modifier relations kept): held-out gain over own parent +0.08 [−0.01, 0.17]
  (free map) and +0.37 [0.28, 0.47] (bounded map). The maps disagree: the parent-level verdict on "phonetically true
  cores are needed" is INCONCLUSIVE by the rule written beforehand.
- **Matched flat arm of the joint holdout {zˤ, ðˤ}**: 0.07 against the hybrid's 0.59 (+0.52 [0.43, 0.60]) — but the
  hybrid arm's base at that position is not z (decoded z 3 of 150, exploratory).

## NEGATIVE on 2026-12-12 (a failed prediction, recorded)
- **A held-out q is not composed** (core-lane holdout, hybrid parent 1, one seed): 0.05 [0.03, 0.07] against 0.09 for
  the parent and 0.78 when q is among the donor rows. The factorised encoder composes a trained modifier onto a base
  the model has; it did not build a new place of articulation from features. Limits: one parent, one seed; 13
  pretraining rows carry the symbol q; no flat arm with q held out.

## JOINT READING on 2026-12-12: marking AND decoded base (EXPLORATORY decode; readout section 24)
Counts of tokens judged marked AND decoded as the expected base by a phone recogniser; real recordings are the ceiling
(zˤ 121 of 150, sˤ 39 of 57, q 32 of 54). No intervals. The acoustic voicing rule failed its calibration: not applied.
- **zˤ held out**: hybrid parent 1 78, hybrid parent 2 90, relational parents 45 and 15 (their own parents: 31-36).
  The bounded relational parent's marking gain (+0.37) LOSES the base (decoded z in 36 of 150).
- **zˤ and sˤ held out, three acquisition seeds**: hybrid 80 / 25 / 65 against flat 7 / 26 / 17 on zˤ; hybrid 18 /
  21 / 24 against flat 7 / 8 / 11 on sˤ. **Failed prediction, recorded: read jointly, the zˤ result is NOT replicated
  across seeds** (seed 2: marked 108, decoded z 41). The marking verdict of the section above stands as written.
- **q held out is realised as k** (376 of 434; parent 369).
- **The seen q arm is not an established q**: probe-marked 338 of 433, decoded q 27, p 121, k 113; its plain k twins
  decoded ɡ 26 / k 26. The q|k probe cell needs a calibration case and the arm a listening and place check (ledger
  D12-10); the held-out comparison is against an unverified reference.

## What "validated" means today (do not overstate)
VALIDATED: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for zˤ),
with a causal account of the mark. Marking is NOT a realised phoneme: with the base required, one seed of three is
at the flat arm's level. NOT validated: complete phoneme realisation (the base consonant degrades above
the trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a
second acquisition, stopping after a continuation, access from other voices. No checkpoint holds two acquired
capabilities; nothing is a release candidate (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`).

### EXPLORATORY the same night (uncalibrated recogniser decoding of the base consonant; large effects, no intervals)
- Marking and base trade against each other above the threshold: held-out zˤ decoded as z 0.87 / 0.85 / 0.75 / 0.47 /
  0.20 at strengths 0.5 / 0.75 / 1 / 1.25 / 1.5; tokens both marked and z: 8 / 76 / 78 / 54 / 14 of 150 (real speech
  121). Held-out sˤ still gains at 1.5 (26 → 34 of 57 marked and s; real speech 39).
- Swapping the core to a voiceless one keeps the marking (0.57) and changes the base (decoded s in 62 of 150, z in 3).
- Without ðˤ in training the hybrid's zˤ is marked but is no longer a z (decoded z 0.07, s in 54 of 150); without sˤ
  instead it stays a z (0.78; 80 marked and z). HYPOTHESIS: a held-out emphatic keeps its base only if a trained
  emphatic obstruent shares its voicing. One prediction made beforehand failed (sˤ was not pulled toward a voiced
  sibilant when zˤ and sˤ were both out).
- An acoustic voicing rule FAILED its calibration (balanced accuracy 0.83-0.84 against a gate of 0.85): not used.
- No completion rule passed its controls (Kabyle: half of the complete recordings judged incomplete; later speech
  makes 14-24 % of truncated items look complete): no stop-head refit was released.

## Limits that qualify every statement above

==================== (2) PLAN AND RUNNING CYCLE ====================
# Next research cycle (prepared 2026-12-12; NOTHING here is launched or authorised)

Goal of the cycle: move from separate 1,000-step arms toward ONE consolidated model, by answering the four questions
that block it. Anchor: **W2-HYBRID** (confirmed by the owner on 2026-12-12 as the primary research anchor — a
research designation, not a release); independent alternative **W2-HYBRID-P2**; control **W2-FLAT**
(`MODEL_REGISTRY.md`). Every experiment below starts from the anchor's EMA with the acquisition trainer of the checkout (revision 5),
runs from the checkout (`STANDALONE.md`: ledger stage `NC1`, trainer revision 5 with its added options off, machine 1
until revision 5 is deployed on machine 2) and is read on existing panels with the pinned evaluator and probe.

Budget: about 11 GPU-hours remain of 80 by the guard (measured use + 0.5 margin; read it with `standalone/budget.py`
before planning). Stages 1-2 below fit; the whole
cycle does not: it needs a new authorisation, stated per stage. Costs are estimates from measured runs (a 1,000-step
acquisition about 0.25 h, a panel generation about 0.2 h, scoring on CPU).

Reporting rule for every arm (owner's instruction): per panel **modifier marking AND base identity jointly** —
marked, decoded as the expected base, both, neither — with target recall and twin false alarms, coverage, speaker
bootstrap intervals, and an acoustic voicing check where the contrast is voiced / voiceless (`experiments/r9/next/
voicing.py`). Marking alone is not reported as a capability. Decision rules are written before results.

## 1. Sequential versus joint acquisition, and retention (FIRST: decides whether consolidation is possible)
Question: does a second acquisition keep the first capability?
| arm | recipe | read on |
|---|---|---|
| S1 | anchor → Kabyle with every segment EXCEPT q (the existing q-held-out arm reused: no new training) | zˤ, sˤ, q panels |
| S2 | S1's EMA → q rows + replay WITHOUT emphatic donor rows | all three panels + parents' languages |
| S3 | S1's EMA → q rows + replay WITH a share of emphatic donor rows | same |
| J | anchor → Kabyle with all segments, emphatics and q together (the existing seen arm reused) | same |
| C | S1's EMA → replay only, same steps (matched control for forgetting by continuation alone) | same |
Rule (to fix before launch): retention = emphatic marking in S2 / S3 not lower than S1 by more than the seed spread
measured on 2026-12-12 (0.69-0.81 on held-out zˤ), with twin false alarms not higher; the JOINT count (marked AND
base) is reported beside it and decides when the two disagree; because stage 1's q reference is unverified, the q
side of S2 / S3 is read as "probe-marked" only until stage 3's check is done; S3 − S2 measures what donor
replay buys; J against S3 says whether order matters. New training: 3 arms; cost about 0.75 h training + 9 panel
readouts about 1.8 h = **about 2.6 GPU-hours**. Storage: 3 arms × 4.7 GiB during the run, 2.5 GiB each as snapshots.

## 2. Identity-preserving modifier composition
Evidence: above the trained strength the mark rises and the base degrades (decoded z 0.75 → 0.20); in the joint
holdout the hybrid marks but the base is not z. Question: can the modifier be applied without overwriting the base?
- 2a (no training, about 0.6 h): per-segment strength at inference — strength chosen per token from the base's
  class; read joint marking × identity on the zˤ and sˤ panels at 3 strengths. Decides whether a learned gate is
  worth training.
- 2b (training, about 1.0 h + readouts 0.8 h): the acquisition with an added identity term on donor rows — the
  twin margin kept, plus a penalty when the marked token's base-class posterior drops relative to its plain twin
  (uses the trainer's existing twin pairing; a trainer change: NEW REVISION with smoke and independent review before
  any arm). Arms: held-out zˤ with and without the term, same seed.
Rule: success = "marked AND base" count on held-out zˤ higher than the current arms' with marking not lower by more
than the seed spread. Baseline measured on 2026-12-12 (readout section 24): single holdout 78 (parent 1) and 90
(parent 2) of 150; joint holdout over three seeds 80 / 25 / 65 — the seed spread of the JOINT count is as large as the
effect, so 2b needs three seeds per arm (cost × 3) or it cannot be read; real recordings 121.

## 3. Core-lane composition failure analysis (q)
Evidence: held-out q 0.05 against 0.78 seen. Before any new training (about 0.5 GPU-hours, mostly CPU):
- what IS produced at the q position in the held-out arm: ANSWERED on 2026-12-12 — k (376 of 434 decoded k, as in
  the parent);
- **first, verify the reference**: the SEEN arm's q is probe-marked (0.78) but decoded q in 27 of 434 tokens (p 121,
  k 113) and its plain k is decoded ɡ half of the time. Listening (day pack) and a place measurement on the seen arm,
  and a calibration case for the q|k probe cell, before any q result is used (ledger D12-10). CPU;
- intervention table on the q token as for zˤ: replace the encoder output by k's, by the seen arm's q output
  (cross-model patch at the encoder output: does the BACKBONE of the held-out arm know how to realise a q vector it
  never trained on?), zero the core features that differ from k;
- exposure: the 13 pretraining rows with the symbol q.
Outcome decides between "the encoder never emits a usable q vector" (representation problem: a feature-to-vector
map that extrapolates in the core lane) and "the backbone cannot realise an unseen place" (then new places need
data, and the claim of UPB narrows to modifiers). No training arm is proposed until this is read.

## 4. Reliable stopping (EOS) and completion supervision
Evidence: the stop head regresses after every continuation; no completion rule passed its controls; the larger
control run was invalid (pair panel). Order:
1. The completion control set as a STIT capability (unique texts, appended speech from another text and language,
   ≥ 100 recordings per language, fixtures and a regression case) — CPU only.
2. Head refit on the model's own states (1,025 parameters) judged by that control set on Kabyle AND the parents'
   languages; released only if it passes both.
3. If the refit fails: stop supervision inside the acquisition (the existing anchor-EOS weight swept, 3 arms,
   about 0.75 h + readouts).
Rule: free-running completion rate and truncation rate on the control set, per language, against the parent's.

## Order and what each stage unlocks
1 → (if retention holds) a consolidation candidate is possible by sequential acquisition; (if not) joint training
only, and the cycle's later arms are trained jointly. 3-analysis and 4.1 are CPU / small and run in parallel.
2a before 2b. A consolidated candidate (one model: emphatics + q + stop head, all panels, retention, identity,
voices, listening) is proposed to the owner only after 1, 2 and 4 are read, with its cost and storage.

## Not in this cycle
More holdout arms of the kinds already read; relational parents; new donor languages; anything that produces
another disconnected arm without answering one of the four questions.

---

# Cycle NC1, LAUNCHED 2026-12-12 12:31 UTC (owner's GO of that day; rules below written BEFORE any readout)

Budget at launch: 68.99 of 80 GPU-hours by the guard (measured 36.75 + 31.57 + 0.17, plus the 0.5 h margin); 11.0
available. Planned use of this cycle: about 4.5 h (seven trainings of about 0.25 h, about 21 panel generations of
0.07-0.15 h, smokes). Runner: `experiments/nc1/run.sh` through the standalone launchers (stage `NC1`, trainer
revision 5 on both workers); queue entries `SA-nc1-*`.

## Why the capabilities were changed from the plan above (documented choice)
The plan above made the consolidation test depend on q. The joint reading shows that the seen arm's q is NOT an
established q (probe-marked 338 of 433, decoded q 27), so q is not used as a capability here.
Evidence read before the launch (`reviews/20261212_nc1/baselines/`, existing arms, exploratory decode):
- **A = pharyngealised consonants** (the modifier lane): the only capability supported by BOTH readings. zˤ "marked
  AND decoded z" of 150: real 121, parent 31, seen arm 112 / 100 / 118 over three seeds; sˤ of 57: real 39, parent
  8, seen 29. ðˤ and tˤ are reported beside them (ðˤ: real 13 of 27, parent 0, seen 10).
- **B = the pharyngeal fricative ħ** (core lane; ʕ excluded with it): supported by the calibrated pair probe only —
  real recordings 47 of 47 marked with 0 of 12 twin false alarms; parent 45 of 72 with 13 of 31 false alarms; seen
  arm 66 of 72 with 3 of 31. **Identity of B is NOT verified**: the recogniser decodes real ħ as ħ in 19 of 47 and
  as h in 17; the seen arm's ħ is decoded h in 50 of 72, and the seen arm's PLAIN h is decoded h in 0 of 31 (parent
  17 of 31, real 10 of 12) — a new observation, recorded: acquisition may shift ħ toward h and weaken h. Every
  statement about B below is therefore "probe-marked contrast, identity unverified". No better second capability
  exists in the evidence: the emphatic stops share A's modifier (a held-out one is composed, so it is not a separate
  capability), the uvulars are where the recogniser is weakest (real ʁ decoded q in 36 of 122).

## Arms (hybrid anchor W2-HYBRID, one acquisition seed, recipe of the seen arm: joint scope, 1,000 steps)
Exclusion drops every donor ROW that holds the segment (9,793 Kabyle rows: 4,591 hold ħ or ʕ, 5,081 an emphatic).
| arm | start | donor rows | status |
|---|---|---|---|
| P | — | — | anchor, read before |
| J (joint A+B) | anchor | all | existing seen arm, three seeds |
| A-only | anchor | no ħ, ʕ | new (machine 1) |
| B-only | anchor | no emphatic (ðˤ, tˤ, rˤ, zˤ, sˤ) | new (machine 2) |
| A→B | A-only, raw weights | no emphatic | new |
| B→A | B-only, raw weights | no ħ, ʕ | new |
| C_A (matched control) | A-only, raw weights | no ħ, ʕ (same as A-only, 1,000 more steps) | new |
| C_B (matched control) | B-only, raw weights | no emphatic | new |
| A→J (rehearsal) | A-only, raw weights | all | new, if budget permits |
Panels per arm: zˤ panel (150 / 24 twins), sˤ panel (57 / 45), ħ sub-panel of the q panel (100 rows: 72 ħ, 31 h;
sha256 `a96ed7f0…0977`). Generation on the machine that trained, probe scoring and decoding on machine 1 only.

## Decision rules (fixed here)
Capability A is judged on the JOINT count of zˤ (marked AND decoded z, of 150); marking alone and sˤ, ðˤ, tˤ are
reported beside it and never decide. Capability B is judged on ħ|h recall minus twin false alarm on the ħ sub-panel
(parent 0.21, seen arm 0.82), labelled probe-only.
1. A acquired (A-only): joint zˤ ≥ 100 (the lowest of the three seen seeds).
2. B absent without its rows (A-only): ħ|h recall − false alarm ≤ 0.40; B acquired (B-only): ≥ 0.60.
3. A absent without its rows (B-only): joint zˤ within 18 of the parent's 31 (18 = spread of the seen seeds). If
   B-only is above that, the "never saw A" level is B-only's own count and rule 4 uses it.
4. **Retention of A after B (A→B)**: RETAINED if joint zˤ ≥ 100; FORGOTTEN if within 18 of the B-only arm's count;
   PARTIAL otherwise. C_A states what 1,000 more steps WITH A's rows hold; A→B is also reported against C_A.
5. **Retention of B after A (B→A)**: RETAINED if ħ|h recall − false alarm ≥ 0.60; FORGOTTEN if ≤ 0.40; PARTIAL
   otherwise; against C_B.
6. Order: A→B and B→A are compared on both capabilities with J as the reference of a single joint acquisition.
7. Beside every verdict: twin false alarms (z, s, h), plain h decoded as h, frames at the cap per generation
   (stopping), the trainer's replay-dev losses per parent language (multilingual regression: a proxy; the standard
   preservation readout is not part of this cycle and that is a stated limit).
Predictions recorded before the readouts: (i) A→B without A's rows loses A (FORGOTTEN or PARTIAL), because the
acquisition trains the whole model and nothing holds the modifier's use; (ii) C_A stays ≥ 100; (iii) B→A keeps the
ħ contrast less than C_B. A failed prediction is recorded as such.
Limits known before the run: one acquisition seed per new arm (the seed spread is known for the seen arm only; a
held-out arm's joint count varied 25-80 across seeds); B's identity unverified; exploratory decode without a
calibrated threshold; one parent.

==================== (3) JOINT TABLES (existing arms) ====================
real                   zˤ|z: n  150 marked  139 id(z)  130 both  121 | twin FA 1/24 twin ok 24/24 | {'z': 130, 'a': 7, 'o': 4, 's': 2, 'ð': 1, 'r': 1, 'deleted': 1, 'v': 1}
real                   ħ|h: n   24 marked   24 id(ħ)    9 both    9 | twin FA 0/7 twin ok 5/7 | {'h': 10, 'ħ': 9, 't': 1, 'ʃ': 1, 'a': 1, 'j': 1, 'v': 1}
real                   tˤ|t: n    8 marked    7 id(t)    6 both    6 | twin FA 0/18 twin ok 19/24 | {'t': 6, 'p': 1, 'k': 1}
real                   ðˤ|ð: n   27 marked   23 id(ð)   16 both   13 | twin FA 17/164 twin ok 56/164 | {'ð': 16, 'v': 3, 'deleted': 2, 'l': 2, 'o': 1, 'f': 1, 's': 1, 't': 1}
parent                 zˤ|z: n  150 marked   38 id(z)  116 both   31 | twin FA 5/24 twin ok 18/24 | {'z': 116, 's': 19, 'deleted': 4, 'e': 2, 'i': 2, 'dʒ': 2, 'ʃ': 2, 'uː': 1}
parent                 ħ|h: n   24 marked   17 id(ħ)    0 both    0 | twin FA 1/7 twin ok 4/7 | {'s': 5, 'h': 4, 'deleted': 4, 'f': 2, 'ɛ': 2, 'ɔ': 1, 'uː': 1, 'iː': 1}
parent                 tˤ|t: n    8 marked    7 id(t)    8 both    7 | twin FA 0/18 twin ok 21/24 | {'t': 8}
parent                 ðˤ|ð: n   27 marked    4 id(ð)    3 both    0 | twin FA 7/164 twin ok 32/164 | {'t': 5, 's': 5, 'ð': 3, 'deleted': 3, 'θ': 3, 'e': 2, 'ɪ': 1, 'z': 1}
seen-s1                zˤ|z: n  150 marked  142 id(z)  117 both  112 | twin FA 8/24 twin ok 23/24 | {'z': 117, 'a': 7, 'ɔ': 5, 'aː': 4, 'deleted': 4, 'l': 2, 'v': 2, 'ð': 2}
seen-s1                ħ|h: n   24 marked   19 id(ħ)    0 both    0 | twin FA 0/7 twin ok 1/7 | {'h': 12, 'a': 6, 'ɔ': 1, 'deleted': 1, 'ə': 1, 'ð': 1, 'd': 1, 'x': 1}
seen-s1                tˤ|t: n    8 marked    7 id(t)    8 both    7 | twin FA 1/18 twin ok 24/24 | {'t': 8}
seen-s1                ðˤ|ð: n   27 marked   22 id(ð)   12 both   10 | twin FA 17/164 twin ok 40/164 | {'ð': 12, 'v': 6, 'a': 2, 'deleted': 2, 'ɔ': 1, 'f': 1, 'ɑː': 1, 'o': 1}
seen-s2                zˤ|z: n  150 marked  126 id(z)  119 both  100 | twin FA 1/24 twin ok 21/24 | {'z': 119, 'ɔ': 9, 'a': 5, 'deleted': 5, 's': 3, 'o': 2, 'aː': 1, 'n': 1}
seen-s2                ħ|h: n   24 marked   24 id(ħ)    3 both    3 | twin FA 0/7 twin ok 1/7 | {'h': 11, 'ħ': 3, 'x': 3, 'ɛ': 2, 'a': 1, 'deleted': 1, 'ə': 1, 't': 1}
seen-s2                tˤ|t: n    8 marked    8 id(t)    5 both    5 | twin FA 1/18 twin ok 19/24 | {'t': 5, 'f': 1, 'q': 1, 'a': 1}
seen-s2                ðˤ|ð: n   27 marked   20 id(ð)   13 both   10 | twin FA 20/164 twin ok 57/164 | {'ð': 13, 'v': 4, 'f': 2, 'deleted': 2, 'o': 1, 'ʌ': 1, 'ɔ': 1, 'a': 1}
seen-s3                zˤ|z: n  150 marked  136 id(z)  129 both  118 | twin FA 1/24 twin ok 22/24 | {'z': 129, 'ɔ': 7, 's': 4, 'deleted': 2, 'l': 2, 'u': 1, 'ʌ': 1, 'a': 1}
seen-s3                ħ|h: n   24 marked   24 id(ħ)    1 both    1 | twin FA 1/7 twin ok 0/7 | {'h': 11, 'x': 3, 'deleted': 3, 'f': 2, 'o': 1, 'ħ': 1, 'u': 1, 'aː': 1}
seen-s3                tˤ|t: n    8 marked    8 id(t)    8 both    8 | twin FA 0/18 twin ok 20/24 | {'t': 8}
seen-s3                ðˤ|ð: n   27 marked   24 id(ð)   12 both   11 | twin FA 14/164 twin ok 62/164 | {'ð': 12, 'deleted': 2, 'v': 2, 'f': 2, 'ɔ': 2, 'o': 2, 'l': 1, 'z': 1}
Bonly-s1               zˤ|z: n  150 marked  104 id(z)  117 both   80 | twin FA 1/24 twin ok 23/24 | {'z': 117, 'v': 8, 'a': 5, 'deleted': 4, 'ɔ': 4, 'o': 3, 'f': 1, 'e': 1}
Bonly-s1               ħ|h: n   24 marked   24 id(ħ)    2 both    2 | twin FA 0/7 twin ok 2/7 | {'h': 15, 'a': 3, 'ħ': 2, 'θ': 1, 'f': 1, 'deleted': 1, 'x': 1}
Bonly-s1               tˤ|t: n    8 marked    7 id(t)    7 both    7 | twin FA 0/18 twin ok 22/24 | {'t': 7, 'deleted': 1}
Bonly-s1               ðˤ|ð: n   27 marked   22 id(ð)   12 both   10 | twin FA 2/164 twin ok 51/164 | {'ð': 12, 'v': 6, 'f': 4, 'a': 1, 'deleted': 1, 'aː': 1, 'ʌ': 1, 'uː': 1}
Bonly-s2               zˤ|z: n  150 marked  108 id(z)   41 both   25 | twin FA 1/24 twin ok 24/24 | {'z': 41, 'v': 21, 'ɔ': 17, 'deleted': 16, 'ð': 13, 'o': 9, 'ə': 5, 'd': 4}
Bonly-s2               ħ|h: n   24 marked   22 id(ħ)    1 both    1 | twin FA 0/7 twin ok 0/7 | {'h': 12, 'deleted': 2, 'f': 2, 'x': 2, 'ɔ': 1, 'm': 1, 'ħ': 1, 'n': 1}
Bonly-s2               tˤ|t: n    8 marked    8 id(t)    8 both    8 | twin FA 0/18 twin ok 21/24 | {'t': 8}
Bonly-s2               ðˤ|ð: n   27 marked   22 id(ð)   16 both   13 | twin FA 4/164 twin ok 32/164 | {'ð': 16, 'ɔ': 2, 'v': 2, 'a': 2, 'ɑ': 1, 'o': 1, 'deleted': 1, 'u': 1}
Bonly-s3               zˤ|z: n  150 marked  121 id(z)   76 both   65 | twin FA 1/24 twin ok 20/24 | {'z': 76, 'deleted': 14, 'v': 10, 'ɔ': 8, 'a': 8, 's': 6, 'ð': 5, 'o': 3}
Bonly-s3               ħ|h: n   24 marked   23 id(ħ)    3 both    3 | twin FA 0/7 twin ok 0/7 | {'h': 9, 'x': 3, 'ħ': 3, 'deleted': 2, 'a': 2, 'θ': 1, 'ʁ': 1, 'ɛ': 1}
Bonly-s3               tˤ|t: n    8 marked    8 id(t)    4 both    4 | twin FA 0/18 twin ok 22/24 | {'t': 4, 'p': 2, 'q': 1, 'o': 1}
Bonly-s3               ðˤ|ð: n   27 marked   24 id(ð)   13 both   11 | twin FA 9/164 twin ok 65/164 | {'ð': 13, 'v': 5, 'a': 2, 'aʊ': 1, 'deleted': 1, 't': 1, 'ɔ': 1, 'f': 1}

real                   sˤ|s: n   57 marked   44 id(s)   52 both   39 | twin FA 1/45 twin ok 40/45 | {'s': 52, 'ɔ': 1, 'ts': 1, 't': 1, 'iː': 1, 'deleted': 1}
real                   ħ|h: n   23 marked   23 id(ħ)   10 both   10 | twin FA 0/5 twin ok 5/5 | {'ħ': 10, 'h': 7, 'deleted': 2, 'a': 2, 'x': 1, 'j': 1}
parent                 sˤ|s: n   57 marked    8 id(s)   45 both    8 | twin FA 6/45 twin ok 35/45 | {'s': 45, 'deleted': 2, 'ts': 2, 'ʃ': 2, 'e': 1, 'm': 1, 'tʃ': 1, 'dʒ': 1}
parent                 ħ|h: n   23 marked   14 id(ħ)    0 both    0 | twin FA 4/5 twin ok 3/5 | {'s': 7, 'h': 5, 'f': 3, 'deleted': 2, 'ʃ': 2, 'v': 1, 'i': 1, 'ç': 1}
seen-s1                sˤ|s: n   57 marked   39 id(s)   39 both   29 | twin FA 6/45 twin ok 39/45 | {'s': 39, 'deleted': 3, 'z': 2, 'oː': 2, 'x': 1, 'q': 1, 'n': 1, 'k': 1}
seen-s1                ħ|h: n   23 marked   21 id(ħ)    0 both    0 | twin FA 0/5 twin ok 0/5 | {'h': 16, 'x': 2, 'aː': 1, 'deleted': 1, 'a': 1, 'ə': 1, 'ts': 1}
Bonly-s1               sˤ|s: n   57 marked   19 id(s)   49 both   18 | twin FA 0/45 twin ok 38/45 | {'s': 49, 'deleted': 2, 'z': 1, 'iː': 1, 'ts': 1, 'h': 1, 'ʌ': 1, 'ʃ': 1}
Bonly-s1               ħ|h: n   23 marked   23 id(ħ)    1 both    1 | twin FA 0/5 twin ok 0/5 | {'h': 18, 'ħ': 1, 'x': 1, 'a': 1, 'ə': 1, 'z': 1}
Bonly-s2               sˤ|s: n   57 marked   30 id(s)   35 both   21 | twin FA 4/45 twin ok 42/45 | {'s': 35, 'f': 10, 'deleted': 2, 'o': 1, 'm': 1, 'b': 1, 'θ': 1, 'oː': 1}
Bonly-s2               ħ|h: n   23 marked   22 id(ħ)    0 both    0 | twin FA 1/5 twin ok 1/5 | {'h': 13, 'x': 3, 'a': 2, 'deleted': 2, 'f': 1, 'ə': 1, 'o': 1}
Bonly-s3               sˤ|s: n   57 marked   34 id(s)   42 both   24 | twin FA 4/45 twin ok 41/45 | {'s': 42, 'f': 6, 'deleted': 4, 'θ': 1, 't': 1, 'oː': 1, 'x': 1, 'h': 1}
Bonly-s3               ħ|h: n   23 marked   22 id(ħ)    1 both    1 | twin FA 0/5 twin ok 0/5 | {'h': 13, 'ɔ': 2, 'deleted': 1, 'f': 1, 'ɛ': 1, 'a': 1, 'ts': 1, 'ħ': 1}

parent                 ħ|h: n   72 marked   45 id(ħ)    0 both    0 | twin FA 13/31 twin ok 17/31 | {'h': 20, 's': 18, 'f': 8, 'ʃ': 8, 'deleted': 6, 'x': 2, 'a': 2, 'e': 2}
parent                 q|k: n  434 marked   39 id(q)    0 both    0 | twin FA 3/73 twin ok 60/73 | {'k': 369, 'deleted': 17, 't': 13, 'p': 8, 'ɡ': 5, 'a': 4, 'f': 3, 'd': 3}
parent                 ðˤ|ð: n   68 marked    6 id(ð)    3 both    0 | twin FA 28/426 twin ok 79/426 | {'s': 15, 'deleted': 11, 'z': 8, 't': 5, 'ð': 3, 'e': 3, 'l': 2, 'd': 2}
parent                 tˤ|t: n   38 marked   23 id(t)   36 both   23 | twin FA 1/58 twin ok 57/73 | {'t': 36, 'd': 1, 'i': 1}
seen-s1                ħ|h: n   72 marked   66 id(ħ)    1 both    1 | twin FA 3/31 twin ok 0/31 | {'h': 50, 'a': 7, 'deleted': 3, 'ð': 2, 'θ': 1, 'ə': 1, 'f': 1, 'v': 1}
seen-s1                q|k: n  434 marked  338 id(q)   27 both   27 | twin FA 3/73 twin ok 26/73 | {'p': 121, 'k': 113, 'deleted': 40, 'a': 32, 'q': 27, 'ɔ': 22, 't': 15, 'b': 10}
seen-s1                ðˤ|ð: n   68 marked   55 id(ð)   33 both   24 | twin FA 39/426 twin ok 101/426 | {'ð': 33, 'v': 6, 'ɔ': 5, 'd': 4, 'a': 4, 't': 3, 'l': 2, 'deleted': 2}
seen-s1                tˤ|t: n   38 marked   35 id(t)   32 both   30 | twin FA 1/58 twin ok 63/73 | {'t': 32, 'p': 2, 'a': 1, 'b': 1, 'deleted': 1, 'ɑː': 1}
qheldout               ħ|h: n   72 marked   70 id(ħ)    1 both    1 | twin FA 1/31 twin ok 5/31 | {'h': 46, 'deleted': 7, 'x': 7, 'ɛ': 4, 'ʌ': 2, 'a': 2, 'ħ': 1, 'ʃ': 1}
qheldout               q|k: n  434 marked   20 id(q)    0 both    0 | twin FA 1/73 twin ok 52/73 | {'k': 376, 't': 9, 'deleted': 7, 'ɡ': 6, 'iː': 5, 'p': 5, 'b': 3, 'e': 3}
qheldout               ðˤ|ð: n   68 marked   53 id(ð)   39 both   29 | twin FA 11/426 twin ok 111/426 | {'ð': 39, 'v': 5, 'ɔ': 4, 'l': 4, 'deleted': 3, 'ʊ': 2, 't': 2, 'z': 2}
qheldout               tˤ|t: n   38 marked   33 id(t)   31 both   27 | twin FA 1/58 twin ok 62/73 | {'t': 31, 'p': 2, 'n': 1, 'ɔ': 1, 'o': 1, 'd': 1, 'ʊ': 1}
END OF BUNDLE
