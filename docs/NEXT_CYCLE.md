# Research cycle NC1 (Track R): plan, rules and amendments in the order they were written

> **Reading note (2026-12-13).** The first part below is the plan as PREPARED on 2026-12-12 morning and is kept as
> written: its statements about the budget (80 GPU-hours), the trainer (revision 5, stage `NC1`) and machine 2 are
> HISTORICAL. The cycle was then launched (section "Cycle NC1, LAUNCHED") and amended; its results are in the night
> readout, sections 28-29. Current trainer revision, stage, budget and what runs: `STATE.md`.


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

## Amendment of 12:50 UTC (after the independent review; still BEFORE any readout of the cycle)
Added arms and diagnostics, with their rules:
| arm / diagnostic | what | rule |
|---|---|---|
| A→B, encoder frozen (`ABE0`) | as A→B with the phonetic encoder's learning rate at 0 in the second stage | if A→B is FORGOTTEN / PARTIAL and ABE0 is RETAINED (rule 4): the loss is carried by the encoder; if ABE0 loses A as well: by the backbone. B's contrast in ABE0 is reported (the encoder already holds ħ's features). |
| A→replay only (`AR`) | 1,000 steps from A-only on parent-language replay, no donor rows, no twin term (only if the trainer's smoke accepts a donor share of 0) | A→B FORGOTTEN and AR RETAINED: interference by the second stage's Kabyle; both FORGOTTEN: drift by continuation; A→B RETAINED and AR FORGOTTEN: the second stage's pharyngeals propped A up (the reviewer's overlap confound). |
| encoder / backbone swap, seeds 2 and 3 of the {zˤ, sˤ} holdout | diagnostic files (`derive_chimera.py`), zˤ panel | control first: plain z decoded z ≥ 20 of 24 and plain ð, s not degraded against the two source arms, otherwise the swap is UNINTERPRETABLE (co-adapted halves). Then: the half whose origin in seed 2 gives judged-z ≤ 0.65 (seed 2: 0.52, seed 3: 0.59 — the two seeds are close by the calibrated rule and far by the greedy decode, 41 against 76 decoded z, so the greedy count is the one read here) carries the loss. |
| modifier strength 0.65 and 0.80 in seed 2 | pharyngeal vector scaled in a diagnostic copy (`derive_modscale.py`), zˤ panel | an operating point exists if "marked AND z" (greedy) reaches ≥ 60 of 150 at either strength (seed 1 at full strength: 80; seed 2: 25); otherwise the loss is not a matter of strength. |
Measured before the amendment (CPU, `reviews/20261212_nc1/`): the front-end of the encoder is the SAME in the three
seeds of the joint holdout — gate of the pharyngeal modifier on z 0.896 / 0.898 / 0.902, norm of the applied modifier
5.375 / 5.380 / 5.410, interaction change 0.05-0.06 (1 % of the modifier), one shared modifier direction for every
base. A norm overshoot or an interaction artefact at the lookup is therefore ruled out for seed 2; what remains is
the encoder's context layers or the backbone (the swap decides). In every hybrid arm the applied modifier (norm 5.3-
5.5) is LARGER than the base's core vector (2.6-3.6): a pharyngealised segment's vector is dominated by the shared
modifier, which puts a held-out zˤ close to the trained ðˤ — consistent with the reviewer's "absorbed features"
hypothesis and a candidate cause of base fragility (HYPOTHESIS).
Budget at 12:50 UTC: planned total of the cycle about 6.3 GPU-hours of the 11.0 available.

## Amendment of 14:22 UTC: second acquisition seed (written after the readouts of A, B, A→B, B→A; before any of the new arms)
First readouts (seed 20261209; joint zˤ = marked AND decoded z, of 150): A-only 110, B-only 5, A→B 89 (rule 4:
PARTIAL), B→A 116. The order difference (27) is larger than the spread of the seen seeds (18), but every new arm
has ONE seed — the limit stated above. Machine 2 finished its chain, so the four arms are repeated there with seed
20261210 (`A2`, `B2`, `A2B2`, `B2A2`; same recipe, same exclusions, same panels, stage `NC1`), about 1.4 GPU-hours.
Rules (the same thresholds, fixed here):
- Rules 1, 3, 4 are applied to the second seed as they stand.
- The ORDER EFFECT is REPLICATED if, in the second seed too, joint zˤ of B→A exceeds A→B by at least 18; NOT
  REPLICATED if the difference is below 18 or reversed. One seed against one is not a distribution: two seeds in the
  same direction make the effect a supported observation, not an estimate of its size.
- Capability B is NOT judged by these arms: rule 2 failed in the first seed (A-only, which never saw ħ, reaches
  recall − false alarm 0.70 against the 0.40 ceiling), so the ħ|h probe margin does not separate "has B" from "has
  not". B's numbers are reported, labelled UNSUPPORTED.

## Amendment of 15:10 UTC: diagnostic weight merge of A-only and B-only (owner's GO of 2026-12-12)
One isolated experiment, NOT a consolidation method; the sources are only read and the merged files are diagnostic
(`experiments/r9/next/derive_merge.py`: never continued, never released). Written before the merged files exist.
- **Files**: `MERGE100` = P + (A − P) + (B − P) and `MERGE050` = P + 0.5 · ((A − P) + (B − P)), raw and EMA
  weights, P = the anchor's EMA (what both arms started from), A = A-only, B = B-only (seed 20261209).
- **Measured on the weights** (CPU, stored beside each file): norm of each arm's change per group (encoder, each
  transformer layer, flow net), relative to the parent, and the cosine between the two changes.
- **Read**: the three Kabyle panels as every arm of the cycle, plus the parent-language preservation panel of the
  campaign (`panel_test8`, 12 rows per language, seeds 11 and 29, 188 generations; recognition on machine 1) for the
  two merges, A→B, B→A and the parent's and joint arm's existing readouts. About 0.4 GPU-hours.
- **Rules**: capability A by the thresholds of rule 4 (joint zˤ ≥ 100 present; within 18 of B-only's 5 absent;
  PARTIAL otherwise). Capability B is UNSUPPORTED (its probe margin failed rule 2): reported, never a verdict, so
  **no outcome of this experiment is a successful dual-capability consolidation**. Beside them: plain z decoded z
  (of 24), plain h decoded h (of 31), generations at the frame cap, phone error rate per calibrated parent language
  against the parent (a merge is DEGRADED on a language if its error rate exceeds the parent's by more than 0.05,
  the order of the parent's own confidence half-width at 24 utterances).
- **Predictions** (recorded before the readout): (i) the two arms' changes are strongly aligned (cosine above 0.5
  in most groups) because both learn the same new language from overlapping rows, so (ii) `MERGE100` overshoots the
  shared part and stops worse than either arm (more generations at the cap than A→B and B→A), and (iii)
  `MERGE050` halves A's own part and holds A only PARTIALLY. A failed prediction is recorded as such.

## Block C1 — does PLAIN supervision compose a held-out pair? Joint holdout {zˤ, sˤ}, two seeds (PRE-REGISTERED 2026-12-13, before anything is queued)
**Why this, now** (independent review of Track C, effort extra high: `reviews/20261213_trackc/`): every holdout arm
read so far was trained WITH the twin term. Track S now acquires SEEN segments with plain supervision at 2,000
steps (`K0L` / `K0Lb`: zˤ marked 121 / 111 of 150 and joint 108 / 92; sˤ marked 26 / 27 of 57 and joint 23 / 22,
when they are in the rows). Whether plain
supervision also COMPOSES a combination it never heard is not known, and it decides what Track C is for: if it
does, the twin term is not what produces composition and the track's question becomes the encoder (hybrid against
flat) and the backbone; if it does not, the twin term (or its targeted draws) is doing something plain training
does not. No new trainer code.
**Arms** (trainer of revision 6 as pinned, stage `R6P`; `K0L`'s recipe — `--scope joint --max-donor-rows 3000
--max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema`, 2,000 steps, saved at
1,000 and 2,000 — with **`--exclude-donor-segments zˤ,sˤ`**: 1,218 of 9,793 rows removed, the count the twin-term
joint holdout recorded; in revision 6 an unmarked item removes the segment at every length; the manifest holds no
second spelling of the modifier): `PXZS1` (seed 20261209, worker 1), `PXZS2` (seed 20261210, worker 2).
Partners that exist (twin term, 1,000 steps, three seeds, RAW weights, the same two panels; readout sections 16
and 22): held-out zˤ marked 104 / 108 / 121 of 150, decoded z 117 / 41 / 76, joint 80 / 25 / 65; held-out sˤ
marked 0.33 / 0.53 / 0.60, joint 18 of 57 in seed 1; the parent marks 38 and 8. Seen with plain supervision:
`K0L` / `K0Lb` above.
**Readouts — RAW weights are primary** (the partners are raw, and the EMA weights of the plain arms stop later:
`docs/SUPERVISED_TRACK.md` 14.2); the zˤ panel is also generated on EMA as a secondary line. At 2,000 steps: zˤ
panel (150 held-out tokens, 24 plain z; the same table reads the SEEN ðˤ — 27 tokens — and tˤ), sˤ panel (57
held-out, 45 plain s), the ħ / q sub-panel (seen), parent languages. At 1,000 steps (the partners' step count):
zˤ and sˤ panels. **Strength sweep** on the 2,000-step checkpoint (`derive_modscale.py`, row 22 =
pharyngealised; diagnostic files, removed after their generation): the pharyngealisation vector scaled by 0, 0.5,
0.75, 1.25, 1.5 on the zˤ panel, and by 1.5 on the sˤ panel. Evaluator revision pinned. About 2.6 GPU-hours per
seed as estimated (training 0.45).
**Gates, both seeds, at strength 1** (a failed gate makes the outcome below "not readable", it is not ignored):
G1 stopping — at most 8 of 146 zˤ-panel generations at the frame cap (`K0L` raw: 0); G2 plain twins — plain z
judged marked ≤ 5 of 24 and decoded z ≥ 20 of 24 (the gated tool's plan, `experiments/nc1/plan_n2.json` values),
plain s judged marked ≤ 4 of 45 and decoded s ≥ 36 of 45; G3 a SEEN new segment was acquired, on a VALIDATED cell of the probe — q judged marked ≥ 40 of the 109 scored
on the ħ / q sub-panel with plain k judged q ≤ 2 of 16 (parent 10; `K0` / `K0b` at 1,000 steps 27 / 29; `K0L` /
`K0Lb` 58 / 58; real speech 108; table `reviews/20261212_nc1/tables/c8_hx_*.json`). The seen ðˤ (27 tokens on the
zˤ panel's table: parent 4 marked, `K0L` 22, `K0Lb` 24, `c8_zx_*.json`) is reported beside it and decides
nothing: its pooled cell was rejected at calibration (`docs/evaluation.md`). G0 coverage — at every strength
used by an outcome, at least 0.9 of the target tokens and of the plain twins are scored (the tables' own
`target_scored / target_read`, `twin_scored / twin_read`), and the training record shows 1,218 rows removed.
**Outcomes** (L = lane effect = zˤ marked at strength 1 minus at strength 0; joint = marked AND decoded as the base;
counts are the two-seed MEAN unless said):
The outcomes are tried IN THIS ORDER and the first that holds is the outcome: NOT READABLE, A, C1, B, C2.
- **NOT READABLE**: a gate fails in a seed at strength 1 (stated with the gate); an outcome that uses strength
  1.25 or 1.5 also needs G0 and G1 at that strength.
- **A — plain supervision composes**: gates pass in both seeds; held-out zˤ joint ≥ 60 of 150 with L ≥ 60, and
  neither seed under 45; held-out sˤ joint ≥ 20 of 57.
- **B — it does not, although it learned a seen new segment**: zˤ joint < 30 at strength 1 AND at strength 1.5,
  AND sˤ joint < 12 at strength 1 and at 1.5 (two-seed means; L is reported, it does not trigger B).
- **C1 — it composes at a higher strength**: not A at strength 1, but at 1.25 or 1.5 zˤ joint ≥ 60 with decoded z
  ≥ 100 in both seeds.
- **C2 — in between or seed-split**: anything else with the gates passed (zˤ joint 30-59, or one seed under 45
  and one over 60, or zˤ and sˤ disagreeing).
**What follows, written now.** A → the next Track C block is the same holdout with the FLAT encoder under plain
supervision (hybrid against flat at equal plain data), and the twin term leaves the track's baselines. B → one
plain zˤ-only holdout (is the joint holdout the difficulty?) and a twin-term joint holdout TRAINED to 2,000
steps on these rows (the existing twin arms stop at 1,000); the track keeps the twin term as its object. C1 → a longer plain holdout (4,000
steps) and the flat arm swept the same way. C2 → a third seed before anything else. In every case the result is
two seeds of one parent, one language, an exploratory decode and a probe calibrated on these contrasts: it is
not a statement about composition in general, and "plain cannot compose" is not concluded if G3 fails or if
strength 1.5 recovers the pair.
**Matchedness, and what the comparison with the twin arms is.** Parent, scope, row caps, panels, evaluator and
raw weights are the same; steps (2,000 against 1,000), the twin term WITH its four targeted rows per step, and
the seeds are not. The comparison with the twin-term holdout is between two recipes as bundles on one parent and
language: it cannot say that the twin term is inert or necessary. The 1,000-step save inside a 2,000-step run is
not a matched 1,000-step run. The sweep scales the pharyngealisation vector for EVERY pharyngealised segment of a
sentence (the sweeps of readout 15 scaled one token): the two are compared in direction, not in size.
**Checked before queueing (13 December, both workers):** the anchor's SHA-256 is equal on both; the donor and
replay manifests are equal on both; by PARSED segments (base z or s with the pharyngealised feature, the encoder's
own parser) 1,218 donor rows hold one — spellings zˤ 787, sˤ 258, zˤː 137, sˤː 88 — and the revision-6 exclusion
removes all 1,218; the replay pool (11,412 rows, seven languages) holds none; the three panels have equal hashes
on both workers. The dev rows are not filtered and are not trained on.
**Readout.** Worker 1, `experiments/nc1/readout_arms.sh c1 …` with the arms `PXZS1`, `PXZS2`, their `-1k`,
`-M000`, `-M050`, `-M075`, `-M125`, `-M150` and `-EMA` arms (joint tables per panel; parent-language recognition
for `PXZS1`, `PXZS2`); verification before quoting: `reviews/20261213_trackc/MUSE_VERIFY.md`.
**Predictions, before any file exists** (the coordinator's; the reviewer's own, in its report, are close):
(i) both seeds pass G1-G3; (ii) at strength 1 plain marks the held-out zˤ LESS than the twin arms (55-95 of 150)
and keeps the base BETTER (decoded z ≥ 110 in both seeds — no seed loses the base as twin seed 2 did); joint
45-80; (iii) held-out sˤ joint 8-18; (iv) outcome C2 — prediction (iii) keeps sˤ under A's 20 — or C1 if (v) lifts zˤ joint to 60 with the base kept; (v) from strength 1 to 1.5 marking
rises by at least 15 tokens in both seeds and decoded z stays ≥ 95 (the twin arms lost the base there);
(vi) L ≥ 40 in both seeds: the marking comes through the modifier lane, not from the context.

### Block C1, amendment of 13 December: third and fourth seed queued before any C1 outcome is read
The outcome rules above name "a third seed before anything else" for outcome C2, which is also the outcome
predicted. Every earlier holdout result of this track turned on ONE seed (twin seed 2 lost the base). So the third
and fourth seed are queued now, before `PXZS1` / `PXZS2` are read, on worker 2: `PXZS3` (seed 20261211) and
`PXZS4` (seed 20261212) — the specification of `PXZS2` with only the seed and the arm name changed (same anchor,
rows, exclusion, steps, panels, sweep, evaluator pin; `reviews/20261213_night/specs/spec_w2_c1b.json`, 48 entries,
5.2 GPU-hours as estimated).
**How they are read** (amended after the pre-queue review, `reviews/20261213_night/`, BEFORE anything was
queued). The four seeds are exchangeable draws of one block.
1. The two-seed outcome of `PXZS1` / `PXZS2` is REPORTED exactly by the rules above, as registered. It is not the
   block's standing verdict once four seeds exist.
2. **The four-seed reading is the block's verdict.** Same gates and thresholds; means are four-seed means; "both
   seeds" and "neither seed" read as "all four seeds" and "no seed" (a stricter bar for A and C1, accepted);
   outcome C1 must hold at ONE strength (1.25 or 1.5) in all four seeds.
3. An entry that the execution audit does not VERIFY (an infrastructure failure) is re-run and decides nothing. A
   VERIFIED run that fails a gate G0-G3 makes the four-seed reading NOT READABLE, stated with the gate and the
   seed — whichever seed it is; there is no fallback to a passing subset.
4. **Follow-up of a four-seed C2** ("a third seed" no longer applies), by its cause: (a) zˤ joint 30-59 with the
   four seeds within 25 tokens → the matched partner the block lacks, a twin-term joint holdout trained to 2,000
   steps on these rows, then the flat encoder under plain supervision; (b) seed spread (a seed under 45 and a
   seed over 60) → no more seeds: the encoder / backbone swap between the highest and the lowest seed (the
   diagnostic of readout 28.4, existing tool) to locate the difference; (c) zˤ and sˤ disagreeing → a plain
   zˤ-only holdout. Outcomes A, B, C1 keep the follow-ups written above.
Prediction: the four seeds agree within 25 tokens on held-out zˤ joint, and none loses the base (decoded z ≥ 100
of 150 in all four). Workers: `PXZS1` ran on worker 1, the other three on worker 2 (same machine model and
software stack; anchor, manifests and panels hash-equal) — stated as a limit, not corrected for.

### Block C1 — two-seed reading as registered (13 December, tables `c1_*_20261213T123131Z.json` on worker 1; chain `c1.DONE`: every entry passed; RAW weights, exploratory decode; entries VERIFIED by the execution audit of 12:28 UTC)
| at strength 1, 2,000 steps | `PXZS1` | `PXZS2` | parent | real |
|---|---|---|---|---|
| held-out zˤ: marked / decoded z / JOINT (of 150, all scored) | 96 / 115 / **70** | 109 / 112 / **81** | 38 / 116 / 31 | 139 / 130 / 121 |
| plain z: judged marked / kept (of 24) | 0 / 23 | 0 / 24 | 5 / 18 | 1 / 24 |
| held-out sˤ: marked / JOINT (of 57) | 21 / **19** | 23 / **22** | 8 / 8 | 44 / 39 |
| plain s: judged marked / kept (of 45) | 1 / 37 | 1 / **33** | 6 / 35 | 1 / 40 |
| seen q judged marked (of 109) · plain k judged q (of 16) | 64 · 0 | 78 · 0 | — | — |
| zˤ-panel generations at the cap (of 146) | 0 | 5 | — | — |
| lane effect L (zˤ marked at strength 1 − at 0) | 96 − 5 = 91 | 109 − 5 = 104 | — | — |
| zˤ joint at strengths 0 / 0.5 / 0.75 / 1.25 / 1.5 | 5 / 15 / 39 / 77 / 30 | 5 / 22 / 50 / 36 / 10 | — | — |
| zˤ joint at 1,000 steps · on EMA at 2,000 | 63 · 78 | 71 · 83 | — | — |
Rows removed by the exclusion: 1,218 (training record). Coverage: every target and twin scored.
**Outcome by the registered rules: NOT READABLE.** Gate G2 fails in `PXZS2`: plain s decoded s 33 of 45 against the
registered minimum of 36. Every other gate passes in both seeds (G0, G1: 0 and 5 at the cap against 8; plain z; the
seen q, G3). The gate is not weakened and the outcome is not changed. For the record of what the failing gate is:
the untrained PARENT itself keeps 35 of 45 on this panel (real recordings 40), so the bar of 36 sits above the
level the arms start from — it was written from the plan's values, not from the parent's measurement.
**Stated beside it, deciding nothing**: the counts meet every threshold of outcome A — held-out zˤ joint mean 75.5
(≥ 60), neither seed under 45, L 91 and 104 (≥ 60), held-out sˤ joint mean 20.5 (≥ 20); both seeds keep the base
(decoded z 115 and 112; no seed loses it, unlike twin seed 2), with intact plain-z twins. Above strength 1 the base
is lost (joint 30 and 10 at 1.5). Predictions: (i) wrong on G2; (ii) marking in the predicted band in seed 1 and
above it in seed 2, base kept ≥ 110 in both: right; (iii) sˤ joint predicted 8-18: exceeded; (iv) outcome C2
predicted: not the outcome; (v) strength 1.5 predicted to add marking with the base kept: WRONG (the base is lost);
(vi) L ≥ 40: right.
**The four-seed verdict** (the block's standing verdict by the amendment) is not read yet: `PXZS3` / `PXZS4` are
being scored (chain `upb-c1b-readout`). Whether and how gate G2's plain-s bar may be re-based on the parent's
measured level is put to the scientific reviewer BEFORE those tables are opened; until its answer is reconciled the
registered gate stands.

### Block C1 — amendment of gate G2, written BEFORE the tables of `PXZS3` / `PXZS4` and of block C1-F are opened (13 December; scientific review `reviews/20261213_c1_gate/`)
**The defect.** G2's bars were taken from the plan's values without checking the parent on these panels. On the
untrained parent: plain s kept 35 of 45 (bar ≥ 36: the parent FAILS it), plain z kept 18 of 24 (bar ≥ 20: fails),
plain s judged marked 6 of 45 (bar ≤ 4: fails), plain z judged marked 5 of 24 (bar ≤ 5: no margin). A preservation
gate above the starting level asks for an improvement; with 45 tokens an arm with no degradation at all fails
"≥ 36" in more than half of the seeds. Only the plain-s bar failed in the open seeds because training happened to
improve the other three.
**What does NOT change.** The registered gates and the registered verdict: the two-seed outcome is NOT READABLE,
and the registered four-seed verdict is NOT READABLE as well (a VERIFIED seed failed a registered gate); the
pass / fail of `PXZS3` / `PXZS4` on the registered bars is reported with it.
**Amended G2 (parent-referenced; a SECOND verdict reported beside the registered one, labelled "post hoc for
seeds 1-2, fixed in advance for seeds 3-4"; the pair `PXZS3` / `PXZS4` is also stated alone, as the prospective
check):**
- preservation of a plain twin, per seed: kept ≥ parent − 5 of 45 for plain s (≥ 30) and ≥ parent − 3 of 24 for
  plain z (≥ 15), AND the exact one-sided McNemar test of a degradation against the parent on the same tokens does
  not reject at 0.05;
- four-seed mean kept ≥ parent − 2.5 for plain s (≥ 32.5) and ≥ parent − 1.5 for plain z (≥ 16.5);
- marking leakage, unchanged in form: plain s judged marked ≤ 4 of 45 and plain z judged marked ≤ 5 of 24 per seed
  (the arms must be at or under the registered bars even though the parent is not: a lost twin must not be a
  spilled modifier);
- G0, G1, G3 unchanged (G3 is an acquisition gate: being far above the parent is its point). The parent's own
  plain-k-judged-q count on the sub-panel is read and stated before G3's twin bar is applied.
- Block C1-F uses the same rule with the FLAT parent's measured levels on these panels, which are read and written
  here BEFORE its tables are opened.
The outcome thresholds (A, B, C1, C2) are untouched. A reading under the amended gate never replaces the
registered one in any summary: both are given.
**Next for this track, by the same review**: before any new training, calibrated identity re-scoring of the
generations that exist (`PXZS1-4`, then `PFZS1-2`, both parents, real speech) — every count above rests on the
exploratory greedy decode, including the 33 of 45 that failed the gate. A second hybrid parent or a 2,000-step
twin partner comes after that, by what the flat comparator shows.

### Block C1 — FOUR-SEED READING (13 December, 16:10 UTC; tables `c1b_*_20261213T145126Z.json` on worker 1, chain `c1b.DONE`; RAW weights, exploratory greedy decode)
Audit (worker 2, run with the block's prefix — the tool's default prefixes do NOT include `SA-c1b-`): the two
trainings and every strength-1 generation of `PXZS3` / `PXZS4` are VERIFIED (36 entries); the twelve generations of
the strength sweep are UNVERIFIED BY DESIGN (their derived weight files are removed after generation, so their
hash cannot be re-checked): the lane effect L and the sweep rest on those and are labelled so.
| at strength 1, 2,000 steps | `PXZS1` | `PXZS2` | `PXZS3` | `PXZS4` | parent | real |
|---|---|---|---|---|---|---|
| held-out zˤ JOINT (of 150) | 70 | 81 | 71 | 86 | 31 | 121 |
| held-out zˤ marked / decoded z | 96 / 115 | 109 / 112 | 96 / 117 | 119 / 110 | 38 / 116 | 139 / 130 |
| plain z marked / kept (of 24) | 0 / 23 | 0 / 24 | 0 / 24 | 0 / 22 | 5 / 18 | 1 / 24 |
| held-out sˤ JOINT (of 57) | 19 | 22 | 24 | 20 | 8 | 39 |
| plain s marked / kept (of 45) | 1 / 37 | 1 / **33** | 2 / 41 | 2 / 40 | 6 / 35 | 1 / 40 |
| seen q marked (of 109) · plain k judged q (of 16) | 64 · 0 | 78 · 0 | 57 · 0 | 70 · 0 | — | — |
| zˤ-panel generations at the cap (of 146) | 0 | 5 | 2 | 0 | — | — |
| lane effect L (marked at strength 1 − at 0) | 91 | 104 | 88 | 113 | — | — |
| zˤ joint at strength 1.25 / 1.5 | 77 / 30 | 36 / 10 | 52 / 10 | 16 / 3 | — | — |
| zˤ joint at 1,000 steps · on EMA at 2,000 | 63 · 78 | 71 · 83 | 61 · 81 | 92 · 82 | — | — |
Rows removed by the exclusion: 1,218 in every seed. Coverage complete in every seed.
**1. Registered four-seed verdict: NOT READABLE** — unchanged and not revised: `PXZS2` fails the registered gate G2
(plain s kept 33 against 36). `PXZS3` and `PXZS4` pass EVERY registered gate, plain s included (41 and 40).
**2. Verdict under the amended, parent-referenced gate (labelled: post hoc for seeds 1-2, fixed in advance for
seeds 3-4): the thresholds of OUTCOME A are met UNDER THE EXPLORATORY GREEDY DECODE — PROVISIONAL until three
things the amendment or the audit require exist (scientific review `reviews/20261213_c1_four_seed/`): the paired
token table of each seed's plain twins against the parent on verified identical tokens; the parent's own
plain-k-judged-q count; an auditable strength-0 run (the lane effect L rests on generations whose derived weights
were deleted).** Gate: plain s kept 37 / 33 / 41 / 40
(each ≥ 30; mean 37.75 ≥ 32.5), plain z kept 23 / 24 / 24 / 22 (each ≥ 15; mean ≥ 16.5), leakage 1 / 1 / 2 / 2 of
45 and 0 of 24; the one-sided test of a degradation against the parent cannot reject for any seed (the only seed
under the parent is `PXZS2`, by two tokens of 45: the smallest attainable p is 0.25) — the paired token table
against the parent is still to be written out. Outcome thresholds: zˤ joint mean 77.0 (≥ 60), no seed under 45
(minimum 70), L ≥ 60 in all four, sˤ joint mean 21.25 (≥ 20).
**3. A prospective replication check on the remaining queued pair** (`PXZS3`, `PXZS4`: queued before seeds 1-2 were
read, unopened when the gate was amended): every REGISTERED gate passes and outcome A's thresholds hold on the pair
— zˤ joint 71 and 86 (mean 78.5), L 88 and 113, sˤ joint 24 and 20 (mean 22). **It is SUBORDINATE to the four-seed
reading and is not a confirmatory verdict**: the block's own amendment says the four-seed reading is the verdict
and forbids falling back to a passing subset, and the pair was singled out only after seed 2 had failed a gate
(CORRECTED after the scientific review: the first version of this paragraph called it "the cleanest statement"
and "untouched rules" — an overreach). It inherits the exploratory decode and the unaudited L.
**What the four seeds add**: the result does not turn on a seed (zˤ joint 70-86; the twin-term arms ranged 25-80);
no seed loses the base (decoded z 110-117 of 150; parent 116); switching the modifier vector off removes the mark
in every seed (5-8 of 150); above strength 1 the base is lost in every seed — the working point is narrow; at
1,000 steps the joint count is already 61-92. Predictions of the amendment: the four seeds agree within 25 tokens
(16: right); none loses the base (right).
**Mechanistic reading of the strength sweep (from the review; HYPOTHESIS)**: at strength 0 the mark falls BELOW the
untrained parent (5-8 against 38 of 150): training removed the mark the parent gave from context, and routes it
through the modifier vector; the response is graded up to strength 1; above it the seeds fall off in the order of
their strength-1 marking (the seed that marks most, `PXZS4`, loses the base first): the modifier direction is not
orthogonal to the base's identity and the working point is a narrow maximum whose position differs by seed.
**The one reading that separates "the vector carries the feature" from "a context-conditioned variant of z"**:
write the modifier on the plain z of sentences that have no emphatic (the block's 24 plain-z twins, or the
injection panel of readout 15) and generate with the EXISTING `PXZS1-4` checkpoints and the parent: if the mark
appears at about the held-out rate with z kept, the vector is sufficient outside the emphatic's own contexts.
Generation only; to be pre-registered with its thresholds before it is run.
**What it does not show** (unchanged limits): an exploratory decode (calibrated re-scoring is the next step and no
follow-up is decided before it); one parent; one language and one pair; a probe that marks a quarter of the
held-out tokens on the untrained parent; the sweep's entries are unverifiable by design. Whether the hybrid
encoder is needed (block C1-F) and whether a second parent does it (block C1-P2) are running.

## Block C1-F — the plain joint holdout with the FLAT encoder (PRE-REGISTERED 13 December, before any outcome of block C1 is read; nothing of it exists)
**Why now.** Block C1's written follow-ups name "the same holdout with the flat encoder under plain supervision"
for outcome A, for outcome C1 (swept) and for a four-seed C2 of cause (a): it is the comparator that says whether
whatever plain supervision does for a held-out pair needs the hybrid encoder. It needs no C1 result to be
specified, and worker 2 has no other reviewed Track C work for the night. Under outcome B (no composition) it is
reported as the flat reference of a negative result and decides nothing.
**Arms**: `PFZS1` (seed 20261209), `PFZS2` (seed 20261210), worker 2 — block C1's recipe exactly (`--scope joint
--max-donor-rows 3000 --max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema
--exclude-donor-segments zˤ,sˤ`, 2,000 steps, saved at 1,000 and 2,000, stage `R6P`) from the flat control
anchor **W2-FLAT** step 8,000 (sha256 `43d28723…`, `docs/MODEL_REGISTRY.md`) instead of W2-HYBRID. A 6-step
smoke of the same recipe runs first and the trainings depend on it (the standalone runner has not trained a flat
parent before: if it refuses, the block stops there and nothing is concluded). No strength sweep: the flat
encoder has no modifier vector. Panels, RAW primary as in C1: zˤ, sˤ, ħ / q at 2,000; zˤ, sˤ at 1,000; parent
languages; zˤ on EMA. `reviews/20261213_night/specs/spec_w2_c1f.json`, 17 entries, about 2 h measured.
**Gates** (block C1's G0-G3 at strength 1, same thresholds, each seed): coverage ≥ 0.9 AND the training record
shows 1,218 donor rows removed; at most 8 of 146 zˤ-panel
generations at the cap; plain z judged marked ≤ 5 of 24 and decoded z ≥ 20 of 24, plain s ≤ 4 of 45 and ≥ 36 of
45; the seen q ≥ 40 of 109 with plain k judged q ≤ 2 of 16. A failed gate in a VERIFIED run makes the block NOT
READABLE, stated with the gate (a flat parent that does not acquire the seen q is itself a result about the
recipe, not about composition).
**Reading (fixed now).** Held-out zˤ joint (marked AND decoded z, of 150) and sˤ joint (of 57), two-seed means,
beside block C1's hybrid means on the same panels (four seeds by C1's amendment; its two-seed outcome beside them):
precedence: NOT READABLE is checked first, then the three readings. The 1,000-step panels, the EMA panel and the
parent languages are diagnostic: they trigger no gate and do not alter the 2,000-step RAW reading. sˤ joint is
reported beside every reading and is DESCRIPTIVE here (C1's sˤ thresholds are not mirrored: the readings below
rest on zˤ; a zˤ / sˤ disagreement is named, not classified).
- **FLAT COMPOSES TOO**: zˤ joint ≥ 60 with neither seed under 45 — then block C1's outcome A or C1, if it
  holds, is not a property of the hybrid encoder.
- **FLAT DOES NOT**: zˤ joint < 30 in both seeds — then a hybrid result of 60 or more is tied to the W2-HYBRID
  PARENT (one parent per architecture: not yet an architecture-level claim). Against C1's outcome C1 (hybrid
  composing only at strength 1.25 or 1.5) the comparison is unequal: the flat encoder has no such knob, and C1's
  line "the flat arm swept the same way" cannot be carried out.
- **IN BETWEEN**: anything else; reported, no architectural statement.
The hybrid − flat difference is read only when both blocks pass their gates; each architecture has ONE parent, so
parent-to-parent variance is not estimated (stated with every use). Earlier evidence of the same contrast with the
twin term: flat 7 / 26 / 17 joint against hybrid 80 / 25 / 65 (three seeds, 1,000 steps).
The contrast is flat against hybrid UNDER THE HYBRID-TUNED 2,000-step plain recipe (EMA fork, RAW readout), not
best flat against best hybrid: a flat parent may need other steps to generalise even when it acquires the seen q.
**Prediction**: flat passes the gates and the seen q; held-out zˤ joint 10-35 (FLAT DOES NOT or IN BETWEEN); the
flat arm marks the held-out pair in under 40 of 150.

## Block C1 extensions for the night of 13 December (PRE-REGISTERED before the tables of `PXZS3` / `PXZS4`, of block C1-F and of anything below are opened; nothing below exists)
Both extensions reuse block C1's recipe, panels, evaluator pin and the AMENDED parent-referenced gate G2 (each
parent's own levels on these panels are read and written here before its arms' tables are opened); the registered
gates are reported beside the amended ones wherever both exist. No strength sweep in either (the flat encoder has
no modifier vector; for parent 2 the sweep is not needed to answer the question asked).
**(a) Flat encoder, seeds 3 and 4** — `PFZS3` (seed 20261211), `PFZS4` (seed 20261212), worker 2, block C1-F's
specification with only the seed changed. Why: the hybrid block has four seeds and the flat comparator two; the
hybrid − flat reading would compare a four-seed mean with a two-seed mean. Reading: block C1-F's three readings on
the FOUR-seed flat mean, "neither seed" read as "no seed"; the two-seed reading of C1-F is stated first, as
registered.
**(b) Block C1-P2: a second hybrid parent** — `PYZS1` (seed 20261209), `PYZS2` (seed 20261210), worker 2, block
C1's recipe from the independent hybrid parent **W2-HYBRID-P2** step 8,000 (sha256 `d6dd111c…`, copied from worker 1
and hash-checked before queueing) after a 6-step smoke. Why: every C1 result is seeds of ONE parent; this is the
only inexpensive estimate of parent-to-parent variation for the hybrid architecture. Reading (fixed now), on
held-out zˤ joint at strength 1, 2,000 steps, RAW, gates first:
- **REPLICATES ON A SECOND PARENT**: gates pass in both seeds, zˤ joint two-seed mean ≥ 60 with neither seed
  under 45, lane evidence not required (no sweep) — then "plain supervision produces the held-out pair" is a
  property of two independently trained hybrid parents (still one architecture, one language, one decode).
- **DOES NOT REPLICATE**: zˤ joint < 30 in both seeds with gates passed — the parent-1 result is parent-specific.
- **IN BETWEEN / NOT READABLE**: anything else / a failed gate in a VERIFIED run; stated with the numbers.
sˤ joint is reported beside each, descriptive. Earlier evidence on parent 2 (twin term, zˤ only held out, one
seed): marked 0.78, joint 90 of 150.
**Amended after the pre-queue review (`reviews/20261213_night/RECONCILIATION.md`, fourth part), before queueing:**
- (a) four flat seeds: FLAT DOES NOT = zˤ joint < 30 in ALL FOUR seeds; the four-seed reading under the amended
  gate is the one used for the hybrid − flat contrast (the two-seed registered reading is stated first); a seed
  that fails a gate makes the four-seed reading NOT READABLE — no falling back to two seeds; the amended gate's
  four-seed mean clause applies with the flat parent's levels; the un-referenced leakage bars stay (if the flat
  parent itself is above them, that is written when its levels are logged). `PFZS3` / `PFZS4` depend on the flat
  smoke of block C1-F.
- (b) parent 2: NOT READABLE (a failed gate in either VERIFIED seed) is checked first, then the three readings.
  The amended, parent-referenced gate is PRIMARY here (it is prospective for this block), per seed only — the
  four-seed mean clause does not apply to two seeds; the fixed bars are reported beside it. Parent 2's own levels
  on these panels are logged before its arms' tables are opened, with a check that it is not degraded against
  parent 1. **REPLICATES / DOES NOT REPLICATE are statements at strength 1 and hold only if block C1's own outcome
  is A**; if C1's outcome is C1 (composition only above strength 1) a sweep on the saved `PYZS` checkpoints is
  required before any non-replication is claimed; if it is B, block C1-P2 is a second-parent negative reference.
  Parent 2 was trained with parent 1's recipe and data (another seed; `docs/MODEL_REGISTRY.md`) and already did
  well on a twin-term holdout: a vetted parent, not a blind draw.
- Both: every checkpoint and audio file is kept; **no follow-up decision is taken from the greedy tables of (a) or
  (b) before the calibrated re-scoring of the existing generations is done and its thresholds are written.**
**Order of work stays as the scientific review set it**: the calibrated identity re-scoring of the existing
generations comes first on the CPU; these GPU runs only make sure the audio exists when it is done.
**Predictions**: (a) the two extra flat seeds fall in the same reading as the first two; (b) parent 2 REPLICATES
(joint 60-90 in both seeds).
`reviews/20261213_night/specs/spec_w2_c1x.json` (33 entries, about 4.5 h measured).

## Probe P2 — is the base linearly recoverable inside the encoder, and does the seed that lost it differ? (CPU; expectations written 2026-12-13 before the first run)
Tool `experiments/r9/next/encoder_context_probe.py` (readout section 33.1 says why the first probe measured the
wrong quantity). On the zˤ and sˤ panels' real sentences, with the Kabyle language set, per layer of the encoder:
a ridge classifier of the base trained on PLAIN tokens, read on the pharyngealised ones — as they are and with the
shared modifier direction removed (direction taken from the OTHER pharyngealised segments) — the parallelogram
error of each pharyngealised segment, and the same reading at the encoder's output with the modifier scaled.
Checkpoints: the joint-holdout arms of the twin term (three seeds; seed 2 lost the base on audio: decoded z 41 of
150 against 117 and 76), the seen arm, the plain arms `K0L` / `K0Lb`, and the plain holdout arms of block C1
when they exist. Raw weights.
**What each result would say** (the review's ranking put the backbone first): (a) the held-out zˤ's base is
recovered at the output in all three seeds at about the level of the SEEN pharyngealised segments, seed 2
included → the encoder delivers the base and the loss on audio is downstream (backbone): no encoder variant is
motivated by the base loss; (b) seed 2 alone is lower by 0.2 or more at the language modulation or in the context
blocks → the encoder's later layers are implicated in that seed and the modulation re-learned per run is the
first suspect; (c) the held-out segment is lower than the seen ones in EVERY seed, also with the direction
removed → the modifier does not act on the held-out base as on the seen ones inside the encoder (a failure of
composition in the encoder itself); (d) the output reading falls steeply between two strengths → the threshold
seen on audio has an encoder component. **Expectation**: (a), with the projected reading above 0.9 for held-out zˤ
in all three seeds and no cliff in the sweep below strength 1.5. One linear readout on about 200 sentences: an
upper bound on what a linear reader can use, not what the backbone uses; nothing here is acoustic.

## Variant V1 — pre-normalised core with a residual modifier (pre-registration SKETCH, 2026-12-12; not implemented, not funded yet)
**13 December: NOT pursued as written** — readout section 33.1 (independent review: the layers after the front
restore a fixed radius, the interaction term reads the modifier bits, two changes at once; the probe behind the
sketch measured the wrong quantity). Kept as a record. An encoder change is reconsidered only after the
measurements listed there.
**Why**: in every trained hybrid checkpoint read (anchor, second parent, seen arm, three holdout seeds, the joint
holdout, A-only, two plain arms) the modifier term is about 1.75 times the core's norm and a pharyngealised segment
keeps 0.42-0.50 of its plain base's direction when it enters the context blocks; the share falls steadily with
modifier strength (readout section 33; `reviews/20261212_nc1/tables/front_norm_probe_all.json`). That is the
direction of the trade-off measured on audio between marking and base identity. The same probe does NOT explain why
one acquisition seed lost the base and two did not, and nothing in it is acoustic.
**Variant** (a new encoder ARCHITECTURE VERSION — `hybrid_v4` — never a migration of an existing checkpoint; the
current architecture and every anchor stay as they are):
`h = front_norm(core + interaction) + mod_scale · (gate ⊙ modifier)`, the modifier initialised small (a standard
deviation to be chosen so that the modifier term starts at a stated fraction of the normalised core's norm, e.g.
0.25) and `mod_scale` learned. To be checked on CPU BEFORE any GPU run, with the probe above on an initialised and a
briefly trained `hybrid_v4`: (a) the base share at strength 1 and its curve over strength; (b) what the language
FiLM, the two context blocks and the output normalisation do to a vector that is no longer normalised after the
modifier is added — the variant must change the geometry that reaches the backbone, not only the front; (c) the
interaction term's contribution, which today is small (norm 0.13-0.24 against a core of 3).
**Comparison**: `hybrid_v4` against `hybrid_v3`, matched parents (same pool, steps, seed), then the joint holdout
{zˤ, sˤ} on three acquisition seeds each. **Measures**: JOINT identity with its gates (coverage, twin false alarm,
twin preservation), decoded base, marking, and the strength sweep on audio — not marking alone.
**Predictions to be written with numbers before the run**: (i) the decoded base of held-out zˤ at the trained
strength is higher in `hybrid_v4` in at least two seeds of three; (ii) the base no longer falls between strength
1.0 and 1.5; (iii) marking at strength 1 is not lower by more than a stated margin (a modifier that starts small
may simply mark less: that is the failure mode). **What would reject it**: no gain in decoded base at equal
marking, or a gain bought by lower marking only.
**Cost**: matched parents are the expensive part (the 8,000-step parents of the campaign); a cheaper first test
re-initialises only the encoder front on the existing anchor — to be decided with the budget, after the CPU checks.
