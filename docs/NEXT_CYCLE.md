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
