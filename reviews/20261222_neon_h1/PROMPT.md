Independent scientific consultation (read-only; do not edit, execute,
launch jobs, access credentials, or grant any GO). You are co-investigator
for one night of autonomous research on UPB (Universal Phonetic Backbone).
Only ONE GPU worker (dgx1) is available to UPB tonight; the other (dgx2)
is reserved for an independent project and must not be used for UPB loads.
Budget remaining is ample but the design must be economical and sequential.

CONTEXT (all evidence in the inlined files, in order):
1. TF_V3_ANALYSIS.md — paired differential just completed: EOS head fires
   after Tend-trim+silence far more than after 0.5*Tend+silence (pv 51%/48%
   vs 1%, discordant 38v0/36v0; delta-logit ~+10 at k=3, CIs exclude 0).
   Preregistered branch A1 taken: completion-contingent response, so H8-lite
   (auxiliary countdown head) is excluded pending new evidence. H1 audit:
   replay pool trailing silence p90 1.0s vs Arabic donor 0.15s.
2. EOS_LOSS_AUDIT.md — _eos_loss label construction audited: no lost EOS
   positive (collate terminal slot); falsified as a mechanism.
3. A3_READOUT_RECEIPT.md — Track C LOPO steering: verdict INCONCLUSIVE
   (C1 median +0.212 vs clean gap +3.43, below 25% floor 0.86; C9 exact 0;
   C3 wrong-delta +1.25 and C12 k=2 +1.34 descriptive medians exceed C1).
4. GATE0B_RECEIPT.md — anchored prefill transplant Gate-0b: L12 creation
   +1.15 pooled vs clean gap +3.43; distant +0.04, wrong-modifier -0.36.
5. excerpt_60.md / excerpt_62.md — Arabic dose + enlarged q panel:
   /q/ recall enlarged parent 0.042 -> D3a@3000 0.446, D3b 0.502; dose
   +0.103 [+0.023,+0.190]; PT-context +.056 inconclusive. EOS pathology:
   PV late 0.42-0.47 inherited all doses; PT premature 0.24-0.32 from 1k.
6. excerpt_64.md + excerpt_64c.md — TF v1/v2/v3 preregistrations and the
   sec.64c branch rule (A1/A2/B) under which TF v3 was run.
7. tf_eos.py — the teacher-forced wrapper (v3 helpers: trim/silence; hook
   feeds pre-encoded GT latents step by step, EOS silenced, exact logits
   recorded). The pause/stretch probe must extend THIS tool.

QUESTIONS — answer each with concrete design choices, numbers where the
evidence supports them, and explicit falsifiers. Classify claims as
measured facts vs hypotheses. End with a ranked tonight-plan (next 3
experiments on one GPU, cheapest discriminating first) and what NOT to run.

Q1 (H1 intervention). Design the speech-bounds trimming experiment:
- Which pools to trim (Arabic donor? replay pools? both?) and how to verify
  bounds accuracy / terminal phonetic-content preservation with existing
  STIT instruments before training.
- Parent checkpoint and dose for a screen (continue from D3a@3000? fresh
  step from PAR23?), and the matched control that separates target-quality
  effects from exposure/duration confounds (e.g. trim-only vs duration-
  matched untrimmed, or silence-replaced vs silence-removed variants).
- Donor/replay ratio in seconds and frames before/after trimming; how to
  keep retention attribution clean.
- Primary EOS endpoints (PV late, PT premature, silent-tail duration
  distribution, caps, repetition) + retention duals + Arabic /q/ guard;
  decision rule for promoting H1 to a full continuation vs abandoning.
- Risks: bounds errors eating terminal phones, distribution shift,
  shortening changing effective dose.

Q2 (pause/stretch anti-leakage probe). Design the discriminating TF probe
to separate: (i) open-loop elapsed/remaining timer, (ii) closed-loop
response to actual phonetic progress, (iii) residual-content representation,
(iv) acoustic-end/silence cues. Manipulations must be implementable in
tf_eos.py by transforming the pre-encoded GT latent stream. For each
manipulation give the predicted firing-frame/logit pattern under each
mechanism, the exact endpoint (alignment to manipulated vs original Tend),
and leakage/alignment controls (frame-repeat vs silence vs noise insertion;
insertion position; total-length confounds). Pick the minimal cell set
that discriminates, with cell costs in items x arms.

Q3 (Track C after A3 INCONCLUSIVE). Why might Gate-0b's positive causal
signal (+1.15 pooled, matched donor transplant) fail to appear as an A3
LOPO-steering effect (+0.21 median, floor 0.86)? Consider estimand
(pooled-token vs per-pair median), intervention mismatch (transplant vs
estimated direction), alignment, saturation, downstream propagation, and
the C3/C12 descriptive inversions. Recommend ONE next discriminating
experiment for tonight (generation/scoring only, no training unless cheap
and justified), with controls (identity alpha=0, distant span, wrong
modifier, KV-bypass where applicable), dose-response and bidirectionality
checks, and the decision rule that would count as progress vs closure of
this line. Do not propose merely repeating A3 with different alpha.

Q4 (routing). Given A1 + H1 audit, is H8-lite correctly excluded, and what
evidence tonight would legitimately reopen it? Any other high-value
diagnostic on the single available GPU before committing to training?
