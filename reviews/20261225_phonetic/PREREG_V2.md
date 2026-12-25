# Georgian ejective screen v2 — downgraded preregistration (FROZEN 2026-12-25 night)

Supersedes PREREG_DRAFT for execution scope only. Original §9 gates remain
recorded: §9.1 STOP stands for the PER-leg design; this v2 is the separate
recognizer-independent local-contrast screen Neon Q2(b) allowed, with
downgraded claim ceiling. No gate is retroactively weakened.

## Scope and claim ceiling (binding)

- Claim ceiling: MARKING-LEVEL labial (pʼ) + velar (kʼ) ejective separation
  in generated audio, measured by the domain-adapted probe (below);
  coronal (tʼ) EXPLORATORY only (codec-tier measurer below gates).
- Zero-shot composition (H3) DEFERRED: with lab+vel both trained, no
  held-out place remains with a validated measurer. H3 is not read out.
- No utterance-PER claims (pinned recognizer has no ejective tokens;
  collapse-PER ka 0.583 recorded). No language-acquisition claim.
- Speaker status PROVISIONAL (sentence-disjoint; gender+split pseudo-speakers).
- IPA labels: deterministic Mkhedruli letter route, NOT MIT-frontend output.
- Modifier factorization verified: hybrid_v3 has gated modifier lane;
  ʼ -> 'ejective' modifier (phonetics_v2 SPACING_MODIFIERS). Hull exposure
  to the modifier = affricates tsʼ/tʃʼ only (73 tokens).

## Measurer (frozen before training)

CTC-localized SSL probe, per place, domain-adapted recipes:
- lab + cor: positives = RT EJ tokens; negatives = RT ASP/VOI + TTS-PT plain.
  (probe_domain_v1: lab AUC .900 rec .53 FA_TTS .02; cor AUC .902 rec .72
  FA_RTASP .11 -> cor exploratory)
- vel: positives = real+RT EJ; negatives same. (v2: AUC .978 rec .82
  FA_RTASP .042 FA_TTS 0)
Thresholds dev-calibrated (FA_RTASP<=.05, FA_TTS<=.10) frozen from
validation artifacts BEFORE readout. Readout panels: ka dev rows
(local contrast pairs) with (a) Georgian gender-mate prompts and
(b) PT host prompts (voice-independence leg); minimal-pair IPA toggle
(pʼ<->pʰ, kʼ<->kʰ same prompt/text frame) as IPA-control leg.

## Training contract (matched to D3a recipe)

- Parent: SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt (D3a@3000), EMA.
- Trainer: acquire3 via experiments/nc1/run.sh, UPB_GATE_STAGE=VELDIST8,
  scope joint, donor-share 0.25, twin-weight 0, anchor-vel 1.0,
  anchor-eos 0.01, flow-batch-multiplier 4, seed 23, steps 1000,
  save-every 100,250,500,1000 (constant LR as parent; dose reads are
  checkpoints along one trajectory, LR-schedule caveat recorded).
- Donor: staging-ka1/ka_donor.jsonl (461 train rows, qʼ-free utterance-level,
  natural EJ:ASP:VOI ratio; census tʼ766 pʼ377 kʼ374). Dev: ka_dev.jsonl (389).
- Replay: staging-step4/replay_pvdeespt_trim.jsonl, languages
  en,it,hi,xh,yo,sw,cs,de,es,pt, max-replay-rows 4000 (identical to D3a).
- Control: FS0-analog replay-only (--donor-share 0) to 1000 steps, same
  saves/seed/parent (continuation-drift control at every dose).
- Envelope: ~1.3 GPU-h/run est. (D3a-calibrated), cap 6 GPU-h charged total
  for TRAIN+FS0+readouts. Budget guard COMPLETE required before queueing.

## Readouts and gates (per dose 100/250/500/1000, paired vs parent + FS0)

- H1 primary (lab, vel each own gate): recall_EJ >= .40 OR Δrecall vs
  zero-shot/FS0 >= +.30 (CI-lo >= +.20), FA_RTASP <= .05 pt (CI-up <= .15),
  FA_TTSplain twin <= .10, AUC >= .85. Speaker... sentence-cluster
  bootstrap CIs; alignment coverage + Manski bounds reported.
- H2 retention: DE/ES/PT/AR/PV panels vs parent (dual-bulk conjunctive as
  registered §56-62 forms); AR q|k + ʕ|ħ legs included.
- EOS guardrail at each dose: premature-proxy/late/cap on standard panels;
  breach at 500 -> STOP-harm (no extension, no seed 2).
- Replay-stop FA leg: generated ES/PT plain [p t k] + DE [pʰ tʰ kʰ] FA at
  every dose (retroactive interference check, Neon2 Q2.3).
- STOP-flat: AUC Δ(250->500) and Δ(500->1000) <= .05 with recall <.20 ->
  close dose line, generation-gap negative for tested dose.
- Falsifiers: FS0 matches donor (continuation effect); FA_TTS explodes
  with AUC flat (marking shortcut); IPA-toggle null (prompt copying).

## Interpretation table

| outcome | reading |
|---|---|
| H1 PASS lab+vel, H2 PASS | glottalic modifier acquired on trained places at marking level; promotion-candidate DESIGN requires 2nd seed + clean-EOS path (screen promotes nothing) |
| H1 PASS, FA_TTS FAIL | marking without discrimination in generation domain; close |
| H1 FAIL flat | generation gap for fast laryngeal contrast at this dose/recipe; codec-ceiling check next, no blind escalation |
| H2 FAIL with H1 PASS | acquisition-retention tradeoff; route to replay/distillation work |
| EOS breach | STOP-harm; EOS track owns |

## Explicit non-goals

No HF publication, no stable claim, no PER claim, no H3 claim, no
coronal confirmatory claim. Second seed (11) only on H1+H2 PASS.
