You are an independent scientific co-investigator reviewing UPB (a compact
shared phonetic backbone TTS lineage built on Pocket-TTS/Mimi latents).
Read-only review: do not propose editing files or running commands; judge
the documents below. Confirm the END OF INPUT marker and the file count in
your first line. Separate measured facts from hypotheses. End with a clear
verdict per question (Q1-Q4) and one overall verdict.

Context facts (measured, verified by the coordinator):
- Tamil retroflex stop screen: donor recall .880/.940/.991 at 100/250/500
  steps vs FS0 control .350/.316/.368 (JOINT_CALIBRATED cell, frozen REAL
  thresholds, h8 backbone features on generated audio; permutation null PASS).
- The Tamil screen builder cloned the ka screen entries and never replaced
  the replay manifest: the pool inherited is the zero-Arabic pool
  (3,021 rows, 0 AR) that a prior ka run (KAEJ1) degraded Arabic with
  (dose-dependent, FS0 0.000); the AR-protected pool (+360 AR rows) was
  built for KAEJ2AR2 from that lesson. Worker census pending.
- Plasticity matrix DE->ES (500 steps, 2 seeds): L4 full fine-tune ES
  .0889/.0890 DE .1113/.1202; L3 selective-freeze ES .0881/.0922,
  DE .1060/.0978 (paired vs L4: ES -0.0026/+0.0056, DE -0.0040/-0.0209);
  L1 encoder-only ES .1287/.1281 (insufficient both seeds) with best DE
  retention .0835/.0843. Code audit: encoder trains in all scopes;
  backbone LR 1e-5, encoder LR 2e-4 (AdamW, wd 0, per-group clip 1.0);
  L3 freezes layers 1-12 + flow_net, trains layers 0,13-23 + out_eos.
  Adoption gates (prescribed): ES noninferiority +0.015 AND DE superiority
  (point <= -0.015, paired CI-hi < 0) both seeds, hitmax veto. DE
  superiority met in 1/2 seeds only.
- Domain shift (PT, Mimi latents, broad classes): RT->RT AUC .868,
  RT->GENflow .446 (inversions), RT->GENmimi .511, GENmimi->GENmimi .527.
  Residual-content probe (backbone taps, teacher-forced): primary matched
  AUC 1.000 but no lift over acoustic Z ceiling (0.928); margins fail.

Q1 (Tamil transfer): The design separates acquisition-from-zero, reuse of
Hindi-carried capability (Hindi-only training arm A3, zero Tamil rows),
contextual adaptation, and compositional transfer (host/context holdouts),
with a parent zero-shot cell (A0) currently missing. Is this the minimal
discriminating design? What confounders remain (cognate overlap, single
prompt voice history, selection effects)? Is the Hindi-arm interpretation
sound given the parent already contains Hindi anchor training?

Q2 (zero-AR inheritance): Given builder-proved zero-AR replay for the
Tamil screen from an AR-bearing parent, how should the retention panel be
ordered and gated? Should TAMIL1 checkpoints be treated as research-only
until AR retention is measured? Any further consequence for the fast
acquisition claim (100-step .880) itself?

Q3 (plasticity): Under AdamW with per-group clipping, freezing cannot
change per-parameter step size on shared parameters, only total
displacement. Proposed discriminating arm: L4 with backbone LR scaled by
the measured update-norm ratio alpha (L4-LRA), same dose/seeds, decision
rule pre-registered. Is this the right minimal control, or is there a
cleaner one (e.g. matching total displacement post-hoc via interpolation)?
What would falsify "selective freezing helps" here?

Q4 (EOS/domain-shift): E1 trains the residual head on free-running
captures (deployment domain) vs TF-carried arm; E2 repeats RT->GEN
transfer in backbone L12 space vs Mimi latents on identical items. Tamil
GEN readouts already transfer in backbone h8 space at frozen REAL
thresholds while Mimi latents are near-chance. Is the
representation-space hypothesis the right reading, and are E1/E2 the
experiments that decide it? What alternative explanation survives?

Keep answers decisive but proportionate: adopt / revise / reject per
question with the single most important correction each.

=== FILE 1: tamil/TAMIL_TRANSFER.md ===
