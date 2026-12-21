# EOS mechanism next-step design (2026-12-21, pre-Neon)

Evidence (official diagnose estimand, all arms EOS_PATHOLOGY):
- PV late-stop: parent .500 → D3A .474@1000 → .441@2000 → .424@3000;
  D3B@3000 .421; B3b .360; R1 .393. Item-persistent (67–79% across
  generations, CPU analyses); bias cure falsified ([−4,+4] logit
  shift cannot cure); late=fast speech, early=slow.
- PT premature-stop: parent .174 → D3A .318@1000 → .238@2000 →
  .280@3000; R1 .250; D3B@3000 .250; B3b .304. Present from step
  1000, both seeds, roughly dose-flat after induction.
- Duration prior: AR donor mean 3.71 s vs PT panel 14.05 s
  (measured in eos_cpu audit); late/early correlates with speech
  rate, not content per se.
- §61.3 target-end-truth (trim targets at content end) did NOT
  fire (B3b PV late .360 < .40 condition) and mechanistically
  targets late-stop, not PT premature.

## Candidate discriminating steps (ordered by cost)

E1. CPU (0 GPU-h, existing dumps): premature/late rate by
    target-duration bucket and by donor-dose checkpoint, on
    D3A@1000/2000/3000 + R1 + B3B dumps. Discriminates
    duration-prior shift vs content-triggered stop.
E2. CPU (0 GPU-h): EOS-logit trajectory at premature stops from
    dump traces — sharp drop (head misfire) vs gradual decay
    (state drift)? Decides head-refit vs prevention.
E3. Rollout-state EOS head refit (diagnostic): linear head refit
    on frozen backbone states from AR rollouts (dumps carry
    traces); if refit separates premature stops, the backbone
    state retains the information and the head is the locus.
E4. Prevention training variants (GPU, only after E1–E3):
    duration-matched replay weighting for PT (long-utterance
    oversample), or EOS-countdown conditioning. Each as isolated
    arm vs D3a recipe, PV+PT diagnose endpoints.
E5. Upstream comparison: Kyutai pocket-tts EOS handling
    (frames_after_eos, countdown) vs UPB fine-tuned head drift.

Question for Neon #19: order E1–E5, what would falsify the
duration-prior hypothesis, and is a head-refit diagnostic (E3)
worth GPU time before any prevention arm?
