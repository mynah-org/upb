Independent implementation review (read-only). Files in workspace:
eval_upb_native_pinned.py (original evaluator), eval_oracle_fork.py (fork
under review, diff it against the original), build_oracle_pack.py (blind
pack builder). Verify or refute each claim with file/line evidence:

1. PARITY: with --oracle-ks set, the baseline record/wav (stop at first EOS
   crossing) has kept latents identical to a normal run (same seed): check
   RNG consumption per step is unchanged by the fork, the firing step's
   latent is excluded exactly as in the original countdown==0 break, and
   the parity probe path never sees oracle_ks.
2. TRAJECTORY IDENTITY: oracle K outputs decode the SAME trajectory
   truncated first_cross+K frames (no re-generation, no re-seeding).
3. STOP SEMANTICS: first_cross index definition (0-based trace index vs
   kept count), countdown interaction when oracle off (bit-identical to
   original?), hit_max_frames semantics under oracle, edge cases
   (no crossing, crossing at cap, K beyond cap).
4. FRAME ACCOUNTING: records frames/oracle frames/wav durations consistent;
   effective_config records oracle_ks.
5. BLINDING (build_oracle_pack.py): side randomisation independent per
   comparison incl. duplicates, seed fixed and recorded, KEY.json never
   embedded in index.html, opaque file naming leaks no condition, missing
   inputs fail loudly (no silent pair drops).

Report: per-claim VERIFIED/REFUTED/UNVERIFIABLE with evidence, then any
additional defects found (severity + line), then a final verdict line:
SAFE-FOR-HUMAN-ORACLE-SCREEN or UNSAFE-TO-USE with the single most
important reason. Do not edit anything.
