# B20A — B20 (encoder access on the actual B11 backbone) run on worker A — pre-registered 2026-12-05 ~02:20 UTC, before any GPU use

Owner/coordinator directive 01:40 UTC: run B20 on worker A (the KR2/U3 realignment recipe lives here) instead of porting it; copy
worker B's prerequisites with a sha manifest. Variant = the plan's B11 pairing ("if the shared parent is ineligible, run the exact B11
pairing using run/ta3 train, corrected data/ta2_realign construction and disjoint ta3_x eval"). Worker B's B40 shared parent is not
decided and this run does not depend on it. Worker B's own B20 slot is not replaced by this record (coordinator to dedupe).

Inputs (VERIFIED): from worker B, sha256-verified on A (weekend/b20/from_B/SHA256_on_B.txt, 9/9): B11 delta_004000 (+json; arm lora,
step 4000, base 08d0698a), run/ta3/{train,eval,plan,spec}, run/ta3_x/{eval,plan,spec}. 1,333 Tamil wav files missing on A copied
B -> A with rsync (no delete), sha-verified (AUDIO_SHA256_on_B.txt, all OK). Teacher = merged B11 (mk_kab_merged.py, CPU forward
equivalence PASS, merged sha 5fcce1d9..., delta sha a65b2fed...).

Data (b20_build.py, audit weekend/b20/data/audit.json): Tamil arm = the 3,447 Tamil rows of run/ta3/train + the 2,300 mls23 replay rows
of the ta2_realign rule; dev = 60 ta3 eval Tamil rows + mls23 dev. Matched replay-only control = the same 2,300 replay rows + 3,447
further replay rows (equal rows, 5,747). Frames: control +11.4 % over the Tamil arm. The plan's +-5 % is NOT attainable with equal rows
from the replay pools on worker A (mls23 rows are long; best window including B11's own corrected replay rows) -> stated deviation;
the control is reported as "replay-only, more frames". ta3_x eval speakers / files: 0 overlap with any training row.

Training (2 arms, KR2/U3 recipe unchanged, via a20_realign.sh): train_cpe_distill.py, contextual_factorized, init released UPB-23
seed1, 800 steps, batch 8, LR 3e-4, warm-up 100, d_enc 256, language dropout .4, layers 4,12, w z/layer/flow/EOS 1/.5/.25/.1,
feature v1, stress attach, max 20 s, prompt 5 s, seed 20261201: B20A-enc-ta (Tamil arm), B20A-enc-ctl (replay-only control).

Evaluation (b20_access.py = ta_upb.py with the B11 backbone and ta3_x items): B11 + {table, released S1, realign_ta,
realign_replay}, roles seen-word / novel-word / twin up to 40 items each, seeds 11/12; Tamil SSL L12 probes (ssl_probe_score.py
unchanged, regression/ta_acq/ssl_probe_v2); preservation.py voice_cos against the real recordings; readout b20_an.py.

Decision (B20 rule): PASS for scoped restored access iff on the primary eligible cell(s) (ɻ|r if eligible, else every USABLE cell with
n >= 20) lower95(d_R - d_S1) > 0, lower95(d_R - d_table) >= -.10, upper95(fa_R - fa_table) <= +.05, clip / EOS clean (max-frame and
<=3-frame rates <= table + .02) and voice clean (voice_cos drop <= .02). FAIL if refuted (upper95(d_R - d_S1) <= 0) or a confirmed
specificity / clip cost. INCONCLUSIVE otherwise (any unmeasured check). R - C (replay-only control) is the mechanistic reading.
Not covered here (worker B): Polish / F-divergent stress cases, 24 replay families with the frozen PRESERVE gate, listening.
Budget (rollover, after A31R, before A10F): 2 x ~12 GPU-min + ~15 GPU-min generation.
