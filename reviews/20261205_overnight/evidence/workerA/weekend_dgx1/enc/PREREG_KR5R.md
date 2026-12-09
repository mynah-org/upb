# KR5R — preservation of the REPLAY-ONLY realigned encoder (KR3) — pre-registered 2026-12-05 02:00 UTC, before any generation
Audit gap: KR3 (KR2 recipe, 800 steps, train_replay_only rows: realignment on multilingual replay only, teacher = merged K1) was trained
(2026-12-04 03:12 UTC run KR3-kab-realign-replayonly800-20261204T041244Z) and its Kabyle access read out in KR4r, but its preservation of
the 23 original languages was never measured (KR5 covered KR2 only; kab_preserve_an.py reports "kab+realign_replay vs base+upb" as NOT_RUN).
Job: kab_preserve.py + kab_preserve_an.py UNCHANGED (copy of jobs/kr_preserve.sh writing regression/night/KR5R_preserve.*), CLEAN
conditioning (data/eval_clean/clean), all calibrated-language rows (cs de en es fr it) + 12 per other language, seed 11, ENCODERS
realign = KR2 run, realign_replay = KR3 run; PAIRINGS base+table base+upb kab+table kab+realign kab+realign_replay.
Frozen rule (kab_preserve_an.py, unchanged): pooled calibrated paired PER delta vs base+upb: upper 95 % ≤ +.03 PRESERVED; lower > 0 and
mean > +.03 DEGRADED; else INCONCLUSIVE. Decision of record = "secondary: kab+realign_replay vs base+upb". kab+realign is regenerated in
the same process as a within-run check against KR5 (same items/seed: KR5 primary verdict expected to reproduce; a mismatch is reported as
a TECHNICAL finding, not a verdict change). Per-language cells (incl. it) reported; thin non-calibrated strata are EXPLORATORY.
Budget: ~30-40 GPU-min (rollover capacity, plan "readout / registered existing-asset replay"). CPU smoke: SMOKE=1 before queueing.
