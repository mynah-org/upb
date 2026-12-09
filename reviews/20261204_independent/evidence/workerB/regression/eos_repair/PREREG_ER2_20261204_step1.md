# ER2 step 1 pre-registration (KC-4000 replay shortening): decomposition rule, written before running it
Analysis of EXISTING outputs only (PX-kab-eval-20261204T084213Z, STIT obs of the PX-kab gate); no generation.
Script and rule: er2_decompose.py (docstring = rule, sha in ER2_step1_sha256.txt). Models t4000, k2c4000 vs base, role eval_replay.
Decision use: TRUNCATION or TRAIL -> EOS arms (F, R on the KC t4000 backbone) are justified; RATE -> EOS is the wrong lever,
propose a duration / rate mechanism instead; MIXED -> report components, EOS arms only for the share in lead / trail / tail.
