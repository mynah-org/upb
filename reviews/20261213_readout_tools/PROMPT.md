You are an independent code reviewer. READ ONLY. New CPU readout code of commit 12875a8, already used once
(French paired table) and about to produce the tables of a pre-registered diagnostic (docs/SUPERVISED_TRACK.md
section 14.1, reading rules included below). Review for CORRECTNESS, most severe first, file:line:
1. experiments/nc1/paired_weights.py — pairing key (filename, j, symbol with the long mark stripped): can two
   tokens collide or fail to pair between a raw and an EMA generation of the same panel (same text, same seed)?
   Are the three outcomes exactly those of experiments/r9/next/joint_table.py (included)? Exact McNemar, pooled
   and sign computations; behaviour with missing scores, deleted tokens, an empty side; anything that could make
   a difference look smaller or larger than it is.
2. experiments/nc1/paired_recognition.py — item key, units (sentences across seeds), use of stit.paired.compare
   (included): is `kind="numeric", interval="boot"` the right call for a per-sentence error difference, is the
   binary frame-cap comparison right, what do "candidate / baseline" map to, per-item error = edits / ref_len vs
   the corpus-level rate.
3. experiments/nc1/readout_ema.sh — a worker-side chain that must never report DONE on a partial result and never
   hang forever: check every wait, every failure path, the quoting, `set -uo pipefail` interactions (grep -c with
   no match, `[[ ... ]] && ...` as last command of a function or loop), the arm lists against the two queue
   specifications (included), the paths preserve_score.sh writes (included) for ARM and NAME@GEN_DIR.
4. Tests: what would they not catch?
Classify BLOCKER / SHOULD FIX / NOTE. Verdict per file: GO / GO WITH FIXES / NO-GO. Brief.

