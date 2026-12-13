You are an independent reviewer. READ ONLY. Verification before queueing, fresh session; the workspace is an export
of the repository at the commit under review.
Under review: docs/NEXT_CYCLE.md, section "Block C1 — does PLAIN supervision compose a held-out pair?" and the two
queue specifications reviews/20261213_trackc/specs/spec_w1_c1.json, spec_w2_c1.json. The design follows
reviews/20261213_trackc/NEON.md (section 4). Baselines: reviews/20261211_evening/NIGHT_READOUT.md sections 16, 22
(twin-term joint holdout) and 34 (plain arms with the segments seen). Runner: experiments/nc1/run.sh,
experiments/nc1/entries.py, standalone/run_train.sh, standalone/guards.sh, upbn/acquire3.py (exclusion near line
467), experiments/r9/next/derive_modscale.py, standalone/validation/cleanup.py, experiments/nc1/analyze.sh,
experiments/r9/next/joint_table.py.
Check, concretely (file:line), most severe first:
1. Will every entry run as intended? Arguments of each step against run.sh's usage; the launcher's guards
   (standalone/guards.sh: forbidden or abbreviated options, the default donor receipt, `--save-every`,
   `--exclude-donor-segments zˤ,sˤ` — parsed as two segments; does the comma inside one argument survive
   entries.py's quoting and the queue command); dependencies; `modscale` at scale 0 and the file name
   `chimera.pt`; `cleanup` after the generations (does it remove anything a later step or the scoring needs, e.g.
   audio, or the 2,000-step checkpoint of the training arm?); arm directory names; the `-EMA` arm with its
   variable; panels per worker; the evaluator revision argument position for each step.
2. Is the holdout clean: can a row holding zˤ or sˤ at any length, stressed or doubled, reach training under the
   revision-6 exclusion as it is in upbn/acquire3.py (state exactly what an unmarked item removes)? Do the replay
   pool and the dev set matter?
3. The rules: are the four outcomes exhaustive and exclusive given the gates; is every quantity in them produced
   by the readouts listed (e.g. is the SEEN ðˤ really read on the zˤ panel's table by analyze.sh; is "decoded z"
   available per strength; plain s on the sˤ panel); thresholds against the baselines quoted (are the quoted
   numbers the ones in the readout sections); anything undecidable; any prediction that cannot fail.
4. Matchedness to the twin-term partners (1,000 steps, twin term, seed) — what cannot be concluded.
Verdict: GO / GO WITH FIXES (exact list, each marked "before queueing" or "before readout") / NO-GO. Brief.
