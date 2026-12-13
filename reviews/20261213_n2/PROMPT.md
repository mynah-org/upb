You are an independent adversarial SCIENTIFIC reviewer of an experiment design. READ ONLY. Commit under review: beecfd5.

Context. A phoneme-conditioned TTS model (anchor "G1" = W2-HYBRID step 8,000, 7 parent languages) acquires Kabyle
(new segments: pharyngealised consonants "A" e.g. zˤ sˤ; uvular q and pharyngeal ħ "B"). Two tracks: Track S =
plain supervised flow training with replay (provisional default); Track C/R = a contrastive "twin" objective
(revision 5, then revision 6 with a detached twin) and sequential retention. Measured so far, RAW weights, mostly
one seed (two for the plain 2,000-step recipe): docs/SUPERVISED_TRACK.md sections 12-14 and
reviews/20261211_evening/NIGHT_READOUT.md sections 30-35 (read 30.4, 31.4, 34, 35 in particular).
A raw-against-EMA diagnostic on existing checkpoints is running now (section 14.1); its result is not known.

Under review: docs/SUPERVISED_TRACK.md section 16, "Block N2: exposure and plain sequential retention" — four new
training arms (AB0, K0X, K0W, T6L), about 9 GPU-hours of a remaining ~48, to be queued today so that both GPUs
work tonight. The recipes of the partner arms (as queued):
- K0  : --scope joint --max-donor-rows 3000 --max-replay-rows 3000 --flow-batch-multiplier 4 --seed 20261209 --twin-weight 0 --parent-weights ema            (1,000 steps, from the anchor)
- K0L : same, --steps 2000;  K0Lb: same, --seed 20261210 --steps 2000
- A   : from the anchor, --twin-weight 1.0 --exclude-donor-segments 'ħ,ʕ' --twin-pairs 'q:k,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r' (revision 5 twin, 1,000 steps)
- AB  : from A (raw), --twin-weight 1.0 --exclude-donor-segments 'ðˤ,tˤ,rˤ,zˤ,sˤ' --twin-pairs 'q:k,ħ:h' --parent-weights raw --allow-existing-language (revision 5)
- AB6n: as AB plus --twin-detach --twin-frame-frac 0.25;  AB6: AB6n plus --retain-pairs 'z:zˤ,s:sˤ' --retain-weight 1
- B6d : from the anchor, B's rows, --twin-weight 1.0 --twin-pairs 'q:k,ħ:h' --twin-detach --twin-frame-frac 0.25
Trainer options: upbn/acquire3.py (argparse near the top). Default --twin-pairs = q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r.

Answer, most important first, with file/section evidence:
1. For EACH of the four arms: is it the most informative use of its GPU time for the stated question? Is its
   partner comparison actually matched (rows, steps, seed, parent weights, exclusions, twin pairs, learning rate,
   EMA)? Name every confound. In particular: AB0's parent A was trained WITH the revision-5 twin term — does that
   make "plain second stage" uninterpretable, and would a fully plain chain (plain A, then plain B) be needed
   instead of or in addition? T6L uses all default twin pairs with no exclusions while B6d / AB6n used q:k,ħ:h on
   B's rows — is T6L the right "equal exposure" arm?
2. Are the rules decidable and the thresholds defensible (the 18-token margin, d' + 0.5, the K0X same-seed
   replication check at step 2,000 — is bitwise or near replication expected when the step count argument changes
   e.g. through a learning-rate schedule or the save schedule)? What result patterns leave the question open?
3. Are the predictions falsifiable and written so that they cannot be rescued afterwards?
4. What is missing that would change the decision between Track S and Track C at similar cost (e.g. a second seed
   of one arm instead of a fourth arm; a held-out composition test; the targeted-draw arm)? If you had to cut to
   three arms or reorder, which and why?
5. Anything that must NOT be concluded from this block.
6. Should the block wait for the raw-against-EMA result, or can it run tonight with readouts on raw weights and
   EMA partners added afterwards from the same checkpoints (checkpoints are kept)?
Classify each point BLOCKER (fix before queueing) / SHOULD FIX / NOTE. End with a verdict: GO / GO WITH FIXES /
NO-GO, and the exact changes you require. Brief and concrete; no praise.
