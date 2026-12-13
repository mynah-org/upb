You are an independent adversarial SCIENTIFIC reviewer. READ ONLY. Extra-high effort is intended: think about
mechanism and about the cheapest decisive experiment, not about wording.

System. A phoneme-conditioned flow-matching TTS backbone (Pocket-TTS class, frozen/unfrozen "joint" scope) takes
text conditioning from a STRUCTURED phonetic encoder ("hybrid_v3", upbn/encoder.py below): each segment = a core
(base symbol / feature bundle) + modifier lane (secondary articulations, e.g. pharyngealisation ˤ) + interaction,
then `front_norm` (LayerNorm), language FiLM, two context blocks, output norm. Goal of "Track C": COMPOSITIONAL
generalisation — produce a held-out combination (e.g. zˤ never heard, with z and other pharyngealised consonants
heard) — and causal understanding of base / modifier disentanglement. "Track S" (plain supervised training with
replay) is the provisional default for usable models and now ACQUIRES seen segments at 2,000 steps; it cannot by
itself say anything about held-out composition.

Evidence included below: (1) readout sections 13 and 15 (modifier strength sweep on audio: a THRESHOLD response;
marking and base identity trade against each other above the trained strength), (2) readout section 33 (CPU probe
on eleven trained checkpoints: the modifier term is ~1.75x the core's norm; a pharyngealised segment keeps
0.42-0.50 of its base's direction; the cosine is the SAME before and after front_norm; the seed that lost the
base is not distinguishable in this geometry), (3) the probe's code, (4) the encoder, (5) the sketch of an
architecture variant "V1 / hybrid_v4": h = front_norm(core + interaction) + mod_scale * (gate ⊙ modifier).
A fresh fact of today, not yet formally read: on existing plain arms the EMA weights (window ~110-220 steps,
restarted at the fork) generate ~35 % longer audio and hit the frame cap far more often than the raw weights of
the same checkpoint, on every panel.

Questions, most decision-relevant first:
1. Is the probe's reading right? "The share of the base direction is fixed by the ADDITION of a large modifier;
   front_norm is not the operative step." Check against the encoder code: what exactly does LayerNorm do to
   core+modifier here, is cosine-before == cosine-after an identity or an empirical fact, is "share of direction
   kept" the right quantity for what the context blocks and the backbone can recover (a linear readout could
   recover the base from an orthogonal component regardless of norm ratio)? What measurement would be the right
   one (e.g. linear decodability of base identity from the encoder output for marked vs plain tokens, on seen and
   held-out combinations), and can it be done on CPU with existing checkpoints?
2. Mechanism candidates for "held-out zˤ: marking arrives, base consonant is lost in one seed of three; trade-off
   above the trained strength": rank them (encoder geometry / FiLM and context blocks / backbone cross-attention
   or conditioning nonlinearity / data: the held-out combination's contexts / decoding artefact of the evaluator),
   each with the cheapest experiment that would discriminate it, using existing checkpoints where possible.
3. Variant V1: does the proposed form actually change what reaches the backbone (the context blocks and output
   norm come after it)? Failure modes (modifier starts small -> marks less; mod_scale runs away; LayerNorm
   placement), a better minimal variant if you see one (e.g. normalise core and modifier separately and
   concatenate / gate; orthogonalise the modifier against the core; bound mod_scale), and the smallest experiment
   that could REJECT V1 before the expensive matched parents (CPU geometry on an initialised + briefly trained
   encoder; re-initialising only the encoder front on the existing anchor: is that a valid test or does the
   backbone's adaptation to the old geometry confound it?).
4. Given one GPU for about 4 GPU-hours tonight, unattended, and 4 more tomorrow: what is the single most
   informative Track C experiment that (a) cannot be answered by plain supervised acquisition, (b) uses the
   existing trainer and checkpoints without new trainer code, (c) has a pre-registrable decision rule? Candidates:
   plain held-out composition (train plain 2,000 steps with zˤ rows excluded, then test zˤ: does plain supervision
   compose as well as the twin-term arms did — every existing holdout arm used the twin term), in 2 seeds; the
   same with {zˤ, sˤ} jointly held out; a strength sweep on a plain arm; hybrid vs flat encoder at equal plain
   data. Give the design (arms, seeds, panels, rule, predictions you would make) for your first choice, and say
   what it would change in the Track S / Track C allocation for each outcome.
5. What must not be claimed from the probe, from V1, or from your proposed experiment.
6. The EMA observation above: one paragraph — the most likely mechanisms (lag of a restarted average while the
   stop behaviour is still moving; averaging a noisy constant-rate trajectory; a tensor outside the average), and
   the cheapest test separating them with existing checkpoints.
Be concrete; numbers where you can; no praise. End with a ranked list of at most five actions.
