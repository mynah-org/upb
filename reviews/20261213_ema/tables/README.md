# Tables of the raw-against-EMA work (13 December)

- `stop_*_zx_summary_*.json`: STIT stop tables, zˤ panel, raw against EMA of one checkpoint (`experiments/nc1/stit_stop_summary.py`).
- `eos_*_zx_eos_*.json`: the stop-logit traces of the same generations against the measured end of speech
  (`experiments/nc1/eos_trace_summary.py`), with a sweep of LOWER stop thresholds computed from the traces (no
  generation). DESCRIPTIVE, made before the formal readout of section 14.1 and not part of its rules. What they
  show on five arms (146 sentences each): the stop logit while speech lasts is the same for raw and EMA weights
  (about −11.5); in the half second after the end of speech the EMA's logit rises less (maximum about −5.3 to −6.1
  against −3.7 to −5.1 for raw), so it crosses the generation's threshold (−1) later or not before the frame cap.
  At a threshold of −4, computed from the same traces: no generation of any of the ten systems would remain at
  the cap except 2 of `K0L-EMA`; 0 to 3 of 146 would stop more than two frames before the measured end of speech;
  trailing time 0.65-0.80 s for the raw weights of the constant-rate arms (real recordings: 0.65 s) and 1.06-1.41 s
  for their EMA. Whether an "early" stop cuts speech is NOT measured here (the end of speech is an energy estimate).
