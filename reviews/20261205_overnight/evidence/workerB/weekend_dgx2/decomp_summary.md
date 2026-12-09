## Summary (EXPLORATORY; computed 2026-12-05 ~02:20 UTC; the preregistered FAIL stands)
- yo: the total-duration shortfall of NEW (geometric-mean NEW/OLD .81 [.68,.94]; mean -3.6 s [-6.8,-1.1]) is carried by the
  trailing silence: OLD trails 7.1 s on average, NEW 3.1 s, BASE 4.5 s (NEW - OLD -4.0 s [-6.8,-1.9]). Effective speech
  (speech_bounds start..end) is unchanged: NEW/OLD 1.017 [.93,1.10]; lead, internal pauses, phones per second of speech,
  CER (-.004 [-.036,.025]) and recogniser word deletions by position (start / middle / end, CIs include 0) do not move;
  no clip loses its last reference word, none continues past the text. The NEW labels are 2.3 % shorter in phones
  (.977 [.967,.987]; 3.4 % in symbols), e.g. word-final nasal vowel instead of vowel + ŋ, ɟ for d͡ʒ: a shorter output is
  expected from that, not a defect. Reading (exploratory): the preregistered duration bound fired on a silence-tail
  difference (the OLD arm stops later) rather than on lost speech; the rule measures total seconds from the wav header.
- sw: labels differ in every sentence but have equal phone counts; speech +.39 s [-.09,.94], internal pauses -.51 s
  [-.83,-.22], CER +.062 [.021,.106] (worse), deletions slightly up (CIs include 0), last reference word deleted 4 vs 2 clips.
- am: 16 / 24 sentences have identical OLD / NEW labels; speech -.25 s [-.43,-.10] with a higher phone rate (+.57 /s
  [.29,.88]) and CER +.034 [.004,.082]: a speaking-rate / content effect on mostly identical labels, i.e. an effect of
  the NEW training (other languages' labels / shared table rows), not of the am eval labels.
- Framing: the matched 2k-step adaptation from Mixed23 (trained on the OLD labels) measures the compatibility of the new
  labels with the existing backbone, not the absolute linguistic quality of the v2 tables. Shorter does not mean worse.
- Limits: energy speech bounds are ESTIMATES (not validated against recogniser end times on these outputs); OmniASR text is
  orthographic (yo diacritics stripped before word alignment); per-segment durations NOT MEASURED (no alignment); one
  training seed; 24 sentences x 2 seeds per language.

