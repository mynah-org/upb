# G2PMT duration decomposition - EXPLORATORY (yo, sw, am; OLD vs NEW, BASE reference)

Preregistered readout unchanged: DECISION FAIL (yo median NEW/OLD duration ratio .865 < .90).

The matched 2k-step adaptation from Mixed23 (trained on the OLD labels) measures the compatibility of the new labels with the existing backbone, not the absolute linguistic quality of the v2 tables. Shorter does not mean worse.

Instruments: stit.speech_bounds/0 energy ESTIMATES (986d853 vendored), the readout's own OmniASR hypotheses (orthographic),
the run's EOS logits; per-segment durations NOT MEASURED (no alignment). Intervals: sentence-cluster bootstrap 2,000, seed 20261204.

## Summary (EXPLORATORY; computed 2026-12-05 ~01:50 UTC; the preregistered FAIL stands)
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

## yo
| quantity | BASE | OLD | NEW | NEW - OLD [95 %] |
|---|---|---|---|---|
| total_s | 16.665 | 18.4917 | 14.8717 | -3.62 [-6.7583, -1.085] |
| speech_s | 12.0196 | 11.2121 | 11.5954 | 0.3833 [-0.6842, 1.4846] |
| lead_s | 0.1404 | 0.1946 | 0.1942 | -0.0004 [-0.0529, 0.0487] |
| trail_s | 4.505 | 7.085 | 3.0821 | -4.0029 [-6.8479, -1.8625] |
| pause_s | 2.3813 | 1.9733 | 2.2913 | 0.3179 [-0.3046, 1.1579] |
| del_start | 1.0417 | 1.1875 | 1.4792 | 0.2917 [-0.1458, 0.7083] |
| del_mid | 0.6458 | 0.9167 | 1.0208 | 0.1042 [-0.3125, 0.5208] |
| del_end | 0.9583 | 0.75 | 1.0417 | 0.2917 [-0.0417, 0.75] |
| words_after_last_ref | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |
| label_symbols | 141.375 | 141.375 | 136.125 | -5.25 [-7.2083, -3.4167] |
| label_phones | 94.4583 | 94.4583 | 92.375 | -2.0833 [-2.875, -1.25] |
| phones_per_s | 7.8811 | 8.383 | 8.0883 | -0.2947 [-0.8395, 0.2707] |
| cer | 0.1889 | 0.1855 | 0.182 | -0.0035 [-0.0359, 0.0251] |
| last reference word deleted (clips) | 0 | 0 | 0 | |
| >= 2 words after the last matched word (clips) | 0 | 0 | 0 | |
- NEW/OLD geometric-mean ratio of total_s: 0.8127 [0.6837, 0.9367] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of speech_s: 1.0166 [0.9327, 1.1025] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_phones: 0.9768 [0.9674, 0.9865] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_symbols: 0.9657 [0.9554, 0.9764] (n 48, 24 sentences)

## sw
| quantity | BASE | OLD | NEW | NEW - OLD [95 %] |
|---|---|---|---|---|
| total_s | 9.9517 | 10.695 | 10.8667 | 0.1717 [-0.89, 1.1883] |
| speech_s | 8.6708 | 8.8371 | 9.2246 | 0.3875 [-0.0929, 0.94] |
| lead_s | 0.3517 | 0.3979 | 0.2525 | -0.1454 [-0.315, -0.0221] |
| trail_s | 0.9292 | 1.46 | 1.3896 | -0.0704 [-1.0796, 0.6304] |
| pause_s | 2.3275 | 2.525 | 2.0129 | -0.5121 [-0.8258, -0.2204] |
| del_start | 3.0625 | 2.375 | 2.7917 | 0.4167 [-0.25, 1.2292] |
| del_mid | 2.7708 | 1.7292 | 2.0417 | 0.3125 [-0.5625, 1.1667] |
| del_end | 1.1042 | 0.7083 | 0.8958 | 0.1875 [-0.375, 0.8542] |
| words_after_last_ref | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |
| label_symbols | 116.5 | 116.5 | 116.7083 | 0.2083 [-0.125, 0.5417] |
| label_phones | 114.9167 | 114.9167 | 114.9167 | 0.0 [0.0, 0.0] |
| phones_per_s | 13.7942 | 13.8681 | 12.9164 | -0.9517 [-2.8523, 0.2554] |
| cer | 0.3276 | 0.2496 | 0.3115 | 0.0619 [0.0205, 0.1063] |
| last reference word deleted (clips) | 2 | 2 | 4 | |
| >= 2 words after the last matched word (clips) | 0 | 0 | 0 | |
- NEW/OLD geometric-mean ratio of total_s: 1.007 [0.9428, 1.0728] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of speech_s: 1.0476 [0.9803, 1.1397] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_phones: 1.0 [1.0, 1.0] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_symbols: 1.0025 [0.9989, 1.0063] (n 48, 24 sentences)

## am
| quantity | BASE | OLD | NEW | NEW - OLD [95 %] |
|---|---|---|---|---|
| total_s | 8.7217 | 8.7567 | 8.5933 | -0.1633 [-0.4017, 0.0783] |
| speech_s | 7.4679 | 7.7479 | 7.4937 | -0.2542 [-0.4292, -0.0971] |
| lead_s | 0.0692 | 0.0887 | 0.0862 | -0.0025 [-0.0271, 0.0208] |
| trail_s | 1.1846 | 0.92 | 1.0133 | 0.0933 [-0.0821, 0.315] |
| pause_s | 0.7338 | 0.7792 | 0.7229 | -0.0563 [-0.1533, 0.04] |
| del_start | 0.1042 | 0.25 | 0.4167 | 0.1667 [-0.1875, 0.7083] |
| del_mid | 0.3125 | 0.3333 | 0.2292 | -0.1042 [-0.2917, 0.0625] |
| del_end | 0.0833 | 0.1042 | 0.1667 | 0.0625 [-0.0625, 0.25] |
| words_after_last_ref | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |
| label_symbols | 136.2083 | 136.2083 | 136.3333 | 0.125 [0.0, 0.25] |
| label_phones | 125.7917 | 125.7917 | 125.7917 | 0.0 [0.0, 0.0] |
| phones_per_s | 16.9406 | 16.2605 | 16.8269 | 0.5664 [0.2851, 0.8814] |
| cer | 0.0917 | 0.1184 | 0.1527 | 0.0343 [0.0038, 0.0816] |
| last reference word deleted (clips) | 0 | 0 | 0 | |
| >= 2 words after the last matched word (clips) | 0 | 0 | 0 | |
- NEW/OLD geometric-mean ratio of total_s: 0.9859 [0.9593, 1.0161] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of speech_s: 0.9674 [0.9484, 0.9844] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_phones: 1.0 [1.0, 1.0] (n 48, 24 sentences)
- NEW/OLD geometric-mean ratio of label_symbols: 1.0008 [1.0, 1.0018] (n 48, 24 sentences)

