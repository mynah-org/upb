# Kabyle admission screen — readouts (append-only)

Tool: `experiments/r9/acq/acq_table.py` (read-only). Probes decide only in validated cells (q|k, sˤ|s, zˤ|z, ħ|h,
ħ|χ, ʕ|ħ); tˤ|t, ðˤ|ð and ʕ|ʁ are REJECTED by calibration and are not read. Values: rate judged marked on the
marked phone / on its plain twin, in-donor, held-out speakers, 400 generated items, cfg 2, raw weights of the
parent. Real-speech reference of the same scorer: q|k .97/.00, sˤ|s .78/.07, zˤ|z .95/.04, ħ|h 1.00/.08,
ħ|χ 1.00/.03, ʕ|ħ 1.00/.04.

## 2026-12-09 20:20 UTC — first 1,000-step arms (MEASURED)

| arm | q\|k | sˤ\|s (n 9) | zˤ\|z (n 19) | ħ\|h (plain n 13) | ħ\|χ | ʕ\|ħ | preserve PER (8 lang.) | caps /188 |
|---|---|---|---|---|---|---|---|---|
| FLAT-P (parent)        | .15/.03 | .44/.15 | .47/.24 | .83/.61 | .70/.59 | .97/.51 | .315 | 8 |
| FLAT-A0 (replay only)  | .06/.00 | .44/.18 | .21/.26 | .87/.31 | .66/.62 | .97/.38 | .324 | 16 |
| FLAT-A1 (encoder only) | .11/.00 | .22/.06 | .16/.11 | .57/.31 | .93/.82 | .97/.26 | .310 | 7 |
| FLAT-A2 (selective)    | .07/.00 | .44/.07 | .53/.17 | .81/.46 | .89/.65 | 1.00/.13 | .318 | 7 |
| HYBRID-P (parent)      | .14/.00 | .33/.09 | .10/.26 | .74/.31 | .89/.79 | .98/.45 | .308 | 34 |
| HYBRID-A0 (replay only)| .06/.00 | .00/.11 | .10/.17 | .81/.31 | .74/.62 | .98/.34 | .333 | 25 |

Host reuse, usable cells (q|k 32 pairs, zˤ|z 21 pairs), host voice and Kabyle voice: d within [-.06, +.16] in
every arm, every interval touching 0 except FLAT-P q|k host (+.16 [.03, .28], a parent that never saw Kabyle:
a false-alarm level of the probe on generated audio, not reuse).

Readings:
- q|k is NOT acquired by 1,000 steps of the selective scope in the flat arm (.07 against .97 on real speech),
  with a probe that separates perfectly on real speech. Donor dev flow loss was still falling (.271 -> .241).
- ʕ|ħ: the marked rate was already at ceiling in the parent; what moved is the plain twin's false alarm
  (.51 -> .13 in A2; .38 with replay only, .26 with the encoder only). The parent's "ʕ" result is therefore not
  evidence of a pharyngeal: without the twin it would have been read as acquired before training.
- ħ|h and ħ|χ: plain twins are judged marked at .3 - .8 in every arm: no specificity; not acquisition.
- Checkpoint-to-checkpoint noise is large in the small cells (replay only moves ħ|h plain from .61 to .31).
- Preservation: no arm crosses the harm margin on PER (+.05). FLAT-A0 doubles the caps (8 -> 16; rw 5, sw 6),
  under the +.05 cap margin (16/188 = .085 vs .043: +.043); recorded, see `EOS_INVESTIGATION.md`.
- The hybrid parent caps 34/188 on this panel with raw weights (flat: 8), spread over all languages (en 9/24).
- Nothing here separates hybrid_v3 from flat_v2 yet: the hybrid acquisition arm A2 has not been read
  (its chain lost 55 minutes to a power cut on its worker; the A1 readout is being regenerated).

Follow-up queued (`acq/queue_acq_dose.py`): A2L = A2 unchanged for 4,000 steps, read at 2,000 and 4,000, both
parents. The pre-registered arms A2K ... A6 stay queued unchanged; their comparisons are with A2 at equal dose.
