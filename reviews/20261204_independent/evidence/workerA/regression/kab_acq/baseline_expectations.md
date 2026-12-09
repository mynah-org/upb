# kab1 — baseline expectations (written BEFORE any training or generation, 2026-12-03)

Purpose: state, per target, what the backbone already has and therefore which outcome of the four arms would count as
ACCESS (the text table alone reaches the sound) and which as ACQUISITION (the backbone adapter is needed), so the
experiment can falsify it. No audio was generated for this note.

## What the backbone has (exposure atlas `regression/stit_integration/atlas/mixed23_atlas.json`, label counts)

| target (Kabyle letter) | Mixed23 label tokens | tokenizer (hf_v3) | nearest present phones in the labels |
|---|---|---|---|
| ħ (ḥ) | 0 (absent) | own token `ħ` (id 1221), never in a training label -> untrained row | h 328 891 (20 langs), x 65 227 (17), χ 81 (hi) |
| ʕ (ɛ) | 0 (absent) | own token `ʕ` (3977), untrained | ʔ 51 069 (am 87 %, ha), ʁ 65 314 (fr), ɣ 28 685 |
| tˤ sˤ zˤ ðˤ (ṭ ṣ ẓ ḍ) | 0 (absent; no phone with ˤ at all) | plain token + separate `ˤ` token (3970), `ˤ` untrained; no byte fallback | t s z ð (all present); velarised / "hard" consonants exist: ɫ 74 969 (tr, ru, ko), Russian plain-vs-palatalised series |
| rˤ (ṛ) | 0 | `r` + `ˤ` | r, ɾ |
| q (q) | 30 373, but 96 % Korean | `q` / `▁q` own tokens, trained | Korean labels use `q` inside words like `tɕoɾiqɛsoqto`, `pɐqwiʌ`: a G2P convention for a Korean dorsal stop, NOT a uvular — label presence does not mean the uvular sound is present (NOT VERIFIED acoustically) |
| χ (x) | 81 (Hindi only; thin) | own token `χ`, barely trained | x 65 227 |
| ʁ (ɣ) — control | 65 314 (fr 96 %, pt) | own token `ʁ`, trained | present |

## Predictions (falsifiable)

Readout = calibrated layer-12 probe (regression/kab_acq/probe_L12) on generated audio of held-out sentences and
speakers, compared with the same probe on the real recordings; only cells VALIDATED by `stit contrast-validate`
can support a claim, every other cell is INCONCLUSIVE.

1. **ʁ (positive control, present)**: table_only already produces the uvular fricative. If table_only FAILS on ʁ,
   the table arm or the readout is broken and no access/acquisition conclusion is drawn from this experiment.
2. **ħ and ʕ (absent, no near neighbour in place of articulation)**: prediction = ACQUISITION. table_only stays on
   the twin side (h / ʁ-like or ʔ-like), the adapter arm (lora + table) moves toward the real-speech score.
   Falsified if table_only reaches the real-speech level with the adapter not better (that would be ACCESS: some
   pharyngeal-like region exists in the frozen backbone without labels).
3. **Emphatics tˤ sˤ zˤ ðˤ (absent as labels, present as plain + an untrained modifier token)**: prediction =
   UNDECIDED in advance, both outcomes stated: ACCESS is plausible because the backbone has velarisation-like
   secondary articulation (ɫ, Russian hard consonants) and back vowels, which share the acoustic signature of
   pharyngealisation (F2 lowering on the neighbouring vowels); ACQUISITION if table_only cannot learn the `ˤ`
   row. Decision rule as for ħ.
4. **q (label present but a different sound)**: prediction = ACQUISITION or nothing: the trained `q` row points to a
   Korean velar realisation; if table_only already separates q from k as real Kabyle speech does, that is ACCESS
   of the place feature.
5. **χ (thin)**: prediction = ACCESS (x is close and abundant); the probe χ|ħ / ħ|χ separates place, not χ vs x.
6. **replay_only**: stays at the twin side for every target (no Kabyle rows); if it moves toward a target, the
   effect is not specific to the Kabyle data.

## What would count as what (per target, per cell)

- ACCESS: table_only reaches the target side (probe mean / rate above 0.5) within the real-speech interval, and the
  adapter arm is not significantly better.
- ACQUISITION: table_only does not, the adapter arm does (paired, held-out speakers and novel words separately).
- NOT ACQUIRED: neither arm leaves the replay_only level.
- INCONCLUSIVE: the probe cell is not validated on real speech, or too few tokens.

## Caveats stated in advance

- Only the spec target ħ (twin h) has dedicated plan roles (seen / novel word / twin); the other targets are read
  out on whatever planned rows contain them (token counts in plan.json audit `kab_rows_used_by_trainer`).
- The label of ḍ is ðˤ (all three cited descriptions), not dˤ as first proposed; its twin ð is a rule-derived label.
- Labels for spirantised b d g k t, tt / zz, and geminate w / y are rule-based and flagged; none is a target.
