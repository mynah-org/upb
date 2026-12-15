# Target/prompt audio audit — human-listening cases

Status: `EXPLORATORY`. This is a CPU-only energy audit of existing audio. It
does not provide calibrated VAD, forced alignment, ASR, phoneme completion or
an EOS ground truth.

## Receipt

- Helper: `experiments/prosody/stage0_audio.py`
- Local and deployed SHA-256: `d53212567e32078b0a33b067b9e85da15e84aaa02d604573ea39810a03b06322`
- Instrument: 20 ms RMS frames, threshold `max(5% peak RMS, 1e-4)`.
- Target audit: 127 rows, 0 invalid, run independently for A0, A1 and G1 EMA;
  the target manifests/audio are the same, so the resulting JSON hashes are
  intentionally identical (`2de9598c0bb41bf023fefc68086de664bcbee0020363fab92ddc4bb43bc4fa4a`).
- Prompt audit: the three prompt files selected from the A1 manifest,
  `PROMPT_AUDIO_A1_3ITEMS_20261215.json`, SHA-256
  `b122700ce2210d04db4cbf53d3895341b6dd42a0f474a6ea6605be0fa69c2064`.

## Human-listening cases

The following values are the input-side target measurements from the shared
human references. `active_s_est` is the first-to-last above-threshold span,
not voiced duration; `internal_pause_s_est` is the sum of threshold gaps of at
least 40 ms.

| item | total | active span | leading | internal pause | trailing |
|---|---:|---:|---:|---:|---:|
| `cs__10360961202165515166` | 7.12 s | 6.64 s | 0.00 s | 2.66 s | 0.48 s |
| `it__1725_1298_000029` | 11.74 s | 10.84 s | 0.40 s | 1.90 s | 0.50 s |
| `it__1725_1298_000067` | 11.83 s | 11.08 s | 0.36 s | 2.40 s | 0.39 s |

The prompt measurements are distinct:

| item | prompt total | active span | leading | internal pause | trailing | prompt relation |
|---|---:|---:|---:|---:|---:|---|
| `cs__10360961202165515166` | 4.10 s | 1.90 s | 2.20 s | 0.24 s | 0.00 s | self-split prompt; manifest prompt duration 4.1 s |
| `it__1725_1298_000029` | 10.73 s | 10.34 s | 0.32 s | 2.40 s | 0.07 s | independent speaker-mate prompt |
| `it__1725_1298_000067` | 11.74 s | 10.84 s | 0.40 s | 1.90 s | 0.50 s | independent speaker-mate prompt |

The Czech prompt's 2.20 s leading low-energy span is a property of the prompt
file/split and must not be interpreted as target trailing silence. The Italian
prompts are not the corresponding target files: `000029` uses a different
prompt recording and `000067` uses the `000029` prompt recording. This gives a
small, useful prompt/target separation, but not a causal prompt intervention.

## Existing generated readout, same items

These are the previously saved STIT energy estimates, reproduced here only to
make the comparison explicit. They are not calibrated VAD or forced-alignment
measurements.

| item | arm | total | active span | max internal pause | trailing | cap |
|---|---|---:|---:|---:|---:|---|
| cs case | G1 EMA | 19.20 s | 3.98 s | 0.08 s | 14.84 s | yes |
| cs case | A0 | 10.56 s | 3.90 s | 0.10 s | 6.22 s | no |
| cs case | A1 | 10.56 s | 3.64 s | 0.44 s | 5.80 s | no |
| it `000029` | G1 EMA | 9.68 s | 9.42 s | 0.08 s | 0.06 s | no |
| it `000029` | A0 | 8.88 s | 8.58 s | 0.08 s | 0.08 s | no |
| it `000029` | A1 | 9.04 s | 8.86 s | 0.06 s | 0.08 s | no |
| it `000067` | G1 EMA | 10.56 s | 10.38 s | 0.04 s | 0.08 s | no |
| it `000067` | A0 | 10.56 s | 10.44 s | 0.02 s | 0.08 s | no |
| it `000067` | A1 | 11.84 s | 11.72 s | 0.04 s | 0.06 s | no |

## Interpretation

1. The `cs` result is a real improvement in stopping/cap behavior relative to
   G1 in these saved outputs: A0 and A1 do not hit the 19.2 s cap. It is not
   yet a match to the human reference: both retain a long post-speech tail,
   and the target/prompt energy audit cannot decide whether this is EOS,
   alignment, or an acoustic threshold artifact. A1's larger estimated
   internal pause is compatible with a boundary effect but does not establish
   its position or semantic localization.
2. `it__...000067` supports the listening observation that A1's total duration
   is close to the human reference (11.84 versus 11.83 s), but the generated
   active span is also nearly the whole utterance and the maximum internal
   pause is only 40 ms. The current evidence therefore looks more like global
   lengthening or local articulation-rate change than a demonstrated inserted
   boundary pause. It is not evidence that A1 controls prosody semantically.
3. `it__...000029` does not show a clear pause-duration advantage in this
   coarse instrument. Its listening improvement may reflect local rate,
   segmental timing, stochastic variation, or a finer pause pattern not
   captured by the maximum-gap summary.
4. The prompt tails are not sufficient to explain the cross-arm differences:
   all three arms share the target audio, while the prompt is fixed within the
   matched comparison. The prompt can still condition rate/EOS, especially in
   the Czech self-split case; a causal prompt experiment is required.
5. These data preserve the distinction between an exploratory perceptual lead,
   a confirmation result and a publishable claim. They support a short,
   matched EOS/rate follow-up before any new anchor training, not an automatic
   promotion of A0 or A1.

## Required discriminator before a short training

Use the already generated matched panel first: calibrated VAD or forced
alignment, local phone/syllable durations, pause positions relative to IPA
word boundaries, last-voiced-to-EOS latency, and teacher-forced EOS/attention
traces. Add a small prompt-rate/prompt-tail factorial only if the existing
instrument passes its calibration gate. Keep the A1 typed boundary intervention
separate from the shared A0/A1 recipe effect.
