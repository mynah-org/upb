# Completion/VAD calibration boundary — 2026-12-14

## Run

- Script: `experiments/r9/next/completion_calib.py`, worker copy SHA-256
  `c75f3ecc772764247f7f67292ff2034bef3fa00eeb66b7458cfe5b110fe19cdd`.
- Worker: `dgx`; CPU wrapper only.
- Input: the real-recording references of the existing ZS1 manifest, French,
  limit 20; all 20 measured, none skipped.
- Output: `~/upb-runtime/audit/research_cpu_20261214/vad_completion_fr.json`,
  SHA-256 `4a4932f663b8309e7dca66a0a02a5493e2c5d1f5e63365f8c023b192a1bdf7b7`.

| control | exact complete | tolerant complete | coverage |
|---|---:|---:|---:|
| complete | 1.00 | 1.00 | 1.00 |
| cut_30 | 0.00 | 0.00 | 0.00 |
| cut_last | 0.00 | 1.00 | 1.00 |
| wrong_final | 0.15 | 1.00 | 1.00 |
| babble_tail | 1.00 | 1.00 | 1.00 |
| cut_30_babble | 0.00 | 0.00 | 0.10 |

## Interpretation

The recogniser-tail completion accounting distinguishes a 30%-truncated
recording, while a one-phone deletion is intentionally tolerated. It is not
identity-sensitive: the tolerant rule accepts a wrong final phone, and the
exact rule accepts complete speech followed by four seconds of other speech.
It therefore cannot be promoted to a VAD or speech-bound gate. The STIT
capability matrix still correctly labels `speech_bounds`/energy as
uncalibrated on workers; a future VAD work item must compare that instrument
with real boundary annotations or a validated independent boundary reference.
