# Reconciliation — Neon High R0R5 readout

- Neon accepted the input marker and one inlined file.
- Confirmed: operational R0R5 PASS statuses and the French matched 4k degradation are correctly reported as provisional within the supplied readout.
- Confirmed/adopted: do not promote the French or Kabyle result yet; complete zero-GPU tail/error/bounds diagnostics and inference-only parent baseline, retention, and RAW-vs-EMA closure first.
- Confirmed/adopted: the cheapest future discriminator is a pre-registered matched 50/50 replay run to 4k total steps, evaluated at 2k/4k with RAW and EMA, only after those diagnostics.
- Already known: R49/E0–E2/M/U remains independently held; no new training was started from R0R5.
- Unverified by Neon: source correctness of the pairing/scoring/probe implementations, raw paired JSON invariants, exact cross-worker recipe parity, parent retention, net acquisition over the parent, codec/perceptual closure, and all causal mechanism claims. Neon only received the report, not those underlying files.
- Reconciliation decision: keep `PROVISIONAL` (rather than promoting to `MEASURED`); schedule the zero-training closure as the next scientific action within the existing authorization, with no new training or upload.
