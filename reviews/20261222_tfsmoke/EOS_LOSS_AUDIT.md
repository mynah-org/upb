# `_eos_loss` longest-in-batch label audit (2026-12-22, sec.64c owed item)

Question (Neon H8 consult): does `_eos_loss` drop the positive EOS
label on the longest sequence per batch?

**Answer: NO (measured, code-traced + simulated).** The suspicion is
falsified in its tested form by the collate's terminal EOS slot:

- `upbn/train.py:183` collate pads to `t_max = max_len + 1`
  ("latents with one terminal EOS slot", docstring line 181), so
  even the longest row (length `t_max-1`) has a padding frame at
  index `L`.
- `upbn/objective3.py:96-102` `_eos_loss`: `shifted[t] = mask[t-1]`
  (with `shifted[0] = mask[0]`), `is_eos = ~mask` with
  `is_eos[0] = False`. For a row of length L the positive term
  `softplus(-logit)` lands exactly at `t == L` (first padding frame,
  shifted=True), and negative terms cover `t = 0..L-1`. The longest
  row's positive therefore exists at the terminal slot; tied-longest
  rows each get theirs.

Executable check (pure-Python replica of the mask/shift logic,
synthetic lengths incl. ties, single-row and all-length-1 batches):
every row gets exactly one positive at `t == L` and `L` negatives —
PASS all cases.

Scope limits: this audits label construction only. It does not
measure whether the terminal-slot input (zero latent at the padding
position, backbone input shifted by one frame via `assemble`) makes
the positive example harder/easier to fit, nor any duration-coupled
effect through sampling frequency. Those remain open hypotheses, not
findings. No code change warranted by this audit.
