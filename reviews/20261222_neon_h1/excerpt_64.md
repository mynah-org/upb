## 64. EOS teacher-forced counterfactual + H8-lite gate (2026-12-22, PREREGISTERED)

Context: E6 CPU diagnostic on frozen free-running dumps
(`reviews/20261222_e6/E6_REPORT.md`): no generalizable linear
remaining-content signal in z beyond elapsed+length (partial dR2 <= 0
in 5/6 cells), EOS head orthogonal to all progress probes, no
pre-cutoff drift elevation, stop time compresses duration
(stop ~ 0.2*Tend + 0.5*Lsym). Neon EOS review branch rule: TF-clean +
drift => H2 screen; TF-fails + no remaining signal => H4 -> H8-lite.

Design (0-training diagnostic, `experiments/r9/next/tf_eos.py`):
evaluator-wrapper like `eos_dump.py`; the evaluator's own generate
loop runs unchanged except a forward hook on `flow.input_linear`
replaces the fed latent embedding from step 1 onward with the
reference utterance's GT latent (Mimi-encoded, normalized
(raw-emb_mean)/emb_std per `upbn/objective3.py`), armed per row via a
`voice_latents` wrap (disarmed during the generation-parity probe).
EOS silenced (threshold 1e9) so the full TF trajectory runs;
exact logits recorded by an `out_eos` hook and cross-verified against
the evaluator's own rounded traces (fail-closed on mismatch).
Injection stops at GT end; the tail free-runs. Classification by
`eos_replay.classify` (threshold -1.0, countdown 1, margins
early 0.1 s / late 0.6 s) against the labelled bounds in
`reviews/20261221_eosmech/D3A3000/items.jsonl` (relayed, sha in receipt).

Arms: PAR = SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt (ema);
D3A3000 = SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt (sha256
cdcf1bf10e...). Panels: pt judged (34) + pv judged (90), seed 11,
cfg 2, lang-mode true, same manifests/prompts as the S61 dumps.

Decision rules (locked before the run):
- TF-good >= 80% on both panels (both arms): H2-residual supported ->
  screen = short-rollout / latent-noise robustness training.
- TF still premature/late (good < 80% on either panel, either arm):
  H4 confirmed -> H8-lite screen (training-time auxiliary remaining-
  frames supervision from z, prediction head discarded at inference;
  separate preregistration + Neon design review before any training).
- Intermediate (60-80%): INCONCLUSIVE between H2/H4; Neon consult
  before choosing. Removing GT-length tail items (>= 240 frames cap)
  is a counted stratum, never a silent exclusion.
Falsifiers: hook-slice vs evaluator-trace mismatch aborts the entry;
armed-sequence mismatch aborts; parity probe runs hook-free.
Cost estimate <= 1.6 GPU-h total (4 entries x ~0.4), smoke entry first.
No checkpoint is modified; no gate threshold changes.

## 65. Track C A3 LOPO steering (2026-12-22, PREREGISTERED under delegated window)

Authority: `reviews/20261222_a3design/DESIGN_A3.md` (design draft) with
coordinator decisions LOCKED 2026-12-22 (delegated autonomous window):
(1) minimal Neon-faithful instantiation — LOO steering-direction
primary at L12 (cells C1-C12), weak same-site additivity C6; C13
two-span two-feature composition BLOCKED (no second-feature panel
exists; must not be relabelled); (2) symbol (CPE segment) coordinates
locked; (3) steering semantics mirror Gate-0b A1 (live + alpha*sign*
Delta at anchored prefill row, conditional row only — KV-bypass
confound carried explicitly); (4) raw-mean Delta, norms recorded, no
renormalisation; (5) thresholds locked as DESIGN sec.8 (C1 median
>= 25% of clean gap, S = median[d(C1)-d(C3)] > 0, dose monotone,
C7/C10 null bands |median| <= 0.25 x C1, N >= 12 pairs floor,
additivity band +/-0.25 x d(C1)); (6) F6 local gates absent — every
claim carries the limitation. Machinery: commit 8e80da82; independent
review PASS WITH FINDINGS (reviews/20261222_a3review/): F2/F4/F5 fixes
and the capture-side Delta builder must land before the batch; worker
smoke incl. C9 alpha=0 bit-equality gates the batch. Panel: Gate-0b
15-pair PT nasal pool, checkpoint TRIM25P-S23@500, frozen readout legs
unchanged. Cost estimate 2.2-2.4 GPU-h for 11-12 entries (Gate-0a
basis, +/-50%). A clean negative routes to the Neon #18 pivot
(mod_A<->mod_B), not to larger-N steering. Results are PROVISIONAL
until review+smoke complete; no claim ceiling above "shared direction
+ same-site additivity" on one checkpoint/one panel.

