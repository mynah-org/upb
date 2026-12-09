# Sol review request — B20A mechanism (B20M), worker A, weekend 2

**Ask:** independent review of the data construction and trainer use before GPU. Look for exposure confounds, leaks and
code/PREREG mismatches.

## What it is (PREREG_B20M.md)
Encoder realignment on the B11 Tamil backbone, using the unchanged B20A recipe. The arms differ only in data:
- **(i)** the B20A Tamil arm, reused.
- **(ii)** the same rows and audio, with ɻ→r in the Tamil labels.
- **(iii)** the ɻ-free Tamil rows plus frame-matched replay.
- **(iv)** replay only. Trained only if it can be exactly matched; otherwise BLOCKED, with the historical control kept as a
  mismatched reference.

## Files
- **code/b20m_build.py**: the data builder, the loader replica, the exposure ledger and the eval-only denylist check.
- **data_EXPOSURE.json**: the ledger.
- **data_probe_repfirst_EXPOSURE.json**: the probe that builds the replay arm first.
- **code/b20m_train.sh**: the a20_realign.sh wrapper, with a check that retained rows match the expected count.
- **code/b20m_access.py**: generation.
- **code/b20m_an.py**: the readout, v2 with the LM2 correction.
- **code/ta_contract.py** and **ta_contract.json**: the Tamil expected-token contract, validated cells only (ɻ|r medial, ɖ|d
  medial).
- **code/b20m_eval.sh** and **code/b20m_score.sh**: the job wrappers.
- **REQUIRES / EXPECT**: the queue admission specs.

## Please check in particular
1. **Fidelity of the loader replica.** It imports the trainer's own functions and replicates the sampler (random.Random(seed),
   shuffle on refill, pop 8 per step). It reproduces the real retained counts (5,657 and 5,346).
   - Is the consumed-frame accounting right?
   - Is anything in the trainer consuming that rng before the loop?
   - Do the dev evaluations or the contract check consume draws?
2. **Arm (ii) as the target-label control.** The teacher is the B11 table path given the neutralised text, so it never sees ɻ.
   - Does neutralising ɻ→r in both teacher and student text make (ii) a clean "same audio and domain, no ɻ supervision" arm?
   - Is anything else changed?
   - Does r become overloaded, with the student learning Tamil r contexts from ɻ audio?
   - Would a different neutralisation be cleaner, for example masking the retroflex feature?
3. **Arm (iii) dose.** Its Tamil-domain dose is 72 % of (i). Is the descriptive use stated in the PREREG adequate?
4. **Arm (iv) infeasibility.** With 800 × 8 fixed draws, equal consumed frames require equal mean row length. The staged Mixed23
   replay rows average 9–11 s; the Tamil rows average 6.0 s.
   - Are we missing a pool, or a legitimate construction that does not change the recipe?
   - Is the fallback to the historical control (more replay dose) reasonable?
5. **Readout v2.** Check:
   - the contract tokens (positions from per-word phone_string; the segmentation assert);
   - pair-intersected complete cases;
   - the missing-as-failure fill;
   - the two-stage bootstrap on both denominators;
   - the decision logic against the PREREG.
6. **Data hygiene.**
   - Any eval-only, ta3_x eval or B40 hold leakage into the training manifests.
   - The drops for rows without a prompt mate.
