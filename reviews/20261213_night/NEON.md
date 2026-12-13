### Verdicts

- **Block F2 (French learning curve, worker 1):** **GO WITH FIXES** — the 2-seed, 4,000-step design is proportionate and worth the ~5.3 est. GPU-h (~3–4 h actual), but the reading rules have logical contradictions/gaps, Rule 1 is confounded with `--steps`, Rule 3 mixes anchor baselines and drops per-language cap checks, and `spec_w1_f2.json` omits the evaluator pin on `preserve` and has a fragile cross-arm dependency.
- **Block C1 amendment (seeds 3–4, worker 2):** **GO WITH FIXES** — pre-committing to 4 seeds before peeking at seeds 1–2 is defensible (and cleaner than optional stopping), and `PXZS3`'s spec is clean, but the 4-seed reading rule breaks seed exchangeability on gate failures, leaves C2 with a nonsensical follow-up ("a third seed"), leaves `"in both seeds"` unmapped, and chains `PXZS4-TRAIN` onto a secondary EMA step.

---

### A. Block F2 (French curve)

**Worth 5 GPU-hours?** Yes, with one explicit scope caveat to record in "What it is not": F2 trains French *alone* (4 French rows/step = 22 passes at 4k) on a 4,000-step schedule. In a consolidated G2 run (Kabyle + French + replay), French may draw fewer rows/step and reach end-of-schedule LR at 2,000 steps rather than mid-schedule. F2 therefore tests French *exposure stress* (an upper bound), not an exact G2 simulation. That is still useful enough to justify the run before G2.

**Cheaper design?** Not meaningfully without losing either the 4,000-step answer or the second seed (training is 2.6 of the 5.3 est. GPU-h). The only optional fat is the 6 secondary EMA generations (0.90 est. GPU-h) that "decide nothing here" — and they are slightly lopsided (EMA French at 2k & 4k, EMA parents at 4k only). Keeping or dropping them is a minor preference; if kept for section 14.2 later, consider adding `FX32k-EMA-PV` / `FX3b2k-EMA-PV` (+0.30 est. GPU-h) so 2k vs 4k EMA is paired.

**Saved vs generated steps:** Saving step 3,000 without generating it is sensible (free optionality if 2k holds and 4k fails), provided Rule 2 explicitly restricts "lowest earlier value" to `{500, 1000, 2000}` and any later generation of 3,000 is labeled exploratory.

**Concrete flaws to fix before queueing:**

1. **Rule 1 (rerun check) is confounded and its threshold clause is broken.**
   - *Confound:* `FX3` runs `--steps 4000`, whereas `FR3` ran `--steps 1000`. Block C1 itself notes that *"the 1,000-step save inside a 2,000-step run is not a matched 1,000-step run"* (because schedule/LR depends on `--steps`). Unless the trainer uses a strictly constant LR (which contradicts C1), `FX3` at 500/1,000 is **not** a rerun of `FR3`, so any difference > 0.03 confounds LR schedule with run-to-run spread.
   - *Broken clause:* Rule 1 says *"rules 2-3 use 0.05 instead of 0.03"*, but **Rule 3 has no 0.03 threshold** (it is already 0.05 error and +4 caps), and `SUSTAINED` in Rule 2 is already 0.05. Only within-run `DEGRADES` uses 0.03 — and inflating a *within-run* paired threshold because of a schedule-mismatched *between-run* check against `FR3` would artificially hide real degradation.
   - *Fix:* Demote `FX3` vs `FR3` at 500/1,000 to a descriptive comparison (noting the `--steps` schedule difference) and remove the automatic `0.03 → 0.05` widening clause. (Sharing `FR3`'s seed 20261209 does not confound F2 internally since `FX3` and `FX3b` are two distinct seeds, just don't treat `FX3` as independent of `FR3`.)

2. **Rules 2 and 4 are not cleanly decidable (predicate mismatch, overlapping/missing branches, clustering bug).**
   - *Predicate mismatch:* Rule 2 defines `SUSTAINED` jointly over *both* 2,000 and 4,000 (`at 2,000 AND at 4,000`), while Rule 4 uses `SUSTAINED at 2,000`, `SUSTAINED at 2,000 but not at 4,000`, and `NOT SUSTAINED at 2,000`.
   - *Broken/missing branches in Rule 4:*
     - If French is `SUSTAINED(2k)` and `RETAINED(2k)` fails (parents already lost at 2,000 and still lost at 4,000), Branch 2 (`or parents lost at 4,000 → G2 stays at 2,000`) erroneously approves 2,000!
     - If both 2,000 and 4,000 are sustained and retained, Rule 4 never states that 4,000 is also admissible (Branch 1 only says 2,000 is admissible).
     - `DEGRADES` is defined in Rule 2 and never referenced in Rule 4.
     - `seed-split` has no action in Rule 4.
   - *Pairing/CI unit:* Section 17 says *"PAIRED by sentence and seed (STIT paired interval)"* without stating 95% or clustering by sentence. Treating 200 `(sentence × seed)` rows as independent understates CI width (seeds 11 and 29 share the same 100 sentences); section 11 properly bootstrapped over the **100 sentences**.
   - *Fix:*
     - Define `SUSTAINED(t)` per step (`PER(t) ≤ floor + 0.05`, pinning how seeds 11 & 29 are aggregated).
     - Lock `DEGRADES` to `PER(4000) - min(PER(500), PER(1000), PER(2000)) ≥ 0.03` with a **95% paired interval over the 100 sentences** (averaging/clustering seeds 11 & 29 per sentence), and state explicitly whether `DEGRADES` is descriptive-only or blocks 4,000.
     - Replace Rule 4 with an explicit, mutually exclusive table:
       1. `NOT SUSTAINED(2k)` → schedule block (French capped/added late).
       2. `SUSTAINED(2k)` and `NOT RETAINED(2k)` → parent retention fails at 2k; G2 at 2k is **not** admissible (revisit replay/recipe before G2).
       3. `SUSTAINED(2k)` and `RETAINED(2k)`, and (`NOT SUSTAINED(4k)` or `NOT RETAINED(4k)`) → G2 admissible at 2,000 only, not 4,000.
       4. `SUSTAINED` and `RETAINED` at both 2,000 and 4,000 → G2 admissible up to 4,000 on these counts.
       5. `seed-split` on the decisive boundary → state default action now (e.g., take the conservative branch or queue a 3rd seed).

3. **Rule 3 mixes anchor weight types and has a weak cap criterion.**
   - *Mixed baseline:* Training initializes from `--parent-weights ema` (W2-HYBRID EMA), so at step 0 the candidate's raw weights *are* W2-HYBRID EMA. Comparing candidate-RAW error to anchor-EMA error is therefore a true step-0 delta — **which means comparing candidate-RAW caps to anchor-RAW (34/188 = 18.1%) is NOT the step-0 baseline.** If anchor-EMA had far fewer caps than 34, allowing 38/188 (>20%) permits severe stopping regression while calling it "RETAINED".
   - *Pooled-only caps & missing French cap check:* Pooling all 188 generations lets one parent language blow up in caps while another improves (section 11 Rule 3 rightly gated *per language*: `≤ +2` over `FS0`). Also, French's own cap rate (long 14.7 s median rows) has no guard in Rules 2–3 — a run could stay near the PER floor while heavily capping on French.
   - *Fix:* Gate parent caps **per calibrated language** (as in section 11) against a consistent step-0 baseline (anchor-EMA or `FS0` raw; report anchor-RAW beside it for transparency), and add a French cap-rate guard or explicitly state that high French capping overrides "admissible for G2". (Reporting the three section 14.2c stop numbers without gating on the uncalibrated two is proportionate.)

---

### B. Block C1 Amendment (seeds 3–4)

**Queueing replication before reading seeds 1–2?** Defensible, and methodologically *better* than conditional replication (peeking at seeds 1–2 and only adding seeds on ambiguity creates optional-stopping bias). Because Track C's prior holdouts had high seed variance (twin seed 2 lost the base) and C2 is already the predicted outcome, locking in 4 seeds up front on idle budget is reasonable. The only trade-off is burning ~5.2 est. GPU-h if seeds 1–2 hit a systemic gate failure — acceptable here since the recipe (`K0L` + verified exclusion) is not new code.

**Worker 2 running seeds 3–4 while seeds 1–2 ran on workers 1 & 2:** This creates a 1:3 worker imbalance (`PXZS1` on worker 1; `PXZS2`, `PXZS3`, `PXZS4` on worker 2). Input/anchor SHA-256 hashes were verified equal across workers, so input drift is ruled out; just verify both workers have the same GPU model and CUDA/PyTorch stack (otherwise any subtle hardware/kernel effect is imbalanced 1 vs 3), and ensure worker 2 has disk headroom for two full C1 arms before syncing to worker 1 for `readout_arms.sh`.

**Concrete flaws to fix before queueing:**

1. **Amendment Rule (3) breaks seed exchangeability (asymmetric fallback).**
   - As written, a gate failure in `PXZS2` invalidates *both* the 2-seed and 4-seed readings, whereas an identical gate failure in `PXZS3` or `PXZS4` makes the 4-seed reading "not readable" and *"leaves the two-seed outcome standing."* Because all 4 seeds are exchangeable draws of the same pre-registered block queued before any readout, ignoring a model-behavior gate failure in seeds 3–4 is a post-hoc-style escape hatch biased toward keeping a passing 2-seed result.
   - *Fix:* Distinguish **execution/infra failure** (entry not VERIFIED by `MUSE_VERIFY` → excluded/re-run) from **model-behavior gate failure** (VERIFIED run fails G0–G3 → the 4-seed block is NOT READABLE, period; do not fall back to seeds 1–2 as a standing verdict).

2. **Four-seed quantifiers are underspecified and tighten A/C1/gates asymmetrically.**
   - Rule (2) maps `"neither seed"` → `"no seed"`, but does not explicitly map `"in both seeds"` in **C1** (`decoded z ≥ 100 in both seeds`) or in the gates, nor does it clarify whether C1's `1.25 or 1.5` must hold at the **same** strength across all seeds (rather than mixing 1.25 for one seed and 1.5 for another).
   - Requiring 4/4 seeds to clear every per-seed gate and floor makes `A`, `C1`, and gate-passing strictly harder at N=4 than at N=2 while `B` remains mean-only, shifting outcomes toward `NOT READABLE` and `C2`.
   - *Fix:* Explicitly state whether `"both seeds"` becomes `"all four seeds"` (accepting the stricter bar) or e.g. `"at least 3 of 4 seeds"` on per-seed outcome floors, and specify that C1's `1.25` or `1.5` must hold at **one fixed strength** across the seeds.

3. **Missing follow-up for a four-seed C2 outcome.**
   - Rule (2) says *"the four-seed reading decides which follow-up is run"*, and C1's follow-up for `C2` is **"a third seed before anything else"** — which makes no sense after 4 seeds!
   - *Fix:* Write the actual follow-up for a **four-seed C2** before queueing (e.g., if C2 is due to zˤ/sˤ disagreement vs moderate joint 30–59 vs seed spread, state which next block runs: flat-encoder comparison, 4,000-step plain run, or 2,000-step twin comparison).

---

### C. Specifications (`spec_w1_f2.json` and `spec_w2_c1b.json`)

**Checked and clean:**
- **Arm-directory collisions:** None in `spec_w1_f2.json` (`FX3`, `FX3-EMA`, `FX34k`, `FX32k`, `FX34k-EMA`, and `FX3b*` equivalents are all disjoint from each other and from `FS0`/`FR1`/`FP1`/`FR3`). None in the shown `PXZS3` half of `spec_w2_c1b.json` (`PXZS3`, `PXZS3-1k`, `PXZS3-EMA`, `PXZS3-M000/050/075/125/150` are disjoint from `PXZS1`/`PXZS2`).
- **`preserve` collisions:** `spec_w1_f2.json` properly separates `FX32k`, `FX34k`, and `FX34k-EMA` (and `FX3b*`) into distinct arm dirs so 2k/4k/EMA preserves don't overwrite each other. `spec_w2_c1b.json` has only one `preserve` per seed (`PXZS3-PV` on raw 2k), sharing arm `PXZS3` with `train`/`gen` as in `PXZS1`/`PXZS2`.
- **`UPB_GEN_WEIGHTS=ema` pairing:** Exact 1-to-1 match with `*-EMA` arm names in all 20 entries of `spec_w1_f2.json` (6 EMA entries) and all 24 shown entries of `spec_w2_c1b.json` (`PXZS3-EMA-ZX`).
- **Modscale & cleanup deps (`PXZS3`):** Every `cleanup` waits for its `gen` step(s), including `PXZS3-M150-CLEANUP` waiting on both `PXZS3-M150-ZX` and `PXZS3-M150-SX`. Donor env vars, stage `R6P`, seeds, save steps, and `--exclude-donor-segments zˤ,sˤ` match the pre-registrations.

**Concrete spec fixes before queueing:**

1. **`spec_w1_f2.json` omits the evaluator commit pin (`"c89b99e"`) on all 6 `preserve` entries (and has no pin on `gen-lang`).**
   - Compare `spec_w2_c1b.json` (`PXZS3-PV`): `["PXZS3", ".../checkpoint_002000.pt", "c89b99e"]` (3 args) vs `spec_w1_f2.json` (`FX34k-PV`, `FX32k-PV`, `FX34k-EMA-PV`, and `FX3b*`): `["FX34k", ".../checkpoint_004000.pt"]` (2 args, no `"c89b99e"`).
   - Section 17 specifies `pinned evaluator`. Verify the runner's `preserve` (and `gen-lang`) signature and pass `"c89b99e"` (or the intended evaluator pin) explicitly so it neither errors out nor silently runs an unpinned evaluator.

2. **Both specs chain the second seed's training onto a non-primary EMA generation (`FX3b-TRAIN` → `FX34k-EMA-PV`; `PXZS4-TRAIN` → `PXZS3-EMA-ZX`).**
   - Neither second seed consumes any artifact from that EMA step. If the runner skips dependents when an upstream step fails, a single failure in a secondary EMA entry aborts the entire second seed (~2.6 GPU-h lost). Conversely, if the runner schedules by DAG rather than list order, depending only on the last EMA entry doesn't even wait for the primary generations of seed 1.
   - *Fix:* Drop the cross-arm `depends` on both `FX3b-TRAIN` and `PXZS4-TRAIN` (if the single-GPU runner executes sequentially in list order), or if explicit serialization is required, depend on the primary arm-1 completion rather than an optional EMA step.

3. **Unshown `PXZS4` half of `spec_w2_c1b.json` (not verified here):** Before queueing, run a quick diff/grep on entries 25–48 of `spec_w2_c1b.json` to confirm zero stray `PXZS3` strings in `args`/`depends`, seed `20261212`, and `"UPB_GEN_WEIGHTS": "ema"` on `PXZS4-EMA-ZX`.
