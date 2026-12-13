### Summary Verdicts

* **Worker 1 — Section 16.2 (`K0Xc`, third seed of plain Kabyle curve): GO WITH FIXES** (small text fixes in `docs/SUPERVISED_TRACK.md` §16.2; `spec_w1_n2c.json` is clean subject to two quick checks).
* **Worker 2 — Block C1-F (`PFZS1` / `PFZS2`, flat-encoder plain holdout): GO WITH FIXES** (one dependency fix in `spec_w2_c1f.json` + four small wording/decidability fixes in `docs/NEXT_CYCLE.md`).

Both blocks are low-cost (~3.6 h combined out of 45 GPU-hours free), reuse today's tooling, and have no fatal methodological defects that justify `DO NOT QUEUE`.

---

### A. Section 16.2 — Third Seed `K0Xc` (`spec_w1_n2c.json`)

**1. Is replicating after a favourable first reading handled honestly?**
Mostly yes, with one small tightening needed. Section 16.2 explicitly freezes the registered two-seed reading as primary (a), forbids dropping a failed VERIFIED seed (c), requires provenance labelling everywhere it is quoted (d), and makes a falsifiable prediction before running. Adding a third seed *after* seeing 2/2 pass at 3k/4k is actually less prone to false-positive inflation on the level claim than adding a third seed after a 1/2 split (it can confirm 3/3 or downgrade to 2/3), and Rule 1's paired 2k→4k contrast had not yet been read when 16.2 was written.

* **Residual issue:** Pooling seeds 1+2+3 into a single hypothesis test (`pooled p < 0.01`) blends discovery seeds (whose 3k/4k `zˤ` were already inspected) with the replication seed.
* **Fix:** State `K0Xc` *on its own* as the out-of-sample replication check (passes/fails the pre-registered prediction) alongside the 2-seed primary and 3-seed combined summary, and explicitly carry the single-parent caveat ("three seeds of one parent, `W2-HYBRID`") into the three-seed statement.

**2. Is the three-seed statement decidable and free of forking paths?**
Almost, but three small ambiguities leave room for post-hoc drift once the full panels arrive:

* **Rules 2 and 3 (`q`, stopping) have no three-seed rule.** Section 16.2 extends only the per-step `ACQUIRED` count and Rule 1 (`CLIMBING`/`FALLING`) to three seeds, even though `spec_w1_n2c.json` runs `qx`, `sx`, `hx`, and `pv`. State the same three-seed aggregation rule (or per-seed count) for Rules 2 and 3 now.
* **Rule 1 step pair & pooling method, plus the 3k vs 4k mismatch.** Lock 3-seed Rule 1 explicitly to the exact step pair(s) of N2's Rule 1 (e.g., 2,000 → 4,000), specify the pooling test (concatenated paired McNemar across `3 × N` items, strict non-zero same sign in all three seeds), and specify how a seed-3 coverage failure interacts with it (3-seed Rule 1 is `NOT READABLE`; 2-seed stands). Also note a goal-vs-rule gap: 16.2 says *"the step count of a consolidated generation will rest on this curve"*, yet no rule reads 3,000 vs 4,000 (where both seeds already sit 4–6 tokens higher at 3k). Explicitly keep 3k vs 4k descriptive-only (or state the operational tie-break rule now, e.g., prefer 3k if 3/3 ACQUIRED with intact twins and no `q`/stopping advantage for 4k) so a third 4–6 token dip does not turn into an unregistered "peaks at 3,000" claim.
* **EMA-only commitment.** Pre-committing to EMA matches N2 and avoids a raw/EMA fork inside 16.2 (though see #3 below).

**3. Best use of worker 1 tonight for Track S, given 16.1 and 14.1?**
Yes, proportionately.
* The other already-specified Track S arm — `A0bB0` (second seed of the chain) — **cannot** be queued tonight because `A0b` is still being scored and has not passed Rule 4 yet.
* The one real alternative motivated by 14.1 is section 14 item 2 (raw vs EMA remains open, and `K0L` EMA hurt plain `k` twins 40/72 vs 51/72 and parent-language stopping 20 vs 9 at cap). Running raw panels on existing `K0X`/`K0Xb` 3k/4k checkpoints would test whether that reversal persists at 3k/4k — **but** 16.1's OWED EMA tables (`q`, stopping) are not read yet, so we don't yet know if 3k/4k EMA even has a problem, and no raw-vs-EMA block at 3k/4k is pre-registered.
* At **1.6 h** out of 45 GPU-hours free, `K0Xc` is cheap, immediately strengthens the 2k/3k/4k curve where 2k already split by seed (`86 / 101`), tests whether any `q`/stopping issue on EMA is seed-specific or systematic, and saves all three checkpoints (`2k`/`3k`/`4k`) so raw panels can be generated cheaply later if 16.1's OWED tables warrant it.

---

### B. Block C1-F — Flat-Encoder Plain Holdout (`spec_w2_c1f.json`)

**1. Is it sound to queue the comparator before Block C1's outcome is known?**
Yes. Methodologically it is *cleaner* (fully blind to C1's outcome, eliminating outcome-driven threshold or design choices). Decision-theoretically, spending ~2 h of 45 free GPU-hours on an idle worker is proportionate: C1-F is directly needed under C1 outcomes A, C1 (as the unscaled baseline), and C2 (if it resolves to A), and even under B or NOT READABLE it validates the standalone runner on `W2-FLAT` and gives a clean negative reference.

**2. Are the gates and the three readings decidable?**
The three readings are mutually exclusive and exhaustive once gates pass, but there are **four concrete decidability/text issues** to fix before queueing:

1. **Seed-count typo:** Block C1-F says *"beside block C1's hybrid **four-seed** means"*, whereas Block C1 is **two seeds** (`PXZS1`, `PXZS2`, and even C2's follow-up adds a third seed, not four). Change to *"two-seed means (or C1's registered seed count)"*.
2. **G0 drops the donor-exclusion check:** Block C1's G0 explicitly requires *"and the training record shows 1,218 rows removed"*. C1-F's gate summary omits it. Put it back explicitly (especially important on the first standalone run with a flat parent) and state the precedence order (`NOT READABLE` checked before the three readings).
3. **`sˤ joint` is in the stem but missing from all three verdicts:** The reading header cites both `zˤ joint` and `sˤ joint`, yet `FLAT COMPOSES TOO` and `FLAT DOES NOT` depend *only* on `zˤ joint` (unlike C1's Outcome A `sˤ ≥ 20` and Outcome B `sˤ < 12`). A run with `zˤ = 22 / 25` and `sˤ = 30 / 28` would be declared `FLAT DOES NOT`, and `zˤ = 62 / 65` with `sˤ = 2 / 3` would be declared `FLAT COMPOSES TOO` even if hybrid composed both. Either explicitly declare `sˤ joint` secondary/descriptive here, or mirror C1's `sˤ` thresholds (e.g., require `sˤ < 12` mean for `FLAT DOES NOT` and note `zˤ`/`sˤ` disagreement as `IN BETWEEN`).
4. **Secondary readouts:** State in one line that `1k`, `2k EMA`, and `pv` are diagnostic/secondary and do not trigger gates or alter the 2k-RAW verdict (matching C1). Also distinguish `FLAT DOES NOT` against C1 outcome A (equal strength 1) vs C1 outcome C1 (where hybrid needed strength 1.25/1.5 — a scaling knob flat does not have).

**3. Is "one parent per architecture" handled correctly?**
Almost completely — the explicit caveat *"each architecture has ONE parent, so parent-to-parent variance is not estimated (stated with every use)"* is strong. One phrasing tweak: under `FLAT DOES NOT`, the main clause says *"is tied to the encoder"* and the parenthetical immediately walks it back (*"a difference between two parents, not yet between two architectures"*). Phrase the main clause directly as *"is tied to the `W2-HYBRID` parent (one parent per architecture; not yet an architecture-level claim)"*. (Note also the useful asymmetry: a `FLAT COMPOSES TOO` result *is* informative even with one parent, because one composing flat parent already refutes "requires the hybrid encoder".)

**4. Is dropping the strength sweep right?**
Yes. The flat encoder has no factored pharyngealisation vector (`row 22` in `derive_modscale.py`), so scaling it is structurally undefined. One small housekeeping note: Block C1's own "What follows" line for outcome C1 says *"and the flat arm swept the same way"* — flag that as impossible when reading C1 so nobody treats the omitted sweep as a protocol deviation.

**5. Confound from using the flat parent with a recipe tuned on the hybrid one?**
Yes, this is a real confound (step count 2,000, flow-batch-multiplier 4, `--parent-weights ema` fork quality, and RAW-primary readout were all established on `W2-HYBRID`, and 14.1 showed raw-vs-EMA behavior isn't even constant across hybrid seeds).
* **How well it is mitigated:** Holding the recipe fixed is the right first test (pre-tuning flat separately before seeing C1 would invite researcher degrees of freedom). Gate G3 (`seen q ≥ 40/109`, `plain k ≤ 2/16`) rules out gross optimization failure and rightly makes a G3 failure `NOT READABLE` ("a result about the recipe, not about composition"), while `1k` and `EMA-ZX` diagnostics partially expose convergence-speed and raw-vs-EMA differences.
* **What G3 does not rule out:** Flat could learn seen `q` by 2,000 steps while needing different steps/hyperparameters to generalize, or `W2-FLAT`'s EMA fork / RAW stopping could differ from hybrid's.
* **Fix:** Add one sentence in C1-F naming the confound explicitly: the contrast is *"flat vs hybrid under the hybrid-tuned 2,000-step plain recipe (EMA fork, RAW readout), not optimal flat vs optimal hybrid."*

---

### C. Specification Audit (`spec_w1_n2c.json` and `spec_w2_c1f.json`)

| Check | `spec_w1_n2c.json` (`K0Xc`) | `spec_w2_c1f.json` (`PFZS1`, `PFZS2`) |
|---|---|---|
| **Wrong dependency** | Clean. All 12 readouts depend on `K0Xc-TRAIN`. | **BUG:** `PFZS2-TRAIN` has `"depends": ["PFZS1-TRAIN"]` instead of `["SMOKE-PFZS"]`. The text states *"the trainings depend on it [the smoke]"*. Coupling seed 2 to seed 1 means a transient seed-1 failure skips seed 2 (and does not wait for seed 1's gens anyway). **Fix:** change `PFZS2-TRAIN`'s `depends` to `["SMOKE-PFZS"]`. All 14 readout `depends` are correct. |
| **Shared arm directory** | Clean. `K0Xc` (train) and distinct `K0Xc4k-EMA`, `K0Xc3k-EMA`, `K0Xc2k-EMA` per checkpoint; distinct panels within each. | Clean. `PFZS` (smoke), `PFZS1`/`PFZS2` (train + 2k raw), `PFZS1-1k`/`PFZS2-1k` (1k raw), `PFZS1-EMA`/`PFZS2-EMA` (2k EMA). No cross-seed checkpoint path mix-ups. |
| **EMA arm ↔ `UPB_GEN_WEIGHTS=ema`** | Clean. All 12 `*-EMA` entries carry `"UPB_GEN_WEIGHTS": "ema"`. | Clean. Both `PFZS1-EMA-ZX` and `PFZS2-EMA-ZX` carry `"UPB_GEN_WEIGHTS": "ema"`; all non-EMA entries omit it (RAW primary). |
| **Smoke arguments** | N/A (no smoke). | Clean on standard omissions (`--steps`, `--save-every`, `--max-donor-rows`, `--max-replay-rows`, `--no-initial-save` are omitted). Minor check: `SMOKE-PFZS` carries `--seed 20261210` (evidently cloned from worker 2's `PXZS2` smoke); fine as long as the `smoke` wrapper does not inject its own `--seed` (it ran today on `PXZS2`). |
| **Differs from cloned recipe besides seed/parent** | Training flags match `K0L` + 4k curve (`--steps 4000 --save-every 2000,3000,4000 --no-initial-save`, `UPB_GATE_STAGE: R6P`). Two quick checks (since `K0Xb`'s spec isn't pasted): **(1)** confirm `3k` intentionally omits `SX` (while `2k` and `4k` run `SX`) and `2k`/`3k` omit `HX` (only at `4k`); **(2)** confirm worker 1's staging paths (`fable-upb-staging/.../acq_xz/kab_zx2.jsonl`, `kab_sx2.jsonl`) match the hashes of worker 2's `upb-runtime/exp/nc1/panels/` copies. | Exact match to C1's training flags, seeds (`20261209`, `20261210`), `UPB_GATE_STAGE: R6P`, evaluator `c89b99e`, and non-sweep panels. (Note: summed `gpu_h` fields are 2.92 h in `spec_w1_n2c.json` and 3.09 h in `spec_w2_c1f.json` vs 1.6 h / 2 h measured in the docs — harmless if scheduler estimates are intentionally conservative.) |

---

### Concrete Pre-Queue Fix Checklist (2 minutes total)

1. **`docs/SUPERVISED_TRACK.md` §16.2:**
   * Add `K0Xc`-alone replication check + "three seeds of one parent" caveat.
   * Specify 3-seed rules for Rules 2 (`q`) and 3 (stopping), lock 3-seed Rule 1 to N2's exact step pair + concatenated paired McNemar + strict same sign + coverage-failure fallback, and state explicitly whether 3k vs 4k remains descriptive-only.
   * Quick-verify `3k` `SX` omission matches `K0Xb` and panel hashes match across workers.
2. **`docs/NEXT_CYCLE.md` Block C1-F:**
   * Fix `"four-seed means"` → `"two-seed means (or C1's registered seed count)"`.
   * Restore `"and training record shows 1,218 rows removed"` in G0 and state `NOT READABLE` precedence; clarify `1k` / `EMA-ZX` / `pv` are diagnostic-only.
   * Clarify `sˤ joint`'s role in the three verdicts (either explicit threshold mirroring C1 or explicitly descriptive-only).
   * Tighten `FLAT DOES NOT` main clause to `"W2-HYBRID parent"` and add one sentence naming the hybrid-tuned-recipe confound.
3. **`reviews/20261213_night/specs/spec_w2_c1f.json`:**
   * Change `PFZS2-TRAIN`'s `"depends"` from `["PFZS1-TRAIN"]` to `["SMOKE-PFZS"]`.
