### Summary verdicts

| Item | Verdict | Est. time | Bottom line |
|---|---|---|---|
| **14.2d** RAW panels (3k, 4k) | **GO WITH FIXES** (tiny) | ~1 h | Eval-only, directly requested by review; tighten 3 reading-rule details. |
| **(a)** Flat seeds 3–4 (`PFZS3-4`) | **GO WITH FIXES** | ~2 h | Balances 4-vs-4 comparator *before* peeking; fix 4-seed reading/precedence + smoke dependency. |
| **(b)** Second hybrid parent (`PYZS1-2`) | **GO WITH FIXES** *(borderline)* | ~2.25 h | Only justified because GPUs are idle and checkpoints/audio stay reusable; fix gate/sweep/conditionality wording before queueing. |

---

### Overarching check: is "make sure the audio exists" sound before CPU calibrated re-scoring?

**Conditionally yes — only because the GPUs would otherwise sit idle and calibrated re-scoring is a CPU-side evaluator swap on the same generated audio.** Pre-registering `(a)` and `(b)` *before* opening `PXZS3-4` and `PFZS1-2` also prevents reactive sample-size expansion.

However, it is **only** sound under two strict guardrails:
1. **Keep all audio and checkpoints on disk** so the calibrated CPU scorer runs directly on them (no re-generation).
2. **Do not branch off greedy tables**: keep `(a)` and `(b)` unopened for follow-up decisions until calibrated re-scoring of `PXZS1-4`, `PFZS1-2`, and both parents finishes; pre-register calibrated thresholds before opening calibrated scores.

Note the priority difference across the three: **14.2d** has zero tension with the review (no new training). **(a)** has low regret (completes an already-queued comparator). **(b)** genuinely jumps ahead of the review's sequencing ("parent 2 after calibrated scoring + flat comparator") — if calibrated scoring shows C1 is negative or the recipe needs changing, its ~2.25 h are sunk. Acceptable as a cheap idle-GPU hedge, not because it obeys the original order strictly.

---

### (a) Flat encoder, seeds 3–4 (`PFZS3`, `PFZS4`) — **GO WITH FIXES**

**Worth GPU time now:** Yes (~2 h idle GPU). Removes the 4-vs-2 asymmetry cleanly before peeking.

**Fixes before queueing / before opening tables:**
1. **Complete the 4-seed reading rule (`FLAT DOES NOT`):** You translated `"neither seed"` → `"no seed"` (for `FLAT COMPOSES TOO`), but did not translate `"in both seeds"` in `FLAT DOES NOT`. State explicitly: `zˤ joint < 30 in all four seeds`.
2. **Eliminate the 4-cell forking path (2-seed vs 4-seed × registered vs amended G2):** Declare precedence now. State that the **4-seed amended-G2 reading** is primary for the 4-vs-4 hybrid−flat contrast (with 2-seed registered reported first as registered), and that if a seed in 3–4 fails a gate, the 4-seed reading is `NOT READABLE` (no falling back to 2-seed to salvage the contrast).
3. **Confirm amended G2 details for 4 flat seeds:** Explicitly confirm the 4-seed mean bar (`≥ flat_parent − 2.5` plain s, `≥ flat_parent − 1.5` plain z) applies. Note that keeping *un-referenced* marking-leakage bars (`≤ 4/45`, `≤ 5/24`) will auto-fail if W2-FLAT itself starts above them (acceptable if intended — just check when logging W2-FLAT's baseline).
4. **Gate on `c1f`'s flat smoke:** `spec_w2_c1x.json` has 33 entries = 16 (`PFZS3-4`, no smoke) + 17 (`PYZS1-2` + smoke). Ensure `PFZS3-4` does not run if `spec_w2_c1f.json`'s 6-step flat smoke fails.

**Confound check:** Still `n_parents = 1` for flat; 4 seeds reduce seed variance, not parent-to-parent variance (already noted in C1-F).

---

### (b) Block C1-P2: second hybrid parent (`PYZS1`, `PYZS2`) — **GO WITH FIXES**

**Worth GPU time now:** Borderline — worth ~2.25 h of otherwise-idle GPU *only* because checkpoints and audio remain reusable for calibrated scoring (and for a follow-up sweep if needed).

**Is using amended parent-referenced G2 with parent 2's own levels correct?**
- **Mostly yes:** Referencing preservation (`parent − 5` / `− 3` + one-sided McNemar) to parent 2's own baseline (logged before opening arm tables) is statistically right and genuinely prospective here — make it the **primary** gate for C1-P2 (with fixed-bar numbers beside it).
- **Two gaps:**
  1. **No parent-eligibility floor & un-referenced leakage/G3-twin bars:** A purely relative preservation gate would pass a broken parent, while the fixed leakage (`≤ 4/45`, `≤ 5/24`) and G3 plain-k-judged-q (`≤ 2/16`) bars can auto-fail if parent 2 itself starts above them. Log parent 2's baseline levels before opening arm tables (ideally before queueing) with a sanity check that parent 2 is not degraded relative to parent 1.
  2. **2-seed scope:** Explicitly state that amended G2's **4-seed mean** clause (`− 2.5` / `− 1.5`) is omitted for this 2-seed block (per-seed bars + McNemar only).

**Is dropping the strength sweep acceptable?**
- **Acceptable only for replicating C1 Outcome A (strength 1.0)**, and only because checkpoints are saved.
- **Catch:** `PXZS3-4` are unopened. If parent 1 lands in **Outcome C1** (composes only at strength 1.25/1.5), testing parent 2 only at strength 1.0 does *not* test parent 1's active regime, and calling `< 30` at strength 1.0 `"DOES NOT REPLICATE — parent-1 result is parent-specific"` would be false. Even under Outcome A, parent 2 could calibrate strength slightly differently (and without a sweep, modifier-lane attribution is unverified, as already stated).

**Fixes before queueing:**
1. **Separate `NOT READABLE` from `IN BETWEEN` with explicit precedence:** Check `NOT READABLE` (any failed gate G0–G3 in either VERIFIED seed) first, then the three outcome buckets.
2. **Condition the replication labels on C1's outcome:** Scope `REPLICATES` / `DOES NOT REPLICATE` explicitly to *strength 1.0 conditional on C1 achieving Outcome A (≥ 60 at strength 1.0)*. If C1 is Outcome C1, require a follow-up sweep on the saved `PYZS1-2` checkpoints before claiming non-replication; if C1 is Outcome B, report C1-P2 as a second-parent negative reference.
3. **Apply the two gate clarifications above** (parent-2 baseline eligibility/leakage check; 2-seed amended G2 primary without the 4-seed mean clause).

**Confounds to verify/note:**
- **Pretraining parity:** Verify `W2-HYBRID-P2` step 8,000 matches `W2-HYBRID` in pretraining recipe, data, and EMA export (seed-only difference); otherwise parent variance is confounded with pretraining differences.
- **Mild selection bias (for interpretation only):** Parent 2 already succeeded (`joint 90/150`) on a twin-term zˤ-only holdout, so it is a previously vetted parent rather than a blind draw.

---

### (3) `SUPERVISED_TRACK.md 14.2d`: RAW panels at 3,000 and 4,000 steps — **GO WITH FIXES** (tiny)

**Worth GPU time now:** **Yes — strongest GO.** Evaluation-only (~1 h across idle workers), directly requested by `reviews/20261213_tracks/` Q4, zero conflict with "no new training before calibrated re-scoring."

**Is the reading rule sufficient?** Almost (appropriate for a non-gating diagnostic), but tighten **3 small ambiguities** to close forking paths:
1. **Pin the exact paired metric(s) per panel:** State which exact metric(s) and paired test from 14.1 trigger `p < 0.01` on `zˤ`, `full q`, and `parent languages` (testing multiple metrics across 12 panels at `p < 0.01` without pinning the primary metric invites false positives).
2. **Define the cross-cell summary:** `"EMA CHANGES THE READING"` is only defined per arm × step × panel cell. Specify how the 8 primary cells summarize whether the 2k reversal persists at 3k–4k: separate **gated-verdict flips** from **within-verdict `p < 0.01` shifts**, and report **sign agreement across the two seeds** (same direction vs opposite directions as at 2k).
3. **Add the threshold + anchor rule for Swahili:** The *Prediction* states `within 0.02`, but the *Reading* gives no threshold for the EMA-window check. Move the threshold (e.g., `|RAW − EMA| > 0.02`, or 16.1's exact bar) into the Reading and confirm the anchor subtraction uses matched anchor weights (consistent with 16.1).

**Confound checks:** Confirm exact **evaluator pin** and **prompt/token set** parity with Section 16's EMA panels (required for valid pairing), and confirm `K0X` (worker 2) and `K0Xb` (worker 1) are each evaluated on the same worker/stack that produced their paired EMA panels.
