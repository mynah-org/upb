### 1. Amending G2’s plain-`s` preservation bar now

**Yes — as a clearly labelled amended (secondary) criterion alongside the preserved registered verdict, not as a replacement of it.**

- **Why the original bar is invalid:** A preservation gate whose floor (`>= 36/45`) sits *above* the untrained parent (`35/45`; real speech `40/45`) does not test preservation—it requires improvement over baseline. With $N = 45$ and $p = 35/45$ ($\text{SE} \approx 2.8$ tokens), even an arm with *zero* degradation fails `>= 36/45` more than half the time per seed, and fails in at least one of four seeds with probability $\approx 96\%$.
- **Why it cannot overwrite the registered verdict:** Because `PXZS1` and `PXZS2` (`37/45`, `33/45`) have already been opened, any tolerance chosen now that admits `33/45` is **post-hoc for seeds 1–2**, even though the flaw is objective and seeds 3–4 (plus `C1-F`) remain unopened.
- **Exact amended criterion (parent-referenced, paired on the same 45 tokens):**
  Let $n_{10}$ be tokens where the parent decoded `s` and the arm did not, and $n_{01}$ the reverse (net change $\Delta = \text{arm} - \text{parent} = n_{01} - n_{10}$):
  1. **Per-seed non-degradation:** net loss `parent - arm <= 5` (for `W2-HYBRID`: `>= 30/45`, $\le 11.1$ pp below parent) **and** exact one-sided McNemar test for degradation ($n_{10} > n_{01}$) does not reject at $\alpha = 0.05$. (Under zero degradation on `W2-HYBRID`, `>= 30/45` passes all four seeds $\sim 88\%$ of the time.)
  2. **Four-seed mean:** `mean(arm) >= parent - 2.5` (for `W2-HYBRID`: `>= 32.5/45`, $\le 5.6$ pp mean loss), catching systematic drift that single-seed bounds allow.
  3. **Marking leakage bar:** keep `plain s judged marked <= 4/45` per seed so any lost `s` cannot be pharyngealisation spillover.
  4. Apply the same parent-referenced rule symmetrically to `C1-F` using `W2-FLAT`’s measured parent baseline **before** opening `C1-F`.
- **How the four-seed verdict must be reported:**
  1. **Registered four-seed verdict (kept intact):** **NOT READABLE** (already locked by `PXZS2` failing registered G2 at `33/45 < 36`, per amendment rule 3), with `PXZS3`/`PXZS4` pass/fail on `>= 36/45` also stated.
  2. **Amended-G2 four-seed verdict (reported beside it):** state the outcome (`A`, `B`, `C1`, `C2`, or `NOT READABLE`) under the parent-referenced bar, explicitly marked *post-hoc for seeds 1–2, pre-registered for seeds 3–4*, **and** break out the unopened pair `PXZS3`/`PXZS4` as the strictly prospective check.
  3. **Discrepancy note:** document that `36/45` came from `plan_n2.json` rather than `W2-HYBRID`’s `35/45` baseline.

---

### 2. Does the same problem affect the other G2 bars or G3?

- **G2 — plain `z` kept `>= 20 of 24`: Yes (same bug, larger gap).** The untrained parent is **`18/24`** (real `24/24`), so the parent fails its own preservation gate by 2 tokens. It only passed in `PXZS1`/`PXZS2` (`23/24`, `24/24`) because training improved plain-`z` decoding; it remains a live trap for `PXZS3`/`PXZS4` and `C1-F`.
- **G2 — plain `s` judged marked `<= 4 of 45`: Yes.** The untrained parent is **`6/45`** (real `1/45`), failing the bar by 2 tokens. Training cleaned it up (`1/45` in both seeds), masking the miscalibration.
- **G2 — plain `z` judged marked `<= 5 of 24`: Borderline (zero headroom).** The parent sits directly on the threshold at **`5/24`** (real `1/24`), leaving no noise margin for an unchanged model, again masked only because training reduced it to `0/24`.
- **G3 — seen `q` judged marked `>= 40 of 109`: No.** G3 is an *acquisition* gate, not a preservation gate; sitting well above the parent (`10/109`; real `108/109`; `K0L`/`K0Lb` `58/58`; `PXZS1`/`PXZS2` `64`, `78`) is scientifically required to confirm that training learned a seen segment.
- **G3 — plain `k` judged `q <= 2 of 16`: Unverifiable from the table.** Both arms score `0/16`, but the parent’s own baseline is omitted (`—`). Check both `W2-HYBRID` and `W2-FLAT` parent levels before reading `C1-F`.

*(In short: all four G2 bars were imported without checking `W2-HYBRID`’s baseline; three of four fail or tie on the parent, and only plain `s` kept lacked a post-training acoustic cleanup to hide the flaw.)*

---

### 3. What the two-seed evidence actually supports (and its limits)

**Strongest honest sentence:**
> Across two seeds of one hybrid parent (`W2-HYBRID`) trained for 2,000 steps with plain supervision (`--twin-weight 0`) and all 1,218 `{zˤ, sˤ}` donor rows removed, the model produces both held-out segments well above parent baseline (`zˤ` joint `70` and `81` of `150` vs parent `31`; `sˤ` joint `19` and `22` of `57` vs parent `8`) with `z` base retention matching the parent (`115`, `112` vs `116`), plain twins unmarked (`0/24`, `1/45`), and causal control through the pharyngealisation modifier lane (`L = 91, 104`, collapsing to `5/150` at strength `0`) inside a narrow operating window that loses base identity above strength `1`—showing, under the exploratory decoder and pharyngealisation probe, that the twin loss is not necessary for this parent to compose `{zˤ, sˤ}` at 2,000 steps.

**Limits that must travel with this claim:**
1. **Exploratory (uncalibrated) base decoder:** Every joint count and plain-twin preservation score depends on an unvalidated decoder (real speech only reaches `130/150` decoded `z`, `121/150` joint `zˤ`, `40/45` plain `s`, `39/57` joint `sˤ`).
2. **Noisy probe baseline:** The pharyngealisation probe marks `38/150` (`25%`) of `zˤ` and `8/57` (`14%`) of `sˤ` on the untrained parent (plus `5/24` plain `z`, `6/45` plain `s`). While the collapse to `5/150` at strength `0` rules out mere parent false positives, absolute counts remain proxy-probe measurements, not human phonetic validation.
3. **One parent, one language, one contrast, no flat readout yet:** Zero estimate of parent-to-parent variance (`W2-HYBRID` only), one donor language and feature pair, and until `C1-F` is read, nothing attributes composition to the hybrid encoder rather than the backbone/plain recipe.
4. **Two seeds and narrow stability margin:** Only 2 of 4 seeds are open (split across worker 1 and worker 2), `PXZS2` dipped on plain `s` (`33/45`), and the two seeds already diverge sharply at strength `1.25` (`77` vs `36`) before both collapsing at `1.5` (`30`, `10`, falsifying prediction v).
5. **Unmatched twin comparison:** Existing twin arms ran 1,000 steps with targeted draws and different seeds, so these results refute twin *necessity* at 2k steps without establishing plain-vs-twin parity or superiority.

---

### 4. Single most informative follow-up next

**Choice: (c) Calibrated identity re-scoring of these same generations** (applied to `PXZS1–4`, `PFZS1–2` once `C1-F` finishes, both parents, and real speech).

**Reason:**
- **Internal validity is the bottleneck before scaling up:** Every headline number in both `C1` (`70 / 81`, `19 / 22`) and `C1-F`—and the very `33/45` dip that broke G2—rests on an **exploratory, uncalibrated base decoder**. Running **(b)** (a second hybrid parent) before verifying base identity risks spending training and readout budget replicating a measurement artifact, and still leaves every result tagged *exploratory decode*.
- **Option (c) is informative under every outcome of `C1-F`:** Whether `C1-F` returns `FLAT COMPOSES TOO` (making a second hybrid parent less urgent) or `FLAT DOES NOT` (making a second parent pair the next step after validation), calibrated re-scoring immediately upgrades all existing `C1` and `C1-F` audio at zero retraining cost and resolves whether `PXZS2`’s plain-`s` loss is real or decoder noise.
- **Why not (a):** With plain supervision already reaching `70 / 81` `zˤ` joint and `19 / 22` `sˤ` joint (matching or exceeding the 1k twin arms without base collapse), a 2,000-step twin partner only optimizes a term the pre-registered plan already slated to drop under outcome A; it does not resolve measurement validity or architectural generality.
