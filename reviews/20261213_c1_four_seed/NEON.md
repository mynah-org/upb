### 1. Audit of the three-part statement and confirmatory status of Statement 3

**Overall assessment:** The structure (preserving the registered `NOT READABLE` verdict beside an explicitly labelled amended verdict) is disciplined, but **Statements 2 and 3 both contain concrete overreaches and unfulfilled preconditions**:

- **Statement 1 (registered four-seed verdict: `NOT READABLE`)** is reported accurately and without softening. Keeping it intact is right.
- **Statement 2 (Outcome A under the amended gate)** is **premature as stated** for three specific reasons:
  1. **Unfulfilled amendment preconditions:** The amendment explicitly required that the parent's `plain k judged q` count be *"read and stated before G3's twin bar is applied"* (it is `—` in the four-seed table) and that the paired token table for McNemar be evaluated (still unwritten; see §2).
  2. **Unaudited dependency on `L`:** Outcome A requires $L \ge 60$, which depends on strength-0 generations that are `UNVERIFIED BY DESIGN` (derived weights deleted). That dependency is noted in the audit header, not carried into Statements 2–3.
  3. **Instrument overstatement:** Writing *"OUTCOME A — plain supervision composes the held-out pair"* drops the crucial qualifier *"under the exploratory greedy decode."*
- **Statement 3 (the prospective pair `PXZS3`/`PXZS4` alone):** The arithmetic is right—both seeds pass every untouched registered gate (including plain `s`: 41 and 40 $\ge 36$) and every Outcome A threshold (`zˤ` joint 71 and 86, mean 78.5; $L$ = 88 and 113; `sˤ` joint 24 and 20, mean 22). **However, it is NOT legitimate as a fully confirmatory result, and calling it *"the cleanest statement the block gives: two seeds read under untouched rules compose the held-out pair"* is an overreach:**
  - **What makes it partially legitimate:** Because `PXZS3`/`PXZS4` were **queued before** seeds 1–2 were read (identical recipe, no tuning from seeds 1–2, no optional stopping in generating them) and their tables were **unopened** when designated as a prospective check, there is no data peeking on seeds 3–4 themselves. As an unpeeked replication check under the original thresholds, it is genuinely reassuring.
  - **Why it is not confirmatory ("untouched rules" is inaccurate):** The pre-readout four-seed amendment explicitly ruled that *"the four-seed reading is the block's verdict"* and *"there is no fallback to a passing subset."* The decision to carve out `{PXZS3, PXZS4}` as a standalone pair was made **post hoc**, triggered specifically by seeing `PXZS2` fail G2. Conditionally promoting the unpeeked half of a four-seed block after the first half fails a gate introduces subset-selection asymmetry (had seeds 1–2 passed, `{PXZS3, PXZS4}` would never have been reported as a standalone verdict). It should be labelled a **prospective replication check on the remaining queued pair**, subordinate to the four-seed reading—not "the cleanest statement" or a confirmatory override—and it still inherits both the exploratory-decode and unverified-`L` caveats.

---

### 2. The McNemar argument — is it right, and what must still be computed?

**The algebra is right (conditional on exact 100% token-ID overlap with the parent).**
Let $(a, b, c, d)$ be the paired 2×2 counts on the same $n=45$ plain-`s` tokens ($a$: kept by both; $b$: kept by parent, lost by arm; $c$: lost by parent, gained by arm; $d$: lost by both). For `PXZS2` (33/45) vs. parent (35/45), assuming the parent also had all 45/45 tokens scored on the exact same token IDs:
$$a + b = 35,\quad a + c = 33 \implies b - c = 2,$$
with $0 \le c \le 45 - 35 = 10$. Setting $k = c + 1 \in \{1, \dots, 11\}$, we have $m = b + c = 2k$ discordant pairs and $b = k + 1$. Under $H_0$, the exact one-sided McNemar $p$-value for degradation is:
$$p = P(\mathrm{Bin}(2k, 0.5) \ge k + 1) = \frac{1}{2}\!\left(1 - \binom{2k}{k} 2^{-2k}\right).$$
Because $\binom{2k}{k} 2^{-2k}$ strictly decreases with $k$, $p$ is **strictly increasing** in $c$: it attains its exact minimum at $c=0, b=2$, where $p = 1/4 = 0.25$ (rising to $5/16 = 0.3125$ at $c=1$, up to $\approx 0.416$ at $c=10$). For `PXZS1`, `PXZS3`, `PXZS4` on plain `s` (37, 41, 40 $> 35$) and all four seeds on plain `z` (22–24 $> 18$), $b < c$, so one-sided degradation $p > 0.5$.

*(Note a design flaw in the amended gate itself: at $b-c = 4$, $\min p = 2^{-4} = 0.0625 > 0.05$; at $b-c = 5$ (`parent - 5 = 30`), $p < 0.05$ holds only at the single point $c=0, b=5$ ($p=0.03125$), since $c=1, b=6$ already gives $p = 8/128 = 0.0625$. For plain `z` (`parent - 3`), $\min p = 2^{-3} = 0.125$. Thus the McNemar clause is mathematically vacuous for plain `z` and nearly vacuous inside the plain-`s` floor.)*

**What must still be computed:**
1. **Verify parent coverage and exact token-ID intersection** on both panels (45/45 plain `s`, 24/24 plain `z`). If the parent missed even 3 plain-`s` tokens that `PXZS2` kept, the paired intersection could have $b - c = 5$ and $p = 0.03125 < 0.05$, invalidating the marginal bound.
2. **Write out the actual paired $(a, b, c, d)$ tables and exact $p$-values** for all four seeds vs. parent—not just to satisfy the gate text, but to inspect **symmetric churn** $(b+c)/n$. Losing 2 and gaining 0 ($b=2, c=0$) is mild variance; losing 12 of the parent's 35 working plain-`s` tokens and gaining 10 others ($b=12, c=10$) would indicate instability masked by a flat marginal.
3. **Error-type breakdown of degraded tokens ($b$):** Report what the lost plain-`s` tokens decoded as (since probe marking is only 1–2/45, they were not mostly pharyngealised—check whether they became `z`, deletions, or other fricatives, and whether the same token IDs fail across seeds).
4. **The missing parent `plain k judged q` count** on the ħ/q sub-panel (explicitly required by the amendment).
5. **Re-run the entire paired McNemar table on the calibrated identity labels** once calibrated re-scoring completes; a shift of even 3 tokens in `PXZS2` relative to the parent changes the test outcome.

---

### 3. Strongest supported sentence, three main limits, and overclaim sentence

**Strongest supported sentence:**
> Across four seeds of plain supervised fine-tuning (2,000 steps, no twin-margin loss) from a single hybrid-encoder parent with all pharyngealised sibilants (`zˤ`, `sˤ`; 1,218 rows) excluded from training, every seed consistently raises held-out `zˤ` (70–86/150 vs. parent 31) and `sˤ` (19–24/57 vs. parent 8) joint realization under the calibrated feature probe and exploratory greedy phone decode—preserving base-`z` decoding (110–117 vs. parent 116) and plain-twin separation while dropping the mark when the pharyngealisation vector is zeroed ($L = 88\text{–}113/150$)—satisfying Outcome A under the post-hoc parent-referenced gate (and every untouched registered gate in the two prospective seeds, alongside a registered four-seed verdict of `NOT READABLE`).

**Three most important limits:**
1. **Uncalibrated identity measurement and noisy probe baseline:** All base-identity counts, joint counts, and the plain-`s` gate failure rest on an uncalibrated exploratory greedy decode (which can absorb misarticulated/neighboring segments into `z` or `s`), while the pharyngealisation probe already marks 25% of held-out `zˤ` tokens on the untrained parent (38/150; 31 joint).
2. **No attribution to architecture, training recipe, or general composition:** All four seeds share one hybrid-encoder parent, one language, and one held-out sibilant pair, without the flat-encoder comparator (C1-F), a second parent (C1-P2), or a matched 2,000-step twin-term baseline. The readout cannot separate encoder architecture from backbone/data effects or generalize beyond this pair and parent.
3. **Procedural and audit caveats on the verdict and lane effect:** The registered four-seed verdict is `NOT READABLE` (the parent-referenced gate and the standalone prospective-pair check were defined after viewing seeds 1–2), the paired McNemar tables and parent `plain k judged q` baseline remain unwritten, and the strength-sweep generations—including strength 0, on which $L$ and therefore Outcome A depend—are `UNVERIFIED BY DESIGN`.

**Sentence that would be an overclaim:**
> Four seeds confirm that plain supervised training on the hybrid encoder compositionally generalizes pharyngealisation to unseen segments without needing a twin-margin objective.

*(Overclaims confirmatory status, attributes causality to the hybrid encoder before C1-F, generalizes beyond one parent/language/pair, treats exploratory-decode gains as verified compositional feature transfer, and dismisses the twin-margin objective without a matched comparison.)*

---

### 4. Mechanistic reading of the strength sweep and the single discriminating readout

**What the strength sweep says mechanistically:**
1. **Active suppression of contextual leakage at strength 0:** At $s=0$, `zˤ` marking and joint both drop to **5–8/150**—far *below* the untrained parent's 38 marked / 31 joint (and plain `z` drops from 5/24 to 0/24). Fine-tuning actively sharpened plain-`z` realization and suppressed spurious pharyngealisation from surrounding Arabic context; at $s=1$, the mark is genuinely routed through row 22 rather than carried passively by context.
2. **Graded sensitivity up to $s=1$, not a binary switch:** Joint climbs smoothly across $0 \to 0.5 \to 0.75 \to 1.0$ (5–8 $\to$ 15–29 $\to$ 39–65 $\to$ 70–86), showing the backbone responds continuously to the *magnitude* of the pharyngealisation vector along that direction.
3. **Narrow inverted-U operating point driven by non-orthogonality / off-manifold base collapse, with seed-specific gain:** Above $s=1$, joint collapses because base `z` is lost—and notice the **exact rank-order inversion** between strength-1 marking and strength-1.25 survival across all four seeds:
   - `PXZS1`: marked 96 at $s=1$ $\to$ joint **77** at 1.25, **30** at 1.5
   - `PXZS3`: marked 96 at $s=1$ $\to$ joint **52** at 1.25, **10** at 1.5
   - `PXZS2`: marked 109 at $s=1$ $\to$ joint **36** at 1.25, **10** at 1.5
   - `PXZS4`: marked 119 at $s=1$ $\to$ joint **16** at 1.25, **3** at 1.5
   
   The seeds sit along the same inverted-U curve shifted by their effective gain on row 22: the highest-gain seed (`PXZS4`) is already near saturation at $s=1$ and falls off the base-identity cliff immediately at $s=1.25$, while the lowest-gain seed (`PXZS1`) peaks at $s=1.25$. Mechanistically, the pharyngealisation direction is **not orthogonal** to base-segment identity (pushing past training norm $1.0$ pushes `z` out of its basin, likely into a seen pharyngealised neighbor such as `ðˤ`/`dˤ` or off-manifold distortion—compounded by the fact that the sweep scales row 22 sentence-wide on all pharyngealised segments, not only the target token).

**Single additional reading on existing checkpoints/audio to discriminate the two hypotheses:**
- **Counterfactual modifier injection on the 24 plain-`z` twin sentences using the existing 2,000-step `PXZS1-4` checkpoints:** synthesize the existing 24 plain-`z` sentences with row 22 switched **ON** at strength 1 solely on the plain-`z` token (no other pharyngealised segments scaled), and score with the exact same calibrated `zˤ` probe and decoder.
- **Why this single reading discriminates cleanly:** The existing strength-0 vs. strength-1 sweep only proves row 22 is *necessary* inside Arabic `zˤ` lexical/coarticulatory contexts. The 24 plain-`z` twin sentences remove the `zˤ` context (baseline marking at strength 1 is **0/24** in all four seeds) while keeping the probe inside its already-validated Arabic domain:
  - Under **"modifier vector carries the feature compositionally"**, injecting row 22 into plain-`z` contexts is *sufficient*: marking and joint should jump from 0/24 to roughly the held-out `zˤ` rate (~60–75% marked, ~45–55% joint, i.e., ~11–14/24 joint) with base `z` preserved.
  - Under **"context-conditioned variant of `z` triggered by the vector's presence"**, removing the `zˤ` context should collapse the effect—marking stays near baseline or far below the held-out `zˤ` rate (or base `z` breaks without coherent pharyngealisation).
  *(If a follow-up sanity check on non-Arabic context is later needed, applying row 22 to `z` in the existing parent-language texts removes Arabic phonotactics entirely, though it would require acoustic F2/F1 verification rather than the Arabic-calibrated probe.)*

---

### 5. What else is needed for this parent, and the minimal calibrated-identity protocol

**What else is needed before calling the result *established for this parent*** (beyond C1-F and C1-P2, which address architecture and cross-parent generality rather than this parent):
1. **Calibrated identity re-scoring** of existing audio (below).
2. **Closing the open gate/audit items:** (a) paired 2×2 tables $(a,b,c,d)$ and exact McNemar $p$-values with verified 100% token-ID overlap against the parent; (b) parent's `plain k judged q` count; (c) **parent-language recognition retention** for `PXZS1-4` (listed in the pre-registration, absent from the readout tables); (d) **`sˤ` base retention and strength-0 check** (currently only `sˤ` joint is reported, with no separation of `sˤ` marked vs. decoded `s` or lane effect); and (e) **verifiably audited strength-0 runs** (hashing the scaled weights before deletion or logging a deterministic inference-time scale flag) so Outcome A's $L \ge 60$ requirement does not rest on `UNVERIFIED BY DESIGN` artifacts.
3. **One probe-independent / sufficiency check:** Either the plain-`z` counterfactual injection (§4) or an acoustic/blinded-listening spot-check on a stratified sample of calibrated-joint tokens, ensuring the gain is not an artifact shared by the probe (which already marks 38/150 on the untrained parent) and decoder.

**Minimal calibrated-identity protocol (fixed in advance, zero new training):**
- **Data (existing audio, scored in one frozen/pinned pass, no tuning on `PXZS1-4`):**
  - Primary arms: `PXZS1-4` (2,000 steps, RAW, strength 1) on both `zˤ` (150 `zˤ`, 24 plain `z`, plus the 27 seen `ðˤ` tokens already on the panel) and `sˤ` (57 `sˤ`, 45 plain `s`) panels.
  - Mandatory controls: (i) **real speech** (upper anchor / scorer validity check); (ii) **untrained hybrid parent** (baseline anchor $P_s, P_z, J_{z,\text{parent}}, J_{s,\text{parent}}$); (iii) **seen-segment plain-supervised reference `K0L`/`K0Lb`** (in-distribution ceiling for this recipe/parent); (iv) **`PXZS1-4` strength-0 audio** (negative modifier control).
- **Pre-opening instrument check (computed on real speech, `K0L`/`K0Lb`, and parent BEFORE opening `PXZS1-4`):**
  - Real-speech base recall: `z` on real `zˤ` $\ge 85\%$ ($\ge 128/150$) and on plain `z` $\ge 90\%$ ($\ge 22/24$); `s` on real `sˤ` $\ge 80\%$ ($\ge 46/57$) and on plain `s` $\ge 85\%$ ($\ge 38/45$).
  - Neighbor-discrimination check: real `ðˤ` (the 27 tokens on the panel) decoded as `z` $\le 15\%$ ($\le 4/27$), verifying the calibrated decoder does not fold seen `ðˤ` into `z`.
  - Lock the calibrated parent values ($P_s, P_z, J_{z,\text{parent}}, J_{s,\text{parent}}$) in writing before opening `PXZS1-4`.
- **Pre-fixed decision thresholds (using `calibrated joint = probe marked AND calibrated base`):**
  - **UPGRADE (established for this parent):**
    1. All 4 seeds pass calibrated parent-referenced G2 (plain `s` kept $\ge P_s - 5$ per seed, 4-seed mean $\ge P_s - 2.5$; plain `z` kept $\ge P_z - 3$ per seed, mean $\ge P_z - 1.5$; exact paired McNemar one-sided $p \ge 0.05$ on verified 100% overlapping token IDs; leakage $\le 4/45$ and $\le 5/24$).
    2. Held-out `zˤ` calibrated joint: 4-seed mean $\ge 60/150$, min seed $\ge 45/150$, every seed $\ge J_{z,\text{parent}} + 25$, calibrated base-`z` recall $\ge 100/150$ in all 4 seeds, and calibrated strength-0 `zˤ` joint $\le 15/150$ (preserving $L \ge 60$).
    3. Held-out `sˤ` calibrated joint: 4-seed mean $\ge 20/57$, min seed $\ge 12/57$, and every seed $\ge J_{s,\text{parent}} + 8$.
    4. **Non-substitution guardrail:** On held-out `zˤ`, calibrated substitutions into seen pharyngealised neighbors (`ðˤ`, `dˤ`, `tˤ`) remain $< 20\%$ per seed (and far below `z` recall).
  - **OVERTURN (refutes Outcome A for this parent):**
    - Calibrated `zˤ` joint 4-seed mean $< 45/150$ (or any seed $< 30/150$ or within 15 tokens of $J_{z,\text{parent}}$), OR calibrated base-`z` recall $< 90/150$ in $\ge 2$ seeds (showing the exploratory decode hid base collapse into `ðˤ`/other segments), OR calibrated `sˤ` joint mean $< 12/57$, OR calibrated plain-`s`/`z` fails the parent-referenced floor / paired McNemar ($p < 0.05$) across seeds. *(Intermediate values—e.g. `zˤ` joint 45–59 or `sˤ` 12–19 or seed split—downgrade the result to C2 rather than upgrading or overturning.)*

---

### 6. Implications for Track C

Provided calibrated identity re-scoring upholds C1, this result shifts Track C's central question away from the **training objective** and onto **representation, architecture, and operating-point stability**: plain supervised training at 2,000 steps already attains higher and far less seed-volatile held-out `zˤ` joint scores (70–86/150 with intact base `z` in every seed) than the earlier 1,000-step twin-term holdouts (25–80/150), showing that the twin-margin term is not required to produce held-out composition on this parent and pair and should be removed from the default baseline as pre-registered. At the same time, because C1 is an unmatched bundle comparison on one parent, one language, and one sibilant pair—and reveals a sharp base-identity cliff just above strength 1—it does not establish that the twin term is inert in general; rather, Track C should now organize around testing whether the factored hybrid encoder is the causal enabler (C1-F), whether plain composition transfers across parents, languages, and harder non-sibilant feature combinations (C1-P2 and subsequent holdouts), and why modifier scaling collides with base identity above strength 1, reserving the twin-margin objective for targeted ablations if plain supervision fails on a flat encoder, a harder holdout, or when trying to widen the narrow working point.
