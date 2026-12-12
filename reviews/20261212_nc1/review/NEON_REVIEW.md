### 1. Modifier marking transfer vs. base-consonant instability across seeds

**(a) Reading**
The marking–identity divergence is primarily an **unconstrained out-of-distribution (OOD) shift from sibilance toward the trained emphatic distribution**, amplified by **what the pair probe actually detects**.

Two patterns in the raw tables point directly to this:
1. **Plain `z` is intact in the bad seed.** In `Bonly-s2`, `twin ok` on plain `z` is `24/24` (higher than `s1`'s `23/24` and `s3`'s `20/24`). The backbone has not forgotten how to synthesise `z`; the failure occurs specifically at the unseen composed point `(core=z, mod=phar)`.
2. **The error distribution in `Bonly-s2` is not random noise—it is systematic loss of sibilant stridency and drift toward `ðˤ` and backed vowels.** In `Bonly-s2` on `zˤ`, `38/150` tokens are decoded as voiced *non-sibilant* obstruents (`v:21, ð:13, d:4`) and `47/150` as backed/central vowels or deletion (`ɔ:17, del:16, o:9, ə:5`). Simultaneously, on `sˤ`, `Bonly-s2` and `s3` gain marking over `s1` (`30` and `34` vs `19`) while losing `id(s)` (`35` and `42` vs `49`) and picking up voiceless *non-sibilant* `f` (`10` and `6` vs `0` in `s1`). In `Bonly`, the only trained emphatic fricative is non-sibilant `ðˤ` (and `Bonly-s2` fits `ðˤ` best: `16/27` decoded `ð` vs `12/27` in `s1`). Meanwhile, the pair probe responds strongly to adjacent-vowel F2 lowering (backing), which *survives or intensifies* when consonant stridency collapses—so probe marking stays high (`108/150`) even when the consonant turns into `v/ð/ɔ/deleted`.

**(b) Live alternative explanations**
1. **E1 — Modifier gain / norm overshoot (encoder scalar):** `Bonly-s2` learned a larger effective norm $\|\Delta_{\text{phar}}\|$ than `s1`, pushing `zˤ` past the sibilance cliff already seen in the `s1` strength sweep (`id(z)` drops `0.75 → 0.47 → 0.20` from `1.0×` to `1.5×`, while `sˤ` still gains at `1.5×`). This matches `s2`/`s3` having higher `sˤ` marking than `s1`.
2. **E2 — Non-sibilant directional leakage in $\Delta_{\text{phar}}$ (encoder geometry):** Because `Bonly` trains $\Delta_{\text{phar}}$ only on `{ðˤ, tˤ, rˤ}` (zero sibilants), the learned modifier vector is not orthogonal to `[+sibilant]`; across seeds it picks up a variable component pointing toward non-sibilant dental/labiodental frication (`ð/v/f`).
3. **E3 — OOD extrapolation in the interaction term:** Zeroing the interaction term was only reported for *marking* on one seed (`0.73 → 0.69`), not for *base identity* on `Bonly-s2`. An interaction term trained only on `{ðˤ, tˤ, rˤ}` can corrupt `(z, phar)` arbitrarily on an unseen base.
4. **E4 — Backbone OOD attractor capture:** Joint-scope fine-tuning updates the whole backbone for 1,000 steps with no supervision near `e(z) + Δ_phar`. Stochastic batch/replay order can expand the backbone's `ðˤ` (or vowel-only) attractor basin over `e(z) + Δ_phar` in `s2` while leaving plain `e(z)` intact.
5. **E5 — Recogniser threshold / alignment cliff (partial evaluator artefact):** Pure evaluator failure is ruled out because `real zˤ` decodes `z` in `130/150` and `seen-s1..3` in `117–129/150`. However, a continuous drop in sibilant amplitude or shortening into the backed vowel could cross a sharp recogniser decision boundary (`z → v/ð/ɔ`), exaggerating a moderate acoustic weakening into a 117→41 cliff.

**(c) Cheapest separating experiments and predicted outcomes**
1. **CPU geometry + acoustics on existing checkpoints/audio (0 GPU-h):** Measure $\|\Delta_{\text{phar}}\|$, $\|\text{interaction}(z, \text{phar})\|$, and $\cos(\Delta_{\text{phar}}, e(\text{ð})-e(z))$ across `Bonly-s1..3`; measure 4–8 kHz frication energy and frication duration on `Bonly-s1..3` vs `real zˤ`.
   - *E1*: `s2` has strictly larger $\|\Delta_{\text{phar}}\|$ than `s1`.
   - *E2*: `s2` has higher projection onto `e(ð)-e(z)` / `-sibilant` direction.
   - *E5*: `s2` retains near-normal 4–8 kHz sibilant energy and duration despite `v/ð/ɔ` decodes.
2. **Within-seed `Bonly-s2` sweep: modifier scale `0.65`, `0.80`, and interaction-zeroed at `1.0` (`zˤ` panel, 3 gens = 0.25–0.35 GPU-h):**
   - *E1*: `0.65` or `0.80` recovers `both ≥ 70` (same peak as `s1` at `1.0`).
   - *E3*: Interaction-zeroed at `1.0` restores `id(z)` while keeping marking high.
   - *E2 or E4*: Neither scaling nor zeroing interaction finds a high-`both` operating point.
3. **Cross-seed encoder/backbone swap `Enc1+BB2` and `Enc2+BB1` on `zˤ` panel (2 gens = 0.20–0.30 GPU-h):**
   - *Mandatory control*: Check plain `z` (`twin ok`) and non-emphatic phone accuracy on the swapped models first. Because both seeds fine-tuned encoder and backbone jointly for 1,000 steps, representation drift can break a whole-encoder swap trivially. If plain segments degrade under whole-encoder swap, switch to **single-token encoder output patching** (`e_s1(zˤ)` into `BB2` and `e_s2(zˤ)` into `BB1`, checking `e_s1(z)` into `BB2` as alignment control).
   - *E1/E2/E3 (encoder)*: `Enc1+BB2` recovers `id(z)` (~100+) and `Enc2+BB1` collapses (~40).
   - *E4 (backbone)*: `Enc2+BB1` stays high (~100+) and `Enc1+BB2` collapses (~40).

---

### 2. Core-lane place composition failure (`q → k`) and whether `seen q` is a real `q`

**(a) Reading**
1. **Is `seen-s1 q` a real `q`? Almost certainly NOT—at minimum it is unestablished, and the tables strongly indicate a contrast-gaming / acoustic-shortcut failure.**
   - On `real q`, the recogniser decodes `q` in `33/54` (`61%`). On `seen-s1 q`, it decodes `q` in only `27/434` (`6.2%`)—a **10-fold drop**—while decoding `p` (`121`), `k` (`113`), and vowel/deletion (`del:40, a:32, ɔ:22` = `94`).
   - Critically, look at plain `k` (the twin): `parent` decodes `k` in `60/73` (`82%`), `qheldout` keeps `k` at `52/73` (`71%`), and **`seen-s1` collapses plain `k` to `26/73` (`36%`) with `ɡ` in `26/73` (`36%`)!** Because `qheldout` also saw Kabyle `/k/` rows and did *not* turn `k` into `ɡ`, the `k → ɡ` shift is linked specifically to training `q` (and the `q|k` twin-margin loss).
   - Notice the exact same signature on `ħ|h` in `seen-s1` and `qheldout`: `ħ` becomes `h` (`50/72`, `46/72`; `ħ` only `1/72`), while plain `h` collapses from `17/31` (`parent`) to `0/31` (`seen-s1`) and `5/31` (`qheldout`). Both core-lane contrasts show **push–pull twin distortion**: the model satisfies the twin-margin loss and fools the binary pair probe by warping the *plain* twin (`k → ɡ`, `h → erased`) and substituting a coarse, low-F2/weak-burst proxy (`p`/backed vowel for `q`, `[h]` for `ħ`) rather than synthesising the true target consonant.
2. **Why `qheldout` realises `q` as `k` (`376/434` vs `parent` `369/434`):**
   - Unlike pharyngealisation (a quasi-additive, manner-invariant tongue-root retraction cue spread onto adjacent vowels), **stop place of articulation is acoustically non-additive across manners**. Even if the parent or Kabyle donor contains uvular fricative/approximant `ʁ`, a uvular stop `[q]` requires a full dorso-uvular closure, silent gap, compact low-frequency transient burst (~1–2 kHz), and short VOT—none of which exist in `ʁ`. Neither a linear feature shift from `ʁ` nor an unconstrained neural backbone has a physical mechanism to extrapolate a new stop burst from a voiced fricative/approximant.

**(b) Live alternative explanations**
- **For `seen-s1 q` (`p:121, k:113, q:27` and `k → ɡ`):**
  1. **S1 — Acoustic shortcut + twin-margin collateral damage:** `seen-s1` produces a weak/diffuse grave burst + backed vowel (which sounds labial-like `[p]` or elided `a/ɔ`, triggering the `q|k` probe via F2 lowering/weak burst) and voices/lenites plain `k → ɡ` to widen the twin margin.
  2. **S2 — Recogniser domain mismatch on synthetic uvulars:** `[q]` and `[p]` share grave (low-frequency) bursts, short VOT, and low F2 transitions. If `seen-s1` produces a slightly weak/uncalibrated `[q]`, the recogniser might misclassify genuine uvular stops as `p` (though this does *not* easily explain `del/a/ɔ = 94/434` or the `10×` gap to `real q`'s `61%`).
  3. **S3 — Kabyle `/k/` spirantisation/lenition in the `q`-bearing rows:** In Kabyle, singleton `/k/` is frequently spirantised (`[ç]`), which could confuse the recogniser into `ɡ` if the `q`-containing rows disproportionately carry lenited `/k/` (testable immediately on `real k` decodes).
- **For `qheldout` (`k:376/434`):**
  4. **Q1 — Core encoder non-extrapolation:** Without `q` rows (and only 13 pretraining rows), `e_qheldout(q)` stays geometrically close to `e(k)` (tiny uvular weight or nonlinear core interaction).
  5. **Q2 — Backbone cannot realise an unseen stop place:** Even given a valid `q` vector, `qheldout`'s backbone defaults to `k` because it never trained on uvular stop bursts.
  6. **Q3 — Invalid reference:** If S1 holds, `0.05 vs 0.78` is not a valid test of `q` composition at all—it only shows `qheldout` did not learn `seen-s1`'s shortcut.

**(c) Cheapest separating experiments and predicted outcomes**
1. **CPU acoustic + decode audit + 20-pair listening check on `real`, `seen-s1`, `qheldout` (0 GPU-h):**
   - Print the full decode distributions of `real q` (the 21/54 non-`q` tokens) and `real k`; measure `||e(q) - e(k)||` and `cos(e(q)-e(k), e(ʁ)-e(ɣ))` in `parent`, `qheldout`, `seen-s1`; run the burst/F1/F2/VOT checks from Section 3.
   - *S1*: `seen-s1 q` lacks compact 1–2 kHz uvular burst / shows low/flat F1 (`p`-like) or missing bursts; `seen-s1` plain `k` shows prevoicing/negative VOT absent in `real k` and `qheldout k`.
   - *S2*: `seen-s1 q` matches `real q` on burst CoG + F2 drop + F1 rise despite `p` decodes.
   - *S3*: `real k` itself shows the same `ɡ` decode rate and voicing/spirantisation as `seen-s1 k`.
2. **Cross-model single-token encoder patch (`e_seen(q)` into `qheldout` backbone and `e_qheldout(q)` into `seen-s1` backbone, with `k` patched as alignment control; 2 gens = 0.20–0.30 GPU-h):**
   - *Gate*: Interpret as a test of *true `q`* only if Step 1 verifies `seen-s1` produces real `q` (at least on its `q`-decoded subset); otherwise it only separates encoder vs backbone for the probe shift.
   - *Q1 (encoder)*: `e_seen(q) → qheldout BB` reproduces `seen-s1`'s acoustic/probe shift; `e_qheldout(q) → seen-s1 BB` outputs `k`.
   - *Q2 (backbone)*: `e_seen(q) → qheldout BB` still outputs `k` (while patched plain controls stay intact).

---

### 3. Separating evaluator failure from acquisition failure on CPU

**(a) Protocol (speaker-disjoint, matched-sentence, vowel-stratified)**
- **Segmentation:** Do not use greedy recogniser symbols to define boundaries (misaligned consonants turn into `deleted` or `ɔ/a`). Use a matched transcript-anchored forced aligner / acoustic landmark detector (closure/burst release for stops; frication onset/offset for fricatives; vowel onset) run identically on `real` and `generated` audio of the same `(sentence, speaker)`. Report **landmark detection rate** (e.g., % tokens with a detectable burst or frication interval) as a first-class metric—missing landmarks directly quantify deletion/lenition.
- **Speaker-disjoint calibration on real speech:** Leave-One-Speaker-Out (or K-fold speaker-disjoint) CV on real Kabyle recordings—zero speaker overlap between calibration fit and test. Normalise features **within speaker** (e.g., dB relative to adjacent vowel; formant offsets relative to speaker vowel mean) and **stratify by following vowel class** (front/unrounded vs back/rounded—pharyngealisation and uvularity drop F2 by 300–600 Hz before `/i, e, a/` but barely move F2 before `/u, o/`).
- **Calibration gate:** A feature set passes only if speaker-disjoint ROC-AUC / balanced accuracy separates the target from **every relevant confuser** on real speech (not just the binary twin): `q` vs `{k, p, vowel}`, `k` vs `{ɡ, q}`, `zˤ` vs `{z, sˤ, v/ð, vowel}`.
- **2×2 diagnostic rule on matched `(real, gen)` pairs:**
  - Real separates cleanly + `gen` lands in real target distribution + recogniser fails $\Rightarrow$ **Evaluator failure**.
  - Real separates cleanly + `gen` lands in confuser distribution (e.g. `p` or `v/ð` or missing landmark) $\Rightarrow$ **Genuine acquisition/synthesis failure**.
  - Real fails to separate on the calibrated cue $\Rightarrow$ **Contrast/transcript underspecified in donor data** (check phonology/transcription, e.g., Kabyle `/k/` spirantisation).

**(b) Acoustic measurements and what each decides**

| Contrast | Measurement (CPU) | What it separates & diagnostic readout |
|---|---|---|
| `q / k / p / ɡ` | **Closure silence + burst presence & burst-to-vowel intensity (dB)** | Separates true stop from elision/vowel (`del:40, a:32, ɔ:22`) or spirantisation. Missing bursts in `seen-s1 q` confirm synthesis failure. |
| `q / k / p` | **Burst spectral CoG, peak frequency, and 0.5–2 kHz vs 2.5–6 kHz energy ratio (15–25 ms at release)** | `[k]` tracks vowel with mid/high peak (2.5–4 kHz before front V); `[q]` has a **compact 1–2 kHz peak**; `[p]` has a **weak, diffuse/flat low-frequency burst** (<1.5 kHz). Separates real `[q]` from `[p]`-like collapse in `seen-s1`. |
| `q / k / p` | **Following-vowel F2 onset (first 25 ms), F2 slope, AND F1 onset (vowel-stratified)** | `[k]` has high F2 onset (velar pinch); both `[q]` and `[p]` lower F2, **but `[q]` raises F1 onset (pharyngeal/uvular constriction) while `[p]` keeps F1 low/flat**. Directly separates `q` from `p`! |
| `k / ɡ` and `q / k` | **VOT & closure low-frequency periodicity (70–500 Hz HNR/energy relative to vowel)** | Separates voiced `[ɡ]` (prevoicing / negative VOT) from voiceless `[k]` (longer VOT) and unaspirated `[q]` (short positive VOT). Directly tests whether `seen-s1` plain `k → ɡ` (`26/73`) is real prevoicing. |
| `zˤ / z / v / ð / del` | **High-frequency frication energy (4–8 kHz dB relative to vowel) & >1 kHz spectral CoG** *(high-pass >500 Hz to strip voicing bar!)* | Separates **sibilants** (`z, zˤ, s, sˤ`: strong 4–8 kHz noise, >1 kHz CoG ~4.5–7 kHz) from **non-sibilants** (`v, ð, f`: weak flat noise) and **vowel/deletion** (near-zero >4 kHz noise). Directly tests whether `Bonly-s2` lost stridency. |
| `zˤ / z` and `sˤ / s` | **Adjacent-vowel F2 onset/offset drop & F1 rise (vowel-stratified)** | Direct measure of pharyngeal coarticulation. Jointly plotting `(4–8 kHz sibilance)` vs `(F2 drop)` separates "intact `zˤ` misdecoded by recogniser" from "backed vowel + dead sibilant" in `Bonly-s2`. |
| `zˤ / sˤ` | **Relative low-frequency periodicity during frication (70–500 Hz consonant minus adjacent vowel energy + CPP/autocorrelation), stratified by intervocalic vs cluster/final** | Explains & fixes the earlier voicing-rule failure (0.83–0.84 vs 0.85 gate: global unstratified thresholds fail on partial cluster/final devoicing). Directly tests `{zˤ, ðˤ}` holdout (`zˤ → s` 54/150). |
| `zˤ / del` | **Frication duration (ms, speaking-rate normalised)** | Separates genuine fricative (~65–100 ms) from swallowed/elided consonant (<35 ms, explaining `ɔ/o/del` in `Bonly-s2`). |

*(Addendum for NC1's Capability B: on `ħ / h`, measure 1–4 kHz frication intensity relative to vowel, frication presence on plain `h`, and adjacent-vowel F1 rise—this immediately tests whether `seen-s1` erased plain `h` and turned `ħ` into `[h]`.)*

---

### 4. Critique of the NC1 consolidation design

**(a) Reading**
NC1 is **capable of producing a clean negative** (if `A→B` loses A while `C_A` keeps it), **not a clean positive** for "one checkpoint can acquire A, then B, and keep A." Its confounds affect both the validity of Capability B and the causal attribution of retention or forgetting.

**(b) Concrete confounds**
1. **Capability B (`ħ|h`) is likely a contrast-gaming artefact, not a real pharyngeal fricative.** Across every existing arm trained on `ħ` (`seen-s1..3`, `Bonly-s1..3`, `qheldout`), `ħ` is decoded as `h` (`46–50/72`, `ħ` only `1/72`) while plain `h` collapses from `17/31` (`parent`) to `0/31` (`seen-s1`) and `5/31` (`qheldout`). Retaining a probe-only contrast achieved by erasing plain `h` does not establish consolidation of two phonetic capabilities.
2. **Phonetic non-independence of A (`Cˤ`) and B (`ħ, ʕ`).** `ħ` and `ʕ` are *pharyngeal* consonants that induce the same tongue-root retraction (low F2 / high F1) on adjacent vowels as pharyngealised emphatics! Training Stage B on `4,591` rows containing `ħ/ʕ` keeps exercising the backbone's pharyngeal vowel-backing machinery. This can **artificially prop up pharyngeal cues in `A→B`** (false retention that would fail on an unrelated capability B) *or* leak pharyngealisation into `B-only`.
3. **Missing pure-replay control (`A→Replay`).** NC1 replaced the original plan's `C` (replay-only continuation) with `C_A` (1,000 more steps *with A's rows*). If `A→B` forgets A while `C_A` retains A, you cannot distinguish: (i) interference from acquiring `ħ/ʕ`, (ii) interference from plain Kabyle `z/s` rows without emphatics, or (iii) generic forgetting from 1,000 steps of parent-language replay + weight drift.
4. **Whole-row exclusion skews utterance length, speakers, and plain-segment balance.** Dropping `5,081/9,793` (`52%`) emphatic rows and `4,591/9,793` (`47%`) `ħ/ʕ` rows disproportionately eliminates **longer sentences** (since occurrence probability grows with length). Thus `A-only` and `B-only` train on systematically shorter utterances than `J`, directly confounding EOS/frames-at-cap and possibly speaker mix.
5. **Raw weights vs. EMA handoff.** Stage 1 starts from anchor EMA, but Stage 2 (`A→B`, `B→A`, `C_A`, `C_B`, `A→J`) starts from Stage 1's **raw weights**. If Stage 1 is evaluated on EMA (or if raw weights sit noisier than EMA), restarting an optimiser from raw weights introduces an immediate perturbation unrelated to Stage B.
6. **Single seed (`n=1`) with an under-estimated noise band (`18`).** The threshold `18` comes from the range of 3 in-distribution `seen` seeds (`100–118`), whereas OOD `zˤ` spread across 3 seeds was `55` (`25–80`), and `seen-s1` had `8/24` twin FA vs `1/24` in `s2/s3`. A 2-stage sequential run with `n=1` seed has high risk of misclassifying seed noise as `PARTIAL` or `FORGOTTEN`.
7. **Machine confounding and weak preservation proxy.** `A-only` trains/generates on machine 1 and `B-only` on machine 2; without bit-level or cross-machine generation checks, machine effects confound A vs B. Using only replay-dev loss for the 7 parent languages misses parent EOS/intelligibility regressions.

**(c) Single most valuable extra arm or readout**
- **Most valuable readout (0 GPU-h CPU + 0.10–0.15 GPU-h if EMA/raw not both generated):** CPU acoustic audit of `A-only` and `B-only` (`ħ` vs `h` frication, plain-`h` erasure, filtered-split utterance length/speaker skew) plus **`A-only` raw-vs-EMA comparison** on `zˤ`.
- **Single most valuable extra arm (`~0.55 GPU-h`: 0.25 training + 3 panels):** **`A→Replay` (1,000 steps from `A-only` on parent-language replay ONLY, zero Kabyle rows).**
  - *If `A→B` forgets A and `A→Replay` also forgets A*: forgetting is generic continuation/replay drift, not Stage-B conflict.
  - *If `A→B` forgets A and `A→Replay` retains A*: forgetting is specifically Stage-B Kabyle/B interference.
  - *If `A→B` retains A while `A→Replay` forgets A*: exposes the `ħ/ʕ` pharyngeal-overlap confound (Stage B covertly rehearsed pharyngeal acoustics).

---

### 5. Ranking mechanisms for forgetting / identity loss (by expected information per GPU-hour, ≤ 5)

Ranked within the ~6 GPU-h budget (no new infrastructure):

1. **Freeze modifier lane + low core-encoder LR (`0.1×`) during Stage B (`A→B`)** *(~0.55 GPU-h: 0.25 train + 3 panels; if CPU geometry shows `e(ħ)` is already well-separated from `e(h)` in `A-only`, freeze the entire encoder).*
   - *Separates:* Encoder-drift forgetting vs backbone-drift forgetting of A, **and** tests whether protecting core embeddings stops plain-`h` destruction (`0/31`) during B acquisition.
   - *Predicted outcomes:* Retention restored $\Rightarrow$ forgetting lives in encoder overwrite (cheap fix). Still forgotten $\Rightarrow$ backbone forgets how to read a frozen $\Delta_{\text{phar}}$ (need backbone regularisation or rehearsal). Highest mechanistic clarity per GPU-hour, zero new loss code.

2. **Small-share A-row rehearsal (10% emphatic donor rows mixed into Stage B)** *(~0.55 GPU-h: 0.25 train + 3 panels; data-mix change only).*
   - *Separates:* Whether retention requires full joint retraining (`A→J`, ~52% emphatic rows) or only a tiny episodic buffer (analogous to parent replay).
   - *Predicted outcomes:* `10%` matches `A→J` $\Rightarrow$ consolidation scales with small stored buffers; `10%` fails while `A→J` passes $\Rightarrow$ forgetting is sensitive to plain-vs-emphatic ratio / twin-margin balance.

3. **Audio-free self-anchor / self-rehearsal on A's pairs (NOT raw twin-margin without A's audio!)** *(~0.60 GPU-h: 0.25 train + 3 panels; small trainer change + smoke).*
   - *Critique of "twin-margin kept for A's pairs without A's audio":* Keeping an ungrounded twin-margin push on A's pairs *without* A's acoustic reconstruction pull is dangerous—it only pushes `e(zˤ)` away from `e(z)` in encoder space (already tested cleaner by Rank 1) or pushes acoustic states arbitrarily, risking **worse base-identity collapse** (driving `zˤ` past the sibilance cliff or warping plain `z`, just as `ħ|h` erased plain `h`).
   - *Better audio-free test:* **Self-rehearsal** (generate synthetic audio for ~10% A texts using `A-only` on GPU for ~0.10 h and mix as replay in Stage B—zero trainer code change!) or L2 anchoring of Stage-B encoder/backbone states to frozen `A-only` on A texts.
   - *Separates:* Whether A can be retained **without storing real donor audio** (pure parametric/self-generated consolidation).

4. **Restricting trainable backbone scope in Stage B (e.g., freezing lower/acoustic decoder layers, training only upper conditioning/cross-attention + input projection)** *(~0.55 GPU-h).*
   - *Separates:* Whether A's acoustic realisation and B's acquisition can be compartmented across backbone depth, vs requiring full-backbone plasticity.
   - *Why ranked #4:* Lower information/GPU-h than #1–#2 until #1 shows whether forgetting is even in the backbone, and scope restriction often fails trivially by blocking B plasticity.

5. **Training-time identity regularisation for held-out modifier composition (modifier norm bound + removing/regularising the interaction term, or plain-twin base-posterior penalty)** *(~1.50 GPU-h for 3 seeds of `Bonly`—unreadable at 1 seed given the `80/25/65` spread!).*
   - *Why ranked #5 on info/GPU-hour:* Because single-seed joint `zˤ` is too noisy (`±55`), any training-time fix costs ≥3 seeds (~1.5 GPU-h). It should **not** be run until the cheap inference-only tests in Section 1 (0.45–0.65 GPU-h) prove whether identity collapse is scalar norm overshoot, interaction-term extrapolation, or backbone attractor capture.

---

### 6. Overstated or wrong interpretations in the bundle

1. **"VALIDATED: modifier MARKING of held-out emphatic sibilants" overstates what the probe validates.** In `Bonly-s2` (`marked 108`, `id(z) 41`, `v/ð/ɔ/del = 85`) and the `{zˤ, ðˤ}` holdout (`marked 0.59`, `id(z) 3/150`, `s 54/150`), the probe fires heavily when the segment is *no longer a voiced sibilant at all*. What is validated is that the modifier lane locally triggers a **probe-detectable pharyngeal cue (almost certainly adjacent-vowel F2 lowering)**—not emphatic sibilant realisation.
2. **"Every acquisition removes the twin false alarms" is factually false against the raw tables.** In `seen-s1`, `zˤ|z` twin FA is `8/24` (worse than `parent`'s `5/24`); `sˤ|s` twin FA is `6/45` (equal to `parent`'s `6/45`); and `ðˤ|ð` twin FA rises in *all three* `seen` seeds (`17/164, 20/164, 14/164` vs `parent` `7/164`, and `39/426` vs `28/426` on the q-panel). When a segment is *seen* in training, pharyngealisation leaks onto plain twins on some seeds.
3. **Recording `qheldout` as a `NEGATIVE` for core-lane composition violates your own evidence rules.** Because `seen-s1` (the positive control) only decodes `q` in `27/434` (`6.2%` vs `61%` real) and corrupts plain `k → ɡ`, the reference is unverified. Comparing `qheldout` to an unverified reference is **INCONCLUSIVE**, not NEGATIVE.
4. **Treating `ħ|h` in NC1 as "identity unverified" understates an active failure already visible in the tables.** Plain `h` dropping from `17/31` (`parent`) to `0/31` (`seen-s1`) while `ħ` becomes `h` (`50/72`) is not mere uncertainty about `ħ`'s quality—it is direct evidence of **twin destruction / label swapping**.
5. **The voicing-matched emphatic hypothesis ("keeps its base only if a trained emphatic obstruent shares its voicing") is already contradicted by your own data.** `Bonly-s2` *had* voiced `ðˤ` in training (and learned `ðˤ` better than `s1`: `16/27` vs `12/27`), yet still lost `z` (`41/150`), and the hypothesis already failed its pre-registered prediction on `sˤ`. A simpler unified explanation fits *both* joint holdouts: **unbalanced training sets leak average non-modifier features into $\Delta_{\text{phar}}$**—omitting `{zˤ, ðˤ}` leaves only voiceless emphatic obstruents (`tˤ, sˤ`), leaking voicelessness (`zˤ → s`); omitting `{zˤ, sˤ}` leaves only non-sibilant emphatic fricative (`ðˤ`), leaking non-sibilance (`zˤ → v/ð`, `sˤ → f`).
6. **`tˤ` and `ðˤ` are poor secondary readouts as currently scored.** `parent` already scores `7/8` (`z`-panel) and `23/38` (`q`-panel, `1/58` FA) on `tˤ|t`—leaving little headroom to measure acquisition. On `ðˤ|ð`, `real` plain `ð` is decoded `ð` only `56/164` (`34%`), showing the recogniser barely tracks plain `ð`.
7. **Minor internal discrepancy to fix:** The `{zˤ, ðˤ}` holdout reports `decoded z 3 of 150` (`0.02`) in the 2026-12-12 measured section, but `decoded z 0.07` in the exploratory section of the same night.

---

### Concrete next experiments (≤ 8, total ~3.5–4.7 GPU-hours of ~6 remaining)

1. **CPU Acoustic, Geometry & Dataset Audit** *(existing `real`, `parent`, `seen-s1..3`, `Bonly-s1..3`, `qheldout`, plus NC1 `A-only`/`B-only`)*
   - *Decides:* (i) Whether `Bonly-s2`'s `zˤ` collapse is real 4–8 kHz sibilance/duration loss vs recogniser artefact; (ii) whether `seen-s1 q` has a real uvular burst + F1 rise or is `[p]`/lenition + prevoiced plain `k`; (iii) whether `ħ|h` in NC1 erases plain `h`; (iv) encoder norms/directions (`||Δ_phar||`, `||interaction||`, `||e(q)-e(k)||`) and NC1 row-length/speaker skew.
   - *Cost:* **0.00 GPU-h** (CPU only).

2. **Within-seed `Bonly-s2` Modifier Scale (`0.65`, `0.80`) + Interaction-Zeroed (`1.0`) Readout** *(`zˤ` panel, 3 gens)*
   - *Decides:* Separates scalar modifier-norm overshoot (sweet spot at `0.65–0.80`), interaction-term OOD corruption (recovery when interaction is zeroed), and directional/backbone attractor failure (neither recovers `both`).
   - *Cost:* **0.25–0.35 GPU-h**.

3. **Cross-seed `Bonly-s1` ↔ `Bonly-s2` Encoder/Backbone Swap (or Token-Level Encoder Output Patch if plain segments drift)** *(`zˤ` panel + plain-segment sanity check, 2 gens)*
   - *Decides:* Cleanly attributes seed-2 base-identity collapse to encoder geometry (`Enc2+BB1` fails) vs backbone OOD attractor capture (`Enc1+BB2` fails).
   - *Cost:* **0.20–0.30 GPU-h**.

4. **Cross-model `q`-Token Encoder Patch (`e_seen(q) → qheldout BB` and reverse, with `k` control)** *(`q` panel, 2 gens; interpret for true `q` only if Exp 1 verifies `seen-s1` acoustics)*
   - *Decides:* Whether `qheldout → k` is an encoder representation failure (core lane never moves `e(q)` off `e(k)`) or a backbone limitation (backbone cannot realise an unseen stop place even given a shifted vector).
   - *Cost:* **0.20–0.30 GPU-h**.

5. **NC1 Missing Controls: `A-only` Raw-vs-EMA Check + `A→Replay` Arm (1,000 steps parent replay only, zero Kabyle rows)** *(1 training + 3–4 panel gens)*
   - *Decides:* Eliminates raw-vs-EMA handoff confound; separates Stage-B donor interference from generic parent-replay drift; detects whether Stage B's `ħ/ʕ` covertly propped up pharyngealisation.
   - *Cost:* **0.65–0.85 GPU-h**.

6. **Encoder-Protected `A→B` (modifier lane frozen + `0.1×` core-encoder LR, or full encoder frozen if Exp 1 confirms `e(ħ)` is already separated)** *(1 training + 3 panels)*
   - *Decides:* Separates encoder-drift vs backbone-drift forgetting of A, and tests whether constraining core-encoder updates stops plain-`h` destruction during Stage B.
   - *Cost:* **0.55–0.65 GPU-h**.

7. **Minimal A-Rehearsal `A→B` (10% emphatic Kabyle rows mixed into Stage B)** *(1 training + 3 panels; skip if NC1's `A→B` already retains A cleanly)*
   - *Decides:* Whether sequential forgetting is prevented by a tiny episodic buffer (10% vs 0% `A→B` and ~52% `A→J`).
   - *Cost:* **0.55–0.65 GPU-h**.

8. **Conditional Multi-Seed Verification / Audio-Free Self-Rehearsal Branch** *(2–3 trainings + panels, selected ONLY after Exps 1–7)*
   - *Branch A (if Exp 6 or 7 recovers retention, or NC1 `A→B` lands near the noise band):* 2 additional seeds of the winning consolidation arm (confirms result above the `18–55` seed spread).
   - *Branch B (if Exp 7 succeeds and audio-free retention is needed):* 10% self-rehearsal `A→B` using `A-only`-generated audio (tests retention without storing real A audio, zero trainer changes).
   - *Branch C (if Exps 2–3 isolate encoder norm/interaction leak as cause of identity loss):* 3-seed `Bonly` with bounded modifier norm / no interaction term.
   - *Cost:* **1.10–1.60 GPU-h** (total across Exps 1–8: **~3.5–4.7 GPU-h**, leaving ~1.3–2.5 GPU-h margin).
