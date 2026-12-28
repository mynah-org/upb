# EOS forensics 2 — the two false cuts, a revised causal gate, and its controls

Date: 2026-12-28 · Status: **PROVISIONAL** (single-author analysis, no
independent review yet, **no human listening was done** — every statement
rests on frame-energy measurements and manifest recogniser fields, as in
run 1). · Companions: `mitigation2.py` (revised gate), `test_mitigation2.py`
(23 tests), `analyze_forensics2.py` + `results2.json` (panel evaluation,
regenerated here read-only from `reviews/20261228_forensics/taxonomy.json`
and the raw wavs in `~/Downloads/UPB_listening_20261227`). · Run 1 is not
modified; comparisons reuse its taxonomy and simulation stops verbatim
(savings recomputed as `duration − stop`; ≤0.06 s rounding vs run 1's
codec-frame rounding, e.g. v1-proxy 52.20 s here vs 52.19 s in run 1).

## Headline findings

1. **The two run-1 false cuts are different failure mechanisms.**
   `fr__fr__5232_2432_000076_altB` is a genuine content loss: a 0.92 s
   inter-phrase pause tripped the fixed 0.64 s hangover after the
   span-proxy completion had already saturated, cutting 2.36 s of loud
   resumed speech (§1.1). `fr__fr__4336_3731_000004` is a 17.5 s
   non-termination pause followed by a loud burst; whether the burst is
   unemitted target content or repeated-tail babble cannot be decided
   from energy + whole-file recogniser fields, and the circumstantial
   evidence leans babble (§1.2) — in which case cutting in the pause is
   the *desired* serving behaviour and the speech_bounds-oracle "false
   cut" label is wrong.
2. **No causal energy rule can avoid the `4336` cut under the run-1
   proxy completion while retaining meaningful savings** (proof in
   §2.1): any hangover ≤17.52 s fires inside the pause; a hangover
   >17.52 s saves 0 s on every row (longest panel tail is 7.36 s). The
   revised gate therefore fixes `4336` only through its *completion
   contract* (present-but-incomplete blocks even the hard backstop),
   which avoids the cut iff the burst carries unemitted tokens — i.e.
   iff the favourable branch of an unresolved ambiguity holds.
3. **Revised gate v2** (pause-adaptive hangover + bounded
   possible-speech allowance + completion-conditional hard backstop;
   §2.2) removes the `5232_altB` false cut under the *same* proxy
   signal, keeps **zero false cuts on the 94-row check split** under
   that signal, and protects quiet terminal consonants / unvoiced
   endings / breaths in synthetic controls (§4) — at a real cost:
   legit saving under the proxy falls from 30.96 s to 19.58 s
   (**63.2 % retention**; nominal retention vs the run-1 52.2 s is
   71.1 %, but 21.24 s of that 52.2 s was stolen speech on the two
   false-cut rows, so the legit denominator is the honest one).
4. **Tails only** (19 excess rows): v2 under ideal token completion
   recovers 41.04 s of the 54.02 s oracle (76.0 %) with zero false
   cuts; under the proxy only 17.48 s (proxy-limited, as in run 1).
   Simple VAD baselines on the same tails: naive −35 dB-relative
   34.98 s legit / 0 false on this subset (but 3 false cuts panel-wide
   and non-causal), naive −50 dB 9.22 s / 0, causal energy-only v1
   40.68 s legit but 3.58 s stolen on one excess row (§5).

## 1. The two false cuts, individually

Both are `gate_h0.64_progress85` survivors from run 1 (stop >0.1 s before
the speech_bounds end). Frame levels are 20 ms dBFS (`speech_bounds`
`frame_levels`); segment/gap timings use the speech_bounds mask
(threshold `max(p10+10, p99−45)`, runs ≥2 frames), as in run 1.
Gate-confident timings (causal follower) differ from mask timings by
≤0.04 s on these rows and are noted where used.

### 1.1 `fr__fr__5232_2432_000076_altB` — loud resumed speech after a clause pause (genuine false cut)

| quantity | value |
|---|---|
| generated duration / frames | 12.32 s / 154 codec frames |
| speech_bounds end / trail | 12.10 s / **0.22 s** (nothing to save) |
| reference span / span ratio | 9.10 s / 1.314 (speaks 31 % long) |
| v1-proxy stop | **9.74 s** (`complete`) — 2.36 s of speech lost |
| proxy85 first = 1 | 7.88 s (span-based; ~4.2 s of speech still remained) |
| quiet-tail extent | 0.02 s (no quiet-tail involvement) |
| content (descriptive) | ASR recognises the full sentence incl. final `boussole`; PER 0.295 (invalid floor, descriptive only) |

Contour around the cut (0.2 s bins; `#` = above speech_bounds threshold,
`+` = above noise+3 dB, `.` below):

```
   8.74 med=-37.25 max=-29.41 |##########|   speech
   8.94 med=-50.50 max=-45.61 |##########|   speech decaying
   9.14 med=-65.80 max=-62.90 |.+........|   pause begins (last sb speech 9.12 s)
   9.34 med=-66.08 max=-64.86 |..........|
   9.54 med=-65.58 max=-64.43 |..........|
   9.74 med=-63.83 max=-62.67 |..+..+++..|   <-- v1 STOP fires here (9.12 + 0.64 - eps)
   9.94 med=-58.31 max=-27.74 |.....#####|   speech resumes (10.04 s)
  10.34 med=-40.53 max=-31.75 |##########|
  11.14 med=-25.61 max=-22.83 |.#########|
  11.94 med=-44.75 max=-37.23 |########+.|
  12.14 med=-66.71 max=-63.42 |..........|   file tail (0.22 s)
```

Speech segments ≥0.3 s gaps (mask): gaps of **0.70 s** (1.98–2.68),
**0.82 s** (4.42–5.24) and **0.92 s** (9.12–10.04) inside the utterance;
the fatal pause itself is floor-level (median −65.7 dBFS vs noise p10
−66.3, max −57.8). Resumed speech 10.04–12.10 s is full-level
(segment RMS −30.1 dBFS vs −30.7 for the pre-pause segment; median frame
levels −33…−35 dBFS) — plainly legitimate content, corroborated by the
whole-file ASR reaching the target's final token.

**Misjudged event:** an ordinary inter-phrase pause (0.92 s, silence at
the noise floor — not breath, not a quiet consonant, not a low-energy
tail) combined with completion-proxy saturation. The proxy marks
completion at 85 % of the *reference span emitted*; this row speaks
31 % longer than its reference, so the proxy saturates ~4 s early.
Fixed 0.64 s hangover < 0.92 s pause ⇒ cut. Energy-only v1 cuts this
row even earlier (2.62 s, inside the first 0.70 s gap).

### 1.2 `fr__fr__4336_3731_000004` — 17.5 s pause, then a loud burst (label unresolved)

| quantity | value |
|---|---|
| generated duration / frames | 27.84 s / 348 codec frames (no frame cap) |
| speech_bounds end / trail | 27.84 s / **0.00 s** (oracle saving 0 by construction) |
| reference span / span ratio | 9.02 s / 3.08 |
| v1-proxy stop | **9.18 s** (`complete`) — 18.66 s before sb end |
| proxy85 first = 1 | 7.96 s, inside the last pre-pause segment (7.94–8.54 s) |
| category (run 1) | `repetition_babble_suspected` (non-termination burst, rule R2) |
| content (descriptive) | no ASR transcript; recognised IPA 80 phones (clean sibling `4336…_altA`: 81 phones for the full sentence; used IPA 114) |

Contour: speech 0.08–8.54 s (mask gaps 0.34 s and **1.14 s** at
6.80–7.94 s), then silence **8.54–26.06 s** (17.52 s; median −73.55 dBFS
vs noise p10 −75.03, p90 −70.46, max −65.07), then a burst
**26.06–27.84 s** (1.78 s; median −30.07, max −18.16, ends loud at file
end). v1-proxy fires at 8.54 + 0.64 ≈ 9.18 s, deep inside the pause.
Acoustics of the burst (whole-segment): RMS −25.6 dBFS vs −24.2 for the
first segment; spectral centroid 1820 Hz vs 1603 Hz; high-band (≥4 kHz)
share 0.159 vs 0.104; zero-crossing rate 0.162 vs 0.102. In 0.25 s
slices it opens fricative-like (centroid 2660→2384 Hz, ZCR 0.335),
passes through a vowel-like centre (centroid 1183 Hz, ZCR 0.041), and
decays fricative-like at the end (RMS −34.9, centroid 3483 Hz) — i.e.
speech-*like* material, not a click or tone; its words cannot be
recovered from energy/spectrum alone.

Circumstantial balance (no listening, no time-aligned recognition —
**not a decision**): the pre-pause speech span (8.46 s) already matches
a full fluent rendering of this sentence (reference span 9.02 s; clean
sibling `_altA` span ratio 0.98), and the whole-file recognised IPA
(80 phones ≈ sibling's 81 for one full rendering) ends with a
duplicated final-word fragment (`…nɛpã eləfɑ̃ elefɑf`). That leans
*repeated tail / continuation babble*, where stopping in the pause is
correct serving behaviour. The alternative — first segment spoken fast
and truncated, burst carrying the true ending — cannot be excluded
without listening or segment-level recognition (a fast sibling,
`_altB`, renders the sentence in 6.24 s, so a fast partial first
segment is physically possible).

**Misjudged event (vs the sb oracle):** a non-termination pause. For
0.64 s after 8.54 s the waveform is causally identical to terminal
silence; only the future burst (or a token-progress signal saying
tokens remain) distinguishes it.

**No silence-quality cue exists.** Pause-silence and terminal-tail
level distributions overlap on every row measured: fatal-pause medians
sit at noise+0.5…+1.3 dB with p90 at noise+2.7…+4.2 dB, while excess-row
terminal tails sit at noise+1…+3.8 dB median (p90 ≈ noise+3…+5 dB).
A level-only "silence quality" discriminator between internal pauses
and terminal tails is therefore not available on this panel; §2 does
not use one.

## 2. Revised causal rule (mitigation2)

### 2.1 What cannot be fixed by energy — the `4336` bound

Under proxy completion (=1 throughout the 17.5 s pause), any causal
rule of the form "stop after H seconds without confident activity"
fires inside the pause for every H ≤ 17.52 s, and H > 17.52 s saves
0 s panel-wide (max trail 7.36 s). Level-hysteresis does not rescue
this: pause frames are mostly *below* even a noise+3.5 dB low threshold
(median noise+1.3 dB), so possible-speech allowance leaves the clock
running. **Avoiding `4336` under the proxy while retaining savings is
impossible, not merely untuned.** Avoidance requires the completion
signal to say "tokens remain" during the pause (true token progress,
not span proxy) *and* the hard backstop to respect that signal — and
even then it is the right behaviour only if the burst is content
(§1.2). A fixed longer hangover (run-1 h1.28) avoids `5232_altB`
(panel-wide false cuts 2→1) but not `4336`, at the cost of surrendering
tail seconds on every row; v2 instead adapts the hangover per
utterance (below).

### 2.2 Design (structural changes only; parameters fixed a priori)

Implemented in `mitigation2.py` (stdlib, 20 ms dBFS frames + completion,
mirroring run-1 API plus `None` = absent signal):

- **A. Pause-adaptive hangover.** Track the longest *completed*
  internal pause (≥0.24 s without confident activity, ended by resumed
  confident activity; a pause in progress never raises its own bar).
  `hangover_eff = min(max(0.64 s, 1.5 × max_completed_pause),
  1.92 s)`. Rationale: inter-phrase pause lengths scale with utterance
  rate/speaker, so the utterance's own completed pauses are the causal
  estimate of its pause distribution; the 1.5× factor covers
  pause-to-pause variability within an utterance, and the 1.92 s cap
  (= 3× base) bounds the saving surrendered after one long pause.
  Fixes `5232_altB`: completed 0.70/0.82 s pauses (gate-confident:
  final max 0.94 s) raise the effective hangover ahead of the 0.92 s
  fatal pause, which is therefore ridden over.
- **B. Dual-threshold possible-speech with bounded allowance.**
  Confident activity unchanged (`> max(noise+10, peak−45)`).
  *Possible* activity (`> max(noise_low+3.5, peak−55)` for ≥3
  consecutive frames — unvoiced fricatives, breath, quiet tails)
  pauses the hangover clock, cumulatively ≤0.5 s since the last
  confident frame; beyond that the clock runs, so continuous
  low-level noisy tails cannot hold the gate open. `noise_low` is
  updated only on non-confident frames (minima-controlled): the run-1
  follower drifts up ~5 dB/s during speech, which would lift the low
  threshold above a quiet fricative right after a vowel. This protects
  the quiet-consonant class (synthetic controls §4); it does **not**
  save either §1 cut (both fatal pauses are floor-level) and is not
  claimed to.
- **C. Completion-conditional hard backstop.** `completion=None`
  (absent) is now distinguished from a present float < min. The soft
  stop requires present completion ≥0.5 and `inactive_eff ≥
  hangover_eff`. The hard backstop (3.0 s) fires unconditionally
  **only if no completion signal has ever been present** (energy-only
  fallback). If a signal is present and says tokens remain, the
  silence gate never force-stops — termination belongs to the decoder
  EOS head / frame cap, because mid-utterance silence is causally
  indistinguishable from terminal silence at the energy level (§2.1).
- Unchanged from run 1: causal noise follower for the high threshold,
  loudest-so-far peak term, 0.3 s minimum-speech guard, and prefix
  causality (tested: future frames cannot change a past stop).

### 2.3 Design-visible vs check — mandatory disclosure

This analysis **did read run 1** (`FORENSICS.md`, `taxonomy.json`,
`mitigation.py`, tests) before designing v2, including the h1.28
aggregate row and §5 pause maxima (≤0.92 s outside the `4336` outlier).
That prior knowledge cannot be unseen and is **design-visible**.
Accordingly:

- **Design-visible rows:** the focal 2 (`5232_altB`, `4336`), whose
  contours §1 measures, plus the run-1 aggregate pause/quiet-risk
  statistics. Structural choices A–C were motivated by the two
  *mechanisms* (learned-pause hangover; completion contract), not by
  fitting numbers to these rows.
- **Not tuned on the panel:** every numeric parameter is either
  inherited from run 1's pre-stated brackets (base hangover 0.64 s,
  margins 10/45 dB, hard 3.0 s) or a round a-priori value fixed in
  `mitigation2.py` before the panel run (factor 1.5, cap 3×base =
  1.92 s, pause_min 0.24 s ≈ 12 frames separating closures from
  phrases, low margin +3.5 dB, allowance 0.5 s ≈ longest plausible
  final fricative/breath). No parameter was adjusted after seeing
  panel outcomes; the legit-saving cost reported in §3 is the cost of
  those frozen values.
- **Check split (reported in §3):** check-94 = all primary rows except
  the focal 2 (their outcomes were not consulted for parameter
  choice); secondary split fr-7 (design side, by language) vs
  non-fr-89. Caveat: check rows share language/panel/checkpoint with
  design rows — this is a within-panel split, not an external
  held-out benchmark.

## 3. Panel evaluation — does v2 avoid both cuts, at what saving?

Signal honesty: `v2_proxy` uses run 1's exact proxy85 construction, so
it is comparable to the run-1 52.2 s figure. `v2_ideal` uses oracle
token progress (completion = 1 at/after the speech_bounds end): a
**bound**, not an achievable signal — its zero false cuts are partly
by construction and it assumes the favourable branch for `4336`
(§2.1). `v2_energy1` = present completion 1.0 everywhere (v2 analogue
of run-1 `none`); `v2_absent` = no signal ever (hard-backstop
fallback). *Stolen* = seconds saved on false-cut rows; *legit* =
saved − stolen. Full tables in `results2.json`.

Primary 96 (run-1 comparators recomputed identically):

| method | saved s | stolen s | legit s | false cuts |
|---|---|---|---|---|
| oracle_sb | 85.18 | 0.00 | 85.18 | 0 |
| naive −35 dB-rel (offline) | 59.40 | 1.60 | 57.80 | 3 |
| naive −50 dB-rel (offline) | 21.18 | 0.00 | 21.18 | 0 |
| v1 h0.64 none (causal energy) | 95.44 | 48.68 | 46.76 | 6 |
| v1 h0.64 proxy85 | 52.20 | 21.24 | 30.96 | 2 (focal 2) |
| v2 energy1 | 66.56 | 20.42 | 46.14 | 1 (`4336`) |
| v2 absent | 30.14 | 16.30 | 13.84 | 1 (`4336`) |
| **v2 proxy85** | **37.14** | **17.56** | **19.58** | **1 (`4336` only)** |
| v2 ideal (bound) | 46.14 | 0.00 | 46.14 | 0 |

Focal rows under v2:

| row | v2_proxy | v2_energy1 | v2_absent | v2_ideal | sb end |
|---|---|---|---|---|---|
| `5232_altB` | never fires (eff. hang. 1.41 s at end, max completed pause 0.94 s) | never | never | never | 12.10 s |
| `4336_000004` | stop 10.28 s, eff. hang. 1.74 s — inside the 17.5 s pause | stop 7.42 s (inside first 1.14 s gap, before it is learned) | forced 11.54 s | never fires (allowance/eff. cap 1.92 s; completion blocks) | 27.84 s |

**Answer to the brief.** Under the proxy signal behind the 52.2 s,
v2 avoids `5232_altB` and cannot avoid `4336` (§2.1 proof; v2_proxy
still stops inside the long pause at 10.28 s, stealing 17.56 s by the
sb-oracle definition — behaviour that is *correct* iff the burst is
babble). Under a true token-progress contract, v2 avoids both
(`v2_ideal` false cuts 0) — conditional on the burst-is-content branch
for `4336`. No stronger claim is available from this panel.

Retention (frozen parameters, no retuning was done to improve these):

- vs the nominal 52.2 s: v2_proxy 37.14 s = **71.1 %** — but 21.24 s of
  the 52.2 s was stolen speech, so the honest denominator is v1-proxy
  legit 30.96 s: v2_proxy legit 19.58 s = **63.2 % retention**.
- Excess-19 tails: v2_proxy legit 17.48 s vs v1_proxy 28.16 s
  (**62.1 %**); v2_ideal 41.04 s = 76.0 % of the 54.02 s oracle.
- Cost decomposition (proxy mode): the allowance is the main legit
  cost — quiet-risk-19 legit falls 24.80 s (v1) → 14.66 s (v2), as
  low-level tails burn up to 0.5 s of allowance and short trails are
  pushed past file end to "never fired". Adaptive hangover is a minor
  cost on tails (excess-19 eff. hangover median 0.64 s, 4/19 >0.64 s,
  max 1.35 s) but a real one on pause-heavy rows (§4). Retuning the
  allowance/factor on a held-out panel could recover part of this;
  doing so on these 96 rows would invalidate the check split, so it
  was not done.

Splits (v2_proxy unless stated):

| split | v1_proxy legit / fc | v2_proxy legit / fc | v2_ideal legit / fc |
|---|---|---|---|
| check-94 (excl. focal 2) | 30.96 s / **0** | 19.58 s / **0** | 46.14 s / 0 |
| focal-2 (design-visible) | 0.00 s / 2 | 0.00 s / 1 (`4336`) | 0.00 s / 0 |
| fr-7 (design side) | 0.00 s / 2 | 0.00 s / 1 | 0.00 s / 0 |
| non-fr-89 (check side) | 30.96 s / 0 | 19.58 s / 0 | 46.14 s / 0 |

Notes: (a) v1-proxy already had zero false cuts on check-94 — v2 does
not improve the check false-cut count, it *preserves* it while fixing
the design-visible `5232` mechanism, at legit-saving cost. Claiming
check-split "generalisation" beyond that would overstate a
within-panel split. (b) v2_energy1 on check-94 equals v2_ideal legit
(46.14 s, 0 false cuts): with adaptive hangover the causal energy
rule alone stops at the same legit points as the oracle-completion
bound on every check row — its sole panel false cut is `4336`
(first-gap firing at 7.42 s, the learned-pause limit below).
(c) v2_absent (13.84 s legit) quantifies the no-signal fallback: safe
on check-94, expensive (3 s hard hangover delays every stop).

## 4. Negative controls (mandatory)

### Real rows

- **Internal pauses.** 16 rows have max internal pause ≥0.5 s.
  v2_proxy false cuts: **1** (`4336` only) vs v1_proxy 2, v1_none 5.
  All other pause rows survive, including `fr__1127_1745_000010`
  (sb max pause 0.64 s, gate-confident 0.80 s → eff. hangover 1.20 s,
  no stop) and `it__8828_7877_000179_altA` (0.74 s → eff. 1.11 s, no
  stop) — both cut by v1 energy-only. Gate eff. hangovers on pause
  rows: 0.78–1.41 s (final values; `4336` 1.74 s at its stop).
- **Quiet terminal consonants (real):** not identifiable as such
  without listening; the panel proxy is the run-1 quiet-risk set
  (energy above noise+3 dB extends ≥0.3 s beyond the sb end; 19 rows).
  v2 false cuts there: **0** in every signal mode; cost is legit
  saving (§3), i.e. the allowance errs toward *not* cutting —
  the safe direction for this class. Whether any quiet-risk row hides
  a true sub-threshold consonant that even the sb oracle cuts remains
  unresolved (run-1 caveat stands, inherited).
- **Unvoiced endings / breaths (real):** no ground-truth labels exist
  in the packs; quantified synthetically below (labelled synthetic).

### Synthetic controls (level sequences, explicitly synthetic — not audio)

Constants: floor −75 dBFS, speech −20, quiet (fricative/breath stand-in)
−69 (floor+6). Frame = event end / v1 stop / v2 stop (20 ms frames;
tests pin the inequalities). Full table in `results2.json`.

| control | event end | v1 stop | v2 stop | reading |
|---|---|---|---|---|
| quiet terminal consonant 0.30 s | f77 | f91 | f104 (allow. 0.26 s) | both after event; v2 delayed |
| quiet terminal consonant 0.80 s (exaggerated) | f102 | **f91 (inside event — cut)** | f116 (allow. 0.50 s) | v1 cuts, v2 keeps whole event |
| unvoiced ending 0.26 s | f72 | f91 | f102 (allow. 0.22 s) | both after event |
| breath mid-utterance, completion=0 | f79 | f161 | f161 | neither cuts (completion blocks; both stop only in final tail) |
| breath after completion | f79 | f91 | f109 (allow. 0.36 s) | v2 fires, delay bounded by allowance |
| internal pause 1.6 s, completion=0 during pause | f139 (pause end) | f221 | f285 | neither cuts in pause; v2 final stop later (eff. cap 1.92 s) — quantified adaptation cost |
| pause 0.92 s, completion=1, after learned 0.82 s pause | f196 | **f182 (inside pause — cut)** | f315 (eff. 1.38 s) | the `5232` mechanism, distilled: v2 survives |
| **first-ever pause 0.82 s, completion=1 from start (LIMIT)** | f100 | f91 (inside pause) | **f91 (inside pause)** | **both cut**: nothing learned yet; realised on real `4336` by v2_energy1 at 7.42 s |
| noisy tail floor+6 for 5 s, completion=1 | — (escape) | f91 | f116 (allow. exhausted 0.50 s) | v2 still fires; delay ≤ allowance (0.50 s) |

The LIMIT row is the honest boundary of mechanism A: adaptation needs
a completed pause to learn from, and a saturating completion signal
removes the other protection. Mitigation in a real stack is the
completion contract (C), not energy — a proxy that saturates early
reintroduces the risk on first-pause utterances.

## 5. Tails only — v2 vs simple VAD vs oracle (excess-19)

Subset = run-1 `complete_excess_terminal_silence` rows (n=19, oracle
trail total 54.02 s). "Simple VAD" = naive offline relative trims and
causal energy-only gates (v1 h0.64 none; v2 energy1).

| method (tails only) | saved s | stolen s | legit s | false cuts (subset) |
|---|---|---|---|---|
| eos_head (actual generation) | 0.00 | 0.00 | 0.00 | — |
| oracle_sb (offline bound) | 54.02 | 0.00 | 54.02 | 0 (def.) |
| naive −50 dB-rel | 9.22 | 0.00 | 9.22 | 0 |
| naive −35 dB-rel | 34.98 | 0.00 | 34.98 | 0 here (3 panel-wide) |
| v1 h0.64 none (causal VAD) | 44.26 | 3.58 | 40.68 | 1 (`xh__1821…`) |
| v1 h0.64 proxy85 | 28.16 | 0.00 | 28.16 | 0 |
| v2 energy1 | 41.04 | 0.00 | 41.04 | 0 |
| v2 absent | 13.84 | 0.00 | 13.84 | 0 |
| **v2 proxy85** | **17.48** | **0.00** | **17.48** | **0** |
| v2 ideal (bound) | 41.04 | 0.00 | 41.04 | 0 |

Reading: on tails, v2's energy rule (energy1/ideal rows) recovers
41.04 s legitimately — more than v1-proxy (28.16 s, proxy-never-fires
on slow rows) and naive −35 (34.98 s) — with no false cut on this
subset; under the proxy *signal* it recovers only 17.48 s because the
proxy never reaches completion on many slow/quiet rows (a signal
limitation inherited from run 1, not an energy-rule limitation). The
causal energy-only v1 remains the cautionary comparator: highest
nominal tail saving after the oracle, bought with a stolen 3.58 s on
`xh__18219098576176019126` and 5 further panel-wide false cuts.

## 6. NOT verified / limits

- **No human listening was done** (inherited run-1 limit, unchanged):
  the `4336` burst's content, all quiet-tail rows, and every
  pause/resume judgement here rest on energy + whole-file recogniser
  fields. The sb oracle itself is uncalibrated on these packs; a
  calibrated recogniser boundary could move individual stops by
  ~0.1–0.3 s and reclassify borderline "false cuts" (none of the two
  focal cuts is borderline: 2.36 s and 18.66 s pre-end).
- **Completion is proxied or oracle — never real.** No EOS-head trace,
  token-progress trace, live decoder, or worker run exists in this
  analysis (Mac-only by brief). `v2_ideal` is a bound whose
  `4336` avoidance assumes the favourable ambiguity branch;
  `v2_proxy` inherits the span-proxy's saturation flaw (§1.1) except
  where mechanism A covers it. Serving claims require on-worker
  validation against real token progress.
- **Synthetic controls are constant-level sequences**, not recorded
  fricatives/breaths; they quantify gate logic (allowance burn,
  escape delay, first-pause limit), not acoustic realism.
- **Within-panel split only** (§2.3): check-94 shares
  language/checkpoint/panel with the design-visible rows; frozen
  parameters were not retuned, so the 63 % legit retention is the
  honest cost of the a-priori values, and also an upper bound on
  claims about unseen panels. The `4336` impossibility (§2.1) is a
  causal-information argument and does generalise; the retention
  numbers do not automatically.
- Single checkpoint/panel/seed inherited from run 1 (D3b@3000, panel
  of 96); no new generation, no DGX, no network. Results are
  **PROVISIONAL** pending independent review per
  `docs/REVIEW_POLICY.md`.

## 7. Files and reproduction

- `FORENSICS2.md` (this file) · `mitigation2.py` (revised causal gate,
  stdlib only) · `test_mitigation2.py` (23 tests: distilled `5232` /
  `4336` regressions incl. v1-contrast, adaptive-hangover mechanics,
  completion contract, labelled-synthetic negative controls, causality
  prefix property) · `analyze_forensics2.py` + `results2.json`
  (panel evaluation + synthetic-control table).

```bash
python3 reviews/20261228_eos2/forensics/analyze_forensics2.py   # writes results2.json, prints tables
python3 -m pytest -q reviews/20261228_eos2/forensics/test_mitigation2.py   # 23 passed
```

Inputs read-only: run-1 directory untouched, packs under
`~/Downloads/` measured read-only (frame levels recomputed from raw
wavs; STIT `speech_bounds` sha256 recorded in `results2.json`).
Scratch measurement scripts lived outside the repository
(`/tmp/eos2.*`) and are not deliverables.

