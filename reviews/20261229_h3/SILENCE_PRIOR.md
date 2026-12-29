# H3 silence-prior analysis — do training targets teach pathological duration/silence? (2026-12-29)

Role: silence-prior analyst. Mac-only quantitative analysis; zero SSH/GPU,
no model loads, no waveform measurement. All computed numbers below come
from `analysis_c.py` (this directory, pure stdlib) run over local JSON;
receipt numbers are quoted from `C2POOL_RECEIPT.md`; code claims cite
`upbn/train.py`, `upbn/progress_labels.py`,
`runtime/cpe/bin/train_cpe_distill.py` (`cache_audio_rows`/`trim_edges`),
and `reviews/20261229_night/stage0/build_c2_pool.py`.

**Verdict in one paragraph.** The strong form of the hypothesis —
"targets systematically place EOS many frames after acoustic end, teaching
a high P(silence) at completion" — is **refuted for the D1-clean C2 labeled
pools** (MEASURED: acoustic-done gap mean 1.59–1.69 frames, trails bounded
≤0.25 s by construction) and **bounded but not fully measurable for ordinary
training targets** (MEASURED bound: ≥81.8% of pilot-pool attempts had STIT
trailing silence ≤0.25 s, i.e. EOS gap ≤4 frames; the remaining ≤18.2%
kept their full tails in ordinary training and their gap distribution is
BLOCKED-LAN). Batch padding is **refuted** as a silence teacher (code:
masked out of both losses). The live mechanism that survives is narrower:
ordinary targets retain trailing-silence *latents as flow targets* plus a
1:~70–97 EOS-positive prevalence inside an EOS loss already downweighted
×0.1, so free-running must traverse trained silence→silence transitions
while a rare, weak EOS signal fires — consistent with the observed
heavy-tailed generated trails (median 0.34 s, mean 1.32 s, 14.4% >2 s,
capped traces), but local evidence does **not** prove causation, and the
median generated trail already exceeds the ≤0.25 s median bound of the
training pools, which a pure "copy the target histogram" story cannot
explain.

## Hypothesis chain under test

- **L1 (targets contain trailing silence):** after `speech_end`, target
  wav/latents continue with silence frames before the sequence ends.
- **L2 (EOS sits late):** the `is_eos` positive sits `gap = n − t0` frames
  after the first acoustic-done frame (`t0 = ceil(speech_end/0.08)`), so
  the model must generate `gap` silence latents before EOS is correct.
- **L3 (learned bailout):** free-running generation therefore learns
  P(silence) high at completion and, when EOS does not fire on time,
  iterates silence latents to the frame cap instead of stopping.

Each link is judged separately below. MEASURED = computed/quoted with
denominator; PROXY = panel recordings (not training rows); SIMULATED =
code structure + empirical durations; HYPOTHESIS = mechanism inference.

## 1. What the training code actually does (MEASURED from source)

### 1.1 Ordinary targets: no edge trim unless the env says so

- `cache_audio_rows` (`train_cpe_distill.py:162-179`) reads each row's wav,
  drops rows with `duration > max_s` (default `--max-seconds 20.0`,
  `train.py:93`), converts to 24 kHz, calls `trim_edges`, encodes targets
  with Mimi (`encode_to_latent`), and encodes the prompt truncated to its
  first `prompt_s` seconds (default 5.0 s).
- `trim_edges` (`train_cpe_distill.py:141-159`): if `UPB_TRIM_SILENCE` is
  unset/empty it returns the wav **unchanged**. If set to `"lead_s,trail_s"`
  it cuts to `[first_active_frame − lead, last_active_frame + trail]` using
  20 ms energy frames at 5% of peak RMS.
- `train.py:363-365` records `trim_silence_env` in the checkpoint and
  **requires it unset** for the receipt-backed prosody recipe. The C2 pool
  builder states the pilot entries ran with it unset
  (`build_c2_pool.py:5-6`: "no edge trim"). **Therefore ordinary pilot/
  lineage targets retain their pools' natural lead and trail silence in
  full** (bounded only by the 20 s duration filter). Whether any given
  historical run set the env is checkpoint-recorded but not locally
  readable for the D3A3000 parent — see BLOCKED-LAN.

### 1.2 C2 labeled pools: D1 retrim bounds the tail (MEASURED)

`build_c2_pool.py:77-87,112-113`: STIT `speech_bounds.measure` on the exact
24 kHz wav; if `duration − speech_end_s_est > 0.25 s`, the wav is rewritten
trimmed to `speech_end + 0.1 s` and that trimmed wav is what gets encoded
and labeled. `acoustic_done[t] = 1 iff t ≥ ceil(speech_end_s/0.08)`
(frame-start, 12.5 fps). Receipt (`C2POOL_RECEIPT.md:14-25`):

- attempted 7021 (donor 4000 seed-23 subset + replay 3021), kept 5323
  (donor 2541/4000 = 63.5%, replay 2782/3021 = 92.1%; kept rate 75.8%);
- `trimmed_tail = 1281` rows retrimmed, hence **1281/7021 = 18.2% of
  attempts (1281/6990 ≈ 18.3% of speech-found attempts) had STIT trailing
  silence >0.25 s**; the other ≈81.8% had ≤0.25 s and kept their tail.
  The builder increments `trimmed_tail` before later unmapped rejects
  (`build_c2_pool.py:82-87` before `:98-99`), so the kept-and-trimmed count
  is ≤1281 and the share of *kept* rows trimmed is ≤24.1% — exact value
  LAN-only. The 18.2% figure itself is exact for attempts.
- `acoustic_done` positives **after** D1: donor mean 1.59, median 2.0,
  94.1% of 2541 rows ≥1; replay mean 1.69, median 2.0, 96.4% of 2782 rows
  ≥1. Implied mean post-D1 trail ≈ 1.59×0.08 = 0.127 s (donor) /
  0.135 s (replay), ±1 frame rounding. By construction every kept C2 row
  has trail ≤0.25 s (gap ≤4 frames incl. rounding; retrimmed rows exactly
  0.1 s → gap 1–2 frames).

### 1.3 Collate, padding, and the EOS slot (MEASURED from source)

- `collate` (`train.py:180-220`): `t_max = max_n + 1` — exactly **one
  terminal EOS slot** per batch-length grid beyond the longest row.
  Latents are zero-padded to `t_max`; `mask` is True only on real latents
  `t < n_i`. C2 labels are sliced to real frames only (`:202-213`), with
  the EOS slot and padding masked out of progress/ending supervision.
- Flow loss (`train.py:273-277`): computed **only on `mask`True frames**
  (`sel_z, target = z[mask], normalized[mask]`). Zero padding never
  appears as a flow target.
- EOS loss (`train.py:267-272`): `shifted[t] = mask[t−1]`,
  `is_eos = ~mask` (first slot forced False). Per row this yields exactly
  **1 positive** (at `t = n_i`, the EOS slot, predicted from history
  through the last real latent) and `n_i` negatives (`t = 0..n_i−1`);
  every padding slot beyond that row's EOS slot has `shifted = False`
  and contributes nothing. Loss = mean BCE-style softplus over shifted
  slots, added as `total = flow + eos_weight × eos` with
  **`eos_weight = 0.1` default** (`train.py:84,250`). The same structure
  is duplicated in `upbn/objective3.py` (`_eos_loss`), including guided/
  anchor variants; C2 progress/ending losses there are masked to real
  frames (`progress_mask & mask`) and the heads had **no stop authority**
  in the shootout (`SHOOTOUT_PREREG.md:69-71`, via `C2_FORENSIC.md` Q3).

Consequences, stated plainly:

- **Padding fraction does not teach silence.** SIMULATED from diag78
  reference durations (`n = round(duration×12.5)`, 20,000 random batches):
  mean masked-padding ≈24.6% of the padded grid at batch 8 and ≈24.8% at
  batch 16, EOS slots ≈0.79% — but both losses exclude padding (flow by
  `mask`, EOS by `shifted`), and causal attention means post-EOS padding
  cannot affect any loss position at or before the row's EOS slot. The
  exact training padding fraction needs pool durations + the sampler
  (BLOCKED-LAN); the simulation only shows padding is large *and inert*.
- **Trailing-silence latents DO teach silence** in ordinary training:
  trail frames have `mask=True`, so Mimi silence latents are flow targets
  the model is trained to generate, and the EOS positive sits after them.

### 1.4 Frame rounding at 12.5 fps (MEASURED bound + panel computation)

Latent frame = 0.08 s. `t0 = ceil(end/0.08)` starts `acoustic_done` at the
first frame-start ≥ speech_end, overshooting the true end by
`ceil(end/0.08)×0.08 − end ∈ [0, 0.08)` — at most one frame late, mean
+0.04 s under uniform fractional parts (panel computation: mean overshoot
0.0335 s, max 0.075 s, n=78 fallback ends). Done-count for trail τ is
`ceil((end+τ)/0.08) − ceil(end/0.08) = τ/0.08 ± 1 frame`. Rounding is
therefore ±1 frame noise on the EOS gap: material relative to the C2
ending lane (median 2 frames) but **incapable of producing multi-second
trails**. Progress labels (`progress_labels.py:7-9,51-58`) hold remaining
constant over blank/silence frames — silence consumes nothing — with
frame-start shift; labels are fitted to exactly `n_lat` and length
mismatch >1 rejects the row (`build_c2_pool.py:110-111`,
`train.py:209-213`), so label padding contributes ≤1 frame (the builder's
`fit_len` last-value pad at `:64-68` is thus nearly inert).

## 2. Computations over local JSON (denominators explicit)

Instruments differ and must not be pooled: diag78/pack trails use the
fallback energy diagnostic (`stit available: false`,
`FALLBACK_UNCALIBRATED` in `QC_REPORT.json`); battery trails use pinned
STIT `speech_bounds` (`c2_battery.json` carries its sha256). Fallback
`trail_s = duration − lead − span` by construction. Panel references are
human recordings for evaluation, **not** training rows; generated trails
are model outputs, **not** targets. Both are used below only as labelled
PROXY/symptom evidence.

### 2.1 Panel reference trails (PROXY — what natural recordings look like)

diag78 references (n=78; ar10 cs7 de10 en10 es10 fr7 hi7 it10 pt7):

- trail: median **0.425 s**, mean 0.451 s, p90 0.844 s, max 1.333 s;
  >0.25 s in **66/78 (84.6%)**, >0.5 s in 23/78 (29.5%), >1.0 s in 6/78 (7.7%).
- trail frames (τ/0.08): median **5.31**, mean 5.64, p90 10.55, max 16.66.
- trail share of duration: median 4.4%, mean 7.4% (max 27.4%).
- lead: median 0.340 s, mean 0.304 s; >0.25 s in 43/78 (55.1%).
- By language (ref trail median): ar 0.851 s (n=10, mean 0.780, max 1.333),
  fr 0.595, en 0.491, cs 0.533, it 0.400, de 0.425, es 0.385, pt 0.345,
  hi 0.005 (mean 0.111, max 0.745 — hi panel rows are near-trimmed).
- Reference durations are selection-shaped: median 10.01 s, p75 10.04 s;
  de/es/fr/it/pt medians ≈10.0–10.1 s (it rows: 10.00–10.10 s, n=10).
  The panel is a ~10 s-window selection, not a natural duration sample —
  EOS prevalences/durations from it are inflated (see §2.3).

Diagnostic pack references (n=12; ar10 + it2, same fallback family;
`qc trail_s_est` vs diagnostics `trail_s` differ by median 0.045 s,
max 0.115 s — the two fallback reads roughly agree):

- trail median **0.608 s**, mean 0.741 s; >0.25 s in **12/12**, >1.0 s in 5/12.
- lead median 0.425 s. Generated trails in the same pack: median 0.200 s
  (n=12, SEQSTEP5D3BAR checkpoint — a different model from the battery).

**Counterfactual D1 on the panel:** applying "trail>0.25 → 0.10 s" to the
78 references predicts done-positives falling from mean **5.73** /
median 5 (before) to mean **1.31** / median 1 (after; ≥1 in 71/78 =
91.0%), retrimming 66/78 rows. The receipt's pools after D1 (mean
1.59/1.69, median 2) sit close to but above this counterfactual — expected,
since pools ≠ panel and STIT ends ≠ fallback ends. The panel number is a
consistency check, not a pool measurement.

### 2.2 The pool-vs-panel discrepancy (MEASURED both sides; explanation OPEN)

Panel fallback says 84.6% of references exceed 0.25 s trail; the C2 builder
with STIT measured only **18.2%** of pilot-pool attempts exceeding 0.25 s.
These cannot both describe the training pools. Candidate explanations,
none decidable locally:

1. **Pools are pre-trimmed upstream** (replay file is literally
   `replay_pvdeespt_trim.jsonl`; donor `R1.jsonl` staging may likewise be
   edge-trimmed) — then ordinary targets already have short trails for
   most rows, and the panel (raw MLS/CV references) overstates them.
2. **Instrument disagreement:** STIT `speech_bounds` places speech_end
   later than the fallback span estimator on low-energy tails. The pack's
   two fallback reads agree within ~0.1 s, but no local artifact compares
   STIT vs fallback trails on the same wavs.
3. **Population difference:** panel selection (~10 s windows) vs pool
   utterances (durations unknown locally) differ in source corpora/cropping.

Whichever holds, the **receipt number governs the C2 pools** (same wavs,
trainer-identical encode path) and bounds ordinary pilot-pool trails:
≈81.8% of attempts ≤0.25 s even *before* D1. The panel's median 0.425 s
must not be quoted as a training-target trail.

### 2.3 EOS prevalence — the ~1:80 dilution (code-exact structure, empirical n)

Per row: 1 positive / (n+1) shifted slots (§1.3). Pooled prevalence =
rows / Σ(n_i+1) with `n = round(duration×12.5)` (±1 Mimi framing):

- diag78 references: 78/7547 = **1.03% (1:96.8)**; per-row denominator
  median 126 (inflated by ~10 s panel selection).
- diag78 generated: 78/6977 = 1.12% (1:89.4).
- battery references deduped (94 items): 94/6581 = **1.43% (1:70.0)**;
  per-row denominator median 62, p75 87, max 149. By item language the
  reference medians are it 11.04 s (denominator ≈139) vs sw 3.35 s (≈43)
  — long-utterance items dilute EOS ~3× more.
- Hard bounds from code: the 20 s filter caps n ≤ 250 (prevalence ≥1:251);
  typical 3–6 s utterances give 1:38–1:76 before the ×0.1 `eos_weight`.

So the brief's "~1:80" is MEASURED-consistent (observed pooled range
1:70–1:97 across local duration populations). The exact training-pool
prevalence is BLOCKED-LAN (needs pool durations), but the structure —
1 positive per row, mean-normalized over ~40–250 negatives, then ×0.1
against the flow loss — is code-exact. Note the flow loss averages over
all masked frames (trail-silence frames included, §2.1 share median 4.4%
on the panel proxy), while EOS positives are ~1% of their loss's slots
at 0.1 weight: stopping supervision is roughly two orders of magnitude
weaker per-slot than continuation supervision. That strength asymmetry
is arithmetic from the code, not a fit.

### 2.4 Generated trails (SYMPTOM — downstream, not target evidence)

`c2_battery.json`, STIT-measured, D3A3000 parent, seeds 11+29 (n=188/arm;
recomputed here, matching `ARABIC_AUDIT.md` §3.3):

- A0: trail median **0.34 s**, mean 1.324 s, p90 2.932 s, max 17.08 s;
  >0.25 s 137/188 (72.9%), >2 s **27/188 (14.4%)**, capped-at-240-frames
  4/188 (all yo per the audit). Trail frames: median 4.25, mean 16.6.
- A1 (C2 heads, D1-clean pools, 500 steps): median 0.34 s, mean 1.255 s;
  >2 s 25/188 (13.3%), capped 3/188. Trail Δ CI includes 0
  (kill-(ii) NEGATIVE, `C2_READOUT_RECEIPT.md` via `C2_FORENSIC.md`) —
  but heads had no stop authority, so A1 tests neither trimming nor EOS
  retraining; it must not be cited for or against L1–L3.
- Generated leads (battery): median 0.03 s (A0) / 0.02 s (A1), p90 ≈0.27 s
  — the model does **not** reproduce panel lead silence (median 0.34 s,
  fallback instrument; cross-instrument caution) in free-running. Trail
  behaviour is asymmetric to lead behaviour.

What local audio packs can/cannot prove: the Dec27 diagnostic pack
(12 rows) and battery wavs are **generations + panel references** from
named checkpoints (SEQSTEP5D3BAR / D3A3000 lineage). They prove output
trail pathology exists; they cannot prove what the training targets
contained. Only pool manifests/receipts + builder code speak to targets,
and the decisive pool files are worker-side (§4).

## 3. Link-by-link adjudication

**L1 — targets include trailing silence. SUPPORTED (weak form) /
REFUTED (strong form).**
Ordinary targets: MEASURED-retained — with `UPB_TRIM_SILENCE` unset the
trainer encodes the full wav including trails (`trim_edges` no-op), and
trail latents are flow targets. Magnitude in pilot pools: MEASURED bound
≈81.8% of attempts ≤0.25 s (STIT, at C2 build on the same underlying
wavs); the >0.25 s minority (18.2%) retained unbounded tails (≤20 s
filter) in ordinary training. Full pre-D1 trail distribution (median,
p90, max, per language) is not recorded locally — BLOCKED-LAN. Panel
proxy median 0.425 s / 84.6% >0.25 s describes panel recordings under a
different instrument and must not be substituted. C2 pools: strong form
REFUTED — D1 bounds trails ≤0.25 s, mean gap 1.59–1.69 frames.

**L2 — EOS sits many frames after acoustic end. SUPPORTED (= trail frames)
for ordinary tails; REFUTED ("many") for C2 pools.**
Gap ≡ done-positive count (§1.3, §1.4). C2 pools: mean ≈1.6 frames —
EOS sits 1–2 frames after acoustic end, not many. Ordinary pilot pools:
gap ≤4 frames for ≈81.8% of attempts; for the ≤18.2% tail-retained rows
gap = τ/0.08 with τ locally unrecorded (panel proxy would give median
≈5.3 frames mean ≈5.6, but see §2.2 — do not quote as pool values).
Rounding adds ±1 frame (§1.4). The hypothesis as stated ("systematically
many frames") holds only for the untrimmed minority, whose size locally
is 18.2% of attempts, not a systematic majority property.

**L3 — learned P(silence) → free-running bailout. HYPOTHESIS (consistent,
not proven).**
For: (a) silence→silence is a trained flow transition on every trail
frame and internal pause, while EOS is 1:~70–97 prevalence at ×0.1 weight
(§2.3) — once generation passes speech end without EOS crossing
(threshold −1.0, countdown 1 in battery/pack configs), the history
(silence latents) is nearly invariant along the trail, so nothing in the
acoustic stream terminates the loop except the text-consumed state in
`z`/EOS logit; (b) output signature matches a miss-then-loop failure:
median trail 0.34 s (≈4 frames, near typical trained gaps) with a heavy
tail (mean 1.32 s, max 17.08 s, capped traces at 240 frames) — a
two-regime shape, not a scaled copy of a target histogram; (c) leads do
not loop analogously (median generated lead 0.03 s), consistent with
prefix conditioning anchoring starts but nothing anchoring stops.
Against/qualifying: (i) median generated trail (0.34 s) already exceeds
the pools' ≤0.25 s median bound — the model overshoots its majority
training targets, so "targets teach long trails" alone cannot explain
the median, let alone the 17 s max; (ii) internal pauses train
silence→*speech* resumption, opposing a pure silence attractor;
(iii) C2 A1's null result is uninformative here (no stop authority);
(iv) no local artifact logs per-step EOS logits on capped generations,
so "logit hovers below threshold through silence" is inferred from
code+outcomes, not observed. L3 remains a HYPOTHESIS with a concrete
LAN-discriminable form (§4).

**Padding-as-teacher: REFUTED** (code-masked, §1.3; simulated ~25% of the
grid is inert). **Rounding-as-cause: REFUTED** beyond ±1 frame (§1.4).

## 4. BLOCKED-LAN — what decides this on a worker (nothing below ran here)

1. **Pre-D1 trail/gap distribution of the actual training pools:**
   `~/upb-runtime/exp/nc1/N28C2POOL/pool_receipt.json` +
   `donor_labeled.jsonl`/`replay_labeled.jsonl` (worker-only; no copy on
   this Mac — verified: no `pool_receipt.json` anywhere locally). The
   receipt's post-D1 `acoustic_done` sums exist there; the *before*-trim
   trails must be recomputed from the original staging wavs with pinned
   STIT `speech_bounds` (or the builder extended to record them), giving
   per-language/source: n, trail median/p90/max, gap-frame histogram,
   EOS denominator Σ(n+1). This single readout settles L1/L2 magnitudes
   and the §2.2 instrument-vs-pretrim question (run STIT and fallback on
   the same pool wavs).
2. **Ordinary-run trim status of the lineage:** checkpoint `config`
   `trim_silence_env` / `max_seconds` for D3A3000's ancestors (were any
   generations trained with `UPB_TRIM_SILENCE` set?) — checkpoint files
   are worker-side.
3. **EOS-logit traces on capped/long-trail generations:** per-step
   `out_eos` logits + head values through the trail (waveform/bounds
   alone cannot show whether the logit approached −1.0 repeatedly).
   Discriminates "never close" vs "close but sub-threshold" bailouts.
4. **Discriminating ablation (the causal test):** fine-tune/train matched
   arms differing *only* in ordinary-target tail handling — (a) as-is,
   (b) D1-rule trim to `speech_end+0.1 s` for every row (builder rule
   applied at cache time), optionally (c) trimmed + EOS-gap-closed
   variant — same parent/seed/panel/budget, preregistered endpoints:
   generated trail median/p90/>2 s rate, capped rate, EOS firing delay
   after acoustic end, plus non-degradation (content recall) gates.
   Preregister before running; a null on (b)−(a) falsifies the
   target-tail mechanism for the tested form (per AGENTS evidence rules,
   negative for that form only). Worker GPU via queues only.
5. **Prompt-side silence:** voice prompts are first-5 s crops including
   prompt lead/trail latents (`cache_audio_rows`); quantify prompt trail
   share in pools alongside (1) before attributing start/stop asymmetry.

Until (1) lands, any sentence of the form "training targets have median
trail X" beyond the §1.2 bounds is speculation. The defensible local
statement is: C2 targets are tight (≤0.25 s, mean gap ~1.6 frames);
ordinary pilot-pool targets were mostly ≤0.25 s with an 18.2% untrimmed
tail minority of unknown depth; EOS supervision is structurally dilute
(1:~70–97 × 0.1); generated trails are heavy-tailed symptoms consistent
with — not proof of — a silence-loop bailout.

## 5. Reproduction

`python3 reviews/20261229_h3/analysis_c.py` (stdlib only; reads diag78
JSONL, diagnostic-pack manifest, `c2_battery.json`; prints every number
cited above with denominators). Code claims: `upbn/train.py:84,93,180-220,
250-280,363-365`; `runtime/cpe/bin/train_cpe_distill.py:141-179`;
`upbn/progress_labels.py:7-9,51-58`;
`reviews/20261229_night/stage0/build_c2_pool.py:64-68,77-87,110-113`;
receipts `C2POOL_RECEIPT.md`, `C2_FORENSIC.md` (Q3/Q4 trail context),
`ARABIC_AUDIT.md` §3.3 (battery trail table, recomputed and matched).

NOT verified locally (by design — Mac-only brief): pool pre-D1 trails,
ordinary checkpoint trim envs, EOS logit traces, any causal effect of
trimming. No SSH/GPU/network used; nothing outside
`reviews/20261229_h3/` was written.

---

## Coordinator errata (2026-12-29, Helium XHigh challenge — appended, original text intact)

1. **"Refuted" is scoped:** the strong-form silence-prior hypothesis is
   refuted *relative to uncalibrated STIT `speech_bounds` ends* for the
   D1-clean C2 pools — not relative to true acoustic/phonetic speech end.
   `speech_bounds` is an energy estimate (verified in STIT source:
   "energy ESTIMATES, not voice activity detection"); its calibration on
   pool audio is LAN-pending, so a quiet-final clipping component in the
   D1 trim cannot be excluded Mac-only.
2. **Arm attribution:** the quoted generated-trail figures (median 0.34 s,
   >2 s 27/188 = 14.4%) describe **A0**; C0 is 40/188 (21.3%), p90 6.26 s.
