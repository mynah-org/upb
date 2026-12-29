# RAW vs EMA — honest evidence inventory (Mac-only reanalysis, 2026-12-29)

Status: **descriptive reanalysis of committed artifacts; zero SSH/GPU.**
Script: [`analysis_c.py`](analysis_c.py) (pure stdlib; rerun with
`--json OUT.json` to regenerate the machine-readable paired stats). This file inventories
where paired RAW/EMA comparisons exist, what they show descriptively, and
what blocks a causal reading. It does not run generation and it does not
promote any delivery policy.

Artifacts actually read: `reviews/20261229_night/stage0/{battery_v1,battery_v2,
pilot_battery,c2_battery,battery_v3eb_ar}.json`, `spec_battery*.json`,
`BATTERY_BASELINE.md`, `PILOT_RECEIPT.md`, `C2_READOUT_RECEIPT.md`,
`C2_ARMS_RECEIPT.md`, `analyze_battery.py`, `build_pilot_gens.py`,
`build_c2_gens.py`; `docs/SUPERVISED_TRACK.md` §§14.1–14.3, 16.1, 22;
`FINDINGS.md`; `STATE.md`; `docs/MODEL_REGISTRY.md`;
`reviews/20261225_eosinv/SCAN_ANALYSIS.md`; the 2026-12-14/15 milestone,
causal-suite, B1-D1, B2B-D2 and B3-D3 receipts (via
`reviews/20261221_trackc_review/export/`); upstream audits
(`reviews/20261229_night/upstream{,2}/`); H3/LAN planning docs
(`reviews/20261229_h3/`, `reviews/20261229_c3/LAN_PLAN.md`);
`~/Downloads/UPB_diagnostics_internal_20261227/manifest.json`.

## Answers up front

**(1) Is there any existing paired raw-vs-EMA generation readout at matched
steps where the only difference is delivery weights? Yes — exactly one clean
EOS-battery pair exists in committed per-row JSONs**, and it is narrower
than its headline suggests:

- **D3A3000 @3000 steps, same checkpoint file**
  (`SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`), preserve panel
  (`panel_test8`, 94 items × generation seeds 11+29 = 188 generations/arm),
  bundle `e58f996`. Raw arm `BATT-D3A3K` (no `UPB_GEN_WEIGHTS`) vs EMA arm
  `BATT-D3A3K-EMA` (`UPB_GEN_WEIGHTS=ema`) — specs
  `spec_battery.json` / `spec_battery_ema.json`, rows in
  `battery_v2.json` (arms `D3A3Kraw` / `D3A3Kema`; `battery_v1.json` rows
  for the shared arms are byte-identical, recomputed by the script).
  This is a genuine delivery-only contrast *by construction*. Recomputed
  paired result (below): **trail>2s improves (51→39/188, −6.4pp,
  95% CI [−10.6,−2.7], McNemar disc 14/2, p=0.004), but caps do not
  (14→11/188, −1.6pp, CI [−4.3,+1.1] includes 0, p=0.45), and the trail>2s
  gain is concentrated in generation seed 11** (29→19, disc 10/0) while
  seed 29 is flat (22→20, disc 4/2, p=0.69). The receipt's sentence
  "EMA is better than raw on the same parent (cap 5.85% vs 7.45%)" is true
  as point estimates and **not** established as an effect on the caps
  endpoint at this n.

- The battery's other headline pair — `D3A3Kraw` vs `D3BARema`
  (cap 7.45% vs 4.79% in `BATTERY_BASELINE.md` / `FINDINGS.md` S74-16) — is
  **not** a delivery contrast: `D3BARema` is a different checkpoint
  (`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`, the R1 gallery
  weights). Checkpoint and weights vary together. It must not be cited as
  raw-vs-EMA evidence. (Computed in the script only to flag the confound:
  trail>2s 51→39 again, but the attribution is unidentifiable.)

- Earlier paired raw-vs-EMA readouts exist at checkpoint level but their
  per-row tables are **not in this checkout** (worker-local; only specs in
  `reviews/20261213_ema/specs/` and transcribed discordant counts in
  `docs/SUPERVISED_TRACK.md` §14.1): the Kabyle phonetic panels (§14.1),
  stopping localisation mixes (§14.2/14.2b), the G1/A0/A1 127-row panel,
  and the French Gate-0/B1/B2B/B3 PER curves. Section 14.1's discordants
  were transcribed and their McNemar p-values recomputed exactly here —
  all reproduce (the G1 q-marked cell recomputes to p=3.8e-6 vs the
  published bound "<0.0001", consistent).

- **No paired raw-vs-EMA retention readout exists.** Parent-panel (PV)
  retention was always read on EMA; RAW appears only on the French
  acquisition panels. **No paired raw-vs-EMA phonetic readout exists on
  the preserve/battery panel** (its probe cells are empty for every arm —
  `PILOT_RECEIPT.md`: "no calibrated cells … UNMEASURED on this panel").

**(2) Early trough / late degradation.** Non-monotonic capability-vs-steps
curves exist and are documented below (French PER U-shape with trough at
500–1,000 steps degrading by 4,000 in both RAW and EMA; PV500 caps spike in
every arm; N2 zˤ joint peaking descriptively at 3,000; Swahili retention
worsening monotonically with steps). **No historical curve can separate an
EMA-window effect from training dynamics**, because (a) the EMA window
itself grows with step (`min(0.999,(1+s)/(10+s))`: ~55 steps at 500, ~220
at 2,000, ~450 at 4,000 — §14.1/§16 preregistrations state this confound
explicitly), and (b) RAW was evaluated only at sparse points (French RAW at
500/4,000 in B1, 1,000/4,000 in B3; PV RAW never). Intermediate checkpoints
(100/250/500/1k/2k/4k) were saved but never read on RAW at the trough.

**(3) Seed variance.** Generation-seed noise is large and measured: within
the same weights, caps flip on 8–12 of 94 matched filenames between seeds
11/29 (battery `seed_sensitivity`, recomputed exactly), and the causal
suite's seeds 29/47 produced 10/127 and 8/127 caps against seed 11's 0/127
with +0.77–0.83 s mean duration. Training-seed (recipe-seed) variance is
also large: §14.1's raw→EMA direction flips between seeds (K0L zˤ joint
−22 tokens vs K0Lb +9), C1's four-seed zˤ joint spans 70–86/150, and the
seed-23 EOS-anchor replication failed outright (caps 13 vs 1,
p=0.000977). A delivery effect must clear roughly ±5–10pp on phonetic
cells and several caps on EOS batteries to exceed seed noise at historical
n — the matched battery pair's trail>2s effect (−6.4pp, seed-11-driven)
sits exactly at that boundary; its caps effect does not clear it.

## Inventory of paired RAW/EMA comparisons

| # | Comparison (same checkpoint?) | Panel / n | Metric | Seeds | Source artifact |
|---|---|---|---|---|---|
| P1 | **D3A3000@3000 raw vs EMA — YES, same file** | preserve test8, 94×2=188/arm | trail_s / capped trace | gen 11+29 | `battery_v2.json`, `spec_battery*.json` — **per-row JSON committed** |
| P2 | D3A3Kraw vs D3BARema — **NO, different ckpt (R1)** | preserve test8, 188/arm | trail_s / caps | gen 11+29 | `battery_v1/v2.json` — confounded, see text |
| P3 | §14.1 arms (G1 anchor @8000, K0/K0b@1000, K0L/K0Lb@2000, FR3, AB6n, B6d, K0s) — YES per arm | Kabyle z/s/h/q panels (150/57/…/430–434 tokens) + parent langs (94×2) | phonetic joint/marked/twin cells; parent PER + caps | gen 11 only (Kabyle); parent 11+29 | specs in `reviews/20261213_ema/specs/`; counts transcribed in `SUPERVISED_TRACK.md` §14.1; **per-row tables worker-local, not in repo** |
| P4 | §14.2 mixes + §14.2b α-line + K0X-AVG (derived weights from K0L@2000 / K0X) | zˤ panel, 146 sentences | trailing non-speech, caps | gen 11 | `SUPERVISED_TRACK.md` §§14.2–14.3 stop table; diagnostic files worker-local |
| P5 | G1/A0/A1 @8000 raw vs EMA — YES per model | matched 127-row panel | caps, duration ratio, STIT energy flags | gen 11 | `MILESTONE_READOUT_20261214.md` (export copy); raw G1 caps 18.11% vs EMA 2.36% |
| P6 | G1 raw vs EMA (subset of P5, EOS scan) | same 127, seed 11 | caps 23→3, late 41→26 (duration-ratio proxies) | gen 11 | `SCAN_ANALYSIS.md`; `FINDINGS.md` S72-04 |
| P7 | FX3/FX3b Gate-0 + CTRL/BAL (B1), B2B, B3 French curves — YES per (arm,step) where evaluated | French PER (n=100); PV retention is EMA-only | corpus PER; PV macro Δ (EMA only) | train seeds 20261209/10 (FX), 11 (B1–B3); seed-23 skipped by design | `B1_D1/B2B_D2/B3_D3_READOUT_20261215.md`; RAW grid sparse (see §Q2) |
| P8 | N2 curve RAW panels @3000/4000 (§14.2d) | K0X/K0Xb z/q/parent | preregistered primary cells | train seeds 1/2 | **pre-registered; no committed readout found in this checkout — status UNVERIFIED here** |

### P1 recomputed paired stats (the only fully recomputable pair)

`D3A3Kema − D3A3Kraw`, paired by (filename, seed), n=188 keys (94 items ×
seeds 11+29). CIs: filename-cluster bootstrap (20,000 draws, seed fixed in
script). McNemar: exact two-sided on discordants.

| endpoint | raw | EMA | diff (pp unless noted) | 95% CI | disc raw-only/EMA-only | McNemar p |
|---|---:|---:|---:|---|---:|---:|
| trail>2s | 51 | 39 | **−6.38** | **[−10.64, −2.66]** | 14 / 2 | **0.0042** |
| trail>5s | 27 | 21 | −3.19 | [−6.38, −0.53] | 8 / 2 | 0.109 |
| capped (trace) | 14 | 11 | −1.60 | [−4.26, +1.06] | 5 / 2 | 0.453 |
| trail>10s | 14 | 11 | −1.60 | [−4.26, +1.06] | 5 / 2 | 0.453 |
| trail>1s | 86 | 83 | −1.60 | [−5.85, +2.66] | 13 / 10 | 0.678 |
| trail>0.5s | 117 | 118 | +0.53 | [−2.66, +4.26] | 5 / 6 | 1.0 |
| dur_ratio<0.6 (proxy) | 5 | 6 | +0.53 | [0.00, +1.60] | 0 / 1 | 1.0 |
| mean trail_s (s) | 2.50 | 2.16 | −0.343 s | [−0.710, +0.012] | — | — |
| mean log1p(trail_s) | 0.871 | 0.806 | −0.065 | [−0.122, −0.009] | — | — |

Descriptive decomposition (same script output):

- **By generation seed:** seed 11 trail>2s 29→19 (disc 10/0, p=0.002);
  seed 29 trail>2s 22→20 (disc 4/2, p=0.69). Caps: seed 11 2→1; seed 29
  12→10. The pooled trail>2s signal is a seed-11 signal.
- **By language (trail>2s, raw→EMA):** hi 5→1/24, cs 2→0/24, yo 19→16/24,
  en 8→6/24, rw 4→3/20, sw 7→7, xh 6→6, it 0→0. Yoruba remains
  catastrophic on both weights (battery receipt: caps 33–42%, trail p50
  ~6–7 s); Italian is clean on both. No language worsens on trail>2s;
  the single adverse cell anywhere is dur_ratio<0.6 (+1 item).
- Stored battery summaries agree with the recomputation (cap rates, tail
  rates, per-language trails in `battery_v2.json`). Evaluator
  `contract_weights` is `None` in the readout JSONs for every arm — the
  raw/EMA identity of P1 rests on the queued specs (above), not on a
  field inside the battery JSON. Flagged, not fatal: the specs were
  clone-guard verified before queueing (`BATTERY_BASELINE.md`).

### P3 (§14.1) phonetic cells — transcribed, p-values recomputed

One generation seed (11) on Kabyle panels: the preregistration itself
warns a raw–EMA difference "mixes a weight effect with the sampling
path" and licenses only paired tests. Headline cells (raw→EMA):

| cell | raw | EMA | disc raw-only/EMA-only | recomputed p |
|---|---:|---:|---:|---:|
| K0L zˤ joint /150 | 108 | 86 | 29 / 7 | 0.00031 |
| K0L plain-k kept /72 | 51 | 40 | 12 / 1 | 0.0034 |
| K0b q-marked /430 | 144 | 119 | 51 / 26 | 0.0059 |
| AB6n q-marked /433 | 353 | 378 | 24 / 49 | 0.0046 (EMA higher) |
| B6d zˤ identity /150 | 119 | 131 | 3 / 15 | 0.0075 (EMA higher) |
| G1 anchor q-marked (spurious) /432 | 78 | 39 | 55 / 16 | 3.8e-6 |

Pooled: EMA marks LESS (zˤ marked p=0.0019, q marked p=0.0005 as
published); **direction is not constant across arms/seeds** (K0L loses 22
joint tokens, K0Lb gains 9; neither weight set passes the ≥100 bar in
both seeds). Parent-language stopping reverses too: anchor caps EMA/raw
10/34 (EMA far better) vs K0L 20/9 (EMA worse, p=0.012); parent PER does
not differ beyond one marginal interval (K0Lb calibrated −0.013).
§14.2 localisation (K0L@2000, zˤ panel): EMA trails later by +0.89…+1.58 s
in four constant-LR arms (caps 0→4…11) with active speech unchanged —
"speaks the same, stops later"; the decaying-LR anchored arm reverses
(−0.47 s) but confounds cool-down with stop anchoring. §14.2b's α-line and
plain-mean (K0X-AVG) tests were pre-registered; their committed readout
is the §14.3 stop table only — **no per-row α/AVG numbers in this
checkout**.

### P5/P6 (127-row panel) and P7 (French curves), transcribed

- G1-original raw caps 18.11% (23/127) vs EMA 2.36% (3/127); late-proxy
  41 vs 26 (`SCAN_ANALYSIS.md`). A0/A1 raw caps 2.36% each; EMA caps
  0.79% / 0%. Same checkpoints, gen seed 11, but G1's raw readout used its
  historical encoder/evaluator pair — cross-model rows confound more than
  weights; within-model raw→EMA rows are the paired part.
- French Gate-0: RAW ≈ EMA ≤2k steps; RAW worse at 4k (FX3 Δ+0.039,
  sign p≈1.7e-5; FX3b-2k Δ+0.0135 CI>0) — published reading: "overexposure
  lives in the weights; EMA lag secondary". B1: CTRL/BAL RAW@500
  0.1049/0.1078 vs EMA@500 0.1031/0.1096 (dead heat); RAW@4k 0.1820
  (CTRL, launch-recorded) / 0.1718 (BAL) vs EMA@4k 0.1373/0.1532.
  B2B within-arm 4k−500: EMA +0.0292 [+0.018,+0.041], RAW +0.0329
  [+0.021,+0.046]. B3: RAW@1000 0.1014 best RAW point; 4k−1000 RAW
  +0.0215 [+0.010,+0.035]. In every French cell pair, **EMA@4k ≤ RAW@4k**
  and the two agree at ≤1–2k. PV retention macro exists for EMA only.

## Single-arm EMA-only results often misread as EMA evidence

These contain **no raw twin**; contrasts inside them are about something
else. Citing them for or against EMA delivery is a category error.

| Artifact | What it actually contrasts | Why it gets misread |
|---|---|---|
| `pilot_battery.json` (C0/C2/D3) | eos_weight 0.1/0.2 and guided-EOS, 500 steps from D3A3000-EMA, **all EMA delivery** (`build_pilot_gens.py`: `UPB_GEN_WEIGHTS=ema`) | "EMA battery" label; arm names look like weight arms |
| `c2_battery.json` (A0/A1) | progress/ending heads on/off, 500 steps, **all EMA delivery** | same |
| `battery_v3eb_ar.json` (ARZH3, EB3) | Arabic panel (n=32, 1 seed) and E-B prompt-trim panel (n=94, 1 seed) vs battery — different panels/checkpoints | sits in the same JSON family as v1/v2 |
| N2 EMA curve (§16.1) | steps 2k→4k **on EMA only** (raw §14.2d readout not found committed) | read as a training-dynamics curve; EMA window grows with step (confound stated in prereg) |
| Downloads diagnostics pack (2026-12-27) | single checkpoint `SEQSTEP5D3BAR-S23R1` @3000, `weights: ema`, 12 rows, `checkpoint_label: None` on every row | 12-row listening pack; no arm labels distinguish raw/EMA — **usable as EMA-only illustration, never as paired evidence** |
| Gallery/release EMA readouts (G1/A0/A1 EMA table, A1 causal suite) | boundary conditioning / model identity, EMA delivery fixed | "EMA caps 0%" cells quoted without the raw twin (P5 supplies it only for caps) |
| `FINDINGS.md` S74-16 battery line | D3b-R1-EMA vs D3A3K-raw **point estimates across checkpoints** | reads as a delivery effect; it is P2 (confounded) |

## Q2 detail — non-monotonic curves and the EMA-window confound

Curves showing capability rising then falling (or spiking) with steps:

1. **French PER (FX3/FX3b; CTRL/BAL; B2B; B3).** Trough at 500–1,000 steps
   (PER ~0.10), degradation by 4,000 (EMA +0.03…+0.04 over trough; RAW
   worse). B3 locates the EMA trough at 1,000 (0.0984) with RAW agreeing
   (0.1014). Intermediate checkpoints 100/250/500/1k/2k/4k exist; **RAW
   was read only at 500 & 4k (B1) and 1k & 4k (B3)** — the 100/250 RAW
   points that would test an early-acquisition trough on raw weights were
   never generated ("RAW at 100/250/1k (not evaluated)" — B1 receipt).
2. **PV500 caps spike.** Parent-panel caps fail at 500 steps in every B1–B3
   arm (Δ+6…+9 vs W2) while PV macro PER is clean and French caps sit at
   floor (1/100). t*=500 remains unverified for exactly this reason.
   PV was read at 500/4k only; 100/250 PV exists on disk, unread.
3. **N2 Kabyle (EMA).** q joint climbs 2k→3k→4k in both seeds (61/55 →
   81/93 → 120/121 of 434); zˤ joint descriptively peaks at 3,000
   (116→110, 121→117) with **no rule reading 3k-vs-4k** ("peaks at 3,000
   is not concluded" — §16.2); Swahili retention worsens monotonically
   (+0.03/+0.05 @3k → +0.083/+0.086 @4k, CIs exclude 0 @4k both seeds).
4. **B1/B2B/B3 PV4000 retention failure** (+0.020…+0.025 macro at 4k,
   clean at 2k) invariant to replay composition, LR schedule and donor
   dose — with the receipt's own causal-scope correction: step count,
   replay overexposure, TF/free-running mismatch and EOS drift remain
   confounded.

Why none of these separates EMA-window from training dynamics: the ramped
decay `min(0.999,(1+s)/(10+s))` makes the averaging window a function of
step (~55@500, ~110@1k, ~220@2k, ~450@4k; parent share <1e-15 by step 500
— §14.1). An EMA curve therefore mixes "more training" with "longer
average" by construction, and the one arm family that could break the tie
(RAW read at every step) was read sparsely. The §14.2b plain-mean test
(K0X 2k/3k/4k raw average vs its components) is the only historical design
aimed at "averaging itself damages stopping" — its numeric readout is not
in this checkout.

## Q3 detail — seed variance calibration

- **Generation-seed (sampling) noise, battery:** within identical weights,
  seed 11 vs 29 flips the cap outcome on 8–12/94 filenames (P1 arms:
  raw 12, EMA 9, D3b 8 — recomputed, matches stored `seed_sensitivity`);
  median |log duration ratio| spread 0.054–0.085. Pilot/C2 EMA arms show
  the same floor (caps discordant 2–10/94). Caps are "seed-lottery items"
  (battery receipt) — a 3-cap net difference (P1) is inside this floor.
- **Generation-seed noise, 127-row panel:** gen seeds 29/47 give 10/127
  and 8/127 caps vs seed 11's 0/127, mean duration +0.77–0.83 s (causal
  suite CPU follow-up; seed-11 identity verified 127/127, so not a staging
  artifact). §14.2c: 32% of G1-EMA normal stops land on seed-shared frames.
- **Training-seed noise:** §14.1 direction flip (above); C1 four seeds
  zˤ joint 70/81/71/86 (range 16/150 ≈ 10.7pp at identical recipe);
  N2 two-seed Swahili @4k agrees (+0.086/+0.083 — a rare consistent cell);
  EOS-anchor seed-23 replication reverses seed-11 (caps 13 vs 1).
  B1–B3 deliberately skipped seed 23 (adaptive rule), so **the French
  4k-degradation curve has no second-seed replication at all** — its
  seed robustness rests on FX3/FX3b (different donor dose) only.
- **Implication for delivery claims:** at n=188 paired, a caps effect needs
  roughly ≥7 net discordants in one direction to reach McNemar p<0.05
  (P1 has 3: 5/2). P1's trail>2s effect (net 12, disc 14/2) clears that
  bar pooled but not within seed 29. Any future raw-vs-EMA claim at this
  panel size should pre-register the endpoint (trail>2s vs caps give
  opposite verdicts here) and ≥3 generation seeds, as the night review
  already demanded.

## Confounds blocking causal reading (even where pairs exist)

1. **Sampling-path divergence.** Same generation seed ≠ same sampling
   path once weights differ; paired binary tests absorb this honestly,
   but effect *sizes* from single-seed panels (P3 Kabyle, P5/P6 seed 11)
   cannot be separated from seed luck — the preregistrations say so.
2. **Checkpoint≠weights pairs quoted as delivery effects** (P2; FINDINGS
   S74-16 line; downloads pack's R1 checkpoint).
3. **EMA window grows with step** — every EMA step-curve confounds
   training with averaging length (above). Short continuations forked
   from EMA with a restarted shadow (~57-step effective window at step
   500; parent retention ~1e-18 vs constant-0.999's 0.606 —
   `PREPROCESS_AUDIT.md` P9) mean "EMA" at 500 steps ≈ recent-raw average,
   so raw≈EMA there tests volatility, not parent retention (H3
   reconciliation, binding correction).
4. **Encoder+backbone averaged jointly** — no historical pair separates
   encoder-EMA from backbone-EMA except §14.2's single-checkpoint mixes.
5. **Endpoint choice flips verdicts** (P1: trail>2s yes, caps no;
   dur_ratio proxies are duration ratios, not content completion —
   premature/omission truth needs the recogniser leg, empty on this panel).
6. **Single panel family** (preserve/test8, self-prompt only) for all
   battery pairs; no pause/quiet-coda slices yet.
7. **Missing per-row artifacts** for P3–P7 in this checkout: transcribed
   counts cannot be re-audited for pairing keys, coverage or missingness
   here. `contract_weights` unrecorded in battery JSONs (P1 identity
   rests on specs).

## NOT measured — gaps LAN must fill

1. **Raw twins for every EMA-only battery arm** (pilot C0/C2/D3, C2
   A0/A1): generation-only, same checkpoint/panel/seeds/bundle. Until
   then those receipts say nothing about delivery.
2. **A0-raw / C0-raw volatility probe** on the exact C2/pilot bundles
   (already designed, `LAN_PLAN.md` Stage 1–2; falsifier ≥3pp trail>2s
   or ≥3 caps ⇒ multi-step checkpoints + 2nd training seed everywhere).
   Note the H3 correction: raw≈EMA there does **not** test parent
   retention (P9); only a constant-0.999 fork does.
3. **RAW reads at intermediate steps** (French 100/250/1k/2k; PV 100/250)
   from saved checkpoints — generation-only cost; separates trough shape
   from EMA-window growth.
4. **Paired raw-vs-EMA retention** (PV panel on RAW at 500/2k/4k) — does
   not exist at any step.
5. **Paired raw-vs-EMA phonetic cells on a calibrated panel** with twin
   false alarms + coverage (battery preserve panel's probe cells are
   empty; §14.1 cells are single-gen-seed and worker-local).
6. **§14.2d readout** (N2 RAW @3k/4k) committed with per-row tables, or
   an explicit ABANDONED marker — currently pre-registered, readout not
   findable in repo.
7. **§14.2 mixes / §14.2b α-line / K0X-AVG numeric tables** committed
   (only the §14.3 stop-table summary survives here).
8. **≥3 generation seeds** for any delivery-effect claim at n=188, with
   the primary endpoint pre-registered (trail>2s and caps disagree in P1).
9. **`contract_weights` recorded in readout JSONs** (evaluator summary
   passthrough exists; the battery analyzer reads it but all arms show
   `None` — wire the generation-time value through).
10. **Second training seed for the French degradation curve** (FX3/FX3b
    differ in dose; B1–B3 seed 23 was skipped by adaptive rule).

## MEASURED/descriptive vs causal — strict separation

**Measured (descriptive, within stated scope):** P1's paired differences
above (trail>2s −6.4pp CI excludes 0 pooled, seed-11-concentrated; caps
−1.6pp CI includes 0); §14.1's discordant asymmetries (recomputed p
match publication); French RAW≤EMA ordering at 4k vs equality ≤2k;
seed-noise floors (cap discordance, duration spreads, 127-row seed caps);
non-monotonic step curves as *shapes*.

**Licensed narrowly:** within P1's design (same checkpoint file, panel,
seeds, bundle — only `UPB_GEN_WEIGHTS` flipped), the generations differ
because the delivered weights differ; that is what a delivery contrast
means. The honest estimate is "EMA delivery changed seed-11 trail>2s
outcomes on this panel; seed-29 and caps endpoints show no established
difference at n=188." Nothing stronger.

**Not established (hypotheses / blocked):** that EMA delivery *generally*
improves EOS (P3/P5 disagree by arm and seed; P2 is confounded);
that any step-curve feature (trough, PV500 spike, 4k degradation) is an
EMA-window effect rather than training dynamics (window∝step confound +
sparse RAW grid); that EMA explains C0→A0 (H3 P9: at 500 steps the ramped
EMA is a ~57-step recent average — parent retention untested by any
raw/EMA pair); any retention or phonetic claim for raw-vs-EMA (unmeasured,
above). Correlations between steps, window length, exposure and EOS drift
are exactly the confounded bundle the B3 receipt's correction names;
this inventory adds the delivery-weights axis to that bundle without
claiming to have separated it.

*Files changed by this analysis: this receipt and `analysis_c.py`
(both under `reviews/20261229_ema/`). Read-only
elsewhere. NOT verified: worker-local per-row tables for P3–P7 (not in
checkout); §14.2d execution status; generation-bundle byte identity
beyond recorded revs; any listening/content truth on battery rows.*
