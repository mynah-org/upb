# EOS taxonomy, permanent battery v2, protection contract, next intervention (2026-12-26, Mac-only design)

Status: **design only**. No generation, training, SSH or worker access was used.
Every number below is traced to a receipt or note read in this checkout
(`reviews/20261225_eosinv/`, `reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md`,
`FINDINGS.md`, `PLAN.md` §13.17–13.32, `docs/SUPERVISED_TRACK.md` §28/§41/§45–47/§64–71b,
`upbn/acquire3.py`, `upbn/objective3.py`). Items not established are listed in §5.
Nothing here ratifies a gate threshold or authorizes GPU spend; battery v2 and the
§4 screen each need their own pre-registration, independent review
(`docs/REVIEW_POLICY.md`) and owner GO before binding use.

## 1. Reconciled definitions

The pre-oracle record conflated eight different objects under "EOS problems".
They have different instruments, and a pass on one says nothing about another.
The PT and AR suppression oracles (`EOS_ORACLE_NOTE.md`, receipts
`oracle_v1.json` / `oracle_ar_v1.json`) force the split: the duration-based
label that dominated prior EOS accounting does not identify missing content.

### 1.1 Duration-anomaly (ratio bands) — screening signal only

`duration_ratio` = generated duration / **whole reference file duration**
(`ANALYSIS_existing.md` §1). Bands in use: gross-short <0.5 (evaluator
`short_rate`), premature-proxy <0.8, in-band 0.8–1.25, late-proxy >1.25,
gross-long >1.6 (evaluator `long_rate`). The denominator includes reference
leading/trailing silence, so the band measures file-length mismatch, not
content. Recorded magnitudes: gallery premature-proxy 21/78 = 27%
Wilson [.18–.38] with none <0.5; AR gallery median ratio 0.695 (9/10 <0.8);
matched G1-EMA vs A0-EMA panel (n=127, seed 11) premature 18 vs 21, late
26 vs 26, cap 3 vs 1 (`SCAN_ANALYSIS.md`); RAW→EMA caps 23→3 on the same panel.
**Retirement (see §2.4):** a duration band must never again be reported as a
"premature-stop rate" or "late-stop rate" without a content label. The
evaluator `short_rate=0` hiding the 27% proxy mass is the canonical failure.

### 1.2 Linguistic incompleteness (content coverage) — primary EOS quantity

The target phone/word sequence is not realized in the generated audio before
the stop. Instrument used by the oracle: forced alignment of both natural and
EOS-silenced wavs to the target IPA (pinned recognizer, collapsed ids,
phone-index Viterbi in `eos_oracle_analyze.py`); coverage = last target phone
index reached / total phones. Results:

| panel | premature band (ratio <0.8) | natural coverage | silenced coverage | items gaining >5% |
|---|---|---|---|---|
| PT100 / D3A3000 (`oracle_v1.json`) | n=18, ratios 0.44–0.80 | median 1.0 (min 1.0) | median 1.0 | **0/18** |
| AR100 / D3b-line (`oracle_ar_v1.json`) | n=30, ratios 0.53–0.80 | median 1.0 | median 1.0 | **0/30** |
| PT complete controls | n=80 | 1.0 | 1.0 | 0/80 |
| AR complete controls | n=70 | 1.0 | 1.0 | 0/70 |

Every duration-premature item on both panels already reaches the final target
phone at natural stop; silenced continuations run to the 375-frame cap with
zero additional ordered phone recovery. EOS logits at natural stop in the
silenced traces (recomputed from receipt rows `eos_logit_at_tnat`,
`eos_logit_max_pre_tnat`): AR premature median **+3.83**, AR complete **+3.38**
(note addendum values, verified against `oracle_ar_v1.json`); PT premature
median +2.52, PT complete +2.08. Pre-stop maxima are suppressive (AR medians
−5.91 / −5.43, maxima −1.41 / −1.12; PT medians −6.95 / −4.69) — no early
crossing spikes, though isolated excursions come within ~0.1–1 logit of the
−1 threshold (gallery max pre-final −1.13, `ANALYSIS_existing.md` §4).
Consequence: **there is no threshold-delay or suppression headroom on either
panel by content measurement.** Gallery trace phenomenology agrees in kind:
premature-proxy finals are the *strongest* crossings (median +3.16 vs +1.93
in-band), not marginal grazes.

### 1.3 Phonetic error

Content is realized but with wrong segments/features (substitutions, PER-class
errors). Duration-blind and stop-blind. Measured per language/contrast with
calibrated recognizers or frozen probes; e.g. the KA dose readout's AR
interference at D1000 (+306 errors, vowel-dominant +155 of the excess,
`KA_DOSE_READOUT_V1.md`), and PT/DE/ES retention intact at the same dose point
(median ΔPER 0). A checkpoint can stop perfectly and still carry phonetic
error; EOS instruments must never be read as phonetic verdicts.

### 1.4 Internal omission

A content gap mid-utterance with on-time stop. Blind by construction to every
duration instrument, and to `p_complete` (false-complete 0.90–0.98,
`ANALYSIS_existing.md` §5). The scoped STIT leg `internal_del_llr` is at
AUC 0.550/0.582 (DEV-A/B) — near chance, explicitly **cannot pass or fail a
gate**. Current honest instrument: recognizer transcript deletion pattern vs
reference (plus human panel where calibrated), reported INCONCLUSIVE where
the recognizer is uncalibrated for the language. No panel to date has a
locked internal-omission rate; that gap is carried in §5.

### 1.5 Acoustic-end stop (mechanism descriptor, not a defect class)

Under teacher forcing the EOS head fires at the reference *audio* end,
trailing silence included (TF v1: stop−gt_len median 0, real crossings 34/34,
`SUPERVISED_TRACK.md` §64). TF v3 paired differential (§64c, branch A1):
firing after Tend-trim +25 silence frames 51%/48% (pv, D3A/PAR) vs 1% at the
0.5·Tend control; pt 32%/36% vs 7%; arm profiles near-identical. §66/§71b:
RATE_SLOW fires at warp completion (1.25× duration); TRUNC_ONLY suppresses
past the original Tend (Δk3 ≈ −10, `DESIGN_NOTES.md` §3); insertions shift
firing by +K (pure TIMER rejected), while timer-vs-pure-progress remains
OPEN (§71b corrigendum). Reconciled reading: under GT latents the head behaves
as a content-plan × acoustic-end detector; TF/free calibration (§71, pt
n=98: TF offset median 0 vs free-run −13.9 frames, r=0.16) shows the free-run
divergence is a closed-loop trajectory phenomenon, not an EOS-clock offset.

### 1.6 Late stop

Content ends and EOS fires afterwards. Two sub-classes with different physics,
split in the gallery artifacts: **silent-tail-dominated** (4 of 5 late-proxy
items; trailing near-silence 1.76–3.12 s, median 2.72 s — the head generated
non-speech before firing) vs **active-long** (§1.7). Instruments: STIT
`trail_s_est` / speech bounds + trace post-end reaction (mean/max logit in the
0.5 s after speech end), never ratio >1.25 alone. Standing magnitudes: PV
late 0.42–0.47 inherited verbatim in every D3 checkpoint from step 1000
(FINDINGS §61/§62); no global bias in [−4,+4] cures PV late (item-persistent,
§60/§61 CPU) — the bias-cure form is falsified, so late stop is not a
calibration-offset defect in that tested form.

### 1.7 Babble / extra appended content

Speech continues past text end: repetition, invented continuation or babble.
Gallery exemplar: fr item at ratio 2.776, 348/375 frames, silent tail 0.00 s
at speech-level RMS — from duration/energy alone it is indistinguishable from
very slow valid speech. Instrument: recognizer transcript vs reference +
`cap_anatomy` EXTRA_SPEECH class; STIT `extra_tail_llr` (AUC 0.926/0.918) is
supporting only and does not lock conjunctively. This is the class that
threshold-delay interventions manufacture: delaying a content-complete stop
buys a babble/silence tail (oracle silenced continuations to cap, zero phone
recovery), so any EOS intervention is gated on this class not worsening (§4).

### 1.8 Frame cap (degenerate trajectory endpoint)

`hit_max_frames` at 375 frames (0.08 s/frame ⇒ 30 s). A cap hit is not "long
but stopped"; it is a trajectory that never fired. Standing leg: caps8 pooled
8-seed cap rate ≤2.0% † (PROTOCOL.md §5). D3a@3000 failed it pooled (2.26%,
FINDINGS §63) after a standard-panel pass — single-seed or small-n zeros do
not pass (gallery 0/78 has Wilson upper bound 4.7%). Every capped item gets a
content class via `cap_anatomy.py`: incomplete / complete-then-tail /
extra-speech / non-speech tail. EMA materially reduces caps (23→3 RAW→EMA,
matched G1 panel); that is a weights effect, not an EOS-head verdict.

### 1.9 Measurer limits — what recognizer-alignment coverage can and cannot certify

Coverage is the battery's new primary leg, so its limits are stated as part of
the definition, not as footnotes:

- **It can certify:** ordered visitation of the final target phone before the
  natural stop under a constrained alignment, and the absence of recoverable
  additional ordered target phones in an EOS-silenced continuation up to cap.
  That is exactly what falsified content truncation on PT/AR premature-band
  items, and it is sufficient to retire duration-proxy gating.
- **It cannot certify phonetic correctness.** The Viterbi walk is constrained
  to the target sequence; substituted or garbled realizations can still reach
  the final index. Coverage 1.0 is compatible with high PER.
- **A 1-frame spurious visit counts as reached.** The receipts store
  `end_frame_by_phone` per item, which permits a stricter minimum-duration
  audit; that audit has not been run (oracle note caveat). Until it is, 1.0
  coverage means "visited", not "realized for a phonetically plausible span".
- **It inherits recognizer error on generated audio.** Floors are per
  language (ES real-pool PER floor 0.122); the PT-native head failed its lock
  gate (VAL PER 0.367 vs ≤0.25–0.30 registered, final reduced phones not
  certifiable, DROP_LAST1 false-complete 0.827). Coverage on PT therefore
  rests on the pinned recognizer's alignment behaviour, not on a locked
  PT completeness instrument. Tilde-stripped IPA is an alignment-only
  normalization recorded in `eos_oracle_analyze.py`.
- **Alignment likelihood is not completeness evidence.** Soft-DP over
  emission posteriors is at chance for terminal truncation (AUC 0.522,
  `M3_GAP_SOFTDP_NOTE.md`) and RT-trained heads collapse on generated latents
  (GEN AUC 0.357–0.675 vs RT 0.877–0.942). The oracle's reached-index
  functional is a different (and, for the truncation question, adequate)
  statistic; neither may be substituted for the other.
- **Abstentions are cells, not deletions.** Items the recognizer cannot align
  enter denominators with worst-case bounds (all-missing-as-failure), per
  standing reporting rules. Coverage <50% scored ⇒ INCONCLUSIVE-coverage.
- **Internal omissions are invisible to terminal coverage.** Reaching the
  last phone says nothing about a missing middle phone; §1.4's instrument
  remains required and currently uncalibrated (§5).

## 2. Permanent EOS battery v2 (extends PROTOCOL.md v1; does not duplicate it)

Baseline retained whole: `reviews/20261225_eosinv/PROTOCOL.md` v1 — P0 parent
baseline cached per parent, dose-checkpoint screening at every saved step,
P1 endpoint full battery; panels EOS-TGT (n≥120), EOS-RET (n≥50/language,
pooled ≥300), EOS-LEN strata (short <50f / mid 50–90f / long >90f expected
frames, pre-generation), EOS-STRESS (n≥30); ×3 generation seeds (11, 23, +
one pre-registered) × ≥2 `explicit_independent` prompt voices (`self_split`
a separate stratum, never pooled); caps8 8-seed pooled leg (§63 form);
§5 † blocking legs (diagnose class, caps8 >2.0%, measurer-INCONCLUSIVE
fail-closed) and ‡ retention-regression proposal; §6 inherited-vs-induced
two-verdict rule; §7 integration points; §9 receipt requirements. Battery v2
adds or amends only what the oracle and the AR-mitigation arm changed:

### 2.1 Content leg becomes primary (the oracle amendment)

- **Primary estimand** at P1 (and P0 for pairing): per item×seed×prompt cell,
  forced-alignment coverage at natural stop + suppression-gain label from a
  silenced continuation on a stratified subsample (all duration-premature-band
  items up to a pre-registered cap, plus matched complete controls, plus every
  late/cap item). "Content-truncated" = coverage <1.0 at natural stop **and**
  silenced-continuation gain >0.05 (the oracle's registered >5% rule, kept).
  Rates carry Wilson intervals, denominators, abstentions + worst-case bounds.
- **Secondary:** content-anchored duration ratio (STIT speech-end vs
  reference speech-end) and silent tail (`trail_s_est`); trace summaries
  (`eos_trace_summary.py`); cap anatomy content class per capped item;
  recognizer transcript deletion/insertion patterns for §1.4/§1.7 where the
  language recognizer is calibrated, INCONCLUSIVE-measurer otherwise.
- **Screening only:** whole-file ratio bands, threshold-replay sweeps, RMS
  silent-tail proxies, STIT legs individually (`tail_margin` AUC .989/.982
  and `extra_tail_llr` .926/.918 supporting; `internal_del_llr` /
  `extra_insert_llr` near chance, never gating), m_hat/p_hat channels.
- Proposed ‡ gate for ratification (report-only until then): paired
  child−parent Δcontent-truncation on RET pooled, point >+3 pp with CI lower
  bound >0 blocks (mirrors PROTOCOL §5.3 form, estimand replaced). No ‡
  number in v2 is binding until owner GO + review, per PROTOCOL's own rule.

### 2.2 Per-acquisition protocol (pre / during / post)

- **Pre (P0, once per parent, cached):** full v2 battery on the fork parent
  with identical panels/seeds/prompts/evaluator revision; **plus replay-pool
  census receipt** (§3.1): per-language row counts in the exact replay
  manifest + `--replay-languages` list the arm will run with. A parent
  language with zero replay rows is declared unprotected before training
  starts (the §13.32 AR discovery: `replay_pvdeespt_trim` held 0/3,021 AR
  rows while AR retention was being attributed to the recipe).
- **During (dose):** at every saved checkpoint, cheap screening only —
  free-run GEN on TGT + PV/RET panel, 1 seed, ratio bands + cap + traces, no
  transcript scoring (PROTOCOL §1, unchanged). Dose cells are warnings that
  must be explained at P1 if the endpoint recovered; they never gate and
  never certify content.
- **Post (P1, endpoint, export weights):** full §2.1 content leg ×3 seeds ×
  ≥2 prompts, caps8 extension, diagnose dump leg, controls (§2.3). Paired
  P0→P1 discordants per language and pooled; inherited pathology and
  acquisition-induced regression reported as separate verdicts (PROTOCOL §6).
- **Stress cells (diagnostic-weight, mandatory at P1):** length strata
  (short/mid/long as above); rate variation (fast/slow prompt tempo);
  pause-heavy texts and silence-extended prompts (pause-robustness control,
  PROTOCOL §4); **terminal-content items** — texts ending in reduced/low-
  salience final phones and long final words, the class where PT
  DROP_LAST1 certification failed and where a 1-frame coverage visit is most
  likely to flatter the result (§1.9). Stress cell failure is reported, not
  pooled into TGT/RET rates.

### 2.3 Negative controls (retained from PROTOCOL §4, one correction)

1. **Head-silenced dump** — reference trajectory only; prevalence from
   forced-cap dumps is invalid by design (PLAN §13.25). Never a rate.
2. **Text-mismatch free-runs** — with the variant-(a) correction
   (`VARIANT_A_FREERUNNING_NOTE.md`): generations conditioned on a wrong IPA
   plan are faithful to that plan (TF-transfer AUC 0.499/0.503; free-trained
   arms 0.41–0.52), so deranged-prefix cells are an expected-null machinery
   control, not a mismatch detector. Divergence tests must use natural
   defects against the model's own plan or audio-side manipulations.
3. **Pause/room-tone continuation** and **zero-audio/empty-text** controls —
   counted, classified outcomes; silent failure invalidates the cell.
4. **New: silenced-continuation oracle as the positive control for the
   content leg** — the same items run natural vs suppressed; a panel where
   gain ≡ 0 must show it on items the duration bands call premature before
   any "no truncation" claim is accepted.
5. **New: clock/VAD baselines for any probe leg** — elapsed-time f(t)
   (+length) and silence-energy/VAD predictors reported beside every learned
   readout; elapsed-matched pair evaluations where a pure clock scores 0.50
   by construction (LEVEL2 deconfounder form).

### 2.4 Retired by v2 (explicitly)

- Whole-file duration-ratio bands as named premature/late **rates** or gates
  (kept only as screening statistics, §2.1).
- Evaluator gross bands (`short_rate` <0.5 / `long_rate` >1.6) as EOS health
  summaries.
- Single-seed or single-prompt EOS cells supporting any claim (gallery:
  prompt voice alone moved 6/18 items across bands; seed sensitivity
  unassessable at seed 11 only).
- Head-silenced dump prevalence readings (already invalid; any residual use
  retired).
- Threshold-replay sweeps as serving-threshold selectors (screening only;
  replay cannot select a serving rule because the post-stop trajectory
  would differ).
- `p_complete`, m_hat, p_hat as completeness certificates or serving
  controllers (blindness FC 0.90–0.98; serving gates failed, §64c).
- Soft-DP/alignment-likelihood functionals as completeness verifiers
  (TRUNC AUC 0.522; RT→GEN transfer collapse).

### 2.5 Cost (anchored, ±50% until first v2 run records actuals)

PROTOCOL §8 estimate stands for the base battery (≈3.5–5.5 GPU-h per
acquisition with cached P0). The oracle leg's anchor: the 2026-12-25/26
window that produced FREECAP-PT + PTMISMATCH + oracle captures charged
~0.13 GPU-h total wall (PLAN §13.30). Budgeted at **+0.2–0.4 GPU-h per P1**
for silenced continuations on the stratified subsample (two panels ≈100
items each at oracle scale), i.e. v2 ≈3.7–5.9 GPU-h per acquisition with
cached P0. If budget forces a cut, PROTOCOL §8's rule stands: cut RET panel
breadth (rotate languages), never seeds <3, prompts <2, P0 pairing, or the
content leg — those cuts destroy the estimands.

## 3. Functional-protection contract for continual acquisition

### 3.0 Verified mechanism (read in source, 2026-12-26)

In `upbn/acquire3.py` the mixed batch is built donor-first
(`rows[:n_donor]` donor, `rows[n_donor:]` replay) and anchor rows are marked
by position: `anchor_rows = torch.arange(batch_size) >= n_donor`
(lines 785–789), passed to `native_loss3` for every anchor term. In
`upbn/objective3.py` all three anchor terms are masked to those rows:
`anchor_terms` builds `m = mask & rows` (z) and `e = shifted & rows` (EOS
logits, MSE to the frozen parent under identical inputs/dropout draws);
`anchor_vel_term` matches instantaneous velocity at the same interpolant
point on the same rows. Donor rows are **never anchored** — by design, since
the donor must move the model. Guards: anchoring with no replay rows left in
the batch is refused (`--donor-share` leaving zero anchor rows ⇒ exit,
lines 431–432); the step-0 `anchor_calibration.json` is a fork-identity
sanity record only (anchor ≡ 0 at fork; it cannot calibrate λ).

Consequences that the contract must price in:

- **Velocity/EOS anchoring acts only on sampled replay rows.** A language
  absent from the replay pool receives no ordinary replay training *and* no
  anchor gradient. Measured twice: the §37-family arms ran with DE absent
  from `--replay-languages` (velocity gains measured on PV rows only,
  SUPERVISED_TRACK §46 addendum; correcting it removed DE retention loss,
  −0.0005 [−0.0047,+0.0036] s11), and the KA screen ran with **zero AR rows**
  in `replay_pvdeespt_trim` while AR degraded monotone in donor dose
  (median ΔPER +.022/+.042/+.062 at D250/500/1000, FS0 0.000). Adding 360
  panel-disjoint AR train rows restored the AR leg (paired median ΔPER
  0.0000, aggregate −0.0053 vs +0.062 unmitigated; FS0AR 0.0000, no masking)
  at a pre-registered Pareto cost to ka velar acquisition (.357 < .40;
  PLAN §13.32). **Attribution limit, stated plainly:** the AR arm changed
  replay *presence* and anchor *exposure* together (AR rows enter both the
  ordinary loss and, at `--anchor-vel-weight 1.0 --anchor-eos-weight 0.01`,
  both anchor terms); the design cannot separate "rows present" from
  "rows anchored". The contract below therefore protects at the pool level
  first and treats anchor-term attribution as still open.
- **EOS/z anchors are conditioned-pass only.** The serving-time CFG-guided
  combination itself is not anchored (recorded in every anchored run's
  config, `acquire3.py` lines 704–706). The one existing handle on the
  unconditional branch is `--anchor-vel-null-prob` (velocity matching with
  text dropped on a random subset of anchor rows, weight scaled by the
  drawn fraction); the AR-mitigation arm ran it at 0.0, so its unconditional
  branch was unanchored. EOS/z have no null pass at all.
- **Anchor efficacy is seed-fragile.** §28 parent-anchored EOS matching
  (λ=0.03) rescued PV500 caps at seed 11 (1 vs 10, p=0.0156, dose-responsive
  in λ) and failed seed-23 replication (13 vs 1, p=0.000977). SEQDIST
  velocity anchoring (λ=1.0) cut DE loss ~60% vs matched controls with CIs
  excluding 0 while still failing §37 gates; λ=2.0 stalled. No single-seed
  anchor claim is admissible (§3.1, rule 5).
- **TF anchoring matches parent behaviour on GT-history states.** Free-run
  states diverge from TF states (§71 calibration, r=0.16). The anchor is
  therefore a proxy retention signal; the battery v2 P1 free-run content leg
  is the arbiter, not anchor telemetry.

### 3.1 Contract (every future acquisition, default-on unless pre-registered otherwise)

1. **Census before training (fail-closed).** Receipt listing, for the exact
   manifests/flags the arm will run: replay row counts and audio seconds per
   parent language, sampler law (row-uniform vs language-balanced), and
   planned exposure (steps × batch × replay share per language). Any parent
   language with zero replay rows is declared **unprotected**: its RET claim
   is blocked (INCONCLUSIVE-protection) until rows are added — never
   silently carried. Panel-disjointness of added rows (utterance/text/
   speaker overlap vs eval panels) audited pre-training.
2. **Anchor rows = the replay tail of every main batch** (existing
   mechanism, no code change). Pre-register `n_anchor` (= batch ×
   (1−donor_share), ≥2; the trainer guard only enforces ≥1) and report
   realized exposure per checkpoint from telemetry (`anchor_vel_ratio`,
   `anchor_eos_weighted_ratio` medians), not just the flags.
3. **Losses on those rows:** velocity anchor **on** at λ_vel=1.0 (the
   SEQDIST operating point; λ=2 stalled — dose escalation beyond 1 needs its
   own screen). EOS-logit anchor on at λ_eos=0.01 as a retention term (the
   AR-arm value) — included for trajectory retention, never claimed as an
   EOS cure alone (§28 seed-23 failure). z anchor off by default
   (SEQZ attribution was inconclusive on the broken-replay config).
   `--anchor-vel-null-prob > 0` is the registered single-variable candidate
   for anchoring the CFG unconditional branch; until screened, receipts must
   state "guided combination unanchored" verbatim.
4. **EOS-specific functional distillation, only if rule-3 anchoring leaves a
   paired P1 EOS regression** (options ranked by machinery cost):
   (a) *terminal-window EOS anchor* — parent EOS logits over the last K
   frames + stop frame on replay rows (DESIGN_NOTES candidate #2; needs a
   trainer change + review: today's `anchor_eos` is full-valid-frame MSE);
   (b) *free-run rollout distillation* — match parent EOS trajectory on the
   child's own periodically regenerated rollouts (#4; new machinery, highest
   confounding, last resort). Both are screened at 500 steps, both seeds,
   against the rule-3 arm as matched control (see §4 for why neither is the
   next window's first spend).
5. **Both-seeds rule.** Any anchor/distillation efficacy claim requires
   seeds 11 and 23 pre-registered; a single-seed rescue is a known failure
   mode (§28), reported as INCONCLUSIVE, not a result.
6. **Dose visibility.** Anchor telemetry + dose EOS screening (§2.2) at
   every saved checkpoint; protection that fails at step 1000 and recovers
   by endpoint is reported as such.

## 4. Next EOS intervention: one primary, one fallback (not threshold-delay)

Constraints every candidate must respect (all measured, §1): premature-side
headroom is zero on PT+AR (oracle 0/18, 0/30); the remaining content defects
are late/silent-tail, cap, babble/extra and (unmeasured) internal omission;
under TF the head already suppresses when content is missing and fires at
warp completion (§71b) — the defect is closed-loop; frozen free-run states
carry no *linear* remaining-content signal beyond elapsed+length
(partial dR² ≤0 in 5/6 E6 cells; elapsed alone R² 0.52–0.71); TF-trained
probes track acoustics, not the text plan (M1 terminal AUC 0.29–0.52 on
suffix/mismatch; variant-(a) p_hat AUC 0.72 on now-known-content-complete
proxy labels, m_hat null). Ranking criterion: discriminating power per GPU-h
for the *first* test (DESIGN_NOTES.md), re-ranked after the oracle.

| candidate | first test | est. GPU-h | prior against | verdict |
|---|---|---|---|---|
| **A. Residual-content aux head, frozen backbone, free-run captures** | elapsed-matched readout vs clock/VAD baselines on existing captures (§4.1) | 0–1.0 | E6 linear-z negative narrows, does not close, MLP/multi-tap/word-target forms | **PRIMARY** |
| B. EOS-logit calibration refit on free-run trajectories (D1-form) | diagnose→fit→validate on child free-run states, late/cap labels (§4.2) | 0.6–1.0 | grafts inert; bias cure falsified; pooled refit validate-failed once (SEQSTEP4AR) | **FALLBACK** (conditional fire) |
| C. Terminal-content hard negatives in replay | matched 500-step arms (DESIGN_NOTES #3) | 3–5 + builder review | TF suppression already exists (TRUNC_ONLY); free-run form needs rollout machinery absent from `acquire3.py` | DEFERRED (becomes live only if A is positive) |

### 4.1 PRIMARY — residual-content auxiliary-head screen (frozen backbone, free-running states)

- **Hypothesis:** a remaining-content signal exists in the child's free-run
  states beyond elapsed time and acoustic-end cues, readable by a small head
  the EOS head does not currently use (H_readout). If true, training-time
  auxiliary supervision or head-level use has something to work with; if
  false at adequate readout capacity, every head/calibration route is dead
  for this backbone and only trajectory-level retention (§3.1 rule 4) or
  acceptance remains. E6 tested linear reads of z; this screen extends to
  MLP heads, multi-tap features (z, L12, L20, z+L12+L20 — the variant-(a)
  taps), and word-level targets (LEVEL2 L0/L1 forms), on **free-run** states
  with GEN-domain labels.
- **Data:** existing FREECAP/pt captures (D3A3000, 100 items, H taps + Z
  stored, `VARIANT_A_FREERUNNING_NOTE.md`) with labels from the oracle
  alignment spans (`end_frame_by_phone` in `oracle_v1.json`): per-frame
  remaining phones, binarized 0-left vs ≥2-left. Training and test both
  GEN-domain, speaker-disjoint (even/odd speakers, screen_a convention) —
  RT-trained heads are prohibited by the measured RT→GEN collapse
  (AUC 0.357–0.675, three contrasts below chance). AR arm joins only if its
  captures store H taps; verifying that is a CPU prerequisite check, and a
  capture block (anchored ≤0.6 GPU-h, §2.5) is costed if absent. No phone
  interpolation inside words; word targets from words[] spans only.
- **Matched controls / baselines (every table):** (i) clock f(t) =
  elapsed frames (+ prompt length Lsym); (ii) VAD/silence-energy + elapsed
  (acoustic-end cue predictor); (iii) the EOS logit itself as a predictor;
  (iv) shuffled-target negative. Primary evaluation is **elapsed-matched**:
  0-left vs ≥2-left pairs at the same elapsed frame t, where a pure clock
  scores AUC 0.50 by construction.
- **Gates (‡ proposed, pre-register before fitting):** G1 elapsed-matched
  AUC ≥0.80 with utterance-bootstrap lo95 ≥0.75 **and** ≥ best clock/VAD
  baseline +0.15; G2 cross-condition transfer (TF-fit → free-run, or PT-fit →
  AR) AUC ≥0.75; G3 non-regression of the backbone is vacuous (frozen) —
  instead, specificity recorded: deranged-plan cells expected ≈0.50
  (faithful wrong-plan generation, variant-(a) correction), not a failure.
- **Falsifiers:** best head ≤ best baseline +0.03 ⇒ H_readout dead for the
  tested taps/forms (primary killed; do not escalate readout capacity
  post-hoc — a larger head is a new pre-registration). TF-positive /
  free-run-negative ⇒ closed-loop-specific absence (the §66 pattern);
  no serving or controller use. Any positive is a *screen* result:
  promoting it toward a controller or aux training requires the battery v2
  content leg (§4.3 traps) under its own pre-registration.
- **GPU-h:** 0 on existing PT captures (CPU fits); ≤+0.6 if an AR capture
  block is needed; +~0.4 for a transfer-validation generation block if G2
  needs fresh gens (LEVEL2 anchor). Screen total **≤1.0 GPU-h** (±50%).

### 4.2 FALLBACK — EOS-logit calibration on free-running trajectories (D1-form, late/cap-labelled)

- **Hypothesis:** the linear EOS head, refit *only* on the child's own
  head-silenced free-run states labelled from generated-audio content end,
  restores stopping on the defect classes that remain (late silent-tail,
  cap) without touching acoustics (DESIGN_NOTES candidate #1, narrowed by
  the oracle: labels are content-based, never duration bands; premature-side
  items are excluded from the objective because they are content-complete).
- **Design:** dumps (PV + TGT panels, child checkpoint) → conservative
  audio-derived labels (alignment coverage end + STIT bounds) → head-only
  refit (L2 1e-3 to original head, per `eos_repair.py` diagnose→label→fit→
  validate→export) → free-run validation GEN, speaker-disjoint from fit
  states. **Fire condition:** only if §4.1 is positive (readable signal
  exists) or a fresh cap-anatomy read shows late/cap content defects
  dominating a panel where §4.1 was inconclusive. Not fired on duration
  proxies.
- **Matched controls:** original head, same checkpoint/dumps (primary);
  bias-only shift arm (negative control — falsified form, included for
  attribution); TF-state fit arm (separates free-run-state specificity);
  **healthy-checkpoint control** (the pipeline is documented to harm a
  healthy checkpoint, DE +0.04 PER — refit must not degrade it).
- **Gates (‡ proposed):** paired content-leg improvement on held-out
  free-run validation — late-stop silent-tail rate and pooled cap rate down
  with CI excluding 0; PER guard Δ ≤+0.01; content-truncation rate
  (§2.1 estimand) not worse. Offline replay improvement alone never passes.
- **Falsifiers:** TF margins improve, free-run rates unchanged ⇒ dead.
  Healthy control degrades ⇒ dead (regime coverage). Validate-split failure
  (the SEQSTEP4AR pooled-refit precedent: Δgood ≤0 every regime) ⇒ dead.
- **GPU-h:** **0.6–1.0** (dump + validation GEN anchored on the measured
  EOS-dump-class block, 0.6 GPU-h/25 min; label/fit CPU).

### 4.3 Traps both candidates must survive (pre-registered, any promotion)

1. **"Delays EOS but adds babble."** Success is never a duration-ratio or
   frames-to-stop shift. Pass requires content-leg movement: truncation-labelled
   items (§2.1) down **without** extra-tail/babble rate (transcript length vs
   reference + cap-anatomy EXTRA_SPEECH) rising. The oracle pattern (silenced
   continuations to cap, zero recovery) is the standing warning.
2. **"Reduces caps by increasing omissions."** Cap-rate improvement with
   coverage<1.0 rate or transcript deletion rate rising is a reject, even if
   caps8 passes. Both rates are reported in the same receipt, paired.
3. **Clock masquerade.** Any readout that does not beat elapsed+length and
   VAD baselines on elapsed-matched pairs is a timer, not progress evidence
   (E6/M1 lesson; warp cells are clock-collinear by construction).
4. **Single-seed / single-panel rescue.** Both-seeds rule (§3.1 rule 5)
   applies to any training-side follow-up; screen positives on PT alone do
   not generalize to AR (panels have differed before).

### 4.4 Deferred — terminal-content hard negatives in replay

Legitimate mechanism (teach must-not-fire before completion on free-run
states; must-fire after completion+silence), but third in line: the TF form
teaches suppression the head already exhibits under GT (TRUNC_ONLY), and the
free-run form needs rollout/state-labelling machinery that does not exist in
`acquire3.py` today (new code + review, DESIGN_NOTES #3: 3–5 GPU-h matched
arms). It becomes the primary *training* candidate **iff** §4.1 shows a
readable residual signal the head ignores — then hard negatives (zero-splice
text-perturbation negatives + natural-pause controls, splice-artefact killer
controls retained from DESIGN_NOTES #3) are how the head is taught to use it.
Explicitly not revived: global EOS bias/threshold cure (falsified §61),
duration-weighted replay (E4 negative: 0.238 vs 0.280 proxy, within noise —
and the endpoint is now known to be a proxy), DELETE-family manipulations
(non-convergent §71), m_hat/p_hat serving (gates fail §64c), RT-trained
soft-DP verification (chance + transfer collapse), trimming alone as an
EOS fix (target-end-truth adopted for labels; EOS-fix claim unproven, §67
readout INCONCLUSIVE as an EOS screen).

## 5. NOT verified

- **Strict completeness audit not run.** Coverage 1.0 rests on ordered
  visitation; the minimum-duration (anti-1-frame-visit) audit over receipted
  `end_frame_by_phone` spans is still owed before coverage is quoted as
  phonetically realized content (§1.9).
- **Internal-omission rate unmeasured on every panel.** No locked instrument
  exists (STIT `internal_del_llr` near chance; recognizer deletion patterns
  uncalibrated per language). Battery v2 reports it INCONCLUSIVE-capable.
- **AR H-tap free-run capture shape unverified.** Whether EOSORACLE AR
  captures store L12/L20 taps/Z in FREECAP form is a worker-side prerequisite
  check owed before §4.1's AR arm is costed as 0.
- **§66 mechanism closure open.** Pure TIMER rejected; timer-vs-pure-progress
  x acoustic-silence remains viable (§71b corrigendum). Closed-loop vs
  open-loop timer not fully distinguished.
- **Anchor attribution confounded in the AR arm.** Replay presence vs anchor
  terms (velocity/EOS) changed together; §3.1 protects at pool level first
  and leaves term-level attribution open. `--anchor-vel-null-prob > 0`
  (CFG unconditional branch) has never been screened.
- **KA EOS guardrail is proxy-only.** Caps 0–.01 and unchanged duration
  medians (PT .886→.903, DE .841→.830, ES .812→.814, AR .848→.848,
  `KA_DOSE_READOUT_V1.md`) are 100-item diagnostics, not the registered
  §62 H2 form (NOT TESTED). No EOS promotion claim follows from KA.
- **PT content leg rests on an unlocked instrument.** PT completeness battery
  LOCK_FAILED (no feasible τ; PT-native head VAL PER 0.367). Oracle coverage
  uses the pinned recognizer's alignment, not a locked completeness verdict;
  final reduced phones remain the blind spot (hence terminal-content stress
  cells, §2.2).
- **Battery v2 thresholds and costs are proposals.** All ‡ gates need
  ratification (owner GO + independent review); GPU-h estimates are anchored
  ranges at ±50% until the first v2 run records actuals.
- **No worker evidence in this document.** Mac-only design: no generation,
  training, queue, budget-guard or deployment state was read from any worker.
  Budget context cited (PLAN §13.32: 222.552/380 used at that close) is a
  recorded snapshot, not a live guard read.

---

Path: `reviews/20261226_macwindow/EOS_TAXONOMY.md`
1. Duration bands are demoted to screening: PT+AR oracles show premature-proxy items are coverage-complete (0/18, 0/30 gain) with confident stops (+3.83/+3.38 AR medians) — no threshold-delay headroom.
2. Battery v2 keeps PROTOCOL.md v1 (P0/dose/P1, panels, seeds×prompts, caps8) and adds a primary content leg (alignment coverage + suppression oracle), replay-pool census, clock/VAD baselines; retires proxy rates, single-seed cells, dump prevalence.
3. Protection contract: velocity anchoring acts only on sampled replay rows (verified in `acquire3.py`/`objective3.py`), so zero-row languages are unprotected — census fail-closed, λ_vel=1.0 + λ_eos=0.01 on replay rows, both-seeds rule.
4. Next window primary: residual-content aux-head screen on frozen free-run states (elapsed-matched vs clock/VAD, ≤1.0 GPU-h); fallback: D1-form free-run calibration refit for late/cap only (0.6–1.0 GPU-h); hard negatives deferred until the screen is positive.
5. Traps gated in both: delays-EOS-but-babble and caps-down-omissions-up reject; internal omission and strict-coverage audit remain NOT verified.






## 4.3 Coordinator amendment after Neon review (2026-12-26)

Neon verdict on §4: PROCEED WITH CHANGES (Primary A first; Fallback B
dominated as first step). Binding tightenings to §4.1 before any fit:
1. Match/stratify elapsed-matched pairs on (t, Lsym) or expected-
   progress ratio t/E[dur(prompt)], not t alone (Lsym leakage);
   add static text-expected-duration baseline f(t, E[dur(prompt)]).
2. Z-only MLP is an acoustic-only ceiling baseline, NOT H_readout
   confirmation; genuine plan readout = L12/L20 (or EOS tap) lift
   OVER Z-MLP + (t, Lsym). Include the exact EOS-head input tap
   (linear + MLP forms) so a negative formally brackets Fallback B.
3. Active-speech-only contrast (1-2-left vs >=6-left) excluding
   post-speech silence; report VAD baseline separation on 0-left
   vs >=2-left to quantify the residual acoustic sliver.
4. Text-disjointness across speaker splits verified; nested tuning
   inside train speakers; alignment-coverage sensitivity reported.
5. Split G2: G2a PT->AR free-run (generalization, primary) vs
   G2b TF->free-run (mechanistic diagnostic only).
