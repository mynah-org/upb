# EOS behaviour measurable from existing gallery artifacts — analysis (2026-12-25, Mac-local)

Scope: CPU-only re-analysis of artifacts already on this Mac. No SSH, no GPU,
no generation, no listening rating was performed. Every number below is
computed from the two named artifacts plus the wav files in the same folder;
the computation is described so it can be re-run. Nothing here is a content
verdict: there are no human labels and no recognition transcripts in these
artifacts.

## 1. Artifacts and generation contract

Source: `~/Downloads/upb_gallery_handoff/gen/` — `results.json` (78 records),
`eos_traces.jsonl` (78 traces), `eval_manifest.jsonl` (78 rows),
`texts.jsonl` (78 rows), `wav/` (78 wavs, 24 kHz mono).

These are the D3b@3000-R1 gallery renders (PLAN §13.29): checkpoint
`SEQSTEP5D3BAR-S23R1/checkpoint_003000.pt` (hybrid_v3, EMA weights, parent
`SEQSTEP3TRIM25P-S23` @500), i.e. the D3b 3000-step natural-dose arm, seed-23
training line. Generation contract recorded in `results.json`:

- condition `upb_true_cfg2`, cfg 2.0, temperature 0.3, n_steps 1
- EOS threshold −1.0, EOS countdown 1, `max_frames` 375
- voice prompt 5.0 s, generation seed **11 only** (all 78 records)
- elapsed 103.2 s for 78 generations; codec frame = 0.08 s (12.5 fps;
  verified: `duration_s / frames = 0.08` on every record, wav durations
  match `duration_s` exactly)
- panel: 9 languages (ar/cs/de/en/es/fr/hi/it/pt), n=7–10 per language;
  18 base items × 3 prompt voices (54 records, `_altA/_altB` variants with
  different prompt speakers, same seed) + 24 single-prompt records
- prompt policy is confounded with language: `self_split` for en/cs/hi
  (n=24), `explicit_independent` for ar/de/es/fr/it/pt (n=54). Language
  comparisons below are therefore also prompt-policy comparisons.
- no unknown-atomic or zero-feature segments in any record
  (`unknown_atomic_segments = zero_feature_segments = 0` ×78), so frontend
  failure is not a visible confound in this set.

Summary block in `results.json` (produced by `scripts/eval_upb_native.py`):
cap_rate 0.0, empty_rate 0.0, short_rate 0.0, long_rate 0.0256,
median_frames 95, median duration_ratio 0.901. Note the evaluator's own
band definitions: `short_rate` = ratio < 0.5, `long_rate` = ratio > 1.6.
Those are gross bands; the EOS-relevant bands used in UPB readouts are
tighter (see §2).

Known limitation of the denominator: `duration_ratio` = generated duration /
**whole reference file duration** (`eval_manifest.jsonl:duration`), which
includes the reference recording's leading/trailing silence. It is not a
content-end-anchored ratio. A render that speaks exactly the content and
carries no trail will read < 1 whenever the reference has a trail, and a
render can read "in band" while its speech ends well before its stop frame
(silent tail, §4). Ratios below are therefore *proxies* for premature/late
stopping, not measurements of content truncation or completion.
`experiments/r9/eos/threshold_replay.py` carries the same warning for the
served rule.

## 2. Ratio bands and per-language statistics

Bands (ratio = `duration_ratio`): gross short < 0.5 (evaluator `short_rate`);
premature-proxy < 0.8 (the `short_rate_lt_0.8` band of
`experiments/r9/v2/secondary_outcomes.py`); in-band 0.8–1.25; late-proxy
> 1.25 (its `long_rate_gt_1.25`); gross long > 1.6 (evaluator `long_rate`).
Expected frames = `frames / duration_ratio` (= reference frames).
Wilson 95% intervals are given because per-language n is 7–10: point rates
at this n are close to uninformative individually.

| lang | n | median ratio [IQR] | <0.5 | <0.8 premature-proxy | in-band | >1.25 late-proxy | >1.6 | cap |
|---|---|---|---|---|---|---|---|---|
| ar | 10 | 0.695 [0.657–0.725] | 0 | 9/10 = .90 [.60–.98] | 1 | 0 | 0 | 0 |
| cs | 7 | 0.909 [0.839–1.038] | 0 | 1/7 = .14 [.03–.51] | 6 | 0 | 0 | 0 |
| de | 10 | 0.877 [0.717–0.925] | 0 | 3/10 = .30 [.11–.60] | 7 | 0 | 0 | 0 |
| en | 10 | 1.059 [0.922–1.329] | 0 | 1/10 = .10 [.02–.40] | 5 | 4/10 = .40 [.17–.69] | 1 | 0 |
| es | 10 | 0.900 [0.836–0.932] | 0 | 1/10 = .10 [.02–.40] | 9 | 0 | 0 | 0 |
| fr | 7 | 0.956 [0.829–1.227] | 0 | 1/7 = .14 [.03–.51] | 5 | 1/7 = .14 [.03–.51] | 1 | 0 |
| hi | 7 | 0.786 [0.764–1.028] | 0 | 4/7 = .57 [.25–.84] | 3 | 0 | 0 | 0 |
| it | 10 | 0.869 [0.834–0.974] | 0 | 1/10 = .10 [.02–.40] | 9 | 0 | 0 | 0 |
| pt | 7 | 0.932 [0.900–1.020] | 0 | 0/7 = .00 [.00–.35] | 7 | 0 | 0 | 0 |
| ALL | 78 | 0.901 [0.773–0.973] | 0 | 21/78 = .27 [.18–.38] | 52 | 5/78 = .06 [.03–.14] | 2 | 0 |

Headline readings (all within the proxy caveat above):

- Premature-proxy is the dominant defect class in this set: 21/78 (26.9%,
  Wilson CI [.18, .38]) render below 0.8× the reference file duration, and
  **none** below 0.5×. The evaluator's `short_rate = 0` is a gross-band
  statement and must not be read as "no premature stopping".
- The premature-proxy mass is language-concentrated: ar 9/10 (median ratio
  0.695, IQR entirely below 0.73 — a systematic shift, not scattered tail
  items), hi 4/7, de 3/10; es/it/en/cs/fr contribute 1 each, pt 0/7.
  Because prompt policy is confounded with language (§1), this table alone
  cannot separate "Arabic/Hindi stopping" from prompt-policy or reference-
  trail effects. ar's median frames/segment (1.23) vs expected frames/
  segment (1.60) is the largest speaking-rate shortfall of any language in
  the set; en/fr/hi sit at or above their expected frames/segment.
- Late-proxy is rarer and language-opposite: 5/78 > 1.25, of which 4 are en
  and 1 is the single fr gross-long item (§3). en's median ratio 1.059 with
  upper quartile 1.329 is a mild systematic over-length, again prompt-policy
  confounded (`self_split`).
- Cap hits: 0/78 at `max_frames=375`. This does **not** satisfy the standing
  caps8 leg (pooled 8-seed cap rate ≤ 2.0%, §63): the Wilson upper bound
  for 0/78 is 4.7%, the sample is single-seed, and the single longest
  render consumed 348/375 frames (§3). "No cap hit in the gallery" and
  "caps8 leg passed" are different claims; only the first is supported.
- Length stratification (expected frames): premature-proxy concentrates in
  mid-length references (expected 50–90 frames: 7/11 below 0.8) rather than
  the longest stratum (expected >90 frames, dominated by the ~125-frame
  10 s MLS-style references: 7/45). A linear fit of stop frames on expected
  frames gives `frames ≈ −0.2 + 0.924·expected` (R²=0.55): this gallery set
  does **not** reproduce the strong duration compression of the E6 diagnose
  (`stop ~ 0.2·Tend + 0.5·Lsym`, FINDINGS E6), which was measured on PV/PT
  diagnose panels with content-end anchoring — a different estimand on
  different items. The two must not be averaged together.

## 3. Failure classes distinguishable in these artifacts

Four classes can be separated *observationally* here (duration ratio +
cap flag + wav energy tail). Whether each observable corresponds to the
named content failure is a separate question (§5).

| class (observable) | operationalisation here | count in this set |
|---|---|---|
| Premature stop (proxy) | ratio < 0.8, not capped | 21/78 (26.9% [.18–.38]); 0 gross (<0.5) |
| Late / long render | ratio > 1.25; gross > 1.6 | 5/78 (6.4%); 2/78 gross |
| Cap hit (degenerate trajectory endpoint) | `hit_max_frames` | 0/78; max frames 348/375 |
| Silent-tail-dominated stop | trailing near-silence ≥0.4 s of wav (§4) | 30/78 overall; 4 of 5 late-proxy items |

The late-proxy items split decisively by the silent-tail proxy:

- 4 items (en ×4: ratios 1.268–1.707) are **silent-tail-dominated**: their
  trailing near-silence is 1.76–3.12 s (median 2.72 s across the late band),
  i.e. most of their excess duration is non-speech the EOS head generated
  before firing. Their speech content may end anywhere inside the file;
  from these artifacts the *content* duration ratio is unknown — it could
  be in-band with a late stop, or premature content plus a long tail.
- 1 item (fr `fr__4336_3731_000004`, ratio 2.776, 348 frames, 27.8 s) is an
  **active long render**: silent tail 0.00 s, last-0.5 s RMS 0.023 (speech-
  level). The model kept producing acoustic energy to near the cap. Is that
  repetition, invented continuation, babble, or very slow speech? These
  artifacts cannot say — that needs a transcript or a listener. It is also
  the same base item whose alternate prompts render at ratios 0.901 and
  0.622 (§4), so the class is prompt-contingent, not item-fixed.

Premature-proxy items show the opposite trace signature (§4): their final
EOS crossings are the *strongest* in the set, so "weak/marginal threshold
graze" is not their observable phenotype here.

## 4. EOS traces, silent tails, and prompt sensitivity

### EOS trace dynamics (`eos_traces.jsonl`)

Trace length = frames + 1 on all 78 records; the final entry is the first
logit > −1 (countdown 1), the second-to-last is always ≤ −1. No trace
crosses −1 before its final entry — by construction of the stopping rule,
so this is a consistency check (passed 78/78), not evidence about early
firing propensity. The informative quantities are the margins:

- final (crossing) logit: median +1.97, IQR [+0.62, +3.70], min −0.97
- second-to-last logit: median −5.15, IQR [−6.67, −3.48]
- final jump: median +7.60 logits (IQR [+5.43, +9.63]) — spike-like firing
- max pre-final logit: median −4.70; the highest anywhere is −1.13 (the
  348-frame fr item) — i.e. mid-utterance excursions come within ~0.1 logit
  of the threshold on at least one item, and within 1 logit on several
- by ratio band: premature-proxy finals are *stronger* (median +3.16, jump
  median +8.03) than in-band (+1.93) and late-proxy (+0.80). Weak crossings
  concentrate in the late band: 13/78 traces end at ≤ 0.0 logit and would
  not have crossed a threshold of 0 within the logged frames (the weakest,
  en `…50557` at −0.97, barely crosses −1).

Offline threshold replay on the logged traces (CPU, same method as
`experiments/r9/eos/threshold_replay.py` / the sweep in
`experiments/nc1/eos_trace_summary.py`): lowering the threshold to −2
would stop 10/78 items earlier (median shift 0 frames; distribution is
bimodal — most items are unaffected, a minority move); −3 moves 19/78.
Raising it is not replayable beyond the logged stop. These are screening
numbers only: after a different stop the free-running trajectory would
differ, so replay cannot select a serving threshold (the replay tool's own
standing warning).

### Silent-tail proxy (computed from the wav files)

Method: 80 ms frame grid (one codec frame) on each 24 kHz mono wav; frame
RMS < 0.005 FS (≈−46 dBFS) counts as near-silent; silent tail = trailing
run of such frames. This is a crude local proxy, **not** STIT's calibrated
`trail_s_est`/speech-bounds instrument; treat it as a triage signal.

- median silent tail 0.24 s; ≥0.4 s on 30/78, ≥0.8 s on 20/78, max 3.12 s
- late band (>1.25): median 2.72 s (4/5 silent-dominated, §3)
- in-band items are not clean either: 20/52 carry ≥0.4 s of trailing
  near-silence, so a substantial silent tail is *compatible with* an
  in-band duration ratio — ratio-in-band does not certify a clean stop
- premature-proxy items: only 6/21 carry ≥0.4 s silent tail. For the other
  15, the render ends acoustically active and short relative to the
  reference file — consistent with (not proof of) truncated content or
  fast/shortened speech

### Prompt-voice sensitivity (seed fixed)

18 base items were rendered with 3 different prompt voices each (same text,
same seed 11, same reference duration). Within-item ratio range across
prompts: median 0.199, mean 0.338, max 2.154 (`fr__4336_3731_000004`:
0.622 / 0.901 / 2.776). **6 of 18 items cross a ratio band boundary**
(<0.8 / in-band / >1.25) purely by changing the prompt voice. EOS outcome
in this set is therefore not prompt-invariant, and any single-prompt
per-language rate (including the table in §2) carries prompt-sampling
variance on top of binomial variance. Generation-seed sensitivity cannot
be assessed at all here: every record uses seed 11.

## 5. STIT completeness legs (DEV screen) — diagnostic components only

Source: `reviews/20261224_night/dev_screen_out.json` + M1 receipt §DEV
(ES cache, 239 items; DEV-A calibration n=118, DEV-B held-out n=121;
recogniser PER floor on ES real pool 0.122). These legs were measured on
*real-audio battery variants*, not on this gallery's generations; they are
recorded here because the battery protocol (§PROTOCOL) assigns them scoped
diagnostic roles. **No leg below certifies completeness of any generation.**

| leg | AUC DEV-A | AUC DEV-B | scoped role | explicit non-role |
|---|---|---|---|---|
| `tail_margin` | 0.989 | 0.982 | terminal/truncation signal on real audio; only leg with a feasible threshold (`tau_term` = 1.695 nats, DEV-A) | not a completeness certificate; threshold feasibility on DEV-A only, DEV-B tiers untuned |
| `extra_tail_llr` | 0.926 | 0.918 | appended-extra-content (late/long) signal | does not lock conjunctively (`tau_tail` infeasible) |
| `internal_del_llr` | 0.550 | 0.582 | internal-omission probe — currently **near chance**, incl. word-span re-screen | at 2–3-phone spans it is at/below the recogniser floor; a pass here would be uninformative, so the battery must report it as INCONCLUSIVE-capable, never as a gate that can pass |
| `extra_insert_llr` | 0.590 | 0.569 | insertion probe — near chance | as above |
| `p_complete` vs TRUNC (comparator) | 0.999 | 0.982 | shows the old scalar sees terminal truncation | blind to internal omissions (FC 0.90–0.98) and appended content (0.91–0.96) by construction (ES v4, PLAN §13.26); not usable as the omission instrument |

Conjunctive verdict status: **does not lock** — `tau_omit`, `tau_tail`,
`tau_insert` are all infeasible (no threshold meets recall ≥0.90 with the
tier gates); only `tau_term` is feasible. Any battery use of
`stit.ctc_completeness/0` before a reviewed pin bump is diagnostic-only
(the module lives on STIT branch `exp/ctc-completeness` @18cb172; the UPB
pin remains `8b9631f3…`, PLAN §13.27).

## 6. What cannot be determined from these artifacts

Stated exactly, because each item below is a place where this analysis
could be over-read:

1. **Whether any premature-proxy render actually truncated content.**
   Ratio < 0.8 against a whole-file reference duration is compatible with
   (a) genuinely truncated speech, (b) complete but faster/shorter speech,
   (c) a reference with a long trailing silence that the model correctly
   did not reproduce. Separating these needs content-end anchoring
   (STIT speech bounds on the reference) *and* a content check on the
   render (recogniser transcript or human judgement). Neither is in these
   artifacts.
2. **Whether any in-band render is complete.** In-band duration is
   compatible with internal omission + silent tail, substitution of
   content at equal duration, and fast-complete speech. The duration
   proxy is blind to all three.
3. **What the active long render (fr, 348 frames) contains** — repetition,
   invented continuation, babble, or slow valid speech. No transcript,
   no label.
4. **Whether silent tails are EOS-late firing, codec trailing behaviour,
   or prompt-echo** — the wav energy tail localises *where* the excess
   time is, not *why* the head did not fire during it. (Teacher-forced
   evidence (§66/TF v3) says the head does respond to acoustic completion
   under GT latents; whether that transfers to the free-running states is
   precisely what these free-run artifacts cannot isolate.)
5. **Generation-seed sensitivity** (single seed), **parent-relative
   regression** (no parent generations in this folder), and **dose
   dependence** (single checkpoint). The standing diagnose record
   (PV late .42–.47 inherited; PT premature .24–.32 from step 1000;
   FINDINGS §61/§62) is the source for those questions, not this set.
6. **Caps8 compliance** — see §2: 0/78 single-seed cannot pass a ≤2.0%
   pooled leg whose Wilson upper bound here is 4.7%.
7. **Mechanism** (progress representation vs calibration vs duration
   prior). Traces show spike-like confident firing at whatever frame the
   model stops; they do not show what the hidden state encoded. That is
   the M1/TF evidence line (PLAN §13.28–13.29), summarised in DESIGN_NOTES.

## 7. Bottom line for the battery design

The gallery artifacts already falsify three comfortable readings:
(i) `short_rate=0`/no-cap ⇒ healthy stopping (premature-proxy is 27% at
the tighter band, silent tails are common inside the in-band set);
(ii) EOS outcome is a per-language constant (prompt voice alone moves
6/18 paired items across bands); (iii) late stopping is one phenomenon
(4/5 late items are silent-tail stops, 1/5 is an active near-cap render —
different failure classes needing different instruments). PROTOCOL.md
turns each of these into a measured cell with a pre-registered rule.

