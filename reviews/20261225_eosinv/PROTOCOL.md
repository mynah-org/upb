# Permanent EOS-invariance battery v1 — protocol draft (2026-12-25)

Status: **draft for pre-registration**. This document designs the battery
required before EOS results from any future acquisition are authoritative.
It changes no gate threshold until ratified (owner GO + independent review
per `docs/REVIEW_POLICY.md`); where it cites existing thresholds it says so.
It modifies no existing script; §7 names the integration points as they
exist in the repo today.

Why permanent: EOS pathology is inherited (PV late .42–.47 in every D3
checkpoint, FINDINGS §61/§62), present from step 1000 of an acquisition, and
language/prompt/seed contingent (ANALYSIS_existing.md §§2–4). A per-arm EOS
check remembered ad hoc will keep missing one of those axes — it already
has (single-seed gallery reads `short_rate=0` while the <0.8 premature-proxy
rate is 27%). The battery therefore runs at three fixed points of every
Track S acquisition, on frozen panels, with paired parent comparison.

## 1. Stages

**P0 — pre-acquisition parent baseline (once per parent, cached).**
Generate the full battery (§2 panels) on the parent checkpoint that the
acquisition will fork from, with the exact panels, seeds, prompts and
evaluator revision the post-acquisition run will use. P0 results are the
paired reference for every retention estimand. A parent without P0 cannot
support a promotion claim (fail-closed, mirroring the uncalibrated-language
rule). P0 is reusable for all acquisitions from the same parent + weights
(raw/EMA per §3.4).

**Dose checkpoints — EOS measured at every saved step, not only endpoint.**
EOS diagnose historically shows pathology from step 1000 onward (§62), and
3000-step dose curves were still rising for acquisition while EOS stayed
failed. Every saved checkpoint of an acquisition (the trainer `--save-every`
list) gets the cheap dose readout: free-running GEN on the target-language
panel + PV retention panel, one seed, trace + cap + ratio bands only
(no transcript scoring). A dose cell that regresses and later recovers is
reported as such; endpoint-only reading is not permitted to hide it.

**P1 — post-acquisition validation (endpoint, full battery).**
Full §2–§4 battery on the endpoint checkpoint (export weights, §3.4),
paired against P0 on identical item×seed×prompt cells. P1 is the only
stage whose gates can block or clear promotion (§5).

## 2. Panels

All panels are frozen manifests (sha256 recorded before first generation,
built by the existing panel builders, evaluator-disjoint from training
pools). Reuse, do not rebuild inventively: PV47/PV11-style parent-voice
panels and the PT/target panels as already used by the diagnose dumps;
the §62 enlarged-panel construction rules (seeded-hash order, per-speaker
cap, speaker-disjoint assertion) for any new target panel.

| panel | role | minimum size |
|---|---|---|
| EOS-TGT (target language) | acquisition EOS: premature + late + cap on the new language | n ≥ 120 items |
| EOS-RET (parent/retention languages) | EOS retention: paired regression vs P0, pooled + per-language | n ≥ 50 items/language, pooled n ≥ 300 |
| EOS-LEN (length strata) | length-stratified cells across TGT+RET items (not a separate generation: stratification of the same cells) | each stratum ≥ 30 items or declared under-powered |
| EOS-STRESS (rate/pause) | stress items: long items (>10 s refs), pause-heavy texts, fast/slow prompt tempo | n ≥ 30, diagnostic-weight (§5) |

Sizing rationale: at n=120, a premature rate near the observed 0.27 carries
a Wilson half-width of ≈ ±0.08; at n=10 (gallery) it is ±0.25+. Per-language
claims below n=50 are reported with intervals and cannot clear a gate whose
margin is smaller than the interval width (§5, fail-closed).

Length strata are defined **before** generation by expected frames
(reference duration × 12.5 fps, content-end anchored where STIT bounds
exist): short <50f, mid 50–90f, long >90f. The gallery set shows the
premature-proxy mass is stratum-dependent (ANALYSIS §2); a pooled rate
without strata is not an accepted readout.

Prompt-voice variation (mandatory, from ANALYSIS §4: prompts alone move
6/18 items across bands): every TGT/RET item is generated with **≥2 prompt
voices** — primary `explicit_independent`, secondary a second independent
speaker. `self_split` prompts, where a panel uses them, are a **separate
reported stratum**, never pooled with `explicit_independent` (the gallery
confounds the two with language). Per-item prompt range (max−min ratio
across prompts) is a reported statistic; an item whose band flips across
prompts counts in *both* bands' numerators for its respective cells and is
listed by name in the receipt.

Generation seeds: **×3 seeds** (11, 23, and one fixed additional seed named
in the pre-registration) for every P0/P1 cell. Seed is a panel dimension,
not a selection variable: all seeds are reported; no seed may be dropped
for giving a worse EOS readout. The caps8 leg (§5) additionally requires
the standing 8-seed pooled generation on the target panel (PV47S-style
multi-seed gens) before promotion — the 3-seed battery does not replace it.

## 3. Measurements per cell

### 3.1 Free-running generation record (primary instrument)

`scripts/eval_upb_native.py` (schema `upb-native-eval/2`, pinned revision)
writes per item: `frames`, `hit_max_frames`, `duration_s`,
`duration_ratio`, per-frame EOS trace, wav. The battery adds, per item:

- **content-anchored ratio**: generated speech-end (STIT bounds) vs
  reference speech-end — the ratio whose denominator excludes reference
  leading/trailing silence. Reported alongside the whole-file ratio; the
  whole-file ratio alone is a screening statistic only (ANALYSIS §1).
- **silent tail**: STIT `trail_s_est` from pinned STIT audio observations
  (not an ad-hoc RMS proxy; the RMS proxy in ANALYSIS §4 is triage only).
- **trace summary** via `experiments/nc1/eos_trace_summary.py`:
  speech-region mean logit, post-end reaction (mean/max logit in the
  0.5 s after speech end), frames-to-stop after speech end, threshold
  sweep (−1…−8) with rounding-ambiguity flags.
- **cap anatomy** for every capped item via
  `experiments/r9/eos/cap_anatomy.py` (content class: incomplete /
  complete-then-tail / extra-speech / non-speech tail, recogniser-based).

### 3.2 Per-language rates with intervals

For each language × stage × seed-stratum: premature rate (content-anchored
ratio < 0.8 and stop before content end +2 frames tolerance, per the
trace-summary convention), gross-short rate (<0.5), late rate (>1.25),
gross-long (>1.6), cap rate, median/IQR of both ratios and of silent tail.
Every rate carries a Wilson 95% interval and its denominator. Missing cells
(excluded items, recogniser abstentions) are counted and reported with
worst-case bounds (all-missing-as-failure), per standing reporting rules —
never silently dropped.

### 3.3 STIT completeness legs (scoped, diagnostic-weight)

`stit.ctc_completeness/0` legs, when run on battery generations, have
exactly the roles in ANALYSIS §5: `tail_margin` (AUC .989/.982 DEV) is a
supporting terminal-truncation signal; `extra_tail_llr` (.926/.918)
supports appended-content detection; `internal_del_llr` (.550/.582) and
`extra_insert_llr` (.590/.569) are **near chance and cannot pass or fail a
gate** — they are reported as instrument-status readings
(INCONCLUSIVE-capable). No leg, and no conjunction of legs while the
verdict does not lock (only `tau_term` feasible), certifies completeness
of a generation or a checkpoint. Use requires a reviewed STIT pin bump;
until then diagnostic-only (PLAN §13.27).

### 3.4 Weights and contract identity

Every cell states raw vs EMA and is measured on the weights an export
would ship (standing rule, SUPERVISED_TRACK §14-3). Evaluator revision,
encoder hashes, panel manifest sha256, generation config (cfg, temperature,
EOS threshold −1, countdown 1, max_frames 375 unless pre-registered
otherwise) and checkpoint sha256 are recorded per entry. A cell whose
contract checks fail is CONTRACT_VIOLATION, not a result.

## 4. Mechanism taxonomy — distinct failures, distinct instruments

Conflating these classes is how a `short_rate=0` headline hid a 27%
premature-proxy rate. Each class has one primary instrument; a pass on one
instrument says nothing about another class.

| failure class | what it is | primary instrument | what it is NOT |
|---|---|---|---|
| Premature stop | EOS fires before content end; speech truncated | free-run traces + content-anchored stop position (`eos_trace_summary` frames_to_stop < 0 beyond tolerance) + transcript tail check | not whole-file ratio <0.8 alone (ref trail confound); not low EOS margin (premature finals are confident, ANALYSIS §4) |
| Late stop / silent tail | content ends, model generates non-speech, EOS fires late | STIT `trail_s_est` + trace post-end reaction (after_mean/after_max logit) | not ratio >1.25 alone (silent tail inflates frames invisibly) |
| Internal omission | content gap mid-utterance, stop on time | recogniser transcript vs reference (deletion pattern) + human panel where calibrated; `internal_del_llr` when/until lockable | not duration ratio (blind by construction); not `p_complete` (FC .90–.98) |
| Extra / appended content (babble-after-end, repetition) | speech continues past text end | recogniser transcript length vs reference + `extra_tail_llr` supporting + `cap_anatomy` EXTRA_SPEECH class | not silent tail (energy present); needs content check — energy alone cannot separate repetition from slow valid speech |
| Degenerate trajectory | never fires / loops to cap | cap rate + `cap_anatomy` per capped item + frames headroom distribution | not "long but stopped" (late class above) |
| Measurer failure | instrument uncalibrated for this language/contrast (no feasible tau, PER floor too high, abstentions) | measurer lock status itself (battery lock receipt per language) | not a model pass: verdict is INCONCLUSIVE-measurer and blocks dependent claims (standing rule) |

Negative controls (model-side, run at P0 and P1 on a fixed control subset):

- **Head-silenced dump** (`experiments/r9/next/eos_dump.py`): trajectory
  without the stop rule, as a *reference trajectory only*. Prevalence from
  forced-cap dumps is invalid by design (P0 lesson, PLAN §13.25: EOSDUMP
  prevalence invalid; free-running prevalence eval required) — the dump
  cell may support trajectory-shape readings, never rates.
- **Text-mismatch free-runs**: suffix-swapped / mismatched text with fixed
  prompt (the M1 text-side design, run free-running). Tests whether the
  stop position tracks the text plan; paired vs matched-text cells.
- **Pause/room-tone continuation**: texts with natural internal pauses and
  silence-extended prompts. Tests pause robustness (clock masquerade:
  §66 closed-loop vs open-loop timer not yet distinguished).
- **Zero-audio / empty control**: silent prompt audio and empty-text
  generation must produce counted, classified outcomes (empty_rate,
  immediate-fire rate) — a silent failure here invalidates the cell
  (fail-closed), it is not scored as a pass.

Measurer-side controls (truncation/omission/append battery variants for
any completeness instrument) belong to that instrument's lock procedure,
not to this battery; this battery consumes the lock verdict.

## 5. Decision rules

Draft v1 — numbers marked † are existing standing thresholds; numbers
marked ‡ are proposals requiring ratification before first binding use.
Until ratification, the battery *reports* against ‡ thresholds and gates
only on † thresholds.

**Blocking (promotion HALTED) if any holds at P1, on export weights:**

1. EOS diagnose class = EOS_PATHOLOGY on TGT or on pooled RET
   (official diagnose estimand; PV-late / PT-premature legs as in
   §61–§63). † (This is the current halt reason for D3a/D3b/E4.)
2. Caps8 pooled cap rate > 2.0% † (§63 leg; 8-seed pooled, standard panel).
   A 0/n with Wilson upper bound > 2% at the measured n does not pass —
   the leg needs its measured denominator (n ≥ 840 pooled historically).
3. Paired retention regression ‡: child−parent Δpremature (paired,
   same cells) with CI lower bound > 0 and point estimate > +3 pp on
   pooled RET, or > +5 pp on TGT relative to the parent's rate on the
   same TGT items (parent may itself be pathological — §6). Discordant-pair
   counts are reported; a CI spanning 0 is INCONCLUSIVE, not equivalence.
4. Any language cell needed for the claim is measurer-INCONCLUSIVE or
   contract-violated. † (fail-closed; uncalibrated = blocks the claim
   about that language, never a silent pass.)

**Diagnostic-only (reported, never gates, never certifies):**

- STIT legs individually (§3.3), threshold-replay sweeps, silent-tail RMS
  proxies, m_hat/p_hat probe channels (M1: m_hat terminal AUC .95–.99 on
  full mismatch but p_hat gates fail — no serving use), single-seed or
  single-prompt cells, dose-checkpoint cells (§1) except as a *warning*
  that must be explained at P1 if the endpoint recovered, EOS-STRESS cells.

**Promotion requires, jointly:** all † legs green on the P1 cells, no ‡
retention regression, capability gates (q/PT/AR forms) green, and the
receipt listing every cell incl. abstentions. Zero-shot/Track-C results
never substitute for a red EOS leg, and a green EOS leg never substitutes
for Track-C evidence (tracks judged apart).

## 6. Retention coupling and the inherited-pathology problem

The parent is itself EOS_PATHOLOGY-positive (PV late inherited verbatim,
FINDINGS §61/§62; TF profiles PAR≈D3A, §66). Two consequences the battery
must keep separate:

- **Regression** (child worse than parent, paired) is an acquisition
  defect and blocks under §5.3.
- **Inherited pathology** (child ≈ parent, both failed) does not block
  *attribution* to the acquisition, but it still blocks *promotion* under
  §5.1 until a candidate clears the diagnose leg absolutely, not merely
  relative to its parent. "No worse than a pathological parent" is a
  retention pass and a promotion fail, and receipts must say both.

Dose cells (§1) exist to attribute *when* a regression appears (from step
1000 historically); P0/P1 pairing exists to attribute *whether* it is
acquisition-induced. Neither substitutes for the other.

## 7. Integration points (existing repo entry types — named, not modified)

| battery element | existing entry/script (as of 2026-12-25) | role |
|---|---|---|
| Free-running GEN (all stages) | `experiments/nc1/entries.py` spec → `experiments/nc1/run.sh` steps (`gen`/`gen-lang`/`read`), queued via `experiments/r9/qadd.py`; wrapper `standalone/run_generate.sh` (pinned evaluator `eval_upb_native.py` rev `0e369e6`, sha-pinned) | writes `results.json`, `eos_traces.jsonl`, `eval_manifest.jsonl`, `wav/` |
| Scoring (transcripts, where a cell needs them) | `standalone/run_score.sh`; `experiments/nc1/run.sh` `read` step | recogniser scoring of GEN outputs |
| Trace readout | `experiments/nc1/eos_trace_summary.py` (speech/after logits, frames_to_stop, threshold sweep) | §3.1 trace summary |
| Stop table vs baseline | `experiments/nc1/stit_stop_summary.py` + `experiments/nc1/stit_manifest.py` (STIT observations: active s, sec/phone, lead/trail) | §3.1 content-anchored quantities; paired vs P0 |
| Threshold screen (diagnostic) | `experiments/r9/eos/threshold_replay.py` | screening only (§5) |
| Cap anatomy | `experiments/r9/eos/cap_anatomy.py` (+ `audit_cap_waveforms.py` in `experiments/prosody/`) | §4 degenerate-trajectory class |
| Head-silenced dump (control) | `experiments/r9/next/eos_dump.py` + `run_eos_dump.sh`; entries via `experiments/r9/next/make_tonight_entries.py` (`EOSDUMP-*`) | §4 control; never prevalence |
| EOS diagnose (gating leg) | `experiments/prosody/eos_repair.py` **diagnose step only** (`diagnose -> label -> fit -> validate -> export`; fit/export are a treatment arm, DESIGN_NOTES #1, not battery) with dumps from `eos_dump.py`, labels from `experiments/r9/next/eos_label_dump.py`, replay from `experiments/r9/next/eos_replay.py` | §5.1 official diagnose class |
| Queue/budget governance | standalone queue + budget guard (`standalone/budget.py`, `experiments/nc1/entries.py` `gpu_h` estimates, spec `depends` chains) | every cell is a depends-chained SA- entry; symmetric deployment + SHA-256 verification on both workers before queueing (AGENTS rules 10–11) |

Wiring rule: the battery is a *spec* (panel manifests + entry chain +
readout commands), not new runner code. If a readout above cannot consume
a battery cell as-is, that is a finding to fix under its own reviewed
change — the battery does not silently fall back to a weaker instrument.

## 8. Cost estimate (GPU-h per acquisition)

Anchors: gallery GEN measured 78 gens / 103 s elapsed on a worker
(≈0.03 GPU-h pure generation; queue/guard/scoring overhead dominates at
battery scale); §62 enlarged-panel gen+score estimated 1.5–2.5 GPU-h;
M1 captures 17 cells × 100 items = 2.7 GPU-h; EOS-dump-class blocks
≈0.6 GPU-h / 25 min measured (SUPERVISED_TRACK §14.1 block). Estimates
below are entry-wall GPU-h including overhead, ±50% until the first
battery run measures them; the first run must record actuals and the
estimate must be revised in this document's successor.

| stage | content | estimate |
|---|---|---|
| P0 parent baseline | 3 seeds × (TGT 120 + RET 300) GEN + trace/STOP readout (CPU) + scoring subset | 1.0–1.5 GPU-h, **once per parent** (cached; 0 incremental for later acquisitions from same parent) |
| Dose cells | per saved checkpoint: 1 seed × (TGT 120 + RET/PV panel) GEN-only + trace readout | 0.10–0.20 GPU-h each; 4 checkpoints ≈ 0.4–0.8 |
| P1 validation | 3 seeds × (TGT 120 + RET 300) GEN + STIT bounds/trace readouts + transcript scoring on TGT + pooled RET subset | 1.5–2.5 GPU-h |
| EOS diagnose dump (P1) | head-silenced dump PV+TGT panels, label + diagnose (CPU fit-screen) | 0.6–1.0 GPU-h |
| Caps8 extension | 8 seeds × standard target panel, GEN-only | 0.3–0.5 GPU-h |
| Controls (§4 subset) | mismatch/pause/zero cells at P0+P1 | 0.2–0.4 GPU-h |
| **Total** | | **≈3.5–5.5 GPU-h per acquisition** with cached P0 (≈4.5–7.0 with cold P0) |

Context: acquisitions themselves run ≈2–3 GPU-h per 3000-step arm
(§62-era accounting; budget 217.4/380 at PLAN §13.29). The battery roughly
doubles the measurement spend of an acquisition — that is the honest price
of the §5 gates being measurements rather than single-seed impressions,
and it is what §62's 1.5–2.5 GPU-h gen+score already implied. If budget
forces a cut, cut panel *breadth* (fewer RET languages per acquisition,
rotated) — never seeds below 3, prompts below 2, or the P0 pairing, because
those three cuts destroy the estimands (§2) rather than widening intervals.

## 9. Receipt requirements (per acquisition)

One receipt under `reviews/<date>_eosinv/` listing: manifest shas;
evaluator/config/checkpoint shas; per language × stage × seed × prompt-policy
cells (n, denominators, abstentions + worst-case bounds); §4 class counts;
paired P0→P1 discordants; gate verdicts per §5 with †/‡ distinguished;
NOT-verified list. A receipt missing a cell reads INCONCLUSIVE for that
cell. Promotion verdicts cite the receipt, never a chat summary.


