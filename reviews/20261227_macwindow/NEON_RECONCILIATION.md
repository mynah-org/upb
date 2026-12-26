# Neon reconciliation — 2026-12-27 Mac window

Bundle: `NEON_PROMPT.md` (121,269 bytes, 5 files; marker confirmed by Neon).
Answer: `NEON_ANSWER_raw.txt` (31,654 bytes). Neon read the actual
`replay_allocator.py` and `residual_head_screen.py` sources plus excerpts.
CURRICULUM_DESIGN §§1.1–1.6 and the budget-guard source were NOT in the
bundle (Neon flagged this); coordinator verified the amendment below
against the full §1.1 text directly.

Verdicts from Neon: Q1 REVISE BEFORE ADOPTING · Q2 DO NOT PROMOTE /
PROVISIONAL ONLY · Q3 BLOCK RUNS UNTIL FIXED · Q4 APPROVE DESIGN WITH
MINOR ADDITIONS (code unverified). Classification per finding:
**CONFIRMED+FIXED** (code/doc changed and retested this window) ·
**CONFIRMED+LIMITATION** (real, accepted, LAN precondition recorded) ·
**CONFIRMED+DOWNGRADED** (claim weakened) · **REJECTED** (with evidence).

## Q1 Curriculum

| Finding | Class | Disposition |
|---|---|---|
| T1/T3/T6 dropped from Pareto silently; §3 total order over blocked rows | CONFIRMED+FIXED | §7 amendment items 1–2: roles explicit (T1 identity, T6 gate, T3→minima); two queues (GPU Pareto SELECTABLE-only; CPU-unblock ranked separately) |
| Tie-break (iii) vacuous on SELECTABLE | CONFIRMED+FIXED | Removed (§7.2) |
| Falsifier #1 inverted (novelty costing more steps is expected); "novelty×transfer" scalar | CONFIRMED+FIXED | Corrected to T5/T4 calibration test; scalar phrase withdrawn (§7.3) |
| Falsifier #2 unworkable for G-measurer | CONFIRMED+FIXED | Scoped to G-floor/G-data; calibration-probe exception added (§7.4) |
| Missing G-parent, G-replay feedback | CONFIRMED+FIXED | Added as gates (§7.5) |
| STOP-harm only @500; STOP-flat no CI floor; FA plateau missed | CONFIRMED+FIXED | All-dose harm; CI floor ΔAUC<0.10 upper bound; plateau case (§7.6) |
| Retirement confounded by donor similarity | CONFIRMED+FIXED | Adjacent-challenge requirement / auto-unretire (§7.7) |
| Cell vs axis saturation | CONFIRMED+FIXED | Per-cell closure; axis needs H3 (§7.8) |

## Q2 Allocator + simulations

| Finding | Class | Disposition |
|---|---|---|
| Slope 0.380 largely constructed (29-trait saturation, 50% independent holders, 81/100 languages omitted, ~78× repetition, Σm_c<D by construction) | CONFIRMED+DOWNGRADED | Scalability is a hypothesis, not a result. Sims doc amended; LAN falsification battery specified below. |
| Dilution stall → premature INFEASIBLE; (1−1/e) inapplicable | CONFIRMED+FIXED (heuristic) | Forced-step repair at fixed n with trace flag `forced_dilution_step`; feasibility still judged exactly. Submodular bound claim withdrawn; LP relaxation recorded as the principled alternative for LAN if stalls bite on real manifests. |
| context_class single-field / "unknown" counts as class | CONFIRMED+FIXED | `context_classes()` over all PHONE_FIELDS × all occurrences; "unknown" never emitted nor counted (tests added) |
| Language-less/speaker-less rows dodge minima | CONFIRMED+FIXED | Excluded when speaker_min>0, counted in report |
| Duplicate rows across manifests inflate holders | CONFIRMED+FIXED | Dedup by filename/audio key; conflicting metadata fails closed (exit 2) |
| Stratified config warn-only but feasible:true | CONFIRMED+FIXED | Refused in main (exit 2) until stratified math exists |
| EOS/duration constraints promised (§2.2.5), not implemented | CONFIRMED+LIMITATION | Report now carries `constraints_not_enforced: [duration_quantiles, eos_bearing_rows]` + warning. LAN must implement before authoritative allocation (§7.9). |

Post-fix sims rerun (same script): pools 28/51/54/52/56, slope 0.224,
`RESULTS_SHA256 4907852d…` (supersedes 924a388c…; see sims doc amendment).
Tests: 22 passed (`tests/test_replay_allocator.py`, 5 new).

LAN falsification battery for scalability (from Neon Q2.3, adopted):
1. Real-manifest feasibility/pathology audit (0 GPU-h): infeasible at
   D=6000, repetition >30×/row, omitted retained languages, cropped
   critical phones, or >2× row-uniform vs frame-share divergence falsify
   transferability of the sims.
2. Cross-lingual trait-protection test: trait X in L1+L2, replay minima
   met via L1 rows only vs matched L1+L2 control — L2 degradation falsifies
   language-agnostic pooling (replay then scales Ω(L)).
3. Repetition-vs-diversity at matched D and E[draws_c]: ~50–80-row pool vs
   ~500–1000-row pool on held-out speakers/texts.

## Q3 Residual-content screen

| Finding | Class | Disposition |
|---|---|---|
| G2b train–test leakage (fits all TF items incl. test utterances) | CONFIRMED+FIXED | `exclude_overlapping()` on filename/text/speaker_fields; synthetic panels now identity-disjoint (prefixes); counts recorded in gate output |
| G2a no disjointness check vs AR | CONFIRMED+FIXED | Same exclusion PT→AR |
| Single-frame Z vs multi-frame L12/L20 (silence-duration shortcut) | CONFIRMED+FIXED | Causal windowed-Z tap `Zw` ([Z, mean5, std5, mean9]) as baseline ceiling; planted synthetic best baseline is now Zw\|ridge |
| Static text-duration / prompt-rate shortcut within (t, Lsym_bin) | CONFIRMED+LIMITATION | MLP clock/VAD baselines added; active co-gate added. `dur_prior`+prompt-rate baseline and finer-than-bin matching NOT implemented — LAN precondition before any G1 PASS claim |
| active contrast diagnostic-only | CONFIRMED+FIXED | Co-gate in G1 (same arm: AUC≥0.80 and margin≥0.15 on active contrast) |
| coverage<1 items labeled rem==0 ("complete") | CONFIRMED+FIXED | Primary contrasts restricted to coverage≥0.999 items in `evaluate_panel`; all-truncated side fails closed. Truncation-silence counterfactual diagnostic NOT implemented (LAN TODO) |
| NumpyMLP logit-bias + MSE mismatch | CONFIRMED+FIXED | b2 init = target mean p |
| t_arr/eos positional vs actual common steps | CONFIRMED+FIXED | `t = common` capture steps |
| Test-set winner's curse (8 arms, no nested selection) | CONFIRMED+LIMITATION | Not fixed this window; lo95≥0.75 + margin≥0.15 partially protect. Nested-CV arm selection is a LAN precondition for authoritative G1 claims |
| Bootstrap over utterances not components; n=200 noisy lo95 | CONFIRMED+LIMITATION | Accepted minor; LAN runs should use --n-bootstrap ≥1000 |
| G2a raw floor only | CONFIRMED+FIXED | `require_lift`: carried arm must exceed AR panel's own best baseline |

Synthetic suite after fixes: 5/5 PASS (planted G1 PASS margin 0.465 over
Zw; null G1 FAIL margin −0.423; G2a/G2b PASS on disjoint panels; new
coverage/exclusion unit test). No real capture has been run through the
screen: NOT verified on FREECAP/AR/TF data.

## Q4 Budget guard C1–C5

Neon (excerpt only): design sound. Required additions before deployment —
recorded as pre-deployment checklist, NOT implemented (proposal stage,
live guard untouched):
- `math.isfinite` + minimum-valid-epoch bound at C3/C5 and all parsed inputs (NaN bypasses both comparisons).
- Explicit `open_end` convention test: reserved must partition with stale_charge (no overlap/gap).
- C4 sidecar dedup by `realpath`/(st_dev, st_ino); assert 1-GPU-per-sidecar invariant.
- C1: byte-identical within-file duplicate handling; future started_at/finished_at fail-closed; entry_id global-uniqueness across workers (or worker in key).
- C2: corrections-line validation (schema, finite delta, target exists, result ≥0 and ≤ prior, reason required); cross-worker replication of corrections file; margin named in sum identity; file-rotation high-water-mark.
- F11 promoted to required: emit FAILED verdict (or atomic replace) on bad argv — never leave a stale PASS file.

## Net effect on LAN queue (Stage 0 additions)

Stage 0 CPU now also includes: allocator real-manifest audit (Q2.3.1);
residual screen preconditions (`dur_prior`/prompt-rate baseline,
nested arm selection or max-stat correction, truncation counterfactual,
--n-bootstrap ≥1000) before any authoritative G1 run. Budget dedup
deployment remains post-review with the Q4 checklist above.
