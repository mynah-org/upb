# Adaptive plasticity for phonetic acquisition — design study (2026-12-28)

Status: DESIGN ONLY (Mac window). Zero SSH/DGX/GPU/network used. Every
historical number is quoted from a local record (path cited); no number
is invented here. Companion studies in this directory: the A-study
composer prototype (`composer_prototype.py` + results JSON, read here).
Binding context: `reviews/20261227_macwindow/CURRICULUM_DESIGN.md`
(§2.2 loop, §2.3/§7 stops), `experiments/prosody/replay_allocator.py`
(`upb-replay-allocation/1` report fields), `upbn/grad_conflict.py`,
`upbn/grad_probe3.py`, `upbn/acquire3.py` scopes.

**Question.** For a new phonetic capability, how little of the shared
backbone must change — and what measured evidence licenses changing
more? Per-language adapters are excluded by construction (owner
objective, `PLAN.md` §8.1: L-adapter is a baseline, never the result;
`docs/SUPERVISED_TRACK.md`: "no per-language models, no mandatory
inference adapters"). Every level below is a *shared-backbone training
scope* whose result merges into the one promoted checkpoint.

**The distinction this document enforces.** Historical "freeze"
evidence mixes two different interventions that license different
claims:

- **Post-training GRAFT** — train everything, then swap a module from
  another checkpoint and measure. Licenses *locus* claims ("the
  damaged/acquired function lives in module X at serving time"). It
  says nothing about whether training with X frozen would acquire the
  capability or avoid the damage, because co-adapted modules were
  trained together and a graft breaks their seam.
- **Training-time FREEZE (scope)** — never update the frozen set during
  acquisition. Licenses *acquisition-under-constraint* claims. It is
  the only form that can justify a plasticity level.

§1 keeps them in separate tables. No graft result is used below as
evidence that the corresponding freeze works.

## 1. Historical evidence (actual bodies read)

### 1.1 Post-training grafts (swap after training; locus evidence only)

| experiment | what was swapped | measured outcome | scope limits |
|---|---|---|---|
| E1 head graft (2026-12-16, `FINDINGS.md` Lead A) | EOS head / encoder, both directions, parent↔child | inert for caps in both directions (polarity follows base; S1 seam ≈0) → head-weight form of the caps locus falsified | caps on that parent/child pair; seam measured clean |
| BB1/BB2 backbone grafts (E1 receipt §6) | whole transformer backbone parent↔child | BB1 rescue 10→1 caps; BB2 transfer 2→12 caps; PER clean both ways; BB0 seam ΔPER +0.0033 ns, caps 2 vs 5 | clean double dissociation for *that* pair; graft, not freeze |
| @4000 module grafts (receipt §19) | W2 encoder / flow_net / transformer into B3@4000 | transformer rescues macro to W2 level (−0.0028 ns; −0.0278 vs B3@4000, CI<0); encoder does NOT rescue (seam +0.017 at CTRL@2k); flow_net does NOT rescue | PV4000 interior failure; encoder/seam confound quantified |
| Layer-subset grafts I2 | W2 L0–17 vs L18–23 into B3@500 | early-band(L0–17) rescues caps 2/4 at FR +0.20; late-band neither (caps 10/15, seam +0.0229) | reads as co-location: drift and acquisition both in early/mid backbone |
| BB-INTERP (post-hoc interpolation) | backbone-only parent↔child α∈{.25,.5,.75,1}, 2 seeds | no Pareto knee; FR Δ +0.053…+0.230 at every α, caps fail at α=.25 s23; α=1 FR ≈ zero-shot | isotropic shrinkage refuted as rescue; training-time LR attenuation was strictly better (still failed, §1.2) |
| D1 EOS-head refit / head swap (`experiments/prosody/eos_repair.py`; §43) | ONLY linear `out_eos` (1,025 par) refit on checkpoint's own free-running states; derived ckpt, equality proof | B3@500 caps 10→0 (FR +0.0035 multi-regime); PTACQ 12→0 in-regime, unseen-language FR breaks +0.13; T3C2 5→0; HARMS healthy DEACQ (+0.04 PER) | diagnose-first + regime-coverage gates mandatory; refitted ckpt never a training parent; pooled single-head refit on SEQDIST-lineage FAILED validate (regime trade-off) |

Licenses: caps/macro loci are backbone-resident (early/mid layers);
EOS-head weights alone are not the locus, but a head refit can still
*compensate* symptoms in-regime. Does NOT license: "freeze the
backbone and train only the head/encoder to acquire X" — grafts never
trained under that constraint, and I2 shows the frozen-out region is
exactly where acquired function also lives.

### 1.2 Training-time freeze / scope (the plasticity evidence proper)

Trainer scopes (`upbn/acquire.py`, carried into `acquire3.py`):
`encoder` (backbone frozen; ACCESS test) · `selective` (encoder +
listed transformer layers + EOS head; default `0-3,8-15` = 12/24
layers) · `joint` (encoder + whole backbone, bypassed
`conditioner.embed` excluded). `acquire3` adds `--selective-modules` /
`--freeze-modules` over {flow_net, input_linear, out_norm, out_eos,
speaker_proj, bos} (`MODULES`), so heads/projections can be isolated
in either scope. Every run records `trainable_backbone_parameters`,
`trainable_by_group`, `trainable_encoder_parameters` — the auditable
scope receipt.

| experiment | frozen / trained | measured outcome | what it licenses / does not |
|---|---|---|---|
| Head-only & body-only scopes (rev2 line; `FINDINGS.md` negatives; `docs/IDEA_INVENTORY.md`) | one side only vs joint, for q | worse than joint FOR q | licenses: q acquisition needs encoder+backbone co-adaptation in that form. Does NOT measure emphatics on corrected trainer (earlier rev2 body-only hybrid arm acquired them); exact rev2 param lists not re-verified here (§7) |
| Encoder-only phase (FR-WARM-CPE §29, 2 seeds) | Phase1 150 steps `--scope encoder` (only `cpe.*`; backbone = parent exactly), Phase2 350 joint | ckpt150 caps at W2 level (2 vs 2, macro ns) but FR PER 0.332 (acquires little); ckpt500 caps 5/2 (vs B3 10/13), FR +0.024/+0.020 vs B3@500 FAIL both seeds; warmstart not adopted | licenses: encoder-only at 150 steps is *safe but weak* for FR; dose-limited, so NOT a falsifier of encoder-only at full dose. Step-0-shock contributed (falsifier ≥8 not met) |
| SEQENC encoder freeze (§40–41) | DE→ES sequential step, `--lr-encoder 0`, all else matched SEQ | DE retention +0.0372→+0.0324 (gate ≤+0.0185 FAIL) despite encoder grad cosine −0.167 (only substantial conflict; backbone ≈0) | falsifies "freeze the conflicting group ⇒ retention rescued" for this step. A fork cosine does not select a freeze that works |
| Backbone-LR attenuation LRBB03 (§30) | joint at `--lr-backbone 3e-6` (0.3×), 2 seeds, 2000 steps | PV500 caps 5/7 vs gate ≤4 (B3 10/13); PV2000 caps 6/7 delayed-not-cured; FR500 +0.0299 CI>0 vs gate ≤+0.01 | falsified as rescue: magnitude reduction trades acquisition for partial cap relief; scalar LR line stopped. (Dose cousin of freeze, not a freeze) |
| `train_access.py` holdout | FRESH encoder on FROZEN backbone; held-out phone removed | if fresh encoder calls the phone via features ⇒ backbone already realises it (ACCESS test design) | measurement instrument for L1/L2 prerequisites; not itself an acquisition recipe |

### 1.3 LoRA / adapter line (Mixed23 era; baseline, excluded as result)

`train_r1.py` (2026-12-01…04, `docs/ACQUISITION_PLAYBOOK.md`): frozen
Mixed23 backbone + LoRA factors + text table; `out_eos` frozen (in no
saved delta). Arms `table_only` / `lora` (=adapter+table) /
`replay_only`, same data/seed/steps — the ancestor of the L1-vs-L4
ladder, with three permanent lessons:

- **ACCESS vs ACQUISITION is per-phone, measured:** Tamil stops ɖ/ʈ
  table-only ≈ adapter ≈ real (access); ɻ table .58/.33 vs adapter
  .97/.50 vs real .95/1.00 (acquisition); Kabyle table-only barely
  moves (ħ\|h .44, q .15) vs K1 lora4000 (ħ\|h .98, q .72, zˤ .95).
  `docs/ACQUISITION_PLAYBOOK.md` §§2, 6.3.
- **Frozen EOS head ≠ untouched EOS:** adapter moves the states the
  head reads (logit spike +13 at frames 1–2) → 1–3-frame empty outputs
  on SHORT items only (lora4000 6/46 ≤16 phones, 0/366 above; base
  never). Any frozen-backbone level owes the short-utterance EOS check
  (`--eos-short-phones 16`) before its gate. §6.4.
- **Replay contract dominates scope:** defective replay (prompt =
  target) cost adapter +0.068 / replay-only +0.225 paired PER; corrected
  replay −0.021 [−.037,−.006] / +0.007. Scope comparisons made on a
  broken replay pool measured the pool, not the scope. §6.1/§3b.

Costs (loop s, §6.5): Tamil most gain @500 steps ≈5 GPU-min, ɻ rising
to 4000; Kabyle lora4000 = 1,746 s loop / 2,018 s wall; table-only
4000 = 1,367 s — scope is not the main cost driver; evaluation ≈
training cost. PLAN §8.1's F-adapter (shared low-rank components
indexed by phonetic feature values on a frozen/near-frozen backbone,
run-once test ≈4–6 GPU-h, never yet run as specified) is the historical
ancestor of L2 below; L2 differs by *merging into the shared checkpoint
under the ordinary objective*, not by becoming an inference-time
module. The upb-23 encoder-only-over-frozen-backbone line (PLAN A6)
licenses encoder-only feasibility where the backbone already covers
the languages (23 training languages = supervised ceiling, not
transfer); it licenses nothing about acquiring a backbone-absent
gesture.

### 1.4 Functional distillation / anchors (frozen parent *function*, backbone still trains)

Not a freeze: the backbone updates, but replay-row loss additionally
matches the frozen parent's function (`upbn/acquire3.py` r7/r8 anchors,
all off by default, one-flag-at-a-time):

- **Velocity distillation** (`--anchor-vel-weight`, r8): λ=1 cuts DE
  retention loss −0.0226 [CI<0] vs matched SEQREP (s11), −0.0184 (s23
  clean control), at ~0.9% loss share; with DE-inclusive corrected
  replay λ=1 gives Δ≈0 vs parent (s11 −0.0005, s23 −0.0012; plain
  corrected replay +0.0038, anchor residual inconclusive). λ=2 STALLS
  (+0.0007 ns), unconditional-branch (null 0.5) STALLS, clean
  `anchor_z` add-on STALLS (`FINDINGS.md` Night-6; `docs/SUPERVISED_TRACK.md`
  SEQDIST2 readout). Licenses: partial, dose-capped retention help
  under joint training. Selective (per-regime/subgroup) distillation
  is the recorded next design, not yet a measured form.
- **EOS-logit anchor** (§28, `--anchor-eos-weight 0.03`): PV500 caps
  1 vs 10 (p=0.0156) s11, dose-response λ .0012→10 caps, .01→4, .03→1;
  **seed-23 replication FAILED** (13 vs 1, p=0.000977) — seed-specific,
  no operating-point claim.
- **Pocket Duplex distillation verdicts (candidate evidence only,
  own-repo scope):** encoder-function trajectory distill beats
  supervised-only (−.050 probe PER) but fails 40%-closure NO-GO
  (W245); posterior-KL pairing closed (W231/W239). Neither licenses a
  UPB backbone claim; both warn that "distillation helps" is
  pairing-specific.

### 1.5 Replay-only controls — and why S72-07 is NOT freeze evidence

`--donor-share 0` (FS0-analog) at matched steps/batch/parent/scope is
the control that separates donor-caused change from continuation
drift; batch must be matched (share-0 otherwise sees 2× replay rows,
`upbn/acquire.py` header). Tamil/Kabyle replay-only ≈ base; ka FS0
stays near parent while donor arms move (delta points +.44/+.43).

**S72-07** (`PLAN.md` §13.31–13.32): ka screen D1000 acquired labial/
velar ejectives (.062→.625, .143→.500) under **joint** training while
Arabic degraded dose-dependently (paired median ΔPER +.022/+.042/+.062
@250/500/1000, FS0 0.000). Cause (PREREG_V3): the v2-frozen replay pool
(3,021 rows) contained **zero Arabic rows** — AR retention ran
unprotected under full plasticity. Adding 360 AR rows (~639 expected
draws/1000 steps) restored AR (median 0.0000, aggregate −0.0053) but
ka point gates failed (vel EJ .357<.40; lab ASP-FA .115>.10; S72-10
Pareto; effect sizes INCONCLUSIVE at n=14–16, −2/+1 tokens).
Distinction: S72-07 measures *replay omission under L4*. It falsifies
"replay pool validity (exposure_contract) implies protection" and
prices the AR minimum (~639 draws protective, 0 draws ⇒ +.062). It
says nothing about any frozen scope — no frozen arm was run — and must
never be cited for or against L1–L3. Every level below still owes
replay minima + a matched FS0-analog, because encoder-only training
also moves conditioning (§1.3 EOS trap).

### 1.6 Interference events + gradient diagnostics (fork geometry)

- **SEQ cumulative interference (§34):** DE→ES second step degrades DE
  Δ+0.037 CI>0 (PER .079→.121) while acquiring ES normally; diffuse
  (non-ç/x subs 59%, deletions 23%, ç retained .965). Screened remedies
  failed at s11 (encoder freeze Δ+0.032; EOS anchor Δ+0.036; capability
  replay Δ+0.037 — the last later INVALID as a capability verdict by
  SEQ46-01: the DE slice was silently excluded by the trainer's default
  `--replay-languages`; matched PV-only comparisons among those arms
  remain valid). Three-step DE→ES→PT with velocity λ=1 retains DE/ES
  both seeds but PV caps do not seed-replicate (step-3 valid-only
  s23 5, s11 12) → no promotable parent under §37 as written.
- **`grad_probe3.py` (Q5, TRIM25P fork, AR donor vs PT/PV replay):**
  decision pre-fixed — INTERFERENCE (≥3 layer groups mean cos(AR,PT)
  <−0.05 beyond same-task noise) / ALLOCATION (cosines in noise band
  but AR energy share >0.8 in ≥half groups) / NO_CONFLICT. Outcome:
  **ALLOCATION** — donor energy ~25× PT replay, gradients orthogonal:
  swamping+drift, not interference (`FINDINGS.md` §60). Estimand limit
  (in-code, review B2): eval-mode dropout-0 fork geometry, NOT the
  training-time distribution (recipe dropout 0.2). Follow-up tested
  remedy failed its form: PT replay boost ×3 (B2) did not rescue PT
  (boost-invariant) — an ALLOCATION reading licenses *trying* replay
  rebalancing, not assuming it works.
- **`grad_conflict.py` (2026-12-09):** donor-vs-replay mean cosines
  against same-task noise refs (`cos_dd/cos_rr`), `donor_share`,
  `donor_snr`. Pre-fixed decisions: SCOPE_DIFFERS (data top-K layers by
  donor_share differ from prior `0-3,8-15` in ≥3 → run data-scope arm
  A6) / CONFLICT (≥3 layers cos_dr<−0.10 beyond 2× noise → projection
  arm justified; absent that, projection idle per the 2026-12-05 smoke).
  First run (`R9-GC-W1-DROP-4K`, `docs/history/NEXT_LOG.md`): NO_CONFLICT
  in every layer (donor/replay cosines +.17…+.55, flow head .77) but
  SCOPE_DIFFERS — top-12 donor_share layers = 0,13–23 (8/12 differ from
  prior `0-3,8-15`); caveats: one parent, step-0 only, share on whole
  donor gradient. Whether A6 acquired better is NOT verified (§7).
- **Phase-A SEQ gradients:** backbone cosines ≈0 all bands, encoder
  −0.167 — yet freezing that encoder (§1.2) did not rescue. Fork
  cosines rank hypotheses; they do not pick winning freezes.

### 1.7 License summary (what may be claimed from history)

Licensed: ACCESS exists per-phone (table/encoder-only can suffice);
new gestures need backbone participation (Kabyle qq/ħ table-flat,
head/body-only worse for q); caps/macro damage is backbone-resident
and co-located with acquisition (grafts I2); velocity anchoring at
λ=1 partially protects under joint training; replay minima are
necessary at least under joint training (S72-07/10). NOT licensed:
any specific frozen scope acquiring a new-axis capability at joint
quality; "freeze the conflicting group"; scalar-LR or interpolation
rescues; D1 head swaps as training parents. L1–L3 below are therefore
*hypotheses with priced falsifiers*, not established recipes — except
L1-for-ACCESS, which is measured.

## 2. Escalation progression (shared backbone only; no new modules at serving)

Parameter names follow `upbn/encoder.py` `UPBEncoder.front()` —
`core = additive(x_core)`; `gate = sigmoid(mod_gate(core))·x_mod`;
`h = core + mod_scale·(gate @ modifier)`; `inter = inter_out(gelu(inter_in(x)))`
(zero-init `inter_out`, 30% token dropout) — then shared tail
`front_norm → lang_film(rank16) → ctx_blocks(3,5) → out_norm →
out_proj → norm·gain`. Backbone = Pocket FlowLM, 24 transformer
layers + `flow_net/input_linear/out_norm/out_eos(1,025)/speaker_proj/bos`;
`conditioner.embed` is bypassed and frozen in every scope. Schema v3:
129 features, modifier lane = 33 names (`schema_v3.LANES`). Exact
counts are printed per run (`trainable_by_group`); this design does
not estimate them.

| level | parameters trained (everything else frozen at parent) | expected interference profile | serving cost | checkpoint compatibility | prerequisite evidence |
|---|---|---|---|---|---|
| **L1 embedding/modifier-only** | encoder FRONT only: `additive.weight`, `modifier`, `mod_gate`, `mod_scale` (+ `atomic` rows/prosody on atomic arm) + NEW language FiLM row `lang_film.w[new]` only (append-only, old rows bit-identical — `add_language`). `inter_*`, `lang_film` bases, ctx blocks, `out_proj`, ALL backbone incl `out_eos` frozen. Needs a new sub-scope allowlist inside `acquire3` (today `--scope encoder` trains all `cpe.*` — broader than L1) | lowest direct drift; residual risk = conditioning shift read by frozen backbone/EOS (short-item empties precedent). Old-language ΔPER should be ~0 if ACCESS holds | zero: same shapes, merged weights | fully loadable; result is a normal checkpoint, promotable as next parent | ACCESS test passes: table/encoder-only probe ≈ real-speech rate (Tamil stops form). `train_access` holdout or L1 screen with FS0-analog |
| **L2 shared composer** | L1 + interaction pathway: existing `inter_in/inter_out` trained (today zero-init ⇒ L1≡strictly additive). **If A-study lands bilinear:** replace/augment with `U((V·core)·E[mod])` zero-init-U composer (prototype in this dir). Tail + backbone frozen as L1 | low-medium: shared interaction moves conditioning for every language using those features — shared benefit (held-host transfer) and shared risk in one mechanism. Backbone/EOS still read moved states | zero if existing `inter`; bilinear adds params but still ONE shared encoder, no per-language serving branch | existing-inter form loadable everywhere. Bilinear form = new encoder config ⇒ new runway: parents must carry it, or transplant at fork with U=0 (function-identical graft-at-init) + receipt | A-study discriminating result (below) AND real held-out-combo identity readout (marked AND base kept, twin FA), not marking alone |
| **L3 selective module/layer** | `--scope selective` (existing): encoder (L1 or L2 subset, preregistered) + listed transformer layers + listed modules (default `out_eos`). Layer list preregistered from `grad_conflict` donor_share top-K and/or graft locus (early/mid), NOT default `0-3,8-15` by inertia. Joint+`--freeze-modules` is the same level by complement | targeted: damage and acquisition co-located in early/mid backbone (I2), so L3 can fail either way — measure, don't assume safety. Trained `out_eos` removes frozen-head trap but can itself drift stopping | zero | fully loadable; normal checkpoint/promotion path | fork diagnostics (`grad_conflict` SCOPE_*, `grad_probe3` verdict) + L1/L2 saturation evidence (§3) |
| **L4 full backbone** | `--scope joint` (existing): encoder + all backbone (excl. bypassed embed). Optional orthogonal anchors (`--anchor-vel-weight 1.0`) preregistered separately — anchor is not a scope | highest: EOS caps locus, PV4000 macro failure invariant across replay/LR/dose at tested recipe, SEQ cumulative drift. All historical wins are L4 (Kabyle emphatics 3–4k steps, Arabic q →.556 @3000 D3a, ka D1000, DE/ES/PT steps) | zero extra at serving; highest optimizer/EMA/training footprint (loop time still batch-dominated, §1.3) | fully loadable; incumbent default | L1–L3 demonstrably saturate (§3) OR capability class already measured L4-only (new gesture, table-flat precedent) with replay minima feasible |

Orthogonal axes, NOT levels: replay pool/minima (all levels),
velocity/EOS anchors (all levels, priced separately), dose/steps,
FS0-analog control (every arm, every level). Conflating "more replay"
or "more anchor" with "more plasticity" was the S72-10 Pareto trap.

**A-study condition for L2.** Synthetic LOCO prototype (this dir,
matched-param additive 1,412 vs bilinear 1,392, held-out host×modifier
combos, 5 reps): bilinear wins decisively ONLY when truth is bilinear
(held relMSE .0007 vs .1616); when truth is additive it invents
spurious interaction (.0212 vs .0003) and when truth is generic
nonlinear it generalises worse than additive despite better train fit
(.2034 vs .1378). Reading: the bilinear composer is licensed only if
real phonetic interaction is bilinear-family — an empirical question
the LAN L1-vs-L2 pair (§5 follow-on) must answer on identity readouts.
If it is not, L2 = trained existing `inter` MLP (generic interaction,
already in every hybrid checkpoint) and the bilinear form is dropped.

**Runway note.** L1/L3/L4 and L2-with-existing-inter need no new
runway: `acquire3` already forks, resumes (scope fields are
resume-locked), and promotes. Only L1's sub-encoder allowlist and
L2-bilinear's config are new code — both small, both must land with
tests + independent review before authoritative runs (binding review
policy), and both preserve strict-load of existing parents except
bilinear (U=0 transplant, equality proof at fork).

## 3. Escalation criteria + integrated loop (existing schemas only)

No new framework. Plasticity level is one preregistered field in the
existing curriculumCandidate → training → measurement chain
(`CURRICULUM_DESIGN.md` §2.2 steps 1–7). At each joint the named
existing tool/schema is the only mechanism:

```
candidate (T1–T7 + gates G-measurer/floor/data/parent/replay, CURRICULUM §1)
  → SELECT level L_k ∈ {L1,L2,L3,L4}  [this doc §§2,4; preregistered, §2.2.4]
  → replay allocation [replay_allocator: upb-replay-allocation/1;
      feasible/deficits/sum_min_draws_exceeds_budget;
      constraints_not_enforced=[duration_quantiles, eos_bearing_rows]]
  → validity + exposure audit [exposure_contract; exposure_replay EXPECTED/BOUND]
  → fork diagnostics [grad_conflict upb-native-grad-conflict/1;
      grad_probe3 results.json]  (CPU-sequence before GPU queueing)
  → matched training [acquire3 --scope/--selective-*/--freeze-modules
      + FS0-analog same scope/dose/seed/parent; saves at preregistered doses]
  → measurement [capability_atlas upb-capability-atlas-row/1;
      verdicts/retention_curves; acquisition_cost upb-acquisition-cost/1]
  → transfer re-read [transfer_matrix upb-transfer-matrix-row/1 +
      anchors upb-transfer-anchor-scores/2]  → atlas update → loop
```

**Allocator minima are level-independent.** `V.json` entries
`{vuln, min_draws, min_hits?, source}` (provenance mandatory, fail
closed) with `m_c = m_base·v_c/v_ref` (AR anchor ~639 draws/1000 steps
protective, 0 ⇒ +.062; midpoint still hypothesis until frontier reads
out). Report fields that gate escalation: `feasible=false` + `deficits`
⇒ G-replay fallback to next Pareto candidate (CURRICULUM §7.5), never
silent dilution; `sum_min_draws_exceeds_budget` is a warning only
(overlap can still satisfy exactly); `constraints_not_enforced` ⇒
feasibility is necessary-not-sufficient until LAN implements
EOS-bearing/duration minima (§7.9). Frozen scopes do not waive
minima (§1.5).

**Escalate L_k → L_{k+1} only when ALL hold (preregistered form):**

1. **Saturation at L_k (donor host):** across dose saves (ka form
   100/250/500/1000; q form 500/1000/2000), AUC/recall plateau by
   CURRICULUM §7.6: STOP-flat only if upper cluster-bootstrap CI bound
   of ΔAUC <0.10 at both successive checks (the ≤.05 point rule cannot
   be resolved at n=14–16), recall still below the arm's PASS point,
   and no STOP-advance (pass@500 ⇒ generate 1000, no extension) fired.
   EXTEND (one labelled extension) is the only exception, and stopping
   is evaluated at EVERY dose: STOP-harm (retention/EOS breach ⇒ no
   extension, no seed-2, fix replay/anchor — do not escalate scope
   into harm) and STOP-FA (FA rising with AUC flat, incl. twin-FA
   above gate at first dose and not falling ⇒ FAIL form, close).
2. **Retention accounted:** paired ΔPER vs parent AND vs FS0-analog at
   the same level (donor-caused vs drift decomposition, S72-07 form);
   EOS caps/premature/late as co-primary every arm. If L_k is clean
   but flat, escalation is a capacity question (→ next level). If L_k
   already harms, escalation is not the remedy.
3. **Fork diagnostics read (labelled estimand):** `grad_probe3`
   INTERFERENCE ⇒ conflict is in backbone gradients: L3 layer choice
   follows conflict layers, projection/selective-distillation branch
   becomes discussable; ALLOCATION ⇒ fix replay share/context first
   (with B2 lesson: rebalancing is a tested hypothesis, not a cure);
   NO_CONFLICT ⇒ drift reading, scope escalation still needs (1).
   `grad_conflict` SCOPE_DIFFERS ⇒ L3 uses data-scope layers (top-K
   donor_share), SCOPE_CONFIRMED ⇒ prior layers stand. CONFLICT
   (≥3 layers beyond 2× noise) is required before any projection arm.
4. **Transfer distinguishes failure kind:** donor-host pass + held-host
   fail (`transfer_matrix` forward rows, axes never pooled, parent row
   required else `DESCRIPTIVE_NO_PARENT`) = composer failure → L2
   question; donor-host fail = capacity failure → L3/L4 question.
   MAP-only marking without base identity never counts (NDR-02;
   atlas refuses marking-only as `target_hit`).
5. **Marginal cost:** `acquisition_cost` vectors (`first_candidate`
   vs `first_promotion_pass` distinct; `cumulative_gpu_seconds`,
   `eval_gpu_s`, `unique_donor_minutes`, `donor_passes`) show L_k
   cost-to-criterion exceeds the next level's precedent class
   (SELECTION dose precedent: in-hull access ~100 steps; DE contrast
   @500; PT floor @250; Kabyle emphatics 3–4k; Arabic q 3k; new-axis
   500–3000 — labelled estimates, never bare GPU-h scalars).

De-escalation/retention of level: a capability acquired at L_k stays
at L_k for subsequent hosts of the same class until its own saturation
evidence says otherwise (per-cell closure, CURRICULUM §7.8; retirement
of replay minima needs adjacent-challenge survival, §7.7).

## 4. Falsifiers per level; already-falsified forms (do not re-propose)

- **L1 dead for a capability class** when, at matched dose/replay/
  parent/seed: donor-host AUC/recall plateaus (criterion 1) below PASS
  while L2 (same frozen backbone) passes — capacity is downstream of
  the embedding. Already triggered in precedent form: Kabyle table-only
  flat (ħ\|h .44, q .15 vs lora .98/.72); ɻ access ceiling .58 vs
  adapter .97. L1 survives only for ACCESS-class phones (Tamil stops).
- **L2 dead** when seen combos pass but held-out host×modifier identity
  (marked AND base, twin FA controlled) fails at matched dose while
  L3/L4 passes, or wrong-modifier/distant-span falsifiers fire
  (COMPOSITIONAL §4.3 form). Bilinear-L2 specifically dead if real
  held-out identity ≤ matched-param additive/existing-inter (A-study
  regimes A/C pattern). Marking-only success (hybrid zˤ 0.73 marking
  with decoded-z joint far lower) does not save L2.
- **L3 dead (as default)** when selective scope harms retention in its
  trained layers as much as L4 at equal acquisition (co-location
  prediction), or when default layers fail but `grad_conflict`
  data-scope layers pass (falsifies the layer list, sends back to
  diagnostics — not a retry with more steps). "Freeze the
  highest-conflict group" is already falsified (SEQENC).
- **L4-as-default dead** when a lower level matches its acquisition
  within the preregistered margin at lower retention cost (→ lower
  level adopted for the class) — L4 remains licensed per-capability
  on saturation evidence. Plain L4 without replay minima is already
  falsified (S72-07); plain L4 without anchor consideration is
  dominated-form *candidate* (velocity λ=1 Δ≈0 with corrected replay,
  residual inconclusive — preregister anchor as separate variable).
- **Forms already falsified — excluded from all levels:** per-language
  LoRA/adapters as the research result (objective exclusion; baseline
  use only); isotropic interpolation/shrinkage rescue (BB-INTERP);
  scalar backbone-LR attenuation rescue (LRBB03); encoder-freeze-as-
  SEQ-rescue (SEQENC); symmetric utterance-level twin hinge (q
  −0.33); frozen-EOS-head safety assumption (§1.3 empties; S72-09
  threshold-delay gain 0/30 both panels); posterior-KL distill pairing
  (Duplex-scoped). EOS-head *refit* (D1) remains a diagnose-first
  repair tool, never a plasticity level and never a training parent.

## 5. Smallest informative LAN experiment (one capability × two adjacent levels)

**Capability:** Georgian ejective stops (labial/velar EJ recall +
twin ASP-FA), parent/replay/panel of the executed ka screen
(`reviews/20261225_phonetic/`, S72-06/07/10; probes frozen before
readout). **Levels:** L3-selective vs L4-joint (adjacent). **Anchor
already measured:** L4+AR-replay KAEJ2AR2 @D1000 (AR restored median
0.0000; ka vel .357<.40, lab ASP-FA .115>.10 — Pareto fail points,
n=14–16). The open question with direct escalation consequence: does
selective scope buy the same ka acquisition with less AR/retention
damage at identical replay, or does acquisition saturate first?

- **New training (the only new donor run):** L3 arm — exact KAEJ2AR2
  recipe/parent/seed 23/donor-share .25/pool (AR-inclusive, allocator-
  feasible receipt attached), `--scope selective` with layers =
  `grad_conflict` data-scope top-K preregistered at the fork (fallback
  prior `0-3,8-15` only if SCOPE_CONFIRMED; `out_eos` in modules),
  saves 100/250/500/1000. Plus its matched FS0-analog (share 0, same
  scope/steps) as drift guard.
- **Controls reused:** existing L4+ARpool readout + FS0AR (same pool/
  parent) — valid only if pool hash/parent SHA match the new arm's
  receipt; otherwise both regenerate (stated at preregistration).
- **Decision readout (paired, per dose):** primary Δrecall(L3−L4) lab/
  vel EJ @1000 with speaker-cluster CI (Manski bounds beside every
  rate; panel n=14–16 cannot resolve <.10 — if CI straddles the
  preregistered non-inferiority margin, verdict is INCONCLUSIVE and
  the pre-registered next step is panel enlargement + rescore of
  existing checkpoints per REPLAY_DESIGN §7 HOLD, not more training);
  co-primary AR paired ΔPER each arm vs parent/FS0 + EOS caps.
  Escalate-to-L4 licensed iff L3 hits STOP-flat (CI rule §3.1) below
  H1 gates while L4 passes them; adopt L3 for ejective-class iff
  non-inferior recall AND strictly-no-worse AR/EOS. STOP-harm/
  STOP-FA apply at every save in both arms.
- **Cost (precedent-based estimate, labelled):** ka precedent ≈0.25
  GPU-h realised loop per 1000-step arm, charged ~1.3 h train + 0.3 h
  gen ≈2–3 h (SELECTION §1; CURRICULUM §3.1, D3a-calibrated).
  Two new trainings + generations ≈ **1–2 GPU-h realised loop
  (~3–6 h charged)**; fork `grad_conflict` probe precedent is
  4 min for 24 draws × 4 batches (`NEXT_LOG.md` R9-GC run). Stage-0 CPU first:
  allocator receipt on the real pool + panel/Manski rescore (0 GPU-h).

Follow-on pair (queued only if §5 licenses the method): L1 vs L2 on
held-out emphatic composition (hybrid parent, zˤ/sˤ held out,
identity readout) — the A-study discriminator. Same matched form;
bilinear-L2 enters only with U=0 transplant receipt + reviewed code.

## 6. Per-proposal table

| proposal | hypothesis | prior evidence FOR | prior evidence AGAINST | falsifier | baseline | cost | risk | minimal change | discriminating experiment |
|---|---|---|---|---|---|---|---|---|---|
| L1 front-only | backbone already realises ACCESS phones once conditioning asks correctly | Tamil stops table≈adapter≈real; hybrid held-out zˤ marking .73; encoder-only phase caps-clean | Kabyle table-flat; ɻ .58 vs .97; head/body-only worse for q | plateau below PASS while L2 passes @matched dose | parent zero-shot + FS0-analog @L1 | ~100-step class (access precedent); eval-dominated | frozen-EOS empties on short items | `acquire3` encoder allowlist (front + new FiLM row) + tests/review | L1 vs L2 held-out-combo identity (§5 follow-on) |
| L2 composer | interaction, not embedding, is the missing shared function | hybrid>flat held-out marking (+.53…+.69); bilinear wins synthetic regime B decisively | sˤ hybrid≈flat identity-adjacent; bilinear loses regimes A/C; marking≠identity | held-out identity fails while seen passes; or ≤ additive control | L1 (strictly additive, inter frozen at 0) | L1 + inter training; ~same steps | shared-feature conditioning shift; bilinear runway cost | train `inter_*` (0 code) or bilinear transplant U=0 (+review) | L1 vs L2 pair above; twin/wrong-mod falsifiers |
| L3 selective | acquisition lives in identifiable layers/modules; freezing rest spares retention | graft locus early/mid; double-dissociation backbone locus; scope machinery exists+resume-locked | I2 co-location (damage+acquisition same band); SEQENC freeze-choice failure | harm = L4 at equal gain; or default layers fail, data layers pass | L4 @identical pool/dose (KAEJ2AR2 anchor) | ka-class ~1.3 h train charged/arm (precedent est.) | trained `out_eos` drift; layer-pick overfit to fork geometry | preregistered layer list from `grad_conflict`; no new code | §5 L3-vs-L4 ka pair |
| L4 joint (+anchor var.) | some gestures need whole-backbone co-adaptation | all measured wins (q@3000 .556, ka D1000, emphatics 3–4k); λvel=1 Δ≈0 w/ corrected replay | PV4000 invariance; caps seed-variance; SEQ cumulative; S72-10 Pareto | lower level non-inferior @lower harm (per class) | FS0-analog @joint; anchors preregistered separately | highest footprint; steps 500–3000 class | interference/EOS as measured; seed-specific rescues | none (incumbent); `--anchor-vel-weight` exists | §5 control arm; anchor on/off single-flag |

## 7. NOT verified (explicit)

1. A6 data-scope arm outcome (`grad_conflict` first run SCOPE_DIFFERS /
   NO_CONFLICT is recorded in `docs/history/NEXT_LOG.md`; whether A6
   acquired better than the prior scope was not verified here).
2. A-study bilinear on REAL speech — synthetic LOCO only (results in
   this dir); regimes A/C explicitly warn against assuming transfer.
3. Exact rev2 head-only/body-only parameter lists behind the q negative.
4. L1 sub-scope and bilinear composer code — do not exist yet; counts,
   resume behaviour, and review status are LAN work, not claims here.
5. Allocator EOS/duration minima — report explicitly lists them as
   `constraints_not_enforced`; LAN must implement before authoritative use.
6. §5 cost figures — precedent-based estimates (ka/D3a-calibrated),
   not measured for the L3 arm.
7. Pocket Duplex distillation verdicts — own-repo scope; cited only as
   pairing-specificity warnings, never as UPB evidence.
8. SEQENC/SEQANCHOR capability-replay leg — SEQ46-01 invalidates that
   leg's verdict (DE slice excluded); only PV-only matched readings stand.
9. Panel power: ka n=14–16 effect sizes inconclusive (S72-10 honesty);
   §5 may return INCONCLUSIVE by design — that outcome is priced, not a failure.

Path: reviews/20261228_archwindow/PLASTICITY_DESIGN.md
Summary: (1) Grafts prove locus (backbone, early/mid), freezes prove little yet — never conflate them. (2) L1 front-only is measured for ACCESS only; L2 composer hinges on the A-study's conditional bilinear result; L3 selective and L4 joint exist today. (3) Escalation requires CI-ruled saturation + retention/transfer/cost evidence inside the existing curriculum→allocator→atlas loop, replay minima at every level. (4) S72-07 is replay omission under L4, not freeze evidence. (5) Smallest LAN test: L3-vs-L4 on Georgian ejectives reusing the KAEJ2AR2 anchor (~1–2 GPU-h realised, precedent-estimated).

## 8. Amendment 2026-12-28 (Neon High — REVISE)

Neon verdict Q2: REVISE. Corrections accepted:
1. **L1 mis-specified (C1).** `gate = sigmoid(mod_gate(core))·x_mod`
   is multiplicative once `mod_gate` trains, and frozen `inter_*` on a
   trained parent freezes at NON-zero learned weights. L1 as written
   is "front-only gated-additive + parent inter", not strictly
   additive. Strictly-additive arm requires freezing `mod_gate` too
   (weights at init: gate≈σ(2)·x_mod still scales — define the arm by
   its trained-parameter set, not the word "additive").
2. **Transplant wording (C3).** U=0 *replacement* of trained `inter`
   is not function-identical at step 0. Only (a) augment on an
   inter=0 parent or (b) augment alongside trained inter (confounded
   double interaction, needs its own control) are available. §2
   wording corrected by this amendment.
3. **§5 anchor dead (C4).** KAEJ2AR2 has zero AR retention headroom
   (median 0.0000) and already failed H1 — escalation branch
   unreachable; n=14–16 cannot resolve the contrast (2 tokens). §5
   is replaced: L3-vs-L4 on the DE→ES sequential step (both seeds
   11+23, powered PER panel, reproducible DE harm +0.037), with
   per-group gradient-clip parity (global clipping otherwise inflates
   L3 effective step), `out_eos` trained/frozen as separate sub-arms
   or preregistered single choice, and grad_conflict top-K layers
   (historical run R9-GC-W1-DROP-4K: NO_CONFLICT + SCOPE_DIFFERS,
   top-12 = layers 0,13–23 — recorded in §1.6 correction) vs prior
   band as the layer-selection contrast. Alternative: enlarged ka
   panel (n≥60–100/contrast) at stressed lower-AR replay.
4. **STOP-flat power.** At n=14–16 the CI floor (<0.10 upper bound)
   cannot fire even at true Δ=0 (unclustered half-width ≈±0.25).
   Escalation criteria therefore require powered panels (n≥60) or
   accept INCONCLUSIVE-by-design with priced cost; the all-5-must-hold
   conjunction is relaxed to: criteria 1–2 mandatory, 3–5 reported
   with missingness explicit (missing ≠ satisfied ≠ blocking-without-
   record). Drop criterion for L3: both seeds harm-indistinguishable
   from L4 at matched acquisition, or ≥10% acquisition saturation
   below L4 with top-K layers.



