# S0 parity/fidelity — receipt (2026-12-28 night)

Design: PLAN §13.42 gates (i) uninstalled vs disarmed, (ii) armed vs
uninstalled, (iii) SDPA recompute fidelity `max|(w@v) − real_out| < 1e-3`
over 24 layers. Arms on pt_dose manifest (100 traces = items × seeds),
D3A3000 EMA, cfg2 seed11 in-wrapper (evaluator draws seeds 11/29):

| entry | config | status | attn calls |
|---|---|---|---|
| SA-N28-S0PAR-E0NONE | freecap taps installed, attn off | PASS | — |
| SA-N28-S0PAR-E1ARMED | freecap taps + `--attn` (pre-fix code) | PASS | **0 (defect)** |
| SA-N28-S0PAR-EPLAIN | plain evaluator (v1) | FAILED | quoting defect, no run |
| SA-N28-S0PAR-EPLAIN2 | plain evaluator (v2, unquoted $HOME) | FAILED | interp. KeyError (see below) |
| SA-N28-S0PAR-EPLAIN3 | plain evaluator (v3, E0 clone verbatim tail) | PASS | — |
| SA-N28-S0SMK-E1FIX | freecap + attn, fixed arming, 3 items | PASS | **8986** |

## Measured

- E0 vs E1 (pre-fix armed): 100/100 wav sha + EOS traces + stops identical
  (`s0_parity_e0e1.json`). Because E1 captured zero attention calls, this
  proves only taps/proxy-install non-perturbation — NOT attn validity.
- Defect root cause (source-verified): in `vl_wrap`, the `free_capture`
  branch returns before the TF attn flush/arm code; `attn_current` was
  never armed in free mode while the receipt still reported `attn=true`.
- Fix (commit `d04959a9`, worker sha256 `04ce93d7…`): free-mode arm/flush
  mirroring probe logic + fail-closed zero-call/item-count checks.
- Smoke validation: `attn_calls_total=8986`, `attn_free_items=3`, attn
  npz files present, and 3/3 wav/traces/stops identical vs E0 subset
  (`s0_parity_smk.json`) — armed capture with real calls does not perturb
  outputs on this subset.
- Entry failures tonight (all diagnosed, originals preserved as evidence):
  EPLAIN v1 WORKER_EXCEPTION (single-quoted `$HOME` tokens);
  EB-TRIM/ARZH v1 `CONTRACT_VIOLATION: no admissible rows` (gen default
  `--languages kab` filtered every row). Corrected v2 entries queued with
  explicit `UPB_GENERATE_LANGUAGES`.

## 3-way result (completed same night)

- E0 (disarmed taps) vs EPLAIN3 (uninstalled): **100/100 bit-identical**
  wav sha + EOS traces + stops (`s0_parity_3way.json`). Gates (i) and
  (ii) PASS on outputs for the tested configuration (armed side: fixed
  capture smoke 3/3 identical with 8,986 real calls; pre-fix E1 armed
  was vacuous at 0 calls). EPLAIN v2 failure cause: builder rewrote the
  command tail without `{{ }}` escapes → queue interpolator KeyError on
  the `status` placeholder. v3 clones E0 verbatim and filters only head
  tokens.
- Gate (iii) synthetic core: `test_attn_proxy_fidelity.py` (6 passed,
  Mac CPU torch) proves captured rows equal manual
  `softmax(q_last K^T/sqrt(d) [+mask])` recomputation across decode/
  prefill shapes, bool/additive masks and GQA head counts, with the
  proxy forward bit-identical to real SDPA. The test found and fixed a
  real proxy bug (GQA k-head expansion missing; serving shapes were
  matched-head so captures were unaffected). In-situ gate (iii) —
  `(w@v)` vs real layer output across 24 layers on serving shapes —
  remains OWED, as does the full-panel armed re-run (34 items) with the
  fixed code. Cursor summaries stay PROVISIONAL until then.
