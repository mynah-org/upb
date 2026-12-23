# D3 design note — offline oracle EOS suppression (2026-12-23)

Script: `reviews/20261223_night/d3_oracle_offline.py` (worker CPU via
`cpu.sh`). It answers the D3 oracle question on the head-silenced dumps:
for items whose natural stop (served rule replayed on the exact dumped
logits) lands before the realised content completes, would continuing
the trajectory for +Δ frames (Δ ∈ {5,10,20,40}) have completed it?
Completeness uses the locked D2 threshold (`stit.ctc_tail.verify`
`p_complete ≥ tau`); the script refuses to run unless the D2 lock JSON
has `lock.status == LOCKED` and embeds tau + lock sha256 in its output.

## Offline-equivalence argument (and where it breaks)

**Holds.** In the pinned generation loop (`scripts/eval_upb_native.py
generate`, lines 326-397) the EOS logit is read from the CFG-combined
condition `z_t` and never fed back: the next frame depends on `z_t`,
the previous *latent*, and a fresh noise draw — not on the logit. The
dumps (`experiments/r9/next/eos_dump.py`) run the same loop with the
head silenced (threshold 1e9), so frames after any natural stop are
exactly the frames a suppression-until-(stop+Δ) run would generate, in
condition space. This is the same argument `eos_replay.py` documents
for stop replay, extended from the scalar logit to the full condition
sequence. `eos_dump_check.py` already proves the logit half against a
served run; this script re-verifies stored logits against
`eos_traces.jsonl` per item (round-to-3 equality, the `split_log`
idea) before trusting any of them.

**Break 1 (main): stored `z` is a condition, not a latent.** The dump
hook records the input of `out_eos` — the CFG-combined transformer
output that also conditions `flow_net` (`eos_dump_check.py` calls them
"saved head inputs"; the task's "latents z" shorthand is wrong for
this dump tool). A slice therefore cannot go straight into Mimi: each
frame's latent must be recomputed as
`decode_fn(flow_net(z_t), noise_t, n_steps)`, then denormalised
(`* emb_std + emb_mean`) and Mimi-decoded whole-sequence, exactly as
the evaluator does (lines 387-392). The script branches on the stored
width (== `out_eos.in_features` → condition path; == `ldim` → assumed
raw latents, loudly flagged in meta) and fails closed on any other
width, so a differently-made dump cannot silently mis-decode.

**Break 2: the noise stream is not the realised one.** Generation
seeds per item on CUDA (`torch.manual_seed(seed)`, then interleaved
`randn` + flow decode). The offline replay runs on CPU via `cpu.sh`;
a CPU `randn` stream does not reproduce the CUDA stream, so suffix
latents — and, unavoidably, prefix latents too — are fresh draws from
the same conditional, not the exact generated frames. R_oracle thus
estimates "completion probability of the continued conditional under
resampling", not the per-item exact counterfactual audio. The decode
functions themselves are deterministic given `(flow_net(z), noise,
n_steps)` with no internal RNG or cross-frame state (verified in the
local pocket-tts copy: `lsd_decode`/`ot_decode`/`drifting_decode`/
`pointwise_decode`), and the script replicates the generation
interleaving (seed → per-frame randn·√temp → decode) so the replay is
exactly reproducible run-to-run on CPU. Bias direction of the resample
vs the realised counterfactual is unknown; a GPU replay would still
not be bit-exact (kernel float order). This is the price of the
CPU-only offline design and bounds every number it produces.

**Break 3 (minor): slice decode vs stopped-run decode.** Each slice
is Mimi-decoded standalone with a fresh state sized `(frames+2)*ratio`,
mirroring how a truly stopped run decodes its kept prefix. For a
causal decoder this equals the corresponding prefix of a longer
decode; for any non-causal element in the worker Mimi pin it would
not — the standalone choice is the counterfactual-faithful one and
costs up to 6 decodes per premature item.

Also replicated exactly: checkpoint flow overlay with EMA substitution
when the dump recorded `--weights ema` (tonight's dumps did), `n_bins`
from the checkpoint conditioner, `temp`/`n_steps` from the dump's
recorded effective config (defaults 0.3/1), natural-stop rule fixed at
threshold −1.0 / countdown 1 on exact logits (the dump's recorded
threshold is the silencing 1e9 and must not be reused). Checkpoint and
parent `model.safetensors` sha256 are checked against the dump
contract when recorded. CFG needs no replay: stored `z` is already
the CFG-combined row (hook asserts `[1,d]`).

## Worker inputs read (exact paths)

- Dumps (arg `EOSDUMP_DIR`): `~/upb-runtime/exp/nc1/EOSDUMP-S71-D3A3000/{pv11,pt11}`
  per `reviews/20261223_a2acoustic/READOUT_RUNBOOK_71.md` — reads
  `dump_index.jsonl`, `eos_traces.jsonl`, `eos_dump.json` (must be
  COMPLETE), `EOS_DUMP.json` (recorded evaluator arguments),
  `evaluator_output.head_silenced.json` (contract + effective config),
  `dump/NNNNN.npz` (`z`, `logit`). The dump `wav/` files are not read.
- Panel items (arg): `TFEOS-S66/items_gt_{pv,pt}.jsonl` (filename key,
  `end_min` for the Tend offset; IPA falls back to `dump_index`).
- lv60 snapshot (arg `MODEL_SNAPSHOT`, `ae45363b…`): `vocab.json` +
  weights, as in `freerun_decomp71b.py`.
- STIT (arg): `~/upb-runtime/stit/8b9631f/src`.
- D2 lock (arg `LOCK_JSON`): `lock.status`, `lock.threshold_p_complete`.
- Decode deps (resolved from the dump's own records, overridable by
  `--parent-model-dir/--checkpoint/--pocket-root/--phoneme-root`):
  parent `english24l` under `~/fable-upb-staging/regression/upb_native/`,
  checkpoint `~/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`,
  pocket root `/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts`,
  phoneme root `/home/gabriele/upb-remote-evacuation-20261129/upb-remote`
  (paths re-read from the dump records at runtime, not hardcoded).

Suggested tonight command (PT first, 3-item smoke before the panel):
`cpu.sh d3_oracle_offline.py ~/upb-runtime/exp/nc1/EOSDUMP-S71-D3A3000/pt11 <items_gt_pt> <lv60_ae45363b> ~/upb-runtime/stit/8b9631f/src <d2_lock.json> /tmp/d3_oracle_pt.json --threads 3 --max-items 3`
then the same without `--max-items`. The script must be synced to the
worker tree with its sha256 recorded before the run (coordinator).

## Outputs and branch rules (ROADMAP D3)

Per item: `stop_frame`, `fired`, `offset_frames` vs Tend_GT, slice
records at 0 / each Δ / cap (`p_complete`, `complete`, `clean`, bounds
tail, `fit_full`, `expected_missing`), `recovered_at_delta`,
`recovered_clean_at_delta`, type label. Aggregates: `R_oracle_by_delta`
(cumulative), `R_oracle_clean_by_delta`, `R_oracle_incl_cap_only`,
extension harm on complete-at-stop items, type counts. Mapping:

| computed label | ROADMAP type | reading |
|---|---|---|
| TYPE1_RECOVERABLE (±garble-tail flag) | Type 1 recoverable | clean prefix, suffix completes ≤ Δmax |
| TYPE1_CAP_ONLY | Type 1, slow | completes only by cap (>40f slack) |
| TYPE2_UNRECOVERABLE | Type 2 exposure | measured incomplete through cap, no garble evidence |
| TYPE3_GARBLE_SUSPECT | Type 3 garble | no speech at stop or cap `fit_full < -0.5` |
| COMPLETE_AT_STOP, offset<0 | Type 4 fast speech | complete, ahead of GT clock |
| NEVER_FIRED / ABSTAIN_AT_STOP / EMPTY_STOP | outside D3 strata | reported, excluded from R denominators |

Branch rules (apply to the *clean* rate as primary, raw as sensitivity;
denominators = measured-premature items): Type1 ≥ 50% by Δ≤40 → Tier-0
zero-param guard as mandatory control. R_oracle < 30% with Type2
dominating → exposure-bias route (retrofit cannot fix it). Type3
dominating → stop the AVP track. Type4 dominating the early stops →
stop the premature-stop track (rate calibration instead). Heuristic
cuts (`CLEAN_TAIL_MAX_S=0.8`, `GARBLE_FIT_FULL_MAX=-0.5`) are constants
in the script; every raw quantity is stored so labels can be remapped
without a rerun. This script covers the suppression direction only —
the pv forced-EOS direction and its collateral harm are a separate
read (extension harm here is the closest available proxy).

## Failure handling (all counted, none silent)

Preflight (exit 2 + `FAILED_PRECONDITION` JSON before any scoring):
missing inputs, dump not COMPLETE, lock not LOCKED, unresolved decode
deps, checkpoint/parent sha mismatch, import failure, z-width probe
failure, decode-stack probe failure (flow + Mimi + lv60 smoke on the
first dump). Per item: `missing_npz`, `npz_read_error:*`, `bad_dump_npz`,
`z_width_inconsistent`, `logit_trace_mismatch@i`, `missing_eos_trace`,
`flow_decode_error:*` mark the row invalid (excluded from aggregates,
counted in `reasons`); slice-level `no_speech` / `verify_abstain:*` /
`abstain_mapping` / `decode_error:*` abstain that slice only.

## Estimated CPU cost (unmeasured on worker)

Per item: ≤375 flow decodes + 1-6 Mimi whole-sequence decodes + 1-6
lv60 forwards. At `--threads 3`, rough estimate 10-40 s per premature
item, 3-10 s otherwise → ~15-45 min per 100-item panel. The `--max-items 3`
smoke exists to measure this before committing the panel run.

## NOT verified

- No decode run anywhere: PhonemeBatchTTS CPU load, checkpoint overlay
  strictness, flow/Mimi decode shapes and cost, and the z-width probe
  outcome on the real dumps are all unverified until the worker smoke.
- Worker pocket-tts pin decode functions assumed identical to the
  local copy read (deterministic, stateless); STIT pin `8b9631f` API
  assumed (`verify`/`measure`) — same caveat as the D2 note.
- `pt11` dump existence/shape taken from the task + runbook; the
  entry generator in the checkout only emits `pv11`.
- Noise-resample effect (Break 2) unmeasured: no CPU-vs-CUDA suffix
  comparison has been run; R_oracle must be quoted with this caveat.
- `latent_raw_assumed` branch (if a dump ever stores latents) is
  untested and its normalisation (raw vs normalised) unverifiable
  offline; the condition branch is the evidence-based default.
- Heuristic cuts (clean tail, garble fit) are judgement calls, not
  calibrated; Type2/Type3 split is the least certain label.
- Verified locally only: `py_compile`, torch-free import (torch
  blocked via `sys.modules`), pure helpers (stop-slice arithmetic,
  recovery, classification, aggregation, trace verification, panel
  joins) on synthetic data, and both fail-closed preflight exits
  (missing precondition, lock-not-locked). Smoke files in `$TMPDIR`
  (`d3_smoke.py`), not committed.
