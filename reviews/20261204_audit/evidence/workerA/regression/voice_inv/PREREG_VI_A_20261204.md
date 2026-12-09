# PREREG VI-A — where is the voice gate? (activation patching / interchange, generation only) — 2026-12-04

Written before any VI-A generation. Code: `via_gen.py`, readout `via_summary.py`, job `via_job.sh` (sha256 printed in
the job log). Worker A main lane.

## Question
H1KV-x (V1 supported, DID +.313 [.182, .442]): the Kabyle-acquired q / zˤ appear in host-language sentences mainly when
the voice prompt is Kabyle. Through which pathway of the adapted backbone does the voice prompt open (or keep closed)
the capability, at which layers, and can a fixed latent intervention open it with the host timbre?

## System, items
- Candidate = Mixed23 + K1 delta (step 4000, in memory) + KR2 realigned encoder, host language tag, seed 11.
- Every text of the sub2x2 pairs of `reuse_h1kv/items_x.json` (U2 set). Pair usability, cell judgement (calibrated
  Kabyle L12 probe > 0 at the pair's phone index; edited = hit, control = false alarm), d = hit − fa and the unit
  bootstrap (2000, seed 0) are those of `reuse_h1kv/h1kv_summary.py` (copied unchanged).
- Prompts: host prompt and the pair's Kabyle prompt cropped to their COMMON length (≤ 5 s) so that voice positions
  correspond one to one. References are regenerated under this cropping.

## Mechanism and conditions
Pocket prefill = [bos, voice (Tv), text (n_seg), bos_latent] → per-layer KV cache read by every generated frame. A
pre-hook replaces, in the prefill only and in the conditional row only, the INPUT of layer j at chosen positions (=
that layer's K/V there). Sources: prefill recordings of the same text (candidate host voice / Kabyle voice; floor
backbone = Mixed23 without delta, same KR2 encoder, Kabyle / host voice). Windows w1 0-5, w2 6-11, w3 12-17, w4 18-23.

| condition | patch |
|---|---|
| R_host / R_kab | none (references) |
| T_all | text positions ← Kabyle-voice run, every layer |
| RT_all | RECIPROCAL (co-review V2): run with the KABYLE voice; text positions ← host-voice run, every layer |
| RV_all | RECIPROCAL: run with the Kabyle voice; voice positions ← host run every layer, text pinned to the Kabyle run |
| T_w1..4 | text ← Kabyle in the window, pinned to host elsewhere |
| V_all | voice positions ← Kabyle every layer; text pinned to host every layer |
| V_w1..4 | voice ← Kabyle in the window, host elsewhere; text pinned to host |
| T_floorK / T_floorH | text ← floor-backbone run with Kabyle / host voice, every layer |
| T_mark / T_wrong | marked segment ±1 / a 3-segment window whose centre is ≥ 4 segments from every marked segment ← Kabyle, every layer |
| T_rand | text ← host + Gaussian noise with the per-position, per-layer norm of (Kabyle − host) |
| D_mark1 / D_mark2 / D_all | text at the marked window (α 1, 2) / every text position (α 1) ← host + α · mean(Kabyle − host), mean over all text positions of the OTHER unit fold (2-fold cross-fitting, fold = crc32(unit) % 2) |

Priority order (budget 4200 s from job start; what is not generated is listed): R_host R_kab T_all V_all RT_all RV_all T_w1-4 V_w1-4
T_floorK T_floorH T_mark T_wrong T_rand D_mark1 D_mark2 D_all. Smoke-only NOOP (host values pinned everywhere) must
reproduce R_host exactly (verified on CPU; on the GPU recorded, not fatal).

## Quantities
E(c) = d(c) − d(R_host) on the pairs complete in every non-marked condition; recovery(c) = E(c) / E(R_kab) (undefined
in a resample with E(R_kab) ≤ .05). Marked-window conditions on their own complete-pair set. "Holds" = point ≥ .15
and lower 95 % > 0. voice_cos (log-mel statistic vs the host real recording) reported per condition, descriptive.

## Readings (fixed now)
- P0: E(R_kab) holds, else everything INCONCLUSIVE. MIN 15 complete pairs.
- TEXT-PATHWAY: E(T_all) holds and recovery ≥ .5. DIRECT-VOICE-PATHWAY: E(V_all) holds and recovery ≥ .5. Neither →
  "needs both / non-additive".
- Per family: LOCALISED in window W if exactly one window holds and its E ≥ .5 · E(all-layer); several windows → listed;
  DISTRIBUTED if the all-layer patch holds and no window does.
- RECIPROCAL (per pathway): d(R_kab) − d(RT_all) (text) / d(R_kab) − d(RV_all) (voice) holds → host-voice states in that
  pathway close the gate in the Kabyle-voice run. A pathway is called NECESSARY AND SUFFICIENT only if both its forward
  (T_all / V_all) and reciprocal reading hold.
- SPECIFIC: E(T_all) − E(T_rand) holds (else "not shown specific": a generic perturbation).
- FLOOR-SIGNAL: E(T_floorK) − E(T_floorH) holds (the floor's Kabyle-voice text states also open the gate → the key is a
  generic "Kabyle voice" signal, not something only the adapted model computes).
- LOCAL: E(T_mark) holds and E(T_mark) − E(T_wrong) holds; NON-LOCAL: T_mark holds without beating T_wrong.
- STEERABLE: E(D_mark1) or E(D_mark2) holds; "with host timbre kept" only if its voice_cos is ≥ R_host's − .005.

## Rule for training arm FZ (B2), fixed now
Windows (either family) whose single-window patch holds, ranked by E, at most 2 → their layers are FROZEN (no LoRA) in
FZ; if none holds (or VI-A is inconclusive) → fallback: layers 0-5 frozen (inventory idea 10, "keep the early
voice-sensitive layers frozen"). Written to `regression/night/VI_A_layers.json`.

## Co-review integration (2026-12-04, before generation)
Added reciprocal swaps (host → donor). Self-patch = NOOP (exact identity verified on CPU: max |Δwave| = 0.0). Same-noise
common history: every run uses seed 11 and the patch is prefill-only, so patched and reference runs share the noise
stream; effects are mediated by the prefill K/V and then by the generated history (not split further here). Base-weight
control = T_floorK / T_floorH. NOT included (follow-up once a band is implicated): selective restoration of the BASE
attention vs MLP weights in that band.

## Limits
Kabyle probes validated on Kabyle speech only (host-language readings exploratory); one seed; the common-length
cropping changes the references from H1KV-x; no speaker-verification model (voice_cos is a coarse proxy); no listening.
Patching K/V answers "which states carry the gate", not "which parameters create it".

## Amendment A2 (2026-12-04 evening, after the first run)

The first run (night/VI_A.*) is INCONCLUSIVE: the generation budget of 4200 s was reached, leaving 13 complete pairs for
the layer windows and none for T_rand or D_mark1/D_mark2/D_all. It is preserved unchanged.

VI-A2 reruns the identical design (same via_gen.py, items, conditions, priority order, readout and rules) with only the
generation budget raised to 14400 s. Outputs: night/VI_A2.*.

Descriptive fact from the first run, not a verdict: marked-window text-state patching had no effect (T_mark −.010
[−.069, .055]), while the whole Kabyle prompt gave +.255 [.163, .355].
