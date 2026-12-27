# C — EOS residual-content + domain-shift verification (Mac-only, 2026-12-27)

Scope: verify tonight's numbers from local receipts, separate what domain
shift explains from what it does not, and specify at most two discriminating
LAN experiments (both CPU-only on existing captures, 0 GPU-h). Sources:
`reviews/20261226_night/DOMSHIFT_VERDICT.md` + `domshift_v1.json`,
`reviews/20261226_night/NIGHT_NOTES.md` (residual screen line),
`reviews/20261227_macwindow/RESIDUAL_HEAD_NOTES.md` (design + synthetic
verification), PLAN §13.36.

## Verified numbers

Domain-shift decisive control (protocol PASS, replica gates exact;
PT, speaker-disjoint, frozen RT-trained heads):

| train→test | mean AUC (6 broad contrasts) |
|---|---|
| RT→RT (Mimi latents, real speech) | 0.868 |
| RT→GENflow (native flow latents) | 0.446 (several contrasts inverted, CIs < 0.5) |
| RT→GENmimi (GEN audio re-encoded) | 0.511 (all contrasts chance) |
| GENflow→GENflow | 0.828 |
| GENmimi→GENmimi | 0.527 |
| GENflow→GENmimi / GENmimi→GENflow | 0.517 / 0.618 |

Diagonal renorm does not recover RT→GENflow. Domain classifier
RT-vs-GENflow frame .736 / utterance .827.
**H1 (acoustic realization) supported, H2 (normalization path) rejected as
primary** — for MIMI-LATENT broad-class probes at ±1-frame windows.

Residual-content screen (PT diagnostic run, worker receipt
`staging-step4/residual_pt_v1.json`, bootstrap 200; numbers via
NIGHT_NOTES, NOT re-read from the JSON on this Mac):
G1 FAIL on margins only — best plan L20|ridge primary matched AUC 1.000
(lo95 1.0) but Z|ridge ceiling 0.928 (margin 0.072 < 0.15); active
contrast margin 0.096 < 0.15 over eos_logit_raw. Diagnostic only
(dur_prior baseline absent). Arm-level values beyond these margins are
from the worker receipt, not re-read on this Mac.

## What domain shift does and does not explain

1. **Explains:** M3 REAL→GEN latent-probe collapse (.36–.43) and
   RT-trained latent verifier failure on generated audio. RT-space
   verification of generated content at frame level in Mimi latents is
   invalid; the flow-latent geometry is systematically misaligned
   (inversions), not just noisy.
2. **Does not explain:** the residual screen's margin failure. That run
   is teacher-forced/free-run captures in BACKBONE taps (L12/L20/Z):
   plan AUC 1.000 shows remaining-content information is present in
   TF taps; the failure is that Z (acoustic latent) is nearly as
   informative (0.928), so no plan *lift* is demonstrated. In TF, Z at
   frame t is conditioned on the ground-truth prefix — an acoustic
   ceiling inflated by teacher forcing, not a domain-shift artefact.
3. **Representation dependence (new tonight) — CORRECTED identity:**
   Tamil GEN readouts verify generated content at JOINT_CALIBRATED level
   using **wav2vec2-xlsr-53 SSL hidden layer 8** features (external
   recognizer frontend: `ta_probe_extract.py:7,242,346`) extracted from
   generated waveforms at frozen REAL thresholds (stop recall .880@100 →
   .991@500 vs FS0 .35–.37). That is *not* Pocket-TTS backbone L8/L12
   space; equating them was an error in the first draft of this note
   (Neon Q4 catch, coordinator-verified in source). What stands:
   generated waveforms realize phonetic identity decodably in SSL-frontend
   space while Mimi latents of generated audio are near-chance for broad
   classes (GENmimi→GENmimi .527) — with the anomaly caveat in (4).
   Whether Pocket FlowLM taps transfer REAL→GEN is untested (E2).
4. **GENmimi paradox (Neon Q4, open):** GENmimi→GENmimi .527 < GENmimi→
   GENflow .618 is anomalous for a pure representation reading — a probe
   trained on GENmimi scoring higher on GENflow than on GENmimi itself is
   the signature of a frame-lag/alignment defect in the GENmimi capture
   path (Mimi encode latency, ±1-frame window shift), not necessarily
   phonetic erasure. The H1 reading above is CONDITIONAL on a frame-lag
   sweep (−5..+5) and span-pooling check of the GENmimi cell (E2 Stage-0).

## Discriminating experiments for next LAN window (both 0 GPU-h, existing captures)

### E1 — Residual head in the deployment domain (free-run trained vs TF-carried)

- **Question:** does a plan lift over the Z ceiling exist in
  free-running generation, or was TF AUC 1.000 an artefact of
  teacher-forced acoustics?
- **Design:** existing FREECAP/pt free-run captures + EOSORACLE labels
  (pathset per domshift_v1.json inputs). Arms: (a) heads trained on
  free-run captures (speaker-disjoint split per residual screen
  union-find), evaluated on held-out free-run speakers; (b) TF-trained
  carried arm (best TF plan tap) evaluated on the same free-run test
  (G2b-form, proper free-run labels only). Same gates as the screen:
  matched AUC ≥ 0.80, lo95 ≥ 0.75, margin over best baseline (incl. Z
  ceiling **and dur_prior** — elapsed frames × text length expected
  remaining; Neon Q4 omission, now required) ≥ 0.15, active-contrast
  co-gate. Bootstrap ≥ 1000.
- **Decision:** (a) passes ⇒ plan readout exists in deployment domain,
  residual head viable as serving-side monitor (with NeuTTS-style FSM
  governance still separate). (a) fails with Z ≈ plan ⇒ remaining
  content is acoustics-bound from the backbone's own history; serving
  verification should be acoustic-verifier style (SSL-frontend pattern,
  Tamil), not a plan head. **(b) ≪ (a) on the same free-run test would
  indicate TF-specific leakage inflating the original screen** (sign
  corrected per Neon Q4; first draft had it inverted).
- **Cost:** CPU minutes–1 h on worker via cpu.sh; captures exist.

### E2 — Representation-space cross-domain ablation (same items, three spaces)

- **Stage-0 (before any space claim):** audit the GENmimi paradox —
  frame-lag sweep (−5..+5 frames) and phone-span pooling on the GENmimi
  cell. If a lag restores GENmimi→GENmimi ≫ .527, the domshift H1 reading
  is revised to a capture-alignment defect and E2 is re-scoped.
- **Question:** in which of three distinct spaces does REAL→GEN transfer
  hold — (i) Mimi codec latents (acoustic only), (ii) wav2vec2-xlsr SSL
  h8/h12 (the Tamil frontend; acoustic only), (iii) Pocket FlowLM L12
  taps (text/IPA-conditioned)?
- **Design:** PT phone-span broad-class probes, TFPROBE-M1 labels,
  speaker-disjoint, frozen thresholds. **Matched paths** (Neon Q4):
  native path (GENflow vs native FREECAP L12) and waveform-re-encoded
  path (GENmimi vs re-encoded L12 and SSL h8 on the same wavs) reported
  separately — space and path never pooled. **Text-leakage control for
  (iii):** wrong-plan (variant-a) generations; L12 AUC that survives a
  wrong plan reads acoustics, AUC that collapses reads the plan echo.
- **Decision:** SSL-space transfer (Tamil cell generalized) with latent
  collapse after lag correction ⇒ acoustic verifiers must live in SSL
  space; FlowLM-tap transfer only counts with the wrong-plan control
  passed. All-spaces collapse ⇒ GEN-domain training required everywhere.
- **Cost:** CPU only; all captures/labels already on worker
  (TFPROBE-M1/FREECAP per domshift inputs).

Explicitly not proposed: new residual-head architectures, serving
controllers, or NeuTTS-event heads — E1/E2 decide whether any of those
is worth building. Historical falsifiers respected: variant-(a)
wrong-plan generations are faithful to the wrong plan (deranged cells
≈0.50 expected, not a specificity failure); oracle suppression and
M3 word-level results stand as measured.

## NOT verified on this Mac

- Residual receipt JSON itself (worker `staging-step4/residual_pt_v1.json`)
  — numbers above are from NIGHT_NOTES transcription; re-read at LAN.
- Whether FREECAP free-run captures carry working oracle labels for
  E1's exact cell schema (domshift inputs suggest yes; census at LAN).
- ~~Tamil extractor frontend identity~~ RESOLVED 2026-12-27 evening:
  wav2vec2-xlsr-53 SSL (`ta_probe_extract.py:7,242,346`), not Pocket
  FlowLM taps. E2 tests the FlowLM space separately.
