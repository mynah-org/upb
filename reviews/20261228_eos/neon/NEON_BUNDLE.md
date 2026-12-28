You are an independent scientific co-investigator. Review the EOS/temporal-generation problem of UPB (a compact multilingual TTS backbone, Pocket-TTS derived, causal single-stream transformer over Mimi codec latents at 12.5 fps, IPA prefix conditioning).
Confirm in your first line: END OF INPUT marker seen and file count.
Classify measured facts vs hypotheses. End with a clear verdict per candidate.
Do NOT ask to edit/execute anything. Read-only critique only.

KEY MEASURED FACTS (from receipts, included below):
- Residual-content readout trained on free-run-distribution states: matched AUC 0.835 = raw EOS logit baseline (margin 0.0); G1 FAIL. TF-carried version: 0.639. So completion signal exists in free-run states but is carried by the existing EOS tap; TF-trained readouts do not transfer.
- EOS behaviour is completion-sensitive (FREEZE50 shifts firing exactly 50 frames; RATE_SLOW fires at manipulated completion; TRUNC_ONLY suppresses firing despite silence) — timer-pure and simple progress x silence rejected in tested forms.
- Voice-prompt rhythm does not transfer (rate prompt->gen r=-0.19, n=12 descriptive) while F0 register does (r=0.82); training decorrelates prompt content from target by design.
- Codec frame rate 12.5 fps: most phones <=1 frame.

CANDIDATE FAMILIES TO CRITIQUE (rank by expected information per GPU-hour, identify confounders/leakage/identifiability):
1. Jointly learned progress+on-track auxiliary supervision WITH backbone adaptation (not frozen heads).
2. Lightweight recurrent temporal state integrated into generation.
3. Monotonic soft-alignment / segment-event supervision (word/syllable START-END-DUR events learned natively, NeuTTS-inspired ideas-only).
4. Explicit boundary/event prediction coupled to acoustic generation.
5. Factorised linguistic-completion vs acoustic-ending decisions (separate heads/conditions for 'content complete' vs 'acoustic tail finished'), possibly with serving FSM using acoustic verification.
6. Any materially different mechanism you propose.
For each: what would falsify it cheaply, what is the minimal LAN experiment, dominant confounder, risk to retention during future acquisitions.
Also critique: is EOS-tap-carries-completion evidence strong enough to abandon readout approaches entirely? What single experiment most distinguishes 'backbone reorganises around induced progress loss' from 'another probe that re-reads existing signal'?


### NIGHT2_RECEIPT (reviews/20261227_night2/NIGHT2_RECEIPT.md)
# Night 2026-12-27→28 LAN receipt (coordinator, dgx1 only)

Budget guard snapshot 2026-12-27T23:23Z: **230.23 / 380 GPU-h used,
149.77 remaining** (pre-night 228.153; night spend ≈2.08 GPU-h).
DGX2 untouched (Pocket Duplex). STIT pin unchanged (8b9631f).

## Deliverables (Mac, date 2026-12-27)

- `~/Downloads/UPB_listening_20261227.zip` sha256
  4e8429d0f60e635c605c974db0ee7bbcb8b1d37993fa47ca3e55b7b71eae7f52 +
  extracted `index.html`: 96 rows, 12 languages (SW/XH/YO added,
  licence-clean FLEURS/mls23clean), D3b@3000-R1 identity, QA ALL_OK,
  245 emitted players (Contents count corrected), uncalibrated
  recogniser/ASR details gated to Research/Advanced (generator fix
  40a58b50; independent review PASS-WITH-NOTES, fixes applied).
  One challenge row: xh altB prompt QC-FAIL (near-silent source,
  player excluded by design, generation still scored).
- `~/Downloads/UPB_project_overview_20261227_final.pdf` 8 pp sha256
  5f3eb4aaa73df58e44eca6b1d5c7404fc0f6680fc25a0ea31ce3f3f84c88846c
  (gallery stats refreshed 9→12 languages; pages visually checked).
  Preserved: …_final_9lang.pdf (0f2f4c52…), …_20261227.pdf (bb8b8d4a…),
  …_v3rev_final.pdf.

## Scientific verdicts (separate axes)

- **PLAST step-size screen (CONFIRMED, S74-04):** L4@250 does not
  dominate L3@500 (ES S11 0.0922>0.0881, DE S11 0.1120>0.1060, ES S23
  0.0930≈0.0922, DE S23 0.1123>0.0978). EMA-space interp (L4I PERs
  ES 0.0945/0.0966, DE 0.1049/0.1062) does not beat L3@500. L3 stays
  the adoptable arm; L4-LRA not adopted.
- **Residual-content head, free-run domain (CONFIRMED, S74-05):**
  FREECAP27 screen G1 FAIL preregistered form: best plan arm
  (EOS-tap ridge) matched AUC 0.835 = raw EOS-logit baseline
  (margin 0.0), lo95 0.724<0.75, active 0.746<0.80. Completion
  signal in free-running states is carried by the existing EOS
  tap; no separate readout lifts over it. No controller claim.
- **KAVEL ejectives (CONFIRMED scoped, S74-07):** Georgian panel,
  parent FS0 EJ lab rates 0.29–0.40 → D500 0.63/0.94/0.83,
  D1000 0.83/0.81/0.75 (seeds 11/23/47); paired bootstrap labial
  EJ deltas exclude 0 (Manski@1.0 excludes 0 only seed 23).
  Velar EJ unestablished (n=17 paired; CIs include 0; D500 point
  estimates negative on 2/3 seeds, D1000 ≥0). Overall lab+vel
  verdict: D500 1/3 PASS, D1000 3/3 PASS. Claim: labial ejective
  trait acquired economically (≤500 steps); velar ejective and
  cross-host composition NOT established.
- **Gate1 Tamil retention (BLOCKED, S74-06):** GEN failed closed
  on contract (training_source_identity NOT_RECORDED for
  SEQSTEP5A2AR-S23@500; 0 wavs). AR retention vs parent 0.2648
  remains unmeasured; no gate bypass attempted.
- **A0 Tamil/Hindi-conditioning (INCONCLUSIVE-small):** both arms
  PASS generations; SSL multiclass cells all skipped-small
  (GEN retroflex tokens below min_n per cell). Descriptive only.
- **Hindi retroflex probe v2:** extraction-3 COMPLETE (12,218
  tokens); per-cell retroflex counts below min_n=20 → cells
  skipped; pooled descriptive only. Not lockable on this donor.

## Operational incidents (recovered, evidence kept)

- Interp GEN entries completed (rc 0, 100 wavs each) but wrapper
  marked INCONCLUSIVE, blocking SCORE; scoring recovered by
  stage-retry with correct {run_dir} substitution (all rc 0).
  Root cause class: wrapper expectation vs producer status —
  pipeline finding S74-03 family, worker redeploy still owed.
- Queue keeper had expired silently at night start; restarted by
  cron after first qadd; admission verified directly.

## Addendum (second tranche, 2026-12-28 02:10 CET)

- **Internal diagnostics pack built** (CPU only, canonical generator):
  `~/Downloads/UPB_diagnostics_internal_20261227.zip` sha256
  1378a490dd0f3a3cd31da1591b9e52811cc26e5663496ea441aebadb099c57b9 —
  12 rows (10 AR from base pool + EXPVAR pvLo/pvHi pair, same target/
  reference/IPA/seed), fresh diagnostics merged. Descriptive EXPVAR
  read (n=1 pair, no claim): generated F0 median follows the prompt
  direction (pvLo 142.9 Hz vs pvHi 175.8 Hz; reference 158.4) but
  compressed; speaking rate converges (~3.25 w/s both) and pause
  counts do not transfer from prompt (1–2) toward reference (4).
- **G2b TF→free diagnostic (S74-08): FAIL.** TF-carried EOS-ridge
  matched AUC 0.639 < 0.75 (lo95 0.486) vs free-run-trained 0.835.
  Teacher-forced readouts do not carry to free-running states.
- **KAVEL v1+v2 combined (219 sentences, vel/EJ paired n=34):**
  labial EJ deltas +0.49/+0.51/+0.37 (CI exclude 0, all seeds;
  Manski@1.0 still includes 0); velar EJ deltas +0.09/+0.15/−0.06
  (CI and Manski include 0) — velar ejective remains unestablished
  at doubled n. Overall lab+vel verdict FAIL/PASS/FAIL per seed.
  Panel v2 exhausted the velar-EJ donor supply (99 new sentences).
- **Gate1 identity recovery (corrects S74-06 first reading):** the
  checkpoint identity WAS recorded (config.sources hashes). The
  violation was an eval-bundle mismatch: parent A2AR@500 trained
  with upbn/encoder e01aa348 (bundle e58f996…), donor TAMIL1@500
  with 0c97d8cf (bundle b43db463…). R2 (parent side, e58) COMPLETE
  with all contract checks PASS: AR PER 0.2798 (n=60, hit_max
  0.017, valid). Two clone defects were caught and corrected en
  route: (i) R1 kept positional rev b43db463 overriding the env;
  (ii) the original clone's checkpoint substitution silently
  failed, so the first "Gate1" measurement was the parent side —
  donor/FS0 sides re-queued as R4 with bundle b43db463 in both
  env and positional slot. R4 (donor TAMIL1@500 + FS0, bundle
  b43db463 both slots) then COMPLETED all contract checks PASS
  (60 wavs each; scoring recovered by stage-retry after the
  wrapper marked GENs INCONCLUSIVE on complete artifacts).
  **R-AR verdict (preregistered form): FAIL on the aggregate leg.**
  Median paired ΔPER (donor−parent, n=60 paired) = 0.0000 ≤ +.010
  PASS; aggregate Δ = +0.0033 (donor 0.2832 vs parent 0.2798) > 0
  FAIL; FS0 sanity median −0.0125 / aggregate −0.0097 (pool alone
  does not explain damage; if anything FS0 improves on parent).
  All arms valid, hit_max 0. Reading: no material AR degradation
  is detectable, but the conjunctive preregistered gate is not
  met, so retention is NOT claimed PASS. TAMIL1 remains
  research-only; the aggregate leg would need a larger paired
  panel to resolve ±0.003.

## NOT verified

- Human listening of new SW/XH/YO rows (no ratings invented).
- KAVEL velar cell enlarged panel (n=17); Manski@1.0 lab excludes
  zero only seed 23.
- Expressive-fidelity controlled pair (EXPVAR generated; internal
  diagnostics pack not rebuilt this night).
- E1 arm (b) TF-carried residual transfer (screen ran arm (a)
  free-run captures; G2b diagnostic not run).
- dgx2 code sync (Pocket Duplex reservation; deployment pending).



### EOS_DOMAINSHIFT_NOTES (reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md)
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



### NEUTTS_AUDIT (reviews/20261223_mac_research/NEUTTS_AUDIT.md)
# NeuTTS Mini 1 — source audit (public sources only)

- **Subject:** `neuphonic/neutts-mini-1` (NeuTTS Mini 1), **not** NeuTTS-Air, NeuTTS-Nano or NeuTTS-2E.
- **Audited revision:** `neuphonic/neutts` @ `main` = `4041ce56190932e061ba9103e3175ddc9f29e868` (2026-12-22, "NeuTTS Open License v1.1 (#139)"), fetched 2026-12-23.
- **Method:** HF model-card page + individual raw source files fetched over HTTP (`raw.githubusercontent.com`, HF raw was access-gated) and read in full where load-bearing. No weights, no dataset, no clone of the large runtime tree, no local execution of NeuTTS code.
- **Labels:** `MEASURED-from-code` = read directly in the cited file at the audited revision. `INFERENCE` = conclusion drawn from measured code/docs, not directly stated. `NOT-VERIFIED` = listed in the closing list (mostly values inside the gated GGUF files).

## Sources actually read

| Source | URL / path in repo |
|---|---|
| HF model card | https://huggingface.co/neuphonic/neutts-mini-1 |
| Repo README, licence text, third-party notices | https://github.com/neuphonic/neutts/blob/main/README.md · `LICENSE` · `THIRD_PARTY_NOTICES.md` · `runtime/THIRD_PARTY_NOTICES.md` |
| Training doc (Air only, see Q6) | `TRAINING.md`, `examples/finetune.py` |
| Python Mini wrapper | `neutts/neutts_mini.py`, `neutts/__init__.py`, `tests/test_neutts_mini.py` (grep) |
| Python Air/Nano/2E wrapper (contrast only) | `neutts/neutts.py`, `neutts/phonemizers.py` |
| C API | `runtime/include/neutts.h`, `runtime/src/neutts.cpp` (normalise + synthesise entry points) |
| Engine glue | `runtime/src/engine/neutts_mini.{h,cpp}` (`make_request`, `word_texts`, `fill_result`, `Streamer`, `split_sentences`, `lead_cut`) |
| Backbone + flow head + event grammar | `runtime/src/runtime/models/minitts/minitts.{h,cpp}` (`Model`, `FlowHead`, `Grammar`, `parse_stream`, `Generator::run`, `Generator::text_attention`, `make_prompt`, `text_ids`) |
| Audio decoder | `runtime/src/runtime/models/minitts/minidec.{h,cpp}` (`Decoder`, `latent_in`, `transformer`, `seanet`) |
| Voice encoder + voice creation / alignment | `runtime/src/runtime/models/minitts/voice_encoder.cpp`, `voice_make.cpp` (`attention_spans`, `word_path`, `timing_stream`, `make_voice`) |
| Text front-ends (ja/zh) | `runtime/src/runtime/text/src/frontend/ja_frontend.cpp`, `zh_frontend.cpp`, `zh_g2p.cpp`; normaliser registry in `runtime/src/neutts.cpp:95-108` (`make_normaliser`) |

No paper or technical blog for Mini 1 was linked from the HF card or README that documents the architecture; the card links only the demo, the GitHub repo and PyPI. **NOT-VERIFIED:** any paper-level description (training data, losses, ablation) — none was found in the linked public sources.

---

## Q1. Architecture of Mini 1 specifically

**MEASURED-from-code / card:**

- **Separate product, separate runtime.** The public Python class is `NeuTTSMini` (`neutts/neutts_mini.py`), a thin `ctypes` wrapper over a custom C++ ggml runtime; it needs no PyTorch and no GPU. The older `NeuTTS` class in `neutts/neutts.py` (Air/Nano/2E) explicitly refuses Mini repos ("runs on its own runtime: use NeuTTSMini instead", `neutts.py:139-140`) and uses PyTorch/llama.cpp + NeuCodec + eSpeak phonemizer — none of that is Mini 1. `THIRD_PARTY_NOTICES.md` states the same split: "NeuTTS Mini 1 doesn't use it [eSpeak NG]".
- **Two GGUF files, custom architectures.** `general.architecture == "minitts"` (backbone, `minitts.cpp:Model::Model`) and `== "minidec"` (decoder, `minidec.cpp:Decoder::Decoder`); HF card lists `neutts-backbone-q8_0.gguf` (54.1 MB) + `neutts-decoder-q8_0.gguf` (24.5 MB), plus `neutts-voice-encoder-q8_0.gguf` (49.2 MB, cloning only) and optional CoreML `.mlmodelc` bundles. HF tag: `Architecture: minitts`.
- **Parameter count (card):** speech model "about 37M parameters", audio decoder "about 10.7M parameters"; HF sidebar "37M params". README table: Mini 1 "~37M" with the footnote "Parameters are for the speech model, without the part that turns its output into sound", and the performance note "Measured with an earlier 16M audio decoder; the released 10M decoder is smaller". **NOT-VERIFIED:** exact per-module counts — the GGUF `config.json`/headers are behind the HF gate (raw fetch returned "Access to model … is restricted"), so layer counts, widths and settings read from the GGUF at load time (`hp.*` / `settings.*` in `minitts.cpp:140-170`) could not be read here. Header defaults in `minitts.h` (`tok_vocab=4000, xdim=96, d=512, layers=9, heads=8, z_dim=128, max_frames_cap=375, steps=8, temp=0.4, text=1.0, voice=0.5`) are overwritten from the GGUF when present and must **not** be quoted as the released Mini 1 values.
- **Backbone:** a causal transformer operates over a mixed sequence (`Branch::append`, `Generator::run`): token embeddings (`emb.weight`, table size `table_size`) for text/event/language ids, a continuous projection `inp.weight` for frame vectors (`xdim`-dim), a learned `bos` vector, RoPE positions, and an output projection `zproj.weight` to a `z_dim` latent handed to the head. Blocks are executed via a *schedule* that may loop a slice of layers (`loop.a/b/n/use/mode/gate`, `minitts.cpp:190-215`) — whether the released GGUF enables looping is **NOT-VERIFIED** (loader supports both).
- **Two heads on the backbone state `z` (`FlowHead`, `minitts.cpp:1182-1300`):**
  1. *Event head:* one linear map `ev.weight` produces logits over the whole event vocabulary (`NE` classes, see Q3) for both the guided state `zg` and the conditional state `zc`.
  2. *Frame head (flow):* an MLP stack (`head_depth` blocks, AdaLN-style scale/shift from `cond(zg)+time_emb`) integrates a noise vector `eps * sqrt(temp)` over `settings.steps` Euler steps (`x += v/steps`) to produce one continuous frame vector per step. `time_emb` is a per-flow-step embedding built from `head.times.*` frequencies/MLP.
- **Guidance branches:** generation keeps up to three KV-cache branches — conditional `c_`, voice `v_`, text-only `t_` — whose latents are linearly combined in `guide()`: `zg = zt + text*(zc-zt) + voice*(zc-zv)` (scales from GGUF `settings.text/voice`). Branches are optional (`use_t = text != 1.0`, `use_v = voice != 0.0`). What each branch's prompt contains is in `Generator::run` (`head_c/head_v/head_t` construction); the exact branch semantics beyond "conditional / voice-conditioned / text-free" are **INFERENCE** from that construction.
- **Prompt / conditioning (MEASURED):** `make_prompt` (`minitts.cpp:452-485`) builds `prefix = {lang0+lang_index, timestamps}` (a language token + a timestamps token, both from the GGUF id layout), then text ids for **voice-transcript units followed by target units**, then a BOS element; the voice's own frame/event stream is appended in prefill (`stream_elems`). So conditioning = language id + "timestamps on" + (reference transcript text + its timed frame stream) + target text. Built-in voices ship as `.mtv` files (transcripts in `neutts/voices/voices.json`); cloned voices are created with the separate voice encoder (below).
- **Frame space:** backbone frames are continuous vectors of dim `xdim` (96 in the header default, GGUF value NOT-VERIFIED), related to a 512-dim latent `y` by learned linear maps `frames.down_t/up_t` (+ mean/scale, `Generator::x_of_y/y_of_x`, `output_y` applies an optional `post` rescale `post_a/post_b`). One frame = 0.08 s (`F = 0.08` in `minitts.h`), i.e. 12.5 fps.
- **Audio decoder (`Decoder`, `minidec.{h,cpp}`):** `latent_in` maps each 512-dim `y` through two linear projections (`latent.winv`, `latent.w_rvq`) + norm stats to the decoder input; a transformer stack (`tf.*` layers, windowed attention `minidec.window`, RoPE) runs over frames, then a SEANET-style convolutional upsampler (transposed-conv stages `st*.up` with Snake activations and dilated residual convs, `conv0/out.conv`) synthesises the waveform. `samples_per_frame`/`sample_rate` come from the GGUF (header defaults 1920 @ 24000 = exactly the 0.08 s frame). Streaming decode is chunked with cached conv/attention state (`Decoder::State`). **INFERENCE:** since no codebook lookup exists on this path, the released decoder consumes *continuous* latents, not discrete RVQ tokens — consistent with `THIRD_PARTY_NOTICES.md`: the decoder file "holds the two quantiser output projections of Qwen3-TTS's 12 Hz speech tokenizer, unchanged, and an inverse computed from them" (Apache-2.0 parts, see Q6).
- **Voice encoder (cloning only):** `voice_encoder.cpp` is a SEANET-style conv encoder + transformer (`voiceenc.*` GGUF) producing 512-dim frames `y` from PCM; per `THIRD_PARTY_NOTICES.md` it *is* Qwen3-TTS-Tokenizer-12Hz's encoder, quantised to 8-bit, wholly Apache-2.0. Voice creation then aligns the transcript to those frames (Q4) and stores `y` + the event stream in the `.mtv` file.
- **Output:** mono 24 kHz float PCM (HF card + `NeuTTSMini.sample_rate = 24000`).

**INFERENCE (summary):** Mini 1 = ~37M causal-transformer backbone emitting, frame-by-frame, (a) a continuous latent frame via a small flow head and (b) symbolic timing events via a linear event head, decoded by a ~10.7M continuous-latent vocoder derived from Qwen3-TTS's 12 Hz tokenizer decoder. It is a different design point from Air/Nano (discrete NeuCodec tokens + LLM), despite sharing the family name and the 24 kHz output.

---

## Q2. Phonetic representation fed to the model

**MEASURED-from-code:**

- **Input is plain orthographic text, not IPA/phonemes.** Public APIs take UTF-8 text + ISO language (`runtime/include/neutts.h`; `NeuTTSMini.infer(text, speaker, language)`). The C layer rejects SSML-style pronunciation markup outright: `normalise()` in `runtime/src/neutts.cpp:160-164` fails on `"<phoneme"` substrings with "typed pronunciations (<phoneme:...>) aren't supported: write the word as it sounds". eSpeak/IPA phonemization exists in this repo only in `phonemizers.py` for the Air/Nano PyTorch path.
- **Stage 1 — text normalisation (per language).** `make_normaliser` (`neutts.cpp:95-115`) selects a compiled normaliser for en (en-GB/en-US), fr, de, es, pt, ko, zh, ja, and a "light" registry normaliser for it. These write numbers, dates, times, prices and symbols out in words (HF card "Plain text in"); `neutts_normalise()` exposes the result for checking.
- **Stage 2 — word units.** `whitespace_units()` (`minitts.cpp:355-375`) splits the normalised text on Unicode whitespace; `quote_map()` first folds curly quotes to ASCII. Units are the atoms for word timings (Q3) and for the `text_unit` marker below. A unit with no letter/number codepoint is *nonspeech* (`is_nonspeech`, `minitts.cpp:377-383`).
- **Stage 3 — subword tokenisation.** `text_ids()` (`minitts.cpp:413-423`) encodes each unit with a SentencePiece **Unigram** tokenizer (`m.spm`, `neurun::UnigramTokenizer`, adapted from SentencePiece per `runtime/THIRD_PARTY_NOTICES.md`), offset by +1, and inserts the special `text_unit` id at each *word-group head* (`group_heads`: first unit, and first speech unit after leading nonspeech). Nonspeech units are thereby glued to the preceding speech word — this is both the model's word-boundary signal in the prompt and the grouping used to return word texts (`word_texts` in `engine.cpp:209-225`). Korean Hangul may be decomposed to Private-Use triples (`hangul_to_pua`) if the GGUF flag `hangul_pua` is set — **NOT-VERIFIED** for the released file.
- **Per-language reading conversion before tokenisation (the only "phonetic" layers):**
  - **Japanese:** OpenJTalk/MeCab frontend (`runtime/src/runtime/text/src/frontend/ja_frontend.cpp`): `njd_set_pronunciation` gives the reading, katakana is folded to hiragana (`Kata2Hira`), devoicing markers stripped; `JaFrontend::Units()` returns one kana unit per word — these units (not kanji orthography) are what the engine times and returns as word text. Open JTalk dictionary ships separately (107 MB, BSD-3).
  - **Chinese:** `zh::G2p` (`zh_frontend.cpp` → `zh_g2p.cpp`, a port of jieba segmentation + pypinyin) converts Han text to pinyin with tone numbers; docs state word text comes back as e.g. `wo3`.
  - **All other languages (en/fr/de/es/pt/it/ko):** after normalisation the model reads **spelled-out orthographic words** tokenised by the Unigram model. No G2P/IPA conversion exists in the Mini path for them.
- **The `n_ipa` curiosity (MEASURED, important not to over-read):** the GGUF loader reads an optional `ids.n_ipa` and checks the embedding-table layout `ev0 + NE + n_ipa == table` (`minitts.cpp:153-157`). In all inference code read, `n_ipa` is never used again — no IPA ids are ever constructed or fed. Whether the released backbone's table reserves rows for IPA symbols (e.g. an auxiliary training input) is **NOT-VERIFIED**; from public inference code, **IPA is not an input to Mini 1 at inference**.

**Verdict for Q2:** fed representation = normalised orthographic text (word-group-marked Unigram subwords), except zh→pinyin-with-tones and ja→hiragana readings. Word boundaries = whitespace units after normalisation, regrouped so punctuation-only units attach to the preceding word.

---

## Q3. Word timings: exactly how they are produced

**MEASURED-from-code.** This is the centre of the design: word timings are **model-generated symbolic events interleaved with the acoustic frames during generation** — not a post-hoc forced aligner over the output waveform, and not a separate duration-predictor network.

### The event stream

Compile-time constants (`runtime/src/runtime/models/minitts/minitts.h:26-27`):

```
FRAME = 0, EOS = 1, START0 = 2, END0 = 6, DUR0 = 10, STEPS = 4, DUR_MAX = 100, NE = DUR0+DUR_MAX+1 (=111)
F = 0.08 s (frame), RES = 0.02 s (sub-frame resolution)
```

- Event ids are classes of the linear event head, embedded at offset `hp.ev0` in the backbone table. In the stored stream, a frame is the sentinel `-1`; event tokens are `>= 0`.
- A word unit on the time axis = `time(frames, o) = frames*F + o*RES`, with sub-frame offset `o ∈ 0..3` (`START0+o` / `END0+o`) — so boundaries are


### NEUTTS_DEEPENING (reviews/20261223_mac_research/NEUTTS_DEEPENING.md)
# NeuTTS Mini 1 — deepening audit (public sources only, ideas only)

- **Subject:** `neuphonic/neutts-mini-1` (NeuTTS Mini 1) only. This note deepens
  `NEUTTS_AUDIT.md` in the same directory; it does not repeat that audit's
  architecture, frontend or licence sections except where a number or claim
  changes (flagged as a correction).
- **Audited revision:** `neuphonic/neutts` @ `main` =
  `4041ce56190932e061ba9103e3175ddc9f29e868` (verified live via the GitHub
  commits API on 2026-12-23; same revision as the prior audit).
- **Method:** raw source files fetched over HTTPS from
  `raw.githubusercontent.com` and read in full where load-bearing; HF model
  card, the Neuphonic NeuTTS Mini 1 launch blog and the NeuDecide blog post
  read over HTTP; web search for Neuphonic/NeuDecide technical material. No
  weights, no dataset, no clone of the large runtime tree, no execution of
  NeuTTS code.
- **Labels:** `MEASURED-from-code` = read directly in the cited file at the
  audited revision. `MEASURED-from-blog` = stated in a cited public post.
  `INFERENCE` = conclusion from measured code (reachability, training
  reconstruction). `NOT-VERIFIED` = only listed in the closing list (mostly
  values inside the gated GGUF files).
- **Licence posture:** ideas only. NeuTTS Mini 1 is under the NeuTTS Open
  License 1.1 (see prior audit Q6). This note describes mechanisms with
  citations; it contains no code or weight adoption content.

## Sources actually read for this note

| Source | Path / URL |
|---|---|
| Backbone, heads, grammar, generator | `runtime/src/runtime/models/minitts/minitts.{h,cpp}` |
| Voice creation / alignment | `runtime/src/runtime/models/minitts/voice_make.cpp` |
| Engine glue (requests, streamer, sentences) | `runtime/src/engine/neutts_mini.{h,cpp}` |
| C API surface | `runtime/include/neutts.h`, `runtime/src/neutts_c.cpp` (cut-short path) |
| Python wrapper (stats/word surface only) | `neutts/neutts_mini.py` |
| Launch blog | https://www.neuphonic.com/blog/introducing-neutts-mini-1 |
| NeuDecide blog + search results | https://www.neuphonic.com/blog/neudecide · https://github.com/neuphonic/neudecide · https://huggingface.co/neuphonic/neudecide |

Constants used throughout (`minitts.h:22`): `FRAME=0, EOS=1, START0=2, END0=6,
DUR0=10, STEPS=4, DUR_MAX=100, NE=111`; `F=0.08` s/frame, `RES=0.02` s
resolution (`minitts.h:23`). Event classes are rows `hp.ev0 .. hp.ev0+NE-1` of
the embedding table; in stored streams a frame is `-1` and events are `>= 0`.

---

## 1. Event/frame interleaving mechanics

### 1.1 Exact step order in `Generator::run`

**MEASURED-from-code** (`runtime/src/runtime/models/minitts/minitts.cpp`,
`Generator::run` at line 2141; generation loop at lines 2813-2895):

Prefill first (conditional/voice/text branches over prompt + voice stream,
lines 2141-2811, summarised in prior audit Q1/Q4), including the optional
reference-gap prologue (§2.3). Then optional leading pause frames
(`pause_el`, lines 2808-2815): each is appended to `res.x` as the constant
`pause_` stand-in frame and to `res.stream` as `-1`, increments the frame
counter `nfr`, and consumes one `eps` and one `q` draw whose values are
discarded. The main loop then repeats, per iteration:

1. `guide()` recombines branch latents from the *previous* append
   (`zg = zt + text*(zc-zt) + voice*(zc-zv)` when the `t_`/`v_` branches are
   active; `zc` alone otherwise).
2. `draws.eps(step, …)` and `x0 = eps * sqrt(settings.temp)` — drawn
   **unconditionally every iteration**, including iterations that turn out
   to be event steps or grammar-forced steps.
3. `FlowHead::logits(zg, zc, lg, lc)` computes event logits for both the
   guided state (`lg`, from `zg`) and the conditional state (`lc`, from
   `zc`) (`minitts.cpp:1186-1210`). Only in trace mode is `flow()` also run
   speculatively at this point (`minitts.cpp:2821`).
4. If `settings.event_temp != 1.0`, both logit vectors are divided by
   `max(event_temp, 1e-4)` (`minitts.cpp:2823`). `event_temp` is read from
   the GGUF with loader default 1.0 (`minitts.cpp:166`).
5. `c = gram.allowed(nfr, al)` (`minitts.cpp:2824`). If `c >= 0` the event
   is **forced**: no `q` draw, no sampling. If `c < 0`, the `dur_floor`
   mask may apply (§4.5), then `q` is drawn and
   `c = draw(lg, al, q, NE)` (`minitts.cpp:2827-2831`).
6. If `c == EOS`, the loop breaks with `res.eos = true` **before** anything
   is appended — the stored stream therefore never contains the EOS class
   (`minitts.cpp:2842`).
7. If `c == FRAME`: `flow(zg, x0)` produces the frame (skipped only in trace
   mode, where step 3 already ran it), the frame is appended to `res.x`,
   `-1` to `res.stream`, `nfr` increments, and the cap check
   `nfr >= mf` may set `alive = false` (`minitts.cpp:2845-2853`). Otherwise
   (event class): `c` is appended to `res.stream`, `gram.advance(c, nfr)`
   updates the FSM, and the element fed back to the backbone is the event
   embedding `hp.ev0 + c` (`minitts.cpp:2852-2856`).
8. If `stream.size() > 4*mf`, `alive = false` (`minitts.cpp:2858`).
9. **Merged forced lookahead:** while `!trace`, (`use_v || use_t`), fewer
   than 2 elements are queued, and `gram.allowed(nfr, …)` returns a forced
   event, that event is appended immediately (with `advance`), consuming
   one extra `eps` draw per merged event (discarded — no logits, no flow);
   a forced EOS here ends generation without appending EOS
   (`minitts.cpp:2860-2872`). If neither branch is active
   (`text == 1.0 && voice == 0.0`), this merge is skipped and forced events
   are taken one per loop iteration instead — same event sequence, more
   listener callbacks in between.
10. `listener->step(res)`; returning false breaks the loop
    (`minitts.cpp:2875`). The CoreML prefill START check
    (`minitts.cpp:2877-2882`) throws if a precomputed START disagrees.
11. The queued element(s) are appended to the `c_`/`v_`/`t_` branches,
    producing the `zc/zv/zt` used by the next iteration's `guide()`.

After the loop: `parse_stream` + unit-count check (`minitts.cpp:2890-2891`).

Randomness (**MEASURED**): `NativeDraws::eps` generates standard normals
(Box-Muller) from generator `g_`; `NativeDraws::q` generates
`-log(1-U)` exponentials from a second generator `gc_` seeded
`seed ^ 0x9E3779B97F4A7C15` (`minitts.cpp:542-567`, `minitts.h` `NativeDraws`).
`draw()` (`minitts.cpp:1383-1402`) softmaxes the *allowed* logits
(numerically stabilised) and picks `argmax p_i / q_i`, the standard
exponential-race (Gumbel-equivalent) sampler. Because `eps` is consumed on
every iteration but `q` only on sampled iterations, the draw streams stay
in lock-step only within an identical phase history.

### 1.2 When events are sampled vs frames generated; when DUR is predicted

**MEASURED-from-code:** at every step exactly one of {forced event, sampled
event, frame} happens. The flow head runs **only** when the chosen class is
`FRAME` (plus the trace-only speculative run). Event logits are computed
every step but consulted only when the grammar does not force.

**DUR is predicted before the word's frames, immediately after START.**
Sequence per word: `START(o)` is sampled (in `FREE`/`GAP`, §1.3) →
`advance` enters `STRESS` → next iteration's mask contains *only* DUR
classes, so the next sampled token is `DUR(d)` → `advance` commits
`end = start + d*RES`, `has_end = true`, phase `OPEN` → frames are generated
until the committed end slot forces `END` (`minitts.cpp:1363-1380`,
`1321-1361`). No frame can intervene between START and DUR, and no DUR
revision is possible after commitment (§4.1).

**Who chooses the DUR value:** the sampled event token. `d-1` is the index
of the winning class `DUR0 + d` in `draw(lg, al, q, NE)` over the guided
logits `lg = ev.weight·zg + ev.bias` (`FlowHead::logits`,
`minitts.cpp:1186-1210`), temperature-scaled by `event_temp`. The
conditional logits `lc` are computed every step but **never used for
sampling** — their only consumers are the trace record (`minitts.cpp:2835`)
and the temperature loop (`minitts.cpp:2823`) (**MEASURED** by exhaustive
grep of `lc` in `minitts.cpp`). INFERENCE: `lc` exists for trace/diagnostic
comparison of guided vs conditional predictions, not for generation.

### 1.3 Grammar-allowed set sizes per phase

**MEASURED-from-code** (`Grammar::allowed`, `minitts.cpp:1321-1361`;
`NE = 111` classes total). "Sampled set" = classes with mask bit 1 when
`allowed` returns `-1`; "forced" = returned directly (`>= 0`), bypassing
`draw`.

| Phase | Returns | Sampled set (size) | Notes |
|---|---|---|---|
| `FREE`, `done < n_units` | `-1` | `FRAME` + `START0+o` for each `o` with `time(frames,o) >= last_end` (1-5; exactly 5 at utterance start where `last_end = 0`) | Model chooses leading delay (emit `FRAME`s) and sub-frame offset `o ∈ 0..3` |
| `FREE`, `done == n_units` | `-1` | `FRAME`, `EOS` (2) | Unreachable by normal `advance` (no transition returns to `FREE`) — INFERENCE from `advance` |
| `STRESS` | `-1` | `DUR0+g`, `g = 1..100` (100; `100 - dur_floor` for unit 0 when floor set, §4.5) | Duration sampled here, before any word frame |
| `OPEN`, `!has_end` | `-1` | `FRAME` + eligible `END0+o`, `time(frames,o) >= start+RES` (1-5) | **Unreachable**: the only exit from `STRESS` sets `has_end = true` (`minitts.cpp:1372-1375`) — INFERENCE (reachability) |
| `OPEN`, `has_end`, end slot not reached | `-1` | `FRAME` only (1) | Flow frames only; content unconstrained |
| `OPEN`, `has_end`, at end slot | forced `END0+o` | — (0 sampled) | `slot(end, frames)` exact match (`minitts.cpp:1316-1320`) |
| `GAP`, not last unit | `-1` | `DUR0+g`, `g = 1..100` (100) + current-slot `START0+o` if `o ∈ 0..3` (0-1) → 100-101 | Sampling `START` directly = zero-length pause |
| `GAP`, last unit | `-1` | `DUR0+g` for `(e+g) % STEPS == 0` (exactly 25 of 1..100) + `EOS` if `o == 0` | Subset forces the trailing end onto a frame boundary (§2.2) |
| `PAUSE` / `TRAIL`, before `until` slot | `-1` | `FRAME` only (1) | Pause frames are flow-generated |
| `PAUSE` / `TRAIL`, at `until` slot | forced `START0+o` / `EOS` | — (0 sampled) | No model choice at the boundary |

`advance` (`minitts.cpp:1363-1380`) records `start` on START, `end` on the
STRESS DUR, `until = last_end + g*RES` on the GAP DUR (-> `PAUSE`, or
`TRAIL` after the last unit), and on END sets
`last_end = has_end ? end : time(frames, o)`, increments `done`, clears
`has_end`, enters `GAP`. Because `has_end` is always true when END can fire
in a grammar-driven run, `last_end` is always the committed `end`.

---

## 2. GAP/pause handling

### 2.1 GAP DUR semantics; internal pause representation

**MEASURED-from-code** (`minitts.cpp:1321-1380`): END moves the FSM to
`GAP`. In `GAP` (non-last unit) the model samples either a `DUR(g)`,
`g = 1..100`, committing `until = last_end + g*RES` and entering `PAUSE`,
or the current slot's `START(o)` directly, which `advance` treats as an
immediate next-word start (zero-length pause; the stored gap defaults to
0). In `PAUSE` only `FRAME` is offered until the frame counter reaches the
slot of `until`, where `START(o)` is forced. The stored representation of
an internal pause is therefore:

`END(o') DUR(g) FRAME*k START(o)` with `k` determined by the commit
(`next.start = prev.end + g*RES` exactly, on the 20 ms grid)

There is **no dedicated silence token or silence frame class** at synthesis
time: pause frames are ordinary flow-head frames, produced under a mask
that forces `FRAME` (§1.3). That they sound like silence is entirely
learned behaviour conditioned on the event history in the KV cache
(INFERENCE — no silence-specific code exists on this path). Pause length
choice is model-sampled; no punctuation rule exists in the inference code
(prior audit Q5), and none was added by this deepening.

### 2.2 Trailing DUR and trailing silence

**MEASURED-from-code:** after the last unit's END, `GAP` with
`done == n_units` differs in three ways (`minitts.cpp:1324-1331`):

1. Only DUR values with `(e + g) % STEPS == 0` are allowed, where


### SUPERVISION_AND_RHYTHM_AUDIT (reviews/20261228_temporal/SUPERVISION_AND_RHYTHM_AUDIT.md)
# Track C — temporal supervision inventory + prompt-rhythm transfer analysis

Date: 2026-12-28. Mac-only. No SSH/DGX/downloads. Pin STIT unchanged.

## 1. What temporal supervision exists locally (verified by inspection)

| Source | Content | Word/phone timings? | Reliability |
|---|---|---|---|
| `~/Downloads/UPB_listening_20261227/manifest.json` + `QC_REPORT.json` (96 rows) | text, sent IPA, prompt/reference/generated durations, lead/trail estimates, hit_max flags | **No** (utterance-level only) | Energy-based QC (fallback instrument where STIT absent) — descriptive |
| `reviews/20261227_night2/staging-gallery27/diag_internal/diagnostics.jsonl` (12 rows) | prompt_5s/reference/generated: speech span, pauses ≥120 ms, rate (words/s), F0 median/range | No (utterance level) | Same energy/F0 estimators |
| `tools/listening_lab/packs/words_v1.jsonl` (46 rows) | word list with phenomena tags | **No timings at all** | n/a |
| Worker-only (NOT on this Mac): `TFPROBE-M1/anchor_words_recovered*.jsonl`, omni_align words[] pools | utterance-level word timings recovered earlier | Word-level only; phone timings absent | Earlier QA: EN anomaly −2.67 s unresolved; 12.5 fps quantization dominates |
| STIT (pinned 8b9631f, worker copies) | speech_bounds, VAD-ish energy spans | Utterance bounds only | Calibrated for bounds, not word timings |

**Conclusion:** no phone-level timing supervision exists anywhere local;
word-level timings exist only on the worker and only for anchor pools.
Any phone-level supervision requires new forced alignment (LAN work) —
and at 12.5 fps (80 ms/frame) most phones are at/below one frame, so
phone-level *temporal* supervision is the wrong granularity regardless:
word/syllable-level events are the representable unit (cf. §13.39
fps accounting), while the phonetic *content* supervision stays
segment-level through the IPA prefix.

## 2. How supervision could enter training (design, not implemented)

Distinguish three clocks the current objective conflates:
(a) elapsed frames (implicit in position), (b) linguistic progress
(words/phonemes of the target realised), (c) acoustic realisation
(what the decoder actually emitted). Evidence §66–71b + S74-05/08:
the EOS tap responds to (b)-completion in free-running states, but
TF-carried readouts collapse (0.639) — the representation is
distribution-bound.

Candidate exposure routes (for LAN screens, smallest first):
1. **Auxiliary word-boundary event loss** (START/END per word) on
   frames derived from words[] mapped to codec frames, backbone-adapted
   (not frozen-head): teaches (b) explicitly; falsifiable via
   boundary-AUC on held-out speakers + EOS behaviour change.
2. **Residual-content regression** trained on free-running-distribution
   states (self-generated latents + oracle labels): the S74-05 arm (a)
   showed the signal exists in-domain (0.835) but adds nothing over
   the EOS tap — value is only if *jointly* trained so the backbone
   reorganises around it (gradient path through backbone, not a
   detached head).
3. **Duration-conditioned generation**: predict per-word durations
   (NeuTTS-style DUR) as auxiliary targets; at inference the FSM
   governs progression. Symbolic-completion risk (S74 lesson):
   must be paired with acoustic verification to count as progress.

All three need words[] QA closure first (EN −2.67 s anomaly) on LAN.
None is READY today; (1) is the smallest discriminating screen.

## 3. Voice-prefix rhythm transfer (CPU analysis, diag 12 rows)

Correlations prompt→generated vs reference→generated (n=12, descriptive):

| Quantity | prompt→gen r | ref→gen r | Reading |
|---|---|---|---|
| F0 median | **0.82** | 0.23 | Pitch register follows the prompt (speaker trait) |
| Pause total | 0.61 | **0.70** | Pauses track target text more than prompt |
| Speaking rate | −0.19 | 0.20 | **Rate does not transfer** — converges to backbone default |
| F0 range | −0.27 | 0.51 | Expressive range follows target, not prompt |

Duration ratios over the 96-row pack (manifest): median 0.91 overall;
AR compresses most (median 0.70), SW/YO expand (1.21/1.17). 24% of
rows are <0.8× reference duration — consistent with the forensics
taxonomy work (Track B), not by itself premature EOS.

Mechanistic reading (from EXPRESSIVE_PATH.md stage trace, verified
in code): the prompt enters as ≤5.0 s of Mimi latents (≈62 prefix
frames, head-truncated, no trim/norm), speaker-projected per frame
into a causal prefix. Training deliberately decorrelates prompt
content from target (independent same-speaker prompt assignment), so
the only prompt information the backbone *can* use is speaker-level:
register/timbre (transfers, r=0.82) — while rate/pause style was
trained as uninformative noise w.r.t. the target, hence convergence
to backbone defaults. This predicts the fixed-Tv permutation cell
(prepared, §13.39): permuting prefix *temporal order* should damage
timbre/register little but destroy any residual rhythm transfer;
if generated rhythm is invariant to the permutation, the prefix
carries no usable rhythm channel at all.

## 4. LAN-ready experiments from this track

- **C-1 (READY to queue):** fixed-Tv post-Mimi latent permutation
  battery (same speaker/text/IPA/seed; prompt cells: original,
  frame-shuffled prefix, time-reversed prefix, rate-stretched
  prefix). Readouts: r(prompt→gen) per quantity above + blind
  A/B. Falsifies/confirms prefix-rhythm channel. ~0.2 GPU-h.
- **C-2 (DESIGN):** word-boundary auxiliary loss screen (route 1
  above) on one anchor language with QA-passed words[] subset;
  matched control without the auxiliary loss; gates: boundary
  AUC held-out speakers, EOS premature/late rates, retention PER.
- **C-3 (BLOCKED on words[] QA):** EN-shift anomaly resolution and
  deterministic re-join completion before any timing supervision
  is trusted.

## NOT verified

- No human listening in this analysis (owner ratings pending).
- diag12 correlations are descriptive (n=12, 2 speakers dominated);
  the 96-row pack has no prompt-rhythm measures beyond durations.
- Worker-only words[] artefacts were not inspected this window.


END OF INPUT
