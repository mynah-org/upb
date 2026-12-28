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
