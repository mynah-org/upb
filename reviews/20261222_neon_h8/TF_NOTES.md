# TF counterfactual v1 measured results (2026-12-22, sec.64)

Method: evaluator-wrapper (experiments/r9/next/tf_eos.py): GT latents
(Mimi-encoded reference, normalized (raw-emb_mean)/emb_std) fed via
input_linear hook from step 1; EOS silenced (threshold 1e9); exact
logits hook-verified vs evaluator traces; arms verified vs trace
filenames (fail-closed; two smoke failures caught ordering/prompt
bugs before any science). Panels: pt judged 34, seed11 cfg2.

D3A3000 pt: good 5 / early 7 / late 22 (free-run same items: 25/7/1).
PAR23 pt: good 4 / early 7 / late 23. Cross-arm consistent.
stop_frame - gt_len: median 0, p75 0 (fires at reference AUDIO end).
gt_len/Tend median 1.15 (trailing silence + pace).
Logit at Tend-1 (audio clock): TF late median -13.1, TF good -5.7;
free-run good -8.9. Logit is spike-like (flat ~-13..-9, crosses -1
abruptly), not a ramp. TF logit@Tend median -11.5 (6% > -1);
@Tend+12 median -8.2 (12% > -1).
TF vs free-run logit cross-correlation median lag -14.5 frames
(TF delayed; consistent with reference pace + leading silence vs
model pace), corr 0.825.

Interpretation candidates:
(A) Head fires at stream/audio end by training semantics; under GT it
    fires at audio end (incl. trailing silence) -> 'late' vs
    content-end labels. Free-run fires at generated-stream end.
(B) Head cannot read content completion from GT-shaped states (H4).
TF v2 (sec.64b, preregistered, smoke queued): GT truncated at
content end round(end_max*FPS); same classification. If head fires
within the good window after trim -> stream-end tracking (A);
if logits stay flat and firing is late/never -> (B).

E6 (CPU, frozen dumps): no linear remaining-content signal in z
beyond elapsed+length; head orthogonal to progress probes; stop ~
0.2*Tend + 0.5*Lsym. See E6_REPORT.md in bundle.
