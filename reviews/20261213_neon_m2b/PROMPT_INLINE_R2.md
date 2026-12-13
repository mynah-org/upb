# Neon High re-review — corrected M2b evaluator

Read-only implementation and scientific re-review of the corrected M2b source and tests below. The first review found
FIX FIRST defects: non-discriminating-class rejection, energy results filtered by recognizer validity, extra `rw` rows
in the parent panel, duplicated STIT seed keys, missing observation validation, bad repeated-final alignment, and
missing worst-case bounds. The source below claims to address these by strict manifest validation, canonical duplicate
seed handling with collision refusal, `trail_s_est` validation, prefix alignment with earliest end, energy-primary
classification, missing-sample bounds, capped/non-capped controls, language summaries, paired cap overlap and Wilson
intervals.

Input must be filtered to exactly the registered parent languages `cs,en,hi,it,sw,xh,yo` plus the separate `kab` stratum;
the unfiltered source has 100 extra `rw` parent rows and must be refused. STIT's installed `trail_s_est` means
`duration_s - speech_end_s_est` and is an energy estimate, not VAD. Valid recognizer cells for this run are only
`cs,en,it,sw,xh`; other cells remain recognizer-unsupported while energy tails remain usable.

Review: concrete remaining defects only, especially whether the corrected code can support M2b without silently turning
instrument failure into a model/codec result. Suggest any necessary patch. End with READY / FIX FIRST / INCONCLUSIVE;
this is not authorization for GPU work.

--- SOURCE ---

{SOURCE}

--- TESTS ---

{TESTS}
