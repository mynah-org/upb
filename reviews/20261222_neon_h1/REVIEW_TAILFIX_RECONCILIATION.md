# Freeze-trunc tail-refusal fix — reconciliation (2026-12-22 night)

Incident: pvftrunc cell FAILED 19 s after start (21:44:31Z) —
`stretch plan refused for cs__common_voice_cs_23962588: freeze-trunc
needs tail after insert: tend_eff=36 ins=18 K=25`. The pv panel median
Tend_GT is 52.5 frames, so most items have tail <= K=25; the pt smoke
passed only because pt items are long (median 146). The preregistered
plan-refusal semantics (crash the cell) are unusable on this panel.

Fix (tf_eos.py): distinct `StretchTailRefusal(ValueError)` for exactly
the freeze-trunc tail condition; vl_wrap catches it first and feeds
the BASE stream (Tend trim + sil25, verified latent-identical),
marking the item unapplied with tail_refused=True. Paired readout
denominators already restrict to stretch_applied items, so refused
items never enter freeze-trunc contrasts; n_stretch_tail_refused is
receipted. All other refusals still crash fail-closed; an all-refused
run still fails via n_stretched==0.

Review: REVIEW_TAILFIX.md PASS WITH FINDINGS, no implementation defect.
F5 (vl_wrap untested) accepted with worker-integration evidence at
retry (receipt counts + applied traces); boundary tail==K subclass
pinned in test. F3/F4/F7 noted (denominators key on stretch_applied;
clipped-refused derivable from traces).

Deployment: new hash 2f2fcdaf deployed to dgx1 after the pt panel
completes (avoid swapping a tree with active processes). Retry entry
SA-E1-DGX-TFEOS-S66-D3A3000-pvftrunc2 queued (fresh out dir; expect
stage patched under queue lock). The failed pvftrunc entry/receipt are
preserved on the worker as the failure record. Hash heterogeneity
across sec.66 cells (feb16eab vs 2f2fcdaf) is recorded per receipt;
the code diff touches only the freeze-trunc tail path.
