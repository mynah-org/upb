# Sec.66 smoke receipt — FREEZE_TRUNC pt (2026-12-22 night)

Entry `SA-E1-DGX-TFEOS-S66-D3A3000-ptftrunc` on dgx1 (standalone queue;
keeper restarted 20:43Z after natural expiry — heartbeat had stopped
13:59Z; entry sat PENDING until restart, then ran).

TF receipt: COMPLETE, stretch_kind=freeze-trunc, frames=25,
n_items=100, n_stretched=100, n_stretch_clipped=0, n_stretch_unapplied=0,
tf_eos_sha256=feb16eab… (deployed code, verified), cls {good 72, late 25,
early 3} (cls uses the Tend_GT clock via items_gt).

Trace sanity (100 rows): all fired (j_fire present; the TF loop runs to
completion+silence-25 by construction); window_fired 75/100 judged;
d_orig == d_manip identically (freeze-trunc manip clock = original
clock by construction); median d = +1.5 frames; fire_during_insert
never (0 True, 0 censored) — no fire inside the inserted freeze block
at the mid-utterance point, as expected for a completion-contingent
signal. Primary denominator (speech_found, Tend≥35): 100/100.

Smoke verdict: wiring correct end-to-end (parse → plan → stream →
endpoint → receipt). Remaining 9 cells + H1T01 queued behind it
(FIFO 1404→1405). FREEZE_TRUNC alone cannot separate timer vs progress
(clocks coincide by construction); FREEZE_FULL/SIL_FULL/DELETE cells
carry the discrimination per sec.66.
