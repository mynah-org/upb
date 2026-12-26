# Composer LOCO audit — execution blocker (2026-12-26 night, dgx1)

Inventory executed on worker (read-only): PXZS{1,2,4} caches contain
per-token probe SCORES (`id_{zx,sx,hx}.jsonl`: scores/max_post per
token) and per-file token lists (`gen_*_tokens.jsonl`: phones + tail
verdict) and aggregate probe JSONs — **no h16 vectors were persisted**
(0 rows with `h16` in any PXZS1 id file; loader fail-closed verified
live: "top-level object has no recognisable row list").

Consequence: the scoped h16-delta LOCO audit
(`composer_residual_audit.py`, synthetic-validated) cannot run on
existing caches. Options priced:
- Re-extract h16 from PXZS generated wavs (gen_{zx,sx,hx}/wav present
  per seed): ka_gate-style extraction, ~1600 tokens/seed — GPU job
  ~20-40 min total. Answers only the scoped question (does ˤ delta
  transfer additively in h16 space); Neon’s ≥15% bilinear reopening
  condition remains NOT assessable (single modifier, probe features).
- Existing encoder-side evidence already bounds the question:
  PLAN §13.7 (front near-additive: gate 0.89 all hosts, modifier
  direction cos 0.97–1.00, essentially unlearned inter).

Decision: deferred behind ka frontier + plasticity + Tamil probe in
tonight’s queue. Re-extraction entry to be queued only if GPU time
remains after PLAST arms; otherwise recorded as Stage-0 carry-over.
Bilinear composer experiment stays DROPPED either way.
