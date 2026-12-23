# Independent review — sec.71 extensions to the TF EOS probe (tf_eos.py)

Reviewer role: independent read-only review. Date: 2026-12-23.
Code reviewed at commit `852e1ce0` ("Add sec.71 EOS follow-up cells and
sec.69 acoustic leg tools"); the sec.71 tf_eos delta is `git show 852e1ce0
-- experiments/r9/next/tf_eos.py` vs the sec.66 deployed version
(`683643ee`). Preregistration: `docs/SUPERVISED_TRACK.md` sec.71 (line 3227):
DELETE_ABS (fixed D=25 at midpoint, both panels), FREEZE50, FTRUNC50;
predictions and the descriptive-pattern decision rule there.
No code or tests modified; nothing run on dgx/dgx2; no jobs queued.
Scratch probes (not committed): `/tmp/tf71rev.AuUxce/probe.py`, `probe2.py`.

**Overall verdict: the three preregistered sec.71 cells are correctly
implemented and the parser/receipt/readout chain closes for them. No
blocking defect for the queued sec.71 cells. One non-blocking defect
(silence-50 is parser-accepted but has no readout cell and an insufficient
silence source), two non-blocking documentation defects, and two test
gaps demonstrated by executed mutants (sec.6 below).**

## 1. delete-abs plan/stream semantics — OK

- `ins`/`tend_eff` are computed once, before any kind branch, exactly as
  sec.66: `tend_eff = clip_trim(tend_requested, gt_len_full)` and
  `ins = clip_trim(trim_length(0.5, end_min, end_max), tend_eff)`
  (`experiments/r9/next/tf_eos.py:222-223`). The delete-abs branch
  (`tf_eos.py:232-239`) reuses them unchanged; `D=25` fixed,
  `manip_tend = tend_eff - 25`, same manip formula as sec.66 `delete`
  (`tf_eos.py:231`).
- Refusal: `ins + d >= tend_eff` raises `StretchTailRefusal`
  (`tf_eos.py:235-237`), i.e. at least one frame must survive after the
  deleted block. Verified by probe: Tend=50/ins=25 (equality) refuses;
  Tend=52/ins=26 accepts with `manip_tend=27`; Tend=51/ins=26 refuses.
- Stream: `torch.cat([gt[:ins], gt[ins+d:tend_eff]])` shared with
  `delete` (`tf_eos.py:270-272`); probe Tend=100 gives length 75 and
  `st[50]==75.0` (frames 50..74 removed), consistent with
  `manip_tend=75`.
- Short-item downgrade (caller catch site): `vl_wrap` catches
  `StretchTailRefusal` before `ValueError` (`tf_eos.py:546-563`, correct
  order given the subclass at `tf_eos.py:198`), feeds the BASE stream
  `gt[:trim_len] + silence_latents(25)`, sets `tail_refused=True`,
  `tend_eff`, recomputed `ins`, and leaves `stretch_applied=False`
  (init `tf_eos.py:534-538`, only set True in the `else` at :573).
  Downstream this is coherent: the endpoint path takes the
  `silence_endpoint` branch for unapplied items (`tf_eos.py:728-730`)
  with `trim_len == tend_eff`, and `q2_readout.in_primary` excludes
  unapplied items (`q2_readout.py:91`). The catch is kind-generic, so
  delete-abs downgrades exactly like freeze-trunc. OK.
- Non-blocking doc defect: the `StretchTailRefusal` docstring
  (`tf_eos.py:198-203`), the catch comment (`tf_eos.py:550-552`) and
  `stretch_plan`'s docstring (`tf_eos.py:207`, "sec.66") still say
  freeze-trunc/sec.66 only. Semantics are kind-generic; prose is stale.
- Inherited (not a sec.71 regression): the degenerate pre-check
  (`tf_eos.py:224-225`, `ins<=0 or ins>=tend_eff`) raises plain
  `ValueError` before the delete-abs branch, so an extremely clipped
  item (probe: req=999, gt=40, ends 79.92s → `tend_eff=ins=40`) becomes a
  run-crashing `RuntimeError` (`tf_eos.py:562-563`) rather than an
  unapplied downgrade. Same contract as sec.66 `delete` (pinned by
  `tests/test_tf_eos_stretch.py:191-192`); flagged for the record.

## 2. Dose-50 arithmetic — OK for freeze/freeze-trunc; DEFECT (non-blocking) for silence-50

- Generic `k = int(frames)` (`tf_eos.py:240`) drives all three kinds:
  freeze `manip_tend = tend_eff + k` (`tf_eos.py:244-246`), freeze-trunc
  `manip_tend = tend_eff` with refusal `tend_eff - ins <= k`
  (`tf_eos.py:241-243`), stream `tail_end = tend_eff - k`
  (`tf_eos.py:268`). Probe-verified at K=50: freeze-50 Tend=80 →
  length/`manip_tend` 130, repeat block ends at index 89, `st[90]=40.0`;
  freeze-trunc-50 Tend=160 → length 160, `st[129]=79.0`, `st[130]=80.0`,
  `st[-1]=109.0` (frames 110..159 dropped). Caller supplies the silence
  block at the parsed dose (`tf_eos.py:565-566`) and the stream refuses a
  wrong-length block (`tf_eos.py:263-264`; probe: silence-50 plan with a
  25-block raises `ValueError`). OK.
- Remaining literal `25`s in stretch paths are the intended, dose-
  independent trailing silence: `silence_latents(25)` after the manipulated
  stream and in the downgrade path (`tf_eos.py:555-556, 568-569`), and the
  `stretch_endpoint(silence_len=25)` default (`tf_eos.py:277`), always
  overridden by the caller with the arm's `silence_len`
  (`tf_eos.py:724-727`). This matches the sec.71 prediction text (D=25 vs
  fed silence 25, `SUPERVISED_TRACK.md:3245-3246`) and the window is 12
  logits, unaffected by dose. Not a defect.
- DEFECT (non-blocking; blocks only a hypothetical silence-50 run, which
  is not among the sec.71 cells in `make_s71_entries.py`): the parser
  accepts `silence` with frames 50 (sec.2/3 below), but (a) no readout
  cell exists for it (sec.4), and (b) `silence_latents()` encodes only 3 s
  of digital silence (`tf_eos.py:500-508`) — at FPS=12.5
  (`tf_eos.py:60`, `eos_replay.py:36`) that is ~37 frames < 50, so a
  silence-50 run would raise `RuntimeError` at `tf_eos.py:505-507`.
  (b) is inferred from the frame rate, not GPU-verified; see NOT-verified.

## 3. Parser matrix — OK (with the silence-50 coherence caveat above)

`parse_tf_stretch_flags` (`tf_eos.py:160-195`) was enumerated exhaustively
by probe over kind × frames-raw ∈ {0, freeze, silence, freeze-trunc,
delete, delete-abs, bogus} × {absent, "0", "25", "50", "30"} plus
kind-absent. Every refused cell raises `SystemExit`, every accepted cell
returns the canonical `(kind, frames)`:

- kind `0`/absent: frames absent or `0` accepted; `25`/`50` refused
  (`tf_eos.py:184-185`); non-{0,25,50} raw refused (`tf_eos.py:181-182`).
- freeze/silence/freeze-trunc: `25`/`50` accepted; absent/`0` refused
  (`tf_eos.py:186-187`).
- delete/delete-abs: absent/`0` accepted; `25` **and `50`** refused
  (`tf_eos.py:188-189`) — the specific case asked for,
  `--stretch-kind delete-abs --stretch-frames 50`, is refused.
- Unknown kinds, `=`-forms, duplicates (via `_arg`) refused
  (`tf_eos.py:170-177`); combination with `--trim-frac` /
  `--silence-continue` / `--trim-content-end 1` refused for any non-zero
  kind (`tf_eos.py:190-194`).
- `stretch_plan` independently re-validates the same matrix
  (`tf_eos.py:217-221`), so a direct-API caller cannot smuggle
  delete-abs/frames=25 either.

## 4. Receipt and readout consumers — OK for preregistered cells; DEFECT (non-blocking) silence-50 silently dropped

- Receipt chain is faithful: marker (`tf_eos.py:428`), `TF_RECEIPT.json`
  (`tf_eos.py:644`), per-arm (`tf_eos.py:535`) and per-trace
  (`tf_eos.py:740-741`) all record the parsed `stretch_kind` /
  `stretch_frames` as ints. `q2_readout.load_cell` reads them back
  (`reviews/20261222_neon_h1/q2_readout.py:48-49`).
- `cell_name()` (`q2_readout.py:31-36`) verified by probe:
  freeze+50 → `freeze50`, freeze-trunc+50 → `freeze-trunc50`,
  delete-abs+0 → `delete-abs`, freeze/25 → `freeze` (sec.66 compatible),
  freeze+None/0 → `freeze`. `CELLS` contains all three new keys
  (`q2_readout.py:24-25`), and both readout loops (pre-insert identity
  `q2_readout.py:101`, summary `:122`) iterate `CELLS`; `in_primary`
  (`q2_readout.py:77-96`) is kind-generic (applied + unclipped), so
  delete-abs refused items are excluded by `stretch_applied` as designed.
- Grep for other consumers of `KIND_TO_CELL`/`cell_name`/`CELLS` across
  `experiments/ tests/ reviews/20261222_neon_h1/ reviews/20261223_a2acoustic/
  docs/`: only `q2_readout.py` itself. `make_s71_entries.py:36-43` has its
  own independent cell list (dir suffixes pvfreeze50 etc.) and queues
  exactly the three preregistered kinds × 2 panels. Nothing else breaks.
- DEFECT (non-blocking): `cell_name("silence", 50) == "silence50" ∉ CELLS`
  (probe-verified). A silence-50 directory would load into the `cells`
  dict and print to stderr (`q2_readout.py:64,71`) but be silently absent
  from the JSON summary — no error. Same silent-drop shape for a forged
  receipt with an unknown kind (`cell_name` falls back to the raw kind,
  `q2_readout.py:33`). Receipts produced by the current parser can only
  trigger this via silence-50. Fix options (coordinator's choice): add
  `silence50` to `CELLS`, or refuse silence-50 in the parser; either way
  the 3 s silence source (sec.2) must grow first. Minor corollary:
  `cell_name("delete-abs", 50)` would collapse to `delete-abs`, but that
  receipt is unreachable through parser+plan refusals.

## 5. Tests — run result and judgement

Command (local Mac, CPU):

```
python3 -m pytest -q tests/test_tf_eos_stretch.py tests/test_tf_eos_v3.py tests/test_eos_replay.py
89 passed in 1.31s
```

The new `test_sec71_delete_abs_and_dose50`
(`tests/test_tf_eos_stretch.py:239-271`) genuinely pins: D=25 independent
of Tend (Tend 100 vs 200 — a proportional-D regression would fail),
`manip_tend` 75 at Tend=100, a coarse short-item refusal (Tend=40),
freeze-50 `insert_len`/`manip_tend` (50/130), freeze-trunc-50
`manip_tend` and tail refusal, parse acceptances (delete-abs bare,
freeze/50), parse refusals (freeze/30, delete-abs/25), and delete-abs
stream assembly (`st[50]==75.0`). It is not a mere restatement for those
points. Gaps it does not pin: the refusal boundary equality and
just-valid case; asymmetric-end or clipped `ins` for delete-abs (every
delete-abs case uses symmetric ends where `ins == tend/2` trivially —
the asymmetric/clipped pins at `tests/test_tf_eos_stretch.py:169-199`
cover only sec.66 kinds); freeze-50/freeze-trunc-50 **stream** assembly
(plan dict only); parser refusal of delete-abs/**50** (tested with 25;
code is generic, probe-verified above); `cell_name`/readout (no test
file references `q2_readout`); and the `vl_wrap` downgrade path (no
main-level test — only the exception type is pinned). Two of these gaps
are shown load-bearing in sec.6.

## 6. Mutation spot-check (executed, scratch copies in /tmp)

Two concrete perturbations of the new code that the current test suite
would **fail to catch**, both executed against copies of `tf_eos.py`
with every sec.71-test assertion replicated:

1. `>=` → `>` in the delete-abs refusal (`tf_eos.py:235`): all sec.71
   assertions still pass (Tend=40 refusal unaffected), but the boundary
   item Tend=50/ins=25 — which the preregistered semantics refuse — is
   silently accepted with `manip_tend=25` and a 25-frame stream. The
   boundary equality is untested. **Test gap, non-blocking for the code
   as written (current code is correct).**
2. Hardcoding `tail_end = tend_eff - 25` for freeze-trunc
   (`tf_eos.py:268`): the freeze-trunc-50 plan assertion
   (`manip_tend==160`) and all K=25 stream assertions still pass, but
   the freeze-trunc-50 stream becomes 185 frames vs `manip_tend=160`
   (endpoint clock off by 25). No test assembles a freeze-trunc-50
   stream. **Test gap, non-blocking for the code as written (current
   code verified correct at K=50 in sec.2).**

Recommended additions (not made — read-only review): boundary pair
(Tend=50 refuses, Tend=52 accepts) for delete-abs; freeze-trunc-50 and
freeze-50 stream assembly assertions; asymmetric-end delete-abs `ins`;
a `cell_name` unit test including the silence-50 decision.

## Blocking vs non-blocking summary

- Blocking for the preregistered sec.71 cells: **none found.**
- Non-blocking defects: silence-50 coherence (parser accepts; readout
  drops; 3 s silence source too short — inferred) (`tf_eos.py:186,
  500-508`; `q2_readout.py:24-36`); stale freeze-trunc-only prose
  (`tf_eos.py:198-203, 550-552`); test gaps (sec.5/6).
- Inherited, not sec.71 regressions: degenerate-clip plain-`ValueError`
  crash path (`tf_eos.py:224-225`); delete-family traces carry
  `fire_during_insert=None` with `insert_len=0`, counted as
  `n_insert_censored` by the readout (`q2_readout.py:158-159`) — same
  for sec.66 `delete`.

## NOT verified

- GPU/worker behaviour: `vl_wrap` downgrade, `silence_latents` frame
  count from the worker Mimi encode (~37 inferred from FPS=12.5, not
  measured), dtypes/device placement of `stretch_stream` on real GT
  latents, and the full evaluator run. All review evidence is local
  Mac CPU (pure helpers + synthetic tensors + replicated assertions).
- Real-data panel behaviour: how many pv/pt items hit the delete-abs
  `StretchTailRefusal` downgrade vs the degenerate-clip crash path on
  `items_gt` (needs the worker items/traces; not inspected here).
- `q2_readout` end-to-end on real sec.71 trace dirs (none exist yet);
  only `cell_name` mapping and code-path reading were verified.
- The sec.71 image/prediction outcome itself (GPU results) and the
  TF/free calibration leg — outside this code review's scope.
- Deployed-tree hashes on dgx1/dgx2 (coordinator's queue-time duty per
  AGENTS.md rule 10); this review read the local checkout only.
