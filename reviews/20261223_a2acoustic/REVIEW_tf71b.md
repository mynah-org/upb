# Independent review — sec.71b TF EOS delta (trunc / rate-slow)

- **Scope:** `git diff 852e1ce0 HEAD -- experiments/r9/next/tf_eos.py reviews/20261222_neon_h1/q2_readout.py tests/test_tf_eos_stretch.py` on HEAD `bcd0b48a`, against preregistration sec.71b (`docs/SUPERVISED_TRACK.md:3308-3329`).
- **Method:** read-only. Local Mac probes (pure functions), executed mutants in `/tmp/mut_tf71b/`, specified pytest files. No DGX access, no code edits, no job queueing. This file is the only write.
- **Overall verdict: NO BLOCKING DEFECTS.** Two non-blocking defect groups (check 5 receipt/readout fidelity, check 6 test coverage). GPU/worker paths are NOT verified (list at end) and remain gated by the first-entry smoke on the worker.

---

## Check 1 — rate-slow stream: OK

Code: plan `experiments/r9/next/tf_eos.py:233-237` (`manip_tend = tend_eff + tend_eff//4`, `ins=None`, frames=0 enforced at :222-224); stream `:299-307` duplicates `i` when `i % 4 == 3` over `range(tend_eff)`.

Executed probe, tend 1..9 (plan `manip_tend`, stream length, duplicated indices, max index read):

```
1 1 1 OK [] 0
2 2 2 OK [] 1
3 3 3 OK [] 2
4 5 5 OK [3] 3
5 6 6 OK [3] 4
6 7 7 OK [3] 5
7 8 8 OK [3] 6
8 10 10 OK [3, 7] 7
9 11 11 OK [3, 7] 8
```

- Stream length equals plan `manip_tend` for every tend 1..9 (and by algebra for all tend: `#{i<tend : i≡3 mod 4} = tend//4`, so len = tend + tend//4).
- Duplicated indices are exactly `{3,7,11,…}` below tend_eff.
- Frames at/after `tend_eff` are never read: index list max is tend_eff−1 (`:303`).
- Note (not a defect): for tend_eff<4 there are no duplicates, so rate-slow is the identity warp yet marked applied. Unreachable in the q2 primary denominator (BASE `tend_frames >= 35`, `q2_readout.py:82`).

## Check 2 — trunc plan/stream and `ins=None` consumers: OK

Code: plan `tf_eos.py:238-246` (`manip_tend = tend_eff−25`, `ins=None`, `trunc_len=25`, frames=25 enforced at :225-227); stream `:297-298` (`gt[:manip_tend]`, reads nothing at/after manip end).

Executed probe:

```
24 StretchTailRefusal trunc needs tend_eff > 25: tend_eff=24
25 StretchTailRefusal trunc needs tend_eff > 25: tend_eff=25
26 manip 1 len 1 last 0.0 trail50_reaches_tend_orig? True margin 25
100 manip 75 len 75 last 74.0 trail50_reaches_tend_orig? True margin 25
```

- Arithmetic: `manip_tend = tend_eff−25` for all applied tend (`>25`); boundary tend==25 refused, tend==26 applies (manip 1). Matches preregistration pairing with freeze-trunc (same missing content).
- Every consumer of `plan["ins"]` traced; none breaks on None:
  - `stretch_stream` (`tf_eos.py:279`) assigns `ins` but trunc/rate branches never use it.
  - `stretch_endpoint` (`tf_eos.py:326`) guards `if ins is not None and insert_len:` — with `insert_len=0` doubly inert; `fire_during_insert` stays None (see check 5c for the readout consequence).
  - `vl_wrap` applied branch (`tf_eos.py:622`) `stretch_info.update(plan)` propagates `ins=None` into the arm dict harmlessly.
  - Receipt loop (`tf_eos.py:775,794`) passes `arm.get("ins")` (None) to `stretch_endpoint` and writes `"ins": None` to the trace row — faithful JSON null.
  - `q2_readout` identity loop (`q2_readout.py:112-114`) skips `ins is None`. Safe, but weakens the check — recorded as check 5(b), non-blocking.

## Check 3 — trailing silence and `silence_latents` long branch: OK (worker yield NOT verified)

- Trunc trail: `tf_eos.py:617` `trail = 50 if trunc else 25`; `sil_len=50` reaches the receipt endpoint call (`:776-777`). For every applied trunc, manip_end+50 = tend_eff+25 ≥ tend_eff (margin exactly 25; probe above). The original Tend clock point (logit index tend_eff+1 = manip+26) lies inside the 50 silence-fed logits, so Tend_orig stays observable past manip end as preregistered (`docs/SUPERVISED_TRACK.md:3317-3319`, ">= 50 frames"). Rate-slow keeps trail 25 after its longer manip stream — no observability requirement applies.
- Long branch cannot silently return the short source: `tf_eos.py:540-555` — `n>37` uses a distinct cache key `"lat_long"` with its own 6 s encode; there is no fallthrough to `"lat"`. If the long source ever had < n frames it raises RuntimeError loudly (`:552-554`), fail-closed.
- Existing n≤37 behaviour unchanged: the else branch (`:546-551`) is byte-identical to the predecessor's only branch at `852e1ce0` (verified via `git show`), same `"lat"` key, same 3 s source, same slice — so sec.64–71 cells are bit-identical by construction. The threshold cleanly separates the only reachable call values: callers request n ∈ {25, 50} only (`:602` 25; `:612` stretch_frames ∈ {25,50} for silence kind; `:618` trail ∈ {25,50}; `:635` silence_n ∈ {25} when >0). Values 38–49 are unreachable, so no previously-working call changes source.
- Side effect to note: a hypothetical silence-kind K=50 cell (not in `q2_readout.CELLS`, not in the sec.71b entries) would now draw its 50-frame block from the 6 s source instead of raising RuntimeError against the ~37-frame 3 s source as the predecessor would. That is an enablement, not a regression of any runnable predecessor cell.

## Check 4 — vl_wrap downgrade coherence: OK (non-blocking labelling nits)

- `tf_eos.py:596-608`: `StretchTailRefusal` feeds the BASE stream (Tend trim + `silence_latents(25)`, `sil_len=25`), sets `tail_refused=True`, leaves `stretch_applied=False`. For trunc this is coherent: a refused short item is fed full content to tend_eff, and every paired denominator requires `stretch_applied` (`q2_readout.py:92`), so it cannot contaminate the trunc medians. The same branch serves freeze-trunc/delete-abs by predecessor design.
- Rate-slow can never raise `StretchTailRefusal`: after the frames check (:222-224) and the tend guard (:231-232) its plan returns unconditionally (:233-237). Its only refusal is the plain `ValueError` at :231-232 for `tend_eff<=0`, which vl_wrap converts to a hard `RuntimeError` crash (`:609-610`, message `stretch plan refused for {filename}: stretch plan degenerate: tend_eff=…`). That is fail-closed by design and visibly labelled in the crash/receipt — a zero-length effective GT is data corruption, not a short-item panel condition. The same ordering means trunc at tend_eff==0 also crashes rather than downgrades (guard :231 precedes the trunc refusal :241); tend_eff==0 requires gt_len_full==0 given the `n_req>0` guard at :590-592, i.e. unreachable for any non-empty encode. Trunc tend_eff 1..25 downgrades as designed.
- Non-blocking nits: the `StretchTailRefusal` docstring still says "freeze-trunc only" (`tf_eos.py:203`) and the vl_wrap comment says "freeze-trunc undefined" (`:597`) — both stale since sec.71 delete-abs, now also trunc. Behaviour is unaffected; the docstring misdescribes the class contract.

## Check 5 — parser matrix, receipt fidelity, q2 genericity: DEFECT (non-blocking)

Core is correct; the defects are fidelity/readout warts that do not touch the preregistered medians.

**Parser matrix — exhaustive (verified by probe, not only by tests).** `STRETCH_KINDS` (:157-158), whitelist (:178), raw frames ∈ {0,25,50} (:183), trunc requires exactly 25 (:190-191), rate-slow exactly 0 (:192-193), trim-flag combinations refused for all non-0 kinds (:194-198), `=` forms refused (:172-174). Probes on HEAD all SystemExit as required: `trunc+50`, `trunc+0`, `rate-slow+50`, `rate-slow+25`, `trunc+--trim-frac`, `rate-slow+--trim-frac`, `rate-slow+--silence-continue`, `trunc+--trim-content-end 1`, both `=` forms, case variant `Trunc`. `rate-slow` with explicit `--stretch-frames 0` accepts (the sec.71b entries pass it explicitly). `stretch_plan` independently re-validates frames (:222-229) and kind (:219-220, hardcoded tuple — drift would fail closed). Plan-level probes: `trunc frames=50` → ValueError, `rate-slow frames=50` → ValueError, `trunc tend=26` → manip 1.

**Endpoint/window logic — generic over manip_tend, no +25 assumption.** `stretch_endpoint` computes `d_orig`/`d_manip` from tend_eff/manip_tend directly (`tf_eos.py:323-324`) and delegates the window to `silence_endpoint(logits, manip_tend, silence_len)` (:334). Probe: trunc (tend 100, manip 75) firing at manip+1 gives `d_orig=-25, d_manip=0, window_fired=True`; firing at tend_orig+1 gives `d_orig=0, d_manip=25` — exactly the preregistered discriminating offsets (sec.71b predictions, `docs/SUPERVISED_TRACK.md:3322-3328`). Rate-slow firing at manip+1 gives `d_orig=+25` (=tend//4) as predicted. `q2_readout` contains no hardcoded 25 in endpoint logic: it medians trace-provided `d_orig`/`d_manip`/`window_fired` generically (`q2_readout.py:155-163`); the only `25` literals are the frames-matrix suffix rule (:35) and a word substring. `cell_name` (:32-37) + `KIND_TO_CELL` (:26-29) + `CELLS` (:24-25) map trunc→`trunc`, rate-slow→`rate-slow` correctly (probed, incl. freeze50/freeze-trunc50 suffixes unchanged).

**Non-blocking defects:**

a. **`trunc_len` dropped from the on-disk trace row.** The plan emits `"trunc_len": 25` (`tf_eos.py:245`) and it reaches the in-memory arm via `stretch_info.update(plan)` (:622), but the trace-row construction (:790-798) copies an explicit field list without it; `grep trunc_len` confirms no other write. The value is reconstructible on disk as tend_eff−manip_tend=25 given kind+frames, so no information is ultimately lost — but the row is not a faithful copy of the plan the way every other plan field is. Fix when convenient: add `"trunc_len": arm.get("trunc_len")` to the row.

b. **q2 pre-insert identity degenerates for ins=None cells.** First loop (`q2_readout.py:112-114`) skips rows with `ins is None`, so trunc/rate-slow report `checked=0, divergent=0` in the summary — transparent in JSON if inspected, but reads as "verified" if only the headline is quoted. Denominator loop (`:134-135`) falls back to `ins or 0`, comparing only `logits_exact[:1]` (the boundary logit, no injection). A stronger generic check exists and is not taken: trunc's whole prefix up to manip_tend is base-identical by construction, and rate-slow's prefix up to the first duplicate (stream position 4) is too. Current form cannot false-exclude except on a genuine boundary-logit divergence, and cannot false-include into medians beyond the `stretch_applied` gate — hence non-blocking. The stream-assembly correctness it fails to police is pinned by unit tests instead (check 6).

c. **`n_insert_censored` counts every trunc/rate-slow row.** `fire_during_insert=None` means "no insert exists" for these kinds (endpoint guard `:326`), not "insert censored by run length"; q2 sums None as censored (`q2_readout.py:159-160`). The field will equal n_primary for both new cells. Cosmetic for the preregistered medians; misleading if quoted as censoring.

d. **Refusal-branch trace `ins` semantics differ by kind.** vl_wrap overwrites `stretch_info["ins"]` with the clipped midpoint on refusal (`tf_eos.py:606-608`), so a refused trunc row carries a midpoint `ins` although its plan semantics are `ins=None`. Safe today because all consumers gate on `stretch_applied`/`tail_refused` first (q2 `:92`, `:107`), but a future consumer reading `ins` unguarded would misread trunc refusals. Same pre-existing pattern as freeze-trunc refusals.

Receipt aggregates are generic and correct for the new kinds: `n_stretched`/`n_stretch_unapplied`/`n_stretch_tail_refused`/`n_stretch_clipped` (`tf_eos.py:726-739`) key on `stretch_applied`/`tail_refused`/`tend_eff`, all present for trunc/rate-slow; the legacy `n_trim_clipped` correctly excludes stretch runs (:714-719). TF_MARKER/TF_RECEIPT record kind+frames pass-through (:463, :694).

## Check 6 — tests and mutants: DEFECT (non-blocking coverage gaps); suite green

Run as specified (local Mac):

```
$ python3 -m pytest -q tests/test_tf_eos_stretch.py tests/test_tf_eos_v3.py tests/test_eos_replay.py
........................................................................ [ 79%]
...................                                                      [100%]
91 passed in 1.16s
```

The delta adds `test_sec71b_trunc_and_rate_slow` (`tests/test_tf_eos_stretch.py:292-322`, incl. parse matrix, plan values, stream shape/content, refusals) plus `test_review_mutants_boundary_and_ftrunc50_stream` (:274-289, sec.71 regressions). Mutants executed in `/tmp/mut_tf71b/` (perturbed copies of `tf_eos.py`, run with `-k "sec71b or review_mutants"` — only the two new tests):

| Mutant | Perturbation | Result |
|---|---|---|
| M1 | dup condition `i%4==3` → `i%4==0` | KILLED |
| M2 | rate plan `tend//4` → `tend//5` | KILLED |
| M3 | trunc refusal `tend<=25` → `tend<25` | KILLED |
| M4 | trunc manip `tend−25` → `tend−24` | KILLED |
| M5 | trunc plan `ins=None` → `ins=0` | KILLED |
| S1 | parser trunc `frames!=25` → `frames not in (25,50)` | **SURVIVED** |
| S2 | trunc refusal `tend<=25` → `tend<=26` | **SURVIVED** |
| S3 | vl_wrap `trail=50` → `trail=25` for trunc | **SURVIVED** |
| S4 | `silence_latents` threshold `n>37` → `n>1000` | **SURVIVED** |
| S5 | long-branch source `sr*6` → `sr*3` | **SURVIVED** |

- S1/S2 are genuine pure-test gaps: no test asserts parse refusal of `trunc+50`, and no test pins the applies-side boundary tend==26 (the sec.71 delta added exactly such a boundary+1 test for delete-abs at :276-280; sec.71b has only the refused side at 25). The shipped code is correct on both points — verified by direct probe above (trunc+50 SystemExit; tend 26 → manip 1) — so these are one-assertion test fixes, non-blocking for the results.
- S3–S5 survive structurally: `vl_wrap` and `silence_latents` are nested inside `main`→`load_tf` (`tf_eos.py:483,533,557`) and are unreachable from the pure test harness without a model. No pure test covers the trunc trail length, the long-branch threshold/source, `stretch_endpoint` for trunc/rate-slow, or q2 `cell_name`/identity for the new kinds. The code is correct on inspection for S3–S5, but only the worker smoke can execute them — see NOT-verified.

---

## NOT verified

1. **Any DGX/GPU execution.** `vl_wrap`, the hook path, and the receipt loop with trunc trail=50 and rate-slow streams have never run on a worker in this review. The first sec.71b worker entry (smoke) is the gate for all of it.
2. **Real Mimi encode yields behind threshold 37.** That a 3 s encode yields ≥37 frames and a 6 s encode ≥50 frames is inferred from FPS=12.5 arithmetic, not measured — no model exists on the development Mac. If the 6 s yield were <50, the first trunc item would fail loudly with RuntimeError (`tf_eos.py:552-554`), not silently.
3. **Device placement in rate-slow stream assembly** (`tf_eos.py:307`): `gt[torch.tensor(idx)]` builds a CPU index tensor; whether the worker's GT latents live on CPU (as all predecessor slicing code implicitly assumes) was not checked. A device mismatch would crash the first rate-slow item visibly at smoke, but it is unverified here.
4. **Bit-identity of latents between 3 s and 6 s silence encodes** — not needed for any reachable predecessor cell (n≤37 keeps the 3 s source by construction), and not measured.
5. **q2_readout on real sec.71b traces** (cell loading, denominators, medians) — code-read and `cell_name`-probed only.
6. **Deployment wiring** (`make_s71b_entries.py`, staged tf_eos path/hash recorded in STATE): read statically only — entries pass `--stretch-kind trunc --stretch-frames 25` / `--stretch-kind rate-slow --stretch-frames 0`, both probed accepted above. Queue behaviour, staged-file hash equality on the worker, and readout-on-worker chaining were out of this diff's scope and not checked.

## Bottom line

No blocking defects. The sec.71b arithmetic, boundaries, parser matrix, trailing-silence observability, downgrade coherence, and generic endpoint/readout clocks are correct as implemented and match the preregistration. Recommended non-blocking follow-ups, in order: (1) add the two missing pure assertions (`trunc+50` parse refusal, tend==26 applies) to kill S1/S2; (2) copy `trunc_len` into the trace row; (3) make q2's identity summary say "not applicable (no insert point)" instead of checked=0 for ins=None cells, and exclude no-insert kinds from `n_insert_censored`; (4) refresh the stale "freeze-trunc only" docstring/comment. Items (1)–(4) do not change any preregistered prediction or denominator.
