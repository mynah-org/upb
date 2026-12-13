Read-only review — checking the F2 readout chain and queue specs against §16–17, most severe first.

§17 and §16 located; C1-F not in that doc under that name — searching the workspace for it and reading `run.sh` signatures.

The `a` check (7×`FX3-`) is computed but unused in the break — tracing whether that and other unchecked paths can still yield `f2.DONE`.

A0B0 and N2c match §16/16.2 on inspection; now verifying C1-F panels against block C1's spec and F2b against §17.

Read-only review; nothing modified. Most severe first.

## CONFIRMED DEFECTS / GAPs — `experiments/nc1/readout_f2.sh`

1. **CONFIRMED DEFECT — stale recognitions can produce `f2.DONE`.** `preserve_score.sh:18-19,24`: if the generation is absent it `continue`s, leaving any old `recognition.json` on disk; if present it skips scoring whenever `$O/recognition.json` exists. `readout_f2.sh:42-43,48,50,53,57-58` then only tests `-s` on those files, and `:61-62` writes DONE if NOTES is empty. No check of `source_hashes.sha256`, timestamps, or the generation's recorded weights. So a regenerated, wrong, or orphaned recognition (including pre-existing FR3 `:53` and G1-EMA `:58`) is paired and accepted. Absent staleness, missing files do fail closed via the pair loops.

2. **CONFIRMED DEFECT — local SKIPPED masking.** `readout_f2.sh:25,29,34`: SKIPPED counts as “final,” and the not-passed awk exempts *all* local SKIPPED. Only the duplicate `SA-f2r1-FX3b-*` entries should be exempt; SKIPPED `FX3` training/generations are masked too. Combined with (1) this is a clean DONE-on-nothing path.

3. **GAP — peer not-passed list can be silently emptied.** `readout_f2.sh:20,34`: `P()` discards ssh stderr (`2>/dev/null`) and the exit status of the `{ Q|awk; P|awk; }` group is never checked. An ssh failure at that instant erases peer FAIL/SKIPPED entries. Downstream fetch usually catches this; with stale/present artifacts it does not.

4. **GAP — peer parent generations are not verified the way French ones are.** French fetch is unconditional and noted on failure (`readout_f2.sh:37-38`; checksum verification in `fetch.sh:99-108`). Parent panels go through `preserve_score.sh:17-18`, which fetches `gen_pv` only if locally absent and ignores the return code — a locally present FX3b `gen_pv` is never compared with the peer. Related: `fetch.sh:69` trusts a local directory when the peer lacks it, wrong direction for peer-only FX3b arms.

5. **GAP — dead wait-gate.** `readout_f2.sh:29`: `a` (the 7-entry `SA-f2r1-FX3-` check) is computed but the break requires only `a2==0 && b==0`, a total-count prefix check that cannot detect a wrong 20-entry split.

6. **NOTE — anchor baseline assumed, not established.** G1-EMA is never scored by this run (`:43` scores six arms; `:58` consumes pre-existing `$X/G1-EMA/preserve/recognition.json`), and its identity/counts against §17 rule 3 (`docs/SUPERVISED_TRACK.md:828-829`) are unchecked. Instance of (1).

7. **NOTE — not produced:** EMA-curve pair (EMA 4000:2000) and parent EMA-vs-raw pair; §17’s trailing-non-speech and seed-shared-frame numbers (`:810-812`). Levels exist in the preserve logs; the §17 rules table is raw-based, so I do not count these as missing rule pairs.

**Checked correct:** path convention matches exactly — `preserve_score.sh:15` (`dirname(G)/${ARM}_preserve`) vs `readout_f2.sh:39-40`, EMA included, and plain-arm parent paths (`preserve_score.sh:16` vs `:57`). Pairing direction is candidate:baseline everywhere: step pairs `:47-48`, EMA:raw `:50`, FX3:FR3 `:53`, arm:anchor_EMA `:58`, consistent with `paired_recognition.py:112-115`. Exit 4 is handled: any nonzero from `paired_recognition.py` (incl. 4, `:129`) becomes a note at `:55/:60` → FAILED, with tables kept.

## Queue specifications

- **GAP — `spec_w2_f2b.json:34-37`** writes `$HOME/...` in donor *env* vars, the exact pattern §17 records failing (`SUPERVISED_TRACK.md:840-842`: queue tool expands arguments only). Queued verbatim it would fail the donor guard. The rendered peer queue is not in this workspace, so whether absolute rendering was applied there is NOT ASSESSABLE.
- **No other defects found** in any of the four: arities match `run.sh` (`gen` :53, `preserve` :70, `gen-lang` :81); every `*-EMA` arm has `UPB_GEN_WEIGHTS=ema` and vice versa, trains/smoke have neither; no two entries write one output directory (outputs are `$X/ARM/gen_PANEL` / `gen_pv`, all distinct); every `depends` resolves inside its own spec.
- `spec_w2_n2_a0b0.json`: recipe matches §16 table (`:661`) — seed 20261209, from A0 EMA checkpoint 2000 (`:10,21-22`), exclude string, saves 1000/2000; final panels zx/qx/sx/hx/pv and 1k zx/qx/pv match §16 `:671-672`.
- `spec_w1_n2c.json`: differs from K0Xb only by seed 20261211 (§16.2 `:769-770`); 13 entries with correct final/3k/2k panel sets (2k unconditional, as amended).
- `spec_w2_c1f.json`: smoke gates both trains (`NEXT_CYCLE.md:325-326`); seeds/parents/recipes match `:321-324`; panels zx/sx/hx@2k, zx/sx@1k, parent, zx-EMA match `:327-328` (no QX by design — hx is the ħ/q sub-panel, `:231,239-240`); correctly no sweep.
- `spec_w2_f2b.json` (apart from the env item): identical recipe/panels to w1 FX3b and §17 `:803-805`, 10 entries, correct arm/checkpoint/panel pairings — except the worker-2 mirror parent path (`FROM-PEER/...`, `:10`).

## MUST FIX

1. Force freshness/provenance for every recognition (re-score, or verify source hashes + recorded weights vs the current generation) — including FR3 and G1-EMA — before pairing or DONE.
2. Exempt only `SA-f2r1-FX3b-*` SKIPPED duplicates; require the 7-entry check in the wait break (or use spec-based `queue_final.py`).
3. Make line 34 fail-closed on Q/P exit status; a peer listing failure must note/fail.
4. Fetch FX3b parent `gen_pv` directories unconditionally like the French ones, check returns, verify recorded weights.
5. Verify/record the rendered w2 f2b queue with absolute donor-env paths.

## NOT ASSESSABLE

No execution was performed (read-only, no shell). Not in workspace / unverifiable here: `qstat.py` output format, queue-tool dependency and `$HOME`-rendering semantics and the rendered SA queues, `queue_final.py` (referenced by `readout_ema.sh` but absent from the export), trainer defaults/arg parsing (e.g. omitted `--lr-min-ratio`), `score_recognition.py` partial-write behaviour, STIT internals, and existence/hashes on the workers (panels, anchor mirrors incl. W2-FLAT, FR3 and G1-EMA pre-existing recognitions, peer `~/upb-runtime` layout).