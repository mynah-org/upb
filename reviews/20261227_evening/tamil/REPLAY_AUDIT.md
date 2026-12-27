# Replay-pool audit for the Tamil screen — Mac-local (2026-12-27 evening)

Status: AUDIT ONLY. Zero SSH/network/GPU used. Question: did the Tamil
retroflex screen (TAMIL1 donor + TAMIL1FS0, 500 steps, seed 23) train
with an AR-protected replay pool, or did it inherit the KAEJ1
zero-AR pool (`replay_pvdeespt_trim`, 3,021 rows, 0 AR rows) that
KAEJ2AR2 was built to fix (S72-07)?

**Verdict (builder-code proof): inherited zero-AR pool.** The screen
builder clones the KAEJ1 entries and never replaces the replay
manifest (§1). The worker-side as-run census is **BLOCKED-absent**
locally (§3–§4): no `replay_pvdeespt*.jsonl` / `replay_plusar*.jsonl`
exists in this checkout. Do not quote AR retention for TAMIL1
checkpoints until §4 is run and `RETENTION_PANEL_PREREG.md` reads out.

## 1. Inheritance chain (file-level proof)

1. Screen templates are KAEJ1, not KAEJ2AR2:
   `reviews/20261226_night/ta_prep/ta_screen_entries.py:45-46` —
   donor from `SA-E1-DGX-KAEJ1-TRAIN2`, FS0 from
   `SA-E1-DGX-KAEJ1FS02-TRAIN` ("Clones the proven ka screen shapes",
   `:4-6`).
2. `train_entry()` transforms exactly: gate stage VELDIST8→PLAST9,
   donor/dev/receipt `staging-ka1/`→`staging-ta1/`, donor language
   ka→ta, run name, steps 1000→500, saves 100/250/500/1000→100/250/500
   (`ta_screen_entries.py:86-94`). A repo-wide search for
   `REPLAY|replay` in that file returns **zero hits** — `UPB_REPLAY_MANIFEST`
   and `--replay-languages` pass through unchanged from the KAEJ1
   template commands.
3. KAEJ1's replay (frozen contract): `staging-step4/replay_pvdeespt_trim.jsonl`,
   languages en,it,hi,xh,yo,sw,cs,de,es,pt, max-replay-rows 4000
   ("identical to D3a", `reviews/20261225_phonetic/PREREG_V2.md:47`).
   Verified composition: 3,021 rows over sw/it/cs/pt/de/hi/en/yo/es/xh,
   **ZERO ar rows** (`reviews/20261225_phonetic/PREREG_V3_ARMITIGATION.md:6-8`;
   `reviews/20261226_macwindow/REPLAY_DESIGN.md:17,204`).
4. The AR-protected successor is a *different* manifest+entry set:
   KAEJ2AR2 commands pin
   `UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-ka1/replay_plusar.jsonl`
   with `--replay-languages …,ar`
   (`reviews/20261226_armitigation/ka_armit_entries.json:5`), built by
   appending a deterministic stride subsample (~360 rows, train file
   only, panel-disjoint, 62 speakers) to the 3,021-row base = 3,381
   rows (`reviews/20261225_phonetic/ka_replay_plusar_build.py:1-11`;
   `REPLAY_DESIGN.md:204`). Expected AR draws at the KAEJ recipe
   (D=6,000): 6000×360/3381 ≈ **639** (`REPLAY_DESIGN.md:205`).
5. Tamil screen dose is 500 steps (vs KAEJ 1000), so even under the
   protected pool the Tamil E[AR draws] would be ≈320 (D≈3,000 at
   share .25/batch 8 form) — but under the as-built inheritance it is
   **0**. The allocator audit independently records the 11-language
   protected composition (…+ar = 11 languages, 3,381 rows) vs the
   10-language base (`reviews/20261226_night/ALLOCATOR_AUDIT_PLAN.md:61-63`).

Caveat stated plainly: step 2 proves the *builder* inherited KAEJ1's
command strings. That the worker queue executed those strings
unmodified (no coordinator hand-edit) is itself a worker-side fact —
checklist item L1 (§4) closes it by reading the as-run
`staging-ta1/ta_screen_entries.json` + train `config.json` on dgx1.

## 2. Local search log (what was looked for, what exists)

Searched (Mac-local, this checkout): `replay_pvdeespt`, `pvdeespt`,
`replay_plusar`, `allocator_audit_out`, staging lists under
`reviews/`, `docs/`, `experiments/`, `PLAN.md`, `STATE.md`,
`FINDINGS.md`; filesystem glob for `replay_pvdeespt*.jsonl` /
`replay_plusar*.jsonl` (repo-wide `find`).

Found locally:
- Builder + prereg + design records (§1 items 3–4) and entry JSONs
  pinning the protected path (`ka_armit_entries.json:5,32`).
- Receipt stubs only: `REPLAY_DESIGN.md:511-514` already records
  "no usable replay/donor pool manifest exists locally…
  (`replay_pvdeespt_trim.jsonl`, `replay_plusar.jsonl`, `ka_donor.jsonl`
  are absent (only `…receipt.json` stubs under
  `reviews/20261221_trackc_review/export/…/20261219_step4prep/`)".
  Worker staging files named there: `staging-ka1/replay_plusar.jsonl`
  (3,381 rows incl. `duration`), 360-row AR subsample receipt,
  `staging-ka1/ka_donor.jsonl`.
- Allocator-audit plan expecting `staging-ka1/replay_plusar.jsonl`
  (wc -l = 3381) and a KAEJ2AR2 `config.json` with D=6000 steps
  (`ALLOCATOR_AUDIT_PLAN.md` §3 steps 0–1) — **prepared, not yet run**
  (its own status line); no `allocator_audit_out/` census was found
  locally.

Not found locally (BLOCKED-absent inputs to any numeric census):
- `replay_pvdeespt_trim.jsonl`, `replay_pvdeespt.jsonl` (untrimmed),
  `replay_plusar.jsonl` — zero files repo-wide.
- `staging-ta1/ta_screen_entries.json` (as-run Tamil entries),
  TAMIL1/TAMIL1FS0 train `config.json`, exposure receipts — worker-only
  (`NIGHT_NOTES.md` records outcomes; ledger S73-03 cites worker
  `staging-ta1/probe_*.json`).

## 3. Consequence (S72-07 archetype, measured precedents)

Zero-AR-replay KAEJ1 degraded AR dose-dependently (paired median
dPER +.022/+.042/+.062 at D250/D500/D1000; FS0 0.000 — donor-caused,
not drift); +360 AR rows (≈639 draws) restored AR completely (median
0.0000, aggregate −0.0053 vs +306 errors unmitigated)
(`CURRICULUM_DESIGN.md` §1.6; `PLAN.md` §13.31 S72-07 form;
`ALLOCATOR_AUDIT_PLAN.md` §1 anchors: 306 excess errors, vowel-
dominant +155). The Tamil screen ran the same unprotected shape for
500 steps from the AR-bearing parent D3A3000. **No AR numbers for
TAMIL1 exist locally — inventing any (draws, dPER, frame share) would
violate the task and repo rule 1.** Frame exposure (duration-weighted,
post-crop) of any AR rows is likewise unmeasured
(`REPLAY_DESIGN.md` §6 item 1).

## 4. LAN checklist (exact commands, worker via cpu.sh — coordinator runs)

Prerequisite: symmetric staging + hash-pin both workers (AGENTS rule
11); all CPU Python via `$STAGE/cpu.sh` (`$STAGE=~/fable-upb-staging`,
`docs/dgx.md`). Record every sha256 + interpreter/library fingerprint.

```bash
# L0 pin + locate (stop on mismatch)
export STAGE=$HOME/fable-upb-staging
cd ~/upb && git status --short && git log -1 --oneline
sha256sum reviews/20261226_night/ta_prep/ta_screen_entries.py \
  experiments/prosody/exposure_replay.py experiments/r9/next/exposure_audit2.py
ls -la ~/upb-runtime/staging-ta1/ ~/upb-runtime/staging-step4/ ~/upb-runtime/staging-ka1/

# L1 as-run replay manifest (the decisive read)
grep -o 'UPB_REPLAY_MANIFEST=[^ ]*' ~/upb-runtime/staging-ta1/ta_screen_entries.json | sort -u
# expect (inheritance hypothesis): .../staging-step4/replay_pvdeespt_trim.jsonl
# any other value refutes §1 step 5 — record it, do not paper over
CFG=$(find ~/upb-runtime/exp/nc1/TAMIL1-S23 -name config.json | head -1); echo $CFG
grep -o '"replay[^"]*":[^,}]*' "$CFG" | head -20   # manifest, languages, max rows, steps, share

# L2 language census of the as-run pool (CPU, manifest-only)
$STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/config_check.py "$CFG" /tmp/ta_config_check.json  # D assertion (adapt path if absent; else read config fields directly)
python3 -c "import json,collections; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; c=collections.Counter(r.get('language') for r in rows); print(sorted(c.items())); print('total',len(rows)); print('ar_rows',c.get('ar',0))"
# also: wc -l <ASRUN_REPLAY>; sha256sum <ASRUN_REPLAY>  (expect 3021 / 3381 + hashes)

# L3 expected exposure (allocator/exposure_replay forms, EXPECTED kind only)
$STAGE/cpu.sh ~/upb/experiments/prosody/exposure_replay.py --help   # confirm flags on deployed rev
# run with the TAMIL1 train config + as-run pool; record E[draws] per
# language + per critical segment (ar q/ʕ/ħ/ʔ; hi ʈ/ɖ/ɳ) labelled EXPECTED.
# APPLY THE 500-STEP D: do not reuse the 1000-step 639 figure.

# L4 frame exposure (duration-weighted, post-crop) — still open locally
python3 -c "import json; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; d=[r.get('duration') for r in rows]; print('duration present', sum(x is not None for x in d), '/', len(rows))"
# if durations present: sum by language; note crop (max_seconds/prompt_seconds)
# raises cropping_uncertainty only (CURRICULUM §2.2 step 6) — no invented correction.

# L5 close the loop
# compare L1/L2 against §1; then run RETENTION_PANEL_PREREG.md readouts
# (AR leg first). File census JSON + sha256s beside this audit.
```

Acceptance: L1 value + L2 counts + L3 EXPECTED draws receipted with
hashes on dgx1 (mirrored dgx2). Until then the correct citation is
"builder-proved zero-AR inheritance; worker census BLOCKED-absent".

## NOT verified

- As-run queue strings / train configs for TAMIL1-S23 / TAMIL1FS0-S23
  (worker-only; checklist L1).
- Any Tamil-screen AR draw count, frame share, or dPER (no local
  manifest, no retention readout run).
- Whether a coordinator hand-edit replaced the replay manifest
  post-build (would refute §1 consequence — L1 settles it).
- Allocator-audit execution (`allocator_audit_out/` absent locally).
