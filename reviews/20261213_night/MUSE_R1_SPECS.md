Read-only spec review — checking the three new queues against `run.sh`, `entries.py`, and sections 17.1/18 for signature, EMA, collision, and dependency errors.

R1 arm pattern matches K0Xb so far; now verifying the F2c external dependencies actually exist in the queued specs.

Found a panel-path difference between the w1/w2 K0X specs to check; now scanning all three specs for output-directory collisions.

## Review: R1 + F2c queue specs (read-only)

**Verdict: no substantive spec error found.** One dependency needs a pre-queue check on worker 1 (below).

### Argument order/count — PASS
All entries match `experiments/nc1/run.sh` signatures exactly:
- `train` (run.sh:5,49): ARM, PARENT, then acquire3 options — `spec_w1_r1.json:8-30` / `:144-166`, identical order to K0Xb (`spec_w1_n2.json:8-30`).
- `gen` (run.sh:8,53): 5 args ARM CKPT PANEL PANEL.jsonl REV — all R1 gens.
- `preserve` (run.sh:14,70): 3 args ARM CKPT REV — R1 PVs and F2c PVs.
- `gen-lang` (run.sh:20,81): 6 args ARM CKPT PANEL_NAME PANEL.jsonl LANGS REV — `spec_w1_f2c.json:8-15`, `spec_w2_f2c.json:8-15` correct.

### EMA / RAW naming — PASS
- R1: every `gen`/`preserve` has ARM `*-EMA` **and** `UPB_GEN_WEIGHTS=ema` (e.g. `spec_w1_r1.json:41,49`) — the paired combination run.sh:38 requires. Trains correctly carry neither (run.sh:40 would refuse it); `--parent-weights ema` is the trainer arg, as in K0Xb.
- F2c: neither env nor `-EMA` arm (`spec_w1_f2c.json:9,25`) — RAW on purpose, as §17.1 (`docs/SUPERVISED_TRACK.md:899`) specifies; a mismatched pair would be refused at run.sh:39.

### Output-directory collisions — PASS
Per run.sh:53/70/81 (`gen`→`ARM/gen_<panel>`, `preserve`→`ARM/gen_pv`, `gen-lang`→`ARM/gen_<name>`):
- R1: `RM14k-EMA/{gen_zx,gen_qx,gen_sx,gen_pv}`, `RM13k-EMA/{gen_zx,gen_pv}`, mirrored for RM2 — all distinct; 3k/4k separated by arm name.
- F2c: `FX3/gen_fr3000` and `FX33k/gen_pv` (vs existing `fr500/1000/2000/4000`, `FX34k/FX32k` in `spec_w1_f2.json`); `FX3b/gen_fr3000`, `FX3b3k/gen_pv` mirror on w2. No overlap.

### RM1/RM2 vs K0Xb — PASS, two LOW non-recipe diffs
Allowed diffs only: seed (RM1 `20261209` at `spec_w1_r1.json:24`; RM2 matches K0Xb's `20261210`), `--max-replay-rows 100000` vs `3000` (`:15-16` vs `spec_w1_n2.json:15-16`), `--save-every 3000,4000` vs `2000,3000,4000`. Panels: HX@4k and QX@3k dropped — exactly §18's list (4k: PV+zˤ+q+sˤ; 3k: PV+zˤ, track:921-922). All retained entries keep K0Xb's panel paths, REV `c89b99e`, gpu_h, env.
- LOW: train `gpu_h` 1.4 vs K0Xb 0.8 (`spec_w1_r1.json:31,167` vs `spec_w1_n2.json:31`) — estimate only, no trainer effect.
- LOW: `RM2-TRAIN` depends on `RM1-TRAIN` (`spec_w1_r1.json:172-174`); K0Xb had no dependency. Serialisation only; a failed RM1 would block RM2.

### `--max-replay-rows 100000` — PASS in launcher (INFO caveat)
Nothing in `standalone/run_train.sh` refuses, clamps, or rewrites it: only `--steps`/`--save-every` are parsed (`:17-20`), the default save append is skipped since `--save-every` is present (`:41`), and `"$@"` passes verbatim to `acquire3.py` (`:55-57`). Precedent: `--max-donor-rows 100000` already runs in FX3 (`spec_w1_f2.json:14`; training since 12:08, track:884). Caveat: `guards.sh` (sourced run_train.sh:9,12) and the trainer are not in this workspace — NOT VERIFIED there; with pool = 11,412 rows (track:917), 100000 is non-binding iff the trainer truncates the pool to the cap.

### Dependencies
- R1 internal deps all resolve within the spec (`entries.py:33` prefixes → `SA-r1-*`).
- `SA-f2w2-FX3b-TRAIN` (`spec_w2_f2c.json:18,31`) provably exists: tag `f2w2` + id `FX3b-TRAIN` in `spec_w2_f2b.json:2,6`.
- `SA-f2r1-FX3-TRAIN` (`spec_w1_f2c.json:18,31`): **MEDIUM (conditional)** — no repo spec renders this id (the w1 F2 spec has tag `f2`, rendering `SA-f2-FX3-TRAIN`); it rests solely on the documented worker re-render (`SUPERVISED_TRACK.md:884`), and `entries.py:33` passes `SA-` deps through with no existence check.

## MUST FIX
1. **Before queueing `spec_w1_f2c.json` on w1:** confirm `SA-f2r1-FX3-TRAIN` exists verbatim in w1's queue; if not, correct the two depends to the actual full id. (Also queue each f2c spec only on its own worker.)

No other MUST FIX items.