Independent read-only review of Block C1 — tracing specs, runner, exclusion, and decision rules against baselines.

Specs show 2 training arms with raw-primary panels and strength sweep. Now checking launcher guards, exclusion logic, and cleanup.

Exclusion strips stress and length but only on donor rows — replay and dev paths need checking. Now verifying baselines in §34.

Found a likely off-by-one: row 22 appears to be prenasalized, not pharyngealized (21). Checking prior uses to confirm.

Training guards pass on paper (full option names, save-every parsed). Checking default donor receipt and panel paths.

Dev/replay aren't filtered by exclusion — they don't train, but replay needs an audit. Now checking gate thresholds against quoted baselines.

Gates G1/G2 trace to plan_n2; G3's ðˤ cell is listed as rejected pooled — that makes G3 weak. Checking K0L recipe match.

Evaluator rev c89b99e and R6P gate check out in STATE. Re-verifying modifier row count once more before finalizing that blocker.

Dev set is eval-only (acquire3:704). One last check for any printed modifier list that could contradict my row count.

# Verdict: GO WITH FIXES

No specification argument needs changing. The training and generation entries are executable as written; the sweep row is correct. Queueing should wait only for cheap worker-side preflight (B1). Several decision rules must be amended **before any readout is seen** (R1–R3), otherwise outcomes B/C1/C2 are not decidable as written.

## 1. Execution — sound, with preflight owed

- **Step arguments match `run.sh`.** `train` = ARM PARENT + acquire3 options (`experiments/nc1/run.sh:49-51`); `gen` REV is 5th (`run.sh:53`, specs `:47` etc.); `preserve` REV is 3rd (`run.sh:70`, specs `:336`); `modscale` = ARM CKPT ROW SCALE (`run.sh:66-67`); `cleanup` = ARM (`run.sh:88`). No REV is passed to train/modscale/cleanup.
- **Guards pass.** All options are full names; `--parent-weights` is not caught by the forbidden-prefix test (`standalone/guards.sh:106-116`: `--parent` does not start with `--parent-weights`), and `--steps`/`--save-every` are unabbreviated (`guards.sh:113-114`). `--save-every 1000,2000` is read by `standalone/run_train.sh:19,41` and parsed at `upbn/acquire3.py:416`. Default donor receipt is verified fail-closed (`run_train.sh:31-33`, `standalone/receipts/kab_default.json:1-3`); stage `R6P` gate is recorded COMPLETE on both workers (`STATE.md:45`).
- **Comma survives.** `experiments/nc1/entries.py:22-25` expands `$HOME/` and `shlex.quote`s each arg, so `zˤ,sˤ` reaches the shell as one argument and is split at `acquire3.py:467` into two segments.
- **Modifier row 22 is correct (verified).** `MODIFIER_NAMES` is the sorted set at `upbn/schema_v3.py:42-43`; counting it (including `creaky`, `upbn/phonetics_v2.py:55`) puts `pharyngealized` at index 22. `derive_modscale.py:31,35` scales that row in raw and EMA weights; scale 0 is fine, refuses overwrite (`:25-26`), output `chimera.pt` matches `run.sh:67` and every spec gen path. Note it scales the row **globally** (all pharyngealised tokens in the utterance), unlike the token-local sweeps in readout §15 — comparisons to §15 are approximate.
- **Dependencies, arms, EMA, cleanup are correct.** Every gen depends on TRAIN or its derive; M150 cleanup depends on both its gens; 1k gens use the `checkpoint_001000.pt` that `--save-every` writes (`acquire3.py:800-801`). Cleanup targets only the `PXZS*-M*` dirs and removes only `*.pt` (`standalone/validation/cleanup.py:20-25`): generated audio/results survive for scoring, and `PXZS*/train/checkpoint_002000.pt` is untouched. The EMA arm pairs `PXZS*-EMA` with `UPB_GEN_WEIGHTS=ema` exactly as `run.sh:38-39` requires, into its own directory.
- **Panels per worker (not verified in this export):** W1 uses staging `kab_zx2/kab_sx2` + runtime `kab_hx` (`spec_w1_c1.json:46,61,76`); W2 uses runtime copies of all three (`spec_w2_c1.json:46,61,76`). Parent paths differ by design (verified peer copy on W2, `docs/MODEL_REGISTRY.md:18`). Nothing in `run_generate.sh` checks panel identity across workers (sha is only recorded, `run_generate.sh:30`), so equality must be preflighted — see B1.

## 2. Holdout — clean for the spellings that occur, with two unaudited paths

An unmarked item in revision 6 removes **every donor-train row containing a token whose key, after stress stripping (`upbn/phonetics_v2.py:420-422`) and `ː` stripping (`acquire3.py:470`), equals `zˤ` or `sˤ`** (`acquire3.py:467-472`, applied before the 3,000-row cap at `:474-475`). So stressed `ˈzˤ`, long `zˤː`, and doubled `zzˤ` rows are all removed. It does **not** remove, in principle: half-long `zˤˑ` (`ˑ` is not stripped), the alternate spelling `zˁ` (same feature, `phonetics_v2.py:35-36`, different key), or a token carrying an extra diacritic (`z̥ˤ`). `docs/NEXT_CYCLE.md:221-222` asserts no second spelling exists — plausible, but **not verified from this export** (no manifest included); NEON's pre-launch audit (`reviews/20261213_trackc/NEON.md:92`) is still owed. Audit by parsed feature, not string match.

- **Dev set:** `donor_dev` is unfiltered (`acquire3.py:466`) but eval-only (`:556,704`) — no gradient path, so it cannot contaminate the weights; its losses just must not be read as holdout evidence.
- **Replay pool:** unfiltered and trained on (`acquire3.py:477,752`). Default languages (`:77`) contain no Kabyle/Arabic, so leakage is unlikely — but this is asserted nowhere with a count. Include replay in the B1 audit. Prompt pool is drawn after exclusion (`:493`). The removed-row count lands in the run config (`:647`) — check it equals 1,218 before readout.

## 3. Rules — quantities exist; outcomes as written are not exclusive, and G3 is invalid

Quantities: the zˤ table does read the SEEN ðˤ (`experiments/nc1/analyze.sh:29` includes `ðˤ|ð`; `experiments/r9/next/joint_table.py:29-32` returns marked/decoded/joint plus twin fields); plain s is the twin on the sˤ table (`analyze.sh:31`); decoded z and joint are available per strength from each `M*` arm **if** those arms are passed to `analyze.sh`; L = marked(1) − marked(0) is available from `PXZS*-ZX` and `PXZS*-M000-ZX`. Frame-cap counts come from `analyze.sh:46-52`. The PV generations, however, are never scored by `analyze.sh:22` (zx/sx/hx/qx only) — parent-language numbers are undecidable unless a preserve scorer is specified.

Baseline quotes that check out exactly: twin zˤ marked 104/108/121, decoded 117/41/76, joint 80/25/65 (`NIGHT_READOUT.md:681-683`); twin sˤ marked 0.33/0.53/0.60 (`:435,617-618`); parent marks 38 and 8 (`:672,690`); K0L/K0Lb zˤ marked 121/111 (`:1375-1376`); G2 z bars match `experiments/nc1/plan_n2.json:11-12`. Two do not: `NEXT_CYCLE.md:213` quotes seen sˤ as “26/27”, but §34's joint sˤ is **23/22** (`:1375-1376`) — clarify marked-vs-joint or correct it; and G3's “parent 4, K0L 22, K0Lb 24” for ðˤ appears in none of §§16/22/34 (no ðˤ column there) — provenance owed. (The ðˤ numbers at `NEXT_CYCLE.md:108` are a different quantity, joint counts.)

Most severe rule defects:

1. **G3 rests on a rejected cell.** `docs/evaluation.md:7-8`: `ðˤ|ð` pooled is rejected → “INCONCLUSIVE”. A pooled marked count ≥16/27 cannot gate outcome B. Use the validated ħ|h cell on the generated hx panel (`analyze.sh:39`), or position-stratified ðˤ cells, with thresholds taken from the c8 tables; keep pooled ðˤ exploratory.
2. **Outcomes overlap.** Counterexamples under the text at `NEXT_CYCLE.md:242-250`: (a) mean joint 40, L=20, s=5 at both strengths → B (via “or L<30”) **and** C2 (30–59); (b) joint(1)=50, joint(1.5)=70/decoded 110, s=10 → C1 **and** C2 (“anything else… z and s disagreeing”); (c) joint(1)=20, L=10, joint(1.5)=70 → B's L-clause vs C1, contradicting `:257-258`; (d) G1 fails, G3 passes, counts low → B (only G3 named) vs NOT READABLE (`:235,250`). Fix: explicit precedence (NOT READABLE > A > C1 > B > C2), define L and B's per-strength quantities as two-seed means, and subordinate/drop B's L-only trigger.
3. **No coverage gate.** Denominators 150/57/24/45 assume full scoring; `joint_table.py:24-27` exposes read/scored counts — require them, else NOT READABLE.
4. **Prediction (iv) is incoherent:** (iii) caps sˤ joint at 18, but A requires ≥20, so “C2 or A at its lower edge” cannot co-hold with (ii)+(iii). Amend. Predictions (i)–(iii),(v),(vi) are genuinely falsifiable. Also undecidable by design: sˤ lane effect (no M000-SX; NEON proposed one, `NEON.md:102` — rules don't need it), sˤ at 1.25, and frame-cap at strengths >1 (C1/B at 1.5 are ungated).

## 4. Matchedness — a bundle comparison, not a twin-term isolation

Matched: parent (W2-HYBRID, EMA start), joint scope, 3,000/3,000 caps, `flow-batch-multiplier 4`, same panels, RAW primary, evaluator bundle with byte-identical `upbn/` (`reviews/20261213_ema/RECONCILIATION.md:14`). Bundled differences vs the twin partners (§§16/22, §24): **2,000 vs 1,000 steps** (double main donor/replay draws), **twin-weight 0 vs 1 plus its 4 targeted contrast rows/step** (`acquire3.py:96,759-767` — total donor presentations are both ≈8,000, composition differs), trainer revision 6 vs the partners' era (bit-identical-when-off is asserted at `run_train.sh:2-3`, not GPU-verified here), and seed pairing is nominal only (20261209/20261210 vs three twin seeds; rules use unpaired two-seed means). The 1,000-step checkpoint inside a 2,000 run is not a matched 1,000-step twin run. Therefore A/B can only compare *recipes-as-bundles* (plain@2000/K0L vs twin@1000) on one parent/language — already scoped at `NEXT_CYCLE.md:255-258` — not “the twin term is inert/necessary”, not plain@1000, not hybrid-vs-flat. Outcome B's follow-up must **train** a twin arm at 2,000 steps; the existing twin checkpoints have no 2,000 weights to “re-read” (`:253-254`).

## Fix list

**Before queueing**
- **B1 (preflight, expect no spec change):** on both workers — sha256 of parent checkpoints equal; zx/sx/hx panel files identical in content across workers (or token counts 150/24, 57/45, 72/31); exclusion audit by parsed pharyngealised-z/s tokens over donor-train **and replay** manifests = 0 remaining (catches `ˁ`, `ˑ`, extra-diacritic spellings), confirming 1,218 removed. If the audit finds spellings, extend `--exclude-donor-segments` in both specs first (excl items are not length-stripped, so list each spelling).

**Before readout (amend `NEXT_CYCLE.md` C1; no GPU impact)**
- **R1:** outcome precedence and definitions per §3.2; apply coverage/frame-cap checks at any strength used for C1/B.
- **R2:** replace G3 with a validated seen check (ħ|h) or stratified ðˤ; add coverage gate; correct the sˤ 26/27 quote and supply G3 provenance.
- **R3:** name the exact `analyze.sh` arm list (PXZS*, *-1k, *-M000/050/075/125/150, *-EMA) and the PV scoring step; verify `donor_rows_removed_excluded=1218` in each train config before applying outcomes. Fix prediction (iv).

**NOT VERIFIED here:** worker-side files (parents, panels, manifests, gate freshness), probe scorer's ðˤ inventory, revision-6 bit-identity claim. Gate failures on any of these fail closed in the launcher; they would waste queue time, not produce wrong numbers — once B1 passes, the entries will run as intended.