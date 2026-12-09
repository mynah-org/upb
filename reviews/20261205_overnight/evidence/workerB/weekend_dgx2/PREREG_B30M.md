# PREREG B30M - amendment to PREREG_B30 (written 2026-12-05 ~01:45 UTC, owner directive 01:40 UTC; before any B30 or
B30M result was seen)

Question: does targeted consolidation that STARTS from the strongest merged checkpoint recover the cells where the merge
lost against the specialists (ta ɻ|r, ta ɭ|l, kab ðˤ|ð) without losing kab q|k, compared with the merged start itself and
with the same consolidation started from Mixed23 (B30)?

- Start: the strongest merged checkpoint by STRONGEST_MERGED_RULE.md (declared before this amendment's results; applied to
  the preregistered seed-11 B25 dev readout) = c1_75 (1*B11 + .75*KC; min point gain over Mixed23 .316, cell ta ʈ|t;
  unconfirmed stress signature pl__3492_2857_000019 s12 item1_type + continuation, recorded). Preserved delta:
  weekend/shared/preserved_b25_merges/delta_c1_75.safetensors (sha 20e2e9f8, read-only, SHA256SUMS).
- Data, trainer, recipe, steps, seed: identical to the B30 targeted arm (weekend/shared/joint/targeted, plan sha 28569b3c;
  train_r1_twin.py KC recipe, 600 steps, checkpoints 300/600, 600 decides, seed 20261201). Scratch base = Mixed23 + c1_75
  (fp32, disposable, weekend/shared/init/); export = c1_75 + trainer delta relative to the immutable Mixed23, numeric parity
  <= 1e-5. Dry run: rows 600 / 480, 10,394,624 trainables, step-0 parity 0, restoration PASS.
- Evaluation: B25 dev panel seed 11 + stress seeds 11/12, same generator and settings; 12-clip bitwise tie to the B25
  controls; combined dev set = B30 dev set (base, B11, KC, uniform, targeted) + the merged start's B25 dev outputs (same
  generator, exact identity) + B30M.
- Decision rules: as B30 (frozen cmerge_readout vs the single specialists, B30 selection rule, dev clip rule). Primary
  paired comparisons, reported per cell with the paired item-cluster bootstrap of the same frozen readout (comparator in
  the "single" role): B30M - merged start (recovery = point delta d > 0 on ta ɻ|r, ta ɭ|l, kab ðˤ|ð with kab q|k lower 95
  >= -.10); B30M - B30 targeted (init effect at equal data / steps); B30M - B30 uniform (reported). Clip tails B30M vs
  merged start and vs B30 arms (net harm) reported. A recovery claim needs the lower 95 > 0 on the cell; otherwise the
  direction and interval are reported without credit.
- Optional second arm (upweighting the lost cells from specialist rows): NOT RUN tonight - it needs a new plan with its own
  exposure / STIT checks; recorded as BLOCKED (not prepared), candidate for the weekend.
- B40 eligibility: the B40 candidate is chosen from the dev decisions of B30 and B30M together by the B30 selection rule
  (PASS before PASS_PENDING_LISTEN, lowest paired severe-case rate, then best worst native lower bound); no candidate ->
  B40F (controls only).
