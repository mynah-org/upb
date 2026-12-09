# PREREG B30 - matched joint consolidation with targeted replay (weekend DGX2, written 2026-12-04 ~22:00 UTC, before any
B30 training or B25 readout)

Authority: DGX2_PLAN_REVISED.md section B30. New research lineage with its own gates; run/cum_tk3, selector entries and
the production admission path are untouched; old C-MERGE / A2 artifacts are evaluation-only.

## Data (frozen: weekend/shared/joint/SHA256SUMS, EXPOSURE.json status PASS; builder wk_b30_build.py)
- Both arms: 300 Tamil (150 train_target + 150 train_twin of run/ta3) and 300 Kabyle (150 + 150 of run/kab1c) viable rows
  (in the manifests, <= 20 s, with a trainer-assigned prompt, speakers disjoint from every Tamil / Kabyle eval item),
  identical in both arms; 480 replay positions from the union of the corrected ta3 / kab1c replay pools, stratified by
  language (pool-proportional), seed 20261201.
- Targeted arm: 96 positions in pl / es / it / nl / pt (the Polish and F-divergent languages; quotas 21/18/17/19/21)
  replaced by unused rows of the same language and duration bin with the highest enrichment score (adjacent identical
  vowel nuclei = vowel-repeat opportunities, + short < 3 s, + vowel-final). Realised: unique rows 1080 / 1080, replay
  frames 38,375 vs 38,525 (0.39 %), identical language and duration-bin counts, enrichment mean in the five languages
  5.32 -> (targeted) higher (EXPOSURE.json). Voice cohort matching = same language and same MLS / CV speaker pool; speaker-
  group quotas beyond language are NOT separately matched (reported limitation).
- Exclusions: every eval filename (ta3_x / kab1c_x / cmerge / u7 / weekend dev-hold-stress), every Tamil / Kabyle eval
  speaker, the stress keys' MLS speakers (pl__3492_* etc.) and sentences (incl. the Polish item, its family and prompt);
  audio-hash screen: 18 replay pool rows whose audio or assigned prompt is byte-identical to an eval / stress audio or
  prompt were removed (earlier attempts moved aside under regression/weekend_dgx2/smoke/joint_attempt*); 0 clashes left.
- STIT preflight (stit_preflight.sh) on both arms' used rows must exit 0; STIT phonemes inventories of both arms are
  compared (coverage loss = a phone present in uniform and absent in targeted, per language) and reported.
- Data gate = the trainer's own loader in the dry run: rows target 600 / replay 480, no row dropped.

## Init (decided once, before either run, by b30_train.sh from out/B25_dev/DECISION.json)
(.75,.75) scratch base iff c75_75 has point gains over Mixed23 on kab q|k and ta ɻ|r, parity PASS, clip not FAIL and no
stress severe signature; else Mixed23. Scratch base = Mixed23 + c75_75 delta (fp32), disposable, under weekend/shared/init/.
Evaluation exports = effective final weights - immutable Mixed23 (fp32); numeric parity (Mixed23 + export vs scratch base +
trainer delta) <= 1e-5 max abs, else INCONCLUSIVE. Full-EOS generation parity of the export is covered by the 12-clip
bitwise control tie (same generator) only for the controls; for the export itself: NOT RUN (numeric parity only).

## Training (identical except the replay list)
train_r1_twin.py (KC recipe): 600 steps, checkpoints 300 and 600 (600 decides), batch 8, target share .5 (~25 % per donor),
LoRA r16 alpha 32 on all 24 layers + table (10,394,624 trainables asserted in the dry run), lr 1e-4 / 2e-4, warmup 200,
cfg dropout .2, w_eos .1, w_preserve 0, seed 20261201, max target 20 s, prompt 5 s, UPB_TRIM_SILENCE=0.10,0.15, stock EOS
head frozen, KC h:ħ hinge (w 5e-4, margin 6.0) on Kabyle target rows in both arms. Dry run per arm: two steps, step-0
parity 0 (zero init), restoration PASS.

## Evaluation and decision (dev only; hold untouched)
Both 600-step endpoints rendered on the B25 dev panel (seed 11) and the stress keys (seeds 11/12) with wk_gen.py; B25 dev
controls (base / B11 / KC) reused after a 12-clip bitwise re-render tie (FAIL -> INCONCLUSIVE). Readout = wk_readout.sh
(frozen cmerge_readout per arm + triage), WK_SELECT=b30. Rule: an arm clears dev if every evaluable cell passes
(delta d vs single lower 95 >= -.10, FA rise upper 95 <= +.10, denominators agree), point gains over Mixed23 on q|k and
ɻ|r, and no known severe harm (net-harm lower 95 <= +.05; unconfirmed stress signature -> PASS_PENDING_LISTEN). Among
clearing arms advance the lowest paired severe-case rate (net harm, all groups), then the best worst native lower bound.
Targeted vs uniform: paired clip-tail difference (net harm targeted vs uniform on the same dev and stress keys) reported
with its interval; without a positive-confidence reduction the intervention gets no credit (direction + uncertainty only).
FAIL on severe harm or native loss -> the B25-qualified comparator stays eligible for B40; INCONCLUSIVE -> B40 with the
qualified B25 arm if one exists; neither -> B40F (controls only).

## Amendment (2026-12-04 ~22:10 UTC, before any B25/B30/B40 generation): stress set v2
The named stress set adds the coordinator triage continuation / re-reading keys fr__10065_10039_000443, fr__11954_7727_000042,
pl__3492_2857_000012, pl__3492_2857_000038, pl__7014_6254_000414 (seeds 11/12); splits rebuilt by the same rule (hold unchanged in
counts, dev legacy re-drawn). Per clip the triage also reports the repetition_check cues (loop >= .75, stationarity >= .30,
vowel-run excess >= 4), item1_type and continuation, all UNCALIBRATED triage signals; on stress keys an item1_type /
continuation signature on the candidate (and not on Mixed23) is an unconfirmed severe signature (PASS_PENDING_LISTEN).
Success direction for targeted replay: removing these signatures while keeping the native contrasts.
