# Cross-project evidence review 2: pocket-duplex → UPB (2026-12-17, follow-up)

Scope: read-only delta verification since `reviews/20261217_duplex/REPORT.md`
(first report, file mtime 2026-12-17 17:28, committed UPB-side in
`996fb6ae` 18:33). Duplex delta reviewed: commits `481c851`→`c85b877`
(17:40–21:13, waves 4–9 + trained Q3, N4/N6, Q4/Q6, factorial, Mimi/batch
corrections, dialogue v3/v4, slim/E-1, harness audit). One untracked duplex
file (`experiments/q35_e1_faithful.py`, post-HEAD) was **not** reviewed.
No edits outside this directory, no commits, no GPU, no queue/worker writes.
Worker access was **not needed this round** (see §Method): every UPB-side
fact below is decidable from this repo at HEAD `3bbe3dd8` plus the duplex
staged preview copy.

Verdict taxonomy (tasking): **CONFIRMED** / **CONFLICTING** / **UNVERIFIABLE**,
always judged against UPB code/artifacts, with evidence pointers.
CONFIRMED means the duplex statement is accurate as scoped; it does not imply
any UPB action (the first report's CONSISTENT-NO-ACTION cases land here).

## Bottom line

| # | New claim (since report 1) | Verdict |
|---|---|---|
| N1 | Forked-panel frame anomaly resolved (text-swap control) | **CONFIRMED** (duplex correction; closes report-1 §6 item 2) |
| N2 | First trained Q3 retention arms + ablations + N4/N6 | **CONFIRMED** pocket-side as run; **UNVERIFIABLE** as UPB retention adjudication (controls fail) |
| N3 | Conditioning-magnitude discipline (FiLM 7.16→5/8 caps; 0.5→0/8) | **CONFIRMED** mechanism + UPB encoder numbers; transfer-shorthand dose equivalence **CONFLICTING** (duplex wave-4 itself corrects it) |
| N4 | Sampler-reachability dead-head bug (narrow arms starved) | **CONFIRMED** duplex harness bug; applied to UPB samplers **UNVERIFIABLE** (not audited) |
| N5 | Q4 position confound (pos AUC 0.98–1.00; matched es DSP 0.92→0.52) | **CONFIRMED**; no UPB probe affected |
| N6 | Wave-5 factorial POST/PRE (POST direct term +3.79 exact) | **CONFIRMED** (algebra + pocket measurement); UPB is POST-side |
| N7 | Mimi consumed-tensor streaming bug + fix (0.706→1.9e-05) | **CONFIRMED** for UPB posture (offline-only today); UPB's deployed pkg copy **UNVERIFIABLE** here |
| N8 | Batch≡per-latent decode correction (2.1e-07; 0.335 retracted) | **CONFIRMED with scope narrowing** (n=1 preview/bf16); transfer shorthand slightly overbroad |
| N9 | Checkpoint resume / branch isolation / slim snapshot | **CONFIRMED** within-harness pocket-side; UPB trunk **UNVERIFIABLE** (duplex agrees); "silently breaks" **CONFLICTING** as unmeasured (duplex downgrades itself) |
| N10 | Progress P-B'' FAIL under trusted labels; CTC 0.030s vs RNNT 0.061s | **CONFIRMED** pocket-side; licenses nothing for UPB (duplex agrees) |
| N11 | E-1 append/pending-z proxy failure | **CONFIRMED** pocket-proxy negative; UPB has no chunking to apply it to |
| N12 | Dialogue endpointing ≪ read speech (AUC ≈0.69 ceiling, v4) | **CONFIRMED** pocket-side; UPB makes no such claim; transfer line cites stale v3 numbers |
| N13 | Harness audit / no cross-project contamination | **CONFIRMED** within its grep scope (duplex repo only) |
| S-a | Unknown-symbol surface (standing item a) | **CONFIRMED unchanged** — report-1 measurements stand |
| S-b | EOS/CFG serving guards #319/#334-style (standing item b) | **CONFIRMED unchanged bypass facts**; duplex guard proposals remain proposals; r8 narrows trainer anchor scope only (default-off, unregistered) |

No new duplex claim changes any UPB historical verdict, gate or operating
point. Two duplex-internal corrections (N1 anomaly resolution, N8 batch
retraction) remove open items from report 1 / wave 7 respectively.

---

## Delta inventory (claim-relevant only)

Duplex `research/UPB_TRANSFER.md` grew by two addenda since report 1
(`git diff 8266fac..HEAD`): wave-3 conditioning-magnitude bullet (:68-71,
previously unreviewed) and Wave5-Q4 + Wave-6 addenda (:73-90). New receipt
files reviewed: `results-textswap`, `results-q3trained`, `results-q3ablations`,
`results-q4n4`, `results-q6`, `results-wave5-{factorial,mimi-parity,
mimi-parity-correction,q4-boundary}`, `results-wave6-{e0-mimi,pb,e2-zleg-g0}`,
`results-wave7-{pb2,anchor-e2b2,e2b1-s1}`, `results-wave8-{e2e1-correction,
dialogue-v3,snapshot-opt,proto-e5-corpus,corpusv2-e1}`, `results-wave9-{slim-e1en,
harness-audit,dialogue-v4,controller-proto}`; wave 4–9 synthesis/cross-review
files where they amend UPB-facing claims (`w4-upb-magnitude`,
`w4-review-transfer`, wave4/5/8 synthesis, `w8-upb-consolidation`,
`w8-review-snap-upb`, `w9-upb-audit2`, `w9-review-data-upb`).
Not claim-relevant to UPB (duplex-internal, no UPB assertion found): controller
prototype trigger failure, contest v1–v4 corpora as training data, ESN/Q6
detector-stage failure as a duplex controller design, multiclock/recurrent
architecture speculation, E-5 timing (≤2 ms GRU, duplex's own O5 caveat).

UPB-side delta since report 1 (`git diff --stat 996fb6ae..HEAD`): trainer r8
velocity anchor (`upbn/objective3.py`, `upbn/acquire3.py`, commit `beb8673e`),
EOS repair tool + grad audit, queue entries, ledger. **Serving/frontend/data
files are byte-unchanged**: `inference/upb_tts.py`,
`scripts/eval_upb_native.py`, `standalone/`, `upbn/encoder.py`,
`upbn/schema_v3.py`, `upbn/phonetics_v2.py` (empty diff — verified).

---

## N1. Frame-count anomaly — RESOLVED (`results-textswap.md`)

Preregistered rule (≥80% frame-identical cells ⇒ fork bug): observed 1/12
fully-identical cells; sw-voice cells monotonic in text length in all
U/M×seeds; lg-voice cells text-insensitive in 3/6 (voice/prompt effect, not
fork mechanics). Verdict there: general fork-bug refuted, sw ratios stand,
lg cells downgraded. **CONFIRMED** as stated; it closes report-1 §2.1/§6-item-2
(anomaly "unresolved"). No UPB panel used the duplex fork; UPB historical
numbers untouched. Cheapest remaining discriminator is duplex-internal
(per-voice duration reporting, already adopted there).

## N2. Trained Q3 retention arms now exist — but still adjudicate nothing for UPB

Report 1 §4: duplex had no trained retention result (toy instrument-invalid).
Delta: Arm A (raw FiLM) 5/8 caps FAIL; Arm B (norm-set 0.5) 0/8 caps but tails
+0.3 s median vs +0.15 s bound (borderline FAIL), modes unlocalized 19–41%
(`results-q3trained.md:9-29`); B2/C/D ablations 0/8 caps with dead mode head
(`results-q3ablations.md:6-22`); N4 DAgger-lite retention pass / localization
+ steering FAIL (`results-q4n4.md`); N6 clock/integral arms FAIL, integral dead
by parameterization (`results-q6.md`).

**CONFIRMED** as pocket-side measurements (preview trunk bf16 CPU, it+en med
items, sw voice, frozen trunk, heads-only — see receipt headers). For UPB:
**UNVERIFIABLE** as retention evidence, for the same structural reason as
report 1 plus duplex's own wave-4 correction (N4 below): no arm demonstrates
localized causal control, PER leg is a single-item exact-match screen
(`results-q3ablations.md:30-32`; duplex states "screen, not PER certification"),
and wave-4 synthesis C8/C2 explicitly void the narrow-vs-broad comparison as
run. Duplex's surviving transferable content is procedural (three-column
retention/localization/intelligibility reporting; TF≠free-running), which
restates UPB's own SEQ/graft record. No duplex number may be cited against
SEQ Δ+0.037 or the preservation-screen failures.

## N3. Conditioning magnitude — CONFIRMED mechanism; dose-equivalence shorthand CONFLICTING

Duplex statement (`UPB_TRANSFER.md:68-71`): trained FiLM norm 7.16→5/8 caps,
norm-clipped 0.5→0/8; "Any UPB conditioning-scale change needs the same
magnitude audit (cf. target_norm 0.418 in cpe_config) + free-running gate."

UPB verification (this repo, HEAD):
- Magnitude is set post-renorm by a trained `out_gain`: init
  `target_norm` (`upbn/encoder.py:90` default 32.0 → `:202`
  `nn.Parameter(torch.tensor(float(cfg.target_norm)))`), applied at
  `out/‖out‖*out_gain` (`upbn/encoder.py:461`). The default 32.0 is init-only;
  deployed init is parent-matched (duplex wave-4 read of `upbn/train.py:457`,
  rechecked here as consistent with `:202`).
- Staged preview copy (duplex `experiments/assets/upb-preview/`):
  `cpe_config.json` target_norm = 0.41841 (read this session);
  `model.safetensors` scalar `cpe.out_gain` = **0.57362324** (parsed read-only
  this session from the safetensors header/data offset). So "target norm
  0.418" is init, deployed gain drifted +37% — duplex wave-4 synthesis (:63)
  and cross-review T1/X1 state exactly this and forbid equating pocket 0.5
  (z-delta norm-set, different space) with UPB 0.4184 (token-embed median).
- Pocket operator is norm-*set* (`0.5f/‖f‖`, amplifies to exactly 0.5), not a
  clip (wave-4 review T1, verified there against harness source).
- Norm-only auditing is insufficient UPB-side: prompt level-normalisation
  caps 24/40→6/40, trim+normalise→2/40, trim alone inert, latent norm
  5.63→5.79 @+15 dB (re-verified here at
  `reviews/20261209_r9_recovery/EOS_INVESTIGATION.md:533-561`).

**Verdict:** the measured pocket dose-response and the UPB encoder facts are
**CONFIRMED**; any reading of `UPB_TRANSFER.md:71` as "UPB's 0.418 ≈ pocket's
safe 0.5 dose" is **CONFLICTING** — and duplex wave 4 itself issues that
correction (X1). Coordinator note (no code changed here): UPB citations should
quote init 0.4184 and deployed `out_gain` 0.5736 separately; "target norm 32"
in older UPB prose is the dataclass default only.

## N4. Sampler reachability (dead-head bug class)

Wave-4 C2 (verified by duplex inspection): narrow-YIELD arms set `lab[-1]=1`
but sampled `idx=randint(0,T-1)` ⇒ [0,T−2]; sole positive unreachable,
0 positives in ~16,000 draws; CE→0.002 is the always-CONTINUE optimum
(`research/wave4/synthesis.md:13`; wave-9 harness audit item 3). **CONFIRMED**
duplex harness defect; B2/C/D "teacher-vs-free-running mismatch" reading is
downgraded for the narrow half (duplex's own correction). Transfer proposed:
static reachability audit + position-matched negatives for any UPB
boundary/EOS/progress sampler (duplex `w9-upb-audit2` item 6).
**UNVERIFIABLE as applied to UPB**: no UPB sampler was audited in this review;
whether any UPB refit/progress sampler can starve a positive class is open
and cheap to check (print positive rate, first 10 steps) — coordinator-owned.

## N5. Q4 position confound

Receipt (`results-wave5-q4-boundary.md:5-18`): [pos] alone AUC it 1.00/0.98,
es 0.98/0.96 (median/min-fold) ≈ [pos+DSP]; under |Δpos|≤0.10 matching, es DSP
0.92→0.52, it Mimi retains 0.89. **CONFIRMED** pocket-side (42 it/es read
clips). UPB relevance is purely methodological: UPB serving has no
progress/boundary readout (EOS is the affine head on guided z,
`inference/upb_tts.py:166,171`), and UPB's matched-control rules already
require the guard duplex proposes. No UPB claim affected; no UPB probe exists
to re-run this on today.

## N6. Wave-5 POST/PRE factorial — CONFIRMED; UPB serves POST

Receipt (`results-wave5-factorial.md:6-9`): at every dz stop,
eos_post−eos_pre = +3.79 = cfg·a·‖w_eos‖·s(t) exactly (a=0.5, cfg2, sw_01, U);
POST-const median −3 fr, PRE-const median +0.5 fr (H1 PASS bar missed both
ways); q6b PRE lengthening does not replicate cleanly. UPB serving reads EOS
from the guidance-combined z (`inference/upb_tts.py:166` → `:171`), i.e. the
POST locus; the direct-term algebra is the same affine identity UPB §23
already uses. **CONFIRMED**, bounded (1 voice/clip family, 2 items × 3 seeds).
No UPB operating point changes; dz-along-w steering remains diagnostic-only
on both sides.

## N7. Mimi streaming at the consumed tensor — CONFIRMED posture; deployed-copy match UNVERIFIABLE

Two-step duplex correction: wave-5 parity PASS was pre-downsample only
(`results-wave5-mimi-parity-correction.md`); at the consumed latent, shipped
`_to_framerate` drops state → maxabs 0.706 chunked FAIL; threading state →
1.86e-05/1.48e-05 PASS (`results-wave6-e0-mimi.md:5-8`). Duplex staged pkg
copy remains unfixed (fix only in harness q11; `w9-upb-audit2` item 2/O2).

UPB verification: voice-prompt encode is whole-clip
(`inference/upb_tts.py:93`, single `encode_to_latent`); generation decode is
batch-at-end with fresh state (`:187-188`); **no streaming encode, chunked
encode, or per-latent decode exists anywhere in UPB serving/evaluator**
(grep this session: only flow-loop `increment_steps` at `upb_tts.py:164`,
`eval_upb_native.py:370`). UPB depends on external `pocket-tts==4.0.1`
(`upb_tts.py:8`), so the bug class would apply to any *future* UPB streaming
encode through that package; pre-fix offline encodes are unaffected.
**CONFIRMED** for UPB code posture. **UNVERIFIABLE here:** whether the
deployed 4.0.1 copy on the workers is byte-identical to duplex's staged
`mimi.py:78` — the package is not vendored in this repo and worker site
packages were not inspected this round (no ssh; not needed for the posture
verdict, needed before any UPB streaming-encode work).

## N8. Batch≡per-latent decode correction — CONFIRMED with scope narrowing

Wave-7 "batch NOT equivalent (0.335)" retracted: q18's per-latent arm omitted
`increment_steps(mimi)`; corrected maxabs 2.086e-07 (`results-wave8-e2e1-
correction.md:3-5`; same bug class as wave-5 Q1). UPB side: shipped decode is
the batch single-shot (`upb_tts.py:188`; evaluator `eval_upb_native.py:391`)
and there is no per-latent path to diverge; flow increments are correctly
paired in both loops (above). **CONFIRMED** that the 0.335 concern was a
harness artifact and that UPB's shipped batch path has no streaming twin to
break. Scope caveat (duplex wave-9 audit O1/item 7, verified there):
equivalence was measured n=1 utterance, seed 11, bf16, preview-via-wrapper,
no shipped `fade_in`; `UPB_TRANSFER.md:85` ("shipped UPB batch decode and
streaming per-latent decode are waveform-equivalent") is broader than that
evidence. Read it as: corrected-q18 semantics, preview grade, fade-declared.
On production G1 trunk: **UNVERIFIABLE** (duplex labels it INFERENCE too).

## N9. Checkpoint resume / branch isolation / slim snapshot

Pocket-side (all within-harness, broken-but-deterministic decoder semantics
per wave-9 harness audit item 1): E-2 deepcopy+RNG bit-exact; branch
isolation PASS (restore-after-branch ≡ control); slim valid-prefix k12 exact
18.2 MB vs 54.6 MB, restore 17.4 ms template-dominated
(`results-wave9-slim-e1en.md:3-7`). Cross-review corrections (duplex
`w8-review-snap-upb`, `w9-upb-audit2` items 3/5, O3/O4): both-CFG-rows
necessity has **no negative control ever run** — "silently breaks guided-z"
is HYPOTHESIS (failure could be loud); slim "exact" is scoped k12/8-step,
encoder-drop unsafe if the same state later encodes; byte/timing absolutes
swing 20–30% across sessions.

UPB verification: UPB serving is single-pass `synthesize()` with no
suspend/resume/branch/checkpoint of inference state (state sized
`width+max_frames+2` at `inference/upb_tts.py:149`; countdown/first/x_lat are
locals at `:154-155`). The flow-loop state variables duplex lists
(both rows, pads, countdown, first) do exist in exactly that form in UPB
code, so the *contract* is well-formed as a future requirement.
**Verdicts:** pocket within-harness exactness **CONFIRMED**;
"UPB loop must checkpoint both rows or guided-z silently breaks"
**CONFLICTING as a measured fact** (unmeasured failure mode; duplex wave-9
audit itself downgrades it — O3); UPB-trunk parity **UNVERIFIABLE**,
which duplex states plainly (`UPB_TRANSFER.md:81-82`). Slim byte counts must
not be imported to UPB (host/offset-dependent, duplex O4).

## N10. Progress harness + label trust chain

P-B″ with trusted XLSR-53 CTC labels: ΔR² vs pos-spline −0.04…+0.01 across
it/es p/R cells — FAIL replicated, not an interpolation artifact
(`results-wave7-pb2.md:5-10`). Label chain: en CTC 0.030 s vs Nemotron-RNNT
0.061 s gold coverage error; XLSR/Nemotron es word-boundary disagreement
0.34 s median (receipts via `UPB_TRANSFER.md:79-84`). **CONFIRMED** pocket-side.
UPB side: scoring uses the calibrated CTC recogniser with real-speech floors
(report 1 §1.2); UPB has no Nemotron alignment and no shipped progress probe.
Duplex's own guard (M11) — pocket/user-side null licenses nothing about the
UPB agent-side z-leg — is correct and is adopted here: **UNVERIFIABLE** for
UPB route-b, **CONFIRMED** that nothing in waves 5–7 changes any UPB
evaluation contract. (Within-word proportional phone split remains a declared
label smoothing in PB″; duplex states this bound itself.)

## N11. E-1 append / pending-z semantics

Proxy harness: discarding append output ⇒ zero-frame epochs (EOS repeat);
decoding pending-z ⇒ caps 0/12 but intelligibility UNMEASURED (baseline
agent fails own exact-match gate); increment-fixed rerun q34: epoch-2 content
absent/garbled in 3/4 cells — proxy append ≠ shipped append
(`results-wave9-slim-e1en.md:9-19`). **CONFIRMED** as a pocket-proxy negative
with faithful replication still owed (HF-gated shipped semantics unavailable
to duplex). UPB: `synthesize()` consumes one full IPA string in a single
prefix (`inference/upb_tts.py:128-149`); no sub-sentence chunking/append path
exists. The lesson is therefore conditional design guidance only —
**UNVERIFIABLE** as a statement about any UPB behavior today (there is none
to break), correctly labeled HYPOTHESIS-grade by duplex.

## N12. Dialogue endpointing — CONFIRMED pocket-side; no UPB claim touched

v3 (`results-wave8-dialogue-v3.md`): all-finals AUC 0.61–0.63, turn-final
n=20. v4 at 4.5× scale (`results-wave9-dialogue-v4.md`): DSP+L15 ceiling
≈0.69, FAIL vs +0.05-over-null bar; turn-final n=109, L15 < DSP there.
**CONFIRMED** as measured (DailyTalk extract, causal features, GroupKFold).
UPB makes no dialogue-endpoint claim (panels are read/TTS corpora; the
endpoint head in question is duplex/Mynah-side), so nothing UPB-side changes.
Minor staleness: `UPB_TRANSFER.md:89` quotes the v3 numbers (.61–.63 vs .94);
v4 supersedes them without changing the verdict. Trailing-silence context
cited throughout duplex waves (yo 1.59 s vs 0.65 s real) re-verified here at
`docs/MODEL_CAPABILITY.md:51` (1.59 s over 178 normal stops); the "yo caps
19/60" primary line was not re-located this round and is not load-bearing.

## N13. Harness audit / contamination

`results-wave9-harness-audit.md`: grep `mynah-1.5|1.5-2b` over duplex repo
md/py = 0 hits; standing checklist (paired increments, RNG in checkpoint
tuple, sampler reachability, baseline-must-pass-own-gate).
**CONFIRMED within that scope** (a grep over the duplex tree, as stated).
It proves nothing about prose outside the repo (duplex says so) and nothing
about UPB — UPB's delta this period is independently accounted (r8/eos_repair
commits cite Neon review, not duplex).

---

## Standing item (a): unknown-symbol surface — CONFIRMED unchanged

- Zero UPB-side change since report 1: `git diff 996fb6ae..HEAD` is empty for
  `upbn/schema_v3.py`, `upbn/phonetics_v2.py`, `upbn/encoder.py`,
  `scripts/eval_upb_native.py`, `inference/upb_tts.py`, `standalone/`, and
  all data-pool paths. Inference still counts `unknown_symbol`
  (`inference/upb_tts.py:134`, `--strict-ipa` refusal `:137-138`, reported
  `info["unknown_symbols"]` `:194,257-258`); encoder stats unchanged
  (`upbn/encoder.py:365,408,417`).
- Report-1 direct measurements therefore stand unrebutted and unrepeated:
  G1 pool sw 0/75,972 unknown segments (hash-verified pool), `panel_test8`
  sw 0/630, ZS1 sw 0/472 (report 1 §1.3). No new pool/panel landed in this
  delta (diff stat contains no data files).
- The one latent gap from report 1 §1.4 persists verbatim: the pinned
  evaluator record still emits `unknown_atomic_segments` /
  `zero_feature_segments` only (`scripts/eval_upb_native.py:724-726`) — the
  hybrid arm's `unknown_symbol` count is not surfaced per-record, so a future
  panel with a novel character would featurize silently (feature flag only).
  Unchanged code, unchanged risk; hardening remains a small separately
  reviewed change, not made here.
- Duplex side: no new sw-<unk> evidence in waves 4–9 (grep this session:
  sole `<unk>` hit is MFA dictionary-token handling, wave-7 alignment spec).
  Report-1 verdict (mechanism is Mynah Nemotron ASR; all three historical
  UPB sw classes NOT AFFECTED) is untouched.

## Standing item (b): EOS/CFG serving guards (#319/#334-style) — bypass facts CONFIRMED unchanged

Definitions (UPB `reviews/20261217_night4/RECEIPT.md:18-20`): #319 = upstream
min-6-frames EOS guard absent in pinned evaluator + inference; #334 = prompt
pause-end bypassed. UPB serving today (unchanged files, verified above):
`DEFAULTS cfg=2.0, eos_threshold=−1.0, eos_countdown=1, max_frames=240`
(`inference/upb_tts.py:29`); stop = first frame over threshold after
countdown, **no min-frames gate** (`:171-178`); EOS reads guided z (`:166`).
Both bypasses therefore persist exactly as recorded; duplex waves 4–9 contain
no measurement that bears on them (their POSIX-style guard proposals —
progress-gated stop θ(p̂), both-rows checkpoint + capacity assert,
sampler-reachability asserts, increment pairing — are duplex *proposals* for
a hypothetical UPB resume/streaming future, each labeled hypothesis/inference
by duplex itself, and none is implemented in UPB serving).

One genuine UPB-side change touches the adjacent trainer claim
(`UPB_TRANSFER.md` T1/C6, citing `objective3.py:114-119` "anchor covers cond
pass only"): r8 (`beb8673e`) adds `anchor_vel_term` and, when
`vel_null_prob>0`, an unconditional-velocity anchor pass. Current code keeps
the limit verbatim for z/EOS/guided: "the guided combination itself [is] still
not anchored" (`upbn/objective3.py:127-129`). The new keys default **off**
(`--anchor-vel-weight`/`--anchor-vel-null-prob` default 0.0,
`upbn/acquire3.py:127,130`), pre-r8 checkpoints lack them = off (`:63`), and
r8 is **not yet deployed/registered** (commit `beb8673e`; `STATE.md` NIGHT-5:
pending #8b confirm → register → smoke). So: duplex T1/C6 substance
**CONFIRMED** (line refs stale), with a default-off trainer-side narrowing
that does not touch serving, EOS reads, or any registered recipe. Whether r8
was duplex-inspired is not stated in its commit (cites Neon) — **UNVERIFIABLE**
intent, and immaterial to the verdicts.

---

## Explicit NOT-verified list

1. UPB-side sampler-reachability audit (N4 proposal applied to UPB
   boundary/EOS/progress samplers) — not performed; no claim made either way.
2. Byte-identity of the workers' deployed `pocket-tts==4.0.1`
   `_to_framerate`/Mimi copy vs duplex's staged `mimi.py:78` — external
   package, not vendored here; worker site-packages not inspected (no ssh
   this round). Required before any UPB streaming-encode work, not before
   the posture verdicts above.
3. Worker pool/panel inventories re-measured — **not re-run this round**.
   Report-1 hash-verified measurements are relied on, licensed by the
   empty local diff for every code/data path that could change them.
4. Duplex untracked `experiments/q35_e1_faithful.py` (post-HEAD faithful
   E-1 replication attempt) — exists in the duplex tree, uncommitted at
   review time, not reviewed; its eventual receipt may supersede N11's
   "owed" status duplex-side only.
5. Slim-checkpoint / branch-isolation / batch-parity / E-1 numbers on the
   UPB **production** trunk (vs staged preview-via-wrapper) — unmeasured on
   both sides; duplex's own labels (INFERENCE/HYPOTHESIS) concur.
6. D1-screen follow-through and `experiments/prosody/eos_repair.py` hardening
   since report 1 — UPB-internal, changed heavily this period, outside the
   duplex-claim scope of this review; not re-verified here.
7. Burst/VOT codec discriminability and the 200 Hz tap — still OPEN both
   projects (report-1 §3c stands; no wave 4–9 receipt closes it).
8. Any listening/PER rescoring of duplex generations; duplex audio quality
   claims were not adjudicated (PER-lite screens are single-item by duplex's
   own statement).
9. "yo caps 19/60" primary UPB source — cited by duplex from ledger/STATE;
   trailing-silence 1.59 s re-verified (`docs/MODEL_CAPABILITY.md:51`), the
   19/60 figure itself not re-located this round (not load-bearing).

## Method note

Files created: only this report under `reviews/20261217_duplex2/`. Duplex
tree read-only (git log/diff + file reads; staged preview safetensors parsed
read-only locally for the single `cpe.out_gain` scalar). UPB checks: `git
log/diff 996fb6ae..HEAD`, targeted greps and line reads of
`inference/upb_tts.py`, `upbn/encoder.py`, `upbn/objective3.py`,
`upbn/acquire3.py`, `scripts/eval_upb_native.py`, `STATE.md`,
`docs/MODEL_CAPABILITY.md`, `reviews/20261209_r9_recovery/EOS_INVESTIGATION.md`,
`reviews/20261217_night4/RECEIPT.md`. No worker access, no GPU, no queue or
budget interaction, no commits.
