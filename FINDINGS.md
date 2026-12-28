# UPB findings (consolidated; the dated log with every detail is `docs/history/FINDINGS_LOG.md`)

Classes: MEASURED (with its scope), NEGATIVE (for the tested form), INCONCLUSIVE, HYPOTHESIS, WITHDRAWN.
A number is cited with where it comes from; nothing here was verified by listening unless it says so.

## MEASURED (within the stated scope)
| finding | scope and evidence |
|---|---|
| Acquisition of SEEN Kabyle q and of the zˤ marked rate in a 1,000-step continuation, as recall gained over matched replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall; intervals for zˤ, false alarms and coverage in the report) | corrected trainer; three flat seeds, hybrid, shuffled (the shuffled arm is a valid control for q only: NDR-01); `reviews/20261211_morning/report` |
| The shuffled-feature encoder acquires seen q (q\|k) too | so acquisition alone is not evidence of structure; holds as written for q\|k only (ledger NDR-01) |
| The tested encoder arms have similar seen-language phone error (.250-.254) | no advantage detected on seen languages; equivalence not formally bounded; `docs/history/FINDINGS_LOG.md` |
| The hybrid encoder places an emphatic at plain + shared offset by construction (also untrained) | architecture, not learning: `reviews/20261210_neon_training_review/RECLASSIFICATION.md` |
| Prompt level and target trailing silence cause most frame caps of the parents | causal, paired; same file |
| The corrected trainer resumes bit-exactly on CPU | a GPU-only restoration defect is not excluded (ledger OWN-14) |

## MEASURED — Dec-28/29 LAN night Stage −1/0 (ledger S74-16..20)

- Frozen-parent EOS battery baselines (preserve panel, 188 gens/arm):
  D3b@3000-R1 EMA caps 4.79%, STIT terminal-silence p50 0.84 s / p90
  6.48 s / >5 s 11.7%; D3A3000 raw caps 7.45%, p90 7.48 s. Yoruba is
  catastrophic on both (caps 33–42%); Italian is clean (trail p50 0.20 s).
  Caps are seed-lottery: 8–12/94 matched pairs discordant across seeds 11/29.
- Upstream Pocket-TTS: all eight cited PRs verified merged from primary
  sources; UPB trains whole files where upstream targets end at
  last-word+0.2 s (prevention trimming supported, cure inconclusive), and
  UPB serving EOS fires on CFG-guided latents it never trains — the
  implied unconditional logit (−13.19) makes null-cancellation in silence
  a live, testable caps hypothesis.
- R1 strict coverage: zero-premature premise survives in majority form on
  PT/AR at k=2, downgraded for PT by a consistent +13.5pp excess
  incompleteness (inconclusive, n=18) at k=2 and k=4; AR clean at all k.
- Arabic §d: serving never consumes `prompt_ipa` acoustically (skip-guard
  only); training IPA carries zero stress marks in 10,074 rows (stress arm
  dropped provisionally). Amharic census: CH supply passes (3,187 tokens),
  QW has 1 token; KA-VEL2 staged supply is exhausted (0/150 primary tokens).
- S0 instrumentation: free-capture attention arming was a silent no-op
  (0 calls) before the fix; after fixing, armed vs disarmed vs
  uninstalled outputs are bit-identical (100/100 + 3/3 smoke), and the
  capture proxy's math verifies synthetically (6/6). In-situ SDPA
  fidelity across layers remains owed.
- E-B prompt-tail trim (speech_end+80 ms) does not change serving EOS
  behavior on the battery panel (paired median trail diff 0.0 s).
  Arabic powered panel: generation matches reference on measurable
  phone classes; emphatic fidelity is unevaluable with both current
  recognisers (neither emits emphatic units).

## MEASURED — Dec-28 continuation diagnostics (Mac CPU proxies; ledger S74-13/14)

- Arabic diagnostics-pack rows carry no frontend identity: per-row
  `frontend_id`/`ipa_route`/`expected_ipa` null on 10/10 ar rows
  (`route_not_recorded`, non-authoritative), 4 alt rows with stale
  byte-identical `prompt_ipa`, and no Arabic frontend code/table in the
  repo. Measured on raw audio (deterministic rerun): GEN span < REF in
  9/10 rows (median ratio 0.662), pauses in REF 9/10 vs GEN 1/10. Segmental
  pronunciation fidelity is UNVERIFIED — no listening this window, and the
  pack PER (0.40–0.63) has no REF floor (`reviews/20261228_cont/arabic/`).
- Italian REF→GEN on the same pack (2 rows, one text, pvHi/pvLo): span
  0.59/0.61×, word-rate proxy up, pause time roughly halved, pitch range
  compressed (9.9→7.2/5.7 st), RMS dynamics near-preserved. Prompt speaking
  rate does not transfer (stored r=-0.19 reproduces at n=12 rows = 7 unique
  texts; recomputed r=-0.29) while F0 register does (r=0.82 stored; YIN
  corroborates all 12 prompt medians ≤4 Hz; a pyin octave artefact on
  Arabic prompts is an instrument failure, not a refutation). No emotion is
  inferred from F0 (`reviews/20261228_cont/expressive/`).

## MEASURED — M2b stop forensics (2026-12-14)

On the registered panel, the repaired evaluator joined 840 parent rows and
500 separate Kabyle rows with complete energy observations. Among 66 capped
parent observations, 63 were SILENT TAIL, 3 STALL and 0 BABBLE; per-system cap
rates were 3.57–19.05%. The 36 distinct capped parent items were only partly
shared across systems (20 unique to one system; 2 shared by all five). The
frozen conditional candidate is therefore STOP HEAD / INFERENCE RATE BOUND,
not alignment failure. This is measured for the STIT energy estimate and the
registered panel; it is not yet a broad model-level stopping claim because
the rate is conditional on a cap and the estimate is not VAD. The old M2
alignment-failure result is INVALID/SUPERSEDED; its wrong panel and defective
class contract are instrument failures, not model failures. Evidence:
`reviews/20261214_measures/M2b.md`.

## MEASURED — repaired ZS1 generation contract; INCONCLUSIVE phonetic reading (2026-12-14)

All three repaired generation entries were independently audited `VERIFIED` on
the same 464-row, 23-language panel with 928 records per arm. The earlier
source-hash failure was an evaluator defect and is superseded. The existing
free-CTC readout is `PARTIAL` (15/23 language floors pass). Its descriptive T
gaps are -0.037 (H), -0.047 (H2) and -0.032 (flat), but the `lg` floor is
broken, generated error below the real error is not success, and the prompts
are not a controlled cross-speaker test. The T result is therefore
INCONCLUSIVE, with no paired intervals or twin false-alarm control. No C-core
composition or C-mod acquisition claim is valid. Evidence:
`reviews/20261214_generation/RESULTS.md` and
`reviews/20261214_generation/NEON_ZS1_READOUT_REVIEW.md`.

## PROVISIONAL ACOUSTIC-ONLY — modifier dose response (2026-12-14)

On the existing C1 audio, with M000-anchored windows, PXZS2–4 show a
directional zˤ consonant-centroid shift at strength 1.5 of -3276, -3210 and
-3450 Hz; z shifts -683, -1238 and -766 Hz, and ðˤ shifts -1056, -959 and
-1200 Hz. The PXZS1 dose-specific token export is absent, but its checkpoint
and base generation exist. This establishes a dose-sensitive acoustic
direction under the current M000-anchored instrument, but the plain-z negative
control also moves at every strength. Host entanglement is therefore
INCONCLUSIVE; identity, codec validity and compositionality are not
established, and the export lacks calibrated decode symbols. Evidence:
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json` on
worker 2, its SHA-256 and the full negative-control audit are recorded in
`reviews/20261214_generation/DOSE_AUDIT.md` and
`reviews/20261214_generation/RESULTS.md`.

## MEASURED / PROVISIONAL — context-aware encoder geometry (2026-12-14)

On 12 exact singleton-zˤ full-utterance rows per checkpoint, the Neon-reviewed
CPU probe passed strict EMA, target-only feature, and scale-1 forward parity
checks for PXZS1–4 and PYZS1–2. Post-encoder target angles were 0.777–0.927
rad at modifier scale 1.0 and 0.884–1.053 rad at 1.25. The 1.0→1.25 angle
increase was 0.108–0.127 rad. Context leakage was bounded and local: the
tabulated maximum adjacent-token displacement was roughly 15–23% of target
displacement at scale 1.0 (17–26% at 1.25), with smaller
two- and three-token effects. This is a representation-geometry finding only;
it does not establish acoustic identity, backbone entanglement, twin false
alarms or compositionality. The exact scope and worker artifact hashes are in
`reviews/20261214_generation/CONTEXT_GEOMETRY.md`.

## MEASURED and replicated over acquisition seeds; the interpretation is a HYPOTHESIS
- **Held-out zˤ marked rate (candidate composition)**: with zˤ absent from acquisition, over three acquisition seeds
  of ONE parent, hybrid recall 0.73 / 0.71 / 0.81 with twin false alarm 0.04 / 0.00 / 0.08 (150 marked and 24 plain
  tokens, all scored); flat 0.20 / 0.09 / 0.18; atomic `<unk>` row 0.42, analogical row 0.27 (one seed). Paired
  hybrid − flat on recall − false alarm: +0.53 [0.39, 0.67], +0.62 [0.54, 0.70], +0.59 [0.47, 0.69]. The shuffled
  arm reaches 0.22 / 0.45 / 0.50: its emphatics keep true vectors (NDR-01), so it is not a no-structure control and
  its seed spread is as large as its distance from flat. `reviews/20261211_evening/READOUT.md`.
- **Held-out sˤ (one seed)**: hybrid 0.51 [0.37, 0.65], false alarm 0.04 (57 marked, 45 plain tokens) against a
  parent at 0.14; flat 0.46 and shuffled 0.47 reach about the same rate (hybrid − flat on recall − false alarm
  +0.10 [−0.06, 0.27]: neither a difference nor an equivalence). **The hybrid advantage is therefore measured for
  zˤ only.** Hypothesis, untested: flat interpolates sˤ from the trained zˤ (131 tokens, same place and manner).
- Not shown by either: consonant identity, mechanism, parent-to-parent variance, absence of exposure in the base
  model, necessity of true features.

## MEASURED on the night of 2026-12-11/12 (causal cells and joint holdouts; `reviews/20261211_evening/NIGHT_READOUT.md`)
Scope of every line: Kabyle, one parent, the calibrated probe ("judged marked at the expected position": modifier
detection, not consonant identity), whole panels with every token scored, speaker bootstrap; one acquisition seed
unless stated.
- **The pharyngeal feature of the input is necessary for the marking of held-out zˤ** (hybrid arm): 0.73 untouched;
  0.07 with the feature removed at the token, 0.09 with the modifier lane zeroed, 0.07 with the encoder output of the
  token replaced by plain z's; 0.67 when only the neighbours' outputs are replaced; 0.69 without the interaction
  term. An untrained modifier of the same norm (labialisation) gives 0.06; a random vector added on top costs
  0.07-0.17 (three seeds). The effect is local to the token and specific to the pharyngeal direction.
- **It is sufficient on a plain z**: injecting the modifier on 111 plain z tokens in sentences without emphatics
  gives 0.49 against 0.04 for the null edit (+0.45 [0.36, 0.55]); a random vector gives 0.03-0.04 (three seeds).
- **The response to modifier strength is a threshold** between 0.5 and 0.75 of the trained strength, replicated on
  three acquisition seeds of the held-out arm; the arm that saw zˤ responds gradually (0.55 at half strength) and
  still needs the lane (0.16 without it).
- **Flat encoder, sˤ held out**: removing the pharyngeal feature also removes its marking (0.46 → 0.14; hybrid
  0.51 → 0.05). Feature-driven marking is not specific to the modifier lane.
- **Neither sibilant emphatic trained (zˤ and sˤ both held out)**: hybrid zˤ 0.69 [0.62, 0.76] and sˤ 0.33
  [0.21, 0.46]; flat zˤ 0.06 [0.03, 0.10] and sˤ 0.14 [0.05, 0.24]; paired hybrid − flat +0.63 [0.56, 0.71] on zˤ and
  +0.19 [0.09, 0.31] on sˤ, twin false alarms equal. The flat arm's held-out marking in the single holdouts rested on
  the other sibilant emphatic. Seeds 2 and 3: see the next section.
- **Joint holdout {zˤ, ðˤ}, hybrid**: marked rate 0.59 [0.51, 0.67] (−0.13 [−0.22, −0.05] against the single
  holdout). The matched flat arm is trained, its readout pending.

## MEASURED on 2026-12-12 (readout sections 17-23; same scope: marking at the expected position, not identity)
- **Held-out {zˤ, sˤ} REPLICATED over three acquisition seeds** by a reading rule fixed before the results: hybrid zˤ
  0.69 / 0.72 / 0.81 against flat 0.06 / 0.23 / 0.12 (hybrid − flat +0.63, +0.49 [0.40, 0.59], +0.69 [0.62, 0.75]);
  hybrid sˤ 0.33 / 0.53 / 0.60 against flat 0.14 / 0.18 / 0.19 (+0.19, +0.35 [0.20, 0.50], +0.40 [0.28, 0.53]). Twin
  false alarms: hybrid 1 of 24 on z, 4 of 45 on s; the differences from flat have intervals containing zero, which
  with so few twins is not evidence of equal rates. One hybrid and one flat PARENT: acquisition-seed replication.
- **A second, independently trained hybrid parent** reproduces held-out zˤ: 0.78 [0.72, 0.84], +0.55 [0.47, 0.62]
  over its own parent, twin false alarm 1 of 24 (one acquisition seed).
- **Every parent before acquisition** judges about a quarter of the held-out zˤ tokens marked and as many or more of
  the plain twins (hybrid 0.25 / 0.23, flat 0.35, relational 0.25 / 0.23): parents do not separate the pair; every
  acquisition lowers the twin false alarms of the HELD-OUT pair. (Corrected 2026-12-12 after the independent review:
  not true of seen pairs — the seen arm's seed 1 has 8 of 24 false alarms on z, and ðˤ|ð false alarms rise in the three
  seen seeds, 14-20 of 164 against the parent's 7.)
- **Relational parents** (cores deranged, modifier relations kept): held-out gain over own parent +0.08 [−0.01, 0.17]
  (free map) and +0.37 [0.28, 0.47] (bounded map). The maps disagree: the parent-level verdict on "phonetically true
  cores are needed" is INCONCLUSIVE by the rule written beforehand.
- **Matched flat arm of the joint holdout {zˤ, ðˤ}**: 0.07 against the hybrid's 0.59 (+0.52 [0.43, 0.60]) — but the
  hybrid arm's base at that position is not z (decoded z 10 of 150, marked AND z 3; exploratory. An earlier wording
  gave "decoded z 3": corrected 2026-12-12).

## NEGATIVE on 2026-12-12 (a failed prediction, recorded)
- **A held-out q is not composed** (core-lane holdout, hybrid parent 1, one seed): 0.05 [0.03, 0.07] against 0.09 for
  the parent and 0.78 when q is among the donor rows. The factorised encoder composes a trained modifier onto a base
  the model has; it did not build a new place of articulation from features. Limits: one parent, one seed; 13
  pretraining rows carry the symbol q; no flat arm with q held out.

## JOINT READING on 2026-12-12: marking AND decoded base (EXPLORATORY decode; readout section 24)
Counts of tokens judged marked AND decoded as the expected base by a phone recogniser; real recordings are the ceiling
(zˤ 121 of 150, sˤ 39 of 57, q 32 of 54). No intervals. The acoustic voicing rule failed its calibration: not applied.
- **zˤ held out**: hybrid parent 1 78, hybrid parent 2 90, relational parents 45 and 15 (their own parents: 31-36).
  The bounded relational parent's marking gain (+0.37) LOSES the base (decoded z in 36 of 150).
- **zˤ and sˤ held out, three acquisition seeds**: hybrid 80 / 25 / 65 against flat 7 / 26 / 17 on zˤ; hybrid 18 /
  21 / 24 against flat 7 / 8 / 11 on sˤ. **Failed prediction, recorded: read jointly, the zˤ result is NOT replicated
  across seeds** (seed 2: marked 108, decoded z 41). The marking verdict of the section above stands as written.
- **q held out is realised as k** (376 of 434; parent 369).
- **The seen q arm is not an established q**: probe-marked 338 of 433, decoded q 27, p 121, k 113; its plain k twins
  decoded ɡ 26 / k 26. The q|k probe cell needs a calibration case and the arm a listening and place check (ledger
  D12-10); the held-out comparison is against an unverified reference.

## CALIBRATED on 2026-12-12 (readout sections 25-26; the joint reading above is kept, these refine it)
- **Identity rules calibrated on real speech, speaker-disjoint** (`experiments/r9/next/identity_calib.py`): q against k
  AUC 0.985 / balanced accuracy 0.93; z against s 0.998 / 0.98 (also on the emphatic pair). Two-class rules: "q rather
  than k", not "a q". ħ against h is not testable (too few h). Every purely acoustic rule failed calibration.
- **CORRECTED the same day (readout section 27)**: the first two-class rule counted deleted and third-sound tokens;
  the numbers below use the corrected ONE-AGAINST-THE-REST rule (q: AUC 0.981 / 0.93; z: 0.995 / 0.97).
- **Seen q: a partial acquisition.** Judged q in 0.35 of the tokens (real 0.97, parent and held-out 0.03); the greedy
  decode calls most of the others p or k (matched sentences: 22 q, 78 p, 72 k of the 262 the real recording gives as
  q). Not a canonical uvular; the pair probe (0.78) is far more permissive. The held-out arm is k by every reading.
- **Joint holdout with the base required**: marked AND judged z — hybrid 94 / 30 / 67 against flat 8 / 31 / 18 (real
  132, seen arm 125 / 113 / 130). **Seed 2 is at the flat arm's level: held-out zˤ is not replicated in one of three
  seeds**; there the held-out zˤ has lost its high-frequency frication (spectral audit) while plain z is intact.
- **Working hypothesis (replaces the voicing-matched one)**: the modifier absorbs the average non-modifier features of
  the emphatics it is trained on; a held-out base then drifts toward them (non-sibilant when only ðˤ is trained,
  voiceless when only tˤ and sˤ are). Untested by intervention.
- **Objective defect (code reading, independent review)**: the twin-margin term can be satisfied by RAISING the plain
  twin's error (no detach, no anchor on the plain twin). Not yet tested by a corrected run.
- **Twin damage, new**: with q or ħ trained, the PLAIN twins change — k decoded ɡ 26 of 73, h decoded h 0 of 31
  (parent 60 and 17). The twin-margin term may be satisfied by moving the plain twin. Unverified by acoustics.

## MEASURED on 2026-12-12, afternoon and evening: sequential acquisition and plain supervision (readout sections 28-30)
Scope: Kabyle on W2-HYBRID, 1,000 steps per stage, joint zˤ = marked AND decoded z of 150 tokens; one or two seeds
as stated. Capability B (ħ) has NO valid evaluator (its control reads 0.70 where "absent" needs ≤ 0.4): nothing is
claimed about it.
- **Retention after a second stage is PARTIAL, in two seeds** (A alone 110 / 111; A→B 89 / 85); the reverse order
  keeps A (116 / 111): the order effect is REPLICATED by the written threshold (section 29.1). Rehearsal of A's rows
  keeps it (121), a replay-only continuation keeps it (107) (sections 28, 29.2).
- **The revision-5 twin term destroys the plain twin** when the pair is trained from a model where the margin is
  not met and the encoder is trained: plain h decoded h 0-1 of 31 against 17 (parent) and 22 (real) (section 29.2;
  ledger D12-16).
- **Revision 6, stage 1 (one seed; sections 30.1 and 30.4)**: with the twin detached and local frames, plain h
  survives (20 and 23 of 31 against 0) — the two changes are not separated. Plain k does NOT survive in the
  detached arm (decoded k 39 of 73, judged q 29 of 73); with the local anchor it does (58, 7). Counting the false
  alarm, neither arm separates q from k better than revision 5 (d' 0.85 and 0.83 against 1.71): the anchor moves
  the operating point, not the separation. No arm meets the four pre-written rules. Mechanism: HYPOTHESIS.
- **Plain supervised Kabyle, no twin term, two seeds** (`K0`, `K0b`; sections 29.5, 30.3): the emphatics are
  PARTIAL in both (joint zˤ 85, 72 against 100-118 with the term): the base is as good, the marking is short; plain
  twins PRESERVED in both; q 0.23 and 0.26 of 110 (parent 0.02; the twin-term arm 0.36). The heavy stopping
  regression of the first seed on the Kabyle panels (33 of 146 at the cap) is not replicated in the second (3).
- **A weight merge of two single-capability arms is not a consolidation** (diagnostic; section 29.3): the full sum
  loses both plain twins and degrades the parent languages.
- **Parent languages**: no calibrated language (cs, en, it, sw) degraded by any arm read so far; **stopping
  regresses in every continuation** (6-22 of 188 at the cap against 0), with or without the twin term (29.4).

## MEASURED on 2026-12-12 night, RAW weights (readout sections 32-35; read by hand beside real speech)
Everything in this block is on raw weights at a constant learning rate; nothing is on the export (EMA) weights, and
the anchor has not been read through the same generation path. No promotion rests on it.
- **Plain supervised Kabyle at 2,000 steps, two seeds** (`K0L`, `K0Lb`; section 34): joint zˤ 108 and 92 of 150
  (bar 100: met in one seed) — each seed about twenty tokens above its 1,000-step run (85, 72), the base at the
  level of real speech, the marking still short; plain twins kept (h 21 / 21 of 31, z 23 / 22 of 24, plain k judged
  q 2 and 3 of about 73, real speech 4); q judged q 0.49 and 0.48 of 434; separation of q from plain k d' 1.89 and
  1.69 against 1.53, 1.71, 0.85, 0.83 for the contrast arms trained from the anchor — **CORRECTED 2026-12-13
  (independent review, finding 10): the earlier wording "better than every contrast arm" was wrong as written:
  the second seed's 1.69 is below one contrast arm's 1.71, and in that seed plain k decoded as k is 44 of 73
  against the registered minimum of 45 (a failed twin prediction, section 34 of the readout). What holds: one seed
  above all four, the other above three of four, with no matched exposure and no paired uncertainty — not a
  recipe claim**; no calibrated parent language degraded. NOT established: that exposure explains the gap to the twin term
  (HYPOTHESIS; the matched comparisons are not run); full acquisition (q recall is half of real speech's).
- **French, one hour, two seeds** (sections 32, 32.3): acquired by the round's rule at 500 steps (error 0.135-0.146
  against a floor of 0.178 and 0.37 without French speech); WORSE at 1,000 steps in all four one-hour arms
  (0.157-0.196); three hours read best (0.101) and stop worst (32 of 188 parent-language generations at the cap,
  en 9, sw 9). Coverage selection: no advantage shown at one hour (−0.020 and +0.001 in the two seeds).
- **Retention through a second stage without the repulsive twin gradient** (revision-6 stage 2, ONE seed; section
  35): A is retained (joint 104 with the detached twin, 122 with the retention term, against 89 under revision 5)
  and plain k is not judged q (1 of 73 in both), although the same recipe judged 29 of 73 plain k as q when trained
  from the anchor. A diagnostic: the two changes are not separated, the recipe fails the plain-k rules from the
  anchor, and the difference between the two arms (18) is at the limit of what one seed shows.
- **Encoder geometry** (section 33): in every trained hybrid checkpoint read the modifier term is about 1.75 times
  the core's norm and a pharyngealised segment keeps 0.42-0.50 of its base's direction, falling with strength — the
  direction of the strength trade-off; the front normalisation is not the operative step (same cosine before and
  after), and the seed that lost its base is not distinguishable from the two that kept it. Not acoustics.

## Identifiability, feature interactions and host diversity (13 December 2026, night; details, tables and scripts: `PLAN.md` 13.1-13.12, `reviews/20261213_research/`)
Everything here comes from existing weights, texts and audio; no training was run. Signal measures are crude
(spectral centres and band shares in fixed windows); "four seeds" = the block-C1 arms `PXZS1-4`.
**RESULTS**
| finding | class and scope |
|---|---|
| Both encoders are near-additive maps of the articulatory features (hybrid: interaction residual 4 % of the core; a left-out phone predicted from the others with cosine 0.992; flat: 0.976) and one-feature neighbours are well apart (cosine 0.79 / 0.73) | MEASURED on the two parents' weights |
| The encoder input is the same in the four seeds to two decimals, while the acoustics of the held-out phone differ two- to fourfold: what differs is the backbone's response | MEASURED (weights + signal measures) |
| Held-out zˤ: decoded as its base z (110-117 of 150), not as the trained neighbour ðˤ; switching the modifier on moves the following vowel's spectral centre by −158 to −206 Hz, to the value of real emphatics (874 Hz real; 870-897 generated), smoothly with strength, saturating at the trained strength; voicing unchanged | MEASURED on existing audio, four seeds; EXPLORATORY as a claim (no codec round trip of the instruments, no listener) |
| Above the trained strength the held-out host loses its base (sibilance collapses; 4-36 of 150 decoded as z at 1.5) while the trained host ðˤ changes smoothly and keeps its base | MEASURED (recogniser and signal measures); ðˤ: 27 tokens per seed |
| On the consonant the model moves a sibilant more than real speech does (−427 to −954 Hz against −178 Hz real), by about what it applies to the trained non-sibilant host | MEASURED, between-sentence comparison for the real value |
| In the anchor's design every pair of consonant feature values is carried mostly by ONE dominant phone (effective number of hosts 1.0-1.8); by the strict criterion no consonant is a valid held-out cell, 20 vowels are | VERIFIED count on the training texts |
| The emphatic + sibilant pair was absent from block C1's training; for the zero-shot panel's unseen phones the absent pairs are listed per phone | VERIFIED count; its use as a predictor is a hypothesis |
| Trained consonant contrasts (voicing, manner, sibilance, velar / uvular) are separated in generated speech at least as well as in the panel's real recordings; no tested contrast loses separability through the codec round trip | MEASURED with crude measures; NOT informative for stops, which these measures barely separate on raw speech |
**HYPOTHESES (each with its test in `PLAN.md` 13.9)**
- A feature is learned as a host-independent causal effect only if the training design shows it varying independently of the other features (several hosts of comparable weight, several languages) and the objective or the interface penalises the confounded solution. Selection of languages, choice of held-out phones, encoder format and loss are four handles on this one condition.
- The collapse of the held-out host is due to (a) a confound learned by the backbone (emphatic seen only on non-sibilants) or (b) a pull towards the dominant trained emphatic host, with (c) dilution of the base by the fixed-norm format as an amplifier. The amended geodesic test separates (a, b) from (c); the arms `I9` and `I9-bal` separate "an invariance term is needed" from "balanced hosts suffice". Both arms are PROPOSALS awaiting the owner's decision.
- Coverage of feature-value pairs (and triples), with balanced hosts, predicts which unseen phones compose: a NECESSARY condition at most.
**LIMITS**
- One feature (emphasis), one language (Kabyle), one recipe, four seeds; the feature spreads onto the vowel — nothing here concerns a feature realised inside a fast segment (stop voicing, place), which is the mission's hard case.
- The recogniser and the probe are fragile on generated and codec audio (the sˤ probe fails on real speech; q's recall collapses on round-tripped audio although the signal measures do not move): every count from them is EXPLORATORY until an instrument passes a real-speech and codec validity gate.
- No listener has heard any of it.
**CORRECTED OR WITHDRAWN the same night**: "the averaged weights lag by 1,000 steps" (the decay is ramped: `upbn/train.py`); "q tested composition" — to be read precisely: where q was HELD OUT (the earlier core-lane test recorded as NEGATIVE below) the uvular place had no trained host at all, so that test was extrapolation to an untrained feature VALUE, not composition of trained values; where q was TRAINED (the Kabyle arms) it was supervised, and its low count there comes from a recogniser that is fragile on generated audio. Neither is evidence about composition; "block C1's sˤ counts" (invalid probe); "the cliff proves the non-sibilant confound" (the dominant-host alternative is open); symbol coverage and a single leverage number as selection criteria; the first stop-forensics verdict (`reviews/20261214_measures/EVALUATION.md`).

## What "validated" means today (do not overstate)
VALIDATED (scope-limited): modifier MARKING of held-out zˤ by the hybrid design (three seeds, two parents),
as an observed marking signal. The sˤ counts are not validated because the probe fails its real-speech calibration.
Marking is NOT a realised phoneme: with the base required, one seed of three is
at the flat arm's level. NOT validated: complete phoneme realisation (the base consonant degrades above
the trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a
second acquisition, stopping after a continuation, access from other voices. No checkpoint holds two acquired
capabilities; no ACQUISITION arm is a release candidate (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`). The anchor G1 itself is staged as the experimental preview `v0.2.0-preview.1` (13 December; `releases/v0.2.0-preview.1/DECISION.md`).

### EXPLORATORY the same night (uncalibrated recogniser decoding of the base consonant; large effects, no intervals)
- Marking and base trade against each other above the threshold: held-out zˤ decoded as z 0.87 / 0.85 / 0.75 / 0.47 /
  0.20 at strengths 0.5 / 0.75 / 1 / 1.25 / 1.5; tokens both marked and z: 8 / 76 / 78 / 54 / 14 of 150 (real speech
  121). Held-out sˤ still gains at 1.5 (26 → 34 of 57 marked and s; real speech 39).
- Swapping the core to a voiceless one keeps the marking (0.57) and changes the base (decoded s in 62 of 150, z in 3).
- Without ðˤ in training the hybrid's zˤ is marked but is no longer a z (decoded z 0.07, s in 54 of 150); without sˤ
  instead it stays a z (0.78; 80 marked and z). HYPOTHESIS: a held-out emphatic keeps its base only if a trained
  emphatic obstruent shares its voicing. One prediction made beforehand failed (sˤ was not pulled toward a voiced
  sibilant when zˤ and sˤ were both out).
- An acoustic voicing rule FAILED its calibration (balanced accuracy 0.83-0.84 against a gate of 0.85): not used.
- No completion rule passed its controls (Kabyle: half of the complete recordings judged incomplete; later speech
  makes 14-24 % of truncated items look complete): no stop-head refit was released.

## Limits that qualify every statement above
- **Modifier detection, not identity**: the pair probe says "judged marked at the expected position"; it aligns zˤ as
  the recogniser's z and cannot tell which consonant was produced (ledger NDR-02, NFR-14). Identity code exists,
  uncalibrated.
- **Shuffled control defective**: its map left 28 of 67 Kabyle segment types (12.1 % of tokens, every emphatic) with
  TRUE vectors. hybrid − shuffled on the held-out panel (+0.51) stands as measured with no single-factor reading
  (`reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md`). Corrected controls are prepared, not run.
- **Cross-voice access looks partial** in every arm, hybrid included (q marked recall 0.61-0.79 under
  donor-language voices, 0.26-0.47 under host voices; hybrid held-out arm 0.63 and 0.42): INCONCLUSIVE, probe validity under voice shift is not bounded on real speech.
- **Stopping** regresses after every tested continuation (up to 114 of 551 items at the frame cap), mostly complete content
  plus a non-speech tail. Head refit is a hypothesis, prepared, not run.
  A stop threshold of −3 removes about two thirds of the caps of the hybrid held-out arm (preservation set 51 → 16
  of 188, no item cut, phone error unchanged); emphatic cells are too small (9-19 tokens) to exclude a recall cost.
- **Survivorship**: tokens of files the scorer cannot align are in no rate (ledger OWN-32); coverage and
  missing-token bounds are reported beside every rate.
- **GPU-dependent code of 2026-12-11 is unverified**: read by three review rounds, never executed on a worker.

## Promising leads (2026-12-16; measured components, causal reading still open)

Two results from the December EOS/activation nights are registered here as
priority scientific leads — not conclusions — because each could generalise
beyond the checkpoints and languages tested. Each carries its falsifiers;
§26/§27 of `docs/SUPERVISED_TRACK.md` and PLAN §13.17 own the follow-ups.

**Lead A — EOS stop-decision calibration + temporal stretch.**
MEASURED: (i) shifting the EOS threshold by −1/−2 logit units (bias-equivalent,
zero seam: no weight touched) monotonically rescues PV500 clean-ending caps
at both seeds (calibrated caps 4→2→1 and 6→3→1) at zero measured PER cost,
with a clean French guard (ΔPER −0.0005 ns, caps 1 vs 1)
(`reviews/20261215_research/E1_DB_SCAN_20261216.md`); (ii) on the shared cap
items, B3@500 generations stretch in time (median 125 vs 84 frames vs W2 on
identical items) with indistinguishable normalised cursor position and
final-token mass — stretch, not cursor stall. LIMITS: threshold shift is a
diagnostic, not a serving change (tuning it on PV would need its own
validation); head weights barely moved (rel-delta 0.009 @4k) so the locus may
be conditioning-z drift moving effective logits, not the head itself.
STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`): head and
encoder grafts in both directions are inert for caps (polarity follows the base;
S1 seam ≈ 0), so the head-weight form of the locus is falsified; the discrete
cross-trajectory labels saturate (parent broken on own trajectories 46/50 —
conditional TF criterion uncalibrated on generated trajectories), but continuous
paired end-margins show the child conditional EOS logit shifted down even on
identical GT acoustics (mean −0.26, 36/50 lower; −0.75 on parent trajectories)
with child acoustics not off-manifold for the parent (flow 0.1465 vs 0.1592).
Backbone grafts then READ OUT as a clean double dissociation (BB1 rescue
10→1 caps, BB2 transfer 2→12 caps, PER clean both ways, BB0 seam clean:
ΔPER +0.0033 ns caps 2 vs 5) — locus = transformer backbone
(`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md` §6). **Section 28
parent-anchored EOS-logit matching (λ=0.03, trainer revision 7) then rescued
PV500 caps in the matched arm (1 vs B3 10, p=0.0156; FR/PV2000 guards clean;
TF GT drift −67% MSE) — receipt §10–11.** Dose-response: λ 0.0012→caps 10,
0.01→4, 0.03→1. Research arm only; no serving/promotion change. **Seed-23 replication FAILED
(2026-12-16, receipt §12): caps 13 vs seed-11 1 (p=0.000977) — the rescue is
seed-11 specific; no operating-point claim.**
FALSIFIERS: reverse transplant (W2 + child head) does not transfer cap
polarity; Δb rescue vanishes under the CTRL@2k seam control reading; the
cross-trajectory audit shows ℓ_c clean on GT/parent trajectories and
ℓ_p failing on child trajectories (then the locus is teacher-forced-invisible
trajectory drift, and threshold compensation is symptomatic only).

**Lead B — modifier geometry preserved at the encoder, lost downstream.**
MEASURED: contrast-Δ (host+modifier − host) alignment W2→K0L over 20 Kabyle
pairs: encoder_output Procrustes residual median 0.248 with Δ norm amplified
×1.22 and unchanged Δ-vs-host orientation; downstream (flow probe, last
transformer block, z_pre_eos) residuals ≈0.7–0.94 where frames align, with
heavy alignment attrition (26/74 candidate rows) (`D3_CAPTURE_FIRST_20261216.md`,
consistent with Probe P2). LIMITS: n=1–4 at depth; parent captures use
null-language conditioning (no kab in W2 mapping); observational geometry,
not causation. STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`):
same-checkpoint patching validated (α=0 bit-exact; L23 both directions
bit-exact); host→mod substitution at L0/L6/L12/L18 moves the `zˤ|z` probe score
from +4.34 (clean mod) to +0.70/+0.61/+0.84/+1.77 (n=1 pair, descriptive) —
attenuated, not abolished, with uniform seam shortening (49→44 frames) as a
confound. Directional creation measured at n=1: mod→host patching drives the
host run from −1.88 to +4.2…+8.4 (past clean mod +4.34) at L0–L18 — not the
symmetric seam-collapse pattern; α=0.5 monotone at L0, anomalous at L18;
integrity/multi-pair (MP2) and D1 codec closure pending
(`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md` §5, Neon reconciliation
`reviews/20261216_eos28/`). **Range L6–L23 substitution is bit-exact on 30/30
cells but includes L23 (bit-exact alone) — tautological (corrected §16).
**L23-excluded sweep (§17): last substituted layer wholly determines output
(L22 single = X6-22 = X18-22 bit-identical) — late binding at L22→L23 with
per-layer prefix re-injection washing out upstream edits.** D1 identity
leg QUOTABLE (§7).**
FALSIFIERS: same-checkpoint
counterfactual patching (host Δ into mod run at backbone sites) does not move
realisation toward the donor condition; deeper-layer residuals stay ≈1 even
on frame-aligned clean pairs after the single-row/measured captures mature
(then "downstream loss" is alignment attrition, not geometry loss); encoder
Δ amplification fails to replicate on a second trait (e.g. quantity) once its
measurer exists.

## Negative, for the tested form only
- Donor-share 0.25 over 4,000 steps (B3 seed 11, §25): falsified as 4k rescue —
  PV4000 retention macro FAILs identically (+0.0250 [+0.005,+0.046]) while
  CTRL@2k is clean (+0.0007), FR@4k merely mirrors CTRL@2k (dose-delay), RAW
  4k−1k degrades (+0.0215 [+0.010,+0.035]), and the TF memorisation pattern
  disappears without rescuing free-running retention. Across CTRL/B2B/B3 the
  PV4000 failure (≈+0.020…+0.025 at 4k, clean at 2k) is invariant to replay
  composition, LR schedule and donor dose: reducing dose is **insufficient**,
  and the TF memorisation pattern is not necessary for the free-running
  failure — but step-count, replay-overexposure, TF/free-running mismatch and
  EOS-drift candidates remain confounded, not isolated (causal scope corrected
  2026-12-16). **Localization update (2026-12-16, receipt §19): @4000 module
  grafts — W2 encoder does NOT rescue (seam penalty +0.017 measured at CTRL@2k),
  W2 flow_net does NOT rescue, W2 transformer DOES rescue macro to W2 level
  (−0.0028 ns; −0.0278 vs B3@4000 CI<0). The PV4000 interior locus is the
  transformer backbone, same module as the PV500 caps locus.** PV500 caps fail in
  every arm (Δ+6…+9), so t*=500 remains unverified as an operating point
  (`reviews/20261215_research/B3_D3_READOUT_20261215.md`).
- Cosine LR decay to `lr_min_ratio=0.1` over 4,000 steps (B2-B seed 11 vs CTRL-11):
  falsified as rescue at this dose — FR 4k−500 still degrades (EMA +0.0292
  [+0.018,+0.041], RAW +0.0329 [+0.021,+0.046]), direct B2B−CTRL EMA @4k CI crosses
  0, PV4000 retention macro FAILs (+0.0239 [+0.002,+0.047]). A direct RAW FR gain
  (−0.0395, CI<0) does not rescue the preregistered cell. Replay composition was
  already falsified the same way (B1 D1). Split-loss (arm-independent): 500 steps
  reads retention-preserved acquisition, 4,000 reads donor memorisation
  (`reviews/20261215_research/B2B_D2_READOUT_20261215.md`, B1 addendum).
- Donor dose is language-specific for caps (§33): FR donor R1 (1 h) caps
  4/3 vs R3 (3 h) 10/13 at 500 steps; DE donor R2 (2 h) caps 1/1 unchanged
  from R1 1/0. Dose reduction is not a universal cap law.
- Sequential acquisition DE→ES (§34): second step degrades first-language
  retention Δ+0.037 CI>0 (PER 0.079→0.121) while acquiring ES normally —
  cumulative interference at this recipe, not erasure. Screened remedies
  all fail at s11: phonetic-capability replay Δ+0.037, encoder freeze
  Δ+0.032, capability replay + EOS anchor Δ+0.036. Regression is diffuse
  (non-ç/x subs 59%, deletions 23%; ç retained 0.965). Phase A gradients
  at SEQ θ: backbone cosines ≈0 all bands/subgroups; encoder −0.167.
- D1 EOS-head refit (historical Mixed21 repair, replicated §43): refit of
  ONLY the linear EOS head on the checkpoint's own free-running states
  eliminates PV caps on B3@500 (10→0, FR PER +0.0035 multi-regime fit),
  PTACQ (12→0 in-regime; unseen-language FR breaks +0.13), T3C2 (5→0);
  HARMS healthy DEACQ (+0.04 PER) ⇒ diagnose-first, regime-coverage and
  early-stop gates are mandatory (tool: experiments/prosody/eos_repair.py).
- Speaker count excluded as caps driver (§36 cross): FR 72spk/1h caps 4/3
  = FR 24spk/1h; DE 62spk/3.1h caps 1/2. Nasal-final donor load partially
  causal: FRNAS (0% nasal-final) caps 7/7 vs B3 10/13 at PER +0.012;
  PT (13.8% nasal-final) caps 12/11 like FR. T3 fragment structure proven
  vs seconds (C1 full@⅓sec caps 11; C2 frag@matched sec caps 5/6, PER
  +0.011/+0.024) — tradeoff curve, no free win.
- Fragment/self-split FR donor (T3, §35): PV500 caps 3/2 and frag-panel
  caps 0/98 both seeds (B3: 10/13, 8/98) at full-FR PER cost +0.040 —
  caps prevented, tradeoff real; donor-seconds confound unresolved
  (mechanism INCONCLUSIVE per preregistered guard).
- Backbone LR attenuation to 3e-6 over 2,000 steps (LRBB03, seeds 11+23, §30):
  falsified as rescue — calibrated PV500 caps 5/7 vs gate ≤4 (B3 10/13),
  PV2000 caps 6/7 (delayed, not cured), FR500 cost +0.0299 paired CI>0 both
  seeds vs gate ≤+0.01. Magnitude reduction trades acquisition for partial
  cap relief; scalar backbone-LR line stopped. (E1 receipt §22.)
- Backbone-only parent↔child interpolation (BB-INTERP α∈{0.25,0.5,0.75,1},
  both seeds, §32): no Pareto knee — FR Δ +0.053…+0.230 at every α with caps
  failing at α=0.25 s23; FR acquisition is backbone-resident (α=1 FR ≈
  zero-shot) and collinear with PV drift. Isotropic shrinkage refuted as
  rescue (post-hoc form; training-time LR attenuation was strictly better).
- Layer-subset grafts I2 (W2 L0–17 vs L18–23 into B3@500): early-band graft
  rescues caps (2/4) at FR +0.20; late-band neither (caps 10/15, seam
  +0.0229). Drift and acquisition co-located in early/mid backbone.
- Symmetric twin margin (q recall −0.33 [−0.47, −0.22] against the one-way margin): the tested utterance-level hinge; not frame-local contrast.
- Head-only and body-only scopes: worse than joint FOR q; not measured for the emphatics on the corrected trainer.
- Cross-voice invariance term A3 / A4: for that implementation (gradient into the encoder, donor audio after a host
  prompt); the principle is open.
- Weight interpolation parent → acquired: one path, one seed, one coefficient for encoder and backbone.

## Night-6 session (2026-12-17→18; receipts reviews/20261217_seqdist*/standing dirs)

- **Replay-language exclusion defect (MEASURED, ledger SEQ46-01):** all
  §37-family arms silently excluded the DE slice of the capability replay
  manifest (trainer default `--replay-languages` never overridden;
  replay_rows=2099, zero de rows). The §37 "capability replay falsified"
  verdict is INVALID/superseded — never tested. Matched comparisons among
  those arms remain valid on the effective PV-only replay.
- **Asymmetric launcher (MEASURED, SEQ46-02):** dgx2's deployed
  `standalone/run_train.sh` hard-coded the r9pool7s replay manifest,
  ignoring `UPB_REPLAY_MANIFEST`; SEQDIST-S23 and SEQZ1 therefore ran a
  different replay than entered. Fixed by symmetric deployment (84dcd9bf).
- **Velocity distillation (r8, MEASURED):** λ=1 cuts DE retention loss
  −0.0226 [CI<0] vs matched SEQREP (s11) and −0.0184 (s23 clean control) —
  a real partial effect at ~0.9% loss share. λ=2 STALLS (paired +0.0007
  ns, partial feedback 1.43×); unconditional-branch (null 0.5) STALLS
  (+0.0054 wrong direction); clean anchor_z add-on STALLS (−0.0035 ns).
  ARCH-03 preconditioning Rule-2 conditions audited 0/4 — stays held.
- **Corrected DE-inclusive replay (MEASURED, two seeds):** with DE rows
  actually in replay, λ=1 distillation gives DE retention Δ≈0 vs parent
  (s11 −0.0005 [−0.0047,+0.0036]; s23 −0.0012 [−0.0074,+0.0049]); plain
  corrected replay without anchors gives +0.0038 (point attribution ~71%
  flow-replay, anchor residual −0.0043 inconclusive). ES/PV-macro pass.
- **Three-step cumulative DE→ES→PT (MEASURED):** step-3 retains DE/ES
  (s23: −0.0023/+0.0015; s11: +0.0005/+0.0079 marginal) and acquires PT
  (0.240–0.242, §39-form PASS) on both seed lineages. PV safety does NOT
  seed-replicate: caps valid-only step3 s23 5, s11 12 (step2: 5/3; λ=2
  step2 s11 0). No promotable parent under §37 as written (caps ≤3).
- **ç|x contrast (MEASURED, independent review):** recall quotable
  (0.99+); absolute FA at n=70 NOT quotable (both parents fail the real
  rule; 4/5 arms flip within ±0.3 threshold). EXP panel (n=210 x): arm
  passes absolute under both rules (codec FA 4/210 primary), paired ΔFA
  −0.0048 no measurable worsening. Promotion form = EXP + paired (cxreview §6).
- **EOSPIPE on SEQDIST-S11 (MEASURED):** diagnose EOS_PATHOLOGY, fit
  COMPLETE, validate FAIL (proven premature harm pv11/de11) — no export.
  D1 multi-regime refit as configured is rejected for this checkpoint by
  the tool's own gates; tool remains Experimental.
- **T3 share 0.5 (MEASURED):** §46 FAIL — PV caps valid-only 2 PASS but
  FR Δ +0.018 paired FAIL; no share point passes both clauses (FR cost
  monotone in fragment share, caps non-monotone). Fragment line closed
  at the tradeoff curve unless a new lever appears.
- **TRIM on corrected recipe (MEASURED, 2026-12-18):** SEQTRIM §37 PASS —
  PV caps valid-only **0** (vs 5 untrimmed), DE retention intact, ç
  recall 226/226. Caps are Type-A silent-tail (53/53 valid-language,
  triage bundle); margins flat across steps (no monotonic erosion —
  cap items pre-separated at step 1); manifest trails >0.25s in
  69–97% of rows. Prevention-side trimming cures caps at step 2
  without PER cost. (TRIM-S23 historical reading confounded donor-only,
  ledger SEQ46-03; §44 two-seed verdict INCONCLUSIVE.)
- **Scalable replay (MEASURED, Neon #10 design):** 25% proportional
  pool (647 rows, trainer-effective 629) retains DE (CI-upper +0.0081),
  ES/PV pass, PV caps 0 — 4× pool reduction costs nothing measurable
  at step 2. Coverage-selected 25% pool built (100% segments / 91.7%
  bigrams vs 93.6/71.1 proportional; +20.8% duration confound noted).
  Minimum-replay frontier probing underway (10% screen queued).
- **PT nasal probes (MEASURED + independently reviewed):** hidden-state
  LDA marking legs QUOTABLE on fresh eval speakers incl codec tier
  (AUC CI-lowers ≥0.968); representation ≠ causal control (untested —
  activation-patching design specified); ɐ̃ joint quotable only with
  eval-population lock (posterior transport unstable); ũ identity
  blocked. SEQSTEP3 retains ɐ̃ marking at PTACQ level (0.772).
- **EOS repair tool (MEASURED):** fix pass #2 + independent confirm
  review → APPROVE-FOR-EXPERIMENTAL-USE (all 4 blocking silent-PASS
  constructions fixed with discriminating tests; pooled-union honesty
  restored). D1-on-SEQDIST validate FAIL stands (regime proven harm).

## Day-3 session (2026-12-19; receipts reviews/20261219_step4read, reviews/20261219_exps11)

- **Step-4 Arabic diagnostic (MEASURED, PROVISIONAL readout):** from
  TRIM25P-S23, 500 steps CV17-ar donor (licence RECORDED, guard PASS).
  Retention dual-bulk PASS vs parent AND frozen anchors on DE/ES/PT/PV
  (tightest PT pooled CI-up +0.0195 vs +0.020 bound). AR acquisition PER
  PASS (0.2919 ≤ floor 0.265+0.05; paired vs zero-shot ARFS0 −0.0277
  CI<0). Probe legs split: ʕ|ħ generated recall 0.969 FA 0.000;
  **q|k generated recall 0.074 (≈ zero-shot 0.056)** — 500 steps at
  donor-share 0.25 does not acquire q marking on generated audio
  (codec-tier real recall was 0.819: generation gap, not codec).
  ħ|h descriptive only (codec REJECTED). Caps FAIL: joint PV 7/180
  (s11 0, s29 5, s47 2 valid-only), PT Δcaps +3 > +2 guardrail; loops 0.
  DIAGNOSTIC only, no promotion. §56 gates as written.
- **EXP ç|x on TRIM25P-S11 lineage (MEASURED, PROVISIONAL readout):**
  absolute EXP cell PASS both arms under both locked rules (parent
  608/615 ç, x 4 codec/8 real; arm 600/615, x 5/8). Paired ΔFA ≈ 0
  (ns); Δrecall −8 tokens (speaker-cluster CI includes 0). Replication
  of the s23 retention result with a small paired recall dip.
- **PT nasal causal patching §57 (MEASURED continuous, PROVISIONAL):**
  TRIM25P-S11: transplanting nasal activations moves frozen probe +
  posterior scores bidirectionally/dose-responsively at L6/L12/L18
  (creation saturates α0.5; abolition α1.0 strongest, L18 largest on
  the cleanest pair); no sharp site. Binary flips undefined — clean
  oral-twin tokens already call nasal (decodability ≠ realised
  contrast). PTACQ replication instrumentally inconclusive
  (posterior sentinel, capped pair). Only 5/30 pairs align under
  free-running length equality (selection bias stated).
- **PT nasal twin separation (MEASURED, funnel n=88 pairs):** frozen-probe
  clean separation 0/88 pairs; oral-context tokens separate (2/3),
  nasal-context tokens do not (6/285) — twin ɐ in nasal context is
  realised nasal-like. Binary patching endpoints unavailable on this
  pool; continuous-score causality (§57) is the bounded claim type.
- **Arabic q|k Stage-A (MEASURED):** generated AUC 0.525 (chance),
  donor real [q] recall 1.000 — genuine generation gap, not threshold
  or donor dilution. Trimming parity reversed: donor trails shorter
  than replay trim pool (median 0.13s vs 0.18s).
- **Arabic q|k jitter/encoder audits (MEASURED/DOCUMENTED):** frame-shift
  ±1/±2 rescoring leaves generated AUC 0.48–0.53 (alignment jitter
  falsified). Schema: q vs k differ only in place feature (uvular vs
  velar stop) — conditioning subtlety is structural. A2 enriched donor
  slice built (10,074 rows, q-oversampled; sha 0ed4037e…).
- **EOS Stage-0/1 on SEQSTEP4AR-S23 (MEASURED):** diagnose
  EOS_PATHOLOGY proven (PV late 44–53%, PT early 38–43%, AR good
  82.8%); head-only pooled refit validate FAILS (Δgood ≤0 every
  regime) — single-head repair trade-offs regimes; no export.
  Caps mechanism = head drift; trimming falsified as cause.
- **CV17-ar licence (DOCUMENTED):** CC0-1.0 RECORDED from Mozilla legal
  terms in force at CV17.0 release (captured, hashed;
  reviews/20261219_licence). Donor authoritative for internal diagnostic
  training; no redistribution claim.
- **§58 factored Arabic arms (MEASURED, PROVISIONAL corrected readout):**
  from TRIM25P-S23 — A1 1000-step natural mix, A2 500-step q-enriched.
  Retention dual-bulk FAIL on PT in both arms (A1 pooled Δ +0.0096 CI-up
  +0.0234, pooled leg only; A2 +0.0226 CI-up +0.0394, both legs);
  DE/ES/PV(valid-only) PASS vs parent+anchors under corrected Q3 forms.
  Caps: A2 PASS 2/180, A1 FAIL 6/180 (spread 1/2/3). AR PER PASS both.
  Probe q|k: **0.241 (13/54) in both arms**, speaker-cluster Δrecall
  +0.185 CI excludes 0, AUC 0.663/0.696 — partial acquisition; all §58
  pass forms fail. ʕ|ħ at parent level (0.892 < literal 0.90 form).
  Loops 0. DIAGNOSTIC only; cumulative AR promotion halted (ancestor PT
  leg). reviews/20261219_step5read.
- **Readout-form correction (MEASURED, retrospective):** independent
  review found the frozen step-4/5 winsor leg was not the registered Q3
  form and the PV leg pooled invalid languages. Recomputed under Q3 +
  valid-only unit forms for step-4/A1/A2: every PASS leg still PASSes;
  every FAIL unchanged. Step-4 gated legs stand as corrected
  (`step4_corrected.json` supersedes the disclosed form deviation).
- **§59 factored discrimination (MEASURED, PROVISIONAL corrected readout):**
  B1 1000-enriched stalls on q (0.185, AUC 0.636), PT dual FAIL marginal
  both legs, caps 6/180 FAIL. B2 PT replay boost ×3 does NOT rescue PT
  (pooled +0.0214, substitution-dominated +177/+268 excess edits, boost-
  invariant vs A2) → enrichment line halted, no B3a. Factorial q cells
  {500nat .074, 500enr .241, 1000nat .241, 1000enr .185}: no monotone
  dose/enrichment effect (n=54, one seed). Stage-1 caps at 8 gen-seeds:
  A1 26/480, A2 18/480 distinct-seed (fresh-seed spikes at 59/61) —
  §58 A2 caps PASS was sampling variance. EOS diagnose PATHOLOGY in
  parent/A1/A2 (PV late-stop 50.0/44.1/46.0%) — inherited, not
  recipe-induced; caps belong to the EOS mechanism track.
  B3b 2000-natural (MEASURED): PT dual PASS improved (pooled −0.0094),
  AR PER 0.2588 best, caps 4/180 standard PASS, q 0.370/AUC 0.873/FA
  0.000 (Δ +0.315, CI-lo +0.154 — §59 form fails recall-point and CI-lo
  legs only), ʕ retained-form PASS 0.938. Natural dose monotone-ish
  .074→.241→.370 across 500/1000/2000 steps; enrichment never
  beneficial. §60 not licensed (q form incomplete, B3b EOS/8-seed caps
  unmeasured, one seed). reviews/20261220_neon14.

- **§60 replication (MEASURED, two seeds):** R1 seed-11 B3-recipe replica
  meets the §60 replicate criterion — PT dual PASS (+0.0020 pooled), AR
  criterion PASS (0.2594), q recall .352 (Δ +.296 CI-lo +.177, AUC .852,
  FA .055), ʕ retained PASS (.969). Natural-dose consolidation across
  seeds is real; q full form still fails recall/CI-lo legs on both
  seeds. B3b EOS completion: PV late .360 (lowest), PT premature .304
  (worst), caps8 2.26%. Dose curve MEASURED (R1B retrain): q
  .074→.241→.296→.333 at 500/1000/1500/2000, AUC .548→.833, ΔCI-lo
  monotone, FA flat — still rising at 2000 (decelerating), §61.4 fired.
  EOS CPU: bias cure falsified; PV late inherited
  item-persistent; late=fast/early=slow speech. Q5 gradient probe:
  ALLOCATION (donor energy ~25× PT replay, orthogonal — swamping+drift,
  not interference). Track C falsifier-1: INCONCLUSIVE (instrument) on
  PTACQ pool. reviews/20261220_s60, reviews/20261220_eos_cpu,
  reviews/20261220_s61prep, reviews/20261220_trackc.

- **§61 Track C geometry (MEASURED instrumentation facts, diagnostic):**
  mismatched-donor whole-trajectory patching (FT3, TRIM25P pool) shifts
  probe deltas uniformly −12…−39 in BOTH directions — off-manifold
  collapse; specificity neither confirmed nor falsified, §57 claims stay
  PROVISIONAL (NEGATIVE for whole-trajectory mismatched patching as a
  specificity instrument only). Model prefills text once into KV cache
  (source-verified; no per-step text token). Minimal pairs are 2-token
  insertions under the model tokenizer (28/35; 0/35 equal-length), so
  causal specificity must use anchored spans (Neon #18 protocol:
  suffix-anchored sufficiency primary). reviews/20261220_trackc,
  reviews/20261221_neon17, reviews/20261221_neon18.

- **§61/§62 dose + enlarged panel (MEASURED):** natural-dose curves rise
  to 3000 steps on both arms (D3a q .167→.222→.407→.500→.556; D3b
  .130→.204→.370→.500→.519; plateau falsifier not met). On the §62
  enlarged panel (213 marked/81 speakers) D3a@3000 (rec .446, ΔCI-lo
  +.338) and D3b@3000 (.502, +.386) pass the §59 q form on full AND
  disjoint-extension estimands; dose primary D3a−B3b +.103 with 97.5%
  CI [+.023,+.190] excludes 0; context D3b−D3a +.056 [−.004,+.120] is
  INCONCLUSIVE (tie-break: simpler D3a recipe; D3b PT retention better
  −.0189 vs −.0056). EOS diagnose at 1000/2000/3000: EOS_PATHOLOGY
  throughout (PV late .42–.47 inherited; PT premature .24–.32 present
  from step 1000) — clean-EOS gate fails, promotion HALTED, AR recipe
  frozen at D3a-3000-natural per §59 branching. Endpoint-checkpoint
  builder defect (S62-04) corrected and rerun @3000.
  reviews/20261220_s61prep/D3_REPORT.md.

- **§63 E4 duration-weighted replay (NEGATIVE for the tested form; MEASURED):**
  matched-seconds PT replay with T3 share 41%->66% preserves everything
  (all dual gates PASS; q|k .556 identical to D3a; s62 seed11 replica joins
  the enlarged-panel PASS) but PT premature-stop is 0.238 vs D3a 0.280 on
  judged items -- not a material reduction. Never-stop class 0/78 vs 3/84
  pooled (directional only). Caps8 D3a@3000: standard panel PASS, 8-seed
  pooled 2.26% > 2.0% leg FAIL. Promotion HALTED. E4 not adopted.
  reviews/20261221_e4harvest/E4_REPORT.md.
- **§63 Track C anchored prefill Gate-0 (MEASURED, diagnostic scope):**
  alpha=0 identity and L23 structural null reproduce panel-wide; on the
  TRIM25P pool the A1 creation effect localizes at L12 (frozen-leg median
  +1.15 at alpha=1, dose-monotone) with distant-suffix (+0.04) and
  wrong-modifier (-0.36) falsifiers null. PTACQ pool readout INCONCLUSIVE
  (instrument saturation), Gate-0a. reviews/20261221_gate0a/.

- **E6 EOS mechanism CPU diagnostic (MEASURED on frozen dumps; linear-probe scope):**
  on R1/D3A3000/E4C3000 free-running z-states (pre-end frames, grouped CV),
  remaining content is NOT linearly decodable from z beyond elapsed+length
  covariates (partial dR2 <= 0 in 5/6 cells; D3A3000 significantly negative
  on both panels), while elapsed decodes at R2 0.52-0.71. The EOS head
  direction is orthogonal to elapsed/remaining probes (|cos| <= 0.05).
  Early-stopping items show NO pre-cutoff Mahalanobis drift elevation
  (closer to the good manifold than good items near the true end).
  Stop time compresses true duration (stop ~ 0.2*Tend + 0.5*Lsym, all
  panels), unifying PT premature (long items) and PV late (short items).
  Supports H4 (absent progress representation) over H2 (drift) per the
  Neon EOS branch rules; TF counterfactual sec.64 is the discriminating
  test. reviews/20261222_e6/E6_REPORT.md.
- **Neon EOS mechanism review (advisory, reconciled):** ranking H4 > H2 >
  H5 > H1 (untested) > H6 (falsified as root) > H3; H8 aux progress
  supervision is the leading intervention only if TF also fails.
  reviews/20261222_neon_eosmech/RECONCILIATION.md.
- **TF counterfactual v1 (MEASURED, both arms pt):** under GT latents the
  EOS head fires at reference audio end (stop-gt_len median 0, real
  crossings 34/34), not at labelled content end: D3A3000 good 5/early
  7/late 22, PAR23 4/7/23 (free-run D3A 25/7/1). Early items coincide
  TF/free-run 6/7 (item-intrinsic locus). PAR and D3A profiles identical
  -> TF/E6 do not explain the PAR->D3A EOS difference. Neon H8 consult:
  HOLD; naive trim non-discriminating (causality); corrected paired
  Tend vs 0.5*Tend design owed. H1 audit (STIT n=300+300): replay trail
  p90 1.0s/17% >0.6s vs AR donor p90 0.15s/0%; AR lead median 0.66s.
  reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md, reviews/20261222_neon_h8/.
- **TF v3 paired differential (MEASURED, branch A1):** Tend-trim vs
  0.5*Tend negative control, both +25 silence frames, uncensored
  firing (clipped items excluded: pt 6/34, pv 13/90). pv: firing
  51%/48% (D3A/PAR) vs 1% control, discordant 38v0/36v0. pt: 32%/36%
  vs 7%, discordant 9v2/10v2. Paired delta-logit CIs exclude 0 at
  k=3/6/12 in all four arm x panel pairings; arm profiles again
  near-identical. Per locked sec.64c branch: A1 (completion-
  contingent response) -> H8-lite does not run; H1 pool trimming and
  free-run/TF calibration are next. `_eos_loss` audit: no long-row
  label drop (collate terminal EOS slot). Closed-loop vs open-loop
  timer not distinguished (pause/stretch probe owed).
  reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md + v3/ traces.
- **Track C A3 readout (INCONCLUSIVE, locked sec.8 rule):** LOPO
  steering machinery reviewed (PASS WITH FINDINGS; F2/F4/F5 fixed),
  deltas built from real Gate-0b captures (15/15 qualified), C9 smoke
  bit-identical 15/15, batch 12/12 cells COMPLETE 15/15 applied on dgx2.
  Readout executed 2026-12-22 (exporter located in repo
  reviews/20261218_ptnasal/ and dgx2 /tmp/ptpatch_read + /tmp/ptnasal18,
  hashes identical; thresholds reproduce Gate-0a exactly; embedded and
  locally recomputed decisions agree): verdict INCONCLUSIVE,
  c1_median_below_25pct_of_clean_gap — C1 median +0.212 vs clean gap
  +3.43 (floor 0.857), CI contains 0; C9 alpha=0 exactly 0; C3/C12
  descriptives exceed C1 (untested hypotheses). Not a clean negative:
  no pivot or larger-N licensed by this read alone.
  reviews/20261222_a3impl/A3_READOUT_RECEIPT.md + a3_readout.json,
  reviews/20261222_a3review/.

## INCONCLUSIVE: no difference shown (underpowered; not evidence of absence)
Function-space anchor, history noise, consistency term, voice dropouts, 2,000 steps; preservation deltas
−0.02 … +0.03 with intervals mostly containing zero.

## Withdrawn
"The hybrid arm acquires less q" (revision-2 trainer defect); "features give no advantage" (measured where any code
suffices); every statement resting on a logged loss of the revision-2 trainers (drifting learned weight).

## Open questions and what decides each
`PLAN.md` (P1-P3) and `docs/objectives.md`.

## MEASURED / NEGATIVE — PT recognizer instrument and D4 causal ablation (2026-12-24 night)

- **PT-native CTC head on frozen XLS-R-300M is insufficient as a
  lock instrument (measured, scoped)**: head trained on FLEURS
  pt_br (11.39 h) reaches VAL PER 0.367 (best @epoch 54), above the
  pre-registered 0.25–0.30 gate; battery under the unchanged v3 lock
  rule is LOCK_FAILED (no feasible tau). PT-only descriptive slice:
  COMPLETE recall 0.913 with DROP_LAST1 false-complete 0.827 — the
  final, usually reduced, phone is not certifiable by this head.
  Encoder fine-tune arms failed (joint: PER 0.713; frozen-head:
  diverged, PER 1.0). FLEURS has no pt_pt config. Receipt:
  `reviews/20261223_night/D2B_RECEIPT.md`.
- **Candidate-head ablation gives no directional EOS control
  (NEGATIVE for the tested heads L5H0/L6H3/L6H4 only)**: ablation
  perturbs trajectories (controls exact 100/100) but median firing
  shift is 0 in all ablation cells; attention-mass aggregates are
  near-identical across BASE/RATE_SLOW/TRUNC_ONLY despite stop
  deltas +0/+1/+73 replicating §66. Receipt: `D4_RECEIPT.md`.

## Transfer from Pocket Duplex overnight session (2026-12-23, documentation only)

Source: Pocket Duplex repo (Mac canonical), commits `b0ac6ed`/`006f905`
(W244/W245 preparation) on top of `c61a34f` (W242 close). Full receipts in
Pocket Duplex `experiments/results-wave2*.md`; ledger in
`research/EVIDENCE_LEDGER.md`. No UPB code, trainers or checkpoints were
modified; items below are candidate evidence for UPB's own adjudication.

- **Representation > lookahead (W233, verified)**: matched causal lookahead
  on Mimi lat32 does not close the Moonshine-emits gap (−.188 micro-WER);
  even a bidirectional ceiling closes only 31%. Encoder-layer content, not
  future context, differentiates. Relevant to any UPB frontend/backbone
  choice that trades temporal resolution against encoder depth.
- **Encoder-function distillation (W245, DGX2 on GB10 — verdict)**:
  causal student (logmel conv frontend + GRU256, 1.12M) trained to regress
  pooled Moonshine-emits trajectories at 1,482-item scale, arms
  {supervised-only, pure-distill 0 ms, joint CTC, pure-distill 480 ms} with
  pre-registered GO/PIVOT/NO-GO gates (Neon W244 review). Frozen-trunk
  linear-probe PER: lat32 .502 / emits .356 / supervised-only .578 /
  pure-distill .528 / joint .534 / 480 ms .653 (last with a recorded
  readout-misalignment caveat). Pure distillation beats supervised-only
  (−.050) but fails the ≥40%-gap-closure gate → NO-GO at this scale;
  full-pool re-extraction not justified by this result. Receipts:
  Pocket Duplex `results-wave245-distill.md`, `research/dgx2/MANIFEST_w245.json`.
- **Posterior-KL distillation closed for the tested pairing (W231/W239)**:
  phoneme-posterior KL into a BPE student is null at α=0.1/0.5 and harmful
  at α=1–2, joint and staged. Does not reject hidden-state/trajectory KD
  (W245 tests trajectory form) or sequence-level supervision.
- **Generative completion evidence (W236–W242, verified negatives)**:
  external target-blind verifiers on generated latents verify wrong content
  strong (AUROC .97) but cannot detect missing final units zero-shot
  (TRUNC1 ≈ chance in lat32/emits/broad/self-gen regimes); supervised
  coverage features recover TRUNC2 (.936) but not TRUNC1 (.738) or SWAP
  (.800). Consistent with this repo's NeuTTS deepening: Mini's END is
  content-blind (symbolic validity ≠ acoustic correctness). Pocket-side
  conclusion: completion knowledge must be internal/supervised, not an
  external zero-shot scorer; emergency interrupt must never be gated
  (invariant in Pocket Duplex `results-wave236-neon-design.md`).
- **NeuDecide empirical rates (W234/W246)**: released encoder final output
  is 3.125 Hz by graph hop arithmetic (160×2×2×8), not the documented
  12.5 Hz; the 12.5 Hz intermediate tap (conv1d_1) gives linear-probe
  PER .583 vs lat32 .503 (matched 600/200 subset) — semantic-trained
  encoder is phonetically weaker than codec latents. Flat tool schemas
  required; wrapper format silently abstains.
- **Evaluation-defect gates worth importing to STIT** (Pocket Duplex
  `experiments/regression_gates.py`): future-context perturbation with
  exact receptive-field accounting, edge-content preservation,
  rate-alignment checks, collapsed-target gate (pooled posteriors),
  zero-audio/metadata leakage lookup, panel-integrity scan (frame-0
  label spikes), CTC feasibility accounting with dropped counts.

## Pocket Duplex overnight transfer — Waves 263–278 (2026-12-24, documentation only)

Source: pocket-duplex HEAD 33d7367, OVERNIGHT_REPORT_2026-12-24.md.
Verified findings relevant to UPB adjudication:

- **Speaker-memorization validity gate (W269):** DailyTalk pool turned out
  to contain only 2 speakers (parquet-verified); adapter micro-WER .408
  same-speaker collapsed to .979 on unseen-speaker FLEURS-en. Any
  representation claim evaluated on few speakers must carry an
  unseen-speaker reality check before hyperparameter conclusions.
- **Matched-capacity decomposition (W267/W268):** trajectory-distill lift
  -.049 real; causality cost -.050; lat32 input bottleneck +.085 beyond
  causality (bidirectional ceiling .358 vs emits .273). Lagged-target and
  MLP-predictor variants falsified.
- **Same-space logit KD (W273)** helps on 2-speaker data (.391) but is null
  at multi-speaker scale (W274, +.004) — distillation gains must be
  re-validated after speaker-diversity corrections.
- **Corpus/channel fragility (W276):** clean-trained students blank
  (84% blank argmax) on crowdsourced speech at normal feature magnitudes;
  level-shift rejected. Latent-noise (W277) and waveform white-noise
  (W278) augmentation both falsified; real corpus diversity is the lever.
- **FLEURS official splits are NOT speaker-disjoint** (193/288 test
  speakers also in train, verified from TSVs) — relevant to any UPB
  evaluation using FLEURS splits.
- **Provenance mechanics:** immutable commit-addressed DGX2 snapshots +
  guarded receipts + no-remote-hot-patch rule prevented code divergence
  across ~30 GPU runs; resumable npz checkpointing for CPU encodes.

## Pocket Duplex transfer — continuation Waves 280–298 (2026-12-24, documentation only)

Source: pocket-duplex HEAD 5a4fc19+, OVERNIGHT_REPORT_2026-12-24.md.

- **Multi-corpus mixing (W280):** adding 491 speaker-clean FLEURS-train
  utterances to LibriSpeech training improved FLEURS transfer .950→.911
  (teacher pathway .728). Corpus diversity helps directionally; scale
  of real diverse data is the lever. Official FLEURS splits overlap
  speakers (193/288) — filter before mixing.
- **Failure isolation (W281/W286/W289):** adapter errors are
  substitution-dominated on clean held-out speakers; blank-collapse
  (84%) is adapter-specific off-manifold failure — the emits teacher
  blanks normally (.471) on the same audio. Blank-penalty decoding
  rejected (W283): blank lean is functional timing.
- **Trunk enrichment (W284/W290):** LS-trained adapter trunk improves
  phonetic PER .488→.385 and BPE token error .767→.516 cross-corpus
  (DailyTalk gold), closing ~64–70% of the lat32→emits gap. Candidate
  shared phonetic/linguistic state for perception-generation coupling.
- **Speaker coding (W285/W297/W298):** speaker linearly decodable ~99%
  (2-spk) / 89.9% (34-spk) in lat32, emits, and trunk alike. Multi-speaker
  training generalizes via diversity, not erasure; speaker-adversarial
  GRL monotonically harmed held-out WER (rejected).
- **tapB null (W287):** 512d pre-downsample Mimi input = lat32 student
  (−.002). Bottleneck is pretraining objective, not dimensionality.
- **Multilingual gate (W292):** Italian speaker-disjoint: supervised
  .865, EN-emits distill .837, EN-emits-input .742, Kroko-IT ASR .082.
  EN-only teacher must not scale multilingual; native teachers required.
- **z-advisory LOUO (W295):** production protocol honest AUROC .894 vs
  clock .838 on held-out texts; shipped in-sample .913.

## Pocket Duplex W300–W302 transfer (2026-12-24, PD HEAD 4352a8f)

- W300: Pocket internal z state predicts realized word boundaries in
  generated speech (AUROC 0.750 vs elapsed-clock 0.276); realized WER 1.073
  scopes the claim to realized-not-intended content. Candidate mechanism for
  UPB generation-progress diagnostics.
- W301: causal streaming smoke cost: Mimi encoder 6.88 ms/frame + adapter
  0.88 ms/frame on CPU (80 ms budget); Mimi streaming state 134 MB dominant.
- W302: NeuDecide abstained on all 240 prefix decisions of non-command
  speech (no early-call hallucination); command dynamics untested.
- Multilingual multi-teacher design (PD experiments/): teacher-reliability
  weighting, UPB phonetic auxiliary head, staged training; Kroko-IT encoder
  trajectory extraction blocked by sherpa streaming graph.

## Pocket Duplex W305-W310 transfer (2026-12-24, PD HEAD 5eafccb)

- Corrections: W300 z-advantage retracted under matched controls
  (z ~ energy ~ -time; remaining-content MAE clock 3.00 vs z 4.32).
- Proportional prefix training falsified (prefix50 0.847 = control);
  train-in-deployment-regime principle reinforced for staged components.
- IT gold-CTC Mac-scale WER 0.897 (scale-confounded); BPE feasibility
  0% bundle-internal (6.9% figure void, mispaired keys).
- NeuDecide conv1d_1 tap quasi-causal (cos>=0.97 truncation); mean-pooled
  probes inconclusive, sequence-aware probes needed.

## Pocket Duplex W311-W313 transfer (2026-12-24)

- Raw generative z: boundary info beyond clock (AUROC +0.067 LOUO),
  no remaining-content gain; readout head must match target.
- Truncation-based streaming training falsified (2 variants); native
  streaming objectives required. Mac-scale training comparisons are
  systematically under-converged — reserve discrimination for GPU scale.
- NeuDecide 3.125 Hz embeds BPE-infeasible (2/119); 12.5 Hz tap only.

## Pocket Duplex W314-W315 transfer (2026-12-24)

- Supervised raw-z boundary head: text-held-out AUROC 0.842 (vs 0.750
  clock+energy) — generative-state progress readout generalizes.
- Hard-alignment CE streaming objective: no collapse, parity with CTC
  control at Mac scale; truncation-based streaming training rejected.

## Pocket Duplex W316-W318 transfer (2026-12-24)

- 12.5 Hz phoneme-CTC infeasible 38.9% on FLEURS-IT (BPE 0%): rate
  granularity determines which supervision targets are even representable.
- Shipped adapter prefix stability WER 0.51 @50%; latency-vs-Viterbi is
  an alignment artifact, stability curves are the operative metric.
- Raw-z boundary readout integrated causally in generation loop.

## Pocket Duplex W319-W321 transfer (2026-12-24)

- @12.5 Hz granularity ladder: BPE feasible, bytes/phonemes ~40%
  infeasible (IT). Supervision target choice is rate-constrained.
- Delay decoding cannot fix prefix instability (hold-back collapses,
  lookahead vacuous under causal GRU); trained streaming objectives only.
- Raw-z boundary head generalizes to new texts (AUROC 0.83).

## Pocket Duplex W322-W323 transfer (2026-12-24)

- Boundary readout on generative z scales: LOTO AUROC 0.879 @40 utts,
  linear in PCA space (MLP no gain).
- Objective discrimination (CTC vs hard-CE) underpowered at fine-tune
  scale; converged runs queued.

## Pocket Duplex W324-W325 transfer (2026-12-24)

- Raw-z boundary readout: z-only = clock+energy+z (0.879 LOTO, ECE .045);
  redundant proxies identified and removable.
- Word-boundary aux: decodable (0.853) but no multitask benefit (null).

## Pocket Duplex W326 transfer (2026-12-24)

- Raw-z boundary head: noise-robust, alignment-sensitive +-2f, triggers
  anticipatorily (92% hit, >=320ms early median, window-censored).

## Pocket Duplex W327-W328 transfer (2026-12-24)

- Jitter augmentation trades -0.005 clean for +0.02 shift robustness.
- Cross-modal boundary fusion null (corr 0.77); heads are slot-complementary.

## Pocket Duplex W329-W330 review transfer (2026-12-24)

- Boundary head event quality weak (P0.43/R0.52 @+-1f): advisory only,
  promotion gates defined. Frame AUROC != event detection.
- Adopted UPB event-contract design: gen/playout clock map, advisory
  p_bnd + OOD abstain, PREMATURE_TERM_SUSPECT diagnostics, pause-state
  split. Progress anchored to playout commit, not raw z.
- Regression fixtures + asset manifest committed in Pocket repo
  (derived_assets/ASSET_MANIFEST.sha256).

## Pocket Duplex W279/W299/W332/W333/W335 transfer (2026-12-24, PD 75cf3fd)

- LS100: speaker scale does not fix FLEURS channel fragility (.452 LS vs
  .905 FLEURS); traj+KD distill both help at converged scale.
- Mixed corpus +5.8%: FLEURS -.036, LS unchanged.
- Event-head family closed (GRU/hard-neg nulls): z signal diffuse,
  advisory only. UPB EOS refit protocol = template for future heads.
- Closed-loop replay: acoustic-dip > current z-advisory policy; oracle
  retention .93. Transducer RNNT training launched (DGX2).

## M1 progress probe + forensics + STIT DEV screen (2026-12-25)

- Frozen D3A3000 progress readout: explicit cursor (I-a) falsified —
  linear+MLP probes fail terminal discrimination on audio-side and
  text-side divergence cells in PT and DE (AUC 0.29–0.52, FC ≥0.89).
- Divergence information IS present in frozen h_t: direct
  counterfactual classifier TEXT_MISMATCH AUC 0.845 vs length 0.509;
  variant-(a) m_hat terminal AUC 0.95–0.99 on full mismatch, but
  p_hat gates fail (advance 0.22–0.26; max p̂ ~1.08). No serving use.
- eos_head does not false-fire on text mismatch (paired diff +0.05);
  TRUNC suppression preserved (−0.32): no contradiction with §66.
- STIT ctc_completeness DEV (ES cache): tail_margin AUC 0.989/0.982,
  extra_tail 0.926/0.918; internal_del near chance (0.55–0.59,
  word spans do not rescue); only tau_term feasible. Conjunctive
  verdict does not lock.
- Next per Neon: M3 soft-DP feasibility; Level-II (c) design-only
  pending R_oracle (owner listening packs A2 + ES oracle v2).
  Receipt: reviews/20261224_night/M1_RECEIPT.md (ledger S72-01).

## Pocket Duplex overnight final (W341, 2026-12-25)

- Warm-started RNNT confirmed best LS100 student (0.421, 2 seeds).
- IT gates: data scale binds (gold=pseudo=0.86, joint 0.91).
- Speaker scale != corpus robustness (.452 LS vs .905 FLEURS).
- Tap50 phonetic probe inconclusive at 800 utts.

## Night 2026-12-25/26: ka floor STOP, variant-(a) free-running, EOS-invariance scan

- Georgian ejective screen STOP (prereg §9.1, recorded, no gate weakened):
  pinned recognizer vocab (2c733782da) has no ejective tokens —
  representable() FAILS all six ejectives, strict PER measurable 0/100 rows;
  collapse-PER (ejectives→plain twins, labelled diagnostic) 0.583 on eval100.
  Recognizer inadequacy, NOT falsification of ejective learnability (H1/H2/H3
  untested). Neon High HOLD concurs; Amharic-vs-Georgian re-ranking required
  before any recognizer-independent screen. Receipts:
  reviews/20261225_phonetic/{floor_v1.json,receipt_v1.json,NEON_RECONCILIATION.md}
  (ledger S72-02).
- Variant-(a) free-running: TF-trained heads transfer to correct generations
  (terminal p̂ 0.88–0.90); deranged-prefix mismatch is a measured null
  (AUC 0.499/0.503 TF-transfer; free-trained all arms 0.41–0.52 incl. Z) —
  faithful generation of a wrong plan has no internal mismatch to detect.
  On NATURAL premature-proxy stops (FREECAP/pt, n=18 vs 80): terminal p̂
  directionally lower (AUC 0.72 z+L12+L20; medians 0.841 vs 0.885 — no jump
  to 1.0 at EOS, no fall to realized fraction); m̂ null (AUC 0.38–0.42).
  Advisory/diagnostic only; serving gates unmet. Receipt:
  reviews/20261225_eosinv/VARIANT_A_FREERUNNING_NOTE.md (ledger S72-03).
- EOS-invariance proxy scan (existing artifacts, 0 GPU-h): on the one matched
  panel (G1-EMA vs A0-EMA, n=127 seed 11) DE→ES→PT cumulative steps leave EOS
  proxy bands indistinguishable (premature 18 vs 21, late 26 vs 26, cap 3 vs 1;
  medians 0.978/0.976). RAW→EMA reduces caps (23→3). D3A3000 PT100 cell:
  premature-proxy 18% [.117–.267], cap 0/100 (upper 3.7% > 2% gate at this n).
  Proxies only; permanent matched battery per PROTOCOL.md remains required.
  Receipt: reviews/20261225_eosinv/SCAN_ANALYSIS.md (ledger S72-04).

- Pocket Duplex W346-W351 transfer (2026-12-26, PD commits 2fa703d/3175aa8/
  d5994fc; receipt experiments/results-wave346-351.md):
  - RNNT padding-leak class: custom transducer DP allowed emissions on
    padded frames (t>=len), biasing loss low for short items. Fixed with
    per-item time mask; fwd+gradients verified vs torchaudio and an
    independent brute-force DP. Reusable preflight contract (tiny-subset
    overfit, tokenizer hash identity, denominator guard) available for
    shared experimental infrastructure.
  - Cross-corpus localization: FLEURS fragility of a converged LS student
    is NOT global normalization (own-stats renorm 0.867 vs 0.853 WER;
    per-item centering 0.877). Latent shift small (z-std 0.92), decoder
    margin intact -> representation-level off-manifold phonetic failure.
    Implication for UPB perception diagnostics: check renorm first (cheap
    falsifier) before concluding channel shift.
  - Functional semantics (W349/W351): NeuDecide final 3.125 Hz embeddings
    carry strong lexical-intent AUROC 0.834 (usable at 50% prefix: 0.732);
    its 12.5 Hz conv tap is at chance (0.541) and Mimi lat32 weak (0.582).
    Multi-rate split confirmed functionally: slow semantic clock vs fast
    phonetic clock. Candidate teacher for a compact native semantic head;
    pragmatic-intent reliability still untested.
- M3 emission feasibility (step 2, word-granular): REAL_MIMI_RT captures
  done (pt100 + pt196 anchor, 0 failures). Linear 96-d frame probe on
  normalized Mimi latents, speaker-disjoint (28 speakers, 158 items):
  NASAL-vs-ORAL AUC 0.681 (< 0.80 gate), SIL-vs-ORAL 0.825, SIL-vs-NASAL
  0.808. Word-level labels cap achievable AUC, so phone-granularity
  separability is neither proven nor killed; burden unmet. No serving use.
  Receipt: reviews/20261225_eosinv/M3_FEASIBILITY.md (ledger S72-05).
- Georgian ejective screen executed (2026-12-26, prereg v2): per-place
  domain probes frozen before readout; paired dose curve on 57 aligned
  panel items: lab EJ recall .062 (parent) -> .625 (D1000), vel .143 ->
  .500; FS0 continuation stays near parent (delta points +.44/+.43, CI-lo
  bootstrap unestablished at n=14-16). Velar aspiration false alarms in
  generations collapse .508 -> .016 with donor training only. H1 recall
  point gates met at D1000; screen promotes nothing.
  Receipt: reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md (ledger S72-06).
- Retention diagnostics at D1000 (100-item paired panels): PT/DE/ES
  PER unchanged (median delta 0); AR degrades monotone in donor dose
  (median dPER +.022/+.042/+.062 at 250/500/1000; FS0 0.000) —
  donor-specific retroactive interference localised to Arabic. Replay
  plain-stop FA shows no donor-driven increase. Registered section-62
  dual-bulk H2 form NOT TESTED (PV outstanding). (ledger S72-07).
- M3 phone-granularity: emission premise positive on REAL_RT latents
  (AUC .89-.94 speaker-disjoint); REAL->GEN transfer collapses below
  chance (.36-.43, domain shift); GEN-trained heads recover .84-.91.
  Soft-DP at chance for terminal truncation (.52) — alignment
  likelihood cannot verify completeness. (ledger S72-08).
- EOS oracle on Arabic panel replicates PT: duration-premature items
  are content-complete at natural stop (coverage median 1.0, suppression
  gain 0/30). No threshold-delay headroom on either panel.
  Receipt: reviews/20261225_eosinv/oracle_ar_v1.json (ledger S72-09).
- Pocket Duplex W355 correction (2026-12-26, PD 639136b): the W349-W354
  semantic AUROCs in the entry above used a duration-bucket split, not
  speaker-disjoint (bundle `conv` = waveform length; 25.9% exact
  transcript leakage). Corrected transcript-grouped values: NeuDecide
  emb 0.721 (not 0.834), lat32 0.572, conv tap 0.513, shuffled 0.511.
  Ranking survives, magnitudes do not. W348 "small shift" retracted:
  joint domain shift is large (0.985 separability) though affine
  alignment (renorm/CORAL) still fails to recover WER.
- Pocket Duplex W360-W381 transfer (2026-12-26, PD edde8cc/c21a04d):
  split clocks at genuine 50 Hz (Mimi encoder taps): phoneme PER 0.271
  native-50 vs 0.476 pooled; BPE best pooled (0.736) vs native-50
  (0.818), lat32 control 0.783 — phonetics wants the fast clock,
  lexicon wants pooling. Phonetic-stage-for-BPE closed for tested
  recipes: frozen cascade 0.7495 (W379) and joint multitask 0.7437
  (W380) both lose to direct pooled taps 0.7359 (same-session).
  UPB segment transfer EN->IT through shared union inventory (105
  segments): IT PER 0.4257 scratch -> 0.3987 EN-pretrained (W373,
  seed7; seed123 replication in flight at recording). Generative
  progress advisory-only: W378 frame MAE favors lat+z over causal
  clock, but W381 event crossing times favor the clock (10.9f vs
  12.0f @0.5, n=12) — internal progress is not yet an event
  controller and must never gate emergency interruption.
- W373 replication completed (PD chain4, seed123): scratch IT PER
  0.4380 -> EN-pretrained 0.3955. Two-seed mean transfer effect
  -0.035 PER (seed7 -0.027, seed123 -0.043). Claim upgraded to
  2-seed scoped support.
- Pocket Duplex W386 hierarchical ablation (2026-12-26, PD ccef181):
  identical 2-clock backbone (GRU@50Hz -> pool -> GRU@12.5Hz), phon
  auxiliary loss weight 0/0.2/1.0 gives WER 0.82avg/0.78/0.73avg vs
  direct pooled single-clock 0.736. Phonetic supervision rescues
  multi-rate trunks; neutral vs direct at this scale. W380's earlier
  null was architecture-confounded (no 12.5Hz GRU in joint arm).
- Pocket Duplex W387/W390 attribution correction (2026-12-26, PD
  b4f0599/3887b0e): the W373 EN->IT segment transfer (-0.035 PER)
  does NOT survive matched-compute controls. Scratch IT 40ep@lr1e-3
  reaches PER 0.374 vs transfer arms 0.401 (segments) and WER 0.900
  vs 0.906 (BPE pooled taps, trunk-only transfer). Transfer = warm
  start reaching mid performance sooner; shared-inventory head
  contribution inconsistent across seeds (+0.001/+0.058). UPB-side
  implication: staged cross-lingual pretraining claims must be
  benchmarked against longer target-only training, not matched
  epochs alone.
- Pocket Duplex W392/chain14 staged hierarchy (2026-12-26, PD cd2b7af):
  phon-pretrain Trunk1 10ep -> joint unfreeze (lam_phon=0.2) mean WER
  0.7136 (3 seeds) vs direct pooled 0.7382 (paired -0.014..-0.033);
  vs 30ep compute-matched controls edge shrinks to ~0.006 (noise).
  Staging is a reliable small win for multi-rate trunks, not a
  decisive superiority claim at matched compute.
- Pocket Duplex W396 generative-progress closure (2026-12-26, PD
  8c1a4d7): on W378 saved generations, a causal prompt-aware clock
  (true phone counts, 1 fitted scalar) reaches MAE 0.044 vs lat+z
  0.102; adding z to clock gives zero gain. Internal-state progress
  regression over a prompt-aware clock is closed on this regime;
  UPB-side internal progress diagnostics should benchmark against
  prompt-aware pause-gated clocks first.
- Pocket Duplex W394-full (2026-12-26, PD d4595ed): staged
  segment-pretrained hierarchical IT BPE beats direct pooled taps
  0.8613 vs 0.8907 mean WER (2 seeds, full 1600/400 panel, hid256);
  joint-from-scratch 2-clock is worse than direct (0.9158). UPB
  segment supervision as stage-1 of a 2-clock perception trunk
  transports EN->IT (cf. EN W392 D 0.7136 vs direct 0.7382).
- Pocket Duplex W394@hid512 (2026-12-26, PD 8c98797): staged
  2-clock IT BPE at hid512 mean WER 0.8082 (2 seeds, full panel),
  beating direct@512 0.8501 by -0.042 and unstaged hier ~0.830.
  Architecture (staged segment pretrain) and capacity compose;
  segment PER 0.328. Best IT BPE result on this panel to date.
- Pocket Duplex EN hierarchy complete (2026-12-26, PD 31a9cdc):
  direct pooled 0.7382@256 / 0.6855@512; staged lam0.2 0.7136 /
  0.6557. Architecture effect ~-0.025 and capacity ~-0.055 at
  both scales, composing in EN and IT. Staged segment-supervised
  2-clock trunks are the current best compact BPE frontend design.
- Pocket Duplex W397 cross-lingual staged null (2026-12-26, PD
  de3a5b7): EN segment pretraining -> IT staged BPE 0.8179 mean
  vs IT-only staged 0.8082 (matched epochs, hid512). With W387/
  W390, third matched-compute confirmation that cross-lingual
  pretraining adds nothing over target training in these recipes.
- Pocket Duplex W399 cross-corpus verdict (2026-12-26, PD 7ec8682):
  on TRUE FLEURS-en (src==1 panel, 490 items), staged hier 0.9003
  and direct pooled 0.9073 WER both collapse from LS 0.655/0.684.
  Neither tap frontend nor staged architecture confers corpus
  robustness (cf. W348 lat32 0.85-0.91). Panel-identity audit
  (audio/word identity vs bundle flags) is mandatory before
  cross-corpus claims — a mislabeled LS-identical panel produced
  a false "perfect transport" result this cycle (W398, retracted).
- Pocket Duplex W401 hierarchy x RNNT composition (2026-12-26, PD
  61850ea): staged 2-clock encoder + RNNT head WER 0.597 (EN panel
  @512) beats staged CTC 0.654 and direct-warm RNNT 0.635; frozen
  encoder matches unfrozen (0.600). RNNT predictor/joint learning
  on staged phonetic states is sufficient — the staged trunk is a
  reusable encoder for transducer training. Single seed; W404
  tests cross-corpus retention.
- Pocket Duplex W401 2-seed means (2026-12-26, PD ffac9e3): R_hier
  0.5963, R_hier_frz 0.6023, R_warm 0.6318, D_ctc 0.6557,
  R_scratch 0.6831. Staged-encoder RNNT composition replicates
  across seeds; frozen encoder within +0.006. Scaling test at
  N=2360 (W406) running.
- Pocket Duplex W406 RNNT-at-scale (2026-12-26, PD e65521f): N=2360
  effective, 2-seed means R_hier 0.5519 vs staged CTC 0.6155.
  RNNT composition advantage persists/grows with scale (-0.064).
  Note: RNNT bs32 was OOM-killed on long items; bs16 stable.
- Pocket Duplex W411-W413 Mac-local (2026-12-26, PD results-wave346-351):
  (a) NeuDecide emb semantic probe is bag-of-frames — frame-shuffle
  0.735 >= intact 0.721 macro AUROC, duration-only 0.534, ECE 0.159;
  mean-pooled native semantic head suffices, calibration binds.
  (b) AMI bc-vs-not within SHORT (LOMO): pooled mic latent 0.789 vs
  scalar reflex+duration 0.625 — learned-state communication to a
  confirm stage adds decision information (dev panel, high variance).
  (c) Generative z decodes intended text at 25% prefix (12-way 0.958)
  but remaining-phone count on unseen texts still favors the
  prompt-aware clock (MAE 3.64 vs 3.72): identity and progress are
  separate readouts. Relevant to UPB EOS/duration design.
- Pocket Duplex W414 (2026-12-26): latent bc discrimination on AMI
  reaches full-burst AUROC (0.789 LOMO) by 50% of the burst — learned
  state channels are usable at tentative stage, not confirm-only.
- Pocket Duplex W415-W417 (2026-12-26, PD results-wave346-351):
  pooled semantic probes match GRU probes (0.702 vs 0.721) but remain
  miscalibrated after temperature scaling (ECE 0.16->0.11); AMI latent
  bc signal is mean/std content, not duration encoding (R2 0.32);
  generative identity is equally decodable from z and realized lat
  at 10% prefix (0.938) — distributed content code, no plan-specific
  evidence. Calibration data, not architecture, binds abstention.
- Pocket Duplex W418/W419 (2026-12-26): nested selection honestly
  reproduces the mean+std latent pooling arm (0.836 LOMO), and the
  latent bc signal survives within-duration-tertile stratification
  (0.73-0.90 AUROC, duration-only ~0.45) — learned state channels
  carry content, not duration proxies, at confirm/tentative stages.
- Pocket Duplex W420-W422 (2026-12-26): calibration ladder trades ECE
  vs abstention ranking (Platt ECE .05 but hurts selection; temperature
  preserves selection) — no dominant calibrator at small val n;
  windowed generative readouts are local while global pooled probes
  break under content splices; AMI latent advantage is 2-of-3 meetings
  (deltas +.37/+.27/+.02), fresh confirmation needs >=4-6 meetings
  with sign consistency pre-registered.
- Pocket Duplex W423 (2026-12-26): sliding-window generative identity
  readout localizes content switches coarsely (median err 17% of
  length, 28% false switches pure) — prompt-swap diagnostics in UPB
  generation should use windowed readouts with smoothing, not global
  pooled probes.
- Pocket Duplex W424-W426 (2026-12-26): prompt-swap readout design
  settled at 25% windows + smoothing k=5 (median switch err 9%,
  false-switch 19%); per-meeting latent deltas need >=50 SHORT eps
  per meeting to beat AUROC noise; calibration needs >=45-70
  utterances for Platt ECE ~0.06 (temperature flat ~0.11).
- Pocket Duplex W427 (2026-12-26): windowed switch readout accuracy
  transfers across panels (0.88) but false-switch rate does not
  (19% -> 33%) — measure per panel/regime before trusting swap
  diagnostics.
- Pocket Duplex W428-W430 (2026-12-26): pooled semantic content is
  rate-created (emb .70 >> conv .53 at matched capacity) — slow
  semantic states are not substitutable by fast pooling; confirm
  pooling should be prefix-adaptive (mean early, mean+std late);
  margin-gated switch readouts trade localization rate for
  false-switch control with no dominant threshold.
- Pocket Duplex W431 (2026-12-26): naive pooled fusion of fast
  representations with the slow semantic state adds no FAMS signal
  (0.66-0.69 vs emb 0.70) — slow-state content subsumes pooled fast
  content at this scale; fusion needs gating, not concatenation.
- Pocket Duplex W432-W434 (2026-12-26): score-level fusion also fails
  (redundancy given slow semantic state); remaining-duration
  regression from prefix latents fails at all elapsed points
  (discrete bc identity is the usable signal, not time-to-go);
  per-family semantic performance ranges 0.49-0.94 under one macro —
  per-family budgets/calibration needed in staged semantic heads.
- CORRECTION Pocket Duplex W436 (2026-12-26, Neon High review,
  parent-verified): earlier W412/W418/W419/W422/W425 entries in this
  file are WITHDRAWN as pragmatic-bc evidence — the AMI bc label
  misses mm/mm-hmm/hmm/yep (41/108 negatives are true backchannels;
  latent probe separated nasal hums from oral words), the W419
  duration control was sign-inverted, and W428's conv tap is
  NeuDecide layer-0 (node 295/1372) with lat at 12.5Hz not 50Hz, so
  rate/compression attribution is void. AUROC arithmetic verified
  exact. Do not cite the 0.836/0.789 latent-bc numbers as intent
  evidence; LAN label fix + deep-tap probe queued first.
- Pocket Duplex W437 (2026-12-26): on the corrected bc label the
  latent advantage collapses to +0.018 over duration alone (0.765
  vs 0.747 LOMO; featD+dur 0.630) — confirms W436: most of the
  original margin was label artifact + duration.
- Pocket Duplex W438 (2026-12-26): strict label audit (ambiguous
  texts dropped) leaves latent-vs-duration edge +0.016 pooled,
  meeting-inconsistent — no residual pragmatic-bc latent signal on
  the AMI dev panel; fresh human-pragmatic labels required.
- Pocket Duplex W439-W441 (2026-12-26): generative identity
  confusions concentrate in hub text pairs (pre-screen prompt-swap
  pairs per panel); probability smoothing beats majority voting for
  switch readouts; cross-fit Platt calibration needs a positive-
  slope guard (unguarded flips weak labels silently while improving
  ECE) — pair ECE gates with AUROC invariance.
- Pocket Duplex W442-W444 (2026-12-26): temperature fallback cannot
  rescue flipped calibration labels (raw fallback stands); swap-pair
  hub screening gives small consistent gains; mean+max pooling gives
  no macro gain over mean pooling for semantic probes.
- Pocket Duplex W445-W447 (2026-12-26): hysteresis switch readouts
  dominated by entry-margin gating; nested per-label pooling
  selection gains only +0.008 (noise-level); margin source for
  gating is panel-dependent — select per panel/regime.
- Pocket Duplex W448/W449 (2026-12-26): pure-only readout selection
  must constrain false-switches then maximize coverage (minimizing
  false-switches alone collapses localization); conformal abstention
  controls coverage accurately but selective AUROC drops — do not
  ship confidence abstention on this evidence.
- Pocket Duplex W450/W451 (2026-12-26): readout selection rule R2
  (best margin-AUROC source, lowest quantile at pure falseSw<=0.15)
  transfers across panels; ensemble-disagreement abstention works
  for semantic probes (selective AUROC 0.767) where confidence
  abstention fails — single-seed, confirm multi-seed before use.
- Pocket Duplex W452/W453 (2026-12-26): pooling-disagreement
  abstention CONFIRMED across 4 seeds (selective AUROC .76-.79 @50%
  coverage vs full .71); seed-ensemble disagreement fails;
  confidence adds nothing on top. Architectural-diversity
  disagreement is a usable selective signal for semantic heads.
- Pocket Duplex W454/W455 (2026-12-26): pooling-disagreement
  selective gains are broad-based across semantic families;
  GRU-vs-pooled disagreement does not reproduce them — the signal
  is pooling-localization specific, not generic ensemble diversity.
- Pocket Duplex W456/W457 (2026-12-26): temporal-split disagreement
  fails (pooling-localization specificity confirmed); prob-smoothing
  k=9 halves switch false-alarms at preserved localization.
- Pocket Duplex W458/W459 (2026-12-26): disagreement selective
  gains replicate in direction on disjoint item halves (magnitude
  unstable); R2 readout selection transfers across halves, with
  margin-source choice the fragile step at small pure n.
- Pocket Duplex W460/W461 (2026-12-26): disagreement selective
  gains are split-robust in direction (12/12 cells) with variable
  magnitude; R2 readout selection is fold-seed stable (same margin
  sources, localization near oracle).
- Pocket Duplex W464 (2026-12-26): causal KV-transplant prompt-swap
  on Pocket generation is mechanically exact (no-op parity 0.0) but
  mid-utterance redirection fails (degenerate continuation / immediate
  EOS) — realized state dominates prefix plan at frame 40; try
  sentence-boundary swaps. Relevant to UPB conditioning design:
  prefix KV is not a freely steerable plan slot mid-generation.
- Pocket Duplex W462/W463 prototypes (2026-12-26): causal GRU
  predictive state beats persistence at 1.2s horizon but not
  memoryless features materially; jointly-learned 2-dim bottleneck
  states preserve confirm-stage performance while discarding
  duration encoding (frozen random control fails) — compact learned
  component interfaces are feasible without accuracy claims.
- CORRECTION Pocket Duplex W467 (2026-12-26, Neon review,
  parent-verified): W465 async-simulator and W466 modular-learning
  entries above are WITHDRAWN (vacuous/collinear by construction);
  W462 downgraded to weak/null; W464 KV-transplant had K-only/RoPE
  bugs — corrected equal-width K+V transplant still collapses
  continuation acoustics, so no mid-generation plan redirection.
  Do not cite W465/W466 outcomes as mechanism evidence.
- Pocket Duplex W468-W472 prototypes (2026-12-26): decorrelated
  modular learning works jointly and measurably forgets sequentially;
  frozen-sender bottleneck messages carry no cross-task info while
  joint bottlenecks destroy sender capability; corrected predictive
  GRU beats MLP+time at 1.2s (+0.036); non-vacuous async slow loop
  currently hurts bc outcomes; append-only conditioning also fails
  to redirect mid-generation (non-phonetic continuation).
- CORRECTION (Pocket Duplex W476 Neon adjudication, parent-verified
  2026-12-26, PD HEAD 5ace62c): the W468-W472 bullet above is
  superseded in part. "Joint bottlenecks destroy sender capability"
  (W469b) is WITHDRAWN — the sender was freshly initialized and
  trained only on the receiver task, so it never had the sender
  capability; true joint neg+temporal training (W473) preserves
  both tasks at bottleneck width >=8 and task-private 4+4.
  "Non-vacuous async" (W471) is WITHDRAWN — the fast reflex used
  oracle onset/bend timestamps, the stale counter was dead code,
  and async == sync on all decision metrics; a causal latent-norm
  detector (W479) fires ~25 frames before oracle onset because mic
  energy responds to agent speech. "Append-only fails" (W472) is
  WITHDRAWN as tested — it appended voice+text frames, overflowed
  the 250 context, and used a probe broken on pure continuations;
  corrected tests (W477-W481) show matched-row append is not
  acoustically disruptive but yields no phonetic redirection
  evidence. The GRU advantage survives in converged form (W478:
  +0.031 at 1.2s, paired, 7/9 cells). Do not cite the withdrawn
  W469b/W471/W472 conclusions as mechanism evidence.
- Pocket Duplex W482 reusable mechanisms (2026-12-26, PD ea773a4):
  (1) stack/comms.py learned communication bus — private recurrent
  state per component, stamped messages, delay/epoch buffers with
  stale-drop accounting; unit-tested. Time-segment component views
  create genuine complementarity (W487: learned ≈ oracle > shuffled
  on backchannel task) where random feature splits cannot.
  (2) stack/conditioning_adapter.py — trainable phonetic-plan
  adapter for Pocket generation: neutral zero-init parity (bit-exact),
  conditional-row-only injection, input and z_flow insertion modes,
  suspend/resume carries plan cursor + GRU state, +0.8% step cost.
  Directly relevant to UPB phonetic conditioning: a mutable intended
  -content memory decoupled from realized acoustic state, trainable
  with frozen backbone. Redirection training queued as GPU recipe.
- Pocket Duplex W488-W494 correction to the adapter entry above
  (2026-12-26 night): at zflow insertion, three training objectives
  (probe CE, source-anchor MSE, destination-trajectory MSE) all steer
  pooled-z readouts without changing phonetic content (teacher edits
  remain source-closer). Treat z-level conditioning as readout
  steering only; UPB phonetic conditioning experiments should use
  input-level insertion or boundary replanning, with teacher-edit
  evaluation rather than probe readouts.
- Pocket Duplex W496 R1 final + W503 redesign (2026-12-27 night,
  PD commits add5d68/fd05106, Mac teacher eval W500): input-mode
  phonetic plan adapter with destination-trajectory loss flips
  probe readouts but does not redirect phonetics (teacher edits
  A2B 20/20 tie, B2A 18/20 source-closer). Combined with
  W488-W494 zflow negatives: small adapters on a frozen backbone
  steer readouts only. UPB implication unchanged and strengthened:
  evaluate conditioning by realized phonetic content (teacher
  edits), never by probe flips alone.
- Device-skew warning for shared Mac/DGX2 decode paths (PD W502
  probe): DGX2 UPBTTS places Mimi on CUDA while the Mac package
  TTSModel pins Mimi to CPU (tts_model.py build_mimi().to("cpu")).
  PD decode_one forced CPU dequantization stats against CUDA
  latents and lost three GPU runs before a traceback probe found
  it. Derive every tensor device from its operands; never assume
  backend placement is identical across deployments.
- Cross-corpus evidence (PD W499/W501 corrected): phonetic PER
  degrades x2.5 LS->FLEURS vs BPE x1.7; frozen-encoder RNNT
  generalizes slightly better than fine-tuned (.732 vs .763
  tokWER FL). W499/W501 absolutes used blank-removal-first CTC
  collapse (optimistic on repeats); corrected recomputation in
  PD W504. Relative comparisons unaffected (same metric).

## Night 2026-12-26/27 LAN (dgx1): KABIG, PLAST, Tamil, trainer r9

- KABIG big panel (389 rows, paired cluster bootstrap): labial
  ejective acquisition confirmed at 500 steps (delta +0.271
  [0.143,0.400]) and 1000 (+0.427 [0.292,0.552], all measurer legs
  PASS); velar leg INCONCLUSIVE-power at every dose (39 tokens,
  3 sentence clusters; ASP-FA diagnostic collapses 0.373->0.015,
  not a negative). Conjunctive FAIL recorded; frontier held for a
  prospective blind vel panel (ledger S73-01).
- PLAST DE->ES plasticity (L1/L3/L4, both seeds, 500 steps):
  encoder-only L1 cannot acquire ES (PER .128 both seeds, paired
  vs L4 +0.038/+0.040) despite best DE retention (.084); selective
  L3 is ES-noninferior to joint L4 both seeds, DE-superior at
  seed23 only -> adoption gates not fully met; step-size confounder
  check owed (ledger S73-02).
- Tamil retroflex: stop_voiceless intervocalic JOINT_CALIBRATED
  (REAL + codec round-trip + permutation null PASS); donor screen
  reads JOINT_CALIBRATED on generated audio at 100/250/500 steps
  (recall .880/.940/.991 vs FS0 .350/.316/.368). Approximant capped
  MARKING_LEVEL_MAX (provisional twin route); lateral measurer-
  blocked FAIL_REAL in both calibrations (ledger S73-03).
- Trainer-revision pins r7/r8 photograph the e58f996-era trainer and
  refused every current-checkout training fail-closed; revision r9 +
  stage PLAST9 registered (S72-12). Deployed-ledger surgical deploy
  preserves final_revision; repo/deployed ledger reconciliation
  (464 vs 428 findings) and TESTS-REPO regeneration remain owed.
- Pocket Duplex W505b Tier-2 (2026-12-27, PD snapshot b582663):
  learned 16d causal bus between weight-disjoint frozen
  specialists beats random-projection and random-init-sender
  controls in both directions (paired CIs exclude 0, 2 seeds);
  clean-bus control shows the gain is masked-span imputation,
  not representation upgrade. Oracle recovery capped at 37-47%
  by independent-mask coverage (~57%). Reusable for UPB staged
  component training: independent pretraining + narrow-bus
  cooperation; retention under bus-only unfreezing is the open
  test (PD W506 design ready, checkpoints saved).
- Pocket Duplex W508/W510 prototypes (2026-12-27): three-specialist
  learned bus verified on synthetic tasks (gated routing matches
  always-on at 57% mean activation; shuffled collapses to nocomm).
  Retention: asymmetric bus-only unfreezing can cause severe
  structured forgetting at excessive LR (toy: orig-head acc
  1.00->0.67 seed-dependent), while refit probes recover part
  (drift vs erasure separable only with all three measures:
  orig-head, refit, pre-probe-on-post). Relevant to PLAST-style
  selective layer training retention claims.
- Pocket Duplex W512/W513 prototypes (2026-12-27, PD ec79e28 +
  0043630, synthetic controlled-impairment scope): W512 — recurrent
  communication sidecars between byte-frozen specialists (neutral-
  init incoming adapters, read-only specialist state, frozen orig
  heads) match a trainable-receiver control (+0.110/+0.023/+0.297
  vs solo masked) with clean retention by construction (bus-live =
  solo clean; bus-disconnected costs only B −0.028). Structural
  protection vs W510 forgetting: freeze the specialist, train the
  sidecar; measure bus-dependence separately from retention.
  W513 — emission triggering at matched rates: prediction-error
  triggering fails (linear next-state predictor R²≈0 from stale
  state; never beats periodic/random); message-change triggering
  (emit when payload moved since last send) dominates all controls,
  retaining ~97% of always-on gain at 53% message rate. Sender-side,
  predictor-free. Design rule for staged-component traffic in UPB:
  trigger on message novelty, not stale-state surprise. Track-D
  PlanPlanner scaffolding (separate planning state, neutral parity,
  suspend/resume-safe) unit-verified in PD; surrogate only.
- Pocket Duplex W514–W516 (2026-12-27, PD 6fd4bbd + 4a3b5c6,
  synthetic scope): W514 — training with emission dropout shifts
  the message-change accuracy/bandwidth frontier up at low rates
  (C +0.060 at 11% message rate, drop50) with crossover ~50% rate;
  measured timing shows hold policies are ~8% SLOWER than always-
  send (bandwidth saved, compute not — sender still steps).
  W515 — entropy-based receiver requests negative (receiver C
  below solo; rolled requests = true requests; hybrid ≤ msgchg
  frontier); learned queries remain open. W516 — late-join by
  passive subscription: newcomer +0.115 tapping existing protocol
  payloads, members bit-identical; sender removal degrades
  gracefully (A −0.028/B −0.046). PlanPlanner v2 (versioned plan
  revision, intended/generated/played accounting) unit-verified;
  surrogate mechanics only. For UPB staged sets: quote bandwidth
  and compute separately; join-by-subscription precedes protocol
  renegotiation. W517: eval-time sender step-gating saves little
  time (sidecar steps are a minor cost fraction; specialist
  encoding dominates) and destroys accuracy; compute savings need
  multi-rate component clocks, not message/step gating. W518:
  Δmessage is predictable (R² .4-.66) and predictive skipping
  matches an oracle trigger, but message-change vs last-sent
  dominates both — predictive emission closed. W519: multi-rate
  harness parity/suspend-resume/monotonic-delivery/0-tick-stop
  verified mechanically; eval-time multi-rate ticking is a poor
  accuracy/time trade. W520: trained multi-rate sidecar clocks
  also negative (small recovery, ~7% time) — encoder-level clocks
  are the remaining multi-rate hypothesis. W521: learned receiver
  queries dominated by sender-side message-change triggering
  (gate not met; two detached-penalty attempts invalidated and
  preserved). W522: frozen protocol on a replaced specialist
  transfers negatively; adapter-only refit recovers 94%. W524:
  ring relay retains 71% of mesh gain at half channels. W525:
  subsampled encoders at 2x/4x rates lose ~0.01 solo accuracy
  for 2-3.3x encode savings (mean-pooling collapses) — encoder
  clocks are the viable multi-rate axis. W526/W529: stacks compose
  with tick-aligned tasks (learned downsampling ≈1x stepped);
  future-token tasks at decimated rates starve. W528: ST-hard
  learned queries beat msgchg frontier at rate .25 (2 seeds).
  W530: joint sidecar training improves it further with clean
  retention intact. W531: stack replicates across seeds.
  W532-534: query delay ≤4 ticks ~free, dropout graceful;
  dropout pretraining redundant under joint ST; msgchg composes
  near-losslessly with multi-rate stacks. W535: query-dropout
  hardened ST training removes dropout sensitivity at small
  aligned cost — recommended default for staged query channels.
  CORRECTION (Neon adjudication, parent-verified): that default
  is WITHDRAWN — the ST-query promotion omitted the drop50+msgchg
  baseline, never counted reverse query bandwidth (×3-5), used a
  mathematically broken STE, and dynamic queries are inert
  (constant-mean probe). Sender-only gates with corrected STE
  are the surviving candidate; count reverse traffic and include
  incumbent baselines in every promotion gate. W537: sender-only
  corrected-STE gate sits on the drop50 frontier (no decisive
  advantage); clean-input emission remains the deployment risk.

## MEASURED — EOS forensics round 2 and KA-VEL2 sizing (2026-12-28, Mac-only)

- Terminal-silence gate false cuts (96-row D3b panel, no listening):
  `5232_altB` is genuine content loss by a clause pause; `4336` is
  proved unavoidable for any energy-only causal hangover (17.52 s
  pause; label content-vs-babble unresolved). Gate v2 without any
  completion signal (`v2_energy1`) recovers 46.14 s legit (= ideal
  bound); the proxy85 variant recovers only 19.58 s and its
  reference-span signal does not exist at serving, so serving use is
  dropped as specified pending human/ASR audit and a tier-2 dead-air
  ceiling. Ledger S74-11; `reviews/20261228_eos2/forensics/`.
- KA-VEL2 sizing: the v2 panel's 34 paired velar tokens / 20 clusters
  come from 30 primary-context tokens in 18/99 rows; the preregistered
  gate needs ≥150 paired tokens and ≥100 clusters, refuting the
  120-sentence unenriched target. Ledger S74-12;
  `reviews/20261228_eos2/acquisition/`.
