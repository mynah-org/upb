# DE ç — trained-context reproduction vs compositional generalisation (context stratification)

Date: 2026-12-17. Question (coordinator task): is DE ç (acquired; ç|x cell
QUOTABLE incl. codec tier, `reviews/20261217_contrasts/REPORT.md` §4+§6)
reproduced only in trained contexts, or does it generalise compositionally?
Method: observational context stratification of **existing** generations (no new
generation, no GPU job). Worker writes only under
`~/upb-runtime/readout-input-r0r5/night5/` on dgx2; every worker Python run went
through `cd ~/upb && . standalone/env.sh && $UPB_STAGE/cpu.sh …` (STIT pin
`~/upb-runtime/stit/8b9631f/src`). Scripts and JSONs are in this directory
(`stratify.py`, `test_stratify.py`, `data/`). No listening was performed.

**Status: PROVISIONAL.** `stratify.py` is new measurement code without the
independent review `docs/REVIEW_POLICY.md` requires (7 pure tests pass locally);
the underlying cell/exporter inherit the provisional status of the contrasts
report. **All strata below are observational**: they label tokens by context and
train frequency; they do not show causal control of ç by the model, and no such
claim is made anywhere in this report.

## Headline verdict (three-way, as asked)

1. **Reproduction in trained contexts: ceiling, measured.** DEACQ-S11@500 ç
   judged-positive 225/226 = 0.996 (Wilson 95% [0.975, 0.999]) vs zero-shot
   71/226 = 0.314; x twin share 5/70 = 0.071 vs 0.157 — reproduces §4 of the
   contrasts report exactly (same counts, independently re-exported here).
2. **Lexical (word-type) generalisation: measured, at ceiling.** ç tokens in
   eval words whose type never occurs in the R1+R2 train pool: **72/72 judged
   ç** (66 distinct unseen word types) vs 24/72 zero-shot and vs 153/154 on
   seen-word tokens. The acquired behaviour is not bound to memorised words.
3. **Phonological-context compositional generalisation: NOT TESTED by existing
   artifacts.** Every eval token sits in a coarse context that occurs in train
   (0 tokens in train-absent combined contexts); the phonologically novel
   contexts (ç after a back vowel, x after a front vowel, word-initial ç,
   geminate neighbours) have **zero eval tokens by frontend construction** (the
   expected IPA is allophonic: ç only after front vowel/consonant/nasal, x only
   after back vowel). The few rare-context tokens (7 ç + 1 x in train-rare
   combined keys; 10 ç after train-rare exact preceding segments) are all judged
   correctly but are **INSUFFICIENT DATA** (n < 20 each). So: reproduction +
   word-type generalisation within trained contexts — composition to novel
   conditioning contexts is neither confirmed nor falsified here; it is
   untestable with this frontend/eval panel.

## 1. Method and artifacts

**Cell (reused unchanged):** `calib_de_cx.json` (SHA-256 `4c1b232e…`, byte-equal
local/night2/night5), one-vs-rest feature (log max-posterior[ç] − log best other
symbol in the ±6-frame neutral-alignment window; ç below the 0.001 floor →
NO_EVIDENCE, never positive), threshold −3.8497. The cell is QUOTABLE incl. codec
tier on roundtripped real speech (contrasts §6); the generated-vs-roundtripped
domain gap remains unmeasured (inherited caveat). Reading: judged-positive share
on expected-ç tokens = recall analogue; on expected-x tokens = FA analogue.

**Generations (existing, 100 files/arm, eval panel):**

| arm | source (dgx unless noted) | export pairs | coverage |
|---|---|---|---|
| DEACQ-S11@500 | `exp/nc1/DEACQ-S11E500-EMA/gen_de500` | ç:x | 296/296 read |
| DE zero-shot W2 (ZS2) | `exp/nc1/DEZS2-W2-EMA/gen_de_w2zs2` | ç:x | 296/296 read |
| FR B3@500 | `exp/nc1/B3DONOR25-500-EMA/gen_fr500e` | ʁ:x (see §5) | 785/785 ʁ read |
| PTACQ-S11@500 | dgx2 `exp/nc1/PTACQ-S11E500-EMA/gen_pt500` | ʃ:x (see §5) | 174/612 ʃ read |

DE/FR wavs tar-piped dgx→dgx2 night5; aggregate SHA-256 over each arm's sorted
wav hashes is byte-identical on both workers (s11 `c96bbd19…`, zs2 `d47a9810…`,
fr `1c26b54b…`). Exporter = night2 `contrast_export.py` (SHA `8c029a0b…`) +
`make_panels.py` (`d34fd0b2…`), xlsr-53 snapshot `2c733782…`, condition/role
`generated/generated` (FR/PT neutral maps: ʁ→x, ʃ→x — the §5 lookalike tokens
align as the x token exactly as DE ç does, so the judged feature is the same
reading). The dgx2 s1 DE eval manifest and the transferred dgx gen manifest give
identical filename sets and identical IPA on 100/100 rows (checked in
`stratify_de_v2.json`).

**Strata** (recomputed from manifest IPA with the STIT pin
`expected_phones`, identical segmentation for train and eval, so phone index j
matches the exporter; definitions in `stratify.py` docstring):
prev/next within-word segment class (vowel_front incl. e,i,y,ø,œ,ɛ,ɪ,ʏ,æ;
vowel_back incl. a,o,u,ɑ,ɒ,ɔ,ʊ,ʌ; vowel_other; nasal; other_cons;
word_start/word_end), exact prev/next base segment (length stripped),
position (initial/medial/final), syllable proxy (onset iff next within-word
segment is a vowel, else coda — proxy only, no syllable parser),
geminate neighbour (within-word neighbour base == token base), word-seen
(word type with stress marks removed occurs in deduped R1+R2; also
word-seen-contrasting and exact (word,k,seg) variants — all three coincide on
every eval token here), speaker, utterance-level previous class.
Train frequency per stratum = token count in deduped R1+R2 with the same seg
(+ same stratum value; combined key = seg×prev-class×next-class×position),
binned absent (0) / rare (1–19) / common (≥20) in train.
**Insufficient-data rule:** a stratum with n_read < 20 is flagged INSUFFICIENT
DATA (rate still printed; mirrors the cell's ≥20/class floor). Wilson 95% CIs are
token-level (speaker clustering ignored — see NOT verified).

**Bug found and corrected during this task (retrospective impact stated):** the
first xling pass (`stratify_xling.json` on the worker, superseded, not copied
here) counted PT abstained/unread tokens as judged-negative, reporting PT ʃ as
read 612. Correct reading (v2, `data/stratify_xling_v2.json`): unread stays
unread, PT ʃ read = 174. DE numbers are unaffected (296/296 read in both passes;
v2 DE overall reproduces §4 exactly). Regression test `test_judged_of_unread_stays_none`.

## 2. Train inventory (DE R1+R2, filename-deduped) — what contexts exist at all

484 unique rows (240 duplicate filenames skipped; R2 ⊃ R1), 48 speakers;
ç 1,407 tokens, x 504 (matches contrasts `counts_r1r2.json`). Word types:
4,630 overall, 675 containing ç/x. The context inventory is phonologically
narrow — these are measured absences, not sampling gaps:

- **x occurs only after a back vowel** (504/504; prev bases a 175, ɔ 138, ʊ 94,
  ɑ 58, u 30, o 9). **No x after front vowel/consonant/start in train.**
- **ç occurs after front vowel** (1,264; prev bases ɪ 1,127, ɛ 94, ø 19, y 15,
  œ 5, i 4, ɜ 1), **after other consonant** (129; ɾ 73, l 38, n counted nasal
  11 with d 8, t 4, s 4, b/k/m 1 each), **after nasal** (11), vowel_other (1),
  word-initial (2). Notably **ç never follows base `e` in train (0/1,407)** and
  follows base `i` only 4 times — the frontend's "front vowel" context for ç is
  realised overwhelmingly as ɪ (largely the -ig/-lich suffixes).
- **Position:** ç medial 739 / final 666 / initial 2; x medial 221 / final 283 /
  initial 0. **Geminate neighbour: 0 tokens in train** (and 0 in eval).
- **Following segment for ç:** word-end 666, t 372, ə 180, k/ɜ 35, ts 32, s 27,
  others ≤13. For x: word-end 283, t 125, ə 65, rest ≤5.

Consequence (structural): because expected IPA is generated by the same
allophonic frontend in train and eval, the eval panel *cannot* contain
phonologically novel ç/x conditioning contexts. Any "unseen context" test on
existing artifacts is limited to (a) exact-segment grain, (b) rare combined
keys, (c) unseen word types — reported below with their (small) counts.

## 3. DE stratification (DEACQ-S11@500 vs zero-shot; per-stratum n, judged, train freq.)

Overall (reading check): s11 ç 225/226 = 0.996, x 5/70 = 0.071; zs2 ç 71/226 =
0.314, x 11/70 = 0.157. Alignment coverage 296/296 both arms; exporter sym
mismatch 0, unmatched rows 0. Full per-dimension tables (all dims, both arms)
are in `data/stratify_de_v2.json`; principal dims below. "judged" = judged
ç-positive. For ç strata read it as recall, for x strata as FA.

### 3.1 Preceding segment (the licensing context)

| seg::prev class | train n | s11 judged/n | s11 rate | zs2 judged/n | zs2 rate |
|---|---|---|---|---|---|
| ç::vowel_front | 1,264 | 199/200 | 0.995 | 67/200 | 0.335 |
| ç::other_cons | 129 | 23/23 | 1.000 | 4/23 | 0.174 |
| ç::nasal | 11 | 2/2 | 1.000 † | 0/2 | 0.000 † |
| ç::vowel_other | 1 | 1/1 | 1.000 † | 0/1 | 0.000 † |
| x::vowel_back | 504 | 5/70 | 0.071 | 11/70 | 0.157 |

† INSUFFICIENT DATA (n_read < 20).

Exact preceding base (ç): ɪ train 1,127 → s11 181/182 = 0.995, zs2 61/182 =
0.335; ɛ train 94 → 13/13 (zs2 6/13) †; ɾ train 73 → 13/13 (zs2 4/13) †;
l train 38 → 8/8 (zs2 0/8) †. Train-rare prev bases in eval — **all judged ç by
s11, every one INSUFFICIENT DATA**: ø (train 19) 3/3, y (15) 1/1, n (10) 2/2,
d (8) 2/2, œ (5) 1/1, ɜ (1) 1/1. No eval ç follows base e or base i (train 0 and
4): the task's "front i/e" cells are, in this data, ɪ/ɛ cells; an e-context
generalisation reading is **not tested** (0 train, 0 eval).
Exact prev base (x, FA reading): a 4/26 = 0.154 (train 175, zs2 8/26 = 0.308);
ɔ 0/20 (train 138); ʊ 1/11 †; ɑ 0/9 †; u 0/3 †; o 0/1 †.

### 3.2 Following segment and syllable proxy

Next class (ç): word_end 113/114 = 0.991 (train 666); other_cons 71/71 (485);
vowel_other 37/37 (215); vowel_front 2/2 †, vowel_back 2/2 † (train 12/10).
Next class (x): word_end 1/34 = 0.029 (train 283); other_cons 4/27 = 0.148 (152);
vowel_other 0/8 † (65); nasal 0/1 † (2).
Exact next base, the only train-absent exact contexts present in eval — both
INSUFFICIENT DATA: ç before ɑ (train 0) 1/1 judged; x before z (train 0) 1/2
judged (FA).
Position: ç medial 112/112, final 113/114 (train 739/666); x medial 4/36 =
0.111, final 1/34 = 0.029. **Initial position: 0 eval tokens for both segs**
(train ç initial = 2) — word-initial ç is untested by this panel.
Syllable proxy: ç onset (next is vowel) 41/41 (train 237; zs2 17/41 = 0.415);
ç coda 184/185 (train 1,170; zs2 54/185 = 0.292); x onset 0/8 † (train 67);
x coda 5/62 = 0.081 (train 437). Geminate neighbour: **False for all 226+70 eval
tokens and all 1,911 train tokens** — stratum structurally empty, untested.

### 3.3 Combined contexts (seg × prev-class × next-class × position) — the crux

Every eval token falls in a train-attested combined key; **0 tokens in
train-absent keys**. Common keys (train ≥20) carry 288/296 tokens and s11 is at
ceiling/floor there, e.g. ç|vowel_front|word_end|final 108/109 (train 625;
zs2 28/109), ç|vowel_front|other_cons|medial 68/68 (463; zs2 24/68),
x|vowel_back|other_cons|medial FA 4/27 (152; zs2 8/27), x|…|word_end|final
1/34 (283; zs2 3/34).
Train-rare keys (train 1–19) — **all INSUFFICIENT DATA**, s11 judged all ç
correctly, x correctly negative:
ç|nasal|vowel_other|medial train 7 → 2/2; ç|other_cons|vowel_front|medial
train 3 → 2/2; ç|other_cons|vowel_back|medial train 8 → 2/2;
ç|vowel_other|vowel_other|medial train 1 → 1/1; x|vowel_back|nasal|medial
train 2 → 0/1 (FA 0). (zs2 on the same 7 ç tokens: 2/7 judged.)
10 train combined keys have no eval tokens at all (incl.
ç|word_start|vowel_front|initial, train 2) — listed in the JSON; nothing can be
read from them.

### 3.4 Word identity — the one genuinely unseen dimension that is populated

| tokens | s11 judged/n (rate, Wilson) | zs2 judged/n (rate) |
|---|---|---|
| ç, word type **unseen** in train | **72/72 = 1.000 [0.949, 1.000]** | 24/72 = 0.333 |
| ç, word type seen in train | 153/154 = 0.994 [0.964, 0.999] | 47/154 = 0.305 |
| x, word type unseen (FA) | 3/20 = 0.150 [0.052, 0.360] | 4/20 = 0.200 |
| x, word type seen (FA) | 2/50 = 0.040 [0.011, 0.135] | 7/50 = 0.140 |

Unseen-word ç spans 66 distinct word types (e.g. bənˈaxrɪçtˌɪɡə, frˈaɪlɪç,
fˈɔøɜrˌaɪçən); seen-word ç spans 45 types. Crossed with combined-key bin:
unseen-word + common-context ç = 66/66 judged; unseen-word + rare-context ç =
6/6 †. Reading (observational): acquisition is not word-memorisation — s11
produces judged-ç on every unseen-word token, where zs2 sits at ~1/3 on both
seen and unseen words. Caveat: unseen words share the trained contexts (mostly
ɪç-final/-medial shapes), so this is type-level, not context-level, novelty.
The x unseen-word FA (0.150 vs 0.040 seen) is descriptively higher but the
unseen cell is n=20 — flagged borderline, do not over-read.

### 3.5 Descriptive errors (no causal reading)

The single s11 ç miss: `de__4533_3792_000756`, word glˈaɪç (seen type), final
after ɪ, feature −6.45 (strongly judged non-ç). The 5 s11 x→ç judged tokens:
4 after base a before a consonant, medial (nˈaxt ×2 types, nˈaxt͡s, ɛɾvˈaxzənən;
features −3.3…−3.8, just above the −3.85 threshold) and 1 after ʊ word-final
(ˈanʃpɾˌʊx). I.e. the FA concentrates in the pre-consonantal medial ach-Laut
context (combined key above: 4/27) rather than word-final (1/34).

## 4. Cross-lingual twin control

Literal x-token counts first (measured on the eval manifests with the pin
segmenter, `data/count_*.json`): **FR B3@500 eval IPA contains x = 0 and ç = 0
tokens; PTACQ-S11@500 eval IPA contains x = 0 and ç = 0.** There are no FR/PT
/x/ tokens for the cell to false-fire on — the question as literally posed has
an empty denominator in both languages (French /ʁ/ and Portuguese [ʃ] are the
phonetic neighbours the frontend actually writes). Supplementary lookalike
readings (same judged feature, neutral-aligned as x; labelled supplementary,
not headline):

| system | seg (expected) | selected | read | judged ç-positive | rate [Wilson] |
|---|---|---|---|---|---|
| FR B3@500 | x | 0 | — | — | no tokens exist |
| FR B3@500 | ʁ (suppl.) | 785 | 785 | 0 | 0.000 [0.000, 0.005] |
| PTACQ s11@500 | x | 0 | — | — | no tokens exist |
| PTACQ s11@500 | ʃ (suppl., PT orthographic-x correspondent) | 612 | 174 | 1 | 0.006 [0.001, 0.032] |

FR ʁ by preceding class: front vowel 0/232, back vowel 0/220, other consonant
0/236, word-initial 0/91, vowel_other 0/6 † — the cell does not fire on FR /ʁ/
in any context, incl. the front-vowel context that licenses DE ç (upper Wilson
bound 0.016 for that stratum). PT ʃ (read subset only): front-vowel prev 1/35 =
0.029, all other prev classes 0; coverage is the binding limit — 64/100 PT files
abstained whole in the exporter because the PT IPA contains segments absent from
the recogniser vocab (õ ×4 files, ʊ̃ ×60 files), so only 174/612 tokens (35
files) were read; the PT number is a read-subset share, not a panel share.
Not exported (INSUFFICIENT / not measured): FR ʃ (52 tokens; pairs were ʁ:x),
PT ʁ (91 tokens; pairs were ʃ:x). False-friend reading, stated precisely: on
the lookalike fricatives that exist in these panels the DE ç rule essentially
never fires (0/785 FR ʁ; 1/174 read PT ʃ), so the DE judged-ç rates in §3 are
not an artefact of the recogniser labelling any fricative position ç. This says
nothing about FR/PT /x/ proper (absent) or about DE perception by listeners.

## 5. Speaker / prompt dependence

- **Held-out speakers: verified, not just by design.** Eval manifest speakers
  (16) ∩ train speakers (48, deduped R1+R2) = ∅ (join in `stratify_de_v2.json`).
- **Prompt match has zero variance:** prompt_audio's speaker (filename field)
  equals the eval speaker on **100/100** rows; prompt_policy =
  explicit_independent on 100/100. Same-speaker mate prompts were used for every
  DEACQ (and zs2) generation. Therefore prompt/speaker dependence of the ç rate
  is **not identifiable from existing artifacts** — there is no contrast group.
  This is a limitation of the evidence, stated as such.
- Per-speaker ç (descriptive, confounded: each speaker has own texts/prompts):
  15/16 speakers at 100% judged (n = 4…28); the only miss is de-4533 (6/7). The four
  speakers with n ≥ 20 are 21/21, 22/22, 27/27, 28/28; the other 12 strata are
  INSUFFICIENT DATA by the n<20 rule (full table in the JSON). No speaker-level
  failure pattern is visible, but prompt quality was not measured here either
  (no prompt-audio QC was run in this task).

**Recommended prompt-swap panel (coordinator GPU, not run here):** take the
DEACQ-S11@500 checkpoint and the zs2 parent; generate the same 100 eval texts ×
3 prompt conditions {(a) same-speaker mate (current baseline), (b) a held-out
*other* DE speaker's mate, (c) a non-DE (e.g. FR) speaker prompt}; score with
the identical exporter+cell and this script's strata (prompt condition =
within-text factor, so text/context composition is held fixed). Any ç-rate
difference (a) vs (b)/(c) would isolate prompt-speaker dependence that the
current gens cannot; (c) also stress-tests cross-lingual prompt leakage. Cost:
2 checkpoints × 2 new prompt conditions × 100 files ≈ 4 gen entries — for the
coordinator to queue under the usual gates.

## 6. Verdict

- **Reproduction in trained contexts — MEASURED (ceiling).** In every
  train-common stratum with n ≥ 20 (prev front/other-cons, next
  word-end/other-cons/vowel_other, medial/final, onset/coda, common combined
  keys), s11 ç recall-analogue 0.99–1.00 and x FA-analogue 0.03–0.15, vs zs2
  0.17–0.65 / 0.09–0.30. This is the already-reported §31 acquisition, now
  shown to hold uniformly across trained contexts rather than in one corner.
- **Context generalisation within the trained context *classes* — measured
  descriptively.** s11 brings the minority conditioned contexts (after
  consonant 23/23, onset 41/41) from zs2's 0.17/0.41 to ceiling. But these
  contexts are train-common (129 and 237 train tokens), so this is coverage of
  the trained distribution at finer grain, not extrapolation.
- **Compositional generalisation to unseen word types — MEASURED.** 72/72
  unseen-word ç judged (Wilson lower bound 0.949), indistinguishable from
  seen-word 153/154, while zs2 is ~0.31/0.33 on both. Within the limits of the
  probe, the model has learned a ç/x allophone distribution indexed by context,
  not a word list.
- **Compositional generalisation to unseen phonetic contexts — NOT TESTED /
  INSUFFICIENT DATA.** Zero eval tokens occupy phonologically novel contexts
  (frontend construction); train-rare combined keys contribute 8 tokens, rare
  exact prev bases 10, train-absent exact next bases 3 — all judged correctly
  by s11, all below the n=20 floor individually. Pooling rare-context ç tokens
  (train_n < 20 at combined grain) gives 7/7, but pooling post hoc across
  unlike contexts does not create a stratum; it is reported as descriptive
  only. A real test needs a generation panel whose expected texts contain
  contexts rare/absent in train (e.g. word-initial ç after front vowel,
  ç after eː/yː in onset, x after front-round vowels) — but the current
  frontend will not write such IPA, so that panel first needs an expected-IPA
  source outside the allophonic rules (coordinator design decision, incl.
  whether judged-ç there is even the desired target).

## 7. Explicit INSUFFICIENT DATA strata

- Word-initial ç and x (any prev class × initial): 0 eval tokens (train ç
  initial = 2) — untested.
- Geminate-neighbour ç/x: 0 train and 0 eval tokens — structurally absent.
- ç after back vowel; x after front vowel/consonant/nasal/start: 0 train, 0
  eval — phonologically unwritten by the frontend; composition there untestable.
- ç after base e (front i/e cell): 0 train, 0 eval. ç after base i: train 4,
  eval 0.
- Train-rare combined keys: ç|nasal|vowel_other|medial (2 eval), ç|other_cons|
  vowel_front|medial (2), ç|other_cons|vowel_back|medial (2),
  ç|vowel_other|vowel_other|medial (1), x|vowel_back|nasal|medial (1) — each
  n_read < 20.
- Train-rare exact prev bases for ç (each n_read ≤ 3): ø, y, n, d, œ, ɜ, ɛ (13),
  ɾ (13), l (8) — individually insufficient; collectively descriptive only.
- Train-absent exact next bases: ç before ɑ (1), x before z (2).
- x onset (next is vowel): 0/8 judged — rate 0.000 but n < 20.
- x prev bases ʊ (11), ɑ (9), u (3), o (1); ç next vowel_front/vowel_back (2
  each); ç prev nasal (2), vowel_other (1).
- Per-speaker ç for 12/16 eval speakers (n = 4…17 each).
- FR ʃ (52 tokens, not exported), PT ʁ (91 tokens, not exported): no reading.
- PT ʃ panel share: only 174/612 tokens read (28% coverage, 64 files abstained
  on unmappable nasal vowels) — read-subset share only.
- Prompt/speaker dependence: zero-variance prompt match (100/100 same-speaker)
  — unidentifiable from existing gens (§5).

## 8. NOT verified

1. Independent review of `stratify.py` (and, inherited, of `contrast_export.py`
   / the ç|x cell) — results remain PROVISIONAL per `docs/REVIEW_POLICY.md`.
2. Causal control: strata are observational joins of expected IPA contexts to
   judged posteriors; the cell reads realised-fr
...[truncated 6013 chars]