# Cheap language acquisition inventory — es / de / kab / ta (2026-12-16, night thread #3)

**Scope.** Read-only inventory of what already exists on workers `dgx` and `dgx2` for the next
supervised acquisitions from parent **W2-HYBRID EMA** (checkpoint SHA-256
`0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5`, step 8,000; parent languages
cs/en/hi/it/sw/xh/yo). No GPU job was queued, nothing was trained, nothing on a worker was written.
Local writes are only in this directory. Every number below was measured in this session by the
commands quoted in §6; document-derived numbers are cited to their file/section and labelled as such.

**Evidence labels.** MEASURED = counted here on the workers. DOCUMENTED = cited from a repo record.
NOT VERIFIED = searched for and not found / not checked. A measured label count is not a capability.

---

## 1. (a) Per-language inventory, with provenance

Paths: `$UPB_STAGE = ~/fable-upb-staging`, runtime `~/upb-runtime`, phoneme-line tree
`~/frankenstein-lab/phon`. STIT pin on both workers: `8b9631f3df872982909d914f60b2b949442844ff`
(`git -C ~/upb-runtime/stit/current rev-parse HEAD`, both workers, measured).

### 1.1 The buildable MLS pools (es, de — and fr as the control that proves the method)

The French donor was built by `experiments/s1/build_dose.py` from the phoneme-line manifest
`v3a_train_ipa.jsonl` (fields `path/duration/transcript`+`transcript_orig`; `transcript` is IPA,
`transcript_orig` is orthography). The FR build that produced `fr_dose/R3.jsonl` filtered that
source by path substring; its REPORT records `rows_found 4832` for French, which is exactly the
`mls_frv` row count measured here — the same substring method gives es (`mls_esv`) and de (`mls_dev`):

| pool | source rows | unique audio paths | hours (Σ `duration`) | speakers (field) | audio present on this worker |
|---|---:|---:|---:|---:|---:|
| es `mls_esv` | 4,484 | 4,211 (273 paths ×2 rows) | 18.694 h over 4,484 rows incl. duplicates | 86 readers | dgx2: 4,484/4,484 rows present |
| de `mls_dev` | 4,856 | 4,856 | 20.004 h | 116 readers | dgx2: 4,856/4,856 |
| fr `mls_frv` (control) | 4,832 | 4,832 | 19.999 h | 138 readers | dgx2: 4,832/4,832 |

Source file (dgx2 only, see blocker B1): `~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl`,
135,960 rows, SHA-256 `65cfaf4b1f247eaf76a89a49b183333af5129321534f10eb57092f81a227187b` — byte-identical
to the `source_sha256` recorded in the FR `REPORT.json` on both workers (measured `sha256sum`).
Duration profile (all three): median ≈14.8–14.9 s, q05–q95 ≈10.5–19.9 s, all rows in 2–20 s — the
same long-row profile as the FR donor, with the stopping/EOS consequences already documented for FR
(`docs/SUPERVISED_TRACK.md` §11 prediction iv, §22).

Build_dose eligibility with the *current* repo code (≥12 rows of 2–14 s per reader; measured here on
deduplicated paths): eligible readers es **66**, de **78**, fr 80. After holding out 16 eval readers,
training readers available: es 50, de 62. Since a subset of *h* hours uses `round(h·3600/150)`
readers (1 h = 24, 2 h = 48, 3 h = 72), **R1 and R2 are buildable for both es and de; R3 (3 h) is
not** under the current eligibility rule. (The historical FR R3 was built 2026-12-12 under dose-build
schema 1; do not assume it reproduces under schema 2 — itself a small reproducibility gap, §5.)

Existing derived manifests (both workers, hashes measured identical):

| manifest | rows | SHA-256 (prefix) | status |
|---|---:|---|---|
| `~/upb-runtime/exp/s1/fr_dose/R3.jsonl` | 722 | `c9a10496b976…` | donor used by FX/B1/B2B/B3 arms; receipt CC BY 4.0 RECORDED |
| `~/upb-runtime/exp/s1/fr_dose/R1.jsonl` | 238 | `e21025a1ada2…` | 1 h arm |
| `~/upb-runtime/exp/s1/fr_dose/eval.jsonl` | 100 | `4b1091ce9c6a…` | reader-disjoint FR panel, 16 speakers, 0.342 h |
| `~/upb-runtime/exp/s1/fr_dose/dev.jsonl` | 22 | `89beaaf0eedd…` | donor dev |

No `es_dose/` or `de_dose/` directory exists on either worker (searched `~/upb-runtime/exp/s1/`):
**the es/de donor manifests do not exist yet** — they must be built (CPU, `build_dose.py`, §4).
Subsample pools that do exist and must not be confused with donor-grade pools:
`$UPB_STAGE/data/mls23clean/train.jsonl` (SHA `3e202b72d9aa…`, 7,612 rows / 14.105 h over 23
languages; es 398 rows / 1.219 h / 54 speaker-field ids, de 393 / 1.203 h / 75 — rows are ~11 s
excerpts, q05–q95 10.2–11.9 s) and `$UPB_STAGE/data/mls23/test.jsonl` (SHA `41d7d3e2a60e…`, 666 rows;
es 30, de 28). These are legacy Mixed23-line pools; the full MLS audio is in the v3a prefixes above.

Licence/receipts for MLS: FR donor receipt on both workers (`fr_dose/R3.receipt.json`):
"Multilingual LibriSpeech, French … licence CC BY 4.0, licence_status RECORDED — licence as recorded
in the phoneme training record and published by the corpus; text of the licence not re-downloaded".
No equivalent es/de receipt file exists yet (only the fr `*.receipt.json` files were found under
`exp/s1`). The corpus-level licence is documented in
`reviews/20261215_research/PUBLIC_DATASET_CANDIDATES_20261215.md` §5 (`facebook/multilingual_librispeech`,
CC BY 4.0, sha `2e83e618…`). A build_dose run for es/de must write its own receipt the same way
(FR pattern: source sha + licence recorded per manifest) — that is a build step, not a finding.

IPA route: v3a `transcript` is phoneme-line IPA (the same label family as the FR donor and the
Mixed23 lineage; per-row frontend identity/version fields do **not** exist in v3a rows — measured
field list). There is no MIT-frontend table status for es/de in any record found here: **NOT VERIFIED**
(§5). The safe statement is the FR precedent: es/de would reuse the historical phoneme-line IPA route,
consistently with fr R3, and must be labelled as such (not "MIT-verified", not silently substituted).

### 1.2 Kabyle (kab) — already acquired as a diagnostic, not a new acquisition

| item | value |
|---|---|
| donor manifest | `$UPB_STAGE/run/kab1b/kab_train.jsonl`, 9,793 rows, **10.003 h** (Σ duration), 144 speakers (speaker field), SHA `856925b3c956…`, both workers identical |
| source | Common Voice 17 Kabyle (builder/audit notes; mirror `fsicoli/common_voice_17_0` snapshot `8262c16b…` present on dgx2 only under `$UPB_STAGE/data/kab_raw/hf_cache/`); CC0-1.0 recorded in builder docstring copies — **no upstream dataset receipt** (§5; `STATE.md`: "KAB/TA upstream receipts still missing") |
| text/IPA | both present (9,793/9,793 rows); text has real punctuation (`.` 7,694, `?` 1,545, `,` 1,496); IPA stress marks **0** |
| eval panels | `$UPB_STAGE/regression/upb_native_r9/panels/acq/kab_eval.jsonl` 1,352 rows (SHA `181f2da22853…`); `panels/acq_xz/kab_zx.jsonl` + `kab_zx2/kab_sx2` (146/146/58 rows, dgx has extra `kab_sx2`+`kab_zx2` files dgx2 lacks); `run/kab1b/eval.jsonl` 1,554 rows |

Kabyle on W2 is **done as diagnostics**: plain-supervised arms K0/K0b/K0L/K0Lb (§29–35, FINDINGS),
4k cells K0X/K0Xb (q 0.848/0.727 EMA, `STATE.md` Gate-0), parent W2 zero-shot q 0.121 / k-FA 0.024
(`STATE.md`, R0P7; generation dir `R0P7-W2-KAB-EMA` present on dgx). Re-acquiring kab as a "new
language" would repeat measured work; its open items are consolidation gates and the missing
upstream receipt, plus §29's stop: "Kabyle macro-gated training (recogniser floor invalid)".

### 1.3 Tamil (ta) — diagnostic acquisition exists; full-backbone pool does not

| item | value |
|---|---|
| donor (corrected replay) | `$UPB_STAGE/run/ta3/train.jsonl` (dgx2 only), 4,854 rows of which **ta 3,447 rows / 5.772 h / 39 speakers**, SHA `1c78b6e35078…` |
| realignment set | `$UPB_STAGE/data/ta2_realign/train.jsonl` (both workers, SHA `5322915a1c41…`, 4,571 rows mixed-language; ta subset 2,271 rows / 3.779 h / 39 speakers) + `dev.jsonl` 601 rows (SHA `c8f9e52ec462…`) |
| older set | `$UPB_STAGE/run/ta2/ta_train.jsonl` (SHA `544e1c37b556…`); audit (`run/ta2/ta2_audit.json`): 3,447 train rows, 257 eval rows / 11 speakers / 0.39 h |
| eval panels | `run/ta2/ta_eval.jsonl` 257 rows; `ta_eval_text_disjoint.jsonl` 83 rows; `run/ta3/eval.jsonl` 459 rows (dgx2) |
| source/licence | `data/ta_raw/` holds `ta_in_female.zip`+`ta_in_male.zip` and line indexes (2,335+1,956 rows); builder/migration notes attribute CV17-ta via the fsicoli mirror (CC0 recorded in notes). **No upstream dataset receipt** (same STATE gap as kab) → pool is not authoritative for a promoted generation |

Tamil acquisition evidence is on the **legacy Mixed23 parent** (LoRA/table arms, Playbook §2;
corrected-replay B9 on Mixed23), and §24 of SUPERVISED_TRACK explicitly keeps Tamil out of cumulative
training until (a) B11 short-item stratification is reproduced and (b) a full-backbone Tamil donor
receipt exists. There is **no W2 zero-shot Tamil generation and no full-backbone (joint-scope)
Tamil arm on W2** in the `exp/nc1` listing searched here. Tamil is therefore not a cheap next
acquisition; it is a receipt+parent problem first.

### 1.4 Parent pool and retention panel (shared inputs for any new acquisition)

- Replay/parent pool: `$UPB_STAGE/data/r9pool7s/train.jsonl`, 11,412 rows / 22.255 h, SHA
  `44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09` (both workers);
  cs 1,991 / en 1,816 / hi 1,518 / it 2,000 / sw 2,000 / xh 348 / yo 1,739. Speaker field is
  per-recording for cs/en/hi/sw/xh/yo (10,256 distinct ids overall) — **not** a speaker count,
  except it (reader ids in the pool audit). No es/de/fr/kab/ta rows.
- Retention panel: `$UPB_STAGE/regression/upb_native_r9/panels/panel_test8.jsonl`, 202 rows
  (SHA `c1d64f18d8aa…`); langs cs23 en30 hi30 it28 rw10 sw21 xh30 yo30. Calibrated retention
  languages are cs/en/it/sw only (§22.4); hi/xh/yo are uncalibrated at the recogniser floor
  (SUPERVISED_TRACK §10.4, §22.1) and rw is a non-parent extra.
- ZS1 panel (zero-shot instrument, dgx only): `~/upb-runtime/exp/zs1/panel.jsonl`, 464 rows,
  SHA `6f6b73146418…`; de 24 rows, es 16, fr 24 (kab/ta absent). Its inventory
  (`inventory.json`, SHA `ddbb1a04…`) classifies panel segments against the G1 parent inventory:
  de — unseen/fallback types include `ç` (43 F-tokens), `y/yː/ø/øː/ɜ/ɑ`; es — only `β` (27 tokens)
  unseen, everything else seen segments; fr — `ɑ̃/y/ø/œ̃` unseen. This is the cheapest existing
  "what is new vs parent" evidence and it agrees with the segment counts in §2.

### 1.5 Other pools present (for completeness; none is a drop-in donor today)

v3a also carries recipe_eu/recipe_africa prefixes (Mixed23 legacy pools with IPA `transcript`):
measured prefix rows include tr.cv 7,612, ru.cv 7,274, cs.cv 5,099, et.cv 4,532, ha 4,736,
am 4,114, en 3,878, ko 3,358, zu 3,552, pl.fleurs 3,386, it.fleurs 3,573, nl.fleurs 2,822,
pt 2,111, nl 2,209 (unique audio paths pt 933, nl 1,789 — v3a rows repeat audio, weighted).
`mls23clean` covers 23 languages at ~130–400 rows each. Caveats that block drop-in use: (i) the
recipe pools' speaker ids are not in MLS filename layout, so `build_dose.py`'s reader split does
not apply without speaker recovery; (ii) ZS1 recogniser floors **fail** for am/ha/hi/ko/ru/rw/tr/yo
(`valid_languages` in ZS1 recognition.json, measured §3) — acquisitions there cannot be PER-gated
today; (iii) pt (nasal vowels) and nl/tr (front-rounding) largely duplicate the fr/de contrast
sets. Tier after es/de: pt is the only one with a clearly *additional* contrast family and a
passing recogniser floor, but it needs a unique-path donor build from a repetition-heavy source.

---

## 2. (b) Phonetic marginal gain vs the W2 parent (+ fr acquired)

Segment counts: STIT pin segmenter (`stit.segmentation.segment_word`, contract `stit.ipa-seg/1`)
over the full manifests above; stress marks counted as segments by the segmenter and shown where
relevant. Parent-pool counts are per-language segment profiles of `r9pool7s` (cs/en/hi/it/yo
measured segment-wise; sw/xh not segment-profiled here — aggregate *character* counts over the
whole pool are given where the claim needs all seven, e.g. `ç` = 0 characters in 11,412 rows).

| contrast / segment | parent W2 pool (measured) | + fr acquired (fr v3a) | es (measured) | de (measured) |
|---|---|---|---|---|
| front-rounded `y, yː` | 0 chars in pool | y-chars 16,359 (y+yː) | 0 | y 2,389 + yː 2,738 = 5,127 segs |
| front-rounded `ø, øː` | 0 | ø-chars 3,629 (ø+øː) | 0 | ø 2,125 + øː 1,174 = 3,299 segs |
| `œ` | ~0 (it 1) | œ-chars 5,622 | 0 | 1,131 segs |
| nasal vowels (combining `̃` tokens) | 4,442 (hi+yo) | 39,832 | 0 | 5 |
| `ç` (ich-Laut) | **0 chars in pool** | 0 | 0 | **14,125** |
| `x` (ach-Laut) | cs 1,048; hi 33; yo 24 | 0 | 5,045 | 4,927 |
| vowel length `ː` tokens | 41,058 (cs/hi/it/en) | 1,102 | 87 | **65,125** (iː 19,736; ɑː 12,647; eː 11,975; oː 7,892; uː 7,262; yː 2,738; øː 1,174; ɛː 1,689) |
| geminate consonants `Cː` | it tː 1,578 / kː 653 / pː 256 | ~0 | 0 (pː 87 artefacts) | 0 (doubled pairs ≤138) |
| tap `ɾ` | hi 6,070; yo 4,390; en 803; it 584 | 0 | **38,396** | 33,305 (labelled rhotic) |
| trill `r` (segment) | it 12,654; cs 3,341; hi 686 | 0 (fr uses ʁ) | **4,929** | 10,158 |
| `ɾ`\|`r` contrast in one language | no (hi/yo ɾ-dominant, it/cs r-dominant) | no | **yes: 38,396 vs 4,929** | both labelled, 33,305 vs 10,158 |
| lenited fricatives `β ð ɣ` | β 0, ð en 2,705 only, ɣ ~0 (5 langs measured) | 0 | **β 11,461; ð 22,077; ɣ 4,122** | 0 / 3 / 0 |
| `θ` | en 381 only (5 langs measured) | 0 | 10,328 (Castilian system) | 0 |
| `ʎ` / `ʝ` | it ʎ 785; ɲ cs 2,197 / it 634 | 0 | ʎ 3,415; ʝ 1,824; ɲ 1,794 | 0 |
| `t͡ʃ` | it 1,466; en 565; cs 898 | 0 | 2,107 | 431 (+ t͡s 9,990) |

**Spanish — what is actually new.** The 5-vowel system (e 90,378; a 88,115; o 66,259; i 34,393;
u 15,296 segments) is *not* new: it/hi/sw/en cover the qualities, no length (ː 87), no nasal
vowels, no front-rounding. The new content is **combinatorial/distributional**, in three parts:
(1) the `ɾ|r` rhotic *contrast within one language* — parent languages use one rhotic as their
unmarked rhotic (hi/yo ɾ 10,460 combined with r ≤686; it/cs r 15,995 with ɾ ≤584), so the
backbone has both gestures but no measured evidence it keeps them apart as a twin pair;
(2) the lenition series `β/ð/ɣ` as the regular intervocalic realisation of /b d ɡ/ (35,660 tokens;
parent measured β 0, ɣ 2 in hi — en ð 2,705 is a phoneme, not lenition); (3) `ʎ` (3,415) with
`ʝ` (1,824) both present (variable yeísmo in the labels) and Castilian `θ` (10,328) as a system
vs en's 381 tokens. ZS1 inventory agrees: on the ZS1 es panel only `β` is an unseen segment type.
Prediction (HYPOTHESIS, Playbook §0): Spanish is mostly **ACCESS** — table/encoder may already
reach most of it (see zero-shot PER §3) — and the discriminating measurements are the
`ɾ|r` and `/b d ɡ/`→lenited twin cells, not global PER.

**German — what is actually new.** Three genuinely new things vs W2 (fr-acquired does not cover
the first): (1) **`ç` 14,125 tokens vs 0 in the entire parent pool**, in complementary
distribution with `x` 4,927 (ich/ach allophony is labelled as distinct segments) — a new segment
with a positional twin (`ç|x`), the cleanest acquisition-shaped contrast in either pool;
(2) **vowel length as a full system** (65,125 `ː` tokens incl. long front-rounded yː 2,738 /
øː 1,174 — length × rounding combinations exist in no parent language; cs/hi have length without
rounding, fr-acquired has rounding without length) — but quantity has **no validated instrument**
(DONOR_ATLAS §4: quantity = NO INSTRUMENT), so length claims stay INCONCLUSIVE until a duration
measurer is calibrated; (3) **final devoicing, categorical in the labels**: word-final obstruents
in de IPA are t 26,377 / k 1,874 / p 904 / s 13,596 / f 2,227 / ʃ 327 / x 2,715 / ç 6,955 against
voiced b 0 / d 2 / ɡ 0 / z 2 / ʒ 0 / v 5 (156,560 words, measured) — a positional neutralisation
pattern the parent pool does not contain as a system, testable at label level and, once a
`ç|x`/voicing probe is calibrated, acoustically. Also new vs W2 but already demonstrated via fr:
front-rounded vowels (de y+ø+œ = 9,557 tokens). Note the German rhotic is labelled `ɾ/r`
(33,305/10,158), not `ʁ` — the phoneme-line convention, not an error to "fix" silently.

**Kabyle / Tamil marginal gain (for the record, not recommendations).** kab: ħ 2,819 / ʕ 2,551 /
q 2,928 segments (q+qː) / emphatics sˤ 258 segs (346 chars incl. sˤː), zˤ 787 segs, ðˤ 3,219 segs, tˤ 730 segs, geminates
kː 1,146 lː 1,399 nː 1,183 sː 1,158 (segment counts; char counts ħ 2,857 ʕ 2,575 q 2,932 —
segmenter attaches ː) — all absent from parent (0 chars), already acquired diagnostically on W2.
ta (ta3): ʈ 3,134 ɖ 4,771 ɳ 2,055 ɭ 4,032 ɻ 1,099 ʂ 248 (parent hi carries ʈ 1,051 ɖ 398 ɳ 354
ʂ 232; ɭ/ɻ = 0 in parent), vowel length aː 8,268…, geminates labelled as doubled consonants
(kk 2,732; tt 2,595; pp 1,884 — not `Cː` segments), stress ˈ 23,950. The ta marginal gain is
real but, per §24, gated on receipts/parent, not on data absence.

---

## 3. Zero-shot baselines and recogniser floors (measured on ZS1 artefacts)

From `~/upb-runtime/exp/nc1/ZS1H-EMA/gen_zs1r/recognition.json` (W2=G1 hybrid EMA generation on
the ZS1 panel, `upb_true_cfg2`, 2 seeds; measured by CPU read of that file):

| lang | W2 zero-shot PER | W2 caps | real-speech floor PER (same panel) | floor valid? |
|---|---:|---:|---:|---|
| es | **0.132** (32 gens) | 0.0% | 0.146 (16 utts) | yes |
| de | **0.222** (48 gens) | 8.3% | 0.155 (24 utts) | yes |
| fr | 0.354 (48 gens) | 0.0% | 0.129 (24 utts) | yes |

Flat parent (ZS1F-EMA, same file pattern): de 0.189 caps 6.2%, es 0.128, fr 0.355.
`max_real_per` gate in that readout is 0.4; `valid_languages` true for de/es/fr/cs/en/it/sw/xh/lg/zu/sn/nl/pl/pt/et, false for am/ha/hi/ko/ru/rw/tr/yo.

Readings: (i) **Spanish global PER is already at/below the real floor zero-shot** on a small
(16-sentence) panel — a global-PER acquisition gate for es would be vacuous; es must be judged
on contrast cells + a larger reader-disjoint panel + an FS0-style replay-only control (the FR
design's S0/FS0 arm). Generated PER below the real floor is not itself success (recogniser
preference for canonical synthetic speech, SUPERVISED_TRACK §22/Neon T1) — duration/contrast
guards stay mandatory. (ii) **German has measurable headroom** (+0.067 over floor, caps 8.3%):
a within-0.05-of-floor acquisition rule (§4 rule 1) is decidable there. (iii) These floors are
**ZS1-panel floors, not build_dose-panel floors**: the FR floor on its 100-item dose panel is
0.178 (R0 readout, DOCUMENTED) vs 0.129 on ZS1 — every new panel needs its own real-speech floor
measured (CPU scoring of the real reference audio; no generation needed) before any gate fires.
Kabyle: W2 parent q 0.121 (33-token cell) and K0L/K0Lb 0.576@2k → 0.73–0.85@4k (DOCUMENTED,
STATE/Gate-0). Tamil: no W2 baseline exists; Mixed23-baseline probe rates are in Playbook §2.

---

## 4. (c) Recommended first two acquisitions

Parent for both: W2-HYBRID EMA `0eedf70c…`, `--parent-weights ema`, joint scope, twin-weight 0.
Recipe: **B3-like** (`--donor-share 0.25`, batch 8, flow-batch-multiplier 4, backbone LR 1e-5 /
encoder 2e-4 constant, warmup 100, EMA 0.999 — the B3DONOR25-11 config measured on dgx), run to
500 steps only with `--save-every 100,250,500` (the 100/250/500 titration the task asks for;
§22 showed FR already acquired at 100–500 and degrading by 4k, so longer runs buy only risk).
Replay: `r9pool7s/train.jsonl` (`44005561…`), `--max-replay-rows 3000` unstratified (CTRL/B3
precedent; B1 falsified replay *composition* as the stabiliser — do not vary it here).
Seeds 11 and 23, one per worker after B1 clearance below. Controls: **FS0-analog replay-only arm**
(donor language row present, zero donor speech — 500 steps, both seeds) per language; this is
mandatory, more so for es. Evaluation on **EMA** weights (fork/export weights, §14.1), RAW logged.

### 4.1 Near: Spanish (es) — expected ACCESS-like, cheap, contrast-judged

Rationale: segment inventory 39 distinct (36 with ≥50 tokens — the smallest of the pools);
ZS1 zero-shot already at floor; same MLS build path as fr; recogniser floor valid. The open
question is narrow: does W2 *separate* `ɾ|r` and lenited vs plosive twins, or does the encoder
table alone (access) suffice?

Prerequisites (in order):
1. **Deduped es source.** v3a `mls_esv` has 273 duplicated paths (4,484 rows / 4,211 unique);
   `build_dose.py` refuses duplicate ids (line 77). Build a deduplicated copy by path on CPU
   (verify sampled duplicate rows are fully identical — measured on one example: same duration
   and transcript prefix), record its SHA as a new source file; do not edit v3a.
2. **Symmetric deployment (blocker B1).** v3a exists only on dgx2; dgx has the mls_esv audio +
   orthographic `train.jsonl` (4,211 rows) but no v3a file. Copy v3a (169 MB) to dgx, verify
   SHA-256 `65cfaf4b…` on dgx, record the environment fingerprint — before assigning any dgx task
   that reads it (AGENTS rule 11). Until then es builds/generations that need the source run on dgx2.
3. **Build dose set (CPU):**
   `build_dose.py <deduped-es-source> mls_esv es <OUT> --hours 1,2 --seed 20261212 --source-name "Multilingual LibriSpeech Spanish" --licence "CC BY 4.0"`
   (R1+R2 only; 50 training readers available — R3 impossible, §1.1). Read REPORT.json:
   eval panel must be 100 rows / 16 readers, leakage_check all zero, audio_missing 0.
   Donor for training: **R1** (1 h) first — FR needed 1 h at 500 steps; R2 is the dose control.
4. **Real-speech floor (CPU):** score the 100 real eval recordings with the pinned recogniser
   (the FR 0.178 procedure) → floor_es100. If >0.30 the panel is UNCALIBRATED (fail closed).
5. **Zero-shot baseline (GPU, inference only):** W2 EMA generation on eval100, cfg 2, seeds 11+29,
   + scoring. This replaces the ZS1 16-sentence estimate with the gated panel number.
6. **Arms:** ES-B3-11 / ES-B3-23 (donor R1, share 0.25, 500 steps, saves 100/250/500) +
   FS0-analog replay-only 500 steps both seeds. Gen+score EMA @100/250/500 on eval100;
   retention `panel_test8` EMA @500 (and @250 if @500 retention fails).
7. **Contrast cells (calibrate first, CPU, on real speech):** `ɾ|r` (intervocalic stratum) and
   lenition (`β|b`, `ð|d`, `ɣ|ɡ` after vowel) via the L12 probe recipe / `stit.identity.calibrate`,
   speaker-disjoint, codec round-trip tier reported (§27 D1: QUOTABLE/CODEC_CALIBRATED/excluded).
   No cell → that contrast is INCONCLUSIVE, never a pass.
8. **Gates (pre-register before any gen):** global PER non-inferiority vs W2 (paired ΔPER point
   ≤ +0.01, CI excludes +0.05) **and** vs FS0-analog (donor speech must beat replay-only);
   contrast recall ≥0.70 or ≥+0.40 over W2 with twin FA ≤0.05 (CI ≤0.10), coverage ≥0.95;
   retention §22.4 bounds on cs/en/it/sw; caps: es panel Δ≤+1/100 vs W2, PV calibrated Δ≤+2;
   duration ratio vs W2 in [0.85,1.15]. If W2/FS0 already passes the contrast cells, the finding
   is ACCESS (cheaper: no backbone training needed) — report it as such, do not train to manufacture
   an acquisition.

### 4.2 Far: German (de) — new segment + new combinations, PER-gated

Rationale: `ç` is the only wholly-new segment in either pool (0 in parent, 14,125 in de);
length×rounding combos and categorical final devoicing are new patterns; zero-shot headroom is
real (+0.067, caps 8.3%); same build path, 78 eligible readers, no duplicates, audio present.

Prerequisites (in order):
1. B1 symmetric deployment of v3a to dgx (same copy) — de build can run on dgx2 today, dgx after.
2. **Build dose set (CPU):**
   `build_dose.py ~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl mls_dev de <OUT> --hours 1,2 --seed 20261212 --source-name "Multilingual LibriSpeech German" --licence "CC BY 4.0"`
   Donor **R1** first (R2 dose control; R3 impossible with 62 training readers).
3. **Floor + zero-shot** exactly as es steps 4–5 (floor_de100 from real audio; W2 EMA gen cfg2).
4. **Arms:** DE-B3-11 / DE-B3-23 (donor R1, share 0.25, saves 100/250/500) + FS0-analog control.
5. **Contrast cells:** `ç|x` palatal-vs-velar fricative probe (L12 recipe, calibrate on de real
   speech, speaker-disjoint) is the primary cell; front-rounded `y|i`/`ø|e` as secondary
   (fr-acquired cells exist as method precedent). **Vowel length: no instrument** — report
   label-level length presence only (65,125 tokens) and mark any length claim INCONCLUSIVE
   until a duration measurer passes calibration (DONOR_ATLAS §6 priority 3). Final devoicing:
   label-categorical (§2); acoustic cell needs a voicing probe — build only if `ç|x` passes.
6. **Gates:** acquisition = PER within 0.05 of floor_de100 (§4 rule 1) **and** paired improvement
   vs W2 (CI excludes 0) **and** vs FS0-analog; `ç` recall ≥0.70 (or ≥+0.40 over W2) with
   `x` twin FA ≤0.05, coverage ≥0.95; retention/EOS/duration as §22.4 (§4.1 step 8). Sequential
   rule: if R1@500 already passes, do not run R2-as-donor-training — next question is a second
   language or a 20-min dose.

### 4.3 GPU-hour estimate — correction of the "~0.5 h / 500 steps" assumption

Measured realised loop elapsed (`train/results.json`, `elapsed_s`):

| arm | steps | elapsed | per 500 steps |
|---|---:|---:|---:|
| B3DONOR25-11 (fr, share .25) | 4,000 | 3,300.7 s | **0.115 h** |
| B1CTRL-11 (fr, share .5) | 4,000 | 3,596.0 s | 0.125 h |
| B3DONOR25-S23 (fr) | 500 | 418.5 s | 0.116 h |
| FX3 (fr, older) | 4,000 | 4,141.4 s | 0.144 h |
| K0L (kab, ~3.4 s rows) | 2,000 | 1,185.3 s | 0.082 h |

Generation loop: FR 100-row panel gen elapsed 174.3 s = **0.048 h** (`B1CTRL11-500-EMA/gen_fr500e/results.json`).
So a 500-step MLS-row training run is ≈**0.12 GPU-h loop**, not 0.5 h; ~0.5 h is roughly a whole
seed cycle (train500 + baseline/candidate/retention gens). **Charged** estimates in precedent entries
are flat and much larger (`stage_estimate_h` 1.3 train / 0.3 panel-gen in the guard files, §22.3;
even the 500-step B3-S23 entry declared 1.3). Budget both ways (coordinator declares per entry):

| per language (2 seeds + FS0 control + W2 baseline) | realised loop | charged precedent |
|---|---:|---:|
| trains: 2×(500-step donor) + 2×(500-step FS0) | 4×0.12 = 0.48 h | 4×1.3 = 5.2 h |
| gens: W2 base 1 + donor @100/250/500 ×2 seeds (6) + FS0 @500 ×2 + PV @500 ×2 | 12×~0.05 = 0.6 h | 10×0.3 + 2×0.15 ≈ 3.3 h |
| **total per language** | **≈1.1 GPU-h** | **≈8.5 GPU-h** |

Both languages: ≈2.2 GPU-h realised / ≈17 GPU-h charged precedent, plus CPU floors/builds (0 GPU-h).
Re-read the budget guard before queueing (ceiling 380 cumulative; last guard reads ≈132 used).

---

## 5. (d) What is NOT verified / gaps and blockers

- **B1 (deployment, blocks dgx):** `v3a_train_ipa.jsonl` exists only on dgx2 (dgx: no file found
  under `~/frankenstein-lab`). dgx2 conversely lacks the `mls_esv/mls_frv` orthographic
  `train.jsonl` side files (audio present). Deploy v3a to dgx with SHA verification before any
  dgx es/de build. (Also asymmetric: `run/ta3/` and ZS1 artefacts are dgx2-/dgx-only respectively;
  `panels/acq_xz/kab_sx2|kab_zx2` dgx-only.)
- **B2 (es source):** 273 duplicated es rows in v3a; deduped source must be built+hashed (step 4.1.1).
  Unique-audio hours for es not computed (18.694 h includes the duplicates).
- **B3 (receipts):** no es/de MLS receipt exists yet (build step will create it; FR pattern found).
  Kabyle and Tamil upstream receipts are still missing (STATE) — kab/ta pools are diagnostics-grade,
  not authoritative for a promoted generation. MLS licence text itself was not re-fetched here
  (FR receipt notes the same limit); corpus licence is DOCUMENTED (CC BY 4.0) in the 2026-12-15
  dataset review, not re-verified this session.
- **B4 (IPA frontend):** per-row frontend identity/version is absent from v3a; es/de label route is
  "phoneme-line IPA, same as fr donor" by precedent, **not** MIT-verified. No es/de MIT table
  status was found or checked. Any future MIT relabel is a separate intervention (G1 lineage rules).
- **B5 (panels/floors):** no es/de build_dose eval panel exists yet; ZS1 floors (de 0.155 / es 0.146)
  are 24-/16-utterance panel values and must be re-measured on the new 100-row panels. sw/xh parent
  segment profiles were not run (aggregate pool char counts used where quoted); en-based claims
  (`θ` 381) are en-only.
- **B6 (instruments):** quantity/length has no validated measurer (de length claims capped at
  INCONCLUSIVE); `ç|x`, `ɾ|r`, lenition cells are uncalibrated for es/de (calibration is a
  prerequisite step, CPU, with codec tiers); speaker-similarity/leakage instrument verdicts remain
  descriptive (§27 D2 limits). Recogniser PER below real floor (es ZS1) is a known recogniser-
  preference artefact risk — duration+contrast guards are mandatory.
- **B7 (build reproducibility):** historical FR R3 (72 readers) exceeds what the current
  `build_dose.py` eligibility rule yields from measured fr reader counts (80 eligible → 64 training
  readers < 72 needed for R3). The FR receipts stand as built 2026-12-12 (schema 1); a schema-2
  rebuild of fr R3 was not attempted here. es/de plans above use only R1/R2 for this reason.
- Not checked: audio quality/clipping/silence QC of the es/de MLS audio (STIT instruments exist;
  a `stit_preflight`/scan pass belongs in the build step); es/de reader overlap between v3a rows
  and mls23/test or ZS1 panel rows (build_dose excludes eval readers/texts from its own build, but
  overlap with the legacy ZS1/mls23 test rows was not audited — the new eval panel must be checked
  against any panel used for a baseline claim); W2 generation behaviour on es/de at cfg≠2;
  checkpoint-level behaviour of any of this (no generation was run in this inventory).

---

## 6. Commands used (reproduction)

Local reads: `docs/ACQUISITION_PLAYBOOK.md`, `docs/DONOR_ATLAS.md`, `docs/SUPERVISED_TRACK.md`
§§22–30, `FINDINGS.md`, `STATE.md`, `docs/dgx.md`, `docs/PINS.md`, `docs/STANDALONE.md`,
`experiments/s1/build_dose.py`, `reviews/20261215_research/{PUBLIC_DATASET_CANDIDATES,DATASET_CUMULATIVE_SCENARIOS}_20261215.md`,
`reviews/20261214_generation/{RESULTS,EXPLORATION_ZS1_FREE_PER}.md`.

Worker read-only probes (representative; paths abbreviated as in §1):
```
ssh dgx2 'git -C ~/upb-runtime/stit/current rev-parse HEAD'                      # 8b9631f3… both workers
ssh dgx2 'sha256sum ~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl'          # 65cfaf4b…
ssh dgx  '~/fable-upb-staging/cpu.sh - v3a ~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl mls_esv' < profile_manifest.py   # dgx: FileNotFoundError (B1)
ssh dgx2 '~/fable-upb-staging/cpu.sh - v3a ~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl mls_esv' < profile_manifest.py
ssh dgx2 '~/fable-upb-staging/cpu.sh - v3a ~/frankenstein-lab/phon/v3_060/v3a_train_ipa.jsonl mls_dev' < profile_manifest.py
ssh dgx  '~/fable-upb-staging/cpu.sh - upb ~/fable-upb-staging/run/kab1b/kab_train.jsonl kab' < profile_manifest.py
ssh dgx2 '~/fable-upb-staging/cpu.sh - upb ~/fable-upb-staging/run/ta3/train.jsonl ta' < profile_manifest.py
ssh dgx  'PYTHONPATH=$HOME/upb-runtime/stit/current/src ~/fable-upb-staging/cpu.sh - v3a … mls_dev' < seg_profile.py
ssh dgx2 'PYTHONPATH=$HOME/upb-runtime/stit/current/src ~/fable-upb-staging/cpu.sh - v3a … mls_esv' < seg_profile.py
ssh dgx2 'PYTHONPATH=$HOME/upb-runtime/stit/current/src ~/fable-upb-staging/cpu.sh - v3a … mls_dev' < pos_profile.py
ssh dgx2 'PYTHONPATH=$HOME/upb-runtime/stit/current/src ~/fable-upb-staging/cpu.sh - v3a … mls_esv' < pos_profile.py
ssh dgx  '~/fable-upb-staging/cpu.sh -c "…read ZS1H-EMA/gen_zs1r/recognition.json floors…"'
ssh dgx  'grep -o "\"elapsed_s\": [0-9.]*" ~/upb-runtime/exp/nc1/B3DONOR25-11/train/results.json'  # + CTRL/FX3/K0L, gen results
wc -l / sha256sum on all manifests/panels tabled in §1; ls/find for *_dose, panels, receipts, zs1 inventory.
```
Scripts: `profile_manifest.py` (rows/hours/speakers/char targets), `seg_profile.py` (STIT segment
counts), `pos_profile.py` (duplicates, word-final obstruents, doubled consonants) — this directory.
Note: two early one-off counts were run with bare `python3` on dgx2 (path-prefix histogram);
all numbers relied on below were re-measured through `cpu.sh` as tabled.

---

## Ranked recommendation

1. **Spanish first (near).** Build deduped source → `build_dose --hours 1,2` (R1 donor) → floor →
   W2 baseline → B3-like 500-step arms (seeds 11/23, saves 100/250/500) + FS0 control, judged on
   `ɾ|r` + lenition contrast cells and non-inferiority, **not** global PER (already at floor
   zero-shot on ZS1). Cheapest possible outcome is an ACCESS finding; either way it is decided
   for ≈1.1 GPU-h realised (≈4–5 charged) and produces the es eval panel + receipt the programme
   lacks. Prerequisite: es dedup (B2) + dgx2-only build until B1 clears.
2. **German second (far/new contrasts).** Same pipeline, R1 donor, PER-gated (within 0.05 of the
   new panel floor) with `ç|x` as the primary contrast cell; length and final-devoicing acoustics
   stay INCONCLUSIVE until their measurers exist. `ç` (14,125 vs 0 in parent) is the single
   cleanest new-segment acquisition available on either worker today.
3. **Kabyle/Tamil: do not re-acquire.** Kab is acquired diagnostically on W2 (remaining work:
   upstream receipt + consolidation gates, §24 B2 lineage); Tamil needs a full-backbone donor
   receipt and a W2 baseline before it can be an acquisition at all. Next tier after de: **pt**
   (nasal vowels, floor valid) once a unique-path donor build exists — not before.
