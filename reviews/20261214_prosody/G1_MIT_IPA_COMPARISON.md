# G1 historical IPA versus MIT frontend — CPU comparison

Date: 2026-12-14. Classification: **CPU_ONLY_PROVISIONAL**. This is a separate
derivation; G1-original and G1-recovered were not edited. No training, GPU
inference, checkpoint mutation or upload was performed.

## Inputs and genealogy

- Immutable pool: data/r9pool7s/train.jsonl, SHA-256
  44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09.
- Exact source join: pilot_xhsn/data_N/train_ipa.jsonl, SHA-256
  cf7192b17b8df2b5a76222a70c2759fa9a1d4c23217c406ed528f958de50abf2.
- Join result: 11,412/11,412 rows, 357,141 repeated source records, zero
  conflicting duplicates and zero source misses.
- Historical arm receipt: frontend 2 / 6e074bb (phon-v2), eSpeak 1.51,
  Yoruba rules, Swahili/Xhosa eSpeak routes. This is an arm-level receipt,
  not per-row executable evidence. Yoruba therefore is not a clean
  eSpeak-versus-MIT comparison, and the historical routes for cs, en, hi and
  it are not inferred from this arm receipt.
- MIT tool revision: c3c7bd7+review-fixes as recorded by the worker; this is a
  dirty descriptive label, not a clean immutable commit identifier.
- Available G1 table hashes: g2p/sw.csv
  1db853aa47dcc376621e5300f5525d57946cd6d66193a3ccd9365bf681609307,
  g2p/xh.csv
  ad106235474eda8d535f2d7fd3cad4c244a9f4f9ea3e2bfb1fd1f3b9e67bd579,
  g2p/yo.csv
  a8e70c378468391225cc4940399b527bfe68f195f9ed24c634331b872ff6f6e7.
- MIT implementation hashes: ipa_words.py
  2b81f473e9f9ad13ff14ac969baa3f3e3ab69e6459a37e5a8d0cf91a2b0108f8,
  rule_g2p.py
  3158d3df250e85bffca50a6e5b630cb207f09bf7b564d04b969c2a6533d86301.

The local provenance labels the African tables as candidate MIT material, but
their upstream lineage and attribution still require verification. Software,
tables, generated IPA labels, source dataset/audio, foundation, codec and
weights remain separate licence components. A GPL phonemizer is not assumed to
propagate automatically; distribution requires component-level legal review and
any table attribution must be preserved.

## Audit method

The corrected tool:

1. reproduces the pinned longest-match rule engine, both string and compiled
   rewrite forms, final NFC normalization, and checks its trace against the
   actual backend output;
2. records orthography normalization and IPA-clean mutations instead of
   silently hiding them;
3. uses the deployed worker schema_v3 NFD parser with compatibility for its
   pre-boundary-mode API;
4. compares schema lanes: core (including ties/double articulation), a
   segment-grid diagnostic, bearer-grid diagnostic, articulatory modifiers
   conditional on the segment grid, syllabic marks, and sparse active quantity,
   stress and tone events anchored to word-local bearer ordinals and
   base-relative non-bearer offsets across all segment positions; tokenization
   shifts are not claimed to be invariant when bearer grids differ;
5. compares the MIT keep_stress=true route with both MIT drop-stress and
   historical drop-stress controls; the latter isolates Swahili stress omission
   from other G2P changes;
6. verifies source/full-IPA/target content and word counts across the prompt
   boundary, including nonempty single-word outputs;
7. retains unknown output and marks it unsafe; no eSpeak, phonemizer, AfricaG2P
   or implicit fallback is used.

## Route coverage

| route/status | rows |
|---|---:|
| CANDIDATE_RULE_EXECUTION_CLEAN (execution-clean candidate table) | 3,464 |
| TRANSFORM_NON_IDENTITY (declared cleanup only) | 9 |
| UNSAFE_TRANSFORM | 612 |
| WORD_ALIGNMENT_MISMATCH | 2 |
| NO_MIT_TABLE (cs, en, hi, it) | 7,325 |
| **total** | **11,412** |

Fallback occurrences over routed rows: 243 unmapped passthrough characters, 77
combining marks dropped by the rule engine, 54 diacritic-base fallbacks, 115
punctuation passthroughs and 26 apostrophe-stripping events. The selected-route
cleanup audit also records 21 unknown output characters, 69 explicit
punctuation-token removals, 362 lossy input-hyphen removals and 11 affricate
tie normalizations. The audited orthography stage additionally found 5,678
allowed edge-punctuation cleanups, 56 unexpected edge events, 72 word-count
changes and 4 non-ASCII-whitespace events. The unexpected and non-ASCII cases
are fail-closed. Allowed edge cleanup is restricted to the documented
punctuation allowlist and records removed codepoints; apostrophes, hyphens and
symbols are not silently accepted. The drop-stress control audit
records the same 11 tie, 69 punctuation-token and 21 schema-unknown events;
route classification considers both selected and control paths without
duplicating rows, and unsafe events remain fail-closed. Trace implementation
mismatches: zero. Occurrence counts are not row counts; the route table is the
row-level classification.

The source manifest carries historical IPA in `transcript`, not in an `ipa`
field. The corrected comparison verifies that field against `ipa_full` for
11,412/11,412 rows, with zero missing or mismatching source IPA. It also stores
hashes of raw `transcript_orig` and the normalized word list; punctuation/token
cleanup is explicit rather than silently treated as a clean input.

## Per-language target comparison

Comparable includes aligned candidate-table rows; candidate-clean is the strict
CANDIDATE_RULE_EXECUTION_CLEAN stratum. Metrics that can be affected by unsafe
transforms are reported for both, but scientific interpretation must use the
candidate-clean stratum.

| language | rows | comparable | candidate-clean | unsafe | cleanup-only | alignment fail | segment grid all/candidate | bearer grid all/candidate | core all/candidate | modifier on-grid all/candidate | syllabic all/candidate | quantity active all/candidate | stress active all/candidate | tone active all/candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs | 1,991 | 0 (NO_MIT_TABLE) | 0 | — | — | — | — | — | — | — | — | — | — | — |
| en | 1,816 | 0 (NO_MIT_TABLE) | 0 | — | — | — | — | — | — | — | — | — | — | — |
| hi | 1,518 | 0 (NO_MIT_TABLE) | 0 | — | — | — | — | — | — | — | — | — | — | — |
| it | 2,000 | 0 (NO_MIT_TABLE) | 0 | — | — | — | — | — | — | — | — | — | — | — |
| sw | 2,000 | 2,000 | 1,959 | 32 | 9 | 0 | 1,975 / 1,940 | 1,656 / 1,626 | 1,936 / 1,902 | 1,975 / 1,940 | 1,705 / 1,669 | 2,000 / 1,959 | 0 / 0 | 2,000 / 1,959 |
| xh | 348 | 348 | 229 | 119 | 0 | 0 | 335 / 221 | 348 / 229 | 41 / 26 | 335 / 221 | 348 / 229 | 348 / 229 | 348 / 229 | 348 / 229 |
| yo | 1,739 | 1,737 | 1,276 | 461 | 0 | 2 | 454 / 365 | 1,737 / 1,276 | 149 / 120 | 454 / 365 | 1,737 / 1,276 | 1,737 / 1,276 | 1,737 / 1,276 | 1,737 / 1,276 |

Stress totals are Swahili historical/candidate 15,389 / 0 (candidate-clean
stratum 14,810 / 0); Xhosa and Yoruba are 0 / 0. The historical-drop-stress
versus candidate-keep-stress control agrees on sparse stress events for all
candidate-clean rows: Swahili 1,959, Xhosa 229, Yoruba 1,276. Quantity has
zero events in these three candidate languages. Syllabic-event totals for the
target slice are shown here as historical all/candidate-clean and candidate
all/candidate-clean: Swahili 249/246 and 462/453, Xhosa 0/0 and 0/0, Yoruba
0/0 and 0/0. Empty active signatures are not presented as evidence of
agreement. Strict bearer-grid counts are shown in the table rather than
mislabelled as quantity differences.

Canonical target-slice equality for that control on the candidate-clean stratum
is 1,622, 26 and 120 respectively, because it still contains non-stress G2P
differences. The metric is target-only; it is not full-utterance equality.

Tone bearer totals in the candidate-clean stratum are Swahili 0 / 0, Xhosa
0 / 0, and Yoruba 21,278 / 21,278. With the current bearer-anchored active
signatures, tone identity is 1,959/1,959 for Swahili, 229/229 for Xhosa and
1,276/1,276 for Yoruba; the bearer-grid and segment-grid columns remain
separate diagnostics.
Syllabic identity is reported separately. These are label signatures, not
acoustic or prosody evidence. The two Yoruba alignment failures have 31
source/MIT words but 30 historical full-IPA words and remain non-authoritative.

## Deterministic worker artifacts

The final corrected tool was run through fable-upb-staging/cpu.sh in two fresh
processes/directories on dgx2:

- g1_mit_sidecar.jsonl: SHA-256
  b9d252b1f7c25efaa15fbc34e950a281bd93cd8d342e2e61ae2d722a50bd2a8f;
- REPORT.json: SHA-256
  08def5aeb035b4f41088677a78836e33eebd46527a2d38c0036c00834e85480b;
- SHA256SUMS: SHA-256
  e03659978368ec7c1c4edfefa84721fe6064e5ff6d4e407c32f52b4fae76031e;
- comparison tool: SHA-256
  95633515f0bff8f8ca81d4106fd3394ea63f8f8d275b2bbf437144374fa65f93.

The worker receipt also pins the auxiliary code used by the route: Swahili
rewrites `g2p/sw.rewrites.json`
`4fac5a66fc1ead1d35bec4f6cc74a54f8fb1078a9adc9405d0201c249b1e228a`, Yoruba
pre-rules `g2p/yo.pre.json`
`b80a9b416ee685e54bfcbaea9af94e782d0a5908252d4ccedd08a905496a6d30`,
`upb_phonetics.py`
`de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f`, worker
`upbn/schema_v3.py`
`b671de1bbfb57d68346d8980d1dddad079916b2e2bb7e9efaea68e5f8b98d24e` and
`upbn/phonetics_v2.py`
`de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f`.

The two sidecars, reports and checksum files are byte-identical. Both STIT
receipt pairs (v45a/v46a) pass `receipt.check` (MATCH, 24 files checked) and
`same_build`; the two independent derivations also pass cross-directory
`same_build`. The receipt files are byte-identical and have SHA-256
`aa3cf881338af45ec90548620889a560309b06b60fee8689c4c6cdc403a9a852`.
They explicitly record source-transcript IPA equality and the raw/normalized
orthography audit. The final cross-build comparison is `same_build == []`.

The sidecar stores no audio and no raw transcript. It records the comparison
script hash, normalized orthography hash, source path, historical IPA hashes,
effective route, route status, fallback/cleanup audit and separate MIT strings.
It is a diagnostic derivation, not a replacement for G1-original and not yet a
training-ready authoritative pool.

## Scientific status and minimum experiment

**MEASURED (CPU, provisional):** G1 is exactly joined to historical data_N,
not to the candidate MIT relabel; source transcript IPA matches for all 11,412
rows; only sw, xh and yo have recovered candidate tables; route failures,
orthography changes and unsafe rows are explicit and deterministic.

**INCONCLUSIVE:** whether MIT labels improve phonetic acquisition, stress/tone
realization, duration, pauses or any acoustic property. This audit has no
acoustic adjudication and no matched training.

Neon's minimum proposal remains:

1. resolve or explicitly exclude the 612 unsafe rows and two alignment failures,
   and decide whether cs/en/hi/it remain frozen historical controls or receive
   independently reviewed MIT tables;
2. run zero-GPU acoustic adjudication on real G1 audio for stratified Xhosa,
   Yoruba and Swahili differences;
3. after those gates and a new owner GO, compare matched historical H0,
   historical-no-stress H0-control and reviewed zero-unsafe MIT M1 with the same
   foundation, audio, split, seed, trainer and steps;
4. report segmental, stress/tone and prosody separately.

Neon High's reconciliation remains **HOLD / CPU_ONLY_PROVISIONAL** and training
is **NO-GO**: the corrected implementation now has bearer-anchored lane
metrics, fail-closed source-IPA and spelling-normalization checks, and full
prompt+target unknown gating, but route coverage is still incomplete
(7,325/11,412 have no candidate table), 614 rows are unsafe or misaligned
(612 unsafe plus 2 word-alignment failures), table lineage is unverified, and
no acoustic adjudication shows that the candidate labels are more faithful
than `data_N`. This report records the final worker rebuild. Neon `final3`
reviewed the preceding corrected implementation; its findings are reconciled
against this final rebuild in `NEON_MIT_IPA_RECONCILIATION.md`. A fresh exact
revision Neon rerun was attempted but produced no answer because headless
command permission was denied. No training is authorized by this report.
