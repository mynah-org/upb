# v2 phonetic frontend compatibility matrix

Status as of 2026-12-05. This is an evidence reconciliation, not a new validation
campaign. The README maturity labels are not used as the source of truth.

## Status vocabulary

- **NOT TESTED**: no relevant measured cell was found.
- **TESTED/PASS**: the prespecified measured gate passed for the stated revision.
- **TESTED/FAIL**: the prespecified measured gate failed. This is not silently
  downgraded because an exploratory explanation is plausible.
- **TESTED/INCONCLUSIVE**: data exist, but the prespecified evidence does not
  establish pass or fail.
- **NOT YET RELEASE-VALIDATED**: release checks remain open even when a measured
  compatibility cell passed. In particular, this covers independent acoustic
  contrast calibration, provenance review and the final release package.

These are separate axes. A language can be TESTED/PASS for matched CER
non-inferiority and still be NOT YET RELEASE-VALIDATED overall.

## Evidence anchor

The primary overnight experiment is the matched 2,000-step label-source
adaptation. Both arms resumed the same Mixed23 N checkpoint and differed only in
the labels for `zu xh sn yo ha lg rw sw am`.

| field | exact value |
|---|---|
| code snapshot | `code-g2p-3cab5b8`, commit `3cab5b8` |
| manifest | `manifests/mixed23_data_N_v2_3cab5b8/` |
| manifest report SHA256 | `987c02f7b71cd090d9e0b7c3763dce2ed7d6c513f5e880fae6936ed0a721ebc6` |
| parent checkpoint | Mixed23 N step `14250`, SHA256 `55a375b3eaf05d510fd332f7febbd777f108f9bfccf3605bd6978703e34689f6` |
| optimizer sidecar | SHA256 `acd69887a7c0f926cf7bf15d5cf4444c6a20bb65450d6c1769cef054192cb0db` |
| endpoint | step `16250`, 2,000 steps, batch 32, seed 42, EOS_PAD1 |
| tokenizer | `ipa_sp4000_v3.json`, SHA256 `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f` |
| primary readout | `eval/READOUT.json`, SHA256 `ff656c12e503eb9fe0f99034a8f278d4d3e4e1c3433ed1ec6444c03ef9d2b5fe` |
| preregistered overall result | `FAIL`, because the `yo` duration gate was `0.8649 < 0.90` |

The OLD arm used the historical `data_N` labels. The NEW arm used the v2
frontend from `3cab5b8`, with the table hashes recorded in the manifest report.
The evaluated relevant hashes were:

```text
am.csv            d458ab928add336b0964eed80138616de5f2c8db570565c63b8056ef4eb16a6a
am.rewrites.json  1f16c780dcbfd9742028bd742aab413f143b59536106717cf8120a9390b0a559
ha.csv            b2bb7bc30b9ce23dc26634b28c7a5781ec53acc67075d1aa47369ddeb86704af
lg.csv            b6d2d13661000c4757ed13d8a0819f4255ac9a28402b92db1d4a75ef2063386d
rw.csv            fc2100a63193b40c00e5412bbbdff154741f64f878d65754daf129b41504d2ba
sn.csv            429e30bff1cdfd918ba0645073d2a34af50c7e0967aa4323174829852571210c
sw.csv            1db853aa47dcc376621e5300f5525d57946cd6d66193a3ccd9365bf681609307
sw.rewrites.json 4fac5a66fc1ead1d35bec4f6cc74a54f8fb1078a9adc9405d0201c249b1e228a
xh.csv            ad106235474eda8d535f2d7fd3cad4c244a9f4f9ea3e2bfb1fd1f3b9e67bd579
yo.csv            54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf
zu.csv            630775d0cc343a249c423f1e0133cb395c46accee02dc88faed31cda1b722d79
```

The manifest reports NEW serving parity 1.0 for all nine languages, no UPB-v2
unknown segments and 195 distinct emitted segments. The relabel replay passed
with a 0.9996 same-count share. Its STIT preflight was WARNING in both arms
because speaker separation was not verified and inherited xh/sn validation rows
were absent; this is recorded, not treated as a clean preflight PASS.

## Per-language compatibility

`CER` is the matched held-out recognition result. The interval is the
10,000-draw sentence-cluster bootstrap for NEW minus OLD. Empty/gross and the
duration gate are from the same primary readout. “Contrast” is intentionally
not inferred from CER: the changed phonetic contrasts had no calibrated
independent acoustic evaluator in this experiment.

| lang | matched adaptation / recognition | duration and gross generation | phonetic contrast | speaker preservation | release status and remaining gap |
|---|---|---|---|---|---|
| `zu` | **TESTED/PASS**: CER `0.0703 -> 0.0679`, delta `-0.0024`, CI `[-.0173,.0123]`, `NON_INFERIOR`, 48 items / 24 sentences | **PASS**: ratio `.9668`; empty `0/0`, gross `1 -> 0` | **TESTED/INCONCLUSIVE**: no calibrated contrast cell | African cosine is descriptive only | **NOT YET RELEASE-VALIDATED**; provenance independence caveat and independent audio contrast calibration remain |
| `xh` | **TESTED/PASS**: `0.0529 -> 0.0536`, delta `+.0007`, CI `[-.0056,.0071]`, `NON_INFERIOR`, 64 / 32 | **PASS**: `.9049`; empty `0/0`, gross `0/0` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; calibrate clicks/phonation cells before acoustic claims |
| `lg` | **TESTED/PASS**: `0.0650 -> 0.0614`, delta `-.0036`, CI `[-.0166,.0085]`, `NON_INFERIOR`, 48 / 24 | **PASS**: `.9465`; empty `0/0`, gross `0/0` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; initial `ng'` routing and implicit-length assumptions remain review items |
| `sn` | **TESTED/INCONCLUSIVE**: `0.0355 -> 0.0444`, delta `+.0089`, CI `[-.0016,.0211]`; target subset delta `+.0157`, CI `[+.0010,.0337]` | **PASS**: `.9873`; empty `0/0`, gross `0/0` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; investigate target-subset adverse direction and calibrate `ng`/phonation cells |
| `rw` | **TESTED/INCONCLUSIVE**: `0.1002 -> 0.1042`, delta `+.0040`, CI `[-.0354,.0427]`, 48 / 24 | **PASS**: `1.0000`; empty `0/0`, gross `2/2` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; broad C+glide profile needs independent acoustic review |
| `yo` | **TESTED/FAIL** overall release gate: CER `0.1855 -> 0.1820`, delta `-.0035`, CI `[-.0358,.0243]` (CER itself inconclusive), but duration ratio `.8649` fails the `.90` gate | **FAIL** on prereg duration gate; empty `3/3`, gross `3/3` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; exploratory decomposition points to trailing silence/EOS (`7.085s -> 3.082s`) rather than established speech shortening, but this is not a pass |
| `ha` | **TESTED/INCONCLUSIVE**: `0.0520 -> 0.0623`, delta `+.0103`, CI `[-.0071,.0279]`; target subset delta `+.0269`, CI `[+.0022,.0565]` | **PASS**: `.9740`; empty `0/0`, gross `0/0` | **TESTED/INCONCLUSIVE** | descriptive only | **NOT YET RELEASE-VALIDATED**; target subset and Hausa glottalised-y cells need review |
| `sw` | **TESTED/INCONCLUSIVE**: `0.2496 -> 0.3115`, delta `+.0619`, CI `[+.0190,+.1079]`; adverse direction, narrowly below the prereg `.02` inferior margin | **PASS** on duration (`1.0000`), but gross `13 -> 15`, empty `2 -> 4` | **TESTED/INCONCLUSIVE**; stress was not present in the measured NEW training labels | descriptive only | **NOT YET RELEASE-VALIDATED**; current opt-in stress postprocessor is a changed rule and was not in this run |
| `am` | **TESTED/INCONCLUSIVE**: `0.1184 -> 0.1527`, delta `+.0343`, CI `[+.0035,+.0831]` | **PASS** on duration (`.9907`); empty `0/0`, gross `1 -> 2` | **TESTED/INCONCLUSIVE**; ejective rows were in the tested table, but current sixth-order rule is new | descriptive only | **NOT YET RELEASE-VALIDATED**; current `am.rewrites`/`am.post` need focused validation |

The African speaker-similarity readout is not a validated preservation result:
the evaluator was calibrated only for MLS `de/es/fr/it`. The African values are
diagnostic and must not be promoted to “speaker preservation passed”.

For completeness, the diagnostic cosine values in
`eval/SPK_SIM_CPU_SUMMARY.json` (SHA256
`9d4cdac3bb04201f2e7decddb8b0fc317e4e0f31014121c7b27e61adc7781620`) were:

| lang | OLD -> NEW diagnostic cosine | interpretation |
|---|---:|---|
| `zu` | `.9402 -> .9404` | descriptive only; no calibrated African preservation cell |
| `yo` | `.9273 -> .9328` | descriptive only; no calibrated African preservation cell |
| `ha` | `.9052 -> .9202` | descriptive only; no calibrated African preservation cell |
| `lg` | `.9528 -> .9444` | descriptive only; no calibrated African preservation cell |
| `rw` | `.8683 -> .8752` | descriptive only; no calibrated African preservation cell |
| `sw` | `.8293 -> .8045` | descriptive only; lower diagnostic value is not a validated regression |
| `am` | `.9423 -> .9396` | descriptive only; no calibrated African preservation cell |
| `xh` | not present in summary | no speaker-similarity measurement recovered |
| `sn` | not present in summary | no speaker-similarity measurement recovered |

These values are retained to prevent loss of the overnight evidence, but they
do not change any language's release status.

## What was measured outside the twin adaptation

### Checkpoint x inference-label factorial

The factorial is a diagnostic on the same primary cells, not a replacement for
the matched adaptation verdict. The recovered readout is
`g2px_factorial/remote_dgx2/READOUT.json` (SHA256
`8dacefaf1af82538c2ae01b9b578bd73b6fe49a01b2bdb5c0bddcdc3085cd052`). Its
parity gate is **TESTED/PASS**: 168/168 clips bitwise-identical and CER-identical
for the parity cells. It shows the new-trained checkpoint is harmed when served
with old labels for the relevant changed languages, while NEW-checkpoint plus
NEW labels is not a general proof of acoustic correctness. This is diagnostic
compatibility evidence, not a release validation.

The Amharic enrichment readout is
`g2px_factorial/remote_dgx2/E5_AMX.json` (SHA256
`01b6feeae8eaa06a16a40878468674d464783f7de2497557eb8e0e24bfd70fad`). It is
**TESTED/INCONCLUSIVE**: selection-free 40-sentence enrichment E5
`+.1003 [-.0202,+.2381]`, and pooled 56-sentence E5
`+.0765 [-.0110,+.1750]`; empty `0` in both cells, gross `4 -> 8`. This does
not establish an Amharic gain or failure.

### Current SW/AM revision boundary

The current local worktree is not byte-identical to the overnight frontend:

```text
current am.csv            d458ab...  (unchanged from measured run)
current am.rewrites.json  da68f1fc18163534bda51c5db5021bd51bf12f7eae374e6e0eada70ddae8ff41
current am.post.json      192372774f5599e270cd4bb7c7520df75070e5973c97dccaed17f47543774bdb
current sw.csv            1db853...  (unchanged from measured run)
current sw.rewrites.json  4fac5a...  (unchanged from measured run)
current sw.post.json      ab1dc2ea436e43c526fff54ea22fd4ce9e74bfcc3cc43969392c5ef4a4e748e1
```

The overnight run had no `sw.post.json`, used the older Amharic final-`ɨ`
rewrite, and generated stress-free NEW labels even though the recorded frontend
settings inherited `keep_stress: true`. Therefore the current opt-in Swahili
stress behavior and current Amharic sixth-order behavior are **NOT TESTED** by
the overnight model result. They require focused, bounded validation; they do
not justify repeating the nine-language campaign.

The actual current serving probes are structurally compatible with the copied
evaluated tokenizer: stress-free and opt-in Swahili forms and Amharic ejective
forms tokenize without `<unk>` or byte fallback. STIT `phonemes` on the actual
NEW valid manifest is **TESTED/INCONCLUSIVE operationally**: 2,866 utterances,
warning for 148 non-NFC utterances and two `j̰` occurrences reachable only via
byte fallback (Hausa). This is a bounded compatibility warning, not a linguistic
or acoustic verdict.

### Bounded current-rule audit

The detailed machine-readable result is `G2P_CURRENT_REVISION_AUDIT.json`. It
replays the already existing full NEW train manifest by streaming it from DGX2;
the dataset was not copied or retrained. The current stress-free Swahili path
is byte-identical on all `49,492` existing SW rows and contains `15,105` words
with `m̩` and `3,739` with `n̩`. The opt-in stress path changes all `49,492`
rows because stress is newly emitted, so it remains a changed serving contract.

The current Amharic postprocessor changes `79/13,605` train rows (`79` words),
consisting of `26` reviewed lexical overrides and `53` retained standalone
sixth-order outputs. The existing 99-row matched validation panel is unchanged
under the corrected rewrite order. These are label audits, not acoustic
validation; the prior model readout remains attributable only to the 3cab5b8
table revision.

The stress/onset and Amharic rewrite-order corrections pass the targeted G2P
suite (`826 passed`). The code change is preserved in the G2P worktree as an
uncommitted diff because the shared `.git/worktrees/wt-g2p` metadata is not
writable in this environment; its diff SHA256 is recorded in the audit.

## Explicitly not tested

- Current `sw.post.json` stress labels against independent Swahili recordings,
  including syllabic-nasal nuclei and onset placement.
- Current `am.post.json` sixth-order heuristic against independent Amharic audio
  and a corpus-level C/Cɨ audit.
- Calibrated synthetic acoustic contrasts for any African v2 pack.
- A release candidate model trained with the current postprocessor revision.
- The experimental packs `ny ig wo ln nso ff kam umb` in matched training or
  held-out audio.
- Public-release provenance approval, final card review and owner approval.

## Evidence files

All paths below are relative to the repository root:

- `research/upb/reviews/20261205_overnight/evidence/workerB/g2p_microtrain/`
- `research/upb/reviews/20261205_overnight/evidence/workerB/g2px_factorial/remote_dgx2/`
- `research/upb/reviews/20261205_report_update/G2P_INVENTORY.md`
