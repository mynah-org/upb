# UPB-native phonetic controllability readout

Date: 2026-12-06

This is an inference-only readout of complete native checkpoints and matched
donor-access probes. It is not evidence that either representation has won an
acoustic phonetic benchmark.

## Source and contract

- Full-checkpoint runner: `75b5d196c8fe3f4b0dca03c2f9bfc5781973d39f7692a201b9a7b8dc6617df6a`.
- Full-checkpoint evaluator source: `56d23e6ed29160fb989204999e179b777aeab1a0b574b7562873ffdfcee28870`.
- STIT local `cli.py`: `1fab41389ad2dca7e214fe90f024750d55f2e8d69d1a4d18a02f592d4f68ec62`.
- STIT local `genaudio.py`: `9dc46ddd20f457d656631c34149b3ea147a6dd4c48d70e21db3aa676515b436f`.
- Existing calibrated Kabyle scorer: `51e2df008762e3b19a69bccc7b4a6d7eaedc24aea45ed660aa327441de35f63a`.
- Existing calibrated Tamil scorer: `091b7283e91d4ce9eed95d3aa054377240d8aac402ea8e4e4ce8f81c410c7347`.
- Tamil `/ɖ|d/` L12 calibration: `a612b37f139733d9ff7d7ab30f064b9035a84c37e51ff3479415ddb0594e9079`, held-out AUC `0.999`.
- Kabyle `/ðˤ|ð/` neutral L12 calibration summary: `04c7d982342f35fb5d6ee9db3be26ca095d834e6f580576b15eee4e84923662`, pooled cell rejected; medial/final cells are validated.
- The corrected runner loaded the complete `flow_lm` state, not only the CPE
  `transformer.*` overlay. This resolves the prior evaluator-contract defect.
- All seven 64-output panels returned STIT `observe-audio` verdict `PASS` for
  generated-audio integrity. This is an operational result; contrast
  recognition remains uncalibrated for these generated panels.

## Completed runs

| GPU | Job | checkpoint SHA-256 | result SHA-256 | manifest SHA-256 |
|---|---|---|---|---|
| DGX1 | `UPB-CONTROL-DGX1-C-FULL-2K-R1-20261206T082614Z` | `37e26e13e96a22ebda12da9fc9df3d757d3e0ccda7a073189535117c23f65690` | `6faf75af56a132e82abc868f007cd46002c205b8029039976a0c3c0472888453` | `558067d13953b733f7937cc4b2e8e10654c1688e59daea16b38dc35cabd72293` |
| DGX1 | `UPB-CONTROL-DGX1-C-FULL-4K-R2-20261206T082110Z` | `3ce9a2b90efdd6d9a10242bf521200a9d845d2193e004eed860c06071bd62332` | `e289c2e0450f67cc4e1b9742a16f0cfd73620ce392109c38ed009deba128e954` | `558067d13953b733f7937cc4b2e8e10654c1688e59daea16b38dc35cabd72293` |
| DGX1 | `UPB-CONTROL-DGX1-C-FULL-8K-R1-20261206T082717Z` | `a8e6f7591ea92cbefb006760d2113cbf8ef1e034ca3f89929b5465364acdc4bb` | `8d2f66cde62e4b228321f7c0de90900e0d27692cd08f3e0b93612c15386d6464` | `558067d13953b733f7937cc4b2e8e10654c1688e59daea16b38dc35cabd72293` |
| DGX1 | `UPB-CONTROL-DGX1-C-LR-FORK-FULL-4K-R1-20261206T082926Z` | `19f6935c693a581abec0014959f4e184e873f4c6d92afe69310b49104999b006` | `fe201d1866d082a10392d63ef9e236c3fe511b3fe67226e57b98fcca89977eab` | `558067d13953b733f7937cc4b2e8e10654c1688e59daea16b38dc35cabd72293` |
| DGX1 | `UPB-DONOR-ACCESS-DGX1-C-TAMIL-RETROFLEX-4K-R1-20261206T083308Z` | `3ce9a2b90efdd6d9a10242bf521200a9d845d2193e004eed860c06071bd62332` | `396bafde401e2a82f5ad0d40145dc77637515e21dd0c2e25077c5cf3c652ea1e` | `a26f3618e733b4f1b26ded4ea72255fc06a11d4daa786c84015c05ed0c4bba9f` |
| DGX2 | `UPB-DONOR-ACCESS-DGX2-KABYLE-FULL-4K-R1-20261206T082524Z` | `9fddb826c66623996a418f35a5e65006891ab2039c465e0f5b31b5f28294d77d` | `0785a889bdfc7f0aa50ec5e51da55e095d4e6183c735cdfad27f0ca124648781` | `1867e25606c3ae32fae2c0035755b820faefb79ee146d45bdb9377bfc5564a21` |
| DGX2 | `UPB-DONOR-ACCESS-DGX2-TAMIL-RETROFLEX-4K-R1-20261206T082813Z` | `9fddb826c66623996a418f35a5e65006891ab2039c465e0f5b31b5f28294d77d` | `c2052c391cd4a61bb187327622c056b3494a900b376eb2cf25e14b13154b3dfe` | `a26f3618e733b4f1b26ded4ea72255fc06a11d4daa786c84015c05ed0c4bba9f` |

The remote artifact roots are under
`/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/{dgx1,dgx2}/runs/`.

## Acoustic/operational observations

The intervention panels contain four paired single-segment substitutions and
the same two seeds under true, null and wrong language conditioning. All
original C panels had zero cap hits. The Kabyle B panel had one cap in the
true-language and one in the wrong-language condition; the Tamil B and C
panels had zero cap hits.

Median generated duration and paired intervention-minus-base duration (s):

| panel | null median / delta | true median / delta | wrong median / delta |
|---|---:|---:|---:|
| C 2K | 4.40 / 0.00 | 4.40 / 0.00 | 4.40 / 0.00 |
| C 4K | 4.56 / 0.00 | 4.44 / 0.00 | 4.60 / 0.00 |
| C 8K | 4.44 / +0.24 | 3.92 / -0.04 | 4.08 / -0.04 |
| C reduced-LR 4K | 4.04 / 0.00 | 4.52 / 0.00 | 4.04 / 0.00 |
| B Tamil / C Tamil | 4.48 / -0.12 / 4.24 / 0.00 | 4.32 / +0.16 / 4.20 / -0.04 | 4.28 / 0.00 / 4.20 / 0.00 |
| B Kabyle | 4.08 / 0.00 | 4.52 / 0.00 | 3.96 / 0.00 |

These are duration and integrity observations only. They do not establish
voicing, retroflexion or pharyngealization in the waveform. The generated
Tamil B/C comparison is now matched on the same manifest and shows no clear
operational separation; a calibrated acoustic probe is still required.

## Calibrated hidden-state probe readout

The saved WAVs were additionally rescored with the existing calibrated
STIT-linked hidden-state probes. This is stronger than duration-only evidence,
but it remains a probe of a generated waveform and not a direct articulatory
measurement.

### Tamil /ɖ–d/

The real-speech L12 cell is validated (held-out AUC 0.999). On the matched
access panel, the rate judged as retroflex for the requested `/ɖ/` was:

| parent | all scored tokens | seen-word | novel-word |
|---|---:|---:|---:|
| B 4K | 0.411 (n=95) | 0.429 (n=84) | 0.273 (n=11) |
| C 4K | 0.489 (n=94) | 0.549 (n=82) | 0.083 (n=12) |

C is higher on the seen-word subset but lower on the small novel-word subset;
the result is mixed, not a C win. The plain `/d/` control and the other Tamil
probes do not provide a consistent target-specific advantage. Probe score
files: B `46d0f3a4b4dea5ce186aa5d1232c0b687442eee0ec47764696cd7955012c751d`,
C `5e9b0b01f41cf2a03ad543e16d9d672098ff486489fc2d0d24bd0f831e9b5c69`.

### Kabyle /ðˤ–ð/

The existing real-speech pooled cell is rejected, so only the validated medial
and final position cells are usable. The generated B panel has 12 alignment
abstentions out of 64 files / 424 candidate tokens. For the validated
positions, marked-judgement rates for requested plain `/ð/` versus marked
`/ðˤ/` were respectively:

| language condition | final plain / marked | medial plain / marked |
|---|---:|---:|
| true | 0.500 / 0.200 | 0.250 / 0.250 |
| null | 0.286 / 0.000 | 0.125 / 0.000 |
| wrong | 0.429 / 0.100 | 0.000 / 0.000 |

There is no monotonic true-versus-null/wrong pattern and no reliable
marked-versus-plain separation. This is INCONCLUSIVE, not evidence that the
UPB-native interface cannot realize pharyngealization.

## Interpretation

1. The native full checkpoint is loadable and inference-compatible. The earlier
   CPE-only overlay was not a valid ranking of the joint native arms.
2. The C trajectory (2K/4K/8K and reduced-LR 4K) does not show a clear
   feature-local duration response. 8K changes some durations, but the pattern
   is not target-specific or calibrated evidence of phonetic control.
3. B and C are operationally comparable on the Tamil access panel, but neither
   has demonstrated target acoustic control yet. No B-versus-C acoustic winner
   is declared.
4. The Kabyle and Tamil tests are access probes, not donor acquisition: the
   target audio is from the held-out donor resource, while the model language
   channel is deliberately English because the current CPE schema has no stable
   Kabyle/Tamil row. Any positive result would mean representation access, not
   learned donor realization.

## Next decisive step

The calibrated probes have now been applied to the saved WAVs. A scientific
PASS still requires target specificity against null/wrong-language controls,
preservation of surrounding content and replication on held-out words. The
next justified step is the smallest native schema-extension fork, followed by
encoder-only, selective acoustic and joint replay adaptation at 250/500/1K
steps. The present access results are mixed/INCONCLUSIVE and do not justify
choosing B or C as an acoustic winner.

