# Matched G2PMT 4K readout — 2026-12-05

This is the bounded continuation of the preregistered OLD/NEW comparison. The
2K readout remains immutable at `regression/g2p_microtrain/eval/READOUT.json`;
this document records the separate 4K endpoint and its matched readout.

## Lineage and artifacts

- Parent: Mixed23 N@16250, same manifest, seed 42, optimizer and exposure as
  the 2K arms; OLD and NEW differ only in the nine-language labels.
- OLD checkpoint 18,250: SHA-256
  `ef527ae43fee4da4b08cbb26964c3854d042a71813c4e49eebbf612e1a092798`.
- NEW checkpoint 18,250: SHA-256
  `e3669f0385c65aeacedc13757bdf38166ac861c9d26a095f8583992d244a344d`.
- NEW repair optimizer 18,250: SHA-256
  `9a452dd72f0b67e86132ae6ddf7cb82aabd3bf62a687417921da52e965da5a4d`.
- Authorized NEW continuation run:
  `G2PMT-4K-NEW-repair3-18250-authorized-20261205-20261205T183043Z`,
  queue result SHA-256
  `f7149801de7092698a5411c8b6bbe46cd5341279a39eb87426d07cb6b1b83d94`;
  artifact verifier: `VERIFIED (0 mismatch(es))`.
- 4K generated evaluation: each arm has 1,024 WAVs under
  `/home/gabriele/fable-upb-staging/regression/g2p_microtrain/eval_4k_run2/`.
  OLD/NEW derived evaluation job hashes are respectively
  `4824687fbb48e6d638105798d429343856fc6d3b367d2ce45a4b8efde78d0ad5` and
  `a0075c4cd27210ab7668cbfa1be70144265315fde30c567fc8be63274fa757ba`.
- 4K CER readout `READOUT_4K_v2.json`: SHA-256
  `29fc9ebe825dbf53f73666bf5060da509c103f114802c0e49761c60e45c7616c`.
- 4K duration/EOS control readout `EOS_DURATION_4K.json`: SHA-256
  `bc56a97650b1c99e4929189a97ddf2e999c727591bbd9b371e07790dfbdba6e7`.
- Combined 2K/4K readout `MATCHED_2K_4K_READOUT.json`: SHA-256
  `5fccc1e3aee92d6e1f1116d6ab21259f6d525287cd96e4faab7e7afdd254afa1`.

The combined readout was generated with the existing `score_microtrain.py`
using the f2 environment so duration headers were measured. OmniASR is an
orthographic retention metric, not proof of phonological correctness. The EOS
figures are generation-control diagnostics at threshold `-1.0`; they are not
an acoustic evaluator. WavLM speaker-similarity could not load offline, so no
speaker-preservation claim is made.

## Matched African-language readout

`d` is NEW minus OLD CER; negative is numerically better. The 2K column is the
unchanged prior result. The 4K decision is the preregistered CER readout, not
a phonetic PASS.

| language | 2K d | 4K d [95% CI] | 4K duration ratio | EOS no-onset OLD → NEW | 4K CER readout |
|---|---:|---:|---:|---:|---|
| Amharic | +0.0343 | −0.0466 [−0.1661, +0.0223] | 1.0194 | 0.0% → 4.17% | INCONCLUSIVE |
| Hausa | +0.0103 | −0.0095 [−0.0238, +0.0070] | 1.0000 | 20.83% → 31.25% | NON_INFERIOR |
| Luganda | −0.0036 | +0.0099 [−0.0055, +0.0271] | 0.9032 | 0.0% → 2.08% | INCONCLUSIVE |
| Kinyarwanda | +0.0040 | +0.0414 [+0.0052, +0.0850] | 0.9570 | 0.0% → 0.0% | INCONCLUSIVE |
| Shona | +0.0089 | −0.0036 [−0.0138, +0.0068] | 0.9704 | 1.56% → 0.0% | NON_INFERIOR |
| Swahili | +0.0619 | +0.0535 [+0.0021, +0.1113] | 1.0341 | 0.0% → 2.08% | INCONCLUSIVE; gross regression |
| Xhosa | +0.0007 | +0.0029 [−0.0099, +0.0142] | 1.0102 | 0.0% → 3.12% | NON_INFERIOR |
| Yoruba | −0.0035 | +0.0126 [−0.0145, +0.0452] | 1.0239 | 2.08% → 8.33% | INCONCLUSIVE |
| Zulu | −0.0024 | +0.0007 [−0.0125, +0.0138] | 1.0645 | 4.17% → 2.08% | NON_INFERIOR |

## Scientific conclusion

The fixed 4K continuation changes the diagnostic picture in two useful ways:

1. Amharic moves from a 2K CER regression to a numerically favourable 4K
   direction, but its bootstrap interval still crosses zero and its no-onset
   rate increases. This is not yet a validated acoustic or phonological win.
2. Hausa also improves numerically in CER, but the EOS no-onset rate worsens
   materially. Yoruba loses the small 2K CER advantage and shows a higher
   no-onset rate. Swahili remains a clear retention/gross-error concern at 4K.

The overall 4K decision is `FAIL` under the existing retention gate because of
the Swahili gross-error regression; the language-level CER results are mostly
`INCONCLUSIVE` rather than evidence of phonological failure. The next useful
work is targeted SW/AM/Yoruba acoustic/evaluator analysis, not a blanket 6K
extension.

