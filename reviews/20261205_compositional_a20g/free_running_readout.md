# A20G free-running readout — 2026-12-05

## Scope

This is the bounded acoustic follow-up to the matched teacher-forced `/ɡ/`
holdout comparison. It evaluates the existing checkpoints only: no retraining
was performed. The same 24 held-out items, independent same-speaker prompts,
and seeds `11, 29, 47` were used for factorized, shuffled, and atomic arms.
Each arm produced 288 outputs (24 items × 3 seeds × four conditions:
teacher-unigram, true-language CPE, null-language CPE, wrong-language CPE).

The serving source identities remain the historical A20G queue identity
`mynah-s2s@91fa20f` and STIT `986d85379f77aab498ef5d83f3a22edce0c46ca2`.
The free-running evaluator SHA-256 is
`5f7cf98187d4be1f61b078a6031d9cfbbf265f4088d53180e4266b4e2184ee7d`;
its serving bridge is `2dd0c5880d22df4f510288cf273abc378a4da98d56a4df559d68948d35ad9c23`
and the CPE encoder is
`b8158558bb6c77199a7a51f4a2568ceb2175bd87dec92f4973a9b30734236dc8`.
The phone recognizer is XLS-R/espeak CTC snapshot
`2c733782da5604684829819a5eb744c193fe9398`, with weights SHA-256
`04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551`.

## Results

All three arms generated readable audio. The direct generator reports zero
`hit_max_frames` in all conditions. Median duration / exploratory PER on the
true-language condition were:

| arm | median duration | exploratory PER | near-silent | premature-end | long-trail |
|---|---:|---:|---:|---:|---:|
| teacher-unigram | 2.20 s | 0.607 | 2.8% | 4.2% | 16.7% |
| factorized | 2.16 s | 0.609 | 2.8% | 2.8%* | 16.9% |
| shuffled | 2.20 s | 0.619 | 2.8% | 4.2% | 23.6% |
| atomic | 2.24 s | 0.593 | 4.2% | 4.2% | 20.8% |

`*` factorized has three abstained premature-end observations because the
audio timing observation was not defined for those rows; this is not silently
counted as a pass. No arm had an empty output or clipping in this panel. The
recognizer-derived prompt-leak proxy means were 0.0055 (teacher), 0.0049
(factorized), 0.0050 (shuffled), and 0.0050 (atomic) on the true-language
condition; these are content proxies, not speaker-identity scores.

## Interpretation and gates

- The earlier ~11% lower contextual factorized teacher-forced loss is
  reproduced as an objective/representation signal, but this free-running
  panel does not show a consistent acoustic win for factorized over both
  controls. The scientific verdict therefore remains `INCONCLUSIVE`, not
  `NEGATIVE`.
- PER, first-phone, missing-content and prompt-leak observations come from a
  greedy XLS-R/espeak recognizer. No independent Kabyle/contrast calibration
  cell was available for this panel; they are exploratory and cannot qualify a
  phonological PASS or FAIL.
- STIT audio integrity, duration and EOS-adjacent observations are measured.
  The speaker-preservation gate is `UNSUPPORTED`: the approved RawNet3
  speaker model is not present in the DGX1 whitelist cache, so no identity
  score is invented from the CTC recognizer.
- The result is sufficient to move from “missing acoustic readout” to a
  bounded, reproducible `INCONCLUSIVE` acoustic result. It does not justify
  promoting the factorized checkpoint or spending retraining budget on this
  exact arm without a more discriminating calibrated experiment.

## DGX1 artifacts

Run directories:

- `A20G-free-running-factorized-20261205-20261205T182338Z`
- `A20G-free-running-shuffled-20261205-20261205T182625Z`
- `A20G-free-running-atomic-20261205-20261205T182920Z`

The machine-side `results.json`, generation manifests, STIT audio reports and
recognition reports are retained in the DGX1 worker runtime. Report hashes:

- factorized: results `99fd370aac61d266db4b51672ef114af338bafa89f26e361526e6517d3fe5f79`, audio report `a032f6f14ffc0e6ad548ff95e7010991369c8dd18b7589b42f6842b44c512d2d`, recognition report `94362eacb5430716a6dea2f13d07fceae34f6b27e45cacf447817f39072f55f4`;
- shuffled: results `f7e64401b7ad0abb269647a6ad3f45e0410f1564391916f13ed3b537f16a0a81`, audio report `b3e8543466ea131d86e0f976eba7ef009d322d72ca36b5ff88bb30f6cd482bb7`, recognition report `0a8d5b70225cf85af211acafb28caab7f32da6cd0263d46eb282d15c1f7918a6`;
- atomic: results `c04af17e8f65b81da2ac7733905345ec778faa08f6d71c03de7228db3d25c95e`, audio report `3ed9b75799f396b3987be97f4c940bb941820a29f2b0d42c956ba8fbb5b368f2`, recognition report `4a3dfefb607b226c09c8ffc53df1e7cb9ced9c6e61eb3b1aea8a8ffc282b3161`.
