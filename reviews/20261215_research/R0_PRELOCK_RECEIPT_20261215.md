# R0 continuity block — technical pre-lock receipt

Date: 2026-12-15. Owner GO: cumulative R0 within the 7 GPU-h ceiling.
This receipt freezes the technical inputs before any R0 model interpretation.
It is a **PRELOCK_PASS**, not a codec/scientific PASS and not a training GO.

## Gate disposition

| pre-lock | result | evidence |
|---|---|---|
| Exact checkpoint and weight-basis mapping | PASS | Hash table below; W2-HYBRID is the full checkpoint with its recorded EMA state. |
| Codec/instrument thresholds | PASS (frozen rule) | Real/codec cell must have `AUC >= 0.80`, `d-prime >= 1.0`, and at least 20 positive and 20 negative items per calibration half; causal cells additionally use `TCE >= 0.70`, `OTL <= 0.25` where defined. A failed cell is `INCONCLUSIVE`, never a model failure. No cell is declared calibrated by this receipt. |
| Deterministic strata | PASS | Definitions and counts below; thresholds are fixed before reading R0 model outcomes. |

## Code and independent review

- Deployed executable: `experiments/prosody/stage0_audio.py`, SHA-256
  `a624b6bcfc3aeee916ba634c435446f9b9eb9aa3a6d492b9817b3430e7ca091a`.
- Pure regression suite: `4 passed` (`tests/test_stage0_audio.py`).
- Neon High implementation review: PASS, exact bundle and answer recorded in
  `NEON_STAGE0_CODE_REVIEW_20261215.md`; reconciliation is in
  `NEON_STAGE0_CODE_RECONCILIATION_20261215.md`.
- Output schema: `upb-prosody-stage0/2`, exploratory energy instrument only;
  `vad_ground_truth=false` remains binding.

## Weight pins

All R0 generation cells use the same `EMA` basis selected from the full
checkpoint, with the checkpoint identity retained. A RAW cell is not silently
substituted; if a verified raw state is unavailable it is `NOT AVAILABLE`.

| family | step | SHA-256 | worker |
|---|---:|---|---|
| W2-HYBRID parent | 8,000 | `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5` | both; index SHA `3df57abd4c699d9e4bb21cbce75548f7e93eeaa0c19bec11c918bbab048c1b8f` |
| FX3 | 500 | `944c87759098a185bfcbddf27f367c289d24a9b44646cc01d5aa56b1b3b60ce9` | dgx |
| FX3 | 2,000 | `f6f8e3a31d644c271f7ec0e1080752336e601416d31740a513acd688d0c564b5` | dgx |
| FX3 | 4,000 | `38743164cb9b4168344c6aaa9b9560754fb014900d542828d54fe13401a6a38a` | dgx |
| FX3b | 500 | `014949879ab4b08090c3b66d3175c04ce7b18ebba0fe788ee496677f23313850` | dgx2 |
| FX3b | 2,000 | `08968475c87af33ac5efe38b9876dcb9f0fb11e61367b179d941b8a4a0365a73` | dgx2 |
| FX3b | 4,000 | `2a9a56167acc3f1855453d874df45bb9ea1aca301c57466c4cf793e69759b854` | dgx2 |
| K0L | 2,000 | `e0c7a8b11bb1773bb7ecfa9a1914c63b5deb112bb7b258a5fbb0354e01639d56` | dgx2 |
| K0Lb | 2,000 | `5173bacab74d57057205a3b426b62a08a43be53442516e118961cb762a85b825` | dgx |
| K0X | 4,000 | `a93493248470b5d55566097cc4710adc8292b1e8cf663201362f545651587b18` | dgx2 |
| K0Xb | 4,000 | `0ea0b90dace97dbb179566ec027f5c33ff9ddd8e006757b5b3e902598fb60618` | dgx |

## Frozen strata

The target and prompt manifests were read byte-for-byte on both workers. Rows
are sorted by `(duration_manifest, filename)`; the first `floor(n/3)` are
`short`, the next `floor(n/3)` are `medium`, and the remainder are `long`.
Target and prompt tail buckets use the fixed exploratory boundaries
`<0.5 s`, `0.5–<1.5 s`, and `>=1.5 s`. These are strata, not calibrated VAD
labels and not acceptance criteria.

| population | rows | length strata | target-tail strata | prompt-tail strata |
|---|---:|---|---|---|
| French FX3/FX3b matched panel | 100 | 33 / 33 / 34 | 56 / 43 / 1 | 54 / 46 / 0 |
| Kabyle K0L/K0Lb matched panel | 146 | 48 / 48 / 50 | 45 / 88 / 13 | 39 / 88 / 19 |

The target stage-0 receipts had identical normalized content across workers
(French SHA `d47421622d7328ee83163ec975f61a12195bed63d30718b30c36a099495003bf`,
Kabyle SHA `b452c33c1b65c6e99232bc7b8c54b7ba84f33e9a63dc739f25d9661de0b7b046`).
Prompt receipts were byte-identical across workers after deployment. Their
source manifest hashes are recorded in the worker receipt; worker-local output
hashes differ only where the historical target manifest path differs.

## CPU pre-lock observations (not model claims)

All 100 French and 146 Kabyle target rows were readable by the exploratory
instrument (`valid_n == n`) on both workers. The French target mean estimates
were total 12.313 s, active 11.264 s and trailing 0.514 s; Kabyle total 4.251
s, active 2.599 s and trailing 0.851 s. These values are only used to verify
the stratum construction. They are not calibrated speech-boundary or
completeness evidence.

## Next permitted phase

R0-CPU may proceed with codec/recognizer calibration and paired re-scoring
using these frozen pins. R0-GEN remains conditional on that instrument gate;
existing audio is reused first. No training, release mutation or upload is
authorized by this receipt.

## Execution receipt

After the pre-lock PASS, the owner-authorised lean R0 generation chain was
queued on both idle workers. Each worker has seven EMA generation entries
(`0.3 GPU-h` each) followed by a dependent scoring entry; aggregate reserved
generation ceiling is `4.2 GPU-h`, with no new training.

- dgx queue prefix: `SA-R0Dgx-`
- dgx2 queue prefix: `SA-R0Dgx2-`
- `experiments/nc1/run.sh`: `6b1915d196c8de39d3e93f6bec92606ddd77187b5abea7d0d83e18cdb0936d07`
- deployed `standalone/run_generate.sh`: `5069fa34b9b98c3aa3f042be73972057ab1340d42c977fee4496050221e080dc`
- `standalone/run_score.sh`: `3e9ce8aae4920b33731b5b2b27a8b10407d40aa0cba87f524b7d4eea8aa520d0`
- evaluator revision: `0e369e685f9c7307e12294c1d6da089375565402`
- encoder revision: `16ceef25cd6c7a12e3422422cc375623e67d0be6`

The queue was observed with the first generation entry RUNNING on each worker
and its dependent scoring entries still PENDING. The monitor must treat the
milestone as unfinished until every score result, CPU readout and Neon result
is recorded.

## Recovery addendum — 2026-12-15

The first R0 chain and smoke attempts are retained as technical failures or
inconclusive artifacts; none is scientific evidence. The corrected French
smoke4 pair completed generation-only on both workers with the locally tested
runner and `e58f996` encoder. Its evaluator contracts passed for 100/100 rows.

The historical `16ceef2` value above is preserved as the original failed-plan
pin. The recovered worker-valid encoder is
`e58f996bf14dcca6486fed1dcf2f507a47853f05`, with `upbn/encoder.py` SHA-256
`e01aa3485a91c457f1dbce4fffade6b959c37a22c7b098a23123228896ce3e6d`.
R0R5 uses this pin for both French and Kabyle matched generation.

The full 4.2 GPU-h retry was not queued: the live R0 accounting is 4.8 GPU-h
including prior technical attempts/smokes, leaving 2.2 GPU-h under the owner
ceiling. The reduced R0R5 chain contains six new 0.3 GPU-h generations (1.8
GPU-h total), with dependent CPU scoring and artifact checks. K0X/K0Xb are
deferred rather than using unverified manifests; the frozen K0L/K0Lb panels
are used for the matched K0L/K0Lb rows.

The scoring wrapper was independently reviewed by Neon High (R3/R4 PASS),
then deployed with SHA-256
`d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606`.
The first CPU smoke exposed an incomplete CTC cache snapshot; the wrapper now
selects exactly one complete snapshot containing preprocessor, config and vocab
files and fails closed on ambiguity. The scorer smoke is being retried; its
outcome is operational validation only.
