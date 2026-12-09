# Verification of the independent review of 2026-12-09 (`NEON_R9_REVIEW.md`)

Each consequential finding was checked against the code and the data on the machines before anything was queued.
CONFIRMED = reproduced; PARTLY = the fact holds, the stated cause or size does not follow; NOT ADOPTED = checked
and declined, with the reason. Prompt: `PROMPT.md` (the reviewer read a scrubbed copy, read-only).

| # | Finding | Verdict | Evidence | Action |
|---|---|---|---|---|
| E1 | Wave-2 pool added no Xhosa | PARTLY | `r9pool7s`: xh 348 of 11 412 rows (3 %), other languages 1 518 - 2 000. No further Xhosa source exists in the pool builder's inputs, so it is a data limit, not a missing mapping; the consequence stands: Xhosa got about 2 000 of 64 K exposures in wave 2 against about 4 700 of 32 K in wave 1 | Exposure is the leading HYPOTHESIS for the Xhosa regression, not an established cause (owner, 2026-12-09). Control queued: `R9b-W2B-FLAT` (W2-FLAT on a manifest listing each Xhosa row five times) |
| E2 | Interaction dropout not rescaled (hybrid) | Code fact CONFIRMED; stated consequence REFUTED (22:08 UTC): with the residual x 0.7 the raw hybrid parent caps en 19/60, yo 26/60 against 20/60, 25/60 unscaled (EMA: 1/60, 19/60). The train / eval shift of the residual does not explain the raw-weight stopping failures | `upbn/encoder.py` drops the residual per position (p .3) with no rescale. Each position saw the full residual 70 % of the time, so it is a joint shift, not an unseen input | `R9b-E2TEST-HYBRID-INTER07` queued: raw hybrid parent with the residual x 0.7, en / yo, seeds 11 and 29, against 20/60 and 25/60 caps |
| E3a | Preservation PER averaged over failed-floor languages | CONFIRMED | `valid_languages` is a dict of booleans; `lang in valid` kept hi, rw, yo | `acq_table.py` fixed; readouts re-read (see `ACQ_READOUT.md` correction) |
| E3b | ðˤ|ð and ʕ|ʁ wrongly listed as rejected | CONFIRMED | per-position cells validated (ðˤ|ð medial, final; ʕ|ʁ initial, medial); only the pooled cells are rejected | table reads validated position cells; only tˤ|t is rejected |
| E3c | Acquisition forks from raw parent weights | CONFIRMED | `config.json` of the arms: `weights: raw`; the hybrid parent caps 34/188 raw | kept for the running screen (arms stay matched with each other); recorded as a confound of hybrid-vs-flat; next screen forks from EMA |
| E3d | "400 generated items" | CONFIRMED | 200 generated + 200 real references, one noise stream | corrected in the readout |
| E4 | Allophant reference inventory is per utterance | CONFIRMED | the runner builds the inventory from the utterance's own expected phones: a plain twin absent from the utterance cannot be emitted | reference-conditioned cells are INVALID as contrast evidence; doc corrected; language-level inventory with both members of each contrast is the replacement |
| E5 | Alignment head inflates the backbone's clipping norm | CONFIRMED in code, size UNKNOWN | the head's gain cancels in the cosine and multiplies its gradient; it was clipped together with the backbone. Baseline backbone norm: median .89, p90 1.7 at clip 1.0. With Adam the effect of a slowly varying rescale is probably small, but the arms would not have been matched | head clipped separately before any REPA arm started; `R9b-REPA-SMOKE2` queued on both machines |
| E6 | Twin margin does not restore the flow-time generator | CONFIRMED | `acquire.py` restored the torch generators only | fixed and deployed ≈21:20 UTC; FLAT-A2K and FLAT-A3 (already trained or running) used the old margin and are flagged |
| E7 | `stit.independence` says INDEPENDENT for Allophant vs the XLSR-53 recogniser | CONFIRMED | different declared ancestors (XLS-R 300M vs XLSR-53) | doc corrected: not the same weights, same model family and overlapping data; family-level relation is a STIT follow-up |
| E9a | Recovery restarts acquisition / alignment trainers from step 0 | CONFIRMED, fix NOT ADOPTED | their `--resume` has never been compared with an uninterrupted run | kept "move aside and restart" (slower, never silently different); comment added in `qrecover.py` |
| E9b | Cache guard not restarted after a reboot | CONFIRMED | not running on the first worker since 20:32 UTC | restarted; added to `power_recover.sh` |
| E9c | Smoke gate uses OR | KNOWN | recorded revision of 2026-12-09 (resume difference judged against rerun noise); original verdicts kept as FAILED entries | none |
| R1 | Shared noise stream per seed | CONFIRMED and extended | see `EOS_INVESTIGATION.md` sections 3 - 4: stop frames are set by the stream | per-item seeding goes into the next evaluator version; the pinned one is not edited |
| R2 | Kabyle q: scope before dose | PLAUSIBLE | q is frequent in the donor rows (926 q, 513 k in the 3 000-row subset), so raw label count is not the limit; effective exposure, context distribution and label quality are NOT excluded by a count | A4 (joint scope) is already queued on both parents and is read before more dose arms |
| R3 | Trailing silence in pool targets | CONFIRMED | Yoruba targets: median 1.16 s of trailing silence (p90 2.8 s, 60 % over 1 s) against 0.5 - 0.8 s elsewhere; no run set the trainer's trim option (`EOS_INVESTIGATION.md` section 5) | `R9b-W2T-FLAT` queued: matched flat parent with trimmed target edges, read on eight streams |

Own finding while verifying: the rolling-checkpoint change to `upbn/train.py` (deployed 21:06 UTC) no longer
matched the pinned source list (`v2/SOURCES.sha256`), so two alignment entries on the second worker stopped at
preflight and later trainings on both machines would have. The pin was renewed at ≈21:25 UTC with the previous
file kept beside it (`SOURCES.sha256.before_rolling_20261209`); the diff is the optional rolling save only
(default off, exact-resume smoke `ROLLING_OK` on both machines).
