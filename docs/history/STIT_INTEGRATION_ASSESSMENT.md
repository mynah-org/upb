# STIT integration assessment (2026-12-04, CPU inventory)

Companion to `STIT_CAPABILITY_MATRIX.md`. Effort = engineer time on CPU, excluding queue waits. No GPU is needed for any
item below; real-speech calibration runs the CTC recogniser on CPU via `cpu.sh` (≤ 4 processes).

## 1. Correction to today's instrument statement

NEXT.md (17:00 CET) and `PLAN_PDOSE_REPLICATION.md` say voicing, aspiration, labialization and length "have no
calibrated instrument". Per the policy's two-statement rule:
- **Voicing: EXISTS, PARTIAL.** C17 stop-voicing evaluator (Beja t\|d, speaker-disjoint AUC .875 / .948 real) and C21
  voicing-on-stop localizer (.858 / .927) were forgotten; limits = 2 speakers, label-placed spans, energy feature not
  stop-specific (C18). P5c's recogniser rate is a one-sided gate (EXISTS_UNCALIBRATED).
- **Vowel length: EXISTS, PARTIAL.** Czech recogniser length cell .73 / .01 on 920 tokens (STIT research doc), Beja CTC
  quantity margin .718–.725 speaker-disjoint (below the .75 bar). Duration localisation remains UNAVAILABLE.
- **Labialization: EXISTS_UNCALIBRATED.** Shona zʷ\|z centroid AUC .815 (.86 before a / i), development only.
- **Aspiration: UNAVAILABLE (true).** Recogniser measured UNRELIABLE (hi 0/45, zu 0/46); the VOT extractor is a design.
None of the existing tools is a promotion-grade gate today; all four statements should read "exists but insufficiently
calibrated" except aspiration.

## 2. Recommendation per capability

| capability | recommendation | effort | priority / experiments |
|---|---|---|---|
| Kabyle L12 probe cells (q, ħ, ʕ, emphatics) | **Reuse as is.** Copy the 9 validate registries into one STIT registry file and fill `weights_sha256` (probe .npz hashes already in `realcal.json`) | 0.5 h | P1: P-DOSE, V-NAT, U7S2, C-MERGE all read them |
| Tamil L12 probe cells | **Reuse as is** (already `case:tamil-retroflex-probe` + registry on worker B). Copy the registry to worker A | 0.25 h | P1: C-MERGE, R-RETRO replication |
| Kabyle / Tamil probe scorers (`kab_probe_score.py`, `ssl_probe_score.py`) | **Move into STIT as one component**: extend `examples/runners/hidden_state_probe_runner.py` with neutral alignment and one per-token export in `stit.tokens/0`-compatible JSONL (file, token, spans records). Until then freeze the two forked `--tokens-out` versions by sha and do not add a third | 1 d | P1: R-RETRO needs a Tamil token export on worker A (preflight FAIL today); P-DOSE / C-MERGE readouts depend on the two forks |
| Arabic U6 cells, H1 FA cells | **Recalibrate into STIT format** (`stit.calibration/0` cells via `contrast-validate` on the same tokens: adds AUC, permutation null, unseen word / group) | 0.5 d CPU | P2: U7S2 Arabic readout, V-NAT Arabic arm |
| Cluster bootstraps (pdose_an `stat`, u7_readout `boot` / `s2`, kab `boot`, u6 `boot`) | **Move into STIT** as `stit.paired.cluster_bootstrap(units, levels, stratify, paired_resample)`; regression test reproducing the frozen P-DOSE and U7S2 intervals bit-exactly before any switch (old verdicts stand) | 0.5 d | P2: every new readout; not retrofitted to running P-DOSE / U7S2 |
| Voicing (C17 / C21, Beja) | **Recalibrate + extend**: (a) add `voicing` to `stit.phonetics.FEATURES/PLAIN` (b d ɡ vs p t k) and run the two-sided recogniser calibration on real es / it / pt / cs rows already recognised on worker B (`calib/rec*.jsonl`); (b) port the C17 window cue as a `stit.dsp_features` extractor and validate with `contrast-validate` on many-speaker CV / MLS t\|d tokens (class-blind spans, unseen speaker groups, matched /n/ /a/ anti-class from C18) | (a) 2 h; (b) 1–1.5 d | P1 for P-DOSE replication to voicing (cheapest new feature) |
| Vowel length | **Extend**: register the Czech recogniser length cell as a STIT cell after an unseen-speaker split (CV cs has speaker ids); a duration cue on `speech_bounds`-style label-free spans validated on Kabyle geminates (972–1,399 labelled, many CV speakers); human boundaries from E-ANN as the reference | 0.5 d (cs cell) + 1.5 d (duration cue) | P2: P-DOSE length replication waits on this; E-ANN is the boundary reference |
| Labialization (sn zʷ\|z) | **Recalibrate**: rerun the centroid cue through `stit contrast-validate` (class-blind spans, within-context null, held-out speakers; FLEURS sn speaker ids are few: report as speakers NOT VERIFIED if absent); add an L12 probe zʷ\|z as second instrument | 1 d | P3: labialization replication; no kʷ labels exist anywhere |
| Aspiration | **Build in STIT** (U5 design): VOT extractor in `stit.dsp_features`, calibrated en/de (aspirating) vs es/it/fr (short-lag) on real speech, then xh / zu tʰ\|t; L12 probe tʰ\|t on xh / zu as fallback | 2 d | P3: aspiration replication, U5 |
| Czech ř, affricates, de front rounded, fr nasal, yo tone | **Recalibrate into registry cells** (doc-only today; add unseen-speaker split where ids exist) | 0.5 d | P4 (sentinels for preservation) |
| Stage U / V lab contrast bench | **Retire as a gate**; route any reuse through `contrast-validate` (REGISTER EVAL-18) | 0 | — |
| Beja C13 / C14 / C01 / B09, B07, B08 | **Keep as historical evaluator evidence**; no reuse as gates | 0 | — |
| `stit.speech_bounds` (02e3605, 986d853) | **Deploy pinned to both workers**, then validate per domain against recogniser end times; E-ANN human boundaries become its calibration set | 0.5 d + E-ANN | P1 for E-ANN, P2 for EOS / length readouts |
| Recogniser content gates (real23 registry) | **Reuse as is**; copy the registry to worker A | 0.25 h | all generation readouts |
| Speaker similarity | **Reuse** (narrow EU scope); STIT `pair_cell` for any new language | 0 | V-NAT voice checks |

## 3. Priority for current experiments

| experiment | instruments needed | status today | blocking action |
|---|---|---|---|
| P-DOSE | Kabyle ðˤ\|ð probe (medial / final), worker A `kab_probe_score --tokens-out`, `pdose_an` bootstrap, `pdose_acoustic` (descriptive) | runnable; acoustic part uncalibrated by design | record STIT copy + scorer sha in provenance |
| V-NAT | q\|k, zˤ / sˤ / ðˤ probes, U6 Arabic cells (lab format), `vnat_prompts` voiced proportion (covariate only) | runnable | none; Arabic cells are lab-rule, report as such |
| U7S2 | q\|k probe, `u7_readout s2` (worker B only) | running | do not run s2 from worker A's older copy |
| C-MERGE | Tamil + Kabyle probes, worker B `--tokens-out` fork | queued | same sha recording |
| P-DOSE replication | zˤ\|z, q\|k (ready); Tamil ɖ\|d / ʈ\|t (needs worker-A token export); voicing (section 2 action a/b); length, labialization, aspiration (not ready) | partial | Tamil token export; voicing cell |
| E-ANN | `stit.speech_bounds` + human boundary pack | pack on CPU | deploy pinned STIT with speech_bounds |

## 4. Worker STIT version pinning

State (fingerprints in the matrix §4): worker A imports an unlabelled copy equal to **ff68d3d** and two vendored
**06ba2d8** copies; it has no `stit_cli.py`, no `jobs/stit_preflight.sh` / `stit_regress.sh`, so the AGENTS.md lab
commands fail there. Worker B imports **440efd3** while its SOURCE_COMMIT file says **b48ea48**. No job provenance
records any STIT version (0 / 695 provenance files). The Mac integration HEAD 986d853 is on neither worker.

Minimal fix (no new infrastructure, old copies preserved):
1. Pick one commit (after review of 02e3605 / 986d853, else 06ba2d8). On each worker, move the current
   `~/stit-integration` aside to `~/stit-integration.ff68d3d` (A) / `.440efd3` (B), then unpack
   `git archive <sha>` (src, stit_cli.py, cases, examples, lab_adapters kept) into `~/stit-integration` and write
   `SOURCE_COMMIT=<sha>` plus the src fingerprint. Copy `jobs/stit_preflight.sh` and `stit_regress.sh` to worker A.
2. Add `SOURCE_COMMIT` files to the two vendored `stit_06ba2d8` copies (and delete nothing; the `._*` files are inert).
3. One line in `scripts/queue_worker.py` provenance (line 115) and in the fable job common script: read
   `~/stit-integration/SOURCE_COMMIT` (and `$PYTHONPATH` STIT root when set) into `"stit_commit"`; `cpu.sh` exports
   `STIT_SOURCE_COMMIT` so readouts can copy it into their JSON headers.
4. Fill `weights_sha256` in probe registry cells; record scorer file sha256 in every readout header.
Effort ≈ 1.5 h; historical results keep their (now reconstructed) versions: A = ff68d3d / 06ba2d8, B = 440efd3.
A metric change after the pin is a new STIT version; existing verdicts are not re-scored silently.
