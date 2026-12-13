# Neon High review — next UPB scientific priorities

Date: 13 December 2026
Reviewer: local `agy`, Neon, `--effort high`
Scope: read-only scientific decision review; no experiment, queue entry or training authorization.

## Assessment

### Verified or established

- R1 is a literal FAIL on the registered Swahili improvement clause. The capped-versus-whole changes are approximately
  `-0.039 [-0.101,+0.023]` and `-0.048 [-0.105,+0.009]`; the required `>=0.025` improvement is not demonstrated.
  Retention costs against the anchor remain approximately `+0.0465` and `+0.0354`. Pool size and language shares were
  confounded, so this is not evidence that pool size is irrelevant.
- The replay line is frozen. There is no new training queued, and training still requires pre-registration, independent
  review and owner GO.
- M1 supports only an exploratory `q` codec ceiling. It does not establish a `zˤ` ceiling, and the `sˤ` real-speech
  probe is invalid. The initial M2 branch is rejected; M2b remains owed.

### Inconclusive or unreadable

- ZS1 generated no audio: all three entries failed the evaluator source-contract check. No zero-shot rate exists.
- C1-F and C1 extensions cannot support an architecture verdict. The flat parent failed the plain-`s` gate and a separate
  flat baseline/source contract was invalid; the exploratory flat-vs-hybrid direction is not authoritative.
- The cause of the R1 Swahili cost, trained non-`ðˤ` host behaviour, fast-segment composition, causal stop control,
  `sˤ` composition and cross-voice access remain unresolved.

### Hypotheses still to discriminate

- The `zˤ` cliff may be backbone entanglement/prior-mode collapse (`I9`/`I9-bal`) or fixed-norm/input dilution
  (disjoint feature-group channels `I2'`). Neither training arm is selected.
- Flat failure may reflect insufficient salience, plain-subspace overlap or backbone host-gating. The live plan contains
  a contradiction between the earlier `I9` ordering and the later `I2'` proposal; the invalid C1 baseline cannot resolve it.

## Ranked priorities

### 1. Instrument and codec validity gate, M2b forensics, and freeze `T`

Compute: CPU-only; zero GPU and no owner GO. Use existing worker inputs. Calibrate burst/VOT stop measures and
spreading-feature measures on raw speech versus codec round-trip; separate codec discriminability from cross-host latent
additivity; finalize one-against-rest identity fixtures including third sounds and deletions; complete M2b on the exact
parent-language panels, with Yoruba and Kabyle kept as separate strata; compute ZS1 transferability score `T` before
creating ZS1 audio; and repair the evaluator source-contract mismatch without weakening its hash check.

Controls: paired same-utterance raw/round-trip speech, speaker-disjoint plain twins (`z`, `s`, `k`, `ð`), and the
registered M2b panels. Falsify the intended instrument if real-speech round-trip discriminability misses its registered
floor; declare a codec ceiling for that contrast and stop composition work aimed at it. For M2b, `>=70%` silent tails
with offset-after-end stops supports a trim track; `>=30%` stall/babble with the registered margin, or absolute-index
caps, falsifies trim-only remedies and points to progress/duration conditioning. Reject the rule if raw-table self-check
contradicts it.

### 2. Repair C1 parent baselines and run the amended geodesic/dose tests

Compute: generation-only, about `1–1.5 GPU-h`; no training or owner training GO. Reconstruct valid `W2-FLAT` and
`W2-HYBRID-P2` baselines using the exact pinned evaluator source, then run matched-norm/matched-angle intervention arms:
emphatic, negated emphatic, random orthogonal, and trained-subspace orthogonal directions, with the flat dose sweep.

Controls: same utterances, alignments, noise seeds, matched norms (`1.0`, `1.25`), trained `ðˤ` and a sufficiently sized
`tˤ` panel, pure-emphatic and carrier-swap checks. An entanglement fraction `>=0.70` with the registered loss/asymmetry
conditions selects `I9`/`I9-bal`; `<=0.30`, or symmetric out-of-distribution collapse, falsifies those as the first
lever and selects input geometry (`I2'`). Flat reaching real vowel marking while retaining sibilance where hybrid erodes
supports the interface hypothesis; a shared marking/erosion curve falsifies salience alone.

### 3. Repaired ZS1 scoring and fast-segment stop-voicing control

Compute: generation-only, about `1–1.5 GPU-h`; requires Priority 1's calibrated instruments, frozen `T`, source-contract
repair and review of the `G-ctl` registration. Re-run ZS1 on the exact paired rows and score exact, nearest, other and
deleted outcomes; add the cross-host `p↔b` and `t↔d` voicing transplant on existing checkpoints.

Controls: the registered real-speech readability gate, trained-language controls, unseen-language negative control,
same utterances/seeds, and calibrated VOT/voicing/place/burst measures. `T` is falsified if its rank correlation with
ZS1 outcomes is `<0.55` or does not beat plain symbol coverage by `0.15`. C-core support requires both hybrid parents to
beat flat by the registered margin and difference-of-differences condition; no advantage stops extending input-lane
machinery. Step-like snapping, no cross-host voicing transfer, or place collateral damage falsifies the claim that the
current backbone already composes fast features and moves attention to gestural/episodic mechanisms.

## Ordering and refusals

Strict order: `M2b`/codec/instruments, then repaired C1/geodesic generation, then repaired ZS1 and `G-ctl`. Hold
`I9`/`I9-bal`, `I2'` and `C-0` training until those discriminators report. Do not treat ZS1's failed entries as a
negative result; do not bypass the evaluator hash check; do not cite invalid C1, M2 or `sˤ` measurements as model limits;
do not queue training merely to fill idle GPUs; and do not deploy `trainer-rev8a` while its worker validation and stage
gate are incomplete.

## Compact recommendation

Stay on CPU first: close M2b, calibrate raw/codec and identity instruments, freeze `T`, read the existing F2 and Swahili
confusion artefacts, and repair the evaluator contract. Then preregister and independently review the two cheap
generation-only blocks (C1/geodesic and ZS1/`G-ctl`). Only after those results should the competing training proposals
be reconciled and sent for owner GO.

Neon noted that it did not verify live worker state after the repository snapshot, worker raw per-item/audio tables,
the relevant source files, the local measures branch, or a ledger rebuild. This review is an independent diagnosis, not
approval or authorization to train, deploy or queue work.
