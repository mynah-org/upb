# UPB cumulative findings

## 2026-12-11 afternoon — scope of two negatives, and what would decide composition (no new measurement)

After an independent research assessment read against the code (ledger NRA-01..08; `IDEA_INVENTORY.md`, section
2026-12-11). Numbers are unchanged; classes are narrowed to what was tested.
- NEGATIVE FOR THE TESTED FORM (was "genuine"): symmetric margin (q −0.33): the tested hinge raises the error of the
  twin text on plain-phone audio; frame-local or warmed-up bidirectional contrast is not rejected by it.
- NEGATIVE FOR q (was general): head-only and body-only scopes. Not measured for the emphatics on the corrected
  trainer; an earlier body-only hybrid arm (revision 2) acquired them.
- OPEN, with the deciding experiments prepared and not run: is the held-out emphatic carried by the SHARED modifier
  (unshared-modifier control on the existing hybrid parent; minimal causal table), by interpolation from the
  nearest trained emphatic (joint holdout), by the modifier lane only (core-lane holdout q), and does the base need
  to be phonetically true (relational parent). None of these is answered by today's replications.

## 2026-12-11 — the shuffled control leaves the acquisition language's new segments underanged (ledger NDR-01)

MEASURED (CPU, read-only): the shuffled arm's segment map is built from the parents' corpus (158 entries); 28 of 67
Kabyle segment types (12.1 % of tokens) are not in it and keep their TRUE feature vectors: every emphatic, ħ ʕ β ç ʝ
and many geminates. Plain z s t r, q and k are deranged. Consequence: in the shuffled held-out arm the pharyngeal
modifier was trained on true emphatics and zˤ had its true vector, but no trained plain z stood behind its core.
The hybrid − shuffled held-out difference (+0.51) STANDS as measured but has NO single-factor reading: the arms differ
in parent pretraining (compositional versus deranged), in whether a trained plain z stands behind zˤ's core, and in
whether emphatic / plain minimal pairs were trained. It is not a structure-versus-no-structure control. The shuffled
0.22 is "judged marked at the expected position", not a rate of zˤ. Seeds 2 and 3 of the shuffled arms share one
parent and one map: they replicate acquisition noise. "Shuffled also acquires" holds as written only for q | k.
Parent-level comparisons are unaffected. NOT supported today: "the hybrid advantage needs phonetically true
features"; the control that would decide it is a parent pretrained with a structure-preserving derangement (not
run, owner's decision). Detail: `reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md`.

## Executive conclusion

The retrospective campaign audit changes the canonical interpretation. The
strongest deployed-model result is now a bounded positive: canonical segment
interfaces are readable by the pretrained backbone at the verified serving
regime, with language-specific costs and no stopping/duration failure; table
training adds little globally but repairs specific compact-interface losses.
P4 local-contrast is a valid negative for preservation at its tested strength,
while acquisition of a new contrast remains untested. The old P5a probe
numbers and C24 attention interpretation are withdrawn because their
measurements were invalid. The campaign therefore returns to acquisition and
composition under explicit R0–R4 recovery contracts rather than treating
earlier starved or mis-measured negatives as architectural conclusions.

Evidence labels used here: `PASS` means the implementation/data contract was
verified; `EXPLORATORY` means the mechanism ran or a proxy moved; `NEGATIVE`
means the stated hypothesis failed under its controls; `INCONCLUSIVE` means
measurement or generalization prevents a decision; `NOT PROMOTED` means no
release-quality phonetic claim is justified.

## Retrospective audit reconciliation — 2026-11-30

- **P1 / canonical interface:** recovered recognition is valid per language.
  The no-training compact interface costs paired PER `+0.010` Spanish,
  `+0.036` Italian and `+0.024` Dutch, with unchanged lengths and no caps;
  Portuguese remains evaluator-invalid. Training is not a global improvement,
  but phone-level analysis recovers Dutch `e`/`o` deletion and Italian `r`
  costs: 1000-step table training reduces the Dutch `e` excess from about
  `.434` to `.176` and removes `o` from the flagged list. Original-ID
  retention remains intact. This is bounded interface evidence, not phonetic
  acquisition or universal transfer.
- **P4 / local contrast:** Spanish cells are valid and local contrast harms
  preservation: paired PER deltas are `+0.146` seen-word, `+0.064` novel-word
  and `+0.108` twin, while replay is neutral. The recognizer cannot measure
  tap/trill acquisition; the result must not be generalized beyond tested
  preservation. The 150 preserved WAVs remain available for calibrated
  acoustic analysis and listening.
- **Withdrawals:** D06, `FABLE-P5A-MLS-GPU-layer-probe`, the sample-size
  reconciliation, P5b's layer-14 analogy and C24's target-attention claim are
  invalid. The corrected P5a 300-row result passes built-in noise and
  derangement nulls: embedding/layers 0–2 are at chance, structure rises at
  layers 3–8 and plateaus thereafter. It is linear feature-organisation
  evidence only. The required follow-up is a 1000-row, five-shuffle replication
  with the built-in nulls.
- **Measurement contract:** use corrected recognition reaggregation with
  language and contrast validity split; recover Omni WER/CER from existing
  audio without generation reruns; use calibrated acoustics and blinded
  listening for Italian length and Spanish tap/trill. A single failed language
  or contrast cell no longer voids the entire run.
- **Reference regime:** the explicit serving contract and verification source
  are in `artifacts/campaign_20261130/serving_reference.json`. It is the
  effective configuration read from the completed P1 result, not a silent
  assumption from `model.yaml`.

## Immutable foundation and operational evidence

- Mixed23 `v3-wip` loads with the official Pocket-TTS implementation. The
  model has 24 transformer layers, 1024-dimensional text conditioning, a
  4007-row lookup table and 24 kHz Mimi inference. The official LSD flow/EOS
  objective completed a real-WAV forward/backward/AdamW smoke on Vast; this
  proves lifecycle compatibility, not adaptation success.
- Direct IPA generation succeeded for 60/60 Vast probes. `r` and `ɾ` have
  distinct final tokenizer pieces, so their representation is not simply
  conflated. Matched carriers can differ acoustically, but Spanish `perro` /
  `pero` and word-level trill evidence were seed/voice dependent. Existing
  ability to distinguish symbols is not verified trill realization.
- Zero-delta post-lookup steering is bitwise equal to baseline. Nonzero local
  steering, language-specific residuals, shared residuals and prefill/F4
  interventions alter selected trajectories and can be isolated from negative
  controls. Random matched-norm directions often alter outputs similarly;
  causal influence is not intended phonetic control.
- The continuous worker infrastructure is operational. It is not scientific
  evidence and must not be used to promote a result automatically.

## Legacy phases 1–4: representation, residuals and local supervision

- FLEURS Spanish/Italian selection produced 293 extracted WAVs: 212 train, 41
  dev and 40 test, with speaker-hash separation. IPA came from eSpeak-ng and
  was not independent acoustic ground truth. The initial fixed 1.5 s prompt
  overlapped targets; the integrity rerun used independent same-speaker prompts
  where possible and logged fallback cases.
- A frozen 1,024-parameter Spanish residual and a mixed ES+IT residual both
  trained through the official full-utterance objective. Gradients reached the
  residual and longer/LR sweeps grew its norm, so “no learning signal” is
  rejected. Held-out loss changes were only a few `1e-6`; neither pack proved
  phonetic improvement. Donor-only Spanish routing changed Italian `r` while
  retaining an Italian `ɾ` negative control, which proves selective influence,
  not acoustic transfer.
- PanPhon covered observed base symbols but did not encode required modifiers;
  importantly, it gives the same generic feature vector to tap and trill. A
  UPB representation needs explicit manner/capability, quantity and language
  realization channels in addition to generic articulatory features.
- Mimi is 24 kHz, 12.5 Hz latent rate, 32-dimensional. The corrected codec
  oracle ran after fixing 16 kHz FLEURS conversion and decoder internal-step
  sizing. SNR was 4.1–10.9 dB on eight ES/IT examples: integration passed, but
  no phone-level contrast was certified. Word timestamps from
  whisper-timestamped were useful only as conservative bands, not phone spans.
- Local flow weighting preserved valid-frame masking and EOS, normalized by
  total frame weight, and had disabled-weight loss delta `0.0`; gradients were
  real. A two-example Italian word-band pilot amplified gradients ~3.4x but
  produced unstable `+0.72 s`/`-2.00 s` free-running changes. Local gradient
  amplification is not a learned gemination result.

## Legacy phases 5–7: independent data, learnability and dynamic control

- DoReCo Southern English provided independently annotated `i:`/`I` phone
  spans (197 clips, speaker-disjoint `kent02`/`kent03`, 199 long and 402 short
  targets). Real duration separated (calibration d-prime about `0.60`), and
  Mimi reconstructions retained signal (mean SNR 5.70 dB, correlation 0.786).
  A 71.8% latent probe for /iː/ vs /ɪ/ is confounded by vowel identity and
  therefore is not a duration-only result.
- Beja same-base `a`/`a:` was a stronger calibration: 578 clips and 400
  balanced codec targets, real means about 67 ms vs 144 ms, d-prime `1.55`,
  Mimi correlation `.874`. This establishes a measurable real/codec quantity
  contrast, not current Mixed23 competence.
- Frozen 1K residual with exact spans, flow-side rank-8 LoRA and late text LoRA
  all produced real updates, but no stable free-running quantity improvement.
  LoRA paths had global duration effects. The disposable full-model diagnostic
  overfit teacher-forced loss (train flow improved) while held-out loss rose
  and free-running `a`/`a:` separation failed. Therefore the backbone/LSD
  combination has not been proven intrinsically incapable; the objective and
  free-running supervision remain unresolved.
- Per-frame dynamic flow injection has causal zero parity and can change
  generated trajectories. A causal controller using real Mimi history had
  partial speaker-held-out state prediction, but a real-to-generated domain
  gap. Oracle schedules changed duration/EOS and did not demonstrate intended
  phonetic realization. Oracle timestamps must remain diagnostic only.
- Hidden transformer-state probes fit training speakers but failed to transfer
  cleanly to held-out speakers. This does not prove hidden states lack phonetic
  information; it rejects the current probe as a robust controller source.

## Legacy phases 8–9: best candidate and failure of preservation

- A 663K-parameter mini acoustic laboratory showed a small factorized advantage
  over atomic conditioning on held-out Beja latent prediction (`0.987` vs
  `1.001` target MSE), but it was not Pocket free-running audio control.
- Explicit text-derived frame timeline conditioning in Pocket was causal at
  inference and used exact DoReCo spans only for training. On 64 matched
  generated outputs (four contexts, two prompts, four seeds), baseline CTC
  pairwise correctness was `0.594` short / `0.281` long; atomic timeline was
  `0.813` / `0.438`, factorized `0.719` / `0.469`. The atomic paired margin
  delta was `+0.0065` with a bootstrap interval containing zero; duration side
  effects remained. This is the best exploratory signal, not a promotion.
- The XLSR espeak CTC evaluator separates real Beja classes directionally and
  survives Mimi reconstruction, but class overlap and duration interpretation
  remain limitations. Allosaurus calibration on 169 annotated targets yielded
  duration AUC `0.523`; it is operational but not a promotion evaluator.
- Phase 9 added residual-norm preservation (`500` updates, gain `.1`). It did
  not reduce side effects: duration changed in 17/32 atomic and 20/32
  factorized cases, with factorized maximum change `1.6 s`; paired margins were
  near baseline. Reject this regularizer as the solution.

## Distributed matched controls

- Worker A A01/A02 EOS-aware and EOS-preservation controls shortened or drifted
  both classes. A03 flow-only, A04 neighbor-context, A06 post-`cond_embed`
  hidden injection and A07 causal recurrent controller all altered trajectories
  but failed stable short/long ordering. The failures reject “EOS loss alone”,
  “wrong injection point only”, and “small causal memory alone” as sufficient.
- Worker B B01 2x2 atomic/factorized × speaker-conditioned/unconditioned showed
  lower latent error with explicit speaker conditioning, but all decoded short
  and long controls were `1.44 s`. B06 train-AA/test-ZH worsened target MSE to
  about `1.039`/`1.034`, confirming speaker variation as a major confound.
- B03 held-out previous-`h` context reduced global latent MSE (`.616`) but
  worsened target MSE (`.748` vs `.702`); no compositional transfer claim.
- B07 CTC Spanish `r`/`ɾ` exact-frame AUC `.75` fell to `.639` in a local window;
  83.3% of spans were one frame and labels came from forced alignment. B08
  found all six Italian quantity spans were one frame. Neither is a reliable
  generated-speech promotion evaluator.
- B09 Allosaurus executed but duration AUC `.523`; B10/B11 counterfactual and
  waveform evaluator runs are `INCONCLUSIVE`, useful as calibration diagnostics
  only.

## Autonomous campaign 2026-11-30: evaluator gate

- C01 reproduced the waveform evaluator on 1,497 annotated Beja quantity
  occurrences. The best pooled feature was spectral centroid (AUC `.622`),
  but speaker-disjoint classifiers were weak at 120/180/240 ms windows:
  `0.529/0.518`, `0.540/0.524` and `0.555/0.535` for AA-trained/ZH-tested and
  ZH-trained/AA-tested directions. This is evaluator evidence, not model
  evidence.
- C02 measured 104 local counterfactual pairs without failures. Local and
  global stretch produced nearly identical median periodicity deltas
  (`-0.187` and `-0.193`) and spectral-centroid deltas (`-208.5` and
  `-208.5` Hz). The migrated metadata has no full phone spans, so the
  non-target-phone denominator was zero; this control is incomplete.
- C03 tested within-utterance speaker normalization using nearby waveform
  windows. Ratio features improved speaker-disjoint AUC to `.565` and `.586`
  with occurrence-level bootstrap 95% intervals `[.516,.616]` and
  `[.525,.642]`; utterance-grouped intervals widen to `[.508,.613]` and
  `[.530,.648]`. Delta features were below chance (`.458` and `.471`). The
  weak ratio signal is exploratory and does not meet the independent
  generated-speech milestone.
- C04 recovered the public DoReCo 2.0 CLDF phone tier and reran the same
  counterfactual battery with 104 target pairs and 104 non-target-phone pairs.
  All 578 exported rows and 1,497 target occurrences matched the recovered
  annotation exactly; the release added 7,980 phone spans, including 6,483
  non-target phones. Non-target stretching was null for periodicity and
  spectral centroid, while local target stretching changed both; however,
  local and global stretching remained nearly identical for those features
  (`-0.187` vs `-0.193` periodicity and `-208.5` vs `-208.5` Hz centroid).
  The measurement is sensitive to a waveform time-warp but does not establish
  target-span locality, so it remains a calibration control rather than a
  promotion gate.
- C05 held total waveform duration fixed while stretching the target or a
  later non-target phone. All 104 target edits had zero duration error; 99 had
  a matched non-target control. Target-centered active duration changed by a
  median `+10` ms versus `0` for the non-target control, periodicity by
  `-0.186` versus `0`, and spectral centroid by `-205.6` versus `0` Hz. This
  is the strongest locality positive control so far, but it is still a
  synthetic resampling diagnostic and cannot validate naturalness, a learned
  capability, or generated-speech localization.
- C06 independently audited the historical mini-lab decoded WAVs. At the
  expected target centers, short controls had zero active duration while long
  controls had `.145` s (atomic) and `.185` s (factorized); first-phone-
  neighborhood measurements were nearly unchanged, but the third-phone and
  trailing-context windows also changed. Because the short and long target
  centers differ and there is no natural/codec reference, this is a decoded
  diagnostic with placement/silence confounds, not evidence of learned local
  quantity realization or compositionality.
- C07 ran a held-out natural-speech composition probe over 3,388 measured vowel
  tokens. For each of `a/e/i/o/u`, all long tokens were withheld while short
  tokens remained available; an atomic base×quantity ridge model was compared
  with a shared factorized quantity model. The factorized model had lower
  held-out MSE for active duration on 4/5 vowels, but only 3/5 wins for
  periodicity and spectral centroid. Under the two speaker-disjoint directions
  for each holdout, the factorized model won only 4/10 active-duration
  comparisons and 5/10 for each periodicity and spectral centroid. This keeps
  factorized acquisition viable as a representation hypothesis, while
  providing no robust speaker-independent, decoded, or free-running
  compositional evidence.
- C08 compared C05 edits with natural short/long distributions. For short
  targets, duration proximity to natural long vowels improved (KS `.161` to
  `.076`), but periodicity diverged (`.165` to `.483`) and spectral centroid
  diverged (`.174` to `.633`). Long targets were pushed farther from the
  natural long distribution. The resampling intervention is therefore useful
  for evaluator sensitivity, but is not validated controlled supervision.
- C09 repeated the duration-neutral battery with pitch-preserving Rubber Band
  edits. All 104 target edits and 99 non-target controls preserved total
  duration exactly; non-duration shifts were modest. However, short-target
  active-duration proximity to natural long speech barely changed (KS `.161`
  to `.157`), while long-target transformed active duration fell from median
  `.1475` to `.1075` s. This is a better-behaved waveform edit than C05, but
  it still fails as a validated quantity intervention or training signal.
- C10 independently audited the preserved Phase 9 decoded battery: all 32
  atomic/factorized matched conditions and all 96 WAVs were complete. At the
  planned target centers, target active-duration deltas had median `0` for
  both arms and both quantity cases; periodicity and spectral-centroid medians
  were only small (within about `.01` and `12` Hz respectively). Target-window
  waveform L1 changed modestly (`.003`–`.024` median), but third-context L1 was
  larger (`.038`–`.071`) while first-context L1 was about `1e-6`. The battery
  therefore shows decoded change without target-local selectivity, despite
  prior latent/trajectory changes.
- C11 generated a fresh paired quantity endpoint battery from the immutable
  Mixed23 snapshot: 64 decoded files, two public voice prompts, four contexts
  and four seeds, with the model and tokenizer hashes verified. The independent
  espeak CTC audit produced 64/64 forced alignments, but every requested target
  span occupied exactly one 20-ms frame. Its localizer gate therefore failed;
  whole-output duration had median long-minus-short delta `0` s and the CTC
  quantity margin was a nonlocal diagnostic only. The current endpoint does
  not supply a promotion-level generated-speech measurement, and no phonetic
  realization claim follows.
- C12 removed contextual localization by generating the quantity token in
  isolation: 32 files, 16 matched pairs, two public voices and eight seeds.
  The independent CTC long-minus-short posterior margin was positive in 15/16
  pairs (median `+0.363`), but CTC forced target occupancy changed by median
  `0` frames in every pair and whole-output duration changed by median `-80`
  ms (positive in only 3/16). This is evidence that the evaluator detects a
  token-level distinction, not evidence of acoustic quantity realization; EOS,
  extra-phone emissions and the absence of neighboring-content preservation
  keep it a ceiling diagnostic only.
- C13 calibrated that same CTC margin on all 1,497 independently annotated
  Beja target spans and matched Mimi reconstructions. Real-speech pooled AUC
  was `.718` with speaker-disjoint AUC `.720`/`.725`; codec pooled AUC was
  `.681` with speaker-disjoint AUC `.680`/`.710`, with no calibration failures.
  This validates a quantity-classification positive control, not a duration
  localizer: C11/C12 generated target spans remain one-frame or show no
  duration effect, so decoded locality and preservation are still open.
- C14 trained a temporal target-vowel localizer from current and neighboring
  CTC frames. Speaker-disjoint frame AUC was `.780/.816` on real speech and
  `.765/.806` on Mimi reconstructions, with no calibration failures. Applied
  without oracle centers to the 64 C11 files, it produced multiple
  vowel-like runs rather than one identifiable target: median total occupancy
  was 7 frames for short and 5 for long, while maximum run length was 4 for
  both. The localizer is calibrated in-domain but does not yet transfer to
  generated target identity or quantity.
- C15 applied a known one-frame Mimi duplication at a fixed early position and
  a matched later position to every C11 generated file. All 64 target and 64
  control decodes added exactly `80` ms; prefix MAE was `0` for both, while
  suffix-aligned MAE was `.00130` for target insertions versus `.00020` for
  controls. The generated waveform path therefore has a measurable local
  codec positive control. This validates acoustic sensitivity, not phonetic
  learning, target localization or free-running preservation.
- C16 applied the C14 temporal quantity localizer to both sides of the C15
  codec control. Calibration repeated with zero failures and all 128 generated
  files were scored, but the known-window overlap was `43/64` target versus
  `37/64` matched control; 31 pairs overlapped in both, 12 were target-only,
  and 6 were control-only. Median predicted occupancy was 14 versus 12 frames
  and median maximum run was 5 versus 5. Because a latent-frame duplication
  is not known to be a target-vowel edit, this is an inconclusive evaluator
  control rather than a localizer validation or phonetic result.
- C17 established a separate stop-voicing measurement from independently
  annotated DoReCo /t/ and /d/ spans. A fixed 24-ms center-window evaluator
  reached speaker-disjoint combined AUC `.875/.948` on real speech and
  `.883/.955` on Mimi reconstructions; 1,030 natural spans had no calibration
  failures. Applied to a fresh 64-file immutable-endpoint battery, the
  calibrated score favored requested /d/ over /t/ in 23/32 pairs (median
  `+0.126`), while left/right neighbor score deltas were near zero. Yet every
  generated target alignment occupied one CTC frame and whole-output /d/ minus
  /t/ duration was `-40` ms. This is an encouraging generated acoustic signal,
  but its transcript-forced one-frame localization and duration confound keep
  it exploratory rather than a verified local phonetic capability.
- C18 added generated specificity controls before treating C17 as voicing:
  non-stop `/a/` and `/n/` center windows had much higher median log energy
  (`-2.338` and `-2.051`) than `/t/` (`-4.321`) or `/d/` (`-3.359`), showing
  that the strongest feature is not stop-specific. A corrected canonical-IPA
  `/ɡ/` versus `/k/` matched control had only `+0.117` median log-energy and
  `+0.021` median periodicity for `/ɡ/` (positive in 17/32 and 16/32 pairs),
  with zero median duration difference. The C17 shift therefore remains a
  generated token/window signal with unresolved acoustic specificity; no
  cross-place compositional voicing claim follows.
- C19 ran a matched natural-speech composition probe over 1,444 stop spans
  (`t=702`, `d=328`, `k=265`, `ɡ=149`). Holding out `d` or `ɡ` while retaining
  the other place/voicing combinations, factorized place+voicing coding beat
  atomic phone coding in pooled MSE for all three features: held-out `d`
  log-energy/periodicity/low-ratio MSE `.488/.031/.033` versus
  `1.269/.038/.037`, and held-out `ɡ` `.433/.025/.029` versus
  `1.699/.051/.047`. Speaker-disjoint transfer was mixed, especially for
  log-energy, so this keeps factorization viable as a representation
  hypothesis but does not establish decoded or free-running composition.
- C20 performed a timestamp-free matched counterfactual locality audit on the
  32 generated `/t/-/d/` pairs using a 200-ms-banded DTW over normalized
  log-RMS, spectral centroid and zero-crossing features. Only `.247` of total
  pairwise distance fell in the best 120-ms window; the median difference peak
  was `.365` s from the post-hoc CTC target center, and only `25%` of peaks
  were within 120 ms. The generated `/d/-/t/` effect is therefore not shown to
  be target-local, despite the C17 center-window score shift.
- C21 trained a genuinely timestamp-free stop localizer on annotated natural
  and Mimi-reconstructed frames. Speaker-disjoint stop AUC was `.851/.878`
  real and `.854/.884` codec; /d/-/t/ AUC on stop frames was `.858/.927` real
  and `.852/.925` codec. On all 64 generated files it instead produced a
  median of four runs and selected the onset near `70` ms for both targets;
  only `2/32` target files per class were within 120 ms of the post-hoc CTC
  center. This rejects the current simple acoustic localizer as a generated
  domain solution despite strong natural/codec calibration.
- C22 tested a distinct vowel spectral-quality capability. Speaker-disjoint
  real/codec AUC was `.939/.988` and `.938/.988`; generated `/i/` beat `/a/`
  in `29/32` pairs (median score delta `+.918`) with zero median duration
  change. However, the timestamp-free matched-pair audit captured only `.221`
  of difference in the best 120-ms window, only `15.6%` of peaks were near the
  post-hoc target center, and neighboring spectral scores shifted. This is
  strong property discrimination without verified local realization.
- C23 captured the immutable Pocket flow hidden trajectory and EOS decisions
  for the 64 C22 generations without changing the model. Across 32 matched
  `/a/-/i/` pairs, the best normalized 10%-trajectory window contained only
  `.134` of hidden distance, the middle half contained `.576`, and the median
  divergence peak was at normalized frame `.645`. First-EOS medians were frame
  13 for `/a/` and 12 for `/i/`. The internal conditioning signal is therefore
  broad rather than a compact target-local state; this is architectural
  diagnosis, not acoustic phonetic evidence.
- C24 audited the immutable Pocket streaming KV cache by recomputing causal
  attention probabilities without changing the production attention output.
  Averaged across all 24 transformer layers on the same 64 C22 generations,
  requested-token attention was low (median mean mass `.00554` for `/a/` and
  `.00619` for `/i/`), peaked early at normalized frames `.243/.233`, and
  favored `/i/` in only 24/32 matched pairs. Simple text-token attention
  therefore does not supply a compact target-local generated-state alignment;
  this remains an internal diagnostic and not acoustic phonetic evidence.
- C25 ran matched native causal leave-one-token-out ablations on 16 records.
  Target-token ablation was only marginally more concentrated than left/right
  context ablations in hidden trajectories (best-10% fraction `.132` versus
  `.123/.129`) and sampled latents (`.172` versus `.155/.152`). Peaks remained
  broad (`.672` target versus `.742/.754` contexts), while EOS/frame counts
  changed, including one no-EOS baseline. This does not validate target-local
  generated-state alignment and supplies no acoustic claim.
- C26 trained a timestamp-free vowel localizer from speaker-disjoint natural
  and Mimi-reconstructed DoReCo frames. Vowel-quality AUC was positive
  (`.770-.817` real, `.779-.834` codec), but vowel-presence AUC was weak
  (`.634-.662` real, `.640-.661` codec). Applied without CTC or oracle spans to
  all 64 C22 files, the target score produced zero median thresholded frames.
  The evaluator therefore cannot validate generated local realization.
- C27 is the strongest new result, but is deliberately bounded to a miniature
  decoded laboratory. A 1200-step GRU predicts Mimi latents from explicit
  phone timelines while masking held-out `/d/` or `/ɡ/` during training. On
  matched decoded target/control timelines, the factorized place+voicing model
  produced positive target-minus-voiceless evaluator deltas in `91.5%/93.7%`
  of 142 `/d/-/t/` pairs across two seeds, with median deltas `.159/.143`;
  for 71 `/ɡ/-/k/` pairs it produced `84.5%/91.5%` positive pairs with median
  deltas `.219/.206`. Atomic controls had zero median deltas and only
  `40.8%-46.5%` positive pairs. The evaluator was independently calibrated on
  speaker-disjoint real and Mimi-reconstructed speech (real AUCs `.871-.941`
  for `/d/-/t/` and `.873-.935` for `/ɡ/-/k/`; codec AUCs `.881-.950` and
  `.925-.951`). Factorized decoding also reduced non-target stop-feature error
  versus codec reconstruction in all four runs. This supports reusable
  place/voicing composition in a decoded miniature model, not yet a UPB
  generator: the timeline is oracle-provided, preservation is sampled at
  annotated stop centers, and no free-running Pocket transfer was tested.
- C28 removed annotated acoustic timing from that miniature result. A duration
  GRU trained only on training phone sequences predicted test phone durations
  with MAE `34.9` ms for the `/d/` holdout and `34.2` ms for `/ɡ/`. Using those
  predicted spans, factorized target-versus-voiceless decoded deltas remained
  positive in `89.4%` of 142 `/d/-/t/` pairs (median `+.213`) and `87.3%` of
  71 `/ɡ/-/k/` pairs (median `+.291`); atomic controls had zero median deltas
  and near-chance positive fractions. This materially strengthens the decoded
  composition result, but the phoneme sequence is still supplied by the
  front-end and the lab is not Pocket's end-to-end free-running generator.
- C29 audited matched target/control waveforms from C28. Factorized changes
  were larger inside than outside an expanded target window, but outside MAE
  remained substantial: `/d/` `.0203` inside versus `.0146` outside and `/ɡ/`
  `.0392` versus `.0174`. The effect is therefore more target-focused than the
  atomic control, but full neighboring acoustic preservation is still open.
- C30 tested a minimal locality alternative: a framewise factorized MLP with no
  recurrent state, using C28's learned durations and the same 142 `/d/-/t/`
  pairs. The factorized effect remained strong (`+.270` median, `96.5%`
  positive), while outside-window waveform MAE fell to `.0092` versus `.0132`
  inside. The atomic control had zero median delta and zero outside MAE. This
  supports recurrent leakage as one contributor, but nonzero outside change
  remains and `/ɡ/` framewise validation is pending.

Artifacts are under `artifacts/campaign_20261130/`; C03 uses the committed
implementation `d645c29` in `scripts/relative_acoustic_evaluator.py`.

These runs eliminate “use the current fixed-window evaluator as a promotion
gate” and “nearby-window deltas automatically remove speaker variation.” The
ratio result keeps speaker-normalized acoustic contrasts viable, and C05
provides a duration-neutral synthetic locality control. A generated-speech
localizer, natural/codec calibration, and a matched decoded control without
timeline-position changes are still required. C07 does not remove those
requirements, and C08 rules out treating the current waveform edit as natural
training data. C09 does not rescue that supervision route.

## What is established versus open

Established: reproducible loader/training lifecycle; distinct IPA tokenization;
causal selective conditioning; frozen-backbone preservation of shared weights;
independent real/codec Beja quantity calibration; explicit timeline execution;
factorized mini-lab representation signal; persistent dual-DGX execution.

Not established: a verified Spanish trill, Italian gemination repair, a
speaker-independent reusable capability, a donor-only acoustic transfer, a
free-running controller without oracle dependence, or a release-ready UPB V3.

The current limiting evidence is not “the model cannot learn phonetics.” It is
the combination of weak generated-speech measurement, speaker/timing
confounds, whole-utterance/free-running objective mismatch and global EOS side
effects from local conditioning.

## Integrity reset and review reconciliation — 2026-11-30

The three independent reviews were read in full and checked against the
executable source, immutable hashes and remote runtime state. Their shared
conclusion is accepted as a reset of inference and supervision provenance, not
as a reason to erase the history.

### Verified implementation findings

- The historical guided serving decoder in
  `.work/wt-phon/hybrid/tts/phonemes/batch.py` uses a conditional and an
  unconditional prefix, `z_u + cfg * (z_c-z_u)`, temperature-derived random
  noise, latent feedback and an EOS countdown. Its defaults include CFG `2.0`,
  temperature `.3`, EOS `-1.0`, countdown `1` and a 5-second voice prompt.
- The UPB endpoint scripts call generic `TTSModel.generate_audio` and do not
  pass CFG, temperature, EOS threshold or noise settings. That path has no
  CFG operation, uses config/default temperature and EOS behavior, automatic
  text formatting unless overridden, and explicit `frames_after_eos=3` in the
  current endpoint scripts. The remote `hf_v3/model.yaml` is now verified:
  SHA `8de505b7…982c7bf`, float32 24-layer model, temperature `.3`,
  capitalization disabled, no EOS override (source default `-4.0`) and no CFG
  field. Endpoint manifests pin Pocket-TTS `4.0.1`, Python `3.10.0`, Torch
  `2.7.1`, `max_tokens=40`, `frames_after_eos=3`, `truncate=True`, and the
  two prompt-file hashes. The runtime source checkout has no Git metadata, so
  a source commit remains the only unresolved provenance field.
- The batch-one adaptation scripts audit as all-valid-mask paths. Since the
  generic EOS positive target is the first invalid frame, these paths do not
  supply mask-derived positive EOS supervision. The ordinary Phase 8
  conditioner explicitly zeros EOS loss. The explicit terminal-target script
  is a separate exception. This identifies a real training confound, but it
  does not prove that every frozen EOS head was changed; parameter gradients
  must be traced per arm.
- A07's training state is the noisy/interpolated flow objective state, and its
  inference controller receives a supplied phone sequence and synthetic
  duration timeline. It is timestamp-free only in the narrow sense that it
  does not receive annotated acoustic spans; it is not end-to-end phoneme
  discovery or generated-latent feedback.
- Phase 8 gives both atomic and factorized arms explicit quantity information
  and uses short/long synthetic evaluation plans that do not match the
  annotated Beja durations. Its signal is consequently a diagnostic of the
  miniature/conditioning implementation, not a clean factorization trial.

### Evidence classifications after the reset

- C24 remains a valid diagnostic of the original all-layer aggregate, but the
  current artifact averages 24 layers and all heads and does not preserve the
  per-head evidence needed for a sparse-head claim. Its temporal pattern is a
  candidate alignment signal, not proof of alignment or causal authority.
- C27 and C28 remain bounded decoded composition positives. C29 is a valid
  preservation failure. C30 is a valid `/d/` framewise locality ablation with
  the recorded `+.270` median and `96.5%` positive fraction, but it still has
  nonzero outside change, lacks `/ɡ/` validation and does not establish
  Pocket free-running or cross-language transfer.
- Earlier negative results are retained. Results dependent on generic
  inference, all-valid EOS supervision, synthetic timing, or weak generated
  localizers are marked as confounded or diagnostic where appropriate; they
  are not silently relabeled as invalid. Historical guided positives, Stage U,
  D1, real/Mimi controls and native listening evidence remain valid controls
  for R0/A.

### Operational consequence

Remote inspection via `ssh dgx` and `ssh dgx2` found both persistent UPB queue
workers alive, both GPUs at 0% utilization, and all configured queue entries
terminal. No duplicate job was launched. The next scientific action is the
CPU-side R0 provenance/contract harness, followed by the corrected-inference
matched matrix; GPU work resumes only after the external model configuration
and queue ledger are recorded.

## Cross-review v2 synthesis — 2026-11-30

The three follow-up reviews were read in full and reconciled with the
canonical documents. They do not justify another broad diagnostic campaign.
They converge on a compact decision block whose first question is whether the
guided Mixed23 teacher already exposes the needed contrasts.

### Accepted convergence

- Re-run the historical guided path on natural carriers before interpreting
  C11–C25. Keep unguided generic `TTSModel` and isolated/OOD strings only as
  explicit controls. Record CFG, temperature, EOS, prompt hashes, token
  limits, transcript/free-recognition output and listening artifacts.
- Treat the input unit and symbol meaning as the main architectural bottleneck
  hypothesis. Audit exact tokenizer coverage and prefix length first; compare
  existing pieces with compact segments. Do not expand every diacritic into a
  sequential token: simultaneous modifiers remain bundled, while sequential
  modifiers are a separate ablation around the 50-token limit.
- Test frontend relabelling, especially Spanish trill requested through an
  Italian-geminate spelling, but interpret success as accessible existing
  knowledge rather than proof of an independent motor primitive.
- Test negative phonetic CFG, deterministic paired-trajectory distance,
  validated best-of-N and on-policy D1-style distillation as conditional
  mechanisms. They require independent real-speech calibration, preservation
  and held-out controls.
- Extract attention per layer/head and include the upstream English 24-layer
  teacher. C24's all-head aggregate is a candidate signal only. Do not build
  runtime dwell steering or alignment-gated adapters until a held-out causal
  result justifies them.
- Preserve C28–C30 as bounded factorized-composition evidence. Their value is
  strongest as a design reference for matched atomic/factorized compact
  segments; they remain non-Pocket, front-end-phone supplied and incomplete on
  preservation.

### Rejected or deferred overstatements

- C24 does not establish sparse monotonic alignment heads.
- Guided contrast-bench rates do not establish every listed contrast; use the
  P4/STIT validated subset and class-blind instruments.
- The EOS defect is arm- and gradient-path-specific, not proof that every
  previous negative is invalid. E03 is an overfit diagnostic, not a clean
  free-running ceiling.
- The near-frozen text table is not proven orthogonal; it is a near-random,
  near-frozen key space. Replacing it has migration cost in lower layers.
- SPARC is deferred by default because its coverage and temporal resolution do
  not match all target contrasts. Use multilingual SSL or contrastive feature
  directions only after a representation probe demonstrates need.
- `E_lang` is an experimental realization/calibration channel, not a required
  permanent language identity. Compare no-language and dropout-conditioned
  arms; do not assume zero-shot behavior from dropout alone.

### Current decision

The next block is P0 CPU pre-check plus concurrent A1–A4/B1–B2, with a
12–18 aggregate GPU-hour envelope. Training begins only after those artifacts
select the input unit and serving regime. This preserves the universal
objective while preventing a new residual/controller or evaluator treadmill.

## Corrected-regime execution findings — 2026-11-30

- P0 found substantial length pressure: compact gesture lengths were longer at
  p90/p99 than the current Unigram audit (`158/301` vs `130/258` tokens), and
  zero-width-joiner/modifier byte fallback exists. This supports length-stratified
  migration and argues against blindly making every modifier sequential.
- A16 is the first complete corrected guided-vs-unguided artifact: 80 WAVs,
  two voices, ten cases and two seeds. Guided `cfg=2`, EOS `-1` produced
  maximum-length-without-EOS warnings in two cases. A18's independent greedy
  CTC readout found requested-symbol presence in `20%` guided versus `27.5%`
  unguided records and a `-1.2 s` median guided-minus-unguided duration. This
  is a decoder/EOS diagnostic, not a phonetic success or a reason to promote
  unguided inference.
- The matched configuration controls isolate a partial cause: A19 guided
  `cfg=1`, EOS `-1` reduced the duration gap to `-0.8 s` and raised free CTC
  target presence to `35%`; A20 guided `cfg=2`, EOS `-4` worsened the gap to
  `-1.36 s` and yielded `22.5%` target presence. The next serving baseline is
  therefore not selected by target presence alone; CFG/EOS, intelligibility,
  preservation and listening must be jointly audited.
- B18 is a complete 24-layer × 16-head guided attention artifact. Recurrent
  top-head identities occur across cases, but the target is a token-level span
  that can fuse a neighboring character, all-head target mass has median
  `.059`, one case reaches the 365-frame max without a stable endpoint, and no
  held-out language/context or causal intervention exists. It is a candidate
  alignment baseline only; no sparse-head or phonetic-alignment claim follows.

These findings supersede the earlier “workers idle / P0 pending” wording in
the handoff sections above. The next dependency is the separated CFG/EOS
matrix plus independent acoustic and native-listening validation, followed by
negative-CFG or Best-of-N only if the corrected regime is sufficiently stable.

## Historical serving and concurrent interface execution — 2026-11-30

- A23 is behavioral parity rather than parameter-matched harness reproduction:
  the original generic streaming call, immutable checkpoint/tokenizer, natural
  Italian carrier and paired seeds resolved to EOS `-4.0`, temperature `.3`,
  CFG `1`, default 50-token chunking, and 6.88/8.32 s outputs. This is a
  serving control, not phonetic realization evidence.
- A24 is the pending same-sampler `CFG=1/EOS=-4` cell. B19/B20 deliberately
  decouple interface learning from unresolved decoder/evaluator questions.
  B20 uses matched inputs and corrected terminal supervision; it remains
  teacher-forced until free-running acoustic and preservation tests are run.

The next execution corrected the B20 interpretation. B24/B26 did not migrate
the interface: they added residual rows over original tokenizer offsets. B30
bundles simultaneous phonetic segments and trains matched atomic/factorized
tables (plus a selective lower-layer arm), with exact serialized vocabularies
and contract tests. Its factorized dev loss improvement is a valid optimization
diagnostic, but no phonetic or deployment claim follows until B31 and held-out
acoustic/preservation checks. B28 and A25 are preserved as implementation
failures; B30 and A26 are their corrected continuations.

B31 is the first free-running evidence from the true segment interface: all
72 records were generated, but atomic and factorized adapters expanded output
duration substantially (median 21.44 s and 18.88 s versus 3.52 s baseline).
This fails the current stability/preservation gate and makes the teacher-forced
B30 loss improvement non-promotable. B32 and A27 are being run only as
independent transcript diagnostics; CTC occupancy is not a duration measure.

### Fable B24/B25 implementation review — verified 2026-11-30

The central verdict is confirmed. B24 was not an interface migration: its
token ids, sequence length and backbone reader remained unchanged, so its
teacher-forced objective could not test re-keying acoustic knowledge to phone
segments. B25/B26 inherited that confound. The verified defects include
multi-phone span features, unmatched language features, noisy unseeded dev
comparisons, one-seed free-running evaluation and a guided CFG/EOS regime
stored under a misleading label. B24/B25/B26/B27 are reclassified as
implementation smoke or diagnostic artifacts, not scientific positives or
negatives.

The mixed-segmentation + frozen-teacher correction is implemented in
`scripts/mixed_segmentation.py` and
`scripts/train_mixed_segmentation_distill.py`. The teacher receives exact
original Unigram ids; the student receives stochastic word-level mixed ids,
with compact rows allocated and serialized when native rows are missing. The
student text embedding is trainable, prompts are independent same-speaker
utterances when possible, and target duration/EOS handling is explicit.
B37 is the first execution of this corrected hypothesis.

## UPB-native controllability and donor access — 2026-12-06

The complete native checkpoint contract is now verified: the corrected
evaluator loads the full acoustic `flow_lm` state and UPB encoder. C 2K/4K/8K
and reduced-LR 4K inference panels are operationally valid, but feature
intervention duration changes are weak and not evidence of acoustic phonetic
control. Existing calibrated probes give a more informative mixed result:
Tamil `/ɖ|d/` is measurable on real speech (held-out AUC .999), yet C is
better on seen words and worse on the small novel-word subset than B. Kabyle
`/ðˤ|ð/` has validated position cells but no consistent true/null/wrong
generated separation. The result is INCONCLUSIVE, not a negative result for
the architecture.

The current fixed CPE schema supports `cs,en,hi,it,sw,xh,yo` only. Adding
Tamil or Kabyle requires a stable row/schema extension that preserves
checkpoint, optimizer and inference parity; donor source/license binding and
speaker/lexical disjointness are also still required. This is a bounded
implementation gate, not a global research stop.

## 2026-12-10 — corrected trainer (revision 3), bridge stage
Evidence: `reviews/20261209_r9_recovery/ACQ_READOUT.md` 14:55 and 15:25; audit `reviews/20261210_neon_r3_audit/`.
One training run per arm; intervals are paired bootstraps over the evaluation panel.
- MEASURED: with the corrected trainer (fixed loss weight, corrected twin margin) the Kabyle q acquisition of the
  historical A4K recipe is reproduced: recall .62 / false alarm .00 against .60 / .00 (paired +.03 [−.11, +.16]).
- MEASURED: the fixed loss weight alone changes no readout of a replay-only continuation at 1,000 steps (every
  paired interval contains 0); it lowers the share of clipped backbone steps from about 30 % to 4-8 %.
- OBSERVED, NOT ESTABLISHED: the corrected donor arm has better preservation (−.027 [−.054, −.005]) and fewer frame
  caps (30 → 5 of 551) than the historical one, and costs no measurable preservation over its own replay-only
  control. Not attributable to the fixed weight; margin correction or run-to-run variation: second seed running.
- MEASURED: the EMA readout of the corrected donor arm keeps q on host text with host voices (+.25, n 32) at the
  parent's preservation; the revision-2 EMA readout did not (+.03).
- METHOD: resume of the trainer is bit-exact on the CPU, including after real kills (mid-run, step 0, last
  checkpoint); GPU resume differences are within the spread of identical runs. Consistent with CUDA
  nondeterminism; a GPU-only restoration defect is not excluded.
- NEGATIVE (one path, one seed): weight interpolation parent → A4K offers no intermediate point with acquisition.

## 2026-12-11 — campaign R10, night of 2026-12-10 (report: reviews/20261211_morning/report)

- MEASURED, REPLICATED (3 seeds flat; hybrid; shuffled): acquisition of Kabyle q and zˤ in 1,000 steps against matched
  replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall).
- MEASURED: the shuffled-feature encoder acquires seen segments too. Acquisition alone is not evidence of structure.
- MEASURED, ONE SEED (hypothesis: composition): with zˤ held out of acquisition, the hybrid arm realises it on the
  replacement panel (150 tokens, 122 speakers): recall 0.73 [0.66, 0.80], false alarm 0.04, AUC 0.95; flat 0.20, shuffled
  0.22 (hybrid − shuffled +0.51 [0.42, 0.59]); holds in sentences with no other emphatic. Not shown: consonant identity,
  absence of acoustic exposure, replication, mechanism. Atomic control: see STATE (pending at the time of writing).
- MEASURED: parents do not discriminate zˤ from z (recall ≈ false alarm): parent "recall" is probe bias, not knowledge.
- MEASURED: cross-voice reuse of q is partial (0.61–0.79 under Kabyle voices, 0.26–0.47 under host voices) in every arm,
  including donor voice dropout and consistency.
- MEASURED: preservation deltas −0.02 … +0.03 with intervals mostly containing zero: no equivalence claim.
- MEASURED: stopping regression (up to 114 of 551 at the frame cap) is in replay-only controls too, varies with seed and
  raw / EMA, and is mostly complete content + non-speech tail; EOS logit peaks below threshold. Threshold −3: caps 36 → 10 of
  188 without measured truncation. HYPOTHESIS: head calibration after backbone training (D1-style refit indicated).
- NEGATIVE (genuine): symmetric margin (q −0.33 [−0.47, −0.22]); head-only and body-only scopes worse than joint.
- NO DIFFERENCE SHOWN (insufficient power, not absence): anchor, history noise, consistency, voice dropouts, 2,000 steps.
- WITHDRAWN: "the hybrid arm acquires less q (0.38–0.42)" was measured on the revision-2 trainer (unsynchronised twin
  dropout); on revision 3 the hybrid arm reaches 0.73.
