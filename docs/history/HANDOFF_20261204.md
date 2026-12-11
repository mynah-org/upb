# UPB research handoff (written 2026-12-04 ≈07:30 UTC by the coordinator; for the next coordinator session)

> **2026-12-11 — read first:** `STATE.md` (top entry), the report `reviews/20261211_morning/report/UPB_REPORT_20261209_11.pdf`,
> `reviews/20261211_morning/LEDGER_RECONCILIATION.md` and `NEXT_STAGE_PLAN.md`. The single-seed hybrid held-out result is a
> hypothesis to replicate, not an established finding. No training is queued; a new GPU authorisation is needed.

> **2026-12-10 — audited code: reload the audit ledger before anything else.** The revision-3 trainer, its
> preflight, launcher, queue and readout tools are governed by `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`
> (machine-readable `AUDIT_LEDGER.json`, source `build_ledger.py`). The bridge (`R10d-*` on worker 1) is queued
> HELD and starts only when `experiments/r9/v3/audit_ledger.py gate … R10_RELEASE --evidence-root` is COMPLETE on
> the worker, then `experiments/r9/qrelease.py`. Rules: `AGENTS.md`, "Audit ledger and release gates".

## Continuous-research boundary — 2026-12-05

The maintenance/publication phase is closed. New work uses the existing queue
workers and ledger; it does not start another consolidation or inventory phase.
The canonical serving source is `mynah-s2s` `main` at
`8b6cc4b959bde7f1379857ebf8abd8c00ae51ba2`. A versioned copy is staged on both
DGXs as `source-baselines/mynah-s2s-8b6cc4b`; the historical
`mynah-s2s-c6b6f4b` copy remains immutable for running and historical jobs.
The four pinned runtime hashes (`ipa_words.py`, phoneme frontend, SW table and
AM table) are unchanged between the two copies. STIT remains pinned to
`986d85379f77aab498ef5d83f3a22edce0c46ca2` until a reviewed STIT change is
made and admitted at a safe job boundary.

Admission for every new meaningful experiment records actual imports and file
hashes, parent model/checkpoint, tokenizer, feature schema, G2P and manifest
identities, configuration, evaluator calibration and raw artifacts. Existing
jobs retain their original lineage; a corrected reading is appended rather
than replacing its historical verdict. Scientific, engineering and release
conclusions remain separate. Missing evaluator coverage is never a PASS and
does not block an unrelated eligible queue entry.

You continue as the autonomous researcher of this campaign, not as a queue operator. Read this file, then the section
"Night of 2026-12-03 → 04" to the end of `NEXT.md` (dated results, in order), then `PLAN.md` (top block), the two playbooks
(`ACQUISITION_PLAYBOOK.md`, `EOS_PLAYBOOK.md`) and the agent reports in `overnight/`. Chat with the owner in Italian;
files, code, commits in English.

## Owner directives 2026-12-04 afternoon (binding)

- GO: Arabic donor corpus search and preparation on worker A, with STIT verification of licence, speaker diversity,
  audio quality, actual phonetic realisations and label accuracy BEFORE any training (agent report
  `overnight/arabic_donor.md`).
- Build the six-layer donor atlas (theory / labels+exposure / acoustically verified in real recordings / demonstrated
  by the backbone / encoder accessibility / cross-lingual reuse) → `DONOR_ATLAS.md`, builder in
  `regression/donor_atlas/` on worker B.
- Design a bounded causal pilot: conventional vs phonetic-coverage-optimised selection at matched language count,
  unique hours, exposure, initialisation and compute → `PILOT_COVERAGE_VS_CONVENTIONAL.md`.
- First focused redundancy test = U7 with THREE matched arms: Kabyle-only / Kabyle+Arabic / Kabyle with more speakers
  (speaker-diversity control at equal marked tokens and steps, so language diversity is not confused with speaker
  count or more data).
- Continue H1KV-x (U1) and the voice decomposition (U2); work through the remaining high-value Neon / DeepSeek / Fable
  ideas (U3 held-out feature, U5 shared-symbol + clean K2, E7 delta merge) without assuming the architecture or recipe is
  final (agent report `overnight/dgx1_u2_u3_u5.md`).
- Worker A progressively becomes the universal-backbone research track; worker B stays on stabilisation, cumulative
  acquisition and the integrated post-release candidate. **The tracks are independent: an INCONCLUSIVE deployment gate on
  worker B never blocks exploratory research on worker A.**
- Every result is reported in three separate conclusions: **scientific** (what we learned, with uncertainty),
  **engineering** (what works / is usable), **release-readiness** (frozen gates; unchanged thresholds).

## Independent scientific co-research protocol (owner, 2026-12-04; binding)

The coordinator runs operations, but scientific interpretation and research-direction decisions must not rest on one
model. Use Codex Sol (`codex exec -m gpt-6.2-sol -c model_reasoning_effort=xhigh`, sandbox workspace-write with
`-c sandbox_workspace_write.network_access=false`, working dir = its own review dir; launcher `scripts/sol_coreview.sh`)
as an independent CO-RESEARCHER, not a code critic.
- **Trigger a focused review when:** an important hypothesis appears to fail; several alternative implementations fail;
  results contradict earlier findings; the coordinator proposes abandoning a direction; before committing substantial
  GPU time (≳ 4 GPU-h) to a new strategy; after a meaningful block of experiments completes.
- **Input = an incremental evidence snapshot**: the relevant result files, code, pre-registrations and earlier proposals
  for the question at hand (`reviews/<date>_<topic>/evidence/`), never the whole repository again. Ask open questions:
  alternative causal explanations, overlooked mechanisms, creative directions, highest-information experiments. Do NOT
  pass the coordinator's interpretation or preferred solution as the frame.
- **Afterwards:** write a cross-review (agree / disagree / verified by re-reading the numbers), then execute the justified
  follow-ups autonomously within budgets and gates.
- **Never abandon a major UPB direction on the coordinator's own reading** of failed or inconclusive experiments: a
  negative result must narrow the hypothesis space; get Sol's independent reading first.
- Standing research priority: voice-independent phonetic acquisition through fundamentally different mechanisms
  (alternative voice representations, conditioning disentanglement, latent interventions, multi-donor acquisition,
  compositional training).
- **Astra** (`gpt-6.2-astra`) only for particularly difficult unresolved scientific questions needing deeper reasoning,
  with a compact dossier and focused questions — never a broad repository review.
- Rigor, bounded budgets, immutable baselines and the frozen deployment gates are unchanged.

## Research operating principle (owner, 2026-12-04, binding)
Be a constructive researcher: a failed implementation is not a failed hypothesis; INCONCLUSIVE is not negative; a
limitation under one architecture / objective / data / conditioning is not intrinsic; a gate FAIL does not erase a
demonstrated scientific improvement; evaluator gaps call for better measurement (real-speech calibration, independent
acoustics, listening packs), not for stopping. After a failure: what failed vs what remains supported → causal mechanism
→ CHANGE THE MECHANISM (not minor parameters) → recover untested review ideas → run the highest-information bounded
follow-up now → keep partial gains and combine them. Do not conclude the universal backbone is infeasible from
experiments not designed to test it. Gates, baselines and release restrictions stay frozen.
Queues: worker A main + lane 2 (dgx1b); worker B main + lane 2 (dgx2b, created 2026-12-04 12:21 CET, `/tmp/lane2b.sh`).

## 2026-12-04 midday update (READ FIRST; supersedes conflicting lines below)

An independent review (Codex, gpt-6.2-sol, network-off sandbox) and a parallel independent Opus review were run on the
full history; the coordinator cross-checked them. Files: `reviews/20261204/{sol,opus}/`, `reviews/20261204/CROSS_REVIEW.md`.
New top-level documents: `CURRENT_STATUS.md` (what works / gate-only / unresolved), `IDEA_INVENTORY.md` (all Neon /
DeepSeek / Fable / campaign ideas with status), `INTEGRATION_PLAN.md` (worker B track), `UNIVERSAL_BACKBONE_ROADMAP.md`
(worker A track, experiments U1–U8, atlas, donors). Corrections to statements below:
- Corrected replay is ONE cause of the damage, not the whole story: corrected replay-only still FAILS empties (Tamil
  1500 +.106; Kabyle 4000 +.132) and content (Kabyle 4000 +.068). Replay-only is not a harmless control.
- H1: the binding is carried by the VOICE prompt (tag effect 0), and sits in the adapted backbone (table = encoder).
  H1KV floor control (`regression/reuse_h1kv/`, `regression/night/H1KV.txt` on worker A): DID vs floor +.184
  [−.026, .385] → INCONCLUSIVE (pre-registered); floor hit AND false alarm both rise with a Kabyle voice → the probes are
  voice-biased; host-voice cells are evaluator-limited. Next: U1 (H1KV-x, more items), U2 (prompt decomposition).
- KR4 "ACCESS_RESTORED" is not evidence of composition (realignment rows contained the tested phones); Q5 = U3 open.
- K2 "language prior overrides the symbol" used window-of-unedited-recording prompts → invalid methodology; re-run clean.
- "Phonetic variety over language count" has never been tested; label inventory ≠ capability (Mixed23 q = 96 % Korean
  labels with uvular posterior .0024).
Tracks: worker A = universal backbone research (roadmap U1→U8); worker B = stabilisation / integration (finish PX →
CUM3, then INTEGRATION_PLAN steps 1–4).

## 0. Rules that do not change

- Immutable baselines: Mixed23 (`hf_v3`, sha `08d0698a…`) and the released UPB-23 bundles are never modified. Every
  checkpoint, delta, head and result is preserved (never `rm` under results; move aside). New work goes to new directories.
- No new public model/checkpoint release or change to published weights. The
  reviewed code and model-card publication is complete; future experimental
  pushes of `mynah-s2s` or HF artifacts still require the owner's explicit GO.
  Exception already granted: fast-forward pushes to `mynah-stit` `main` after
  review (tests, private grep, clean commit messages; never force). Commits:
  English, imperative, no AI / session references, no `--author`.
- Gates: the full adaptation gate `regression/adapt_gate.py` on worker B has a FROZEN rule (sha dd3d752c). Never change
  thresholds, never relabel INCONCLUSIVE as PASS. New rules = new file + new hash + pre-registration before data.
  Every PASS carries `leakage_evaluator_uncalibrated` and `contrast_original_languages_not_measured`.
- Evaluator limits (always state them): the phone recogniser is calibrated for cs, de, en, es, fr, it only (content) —
  other languages are exploratory and never decide; leak detectors are lower bounds; probes are validated only on their own
  language's speech (Tamil, Kabyle); nothing has been listened to. Low power ≠ failure: add independent items before training.
- Machines: GPU only through the queues; CPU via `~/fable-upb-staging/cpu.sh script.py args`; no torch / data / audio on the
  Mac; never kill by pattern; no busy polling (one waiter ≥ 5 min, or none: the queues are durable). Use Opus subagents for
  bounded engineering with written briefs (see the briefs' structure in this session); reports go to `overnight/`.
- STIT first: before writing a diagnostic, `stit capabilities --search …`; every new defect becomes a STIT case.

## 1. Infrastructure

- Workers: A = `ssh dgx`, B = `ssh dgx2`. Queues under
  `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/`: `persistent_dgx1.json` (A main lane),
  `persistent_dgx1b.json` (A lane 2, tmux `upb-queue-dgx1b`, `/tmp/lane2.sh`, 3 × 8 h from 2026-12-03 21:28 local),
  `persistent_dgx2.json` (B). Keepers `upb-queue-dgx{1,2}-keep` restart the main workers after each 8 h limit (5 times; B
  used one restart at 03:49 CET). If a lane has PENDING eligible jobs and no worker process, restart the worker in tmux with
  the same arguments (`ps`/`/tmp/keep_*.log` show them).
- Status: `python3 /tmp/st.py 1|2`; append: `python3 /tmp/qadd.py QUEUE.json < entries.json` (write JSON with python).
  Worker semantics: status PASS only if results.json `status` ∈ entry `pass_statuses`; FAIL only if ∈ `fail_statuses`;
  rc ≠ 0 → FAILED; otherwise INCONCLUSIVE; a dependent runs only if every dependency status ∈ its
  `allow_dependency_status`; first eligible PENDING entry in file order runs. No OR-dependencies (use selector jobs).
  Known traps: an entry waiting for `COMPLETE` never runs unless the dependency declares it in `pass_statuses`;
  `jobs/common.sh` sets `RUNS` to the most recently modified lane — pin it in new scripts; give generous `timeout_s` when
  two lanes share the GPU.
- Results of automatic scoring: `~/fable-upb-staging/regression/night/` on each worker. `bash scripts/morning.sh` (Mac,
  `research/upb`) prints queues and gates. Ledger: `scripts/sync_ledger.py` (not rerun since 2026-12-03 evening — do it).

## 2. What is established (probe / recogniser evidence, no listening)

1. **Prompt-target contract.** Replay rows whose prompt is the target file damaged other languages (+.068 adapter, +.225
   replay-only); with corrected rows (prompt = start, target = rest) −.021 and +.007. 60 % of historical rows had overlapping
   conditioning, incl. the released UPB-23 training and 77 evaluations; matched clean retrain: no measurable conditioning
   effect on calibrated languages (clean − overlap-control −.005 [−.013, +.004]); the clean manifest loses hours (rw −74 %)
   and gets worse there → UPB-23 stays; fix the builder. Recovered evaluations: no conclusion reversed, many LOW_POWER.
2. **Acquisition is cheap and specific.** Tamil adapter (712 GPU-s for 1500 steps): ɻ .11 → .81, ɖ / ʈ → ~.9. Kabyle adapter
   (1,746 GPU-s, 6.6 h unique audio): ħ .37 → .98, q .16 → .72, zˤ / ðˤ → .95. Table-only (frozen backbone) cannot do it for
   Kabyle and is 6× costlier and weaker for Tamil ɻ.
3. **Acquisition ≠ access.** On an adapted backbone the released feature encoder cannot reach the new phones (Tamil ɻ .18;
   Kabyle ðˤ .00, zˤ .00, q .23); 800 realignment steps (~16 min) restore access (ɻ .92; ðˤ .96, zˤ .96, q .78, ħ .99),
   controls without the language's rows do not; other languages preserved (−.007 [−.025, +.011]). The encoder's
   `pharyngealized` / `place_pharyngeal` feature columns were never trained in UPB-23.
4. **Side effects found by the full gate.** Kabyle K1: plain h pulled towards ħ (.40 → .63) — in the backbone; balancing h
   exposure ×3 (K2) removes the drift (.375) but the gate is LOW_POWER; contrastive margin arm (KC) pending. Tamil: 1–2-frame
   empty outputs on short items after adaptation = REAL_EFFECT (EOS head frozen, adapters shift its inputs; logit spike at
   frames 1–2); suppression test recovered 5 / 8 (INCONCLUSIVE by its own rule); head-refit candidate pending.
5. **Generation robustness (Mixed23 / UPB-23 as released).** Served setting: first phone wrong .52 / .44; two-branch text
   guidance `tv` (z_voice + s (z_text+voice − z_voice), s = 3) .21 / .16 with no echo increase; joint 2-for-4-frames-then-3
   best on completeness; three-branch gains nothing at +50 % cost; EOS head refit removes empties / trailing silence
   (`regression/night/a9_guidance_joint.txt`, A8 tables). Nothing adopted; schedule choice is an owner decision.

## 3. Queues at handoff and how to read them

- **Worker B:** `AGKC-kab1c-twin-t4000-fullgate` (running) → `KC-…-costs` → `TAE-dump` → `TAE2-fit` (the old `TAE-fit…`
  entries never run) → `PX-*` extended evaluations on pre-registered independent items (`regression/power_x/PREREG_20261204.md`)
  → `PX-{kab,k1,ta}-fullgate` → selectors `PX-sel-kab` (KC if PASS else K2, only if known-bad K1 still FAILs), `PX-sel-ta`
  (EOS-refit candidate if PASS else B11) → `CUM3-prep` (both selectors PASS) → `CUM3-{seqR,joint,seqN}` train / per-arm EOS
  refit / eval → readouts with the full gate vs the ORIGINAL checkpoints → `CUM3-costs`. Decision table:
  `overnight/power_and_reconnect.md`. `CUM-*`, `CUM2-*`, `B10-*` stay PENDING for ever by design.
- **Worker A lane 2:** `R1x-*`, `R2x-*`, `R4x-*`, `Rx9` (extended clean-conditioning A/B) → `regression/night/Rx_summary.txt`.
- **Worker A main lane:** idle at handoff, except what section 5 queues (H1).
- When CUM3 finishes: read per arm — acquisition of both languages, Tamil degradation vs the original Tamil checkpoint
  (cumulative forgetting), twin confusion in both, content preservation, EOS, actual GPU seconds; sequential-with-rehearsal
  vs joint vs sequential-without-rehearsal answers "can capabilities be added one at a time".
- If the selectors do not pass: do NOT unlock. Tamil side: decide from the TAE2 / PX result whether the empties are repaired
  by the head refit (then the adaptation procedure = adapter + head refit, and the gate is rerun on a new evaluation); if
  not, treat as acoustic on very short items (more short-item data from more speakers is needed — the current Tamil short
  items all come from 2 speakers, a known confound). Kabyle side: LOW_POWER → items, REAL_EFFECT on ðˤ|ð medial or length
  → targeted recipe change, one arm, matched control.

## 4. Open scientific questions (priority order) — hypotheses, decisive experiments, controls, readings

Four notions must stay separate in every table: **acoustic acquisition** (the backbone can produce the sound: table /
adapter readout on the language's own held-out words), **encoder accessibility** (the feature interface can call it:
realigned vs released encoder vs table on the same backbone), **selective control** (calling the marked phone does not
change its twin or neighbours: twin false alarms, paired content), **cross-lingual reuse** (the capability works outside
the language and contexts it was taught in, without language-specific training).

**Q1. Cross-lingual and novel-context reuse (highest value; the universal-backbone claim).**
Hypothesis H1: a phone acquired from language X on the shared backbone, accessed through the compositional feature
encoder realigned on X only, is produced when requested (a) in phonetic contexts unseen in X's training rows and (b)
inside words / sentences of OTHER languages, with other languages' voices, at a rate well above the unadapted model and
above a token-table interface that has no cross-language sharing. Alternative A1: the capability is bound to X's
language tag / speakers / contexts (rate falls to base outside X) → acquisition is language-specific and the universal
claim needs joint or multi-language teaching. A2: produced but damages the host language (content, twins).
Decisive experiment (generation only, no training; see section 5, queued as H1 on worker A): Kabyle-adapted merged backbone
+ KR2 realigned encoder (both already on worker A); host sentences in calibrated languages (es, it, fr, de, en, cs) and in
a few others with the phone inserted by a controlled edit (h→ħ, k→q, z→zˤ, ð→ðˤ in es/en; and nonce CV(C) frames covering
vowels / positions absent from Kabyle training), matched unedited sentences as controls, host-language voices and
language tags; systems: adapted + realigned encoder, adapted + table, adapted + released encoder, Mixed23 + released
encoder (floor). Measures in separate columns: probe hit rate of the marked phone at the edited position (probe validated
on Kabyle speech only → cross-language use is EXPLORATORY; calibrate first on real speech of a language that has the
phone natively if any data exists, e.g. Arabic ħ / q from a public corpus — otherwise report as exploratory), twin false
alarm on the unedited control, paired content error on the rest of the host sentence (calibrated languages decide),
onset / EOS. Same design for Tamil (ɻ, ɖ, ʈ, ɭ into hi / en hosts; Hindi natively has ɖ, ʈ → real-speech calibration of the
probe on Hindi is possible and is the first thing to do). Readings: reuse rate ≥ half of the in-language rate with host
content preserved → reuse supported (exploratory until the probe is calibrated cross-language); ≈ base → A1; then test
whether the language tag or the voice is the binding factor (2 × 2: Kabyle tag vs host tag, Kabyle voice vs host voice)
before any training.
Follow-up if H1 holds: teach once, reuse — acquire q / ħ from Kabyle and measure Arabic-like or Amharic ejective-adjacent
hosts; if A1: one cumulative arm with mixed-language rows carrying the phone (cheapest causal test of the binding).

**Q2. Is "separate text guidance + EOS recalibration" a general post-adaptation robustness procedure?**
Hypothesis H2: on ANY adapted backbone (Tamil B11, Kabyle K2 / KC, cumulative arms) the same two cheap steps — two-branch
text guidance (tv, s = 3, no extra branch) and a head refit on the adapted model's own trajectories — remove the empties on
short items and reduce first-phone errors without hurting acquisition, twins or other languages. Alternative: the guidance
gain is specific to Mixed23's states, or tv interacts badly with adapters (echo, twin drift), or the refit does not transfer
(the *pˈinnʌr*-type failures are acoustic).
Decisive experiment: 2 × 2 on each adapted model (guidance joint-2 vs tv-3) × (frozen head vs refitted head), same items /
seeds / prompts, items = the extended sets incl. the short stratum + the onset set; measures = the full gate's dimensions,
unchanged rule. Controls: Mixed23 under the same 2 × 2 (already known: a9 table). TAE2 + PX give the head-refit column for
Tamil; the guidance column is NOT queued yet (needs `dualcfg.py` logic from worker A,
`regression/short_utterance_20261202/`, inside `generate_acquisition.py`-style generation with deltas → new script).
Readings: both steps help on all adapted models → write it into the playbook as the standard post-adaptation procedure
and into the gate as the default generation setting for adapted candidates (new pre-registered evaluation; old frozen
results stay). Only refit helps → EOS-specific. Neither → investigate short-item acoustics (data), not more calibration.

**Q3. Selective control.** Does asking for the marked phone leave the twin alone, and can the encoder choose between them
on the same backbone? Evidence so far: K2 balancing fixes h in the backbone; KC pending; on the adapted backbone the
realigned encoder still has h false alarm .52 (inherited from K1's backbone). Decisive: realign the encoder on the K2 (or
KC) backbone and read h / ħ hit and false alarm (expected: false alarm falls to ~.3–.4 like base or lower; if it stays
high, the encoder itself conflates them → add the twin margin term to the encoder's realignment loss). Needs the K2 delta
on worker A (copy host-to-host, merge like `kab1b_merged`, reuse `jobs/kr_*.sh`). Queue after PX selects the Kabyle candidate.

**Q4. Cumulative acquisition** (CUM3, conditional, queued) — see section 3.

**Q5. Does the encoder need per-language realignment at all?** H: one realignment on a multi-capability backbone (after
CUM3) gives access to both languages' phones; and features never trained (pharyngealized) transfer to unseen
pharyngealized phones (tˤ, rˤ had few tokens) — a compositionality test: hit rate on emphatics NOT in the realignment rows.
Cheap variant now: hold out one emphatic (e.g. sˤ) from the realignment rows and test access to it through the trained
`pharyngealized` column alone. Decisive for "compositional interface" vs "token memorisation".

Lower priority / do not repeat: more recovered evaluations of the same kind (done; remaining ones are LOW_POWER or not
recoverable without recogniser calibration), more infrastructure. Evaluator debt worth paying only where it unblocks a
question above: cross-language probe calibration (Q1), recogniser calibration for one Bantu language (click studies).

**Update 09:50 UTC — first answers (details in NEXT.md, "Read at 09:50 UTC"):** H1: q|k BOUND (d .10 vs .715 in Kabyle), zˤ|z
PARTIAL (.21 vs .87; German .43) → alternative A1 (binding) is the working reading for Q1; read the tag × voice 2 × 2 in
`H1_reuse.txt` next, then run the Tamil / Hindi version, then the mixed-language-rows acquisition as the causal test.
Q3: the contrastive margin arm KC separates h from ħ (h judged ħ .40 → .06; 1500-step checkpoint passes every twin
cell) → recipe validated for that pair; remaining open dimension is output length on replay rows.

## 5. Bounded experiments prepared for worker A (main lane; must not disturb lane 2)

- **H1 (Q1, generation only, ≤ 90 GPU-min)**: being prepared and queued by an Opus agent launched at handoff; report
  `overnight/reuse_h1.md`, results `regression/night/H1_reuse.{txt,json}` on worker A. If the report is missing, the brief
  is reproduced in section 4 Q1 — relaunch it.
- H1 status at handoff: generating since 08:40 UTC; result expected ≈ 10:00–10:30 UTC. Usable cross-language cells:
  q|k everywhere, zˤ|z in de / fr / it / nl, ʕ|ʁ in fr; ðˤ|ð and ħ|h not usable outside Kabyle.
- Tamil version of H1 CAN run on worker A (older ta2 adapter + B5b realigned encoder + Hindi rows): steps in
  `overnight/reuse_h1.md`; first check the ʈ / ɖ probes on real Hindi speech. Queue it after H1.
- Next in line for worker A (not queued): Q5 held-out-emphatic realignment (2 × ~16 min trainings + 1 eval), then Q3 after
  the Kabyle selector, then the Q2 guidance column (needs the new generation script).

## 6. STIT on real data (owed)

STIT `main` = 06ba2d8 (pushed). The lab copy `~/stit-integration/` on the workers is OLDER: update it (install from
`main` into a new directory, keep the old), then run on ACTUAL files, not fixtures: `stit training-contract` on
`run/ta2` (must FAIL: overlapping), `run/ta3`, `run/kab1b`, `run/kab1c`, `data/mls23clean` and the released UPB-23
training manifest (field names may need `--fields`); `stit coverage-loss` on the released UPB-23 manifest vs
`data/mls23clean` (must flag rw −74 %); `stit regress --adaptation backbone --acquired …` on `B9` / `K1` / `K2` evaluation
outputs and compare with the private gate verdicts (differences = bugs or threshold choices to document). Wire
`training-contract` into `jobs/stit_preflight.sh` so no training job starts on overlapping rows. Each mismatch between
STIT and the private tools becomes an issue / case. Open defaults for the owner: EOS margin .02 in STIT vs .01 private;
twin confusion only with `--acquired`; `coverage-loss` FAIL on a single-token phone.

## 7. Owner decisions pending (do not take them)

Guidance schedule / EOS head for a release candidate; note on the public card about absolute error rates and the
overlapping-conditioning finding; pushing `docs/upb` and `docs/stit-first` branches of `mynah-s2s`; Korean `q`
relabelling (recommendation: change nothing); binding cumulative work to any candidate that did not PASS; listening
sessions (onset pairs, Tamil / Kabyle samples, h vs ħ, short Tamil items) — listening would resolve several
"recogniser only" caveats faster than any further automatic evaluation.

## 8. Housekeeping owed

`docs/upb` (worktree `~/source/personal/mynah-s2s-wt-upbdocs`, 5 local commits) not yet synced with the night's findings;
`scripts/sync_ledger.py`; research scorers still use the lossy `phone_string` (move to `stit.ipa-seg/1`);
`ssl_probe_*` mark handling; `/tmp/er2_probe_*` leftovers on worker A; KR9r summary not refreshed (KR4 table is the result).

## 2026-12-04 afternoon update

- **Independent Sol review and cross-review:** `reviews/20261204_independent/`. Read the cross-review first.
- **New positive:** V0 shows the `pharyngealized` column causally moves the probe response on a never-seen phone (ðˤ):
  sufficient .05 → .24, necessary .30 → .05. The paired token analysis and acoustic verification are still owed.
- **U7:**
  - The sentinel NO_GO is permanent.
  - A150 (the expanded panel) is EXPLORATORY.
  - Full training needs a standalone U7S2 with real plain-k power.
- **Research-only cumulative protocol** (`RESEARCH_ONLY_EOS_LIMITED`): accepted in principle, with separate IDs and
  paths. Production CUM3 is never satisfied by it.
- **Gate v2:** the unblock path is a human boundary benchmark (E-ANN). It needs annotators: an owner decision.

## Permanent STIT-first measurement policy (owner, 2026-12-04)

Measurement tooling is not a disposable part of each experiment. STIT (`mynah-stit`) accumulates the campaign's
measurement knowledge.

1. **Before declaring an evaluator unavailable or writing a new one:**
   - inspect STIT's capabilities, registry, calibration tools, regression suites and existing implementations;
   - recover earlier UPB measurement work (P5c voicing, Beja vowel quantity, Stage U, Czech ř, Shona labialization,
     Tamil retroflexion, Kabyle contrasts);
   - decide whether to reuse directly, recalibrate, extend, or integrate into STIT.
2. **Two different statements.** "Unavailable" (nothing exists) differs from "exists but insufficiently calibrated".
   Record which one applies.
3. **Prefer STIT-backed measurements** for every experiment (P-DOSE, V-NAT, U7, C-MERGE and later). A missing
   capability is built as a reusable STIT component when appropriate, not as another experiment-specific scorer.
   Inline helpers already written (cluster bootstrap, voicing estimator, per-token probe export) are candidates to move
   into STIT.
4. **Capability matrix.** Maintain `research/upb/STIT_CAPABILITY_MATRIX.md`, covering:
   - contrast × language;
   - acoustic measurement;
   - calibration evidence (real speech, negative controls, held-out);
   - known limits;
   - fixtures and regression cases;
   - STIT status (in STIT / lab-only / missing).
5. **New capabilities** are validated on real speech, with negative controls and held-out examples, before they are
   used as a deciding gate.
6. **Pinned versions.** Both workers run an explicitly versioned STIT (commit sha recorded in every job's provenance).
   Historical results are preserved, and existing metrics and gates are never changed silently. A metric change is a
   new version, and old verdicts stand.
7. **Inventory and integration work runs on CPU.** It must not interrupt GPU jobs, avoids rewrites and new
   infrastructure, and stays local until reviewed, with no automatic push.

## G2P / phonetic frontend direction (owner, 2026-12-04)

The binding text is in PLAN.md (same date). In short:
- one open MIT engine with modular language packs; truthful per-language provenance;
- UPB-v2-compatible distinctions; explicit ambiguity; maturity levels;
- STIT validation; never optimise for agreement with old labels or espeak-ng.

Local changes only until review.
