# Independent review of the UPB campaign (second reviewer) — 2026-12-04

Scope: everything in `~/upb-codex-review/PROMPT.md`, with the owner's three explicit questions answered first.
The other reviewer's output was not read. Nothing was run except one standard-library script that re-tabulates an
existing result file (`h1_2x2_hit_fa.py` in this directory).

Path abbreviations used below:

- `R/` = `~/source/personal/mynah-s2s/research/upb/`
- `EA/` = `~/upb-codex-review/evidence/workerA/regression/night/`
- `EB/` = `~/upb-codex-review/evidence/workerB/regression/night/`
- `IR/` = `~/upb-independent-reviews/`
- `DOC/` = `~/upb-codex-review/evidence/repo_docs/`

Evidence labels: **MEASURED** (I read the number in a result file), **DOCUMENTED-ONLY** (it appears in notes and I
did not find or open the underlying result), **INFERRED** (my reasoning), **NOT VERIFIABLE FROM SNAPSHOT**.

Every automatic number in this campaign comes from a phone recogniser (content calibrated only for cs de en es fr it)
or from hidden-state probes validated only on their own language's speech. Nothing has been listened to
(`R/HANDOFF.md` §0, `R/STATE.md` top block). Every reading below inherits that limit.

Snapshot cut-off: about 10:00 UTC on 2026-12-04. Not in the snapshot: the PX extended full gates, the Tamil EOS
head-refit evaluation (TAE eval / gate), all CUM3 cumulative arms (`evidence/workerB/queues/persistent_dgx2.json`:
`PX-*-fullgate`, `PX-sel-*`, `TAE-eval`, `CUM3-*` are PENDING and `PX-ta-eval` is RUNNING).

---

## 0. Where the campaign is today (one page; owner question 3)

**What works. These are scientific results, all from probes or the recogniser, with one seed.**

1. **A compact feature encoder can stand in for the token table on a frozen backbone, and it reaches phones that were
   removed from its own training.** Strict holdout: ɡ, ʒ and ɲ are reached, and a shuffled-feature control is near
   zero. The result survived the clean-prompt re-test, and the ɲ gap even grew under clean prompts.
   - Gaps, MEASURED: `EA/Rx_summary.txt`; `EA/R2*_strict_holdout_*.txt`.
   - Original table, DOCUMENTED-ONLY: `R/REPORT_20261201.md` §2.
   - This is *access by composition to sounds the backbone already has*. It is not new acoustic capability.
2. **A missing sound can be acquired cheaply by a backbone adapter, and on its own language's items the acquired sound
   is selective.** The 4000-step Kabyle adapter cost 1,746 GPU-s. MEASURED: `EB/acquisition_costs.txt`.
   - Tamil ɻ .10 → .81 and ɖ .61 → .93 at 1500 steps on corrected rows (B9-ta3). MEASURED: `EB/acquisition_costs.txt`,
     "ACQUISITION LEVEL".
   - Kabyle ðˤ medial .05 → .96 and zˤ .12 → .96, read through the adapted backbone's table
     (MEASURED: `EA/KR4_kab_realign.txt`, rows base+table / kab+table).
   - The contrastive-margin recipe (KC) makes the adapted model separate h from ħ better than the base: h judged ħ
     falls from .396 to .062 (MEASURED: `EB/adapt_gate_KC-kab1c-twin-eval-20261204T065758Z.txt`).
3. **Acquisition is not access.** On the adapted backbone, the released encoder cannot reach the new phones: ðˤ .00,
   zˤ .00. A short encoder realignment can (.96 / .96), and a replay-only realignment control cannot.
   MEASURED: `EA/KR4_kab_realign.txt`.
4. **Generation robustness has a measured menu.**
   - Two-branch text guidance (tv3) or the 2×4-then-3 schedule roughly halves first-phone errors compared with the
     served setting.
   - An EOS head refitted on the model's own states removes trailing silence.
   - MEASURED: `EA/a9_guidance_joint.txt`.

**What is only a deployment-gate result.**

- `preserve_gate` PASS and the full `adapt_gate` dimensions (G9, GK1, PX-kab, PX-k1) are **experiment-unlock gates**.
  They cover content in six calibrated languages, voice cosine and caps.
  - Contrasts of the 23 original languages are NOT MEASURED in every gate run (row "5c original languages
    NOT_MEASURED" in every `EB/adapt_gate_*.txt`).
  - Leakage is a lower bound.
  - A PASS is not a scientific claim that the backbone is unharmed. It means only that no damage was detected on
    content.
- The UPB-23 card's retention claim STANDS under clean prompts. That too is a gate-type statement (PER parity), not
  a phonetic one (`EA/Rx_summary.txt`).

**What is unresolved, and matters for the universal-backbone goal.**

1. **Reuse: the acquired capability is mostly bound to the language it was taught in.**
   - H1, q|k, host languages: d = .10 [.03, .18] against .715 in Kabyle.
   - H1, zˤ|z, host languages: d = .21 [.08, .33] against .87 in Kabyle.
   - The tag × voice 2×2 attributes the binding to the **voice prompt**: voice effect +.225 [.075, .385]. The
     language tag has no effect: −.00 [−.05, .05]. MEASURED: `EA/H1_reuse.txt`.
   - The coordinator had not yet read this 2×2 at handoff (`R/NEXT.md`, "Read at 09:50 UTC"). See §C.
2. **Compositional access to features absent from the original training.** Realignment trained the never-trained
   `pharyngealized` and `place_pharyngeal` columns on the very phones it was then tested on (`R/overnight/kabyle_realign.md`
   §3). The compositional test, a held-out emphatic (`R/HANDOFF.md` Q5), has not been run.
3. **Cumulative acquisition (CUM3).** Not run in the snapshot.
4. **Post-adaptation EOS.** The Tamil adapter's short-item empties are a REAL_EFFECT. The head-refit fix is fitted
   (TAE2-fit PASS) but not evaluated.
5. **Replay-only arms still fail on corrected rows.** This is not reflected in the handoff. See §F, item 1.
6. **No listening anywhere.** Clicks, ɬ, tone, length and stress have no instrument.

---

## 1. Has "phonetic variety rather than language count" been tested? (owner question 1)

**Short answer: no. The idea has been stated (`R/DIRECTION_20261203.md` §5–6) but has not been tested as a causal
claim.** No experiment varied the phonetic breadth of the backbone's training data while holding the language count
or hours fixed, or the reverse. What exists is five pieces of indirect evidence. Two support the idea, one refines
it, and two say nothing about it.

| experiment | what it actually tested | bearing on the variety thesis | evidence |
|---|---|---|---|
| Mixed21 → Mixed23 composition | Chosen for product coverage: EU14 + AFR7, then +xh/sn at 15 % each for 1,250 steps. | **None.** The xh/sn "acquisition" and "phonetic capability" are recorded as NOT_MEASURED. Clicks cannot be scored: the recogniser never emits ǃ, and its real-speech rate is .0. | `~/source/personal/mynah-s2s/.work/upb-v3-20261128/results/onboarding_mixed23_v1.json`; `DOC/phoneme-tts-training.md` §3.19; `R/NEXT.md` lines ≈1700–1706 (MEASURED from the json; DOCUMENTED-ONLY for clicks) |
| Strict phone holdouts (ɡ, ʒ, ɲ) | Whether a feature encoder reaches a phone it never saw, *when the backbone has it*. | Supports the **interface** half of the architecture: composition over existing capabilities. Says nothing about which donors to choose. | `EA/Rx_summary.txt`, `EA/R2*` (MEASURED) |
| Tamil acquisition: table-only vs adapter | Whether a new language's phones need backbone change. | **The closest test of donor reuse.** ʈ and ɖ, which the backbone has only through Hindi (7,370 / 2,889 tokens, 1 language), reach about .9 with a frozen backbone and a new table row (table4000 ɖ .91, ʈ .88). ɻ, which no donor has, stays at .56–.57 table-only and needs the adapter (.85–.93). Pattern: donor present → interface suffices; donor absent → acquisition needed. | `EB/acquisition_costs.txt`; `EB/../atlas/mixed23_exposure.json` (`phones.ʈ`, `phones.ɖ`) (MEASURED). That Hindi is the cause is INFERRED: no Hindi-ablation control exists. |
| Kabyle acquisition: table-only vs adapter | The same question for pharyngeals and emphatics. | The same pattern. ħ and ʕ are absent from Mixed23, and table-only cannot produce them. The adapter can. **But it also shows that labelled inventory ≠ capability**: "q" has 30,373 tokens in Mixed23, 29,071 of them Korean, yet the base produces a probe-valid uvular q in Kabyle words only .12–.15 of the time. | `EA/KR4_kab_realign.txt` (base+table q .15, base+upb .12); `mixed23_exposure.json` `phones.q.langs` (MEASURED) |
| H1 cross-lingual reuse of Kabyle-acquired phones | Whether a phone taught by **one** donor language works in other languages. | **Refines the thesis. A single-donor capability is bound to the donor's voice and context.** If a capability must be attested in several languages and several speaker populations to become reusable, then variety has to include redundancy *per feature*, not one exotic language per feature. Untested beyond this inference. | `EA/H1_reuse.txt` (MEASURED); the redundancy reading is INFERRED |
| lolo5 / no-Bantu unseen-language transfer | Whether an encoder transfers to held-out languages. | **None for composition.** The shuffled control transfers equally (`R/DIRECTION_20261203.md` §1.3). The clean-prompt re-test is INCONCLUSIVE and is calibrated only for es (`EA/R3_lolo5_heldout_languages.txt`). The no-Bantu and click results are NOT RECOVERABLE (`R/overnight/eval_recovery2.md` §5). | MEASURED (R3); DOCUMENTED-ONLY (no-Bantu) |
| Encoder realignment (KR) | Whether the interface can be retrained to reach new backbone capabilities. | Supports "light calibration of the interface". It is not composition: the realignment rows contained the tested phones. | `EA/KR4_kab_realign.txt` (MEASURED); `R/overnight/kabyle_realign.md` §3–4 |

**What a proper test needs** (designs in §C and §E):

1. A matched **breadth-vs-count** comparison: same hours, same steps, same languages count; one arm's donors chosen by a
   feature set-cover, the other's by convenience or hours. Read out on held-out *capabilities*, not languages:
   reuse d on host languages, zero-shot realisation of feature combinations, onboarding cost of a new language.
   Neither arm exists yet. The set-cover itself is "still to build" (`R/DIRECTION_20261203.md` §6).
2. A **redundancy** test, which is the cheapest causal version. Teach the same capability (ħ, ʕ, q, emphatics) from
   one donor (Kabyle) versus two donors (Kabyle + Arabic) at equal token counts. Measure reuse in third languages
   with the H1 protocol. If two donors give d(host) ≥ .5 × d(in-language) where one donor gives about .1, breadth and
   redundancy per feature is the mechanism.
3. An **instrument for each feature class** that would be claimed: tone, clicks, ejectives, length, aspiration,
   phonation. Today none of these can be scored on generated speech (`R/PLAN.md` "Evaluator limits in force";
   `R/DIRECTION_20261203.md` §1.4). Without them, a donor campaign can only report on pharyngeals, uvulars,
   retroflexes and some place contrasts.

---

## 2. Status of the earlier reviewers' ideas (owner question 2; full table in `IDEA_AUDIT.tsv`)

Counts over the 52 rows of `IDEA_AUDIT.tsv`:

| category | rows |
|---|---|
| Validated | 7 |
| Partially validated | 5 |
| Implemented but not adequately evaluated | 7 |
| Tested with invalid or insufficient methodology | 9 |
| Tested and genuinely rejected | 3 |
| Never tested | 18 |
| Superseded | 3 |

The three genuine rejections are narrow:

- the analogy objective (P5b);
- access-first realignment on an unadapted backbone for an absent phone (B7);
- reuse of a *single-donor* acquired phone (H1, with the evaluator caveat).

**Invalidated or weakened by the later-found defects** (see §F for why):

- **K2 controllability, "the language prior overrides the symbol".** All four K2 evaluations used a prompt that was a
  5 s window of the *unedited* recording (`R/overnight/contract_audit.md` §(c), `data/ctrl/*` 100 %). This conclusion
  motivates the language-realisation component (Neon D4 / DeepSeek E-LANG / Fable E6), and it was never re-tested
  under clean prompts.
- **Replay-row damage attribution.** It holds at 1500 steps for Tamil content. It does not hold for Kabyle replay-only
  at 4000 steps, or for replay-only empties in either language.
- **EOS fits used window-of-target `mls_` items** (`R/overnight/eval_recovery2.md` §5). How much the A1 refit depends
  on them is NOT VERIFIED.
- **Earlier Tamil readouts (before probes) are void as negatives.** The recogniser was blind (`R/REPORT_20261201.md`
  §5); the campaign already records this.

**The remaining ideas that matter most for the universal-backbone goal** (not for language count), in order:

1. **Language realisation conditioning, split into speaker versus language**: Fable E6 "Experiment B", Neon `E_lang`,
   DeepSeek E2 / 7.4.
   - It has never run. H1 shows that the voice prompt, not the tag, carries the binding. So the open question is no
     longer "does the network need a language input?" It is "**how do we stop the speaker prompt from acting as a
     language selector?**"
   - DeepSeek's E2 shared-symbol probe (does the same symbol sound different per language?) and a clean-prompt K2
     re-run are the zero-training entry points.
2. **Compositional feature × context holdouts at scale**: DeepSeek E10, Fable E8 in their full form. The strict
   phone holdouts are the only executed instance. A holdout of a *feature that was never active* (Q5: held-out
   emphatic) is the decisive next one. It costs about 30 GPU-min.
3. **Multi-donor / cross-lingual grafting**: Neon D3, DeepSeek E-XFER. It is now concretely testable with Kabyle +
   Arabic (§E).
4. **Fable E7, init × input 2×2** (upstream English 24L vs Mixed23 × pieces vs factorised). This is the matched
   design behind "extend Mixed23 or rebuild", and it never ran (§E).
5. **DeepSeek E7, task-vector anatomy.** It is cheap, on CPU plus inference. It answers whether the Tamil and Kabyle
   deltas are separable and composable in weight space. That is the cheapest route to "teach once, add" before CUM3
   is read.

---

## A. What has been achieved since the first release (2 Dec)

Full table: `ACHIEVEMENTS.tsv`. The salient points, each re-read from the result files:

1. **Prompt leakage and copying.**
   - Before the fix: the ta2 adapter's other-language content was +.068 [.048, .087] and replay-only was +.225
     [.199, .253]. MEASURED: `EB/adapt_gate_B3-ta2-eval-all-r1_lora4000.preserve_gate.json`.
   - After the fix (corrected rows, 1500 steps): lora −.021 [−.037, −.006], replay-only +.007 [−.009, +.024].
     MEASURED: `EB/adapt_gate_B9-ta3-eval-20261203T221345Z.preserve_gate.json`.
   - Copying: replay-only began with the prompt's content in 22.4 % of Tamil items, against 3.8 % for the base.
     DOCUMENTED-ONLY: `R/overnight/contract_audit.md` §2.
   - **Limitation:** the corrected Kabyle replay-only at 4000 steps still FAILS content at +.068 [.042, .100], with
     empties +.132. MEASURED: `EB/adapt_gate_K1-kab1b-eval-2-20261204T022144Z.txt`.
   - The prompt contract is fixed in the data builders and in STIT (`stit training-contract`, DOCUMENTED-ONLY). The
     clean manifest builder still loses hours: rw −74 % (MEASURED `EA/E4b_clean_vs_ovlctl.txt`, rw dCond +.096).
2. **Voice conditioning and prompt preprocessing.**
   - Processing the prompt with a speech window + gain lowered PER from .374 to .351 (Mixed23) and from 3.5 % to
     0.4 % of caps. DOCUMENTED-ONLY: `R/REPORT_20261201.md` §6.
   - It is "recommended inference" (`R/STATE.md`) and not part of any packaged candidate. Not re-measured since.
3. **EOS (Mixed23).**
   - The served SHORT_SAFE setting had trailing silence > 0.6 s in .098 (Mixed23) and .038 (UPB-23) of outputs.
   - Every rule using the refit2 head scores 0, with no caps. MEASURED: `EA/a9_guidance_joint.txt`.
   - Premature end ("incomplete") is .015–.091 depending on the guidance rule.
   - 574 fit-set rows were excluded from these columns. The fit set partly used window-of-target items.
4. **First phone and guidance.**
   - Served setting (g): first phone bad .516 (Mixed23) and .435 (UPB-23).
   - tv3 brings this to .210 and .161; joint2 to .210 and .242. MEASURED: `EA/a9_guidance_joint.txt`.
   - n = 62 onset items. The recogniser decides only in de, en, es, fr, ha, it.
   - Nothing is adopted. The choice of schedule is an owner decision (`R/HANDOFF.md` §7).
5. **Training and replay contracts.**
   - 60.2 % of historical rows overlapped prompt and target, including the released UPB-23 encoder training. Source:
     `R/overnight/contract_audit.md` (DOCUMENTED-ONLY for the counts).
   - A matched clean retrain shows no conditioning effect in calibrated languages: −.005 [−.013, +.004]
     (MEASURED: `EA/E4b_clean_vs_ovlctl.txt`).
6. **Tamil acquisition.**
   - On corrected rows (B9-ta3): ɻ .10 → .81, ɖ .61 → .93, ʈ .65 → .88 at 1500 steps; the replay-only control stays
     at base (ɻ .12). MEASURED: `EB/acquisition_costs.txt`.
   - The older ta2 arms (defective replay rows) reached ɻ .88–.93 at 4000 steps.
   - Twin cells PASS. Content PASS: −.021 at 1500 (MEASURED: `EB/adapt_gate_B11-…_sel_lora1500.txt`).
   - Empties: +.008 [0, .019] at 1500 and +.010 [.002, .021] at 4000 → INCONCLUSIVE, with the empties a REAL_EFFECT.
   - The short items come from 2 speakers: speaker and length are confounded.
   - ɳ|n has no valid probe.
7. **Kabyle acquisition.**
   - In-language hits for ħ, ʕ, q and the emphatics are .71–1.00 on the adapted backbone (KR4).
   - KC 1500 is the cleanest candidate. Every twin cell PASSES. Completeness is INCONCLUSIVE only on frames_rel_replay
     +.067 [−.056, +.224]. MEASURED: `EB/adapt_gate_KC-…txt`.
   - sˤ and tˤ have no or a thin validated cell. ç is an unknown symbol under feature v1 (2,665 tokens).
8. **Selective control (twins).**
   - K1 pulled h towards ħ: .396 → .625 (FAIL). MEASURED: `EB/adapt_gate_K1-kab1b-eval-2-…txt`.
   - h-balanced rows (K2): .375, LOW_POWER.
   - The contrastive margin (KC): .062 at 4000 and .208 at 1500, both PASS.
   - On the adapted K1 backbone the realigned encoder's h false alarm is still .52 (KR4). No realignment exists yet on
     the KC backbone.
9. **Encoder realignment and compositional access.**
   - Access is restored for the trained phones (KR4).
   - Composition to unseen phones is NOT TESTED. The released encoder's pharyngeal columns sit at random init:
     column norm .998 / 1.001 against an init norm of .99 (`R/overnight/kabyle_realign.md` §3, DOCUMENTED-ONLY).
10. **Multilingual preservation.**
    - Adapted backbone + realigned encoder vs Mixed23 + UPB-23: −.007 [−.025, +.011] calibrated (`EA/KR5_preserve.txt`,
      DOCUMENTED-ONLY in that form; the base+realign row is MEASURED there).
    - PX extended preserve gates PASS: +.006 [−.002, +.015] (n 404) and +.008 [−.004, +.020].
      MEASURED: `EB/gate_PX-kab-eval-…json`, `EB/gate_PX-k1-eval-…json`.
    - Contrasts of the original languages are never measured.
11. **Cross-lingual reuse.** H1 reads BOUND for q, PARTIAL for zˤ, and uninformative for ʕ (the floor also responds).
    The binding is carried by voice. Detail in §C.
12. **Integration.** None of these improvements has been integrated into one usable candidate. The released assets
    are unchanged (Mixed23, UPB-23). Every acquisition delta is a research checkpoint.

---

## B. Can a better integrated candidate be assembled now?

**Independently validated pieces** (each validated on its own, never in combination):

- prompt preprocessing;
- the refit EOS head (Mixed23 / UPB-23);
- tv3 or the 2×4-then-3 guidance;
- the Tamil adapter (lora1500);
- the Kabyle KC-1500 adapter;
- a realigned encoder (validated on the K1 backbone, not on KC).

**Not validated:** any combination of them; and the EOS head on an adapted backbone (TAE is pending).

**Interactions that must be tested, and why each is plausible (INFERRED):**

1. **Guidance × EOS head.**
   - The refit2 head was fitted on trajectories of specific guidance rules ("fit_union_tv", `EA/a9_guidance_joint.txt`
     header).
   - Changing the rule changes the state distribution that the head reads.
2. **Adapter × frozen EOS head.**
   - Tamil empties come from a frame 1–2 EOS-logit spike, with `out_eos` frozen and absent from the deltas
     (`R/overnight/tamil_empty_eos.md`, DOCUMENTED-ONLY).
   - Replay-only arms show the same failure in a stronger form: empties +.106 for Tamil replay1500 and +.132 for
     Kabyle replay4000 (MEASURED in the `EB/adapt_gate_*` files).
   - → A per-adaptation head refit is a candidate *standard step*, not a Tamil-specific patch.
3. **Prompt preprocessing × guidance.**
   - The onset errors sit at the prompt boundary.
   - Both preprocessing and the schedule act on the first frames.
4. **Encoder × backbone adaptation.** A realigned encoder is specific to its backbone. KR on K1 is not KR on KC, and
   a CUM3 backbone needs its own realignment.
5. **Short utterances × speaker conditioning.** The Tamil short items come from 2 speakers. H1 now shows that voice
   identity changes which phones are produced.
6. **Acquisition × preservation of earlier acquisitions** (CUM3, queued).

**Minimal integration + regression campaign.** One candidate, one 2×2, one fixed panel. About 5–7 GPU-h on one
worker. No new isolated experiments.

| step | content | GPU (ESTIMATE) | decides |
|---|---|---|---|
| I0 (CPU) | Fix the clean-manifest builder (keep hours). Run `stit training-contract` on every manifest to be used. Freeze the regression panel: the full-gate items + the PX extended items + the H1 host / nonce items + a short stratum from ≥ 10 speakers (Tamil short items need new speakers; if none exist, the Tamil short stratum stays INCONCLUSIVE). Pre-register the rule. | 0 | panel validity |
| I1 | Wait for CUM3. If no arm unlocks, build the candidate backbone = Mixed23 + KC-1500 delta + Tamil lora1500 delta, **merged additively without training**. That merge is itself the cheapest cumulative test (DeepSeek E7 idea), and its interference is measurable on the panel. | 0.3 (merge + forward check) | is adding deltas viable without joint training? |
| I2 | EOS head refit on the candidate's own free-running states (TAE recipe), fitted on clean prompts only. | 0.7 | — |
| I3 | Encoder realignment on the candidate (Tamil + Kabyle rows, one run). Hold out one emphatic (sˤ or tˤ) from the realignment rows (= Q5). | 0.5 | one encoder for two acquisitions; composition through a trained feature column |
| I4 | 2 (guidance joint2 vs tv3) × 2 (head frozen vs refit) on the candidate + Mixed23 / UPB-23 as control, with prompt preprocessing ON throughout, plus one preprocessing-OFF cell on the best rule | 2.5–3.5 | guidance × EOS × preprocessing interactions |
| I5 | Readout with the frozen full gate. Add the H1 reuse panel and the 5c original-language contrasts where a validated probe exists (first validate the ʈ / ɖ probes on real Hindi; `R/overnight/reuse_h1.md` gives the steps) | CPU + 0.5 | whether the integrated candidate keeps each piece's gain and damages no original-language contrast |

**Stop rule.** If the merged deltas lose more than .1 of hit rate on any acquired cell, or fail content, then
additive composition of adapters is rejected, and joint training (CUM3-joint) is the only route.

---

## C. Is the campaign still pursuing the universal phonetic backbone?

The campaign now keeps four notions apart: acquisition, access, selective control and reuse (`R/HANDOFF.md` §4). That
is the right decomposition. Assessed against the four levels asked:

1. **Language-specific pronunciation patterns.** Yes, and to a large extent this is what the adapters learn (H1).
2. **Independently addressable capabilities.**
   - Inside the acquired language: yes. Twin cells pass after KC, and the marked phone is selective at the requested
     position (KR4 false alarms ≤ .10, except ħ|h).
   - Outside that language: no (H1).
3. **Compositional articulatory features.**
   - Shown for phones the backbone already has (strict holdouts).
   - Not shown for new features. The pharyngeal columns were trained on all emphatics at once, and Q5 has not run.
4. **Transfer to other languages and novel contexts.**
   - Mostly absent: q d .10 in host sentences; nonce q d .09, zˤ .36 (`EA/H1_reuse.txt`).
   - **Novel context inside foreign text is not the main barrier.** Host-sentence edits whose Kabyle trigram is unseen
     score no worse: q, unseen d .11 vs seen .00 (n = 6). What breaks is the *host condition*.

**Why do the Kabyle capabilities look language-dependent? Candidate mechanisms, and what the snapshot already says
about each:**

| mechanism | evidence now | status |
|---|---|---|
| M1 Language tag of the encoder | Tag effect −.00 [−.05, .05]. "Kabyle tag" = null tag, since `kab` is not an encoder language. MEASURED: `EA/H1_reuse.txt` 2×2. The **table path has no tag** and is equally bound: kab+table q d .067 in hosts vs .71 in Kabyle (MEASURED: `EA/H1_reuse.txt`, `EA/KR4_kab_realign.txt`). | **Ruled out** as the main carrier |
| M2 Encoder realignment (access) | The table path and the realigned path are bound alike, so the binding is **in the adapted backbone**, not in the interface. | **Ruled out** |
| M3 Voice prompt (speaker / accent as an implicit language selector) | Voice effect +.225 [.075, .385]. My recomputation of the same records: with the Kabyle voice, hits rise (q .15 → .30–.35; zˤ .30 → .60) while false alarms on the unedited controls stay flat (q .00 → .00; zˤ .04 → .08) (`h1_2x2_hit_fa.py` on `EA/H1_scores.json`, threshold score > 0, which reproduces the summary's d = .20). So the voice does not make the probe fire generally; it makes the requested phone come out more often. **The backbone never receives a language id** (`R/DIRECTION_20261203.md` §1.4), so the prompt is its only language cue besides the text. | **Supported, partial**: with the Kabyle voice, hits are still below the in-language ceiling (q .30–.35 vs .78) |
| M4 Host text context (phonotactics, segmentation, lexical prior) | The remaining gap after M3. The table path re-segments neighbours (`ko` → `q`, `o`; `R/overnight/reuse_h1.md` §4), but the encoder path does not and is equally bound, so segmentation is not the main factor. Clean-prompt K2-style evidence for "the lexical prior wins" is missing (§F, item 2). | Plausible, untested |
| M5 Evaluator domain: probe validated on Kabyle speech only | False alarm on real host speech is low for q (≤ .04) and for zˤ in de / fr / it (`R/overnight/reuse_h1.md` §3). Hit sensitivity on non-Kabyle voices is unknown. M5 would produce exactly the "hits low on host voices, false alarms flat" pattern. | **Open confound for both M3 and the BOUND verdict** |
| M6 Training data: every marked-phone token co-occurred with Kabyle speakers, Kabyle prompts and Kabyle text | By construction of `run/kab1b` (Kabyle rows prompted by same-speaker Kabyle recordings; replay rows carry no marked phones). A LoRA minimising loss on this data has no pressure to make the capability voice-independent. | INFERRED. The root cause most consistent with M3 + M4 |
| M7 Objective | The flow / LSD loss is teacher-forced with a same-speaker prompt. Nothing rewards cross-speaker invariance. KC's margin term is language-internal. | INFERRED |

**Decisive experiments** (each with its control and its expected readings; generation-only unless stated):

1. **X1, evaluator check for M5 (CPU + public data; do first).**
   - Run the Kabyle probes on real non-Kabyle speakers who produce the same phones natively: Arabic q, ħ, ʕ and
     emphatics. A permissively licensed corpus is needed; none is in the snapshot.
   - Control: the same speakers' plain k, h, z.
   - Readings:
     - hit ≥ .8 and FA ≤ .15 → the probe generalises across voices, and H1's BOUND is a model property;
     - low hits → H1's host-voice cells are UNSUPPORTED, and the 2×2 "voice effect" may be evaluator-borne.
2. **X2, prompt decomposition for M3.**
   - Candidate system, the H1 2×2 items, prompts in four kinds: Kabyle speaker intact; Kabyle speaker
     content-scrambled (keeps timbre and removes phonetic content; the R4 scrambler exists,
     `R4-neon-exp3b-voice-prefix…` in `R/EXPERIMENTS.jsonl`); host speaker intact; host speaker scrambled.
   - Readings:
     - the scrambled Kabyle prompt keeps the boost → **speaker identity** binds the capability;
     - the boost is lost → **accent / phonetic content of the prompt** binds it (a language cue);
     - host scrambled > host intact → the host prompt's own phonetics suppress the phone (a prior).
   - Control: base+upb under the same four prompts (the floor must not move).
3. **X3, context × voice for M4.**
   - Nonce frames and host sentences, each with Kabyle voice vs host voice (the nonce pool had no Kabyle-voice cell).
   - Readings:
     - the Kabyle voice lifts nonce items to near the ceiling while host sentences stay low → host lexical context
       is the remaining barrier;
     - both stay low → the phone is bound to Kabyle *sentence* context.
4. **X4, causal data test for M6 (training; the decisive one for the owner's architecture).**
   - Three arms of equal steps and equal marked-token counts:
     - (a) Kabyle-only, as K1 / KC;
     - (b) Kabyle + a second donor of the same phones (Arabic);
     - (c) Kabyle-only, but with many more Kabyle speakers and the same tokens (pure speaker diversity).
   - Read with the H1 panel in third languages.
   - Readings:
     - (b) ≫ (a) ≈ (c) → **cross-language redundancy**, not speaker count, makes capabilities reusable. This supports a
       donor set chosen for feature variety *with redundancy*;
     - (c) ≈ (b) ≫ (a) → speaker diversity alone suffices;
     - all ≈ (a) → reuse needs an explicit mechanism (language/speaker disentanglement, M7), not data.
5. **X5, replication on a second capability with a natural donor already in the backbone.**
   - Tamil-taught ɻ requested in Hindi hosts with Hindi voices vs Tamil voices. Validate the ʈ / ɖ probes on real
     Hindi first.
   - Also the reverse question, by CPU analysis: do the Tamil table rows learned table-only for ʈ / ɖ converge on
     the Hindi rows? A high cosine, against random rows as control → the interface found the existing Hindi code,
     which is direct evidence of donor reuse.
6. **X6, compositional access to an untrained feature (= Q5).**
   - Realign with sˤ (or tˤ) removed from the rows. Test access through the `pharyngealized` column alone.
   - Controls: realignment with sˤ included (ceiling), released encoder (floor), shuffled-feature realignment.
   - Readings:
     - held-out ≥ .5 × ceiling and shuffled ≈ floor → the interface composes a new feature;
     - ≈ floor → token memorisation.
7. **X7, objective-level fix for M7, only if X4 says data is not enough.**
   - Add the KC-style margin term on *cross-speaker* rows: the true text vs a twin-swapped text, scored under a
     different speaker's prompt.
   - Or add a speaker-adversarial or prompt-dropout term during acquisition.
   - Same H1 readout.

---

## D. Audit of previous research ideas (summary; full table `IDEA_AUDIT.tsv`)

**Classification principles I applied.**

- An earlier negative obtained with the unguided official path, with CTC one-frame spans, with window-of-target
  prompts, with the blind Tamil recogniser, or with EOS supervision off is classed **"tested with invalid or
  insufficient methodology"**, not rejected.
- An earlier positive that came only from a gate is classed **"partially validated"**.

**Highest-value unexplored ideas for the universal backbone**, in order:

1. Speaker / language disentanglement in acquisition: X2 → X4 → X7, from Neon H5 "voice-prefix decoupling" and D4.
2. Held-out untrained-feature composition (X6; DeepSeek E10).
3. DeepSeek E2, shared-symbol realisation probe, together with a clean-prompt K2 re-run.
4. Fable E7, init × input 2×2. It is the only matched design that separates "Mixed23 history" from "representation".
5. DeepSeek E7, task-vector anatomy and merge of the Tamil + Kabyle deltas.
6. Neon 6.4, shared-noise minimal-pair batching, as an acquisition objective. It is the natural generalisation of
   KC's margin term to every twin.
7. Data curriculum by phonetic coverage (DeepSeek E8 / stage U replication). The only validated *phonetic* positive
   from data shaping is Czech ř in stage U (`DOC/phoneme-tts-training.md` §3.13–3.14), and it was never replicated.

---

## E. Strategic donor-language campaign

**Earlier plans recovered.**

- `R/DIRECTION_20261203.md` §6 sets out three atlas layers and a greedy set-cover. Candidate pool: en it es fr de cs ru
  tr; ar he; hi ta; ko zh vi; sw zu xh yo ha am; lg et ka th; Beja; a click / phonation language.
  - Layer 2 exists: `evidence/workerB/regression/atlas/mixed23_exposure.json`.
  - Layers 1 and 3 and the set-cover were never built (no file found).
- An older atlas with a priority backlog exists: `~/source/personal/mynah-s2s/.work/upb-v3-20261128/PHONETIC-ATLAS.md`.
- Neon's "onboarding stratified by phonetic novelty" (three tiers) is in `IR/NEON_INDEPENDENT_ML_RESEARCH.md` §9.

**Coverage atlas: theory vs labels vs demonstrated** (layer 2 MEASURED from `mixed23_exposure.json`; layer 3 from the
probe and recogniser files cited):

| feature class | in Mixed23 labels (tokens, languages) | demonstrated by the backbone | instrument | gap / donor need |
|---|---|---|---|---|
| vowel quality, front rounded | widespread | PER-level only; DeepSeek E2 never run | F2 / F3 cue, uncalibrated | needs a calibrated instrument, not a donor |
| vowel / consonant quantity | `long` 555k, 16 languages | not demonstrated (Beja negative, evaluator-limited; it gemination unstable) | none valid on generated speech | instrument first |
| stress, lexical tone | not in labels (tone absent; yo is in the data with tone unmarked) | none | none | **labels + instrument + donors** (zh / vi / th / yo with tone-marked text) |
| retroflex | 13,838 tokens, Hindi only | Tamil ʈ / ɖ ≈ .9 through table-only (MEASURED); ɻ / ɭ need the adapter | Tamil probes (ɳ invalid) | single-donor → add redundancy (Hindi more data, Tamil, a third such as Punjabi / Malayalam / Swedish retroflex) |
| uvular | 95,768 tokens, 8 languages; **q 96 % Korean labels** | ʁ (fr) present; q not present in base (.12–.15); acquired through Kabyle | Kabyle probes | label audit (Korean q) + Arabic / Kabyle redundancy |
| pharyngeal, emphatic | absent | acquired through Kabyle only, bound | Kabyle probes | **Arabic (two or more dialects) as the second donor** = the X4 test |
| aspiration, phonation (breathy) | not as separate segments | not measured | none | hi (more data), zh / th / ko with correct labels; instrument (VOT / H1–H2) first |
| ejectives | absent in the atlas json (kʼ, tʼ, pʼ); 84,404 tokens per the later draft (`R/DIRECTION_20261203.md` §6) | not measured | none | resolve the discrepancy (NOT VERIFIABLE FROM SNAPSHOT); am / ka with correct labels |
| implosives | 210k tokens, 2 languages (sn, ha) | not measured | none | instrument |
| clicks | 176k tokens, xh / zu | **not measurable** (recogniser real-speech rate .0) | none | instrument first; donors exist |
| secondary articulation (labialised, palatalised, velarised) | velarised 96k (3), palatalised ru / pl | not measured | none | — |
| lateral fricative ɬ | 42,826 tokens, xh / zu | not measurable | none | instrument |

**Extend Mixed23 or rebuild from the English 24-layer?** The evidence favours extension with consolidation:

- **Extend: the acquisition cost is small and preservation holds.** About 12–30 GPU-min per capability set, with
  preserve gates passing (MEASURED: `EB/acquisition_costs.txt`, `EB/gate_PX-*`).
- **Against plain extension: debts that adapters do not pay.**
  - Exposure is skewed: sn and xh are 38 % of weighted hours, from about 16 h of unique audio
    (`R/DIRECTION_20261203.md` §6, DOCUMENTED-ONLY).
  - Some labels are wrong: Korean q.
  - H1 shows that one-donor adapters give bound capabilities.
  - Stacking many single-donor adapters would therefore give a bundle of language-bound skills, not a backbone.
- **Intermediate option (recommended).** After the donor adapters have shown acquisition (cheap, as now), run **one
  consolidation stage**:
  - low-LR full-backbone continuation of Mixed23 on a curated, hours-balanced, multi-donor mixture in which each
    target feature is attested in ≥ 2 languages and ≥ 20 speakers;
  - the EOS head refitted after it;
  - one encoder realignment.
- Rebuild from the English 24-layer model (path B, Fable E7) **only if** the consolidated backbone still fails X4-style
  reuse. Otherwise the cost (`R/DIRECTION_20261203.md` §8 estimates 6–10 GPU-h for a pilot, far more at scale) buys
  nothing measurable.

**Recommended donors and acquisition order.** The order follows marginal *testable* coverage, so that each step has an
instrument:

1. **Arabic** (two dialect sources if available) for ħ, ʕ, q and the emphatics. It doubles as the second donor of the
   Kabyle features. This is X4, the decisive redundancy test.
   - Needs: ≥ 10 h unique audio, ≥ 50 speakers, a phonemic transcription with emphatics marked, a STIT `inventory`
     audit of the G2P, and probe calibration on held-out speakers.
2. **Hindi, more data, plus a third retroflex language** for retroflex, aspiration and breathy voice. Hindi probes
   must be calibrated first.
3. **A tone language with tone-marked labels** (Mandarin or Vietnamese / Thai; Yoruba is already in but unmarked).
   - Blocked until a tone instrument exists: an F0-contour classifier calibrated on real speech, on a STIT
     `contrast-validate` cell.
4. **Amharic / Georgian ejectives.** Resolve the label discrepancy first.
5. **Clicks** (xh / zu already in). Blocked on an instrument or listening. Add no further click donors until clicks can
   be scored.

**Dataset and STIT checks required per donor** (all exist as capabilities per `R/AGENTS.md`; none appears as run on
the donor candidates in the snapshot):

- `stit training-contract` (no overlapping prompt);
- `stit scan` (level / SNR / speech share; the quiet-xh lesson);
- `stit inventory` (orthography → IPA rules, count rules);
- `stit atlas` exposure;
- `stit coverage-loss` before / after cleaning (the rw −74 % lesson);
- `stit contrast-validate` per claimed contrast on held-out speakers;
- `stit calibrate-recognition` before any recogniser claim.

**Replay composition.**

- Corrected rows only, matched hours per language.
- **Replay-only must never be read as harmless.** The corrected Kabyle replay-only arm failed content and completeness
  at 4000 steps.
- Include rows from the *other* donors of the same feature (rehearsal across donors) once a second donor exists.

**Measurable stopping criteria.** Stop adding donors for a feature class when all of these hold:

1. in-language hit ≥ .8 with FA ≤ .15 on held-out speakers in every donor;
2. reuse d in ≥ 2 calibrated host languages ≥ .5 × in-language d, with the probe validated across voices (X1);
3. the held-out-member composition test (X6-type) ≥ .5 × ceiling;
4. preserve gate PASS, and no regression of earlier acquisitions (5b) or of original-language contrasts (5c, where
   measurable).

Stop adding donors overall when the next set-cover candidate adds < 1 testable feature contrast per 10 h of clean data.

---

## Top 10 claims I could not verify

1. That realignment "trains exactly" the never-trained pharyngeal columns. Column norms appear only in
   `R/overnight/kabyle_realign.md` §3; no realigned-encoder column norms are in the snapshot. DOCUMENTED-ONLY.
2. That the K1 / KC acquisition hits are free of the Kabyle evaluation rows' prompt contract. The preflight warned
   that 5 replay evaluation rows share a transcript with training (`R/NEXT.md`, Kabyle preparation note). NOT
   VERIFIABLE FROM SNAPSHOT.
3. That Tamil ʈ / ɖ table-only gains come from the Hindi capability, rather than from the table learning
   Tamil-specific acoustics on a backbone that could already approximate them. INFERRED only.
4. 84,404 ejective tokens (`R/DIRECTION_20261203.md` §6) vs no kʼ / tʼ / pʼ entries in
   `mixed23_exposure.json`. NOT VERIFIABLE FROM SNAPSHOT.
5. The voice-prompt preprocessing effects (PER .374 → .351, caps 3.5 % → 0.4 %). DOCUMENTED-ONLY
   (`R/REPORT_20261201.md` §6); no matching result file in the snapshot.
6. "60.2 % of historical rows overlapping", "77 evaluations". DOCUMENTED-ONLY (`R/overnight/contract_audit.md`); the
   per-manifest files are on the workers.
7. Tamil empties: "EOS-logit spike up to +13 at frames 1–2", "5 of 8 recover". DOCUMENTED-ONLY
   (`R/overnight/tamil_empty_eos.md`).
8. The UPB-7 owner listening ("practically identical"). No listening record in the snapshot.
9. That the EOS refit head's fit set did not depend materially on window-of-target items. NOT VERIFIED by the campaign
   either (`R/overnight/eval_recovery2.md` §5).
10. That KC's frames_rel_replay −8.8 % is real shortening and not a recogniser or energy artefact. It is an energy
    estimate (`EB/adapt_gate_KC-…txt`, limitations line).

## F. Where the campaign's own conclusions look wrong, overstated or understated

1. **Overstated: "corrected replay removes the damage; root cause SUPPORTED"** (`R/HANDOFF.md` §2.1;
   `R/STATE.md`).
   - On corrected rows, Tamil replay-only at 1500 steps passes content (+.007) but FAILS empties: +.106 [+.073, +.140]
     (MEASURED: `EB/adapt_gate_B9-ta3-eval-20261203T221345Z.txt`).
   - Kabyle replay-only at 4000 steps FAILS content: +.068 [+.042, +.100]. That equals the defective Tamil adapter's
     +.068. Its empties are +.132 (MEASURED: `EB/adapt_gate_K1-kab1b-eval-2-20261204T022144Z.txt`).
   - The prompt-contract fix is supported as *one* cause at 1500 steps. A second mechanism (step count / small replay
     set / frozen EOS head drift) is active.
   - The replay-only arm is the control in several designs (KR3, CUM3 rehearsal), so this matters beyond Tamil.
2. **Methodology invalid for the stated reading: K2 "the language / lexical prior overrides the requested symbol"**
   (`R/NEXT.md` K2 summary; `R/DIRECTION_20261203.md` §1.3, §5).
   - Every K2 evaluation used a prompt that is a window of the *unedited* recording (`R/overnight/contract_audit.md`
     §(c)). The "reversion to the original phone" could be prompt copying.
   - It was not in either recovery batch.
   - It should be re-run with clean prompts before it is used to motivate a language-realisation component.
3. **Under-read: H1.** The handoff reads "binding (alternative A1)". The pre-registered 2×2 in the same file says the
   binding is carried by the **voice prompt**, not the tag. Also, both access paths (table and realigned) are
   equally bound, so the binding sits in the adapted backbone. This changes the next step: speaker / prompt
   decomposition (X2) and multi-donor data (X4) before "mixed-language rows".
4. **Overstated: "ACCESS_RESTORED" read as compositional interface evidence.** Realignment rows contained every tested
   emphatic. It is access by training a dormant feature column. The compositional claim needs Q5 / X6.
5. **Understated: the Tamil table-only result.** ʈ / ɖ ≈ .9 with a frozen backbone is the campaign's best, if
   correlational, evidence for the owner's donor-capability thesis. It is reported only as "Tamil stops are in the
   backbone" (`R/NEXT.md` 02:45).
6. **Overstated by omission: gates reported as PASS** (G9, GK1, PX). Every one carries
   `5c original languages NOT_MEASURED`. Original-language contrast preservation (Hindi retroflexes after Tamil;
   French ʁ after Kabyle ʕ) is exactly where a shared backbone would show interference, and it is unmeasured.
7. **Label inventory used as a capability.** Mixed23 "has q in 8 languages" (uvular 95,768 tokens). In fact q is 96 %
   Korean labels, and the base does not produce a probe-valid q. Any donor set-cover built on layer 2 alone would
   over-count coverage.
8. **Correctly cautious, worth keeping:**
   - The clean-retrain conclusion (no conditioning effect; keep UPB-23), with the rw hour loss stated.
   - LOW_POWER verdicts kept INCONCLUSIVE.
   - The frozen gate rule.
