# Coordinator cross-review of the two independent reviews — 2026-12-04

Inputs:
- `sol/SOL_REVIEW.md` — Codex, model gpt-6.2-sol, reasoning xhigh, sandbox workspace-write with network OFF.
- `opus/OPUS_REVIEW.md` — an Opus subagent run in parallel, which did not read the Sol review.

Both had the same brief (`PROMPT.md`) and the same snapshot, `~/upb-codex-review/evidence/`, text only, taken about
10:00 UTC.

New since the snapshot and read here:
- H1KV (`H1KV.json`, worker A `regression/night/H1KV.txt`);
- R4x and Rx9 on lane 2 (done 10:20 UTC).

PX full gates, TAE and CUM3 are still pending on worker B.

Path prefixes:
- `EA/` = `regression/night/` on worker A.
- `EB/` = `regression/night/` on worker B.
- The local mirrors are under `~/upb-codex-review/evidence/worker{A,B}/regression/night/`.

## 1. Where the two reviews agree (high confidence)

1. **Access by composition is shown, but only to sounds the backbone already has.**
   - Strict holdouts reach ɡ, ʒ and ɲ against the shuffled control, and the result survives clean prompts
     (`EA/Rx_summary.txt`).
   - Neither review accepts this as evidence of new or recombined acoustic capability.
2. **Acquisition works in-language and is cheap.**
   - Tamil B9: ɻ .10 → .81.
   - Kabyle K1: ħ/q/zˤ/ðˤ to .72–.98.
   - Cost: 712–1,746 trainer GPU-s (`EB/acquisition_costs.txt`).
3. **Acquisition ≠ access.**
   - On the adapted backbone the released encoder cannot call the new phones; KR2 realignment can, and the replay-only
     realignment cannot (`EA/KR4_kab_realign.txt`).
   - This shows that a dormant feature column was trained. It does not test composition, because the realignment rows
     contained every tested emphatic. Q5 (held-out emphatic) is the open test.
4. **Selective control: the KC margin recipe is the strongest mechanistic gain.**
   - h judged ħ .396 → .062 at 4000 steps.
   - KC-1500 passes every twin cell.
   - Both checkpoints are INCONCLUSIVE overall, on length / medial ð (`EB/adapt_gate_KC-…txt`).
5. **Generation robustness: a measured menu, nothing integrated.**
   - Measured: tv3 or 2×4→3 guidance, the refit-2 EOS head, prompt window and gain.
   - Not in any candidate; the choice is the owner's.
   - Both reviews say the claims are overstated in places:
     - refit-2 still leaves 3.1 % word empties (joint) and 4.5 % S1 empties (tv3);
     - "no echo increase" is stronger than the detector allows.
6. **Cross-lingual reuse is not established, and the H1 2×2 was under-read at handoff.**
   - The tag has no effect; the voice prompt does.
   - The table path is bound as much as the realigned encoder, so the binding sits in the adapted backbone, not the
     interface.
7. **Every gate PASS carries "5c original-language contrasts NOT_MEASURED".** Original-language contrast preservation
   (Hindi retroflexes after Tamil, French ʁ after Kabyle ʕ) is exactly where a shared backbone would interfere, and it is
   unmeasured.
8. **Labelled inventory is not capability.**
   - Mixed23 "q" is 96 % Korean labels.
   - Real Korean q-onsets have a uvular posterior of .0024, against .68 on Kabyle (`EB/../stit_integration/q_check/`).
   - The base produces a probe-valid q in only .12–.15 of Kabyle words.
   - A set-cover built on label counts would over-count coverage.
9. **Phonetic variety over language count has been stated, never tested.**
   - No experiment varied phonetic breadth at fixed language count and hours.
   - Mixed21/23 were composed for product coverage.
   - Layer 1 (theory) and layer 3 (demonstrated) of the atlas, and the set-cover, were never built.
10. **Integration path:** a generation candidate on Mixed23 + S1 first, then the acoustic candidate after the full gates.
    Both reviews ask for one shared frozen panel instead of more isolated experiments.

## 2. Claims I re-checked myself (verdict)

| claim | source | my check | verdict |
|---|---|---|---|
| Corrected Kabyle replay-only at 4000 steps still FAILS content +.068 [.042, .100] and empties +.132 | Opus §F1 | `EB/adapt_gate_K1-kab1b-eval-2-…txt` lines 34–41 | **CONFIRMED.** Also confirmed: Tamil replay1500 empties +.106 [.073, .140] FAIL (`EB/adapt_gate_B9-ta3-…txt` line 29). Our "root cause SUPPORTED" was overstated: the prompt contract is one cause, and a second mechanism is active (dose, small replay set, frozen EOS head) |
| With the Kabyle voice, candidate hits rise while false alarms stay flat | Opus §C M3 | reran `opus/h1_2x2_hit_fa.py`: q ed .15 → .30, ctl .00 → .00; zˤ ed .30 → .60, ctl .04 → .08 | **CONFIRMED** |
| One shared control text had competing Kabyle prompts; excluding it, the voice effect is +.211 | Sol §C | not re-run; consistent with H1KV's 38 complete pairs | accepted |
| K2 "language prior overrides the symbol" was measured with window-of-unedited-recording prompts | Opus §F2 | `overnight/contract_audit.md` §(c) lists `data/ctrl/*` at 100 % | **CONFIRMED** as a methodology defect; the conclusion is downgraded to "tested with invalid methodology" |
| Tamil ʈ / ɖ ≈ .9 table-only is the best (correlational) evidence of donor reuse | Opus §1 | `EB/acquisition_costs.txt` table4000 ɖ .91, ʈ .88; Hindi is the only donor in `mixed23_exposure.json` | accepted as INFERRED. There is no Hindi-ablation control |

## 3. Where they differ, and how I resolve it

- **Idea counts.**
  - Sol audited 76 ideas: 4 validated, 23 partial, 26 never tested.
  - Opus audited 52: 7 validated, 5 partial, 18 never tested.
  - The difference comes from granularity and from what counts as "validated". Opus counts a gate-level positive as
    partial; Sol splits recipes into separate rows.
  - I merged them in `../../IDEA_INVENTORY.md`, using the stricter label when they disagree.
- **"Tested and genuinely rejected" for cross-lingual reuse.**
  - Opus lists single-donor reuse (H1) as rejected; Sol lists H1 as invalid or insufficient methodology, because host
    positives were never calibrated.
  - **I side with Sol.** The probes have never seen a non-Kabyle speaker produce the marked phone, so a low hit rate in
    hosts may be the evaluator. H1KV (section 4) reinforces this: the base model's hit and false-alarm rates both move
    with the voice.
- **Ejective counts.**
  - Sol reads 84,404 ejective labels from the STIT atlas.
  - Opus finds no kʼ/tʼ/pʼ keys in `mixed23_exposure.json`.
  - Both are right: the two extractors segment differently (201 vs 78 keys). Resolve it with one segmenter
    (`stit.ipa-seg/1`) before any donor decision.
- **Next donor.**
  - Opus says Arabic first, as the second donor of the Kabyle features.
  - Sol says a first tranche of Tamil, Hindi, Kabyle and Arabic, with a matched cross-language test on two families.
  - These are compatible. Arabic is the decisive redundancy test, and Hindi is the cheap one, because Hindi is already in
    Mixed23 and the Tamil probes may be calibratable on it.
- **Rebuild from the English 24-layer backbone.**
  - Both say extend Mixed23 now.
  - Opus adds a consolidation stage: low-LR full continuation on a multi-donor, hours-balanced mixture.
  - Sol adds a matched English-init pilot as an ancestry control.
  - I keep both, in order: the consolidation stage first, and the English-init pilot only if X4-style reuse still fails.

## 4. New evidence after the snapshot: H1KV (pre-registered, `PREREG_H1KV_20261204.md` on worker A)

The design added Kabyle-voice cells (host tag + Kabyle voice) for every control system on the same 38 complete pairs
(q|k 19, zˤ|z 19). There was no training and one seed.

| system | host-voice d (hit / fa) | Kabyle-voice d (hit / fa) | voice effect VE [95 %] |
|---|---|---|---|
| kab+realign (candidate) | .211 (.24 / .03) | .368 (.42 / .05) | +.158 [.000, .324] |
| kab+table | .211 (.24 / .03) | .447 (.50 / .05) | +.237 [.077, .405] |
| kab+upb (released encoder) | .000 | .079 | +.079 [.000, .184] |
| kab+realign_replay | .000 | .026 | +.026 [−.054, .108] |
| base+upb (floor) | .000 (.00 / .00) | −.026 (.16 / .18) | −.026 [−.122, .054] |

Difference-in-differences against the floor, candidate VE minus floor VE: +.184 [−.026, .385].

**Pre-registered reading: INCONCLUSIVE between V1 and V2/V3.**
- V1: the acquired capability is gated by the voice.
- V2 / V3: prompt accent, or a probe artefact.
- The rule needs the lower CI > 0, which fails narrowly.

What the cells already say:
- **The floor's d does not move with the Kabyle voice.** So "a Kabyle voice prompt makes any model produce q / zˤ"
  (pure V2) is not supported.
- **The floor's hit AND false-alarm rates both rise (.00 → .16 / .18).** So the Kabyle voice shifts the probe or the
  accent on *both* the edited and the plain phone in a model that has not acquired the phone. That is the V3 signature.
  The candidate does not show it: its false alarm stays at .05.
- **The voice effect follows acquisition plus a working interface.** It is present on the table path (+.237, CI > 0)
  and absent where the interface cannot call the phone (replay realignment, released encoder).
- **Working scientific reading (not a gate verdict):** the acquired capability is real but expressed mainly under the
  donor's voice (V1-leaning). The Kabyle voice also biases the probe on non-acquired models, so host-voice "hits" are
  partly an evaluator question (M5).
- **Decision under the owner's rule:** the result is INCONCLUSIVE from sample size, so we add independent items before
  any training. Next on worker A: H1KV-x, the same design over the full calibrated pool (≈ 98 pairs), plus the X2
  prompt decomposition. See `../../INTEGRATION_PLAN.md` and `../../UNIVERSAL_BACKBONE_ROADMAP.md`.

## 5. Corrections to our own records (applied in HANDOFF / STATE / NEXT today)

1. "Corrected replay removes the damage; root cause SUPPORTED" becomes **"one cause, supported at 1500 steps for
   Tamil content; replay-only still fails completeness (Tamil 1500, Kabyle 4000) and content (Kabyle 4000)"**.
   Replay-only is not a harmless control arm.
2. "H1 → alternative A1 (bound to the Kabyle condition)" becomes **"binding carried by the voice prompt, located in
   the adapted backbone (table = encoder). Floor-controlled voice effect INCONCLUSIVE (H1KV); host-voice hits are not
   evaluator-validated"**.
3. "ACCESS_RESTORED" stays as written. Add: **"not evidence of composition; the realignment rows contained the tested
   phones (Q5 open)"**.
4. K2 "the language prior overrides the symbol" is now **tested with invalid methodology** (overlapping prompts), and
   is not to be used as motivation for a language component until it is re-run on clean prompts.
5. Gate PASS wording: **always add "5c NOT_MEASURED"** in summaries, not only in the gate file.
6. "Head refit removes empties" becomes **"removes long trails; leaves 3–5 % empties on short items under some
   rules"**.
7. Coverage claims: **label counts are layer 2 only.** Korean "q" is not a uvular capability.

## 6. Questions for an optional focused second-opinion review (do NOT launch a broad review)

Prepare a compact dossier (H1 + H1KV tables, KR4, KC gate, the replay-only failures, atlas q check) only if H1KV-x and
X2 leave these open:
1. Is the voice gating (V1) expected from LoRA acquisition on single-speaker-population data? Which minimal objective
   change gives speaker-invariant acquisition (cross-speaker margin, prompt dropout, speaker-adversarial)?
2. Why does replay-only training damage completeness at 1500–4000 steps on corrected rows (frozen `out_eos` + drifting
   states?), and does the same mechanism inflate the acquisition arms' empties?
3. Is there a cheaper decisive test of "variety vs count" than the X4 multi-donor arm?
