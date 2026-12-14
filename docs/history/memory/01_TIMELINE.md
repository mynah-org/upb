# Timeline, 20 November - 14 December 2026

One line per period. "Record" names where the detail is. Dates are local (CET) unless a record says UTC.
Labels: see `README.md`. Everything here is RECORDED unless marked.

## A. The phoneme line in the runtime repository (20 - 28 November)

| date | what happened | record |
|---|---|---|
| 20 Nov | The idea: a compact Pocket TTS that reads IPA instead of orthography, one model for many languages, inspired by a public African-languages TTS project that had shown the method on the same foundation. First single-language Italian tests the same day. Owner's conditions: our own training scripts, our own code in the public repository, weights and phoneme tables on the hub | owner messages of that day (RECALLED from the session archive); runtime repo `docs/phoneme-tts-training.md` §1 |
| 20-21 Nov | Staged recipes: European line s1…s9 (Italian first, then Spanish, French, German, …, 14 languages) and African line a1…a6 (branching from the four-language checkpoint s3@5000). Decision to replace research-licensed African G2P data with our own rule tables | training record §1.2-1.3; file 03 |
| 21-22 Nov | Publication of the two models (EU14 = s9@15000, AFR7 = a6@11000); batching and serving work; our own phonemiser path | training record §1.5; `docs/MODEL_REGISTRY.md` |
| 23 Nov | G2P atlas (resource tiers, agreement with dictionary data), causal contrast tests (s9 against s10), gold word set | runtime `.work/g2p-atlas-2026-11-23.md`, `.work/phon-causal-2026-11-23.md` |
| 24 Nov | "V3": first attempt to train all 21 languages together from the English foundation, 0 → 15,000 steps. Frontend 2 and the 4006-piece tokenizer introduced | runtime `.work/PLAN-v3-2026-11-24.md`; training record §2.2-2.3 |
| 25 Nov, 06:45 | **The V3 run is found INVALID**: no African row was ever loaded (audio missing on that machine, latents present). All mixed-language conclusions WITHDRAWN. The data gate becomes mandatory | training record §4; file 06 |
| 25 Nov | Valid Mixed21 trajectories: V3m (from the foundation) and B2 (progressive from the European model, 70 % African samples). Stages R, S: R2@13000 becomes the best fully evaluated unified checkpoint | training record §3.3-3.11 |
| 26 Nov | Stage T (EMA weights), stage U (phoneme-aware sampling A/B), stages V-W: the models often **do not stop** (30 s cap, 15-35 % of African items). Root cause traced to end-of-speech targets with trailing silence; recovery by refitting only the stop head (D1) → R2h | training record §3.12-3.17; `docs/EOS_PLAYBOOK.md` |
| 26-28 Nov | STIT is born as the place for the integrity checks (data gate parity, EOS supervision audit); version 0.1.0 prepared on 28 November | file 07 |
| 27 Nov | Mixed21 V2 release staging (R2h); evaluator inventory, speaker calibration, CTC tail prototype, prompt-intervention studies (nine review reports) | runtime `.work/reviews/2026-11-27_*`; training record §3.18 |
| 28 Nov, morning | Mixed23 pilot: Xhosa and Shona added (arms N, A, A′ from R2@13000, to step 14250). **N@14250 is the later "Mixed23"** | training record §3.19 |
| 28 Nov, 11:24 | **The observation that started UPB**: the owner listens to Spanish "perro" — correct IPA in, tap out, no trill. The capability audit follows: the language never reaches the network; two languages that write different sounds with one symbol cannot be separated | runtime `.work/reviews/2026-11-28_phonetic_capability_audit.md`; file 02 |
| 28 Nov, afternoon | Experiment B (additive language embedding) fails twice on harness defects and is stopped by the owner before any valid arm; F1 (one frozen-backbone vector for the trill) runs 231 steps, inconclusive | runtime `.work/HANDOFF-UPB-2026-11-28.md`; file 05 |
| 28 Nov, night | "UPB V3 workspace": capability packs, routes, composition specification (design and CPU prototypes) | runtime `.work/upb-v3-20261128/`; file 05 |

## B. UPB generation 0: encoders over frozen Mixed23 (29 November - 6 December)

| date | what happened | record |
|---|---|---|
| 29 Nov | A rented GPU day (phases 1-9): steering, residuals, factorised prototype, codec oracle, quantity (length) studies on independently annotated data. Then evacuation to the two workers and a dual-worker campaign with persistent queues | `EXPERIMENTS.md` "Vast/Ada Phases", `legacy_vast_audits/`, `scripts/vast_phase1_9/`; `docs/history/README_20261129.md` |
| 30 Nov | Integrity reset after a cross-review; several agents' ideas compared; the coordinating agent changes (takeover handoffs) | `docs/history/SESSION_HANDOFF_20261130*.md`, `CORRECTED_CAMPAIGN.md`, `EXECUTION_RECOVERY_20261130.md` |
| 1 Dec | First research report: held-out phones, causal feature steering, the encoder as a drop-in input stage, Tamil as a language outside the backbone; near-silent outputs traced to near-silent voice prompts (found by ear) | `docs/history/REPORT_20261201.md` |
| 2 Dec | **Publications**: Mixed23 inference weights (branch and tag on the multilingual hub repository) and the UPB encoders `v0.1.0`. Italian "runaway" generations found; a serving-side short-safe fix | `docs/MODEL_REGISTRY.md` generation 0 and legacy tables; `docs/history/NEXT_LOG.md` lines 1233-1264 |
| 3 Dec | Direction document; STIT consolidation onto an integration branch; EOS guide after the second occurrence | `docs/history/DIRECTION_20261203.md`; `docs/EOS_PLAYBOOK.md` |
| 4 Dec | Two-track plan (worker A: universal backbone roadmap U1-U8; worker B: integration), donor atlas, Kabyle and Tamil acquisition, idea inventory, **relabelling of all nine African languages from the owner's own MIT tables**, STIT-first measurement policy, feature schema v3 designed | `docs/history/NEXT_LOG.md` lines 2798-3440; `docs/IDEA_INVENTORY.md`; `docs/history/UNIVERSAL_BACKBONE_ROADMAP.md` |
| 5 Dec | Overnight plan and close-out; another coordinating agent takes over for the weekend | `docs/history/CONSOLIDATION_20261205.md`, `PLAN_20261205.md`, `CODEX_HANDOFF.md` |
| 6 Dec | Independent research review finds defects in the weekend's training and inference of the "new UPB" | `reviews/20261206_neon_antigravity/` |

## C. UPB generation 1: UPB-native, from the English foundation (9 - 14 December)

| date | what happened | record |
|---|---|---|
| 9 Dec | **Campaign R9**: recovery of the inference and training contract after the review (inference overlay, prompt leak, missing conditional dropout, schema collisions all confirmed). New trainer `upbn/` revision 2, fail-closed evaluator. The seven-language pool `r9pool7s` is built and admitted. Wave 1 and wave 2 parents. Power cut on worker 1 in the evening | `docs/history/NEXT_LOG.md` from line 3699; `reviews/20261209_r9_recovery/` |
| 10 Dec | Consolidation before new arms; two independent reviews of the trainer; **one audit ledger** for all findings; corrective phase, revision 3; autonomous overnight campaign; budget 26 → 36 GPU-h | `reviews/20261210_*`; `docs/history/OVERNIGHT_PLAN_20261210.md` |
| 11 Dec | Listening laboratory; campaign report; gap cycle; **migration to the standalone public repository** | `reviews/20261211_*`; `docs/reproducibility.md` "Publication" |
| 12 Dec | Storage recovery by manual allowlist; legacy generations declared legacy; W2-HYBRID designated primary research anchor (later "G1"); release policy, three-repository boundaries; Track S (supervised expansion) opened beside Track C (composition) | `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, `docs/RELEASE_POLICY.md`, `docs/ECOSYSTEM.md`, `docs/SUPERVISED_TRACK.md`, `docs/history/PLAN_20261212.md` |
| 13 Dec | Critical review of the direction; mission written as `PLAN.md` section 0; replay line frozen; no-training measures M1-M9; research synthesis (`PLAN.md` 13); trainer branch `trainer-rev8a` reviewed three times, not deployed; coordination handed to another agent | `PLAN.md` 6-13; `STATE.md`; `reviews/20261213_*` |
| 14 Dec | G1 published as `v0.2.0-preview.1`; prosody line opened; G1 metadata recovery and its correction (the exact source join); this folder | `reviews/20261214_prosody/`; `releases/v0.2.0-preview.1/` |

## The three breaks worth remembering

1. **25 November**: a whole "mixed" training had trained on half the data. Since then nothing trains without a
   gate that runs every row through the real loader and a counter of what the loop actually consumed.
2. **28 November**: correct IPA, wrong sound. Intelligibility scores had never seen it. Since then phonetic
   claims need contrast-specific measures or listening, and the project's question became representation, not
   language count.
3. **9 December**: generation 0 (encoders bolted onto a frozen multilingual model) was abandoned as the basis;
   UPB restarted from the English foundation with its own encoder and trainer. Nothing current depends on the
   Mixed line (VERIFIED on 12 December, `docs/GENEALOGY_AND_RELEASE_ROADMAP.md` section 2).
