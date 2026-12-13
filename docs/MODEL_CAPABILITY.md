# UPB as a usable model: capability snapshot (2026-12-12; existing evidence first, gaps named)

Two questions are kept apart (`docs/RELEASE_POLICY.md`): **A — is there a usable multilingual phonetic TTS model?**
and **B — does it compose and accumulate phonetic capabilities?** This file answers A. The research results of B
(`FINDINGS.md`) are quoted only where they limit A. "Universal10" does not exist: no checkpoint covers ten validated
languages in the UPB-native line.

## 1. The candidates
| | G0 — public preview `v0.1.0` | **G1 — W2-HYBRID (research anchor)** |
|---|---|---|
| what | UPB encoder (0.89 M parameters) over the FROZEN Mixed23 backbone | backbone TRAINED with the UPB hybrid encoder from the open English 24-layer foundation |
| languages trained | 23 (am cs de en es et fr ha hi it ko lg nl pl pt ru rw sn sw tr xh yo zu) | **7: cs en hi it sw xh yo** |
| size | encoder 3.6 MB + Mixed23 backbone | backbone 316.0 M parameters (transformer 302.1 M, flow net 9.8 M, conditioner 4.1 M) + encoder 0.86 M; float32, about 1.27 GB of weights |
| input | IPA segments → articulatory features; text through espeak-ng G2P in its script | IPA segments → feature schema v3 (`upbn/schema_v3.py`); no text tokenizer |
| inference path | public script + the runtime's phoneme serving code; runs on CPU | inference export + standalone loader `inference/upb_tts.py`, verified against the reference evaluator on 2026-12-12 (section 3); no loader in the public runtime |
| status | PUBLISHED research preview | not released; candidate `v0.2.0-preview.1` in preparation |
The acquisition arms (Kabyle; 1,000 steps from G1) are SEPARATE checkpoints: each holds one acquisition and a
regressed stop head. **No checkpoint holds the seven languages plus an acquired capability that passed its gates**;
Kabyle is therefore not a supported language of any candidate.

## 2. G1 on its seven languages (standard evaluation of 2026-12-10; EMA weights, guidance 2, two seeds)
Phone error rate by free phone recognition; the "real-speech floor" is the same recogniser on real recordings of
the language (the best a perfect synthesiser can score here). Source: `runs/W2-HYBRID/eval_final_ema/recognition.json`
on worker 1.
| language | phone error [95 % CI over utterances] | real-speech floor | utterances | generations at the frame cap | duration against the reference (median ratio) | reading |
|---|---|---|---|---|---|---|
| it | 0.191 [0.178, 0.202] | 0.191 | 56 | 0 | 0.83 | at the floor |
| en | 0.171 [0.153, 0.203] | 0.202 | 60 | 1 | 1.16 | at the floor |
| cs | 0.224 [0.204, 0.268] | 0.207 | 46 | 0 | 0.96 | at the floor (interval contains it) |
| sw | 0.271 [0.244, 0.345] | 0.263 | 42 | 0 | 0.91 | at the floor |
| hi | 0.524 [0.507, 0.544] | 0.547 | 60 | 1 | 1.02 | at the floor — but the floor is so high that the recogniser says little for Hindi |
| xh | 0.416 [0.355, 0.473] | 0.366 | 60 | 2 | 0.93 | near the floor; weak evaluator |
| yo | 0.441 [0.407, 0.460] | 0.446 | 60 | **19 (0.32)** | 1.23 | intelligibility at the floor; **stopping unreliable** |
| rw (NOT trained) | 0.351 [0.298, 0.391] | 0.484 (10 real utterances) | 20 | 0 | 1.02 | zero-shot row; not a supported language, floor poorly estimated |
- Raw (non-EMA) weights of the same step: same error rates, many more generations at the cap (en 20 of 60, yo 25,
  xh 8): **the EMA weights are the ones to export.**
- After a Kabyle acquisition the seven languages keep their error rates (seen arm, EMA: cs 0.216, en 0.213, hi 0.516,
  it 0.185, sw 0.277, xh 0.335, yo 0.479 on 24 utterances each: intervals mostly contain the parent's — not an
  equivalence) and stopping regresses (yo 9 of 24 at the cap).
- Utterance length: the panel's items are up to about 19 s (the 240-frame cap); nothing longer was generated.
- Speed (incidental, research evaluator, one item at a time, model load included, GB10 GPU): 6,203 s of audio in
  2,729 s of wall time (0.44 × real time); a Kabyle run 711 s of audio in 141 s (0.20). Not a benchmark: no streaming
  path, no memory measurement, no CPU figure.

## 3. Capability matrix (G1 = W2-HYBRID unless stated)
| capability | status | evidence / what is missing |
|---|---|---|
| Intelligible synthesis of cs, en, it, sw from IPA | **MEASURED: at the evaluator's real-speech floor** | table above; no listening score |
| hi, xh, yo intelligibility | MEASURED-WEAK | at the floor, but the floor is 0.37-0.55: the recogniser cannot certify these languages |
| Stopping (EOS) on cs, en, hi, it, sw, xh | MEASURED: 0-2 generations of 42-60 at the cap (EMA) | free-running, items ≤ 19 s |
| Trailing non-speech after a normal stop; stop frame against the seed | **MEASURED 2026-12-13: weakness** | 1.59 s on average over all 178 normal stops (median 1.08 s; an earlier figure of 1.3 s came from a conditioned subset and is superseded) against about 0.65 s in real recordings; 32 % of generations stop at a frame shared by five or more sentences of the same seed (G0 13 %, Mixed23 5 %); no threshold fixes it without cutting speech (`reviews/20261213_release/STOP_FRAMES.md`) |
| Stopping on yo | **FAILED**: 19 of 60 at the cap | a stop-head refit was studied, none passed its controls (`docs/EOS_PLAYBOOK.md`) |
| Language-specific contrasts of the seven languages | NOT MEASURED in G1 | pair probes exist for Kabyle only; earlier probes (voicing, Czech ř, Xhosa clicks, tone) were built for the legacy line and are not run on G1 |
| Naturalness, listening quality | NOT MEASURED | no listening test of G1 on its languages; the packs made so far are about the Kabyle experiments |
| Voice cloning / speaker preservation | NOT MEASURED | the evaluation prompts each item with 5 s of the same speaker; no speaker-similarity score was computed (STIT's direct runner can, in its own environment) |
| Long utterances (> 19 s) | NOT MEASURED | evaluator cap 240 frames |
| Speed, memory (GPU) | **MEASURED** (one GB10, float32, single utterance, 12 items) | real-time factor 0.166, 24 ms to the first frame, 1.56 GiB peak GPU memory, 1.1 s load; model file 1.27 GB (316.0 M + 0.86 M parameters). CPU speed and batching NOT MEASURED |
| Reduced precision (bfloat16 backbone) | INVESTIGATED, NOT OFFERED | real-time factor 0.141, 1.28 GiB, but 7 of 12 items end at another frame count than float32: a different generation that needs its own regression |
| Inference outside the research tree | **DONE and VERIFIED** | `inference/upb_tts.py` with the upstream `pocket-tts` package: 12 of 12 items give the reference evaluator's samples exactly (`releases/v0.2.0-preview.1/RELEASE.json`). The public runtime (mynah-s2s) has no loader for G1 |
| IPA frontend | PARTIAL | the model takes IPA; text → IPA is the user's (espeak-ng for European languages; the African G2P tables of the runtime project); G1's schema v3 parser has no public wrapper |
| Kabyle (acquired in a separate arm) | EXPERIMENTAL, separate checkpoints | marking of emphatics established; q partial; stopping regressed; not in G1 |
| Held-out composition, sequential acquisition | RESEARCH (question B) | `FINDINGS.md`, `docs/NEXT_CYCLE.md` |

## 4. Against the earlier models (EU14, AFR7, Mixed23, G0)
### 4.1 Matched panel, MEASURED 2026-12-12 (`tools/release/matched_panel.py`; evidence `reviews/20261212_release_validation/`)
The same 94 items (12 per language, the campaign's preservation panel), IPA strings, voice prompts, seeds 11 and
29, guidance 2 and a 240-frame cap through three systems; one recogniser and one scorer for all. G1 = the release
candidate through the standalone loader (EMA weights). Phone error rate; in brackets generations at the cap of 24
(20 for rw). The recogniser's real-speech floor is beside each language; **a floor above 0.30 means the language is
UNCALIBRATED on this recogniser** and its row decides nothing.
| language | real floor | G1 | Mixed23 | G0 (`upb-23` over Mixed23) | reading |
|---|---|---|---|---|---|
| it | 0.178 | **0.173** (0) | 0.195 (0) | 0.205 (0) | G1 at the floor, lowest |
| cs | 0.211 | **0.211** (0) | 0.246 (2) | 0.215 (0) | G1 at the floor, equal to G0 |
| en | 0.239 | **0.206** (1) | 0.217 (0) | 0.230 (0) | all three at the floor |
| sw | 0.298 | **0.261** (0) | 0.374 (0) | 0.307 (0) | G1 lowest; Mixed23 0.08 above the floor |
| xh | 0.348 (uncalibrated) | 0.330 (1) | 0.474 (3) | 0.445 (0) | not decided |
| hi | 0.531 (uncalibrated) | 0.515 (1) | 0.508 (0) | 0.515 (2) | not decided |
| yo | 0.454 (uncalibrated) | 0.479 (**7**) | 0.486 (2) | 0.479 (0) | not decided for content; G1 stops worst |
| rw (not trained in G1) | 0.484 (uncalibrated) | 0.351 (0) | 0.461 (0) | 0.469 (0) | not decided |
| generations at the cap, all | — | 10 of 188 | 7 of 188 | 2 of 188 | G0 stops best |
| wall time per second of audio (with voice encoding) | — | 0.173 | 0.185 | 0.178 | equal |
What this supports: on the four languages the recogniser can judge (it, cs, en, sw), **G1 is at the real-speech
floor and not worse than Mixed23 or G0 on any of them** (lower by 0.02-0.11 than Mixed23; intervals per language
are about ±0.03-0.05 at 24 utterances, so "not worse" is the claim, not "better"). What it does not support: any
statement on hi, xh, yo, rw; naturalness; cloned-voice similarity; long utterances. **Stopping is G1's measured
weakness** (yo 7 of 24 at the cap against 0-2 for the released models).
Limits: 12 items per language; one recogniser (the legacy line's word-error recogniser is not run here); G1 was
trained on a pool that shares corpora with this panel's languages (held-out sentences, same corpora).

### 4.2 Before the matched panel (kept: what was said from non-matched evidence)
The legacy models were evaluated on other panels, with another frontend and other scorers:
- G0 (`upb-23` over Mixed23) reports phone error 0.345 over 23 languages against Mixed23's own 0.349 on its panel,
  and 0.2 % of generations that never end: G0 inherits Mixed23's 23 languages and its stopping. It is the broader and
  the only RELEASED UPB model today.
- G1 covers 7 languages, 6 of them also in Mixed23 (cs en hi it sw yo; xh as well: 7 of 7 overlap). Whether G1 is
  better or worse than Mixed23 / G0 on those is unknown. The decisive measurement is the same 808-item panel, the same
  recogniser and the same prompts through Mixed23 and `upb-23` (planned below).
- G1's advantage is structural, not yet a quality claim: its backbone is trained WITH the feature encoder from an
  open foundation, so new sounds can be acquired (Kabyle arms), which G0 cannot do (its card: "no new sounds").

## 5. Release-readiness of G1 as an experimental preview
Supported today by evidence: intelligible synthesis at the evaluator's floor on four languages (cs en it sw) and,
with a weak evaluator, three more; reliable stopping on six of seven with EMA weights.
**Not ready**, in order of weight:
1. ~~No inference export and no loader outside the research tree~~ — closed on 2026-12-12: export verified against the anchor (12 of 12 identical), standalone loader verified against the evaluator (12 of 12 identical).
2. No listening evidence and no speaker-similarity score. The matched comparison now exists (section 4.1): on it,
   cs, en, sw G1 is not worse than G0 / Mixed23 by the recogniser; G0 covers 23 languages and stops better.
3. yo stopping fails; hi / xh / yo intelligibility rests on a weak evaluator.
4. No speed / memory figure, no long-utterance check.
Assessment (12 December; SUPERSEDED on 13 December: the candidate `v0.2.0-preview.1` is complete, staged and waits only for the owner's listening and approval — `releases/v0.2.0-preview.1/DECISION.md`): **G1 is a credible experimental-preview CANDIDATE, not yet a release candidate.** The honest product
today is G0 (public, 23 languages); G1 is the research anchor of the line that can learn new sounds.

## 6. Evaluations that close the gaps (planned; GPU within the remaining authorisation, after cycle NC1)
| # | evaluation | cost | closes |
|---|---|---|---|
| 1 | Matched panel: the 808 standard items through Mixed23 and `upb-23` (public files, same prompts and recogniser) | about 0.3 GPU-hours + CPU scoring; needs the G0 inference script on the worker | section 4 |
| 2 | Speaker similarity of G1's existing 808 generations against their prompts and against other speakers (STIT direct runner) | CPU; needs its environment on a worker | cloning |
| 3 | Listening pack "G1 as a TTS": per language real recording / Mixed23 / G0 / G1 on the same sentences and voices, plus failures (yo caps) | generation as in 1; owner's listening | naturalness, section 4 |
| 4 | Long utterances and speed: 20 items of 25-40 s per language with a raised cap; wall time and peak memory, GPU and CPU | about 0.2 GPU-hours | runtime figures |
| 5 | Export + minimal loader (EMA weights, encoder, configuration; a script like G0's `upb_tts.py`) with a byte-identical check against the evaluator | CPU | point 1 of section 5 |
State on 2026-12-12: item 5 DONE; the speed and memory part of item 4 DONE (GPU, short items); item 1 DONE on the preservation panel (94 items, two seeds: section 4.1; the 808-item panel is not run); items 2, 3 and the long-utterance part of 4 not run.
