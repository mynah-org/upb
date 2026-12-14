# Owner's decisions and their reasons, in date order

Current binding decisions are in `STATE.md` ("owner decisions") and `PLAN.md` sections 0, 8 and 12. This file
gives the chain that led to them, including decisions taken before UPB had a repository. Paraphrased in
English from the owner's messages (session archives of the development machine; mostly Italian) and from
records. RECALLED = taken from the archive or the agent's notes without a repository record; otherwise RECORDED.
A decision here does not authorise anything today: authorisations are in `STATE.md`.

## November: the phoneme line

| date | decision | reason given |
|---|---|---|
| 19 Nov | Published voices and samples use consented voices only: the foundation publisher's predefined voices, published prompts of community models, CC0 voice donations. Clones of corpus speakers are for the lab | a recording licence is not consent to clone; no person names in a public repository |
| 20 Nov | Try phoneme input on the small foundation model, single model for many languages, permissive licence, commercial use possible; the small model first, heavier models later | a public project had shown the method works on this foundation; small models mean small training and one model instead of many per-language deltas (RECALLED) |
| 20 Nov | The training recipe lives in the owner's repository with the owner's scripts, for European and African languages alike | independence from another project's scripts (RECALLED) |
| 21 Nov | Use open-source tools where they cover the need (espeak-ng for European languages); write our own tool and data where they do not or where licences are unclear (African rule tables) | "so we are independent and can publish easily" |
| 21 Nov | Code (training, G2P, tools) on the code host; weights and phoneme tables on the model hub; the hub card points to the repository | clean separation of data and tools (RECALLED) |
| 21-22 Nov | Our own phonemiser path, batched, without external processes at serving time; keep G2P maps for languages not yet supported | latency and licence; future languages (RECALLED) |
| 23 Nov | Do not build a growing list of fragile per-word fixes: a context-aware phonological frontend, with a reliable evaluation tool reusable for other languages | (RECALLED) |
| 24 Nov | Reuse the project's own training pipeline before proposing anything new | the agent had started designing a new loader although staged recipes already existed |
| 25 Nov | The data-integrity failure of the mixed run is a critical correctness failure; every conclusion drawn from it is retracted; safeguards become mandatory | — |
| 25 Nov | Write training audits as plainly named documents linked from the plan | so evaluations are remembered (RECALLED) |
| 26 Nov | Stage-by-stage GPU authorisations with caps (typically 120 GPU-minutes per machine), a stop for review at each milestone, no push | cost control and review before continuation |
| 28 Nov | Stop comparing model versions by error rate; investigate phonetic capability first ("correct IPA, wrong sound") | the owner's own listening of the Spanish trill |
| 28 Nov | A full production-lifecycle preflight before any matched experiment trains; STOP on the fourth preflight | two launches lost to harness defects |
| 28 Nov | Do not escalate automatically from a null frozen-vector result to adapters | a null there would not show the capability absent |
| 28 Nov | Two-machine rules: both workers are research resources of equal standing; arm isolation; never silently weaken a failed gate; proactive use of idle resources | — |

## December: UPB

| date | decision | reason given |
|---|---|---|
| 1 Dec | Stop building one evaluator per project: consolidate quality and phonetic evaluation into STIT, with explicit PASS / WARN / FAIL / INCONCLUSIVE per dimension, originals preserved, existing tools preferred to custom heuristics | defects were being found by ear instead of by tooling |
| 2 Dec | Publish Mixed23 inference weights as a tag and branch of the existing multilingual hub repository, and the UPB encoders as a new hub repository; the PDF report stays private | — |
| 2 Dec | The Italian runaway generations get a cheap serving-side fix now; the cause in the fine-tunes is to be understood later and noted in the plan | (RECALLED) |
| 4 Dec | The goal is phonetic VARIETY (feature redundancy across donors), not language count | — |
| 4 Dec | Constructive research persistence: a negative result leads to a changed mechanism, not to abandonment; two mechanism-change programmes launched | `docs/history/NEXT_LOG.md` line 2868 |
| 4 Dec | All work is the owner's own, on local machines, with open models and CC / open datasets; the phoneme tables must be the owner's own (MIT). If any table is derived from a restricted source, redo it | provenance for a possible scientific publication; led to the relabel of the nine African languages |
| 4 Dec | Unify the G2P pack roadmap with the donor roadmap; design feature schema v3 | — |
| 4 Dec | No bulk listening: automated triage first | the owner cannot judge languages they do not speak; tools exist for that |
| 5 Dec | Enforceable safeguards, "not more prose" | repeated process errors |
| 9 Dec | Accept the review's findings on the "new UPB"; recover the inference and training contract with fail-closed gates before any new result | defects found in the weekend's runs |
| 9 Dec | Restore full resumable checkpoint milestones for the wave parents once storage allows | — |
| 9 Dec | A parallel CPU-first track extending STIT toward multilingual phonetic, articulatory, acoustic and prosodic evaluation, with a kept list of candidate projects | one recogniser cannot measure most contrasts |
| 10 Dec | Consolidate before any new arm; treat the matched replay-only result as important: part of the retention damage comes from the continuation recipe, not from acquisition | — |
| 10 Dec | One persistent audit ledger for all findings of all reviewers and of the coordinator | fear that patch-and-smoke cycles lose findings or close them too early |
| 10 Dec | Both workers must be able to run through the night without the development machine; budget 26 → 36 GPU-hours | — |
| 11 Dec | UPB moves to its own public repository; standing GO for ordinary reviewed commits and pushes to it and for related documentation; separate approval for model releases, history rewrites, sensitive material | the agent subscription ends on 14 December; work continues with other agents |
| 12 Dec | Legacy generations (EU14, AFR7, Mixed21, Mixed23) are legacy: not resumed; published and verified weights need not occupy local storage; no full historical trajectories without a reason; also retire redundant local finals after publication and dependency checks (proposal first) | storage; current UPB starts from the English foundation |
| 12 Dec | Three artefact classes (stable release, research anchor, experimental); periodic consolidation; never blindly merge independently trained weights | — |
| 12 Dec | Storage is recovered by a narrow manual allowlist procedure, not by more reviews of a general pruner | nine review rounds, zero bytes recovered |
| 12 Dec | W2-HYBRID is the primary research anchor, W2-HYBRID-P2 the independent alternative, W2-FLAT the scientific control | — |
| 12 Dec | Judge two objectives apart: (A) a usable multilingual phonetic TTS family, (B) universal, compositional, incremental phonetic research. A failed composition experiment must not block a preview; a preview never claims (B) | — |
| 12 Dec | STIT remains a general-purpose toolkit, not a UPB evaluator; independent verification is a permanent policy across the three repositories; do not rewrite public history merely to remove reported personal paths | — |
| 13 Dec | Freeze, do not delete, the replay line; priority to no-training measures and cheap probes; about 40 GPU-hours as a POTENTIAL allocation inside the hard cap of 180 (140 soft), each block dependent on prior evidence; no queueing of experiments merely to avoid idle GPUs | the critical review of the direction |
| 13 Dec | **The mission** (`PLAN.md` section 0): not a return to Mixed23 and not simply another multilingual TTS; one universal backbone with shared, controllable, compositional phonetic representations from few representative languages; Mixed23 / UPB-23 and per-language adapters are baselines only; IPA inventory coverage is not generalisation; implementation, recipe, representation and architecture may be questioned, the scientific problem may not be replaced by an easier one; preserving the objective does not protect single hypotheses from falsification | — |
| 13 Dec | Trainer: fault injection at every interruption point; an interruption must never make the last valid checkpoint unusable; numerical identity is not binary file identity — do not change serialisation to obtain equal hashes; no deployment before review and runtime validation | the power cut of 9 December |
| 13 Dec | The interface between encoder and backbone must make composition structurally possible; verify geometric separation of feature groups, not only separate normalisation; distinguish fine-tune replication from anchor replication; do not expand the plan further | the flat-against-hybrid result |
| 13 Dec | Coordination passes to another agent, with an independent high-effort reviewer as permanent co-investigator | — |
| 14 Dec | Publication of G1 as `v0.2.0-preview.1` (the owner's explicit approval of the exact artefact) | `releases/v0.2.0-preview.1/DECISION.md` |
| 14 Dec | Punctuation splitting at inference is not a satisfactory answer to fast speech and weak pauses; design the next UPB evolution to learn both phonetic composition and temporal / prosodic realisation | the owner's listening of G1 |
| 14 Dec | Clarify the frontend strategy: the owner-authored MIT tables were made for languages lacking adequate permissive/commercial alternatives; `cs/en/hi/it` historically remain on declared eSpeak-ng routes. The first matched G1.1 frontend intervention should replace only `sw/xh/yo` with the reviewed MIT routes, preserving the other four routes; an all-MIT frontend for those four is a separate optional workstream and must not block prosody research | preserve a clean causal comparison and move the experiment forward without inventing tables |
| 14 Dec | Build this historical memory | the G1 metadata recovery showed that the new coordinator had inherited the state but not the history |

## Standing constraints (unchanged through every handover)

No training, deployment, budget increase or upload without the owner's explicit GO, each time; published
voices consented only; datasets, audio, weights and model runs only on the workers; never kill by pattern;
never delete results (move aside); never weaken a failed gate; no waiting by polling; commits in English
without any agent attribution, authored by the owner; nothing private (hosts, addresses, home paths, person or
client names) in a public repository.
