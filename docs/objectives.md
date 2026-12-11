# Objective and hypotheses

UPB is not a multilingual fine-tune of a TTS model. The object of study is a **shared phonetic backbone** that can:
1. acquire a phonetic capability from real speech of a donor language;
2. reuse it in other languages and with other voices;
3. compose phonetic identities and modifiers, including combinations never trained;
4. acquire missing capabilities incrementally, preserving the existing ones;
5. use one shared model (no per-language models) with minimal dependence on language conditioning and on the voice prompt;
6. stay efficient at inference (no added modules, one model).
Pocket TTS (a flow-matching backbone) is the experimental foundation today; UPB's claims are about the phonetic
interface and the acquisition method, and should survive a change of backbone.

## Hypotheses, status, and the experiment that decides
| hypothesis | status | decided by |
|---|---|---|
| A capability is acquired in a short continuation without losing the parents' languages | acquisition of SEEN contrasts MEASURED (q replicated across seeds; zˤ as a marked rate); phone preservation INCONCLUSIVE (underpowered); stopping on the parents' languages: MEASURED regression | powered preservation panel over several seeds |
| The factorised encoder lets the backbone COMPOSE base + modifier for a held-out segment | HYPOTHESIS (a one-seed held-out zˤ marked rate is MEASURED; consonant identity, mechanism, replication and valid controls pending) | replications; causal table; joint holdout; identity; relational parent |
| Composition holds beyond the modifier lane (place + manner) | open | q held out |
| Composition needs phonetically true features, not only a consistent code | open; the historical shuffled control cannot answer | relational shuffled parent against the hybrid one |
| An acquired capability is accessible from other voices | INCONCLUSIVE (q marked recall 0.26-0.47 under host voices against 0.61-0.79 under donor-language voices, but the probe's validity under voice shift and speaker similarity are not validated) | probe validity under voice shift first; then matched-timbre data |
| Stopping can be restored by refitting the 1,025-parameter head on the model's own states | hypothesis | head refit with free-running confirmation |
| Several donors of one feature reduce the binding to one donor's voices | never tested | needs an admitted second donor |

What is demonstrated and what is not: `../FINDINGS.md`. Ideas tested, invalidated or never run: `IDEA_INVENTORY.md`.
