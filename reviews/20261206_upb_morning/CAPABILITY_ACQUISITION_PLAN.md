# UPB-native incremental capability acquisition — bounded pilot

Status: prepared, not launched. No GPU training should start until the data and
evaluator gates below are green. This plan uses the existing UPB trainer and
STIT contract; it creates no new queue or orchestration system.

## Question

For a capability that the parent does not reliably realise, what is the
minimum trainable scope that acquires it while preserving existing abilities
and making the capability accessible through canonical phonetic input rather
than through a donor-language or speaker shortcut?

The primary distinction is:

1. access to a capability already in the acoustic parent;
2. acquisition of a genuinely missing acoustic capability;
3. independent reuse of that capability in another language, speaker and
   context.

## Arms

All three arms use the same parent checkpoint, data exposure, speaker-disjoint
panels, seed, optimizer family, EOS masks, prompt contract and canonical
feature schema. No language-specific acoustic adapter is allowed in the
primary comparison.

| arm | trainable scope | causal interpretation |
|---|---|---|
| A | UPB encoder only; acoustic backbone frozen | interface access / representation realignment only |
| B | UPB encoder plus pre-registered selective acoustic layers | minimum acoustic capacity required |
| C | joint encoder/backbone update plus capability-balanced replay | full acquisition with preservation control |

The first common parent candidate is the preserved C reduced-LR cumulative-4K
checkpoint, with original C 4K as a parent sensitivity control. It is not a
release or scientific promotion. If the checkpoint-contract audit finds the
parent unsuitable, use the preserved original C 4K instead and record that
fork explicitly.

## Donor and target capability panel

Use the smallest panel that covers independent capabilities, not the largest
language count.

- Tamil: retroflex place/manner and quantity. The evaluation-only Tamil
  panels are CC0/conditional and must remain evaluation-only. Do not train on
  `data/eval_open/ta`; use the separately licensed SLR65 training corpus only
  after its manifest, denylist and source hash are pinned. Tamil probe validity
  on real speech is still partial in `README_PROVENANCE.md`; until the
  speaker-disjoint STIT cells and power report finish, Tamil is a readiness
  candidate, not a promotion gate.
- Kabyle: pharyngeal/uvular/emphatic contrasts and gemination. Existing
  `kab_manifests_v2` and the Kabyle probe evidence are useful, but the current
  CV17 staging has a provenance distinction: transcripts are present while the
  fresh audio staging was not complete at handoff. Reuse an existing training
  corpus only after its audio/license/source manifest is explicitly pinned.
  The known `h|ħ` twin-confusion failure remains a required preservation test.
- Arabic: uvular/pharyngeal/emphatic contrasts. The existing Arabic donor pool
  and U6 cells are research evidence, not yet a clean training manifest. The
  CV17 pool has speaker metadata; FLEURS Egyptian has unreliable speaker IDs
  and dialect-specific `ظ/ذ` label mismatches. Build/verify the IPA manifest,
  dialect policy and license receipt before adding Arabic to a training arm.

First executable pilot: Tamil + Kabyle only if their independent readiness
checks pass; add Arabic as the matched second donor if its manifest and dialect
policy pass. A donor-ablated arm is required for every focal contrast.

## Exposure and evaluation

Use equal unique acoustic exposure across A/B/C, balanced by capability and
speaker rather than repeated row count. Keep a replay pool from previously
acquired capabilities and a held-out host language with no target-capability
audio or transcript exposure.

At 250, 500, 1K, 2K and 4K steps, run lightweight STIT checks. At 1K/2K/4K,
run the bounded free-running panel. At 4K, run the deeper decision readout:

- calibrated focal contrast on real speech with unseen speakers and words;
- matched positive/negative/twin controls;
- intelligibility/content, deletion/insertion/repetition, EOS, duration and
  silence;
- speaker preservation with independent prompts;
- preservation of earlier capabilities and original-language content;
- an unseen-language composition probe using previously acquired capabilities,
  with no acoustic training on the host language.

An A/B/C distinction is only supported if the focal contrast improves on the
real-speech-calibrated cell, the donor-ablated control separates acquisition
from access, and preservation/EOS gates do not regress. A hidden-language gain
is the primary universal-backbone endpoint; multilingual retention is a gate,
not the endpoint.

## Preregistered failure interpretation

- A ≈ parent: interface can access existing capability, but no evidence of
  missing acoustic capacity was supplied.
- B > A with calibrated held-out contrast and preserved replay: selective
  acoustic acquisition is supported.
- C > B only when balanced replay prevents regressions: joint capacity is
  justified; otherwise the extra scope is not justified.
- Improvement only with target-language prompt conditioning, same-speaker
  prompts, seen words or uncalibrated recognisers: exploratory, not universal
  acquisition.
- Early empty/cap/tail failures: stop and run the existing STIT short-utterance
  EOS gate before continuing; do not extend blindly.

## Smallest informative budget

Data-preparation and STIT readiness are CPU work. For a first two-capability
pilot, budget 3 arms × 2 seeds × 4K steps plus bounded readouts, approximately
2–4 GPU-hours per arm depending on the selected backbone scope, or roughly
6–12 GPU-hours total. Start with one seed for a smoke and 250/500/1K checks;
replicate only after a calibrated 4K signal. A full Arabic addition is a
separate increment, not a prerequisite for the first Tamil/Kabyle pilot.

Before booking more than 4 GPU-hours, obtain the focused Sol review required by
`research/upb/AGENTS.md`, using only this plan, the saved B/C readout and the
data/evaluator evidence snapshot.

