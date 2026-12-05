# Independent phonetic frontend inventory

This inventory separates implementation ownership, reference material, measured
compatibility and release eligibility. “MIT candidate” describes our local
implementation and intended release license; it does not relicense source data,
historical labels or external software.

## Current v2 packs

| pack | files currently present | implementation/provenance | measured evidence | release state |
|---|---|---|---|---|
| `zu` | `zu.csv`, `zu.pre.json`, clean-room pack docs | local rules; per-rule provenance and ambiguity docs; row-level independence remains a caveat because the integrated first version was tuned against historical output | overnight matched run: TESTED/PASS for CER non-inferiority; contrast INCONCLUSIVE | NOT YET RELEASE-VALIDATED |
| `xh` | `xh.csv` | local rule table and review fixes; no external table copied | overnight: TESTED/PASS for CER non-inferiority; contrast INCONCLUSIVE | NOT YET RELEASE-VALIDATED |
| `sn` | `sn.csv` | local rule table and review fixes; `ng` and phonation conventions remain broad choices | overnight: TESTED/INCONCLUSIVE, target subset adverse direction | NOT YET RELEASE-VALIDATED |
| `yo` | `yo.csv`, `yo.pre.json`, clean-room pack docs | local clean-room pack; default partially-marked tone regime is explicit; fully-marked variant is separate | overnight: TESTED/FAIL overall because duration gate failed; CER itself INCONCLUSIVE | NOT YET RELEASE-VALIDATED |
| `ha` | `ha.csv`, `ha.pre.json`, clean-room pack docs | local clean-room pack; `j̰` and profile alternatives documented | overnight: TESTED/INCONCLUSIVE; target subset adverse direction | NOT YET RELEASE-VALIDATED |
| `lg` | `lg.csv`, `lg.pre.json`, clean-room pack docs | local clean-room pack; initial `ng'` route and implicit length are explicit conventions | overnight: TESTED/PASS for CER non-inferiority; contrast INCONCLUSIVE | NOT YET RELEASE-VALIDATED |
| `rw` | `rw.csv`, `rw.pre.json`, clean-room pack docs | local clean-room pack; broad C+glide labels are documented conventions | overnight: TESTED/INCONCLUSIVE | NOT YET RELEASE-VALIDATED |
| `sw` | `sw.csv`, `sw.rewrites.json`, current `sw.post.json` | local rule table; current opt-in penultimate-stress postprocessor is new; stress-free labels were used in overnight training | prior table revision overnight: TESTED/INCONCLUSIVE; current postprocessor: NOT TESTED | NOT YET RELEASE-VALIDATED |
| `am` | `am.csv`, current `am.rewrites.json`, current `am.post.json` | local table; ejective `ጸ/ፀ` rows were present in overnight table; current sixth-order policy is new | prior table revision overnight: TESTED/INCONCLUSIVE; current postprocessor/rewrite: NOT TESTED | NOT YET RELEASE-VALIDATED |

The overnight labels were consumed by both training and inference in the twin
adaptation: OLD and NEW valid manifests, the final step-16250 checkpoints and
the v2 tokenizer were all recorded. This is why the nine packs above are not
“unvalidated”; the exact result is simply not uniformly positive, and the
current SW/AM postprocessor revision is a different artifact.

## Experimental packs not in the matched campaign

`ny`, `ig`, `wo`, `ln`, `nso`, `ff`, `kam`, and `umb` have local CSV tables and
review/fixture material at differing maturity. They are **NOT TESTED** for the
matched 2,000-step adaptation, held-out acoustic validation, calibrated
contrast evaluation or release compatibility. Some have broad cross-checks
against another G2P; that is not model or acoustic validation.

## Provenance and license ledger

| item | role | status for a commercial MIT frontend release |
|---|---|---|
| our `RuleG2P` engine, tables, postprocessors and fixtures | implementation | MIT candidate, subject to the independence caveat above and owner review |
| public linguistic descriptions and orthography references | rule rationale | facts used as references; no table rows copied; retain URLs, revision/date and attribution |
| AfricaG2P 0.3.5 labels/reference tables | historical labels and measurement baseline | not bundled or relicensed; historical model lineage remains unchanged; source/license review remains separate |
| eSpeak-ng 1.51 / phonemizer | external baseline and optional runtime tool | eSpeak-ng is GPL-3.0-or-later; not bundled into the MIT frontend. Tool, generated labels and data terms must be assessed separately; no automatic GPL conclusion about generated output is made |
| FLEURS | speech/text evaluation or training source | dataset card records CC-BY-4.0; attribution and the exact snapshot are required; not MIT |
| Common Voice | historical/development speech source | Mozilla's current documentation says language datasets are CC0 but also says domain-specific datasets can differ; record the exact official release/source and terms. The unofficial Tamil mirror remains conditional and is not release evidence |
| WikiPron/Wiktionary | measurement/reference comparison | used to measure, not copied into tables; source terms are not used to assert unconditional commercial redistribution |
| Kabyle evaluation-only data | sealed evaluation candidate | eligibility remains conditional on authoritative source/version/license and speaker/transcript exclusion checks; never training or replay |

Authoritative license checks used for this ledger:

- eSpeak-ng [COPYING](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING)
- Mozilla [dataset documentation](https://common-voice.github.io/common-voice-docs/en/datasets/)
- Mozilla [data-rights documentation](https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/)
- FLEURS [dataset card at the evaluated revision](https://huggingface.co/datasets/google/fleurs/blob/dcf80160cd77977490a8d32b370c027107f2407b/README.md?code=true)

## Actual-label and tokenizer checks

The measured NEW valid manifest is:

`research/upb/reviews/20261205_overnight/evidence/workerB/g2p_microtrain/manifests/mixed23_data_N_v2_3cab5b8/NEW/valid_ipa.jsonl`

Its SHA256 is `0bc6daf96bf07a301aaf27e3a274a67646dc1027a7ae1d2ef26406b3e97c67fe`.
The manifest has 2,866 validation rows and no UPB-v2 unknown segments. STIT
phoneme inspection returned WARNING rather than a clean PASS because 148 rows
were non-NFC and two Hausa `j̰` labels use tokenizer byte fallback. The warning
is retained as a release issue; it is not erased by the structural unit suite.

The overnight relabel path called `RuleG2P(..., version="v2")` without
`keep_stress`, so all nine NEW training label streams were stress-free. The
recorded frontend JSON inherited `keep_stress: true`, but that setting did not
insert stress into the relabel output. The current implementation now makes
Swahili stress explicitly opt-in. A future model manifest must make the training
and serving choice identical; the historical checkpoint must not be described as
stress-trained.

## Release gate

The frontend is a release candidate only after:

1. current SW/AM changed-rule checks have bounded real-speech calibration or are
   explicitly excluded from the release;
2. the two operational tokenizer warnings have an accepted resolution or a
   documented exclusion policy;
3. per-language measured results, manifest hashes and checkpoint lineage are
   included in the card/addendum;
4. historical model cards retain historical labels and checkpoints; and
5. the owner approves the local diff before any push, tag or upload.
