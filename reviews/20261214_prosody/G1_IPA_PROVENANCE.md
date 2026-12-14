# G1 effective IPA provenance check

Date: 2026-12-14. Read-only verification of the frozen historical frontend on
`dgx2`; no manifest, IPA string, checkpoint, or worker tree was changed.

## Evidence

The exact-join report establishes that all `11,412/11,412` G1 pool rows match
`pilot_xhsn/data_N/train_ipa.jsonl` by full source path, with identical IPA,
duration and split. Therefore the effective G1 labels are the immutable labels
stored in `data_N`; they are not the later MIT-relabeled copy.

The source manifest stores those historical IPA labels in `transcript` (the
pool's `split.ipa_full`), while `transcript_orig` stores the original
orthography. The corrected CPU comparison verifies `source.transcript ==
split.ipa_full` for all 11,412 rows and hashes both transcript fields; it does
not infer equality from a missing `ipa` key.

The frozen frontend receipt for arm N, which directly consumes the same
`data_N/train_ipa.jsonl` in its `run/args.yaml`, records:

| field | value |
|---|---|
| frontend | 2 |
| snapshot | `6e074bb (phon-v2)` |
| espeak-ng | 1.51 |
| keep stress | true |
| `yo` backend | `rules` |
| `sw` backend | `* = espeak` |
| `xh` backend | `* = espeak` |
| `FRONTEND.json` SHA-256 | `004c64d2a6571a4506faa5f5b7989c2a560eef6dbd43201c81f138ac93719205` |
| IPA piece tokenizer | `ipa_sp4000_v3.json`, SHA-256 `d2acc81a40a124ed3030ddfc20baf96a9c817378d71e713e1f53398261f7d66f` |

The snapshot also records the dependency family and hashes for
`africa-g2p==0.3.5`, but `sw` and `xh` are not selected through that backend in
this frontend receipt. The relevant historical rule implementation files seen
on the worker were `rule_g2p.py` (SHA-256
`30ae231bf7ba04fe91a62827dd66b5c61edae803f039298f5534ac29dd6b3a3d`),
`ipa_words.py` (SHA-256
`9bfbdca968c53a7ebbeaf86b4a7785cff7599c26f158b9621ca1883f68f74245`) and the
Yoruba rule table `g2p/yo.csv` (SHA-256
  `86ba132bcd417f7fd5cdba378d09173b091e2e9347124a3ae63341126f23c725`).

## Interpretation

- For G1 release provenance, the safe and exact statement is: **“IPA labels of
  the original Mixed23 `data_N` manifest, joined exactly to G1.”**
- The frontend receipt strongly identifies the historical arm-N recipe as
  Yoruba rules plus espeak for Swahili and Xhosa, but it does not contain a
  per-row generator receipt proving which executable invocation created every
  pre-existing `data_N` line. It is therefore not safe to advertise a stronger
  per-language table claim in the public pack.
- The 4 December MIT relabel is a different manifest and must remain excluded
  from G1 genealogy.

The added-row genealogy also passes through
`v3_060/data_a70/train_ipa.jsonl`; the exact source join and pool receipt keep
that derivation separate from the historical `data_N` label source. This closes
the immediate confusion between G1 labels and the later relabel,
while retaining the historical-DGX/clean-room limitation in the
Reproducibility Pack. A future rebuild must pin the actual rule files and
command receipt, then compare its output to `data_N` rather than silently
regenerating IPA.

## Explicit genealogy conclusion

`G1-original` **did not use the candidate MIT table frontend as its canonical source**. Its effective labels are
the historical `data_N` labels joined exactly to G1. The arm-N receipt records Yoruba `rules` and eSpeak routes for
Swahili/Xhosa, but does not prove the executable route for every pre-existing row; routes for other languages are not
inferred from that receipt. The separate MIT relabel under the v7 tool (`c3c7bd7+review-fixes`) is a new derivation
and must not be retroactively attributed to G1. The primary intervention is frontend/G2P relabeling, but changes to
stress, tone, segment identity and duration can couple to prosody; this comparison must not be used to claim that any
observed acoustic difference is purely non-prosodic.

The MIT comparison and its fail-closed route audit are recorded in
`reviews/20261214_prosody/G1_MIT_IPA_COMPARISON.md`; the worker-only deterministic sidecar is not part of
`G1-original` or `G1-recovered`.
