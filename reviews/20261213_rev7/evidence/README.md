# Revision 6 against the held revision 7: rows removed by a segment exclusion (reproducible CPU evidence, 13 December)

Tool: `experiments/r9/next/rev7_exclusion_evidence.py` (pure Python; each side runs with its own `upbn` package).
Run on worker 1 on the Kabyle training manifest in use (`run/kab1b/kab_train.jsonl`, sha256 `856925b3…bc0f`, the
hash every holdout arm of 12-13 December recorded), with the trainer's segmenter (stress attached, feature version
2), revision 7 = `upbn/argcheck.py` of branch `trainer-rev7` at `475543f` (items `X*` = every length):
```
git archive trainer-rev7 upbn/__init__.py upbn/argcheck.py upbn/phonetics_v2.py upbn/schema_v3.py | tar -x -C REV7TREE
PYTHONPATH=<main checkout> python3 rev7_exclusion_evidence.py side rev6 MANIFEST kab CPE_CONFIG.json A.json  zˤ sˤ
PYTHONPATH=REV7TREE        python3 rev7_exclusion_evidence.py side rev7 MANIFEST kab CPE_CONFIG.json B.json 'zˤ*' 'sˤ*'
python3 rev7_exclusion_evidence.py compare A.json B.json OUT.json
```
| exclusion (who used it) | rows of 9,793 removed by revision 6 | by revision 7 | same rows | reasons under revision 7 | spellings only revision 7 matches |
|---|---|---|---|---|---|
| zˤ, sˤ (joint holdout: `PXZS1-4`, `PFZS1-2`, the twin-term holdouts) | 1,218 | 1,218 | yes | segment 1,218 | none |
| q, ħ, ʕ (chain stage 1: `A0`, `A0b`) | 6,350 | 6,350 | yes | segment 6,350 | none |
| ðˤ, tˤ, rˤ, zˤ, sˤ (chain stage 2: `A0B0`) | 5,081 | 5,081 | yes | segment 5,081 | none |
**What this establishes**: on THIS manifest, the string rule of revision 6 and the feature-equality rule of
revision 7 remove exactly the same rows for the three exclusions in use; no row is removed as "doubled" or
"unreadable", and no token spelling is matched by feature equality that the string rule missed. The holdout arms
trained with revision 6 on this manifest did not see their held-out segments through another spelling of them
that revision 7 would have caught. 1,218 equals the count the trainings recorded.
**What it does not establish**: anything about other manifests or languages; the replay pool (it holds no Kabyle);
exposure through the foundation or the prompts; the cases the last review of revision 7 found in the RULE itself
(mixed quantity marks, a tied geminate with the modifier on one half, contradictory items) — none occurs in this
manifest for these items, the rule is still not right for them. Revision 7 stays undeployed.
Files: `exclusion_compare_ee0a07.json` (zˤ, sˤ), `_07ad5b.json` (q, ħ, ʕ), `_ff04cb.json` (five emphatics).
