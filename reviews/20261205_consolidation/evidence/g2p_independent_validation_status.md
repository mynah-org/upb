# Independent G2P validation status — 2026-12-05

This is the bounded status of the independent G2P work. It does not reopen the
nine-language overnight adaptation campaign and it does not relabel historical
results.

## Four separate evidence axes

| axis | current result | conclusion |
|---|---|---|
| Frontend compatibility | Official `mynah-s2s` full suite: `1472 passed, 2 skipped`; exact source-identity/import smoke PASS on DGX1 and DGX2; DGX2 compatibility panel `160/160` | PASS for source/runtime compatibility |
| Phonological correctness | v2 replacement tables and postprocessors are repository-authored and structurally tested. The existing measured table adaptation is useful compatibility evidence, but it has no calibrated independent acoustic contrast cell | INCONCLUSIVE for acoustic phonological claims |
| Acoustic validation | No calibrated independent SW/AM African contrast evaluator is available in the recovered G2P artifacts. STIT's African speaker-similarity values are descriptive only | NOT TESTED / UNSUPPORTED; no model-success or model-failure claim |
| Historical provenance | The overnight matched adaptation is attributed to `code-phon-060` / `3cab5b8` preparation manifests, checkpoint and tokenizer hashes. Its historical frontend records `africa-g2p`; that dependency is historical evidence only and is excluded from current runtime/release | PASS for provenance separation |

## SW/AM boundary

The recovered overnight result remains the exact historical cell:

- Swahili: stress-free labels were unchanged; measured NEW CER was `0.2496 ->
  0.3115` with adverse CI `[+.0190,+.1079]`, while duration passed and gross
  generations increased `13 -> 15` with empty `2 -> 4`. The current opt-in
  stress postprocessor was not in that training result.
- Amharic: measured NEW CER was `0.1184 -> 0.1527`, CI `[+.0035,+.0831]`,
  duration passed, and gross generations were `1 -> 2`. The current sixth-order
  postprocessor was not in that training result.

The current label audit is independent of those checkpoint readouts:

- Swahili stress-free path is byte-identical on all `49,492` existing train
  rows; the opt-in serving path changes all `49,492` rows by adding stress.
  The train manifest contains `15,105` `m̩` and `3,739` `n̩` words.
- Amharic current postprocessing changes `79/13,605` train rows (`26` reviewed
  lexical overrides and `53` retained sixth-order outputs). The existing
  `99`-row matched validation panel is unchanged.

Therefore the correct next experiment is a small, independent SW/AM linguistic
and acoustic panel for the affected cases, not a repeat of the overnight
campaign. Until that panel has a calibrated evaluator, the current changes
remain release-conditional and no adapted checkpoint is claimed.

## Bounded current frontend panel

As a CPU compatibility check, the current production `rules`/`v2` frontend was
replayed on the 13 recovered SW/AM rows in the existing NEW validation manifest
(4 SW, 9 AM), using the recorded orthographic text and the historical IPA label
only as a compatibility reference. All 13 rows reproduced the reference
stress-free label exactly; there were zero frontend errors or mismatches. The
machine-readable result is [`g2p_current_bounded_panel.json`](./g2p_current_bounded_panel.json),
SHA-256 `186884600ab75363a756050266386775e6ecbf2abab495677b613f476c94fa46`.

This verifies current frontend compatibility on the recovered panel. It is not
an independent linguistic truth set and it is not acoustic validation; the
current opt-in Swahili stress output and Amharic sixth-order rule remain open
for calibrated evaluation.

## Language/table boundary

The release candidate currently carries 17 v2 packs: `am, ff, ha, ig, kam,
lg, ln, nso, ny, rw, sn, sw, umb, wo, xh, yo, zu`. The commercial serving
profile selects eSpeak for `sw` and `am`, and repository-authored `rules` for
`zu, yo, ha, lg, rw`. AfricaG2P/AfricaTTS are not dependencies, backends,
installer inputs, downloaded resources or release inputs. All historical
AfricaG2P/AfricaTTS-linked runs remain provenance-only and are not an allowed
source for new jobs or release artifacts.

The v2 table files and postprocessors are independently authored replacement
artifacts. External eSpeak/FLEURS/WikiPron material is documented as research
or measurement input and is not silently claimed as MIT release content; its
license is reviewed separately before publication.

## Retrospective STIT boundary

The bounded retrospective comparison is recorded in
`evidence/stit_retrospective/cumulative3_rescore_summary.md` and the full
`cumulative3_rescore.json`. It rescored existing raw recognition records under
STIT `ipa-seg/1`; it did not measure G2P acoustics and does not change the SW/AM
status above.

