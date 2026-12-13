# Publication decision report — `v0.2.0-preview.1` (UPB G1, experimental preview)
Prepared 13 December 2026. **Nothing is uploaded. The upload needs the owner's explicit approval of the exact
files listed in section 6.** `v0.1.0` and the hub repository's default branch are not touched by this release.

## 1. Proposal
Publish the EMA weights of the anchor **W2-HYBRID step 8,000** (checkpoint sha256 `0eedf70c…29e5`) as
`v0.2.0-preview.1`, class "experimental preview", in its own directory and tag of the existing hub repository.
Supported languages: **Czech, English, Italian, Swahili**. Trained but not certified: Hindi, Xhosa, Yoruba
(Yoruba's stopping is unreliable). **Not in this file and not claimed: French, Kabyle.**

## 2. Was G1 selected, or assumed?
| alternative | considered | outcome |
|---|---|---|
| G1, raw weights of the same step | compared today through one generation path | REJECTED: 34 of 188 generations at the length cap against 10 for EMA; 15 of 146 and 37 of 407 against 0 and 0 on the two other panels; mean trailing non-speech 3.86 s against 2.26 s |
| a plain Kabyle arm (K0, K0L, K0X, …) or a French arm | checked against the promotion rules | NOT ELIGIBLE: one language added from G1, one or two seeds, read mostly on raw weights; their EMA weights stop later than their raw weights (the opposite of G1), so the weights to ship are undecided; no promotion gate is written for them (`docs/SUPERVISED_TRACK.md` section 14) |
| wait for G2 (consolidated run) | — | not a reason to hold a valid preview (owner's directive); G2 needs decisions that are days away |
| G1, EMA weights | — | **CANDIDATE** |

## 3. Evidence, by requirement of the directive
| requirement | state | evidence |
|---|---|---|
| raw-against-EMA comparison of the candidate | **MEASURED** 13 Dec | row above; STIT stop table; `RELEASE.json` → `weights_choice` |
| checkpoint identity | **VERIFIED** | export: every tensor equal to the anchor's EMA (`EXPORT.json`); 12 of 12 generations byte-identical export vs anchor; the staged `model.safetensors` is `0cb301cc…be06`, the manifest's |
| generation provenance, including the directory-reuse defect | **VERIFIED for the entries used** | execution audit `reviews/20261213_audit/` (last pass: every G1 generation of 13 Dec is a VERIFIED entry — audio written inside its own window, checkpoint and panel hashes equal, no reuse). The runner's reuse path still exists and is closed at an idle boundary; the audit is what guards it meanwhile |
| phonetic quality, ordinary multilingual synthesis | **MEASURED** 12 Dec (matched panel, the exact export through the standalone loader) | phone error against the recogniser's real-speech floor: it 0.173 (floor 0.178), cs 0.211 (0.211), en 0.206 (0.239), sw 0.261 (0.298): at the floor. hi, xh, yo: the recogniser's own floor is 0.35-0.53 — NOT CERTIFIED either way |
| retention against the earlier generation | **MEASURED** 12 Dec | same 94 sentences through G1, G0 (`v0.1.0`) and Mixed23: G1 not worse on the four certified languages (`docs/MODEL_CAPABILITY.md` 4.1). G1 covers 7 languages, `v0.1.0` covers 23: the preview does not replace `v0.1.0` |
| EOS | **MEASURED — weakness stated** | at the cap, 24 generations per language: cs 0, it 0, sw 0, en 1, hi 1, xh 1, yo 7. NEW today: the stop frame partly follows the seed (32 % of generations at a seed-shared frame; earlier models 5-13 %) — `reviews/20261213_release/STOP_FRAMES.md` |
| trailing silence | **MEASURED — weakness stated** | 1.3 s after a normal stop on the panel (real recordings: about 0.65 s); the 22 samples: 0.9-3.4 s, mean 2.1 s (STIT flags all 22 as long-trailing; no premature end, no clipping, no internal pause). An optional end trim is in the loader, off by default |
| generation failures | **MEASURED** | 10 of 188 at the cap (7 of them Yoruba); 0 empty, 0 unreadable; STIT premature end in 5 of 135 normal stops on the panel, 0 of 22 samples |
| standalone loading and inference parity | **VERIFIED** | loader vs reference evaluator: 12 of 12 sample-identical (12 Dec); today the staging directory alone (no research tree) loads and regenerates a shipped sample byte-identically |
| dataset and weight redistribution rights | **VERIFIED for the data; one owner decision** | `DATA_LICENCES.md`: MLS (CC BY 4.0), FLEURS (CC BY 4.0), Common Voice 17 (CC0); **Xhosa closed today**: 348 of 348 rows are FLEURS `xh_za` train ids (downloaded metadata, hash recorded). Foundation CC BY 4.0. OPEN: the row-level check against downloaded metadata for the other FLEURS languages (corpus known per language from the build record); the weights' licence (owner) |
| listening samples with redistribution rights | **DONE** | 22 files, two CC0 donated voices, texts from the test panel; `samples/SAMPLES.json` |
| supported languages and limitations recorded | **DONE** | card, `RELEASE.json` (`languages_supported`, `known_weaknesses`) |
| no French / Kabyle claim | **CHECKED** | neither language is in the checkpoint; card and manifest say so |
| independent review (candidate; packaging, loader, reproducibility) | see section 5 | `reviews/20261213_release/` |

**NOT MEASURED, stated in the card**: naturalness (no listening score — the owner's listening of the samples is
the only check), speaker similarity, language-specific contrasts, utterances over 19 s, batching, streaming.

## 4. What the four levels say about this release (the audit's distinction)
- Artefact integrity: established (hashes, staging self-test).
- Generation provenance: established for the generations the numbers come from (audit), as recorded identity.
- Evaluation completeness: established for the stop counts and the matched panel; the per-language recognition
  of TODAY's EMA generations is still being scored and is not used here.
- Scientific validity: "at the recogniser's real-speech floor on four languages, with a measured stopping
  weakness" — one recogniser, 12 sentences per language, no human listening. That is a preview's claim, not a
  stable release's.

## 5. Independent reviews
(filled after reconciliation: `reviews/20261213_release/RECONCILIATION.md`)

## 6. Exact files proposed for upload
(filled from the last staging run after the reviews are reconciled: every path with its SHA-256, and the hash of
`SHA256SUMS`)

## 7. What the owner decides
1. Listen to the samples (they are untrimmed on purpose).
2. The weights' licence (the earlier releases of this line and the foundation are CC BY 4.0).
3. Approve — or not — the upload of exactly the files of section 6 under the tag `v0.2.0-preview.1`.
