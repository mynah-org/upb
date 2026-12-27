# Overview refresh 2026-12-27 — changelog

Generator: `build_overview_v3rev.py`, restored verbatim from commit
`73052429:reviews/20261222_overview_v3rev/build_overview_v3rev.py`
(deleted from the public tree in `0d70e839`), then selectively updated.
Unmodified restoration first reproduced the approved PDF exactly
(8 pages; `pdftotext -layout` diff: 0 lines). No parallel generator,
no hand-edited PDF.

## Updated claims (2026-12-27 snapshot)

- **Single-trait acquisition (new §3 paragraph + Table 1 row).**
  Georgian labial ejective CONFIRMED: recall 0.229 (zero-training
  control) → 0.500 at 500 steps (paired +0.271, CI [+0.143, +0.400]),
  0.656 at 1,000. Velar ejective INCONCLUSIVE-power: 39 tokens /
  3 clusters, +0.154 with interval including zero, aspiration
  false-alarm 0.373 → 0.015; explicitly "not negative", prospective
  panel owed. Sources: PLAN §13.36, NIGHT_NOTES KABIG, CURRICULUM_UPDATE.
- **Tamil retroflex stop: fast acquisition, research-only.** Recall
  0.880 @100 → 0.991 @500 vs control flat 0.32–0.37, BUT the training
  inherited a zero-Arabic replay pool (builder-proved), so retention
  on Arabic-inclusive replay is owed; no promotion/lineage claim.
  Sources: PLAN §13.36–13.37, CURRICULUM_UPDATE, EOS_DOMAINSHIFT_NOTES.
- **Selective backbone freezing: conditional.** Matches full training
  on Spanish acquisition in both seeds; retention edge in 1 of 2 seeds
  → adoption conditions not fully met, matched control owed; no
  adoption claim. Encoder-only training insufficient (both seeds,
  stated plainly). Sources: PLAN §13.36–13.37.
- **Arabic candidate status (§4, Table 1).** The 3,000-step
  Arabic-trained checkpoint remains a research candidate; reliable
  stopping still blocks promotion; public G1.1 anchor unchanged.
  All §4 numbers unchanged (0.042 → 0.446/0.502 enlarged panel).
- **EOS representation dependence (new §7 paragraph).** Codec-latent
  real→generated collapse (mean AUC 0.868 → 0.446 native / 0.511
  re-encoded) vs decodability in an external SSL layer (wav2vec2
  layer 8, Tamil 0.880 → 0.991); GENmimi cross-space paradox
  (0.618 > 0.527) kept conditional (possible frame-alignment defect,
  lag sweep owed). Explicit "none of this solves stopping".
  Sources: EOS_DOMAINSHIFT_NOTES, PLAN §13.36–13.37, RECONCILIATION.
- **Compositionality split (§6 closing).** Representational leg stands;
  acoustic leg inconclusive-measurer (superseded span-alignment bug,
  corrected-span re-evaluation owed). No perceptual claim added.
- **Gallery (§8 + Ref 5).** Rewritten to the approved canonical UX:
  grouped cards, same-text/different-voices, same-voice/
  different-sentences, phonetic contrasts, prosody/pauses/completion,
  input text + sent IPA per card, Research/Advanced mode, human
  reference vs voice prompt vs generated distinguished. Coverage
  stated only as: nine languages present (ar, cs, de, en, es, fr, hi,
  it, pt per preview2 manifest); Swahili, Xhosa, Yoruba being added
  (pending, never present).
- **Provenance (§9).** One proportionate sentence: checkpoint replay
  composition is audited; the Tamil zero-Arabic gap is recorded as a
  gap (research-only consequence stated in §3).
- **Layout.** Figure widths reduced (Figs 3/5/6), Table 1 may break
  between rows, body 10.2→10.1pt / line-height 1.42→1.40, heading and
  caption margins tightened, refs 9→8.6pt — only to hold 8 pages after
  the added measured content. Footer now reads "overview updated
  27 December 2026"; `stamp` also copies the deliverable to
  `~/Downloads/UPB_project_overview_20261227.pdf`.

## Corrected or superseded statements (removed from approved PDF)

- "100 demonstration cards / 63 of 100 cards with human reference"
  (§8, §9, Ref 5) — superseded by the preview2 gallery (78 rows,
  9 languages, references present where licensed). Removed entirely;
  no final card/coverage totals are claimed in prose.
- "Portuguese references … are withheld" (§8) — superseded: preview2
  Portuguese rows carry licensed reference players. Removed.
- Gallery described as "grouped by language and acquisition stage"
  with phone-error/stopping indicators on every card — superseded UX
  (grouped comparison cards; metrics behind Research/Advanced mode).
- §8 closing "cumulative/Arabic checkpoints … experimental candidates"
  and §9 tail — shortened to "acquisition checkpoints … experimental
  candidates, distinct from the public G1.1 anchor" (wording only).
- Reference 3 shortened (evidence classes retained).

## Unchanged claims (verified against sources, kept verbatim in substance)

- Architecture, parameters (≈317M / 0.86M encoder), two lineages,
  G1.1 as public anchor at repository root; anti-conflation genealogy
  (Fig. 2) including the G1.1 clarification.
- Cumulative DE→ES→PT (2 of 3 seeds, 0.0005 margin), French dose
  curve (0.104/0.109/0.144, floor 0.178), 25% replay compression.
- Arabic §4 in full (pharyngeal 0.969 @500; /q/ 0.042→0.446/+0.404
  CI-lo +0.338; dose +0.103 [+0.023, +0.190]; context +0.056 incl.
  zero; retention held) and Figs 4–5.
- §6 decodability (0.968 lower bounds; 0.772 PT), causal localisation
  (+1.15 vs +3.43; +0.04 distant; −0.36 wrong-modifier; layer 12),
  steering negative (+0.21 vs 0.86 floor).
- §7 mechanism (inherited late stops 0.42–0.47; PT premature
  0.24–0.32 from 1,000; content-completion differential ≈50% vs ≈1%,
  38 vs 0; trailing-silence p90 1.0s vs 0.15s; trim-data intervention).
- §8 limits (hi/xh/yo recogniser floor; no listening study; >~19s
  unevaluated; 12/12 export check) and §9 licences in full: Kyutai
  Pocket TTS CC BY 4.0 (rev `db04f0e`), voices CC0, code MIT, weights
  CC BY, G1.1 MIT-sourced sw/xh/yo tables vs declared eSpeak
  cs/en/hi/it routes, deterministic-build reproduction contract.
- IPA typography: /ɑ̃/ example intact; /sˤ/ pharyngealisation (ˤ)
  distinct from velarisation (ˠ) — verified visually on pages 1–2.

## Deliberately excluded internal material

- No internal experiment IDs, finding IDs or gate names in prose
  (no PLAST/KABIG/D3b/FS0/KAVEL/S72/S69 strings; verified by grep).
- No allocator, plasticity-screen, battery, curriculum-system or
  budget specifics; selective freezing reported only as measured
  behaviour with its evidence limit.
- No preliminary hypotheses as results (owner-listening impressions,
  expressive-fidelity cells, Amharic route status, Tamil approximant
  marking level and lateral measurer block are not mentioned).
- No reference to the 20-page detailed PDF (as in the approved text).
- No "solved" stopping claim; no L3-style adoption claim; no Tamil
  promotion claim; no final gallery counts beyond the approved
  nine-languages/pending sentence.

## Post-LAN refresh fields (`gallery_stats.json` sidecar)

The builder reads `gallery_stats.json` (defaults = preview2 manifest
`~/Downloads/UPB_listening_20261227_preview2/manifest.json`: 78 rows;
ar/cs/de/en/es/fr/hi/it/pt present; sw/xh/yo absent). After the LAN
regeneration, update from the final pack manifest and rebuild —
no document rewrite needed:

- `languages_present` — language codes present in the final pack
  (drives the "9 languages" count in §8 and Ref 5).
- `languages_present_names` — English names rendered in §8.
- `languages_pending` / `languages_pending_names` — still-absent
  languages (rendered as "being added").
- `card_count_preview2`, `gallery_pack_label`, `snapshot_date` —
  record-keeping only; deliberately NOT rendered as final claims.
