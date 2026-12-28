# Arabic §d worker checks — executed 2026-12-28 night (dgx1)

Spec: `reviews/20261228_cont/arabic/ARABIC_DIAG.md` §(d) (items 1–4) +
errata post-Neon round-3. All checks CPU/read-only on dgx1 (`$STAGE/cpu.sh`
where Python ran). Zero GPU-h.

## §d.2 Serving consumption of prompt_ipa — RESOLVED (source-verified)

Pinned bundle `eval_0e369e6…_upbn_e58f996…/eval_upb_native.py`:
- Voice conditioning is `tts.voice_latents(row["prompt_audio"])` only
  (lines 474, 515; `v_emb = speaker_proj(voice_latents)` at :235).
  `prompt_ipa` is never an acoustic input.
- `prompt_ipa` read exactly once, line 106 in `select_prompt`:
  `prompt_ipa == ipa` (stripped) ⇒ row rejected as
  `prompt_shares_target_text`. So stale `prompt_ipa` (S74-13) has no
  acoustic pathway; its only serving effect could be a spurious skip.
  The gallery alt rows did generate, so under this bundle their stale
  values were not equal to the target IPA (inference from survival,
  marked HYPOTHESIS-free reading of `assign_prompts`).

## §d.1 Training-pool IPA inventory — MEASURED on worker pools

Files: `~/upb-runtime/staging-step4/ar_donor/ar_train_full_written.jsonl`
(10,074 rows), `ar_heldout_written.jsonl` (193 rows). Row keys include
`ipa`, `ipa_g2p`, `g2p`, `g2p_mode`, `ipa_flags`.

- **Stress: 0/10,074 training rows contain `ˈ`.** Per the round-3 gate
  (Neon Q2: drop arm C if stress is untrained/stripped), **Arm C is
  DROPPED** — feeding stress marks to the frozen checkpoint would be an
  OOD/no-op confound, not a test of stress encoding.
- IPA convention is word-level tokens with length (`ː`), gemination
  (doubled consonants) and emphatics (`sˤ tˤ dˤ ðˤ`, incl. geminate
  emphatic tokens such as `sˤː…`) all represented in training targets.
- Diagnostics-pack id leakage check (substring search, both files):
  `24039826` and `24052986` → **heldout**; `25190608`, `28272318`,
  `32907365`, `19532641` → **neither** file. No diag id is in the staged
  train file. Caveat (UNVERIFIED tonight): byte-identity between
  `ar_train_full_written.jsonl` and the manifest D3B@3000-R1 actually
  trained on (`ar_donor/R1.jsonl` in the D3A3000 config lineage;
  `build1.sha256`/`build2.sha256` exist in that dir) was not established;
  the checker must confirm before any Arm D training use.

## Arm B source (corrected IPA) — identified, panel build owed

Pool IPA (`ipa_g2p`) for heldout rows is the same-convention verified
target: no OOD-notation confound (Neon Q2 gate). Powered panel build
(≥30 heldout texts stratified emphatic/twin, pharyngeal, uvular,
long/short vowel, geminate/singleton; ≥3 seeds) is CPU work from the
193-row heldout file; generation entries queue after Stage-0 battery
(see PLAN §13.44). Arm A (current route) for new panel rows requires
reproducing the gallery's undocumented ar frontend — its identity is
still UNKNOWN (S74-13); until the gallery27 generation code is traced,
arm A for new texts is DESIGN-ONLY and arm B-vs-A on the original
10-row pack (with its recorded `used_ipa`) is the executable A.
**§d.4 zipa REF floor: NOT run tonight** (GPU busy with Stage-0 battery;
CPU zipa deferred, owed before any powered-panel readout).

## Evidence classes

§d.2: MEASURED from pinned-bundle source. §d.1 counts: MEASURED by
executed script on worker pools. Pool-to-training-manifest identity:
UNVERIFIED. Perceptual pronunciation: UNVERIFIED (no listening).
