# Ejective-screen re-ranking after the ka STOP (2026-12-25 night)

Input: Neon High Q2/Q6 (re-rank required after Georgian representable FAIL +
collapse-PER 0.583) and SELECTION.md §3.1 measured donor facts. This note
records the decision inputs; the final GO is the coordinator's/owner's.

| axis | Georgian (FLEURS ka_ge) | Amharic (snapwre CC BY 4.0 rev 4861d644…) |
|---|---|---|
| Hours / clips | ~10 h card, 2,879 rows measured | 51.547 h, 16,866 clips |
| Speaker identity | NONE (gender only) — SV audit required, claim ceiling provisional until passed | 493 verified speaker-disjoint speakers (donor/eval assertable today) |
| Ejective tokens | 16,519 measured (incl. qʼ 2,253 — holdout leak + AR-q coupling) | ejective series + kʷ; qʼ absent (no uvular ejective in inventory) |
| Laryngeal system | voiced / aspirated / ejective — aspiration shortcut must be controlled | voiced / aspirated / ejective — same control needed |
| PER floor (pinned recognizer) | strict unmeasurable (no ʼ in vocab); collapse 0.583 | .483 INVALID (measured earlier) |
| IPA route | letter route only; MIT receipt missing (§9.3 blocking) | espeak-based route exists in hull tooling; receipt still required per-row |
| Prompt policy (§9.4) | unexecutable without SV clustering | same-speaker ≥5 s prompts assertable immediately |
| Measurer today | NONE (probe build required, codec tier blocking) | NONE (same build required) |

Reading: on every axis except "floor not yet measured", Amharic dominates
Georgian for a recognizer-independent local-contrast screen, and its known
.483 floor is the same recognizer-inadequacy class as ka's 0.583 collapse —
neither falsifies ejective learnability. The original ranking preferred
Georgian because its floor was UNKNOWN; that premise is gone.

Constraints any re-preregistered screen must carry (from Neon Q1/Q5, adopted):
1. Primary measurer = decoded-audio tier frozen mid-layer SSL linear probe
   (real + codec round-trip tiers; codec tier blocking), identity_calib bars
   restored (AUC point ≥.90 / BA ≥.85), hull unaspirated-stop hard negatives
   (FA ≤.10), place-identity classifier, cross-place probe sanity.
2. Direct acoustic battery (closure voicing, burst, aspiration noise,
   creak) as corroboration, never sole gate.
3. Downgraded claim ceiling pre-registered: local contrast only, zero
   utterance-PER claims until a ka/am-capable recognizer is validated;
   blind listening intelligibility check on candidate outputs.
4. Exposure math frozen from trainer config (batch, draws/step, passes);
   FS0-analog matched to max dose; qʼ-free design (Amharic) or qʼ exclusion.
5. Receipted IPA route per row before training (§9.3 unchanged).

NOT decided tonight: candidate choice (Amharic-data screen vs recognizer
repair first). No training is queued under either branch. Owner GO required
for the re-preregistration; CPU probe/audit builds are the next window's
first items under either branch.

## Addendum 2026-12-26: full Amharic census (worker-verified)

snapwre/amharic-speech rev 4861d6445842... full snapshot on dgx1 (348 MB
sample shards + full fetch completed tonight). Text-column census over all
32 parquet shards: 16,866 rows, 493 speakers (176 with >=20 clips; top
speaker 152 clips), 51.55 h, median clip 10.65 s, LUFS median -27.8
(p10 -37.3: quiet recordings, donor prep needs gain staging + level QC).
Gender: male 11,575 / female 5,162 / unknown 129.
Ejective fidel census: ጠ 12,368 tokens (dominant; glottalized coronal),
ጸ 2,597, ፀ 844, ጰ 4 — Amharic ejectives are coronal/sibilant, NOT a
labial/velar stop series; no phonemic kʼ (velar series is kʷ-type).
10,072/16,866 rows contain >=1 ejective fidel.
Columns include speaker_id, duration_s, speech bounds, lufs, votes —
speaker-disjoint splits assertable TODAY (unlike FLEURS ka).
Fidel->IPA deterministic table still to build+validate if pivot executes.

## Addendum 2 (2026-12-26): Amharic IPA route options

- No receipted Amharic route exists in UPB tooling today (worker search:
  no amharic/ethiopic route files). A pivot donor prep must build one.
- Deterministic fidel table is constructible from Unicode structure
  (326 syllable chars, 7 vowel orders ä u i a e ə o per series) but
  Amharic series mergers (h/ḥ/ḫ -> /h/, s/ṣ, tsʼ vs sʼ series) make a
  hand table error-prone; it must be validated, not asserted.
- espeak-ng on the dev Mac HAS an `am` voice producing IPA (cross-check
  only). Per AGENTS IPA-provenance binding, an eSpeak route may serve
  only as explicit compatibility control, never as silent MIT-substitute;
  GPL phonemizer licensing is a separate component question. A local
  letter-route table validated against espeak output + a published
  Amharic inventory, receipted per-row, is the compliant path if pivot
  executes. Not built tonight (ka screen readout first).
