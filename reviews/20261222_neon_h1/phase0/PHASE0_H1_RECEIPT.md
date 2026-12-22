# H1 Phase-0 receipt (2026-12-22 night, dgx1 CPU)

Checklist: `reviews/20261222_neon_h1/H1_PREP.md` §5. All measurements on
dgx1 via `~/fable-upb-staging/cpu.sh`, STIT pin 8b9631f. Worker artifacts:
`~/upb-runtime/exp/nc1/H1PHASE0/` (census_*.json, trimmed/, gate_*).

## 1. Live manifests (from SA-E1-DGX-SEQSTEP5D3AAR-23-TRAIN entry)

- replay: `~/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl` (3021 rows)
- donor AR: `~/upb-runtime/staging-step4/ar_donor/R1.jsonl` (10074 rows)

## 2. Pool census (full-pool speech_bounds)

Donor AR: trail median 0.13 s, 2.9% >0.34 s; 41895 s total.
Replay (per lang): hi median trail 0.64 s (79.9% >0.34), xh 0.48 (71.4%),
yo 0.27 (47.8%), en 0.31 (47.8%), cs 0.19 (33.8%), sw 0.19 (20.8%),
it 0.15 (19.9%), de 0.15 (9.9%), pt 0.15 (8.7%), es 0.15 (4.6%);
27143 s total. No language >2% speech_found=False (donor 10074/10074
found; replay 31 uniques no-speech verbatim).

## 3. Estimator cross-check (speech_bounds − stit.audio, stride n≈300/pool)

Donor: median Δ +0.02 s, decision flips at pad 0.24 = 3.6% — estimators
agree (donor already trimmed at build). Replay: median Δ −0.02 s but
**32.8% decision flips** — on the replay pool the estimator choice is
load-bearing (stit.audio's energy mask extends ends on noisy CV audio).
H1 treatment therefore names speech_bounds explicitly (owner routing,
sec.67); the screen contrasts "speech_bounds-trimmed" vs D3a@1000
untrimmed, and any effect bundles estimator + trim. Recorded caveat.

## 4. Removed-tail energy guard

Would-trim tails within 20 dB of speech RMS: donor 29/292 (9.9%),
replay 290/932 (31.1%) — above the proposed 5% alarm. Mitigation adopted
in the builder: per-row energy guard (tail within 20 dB of speech RMS →
verbatim, counted). Effective trims: donor 261 uniques (30 guard-held),
replay 642 uniques (290 guard-held, 31 no-speech verbatim).

## 5. Terminal-phone gate (forced CTC alignment, boundary_gaps)

Sample: 54 AR + 116 replay trimmed clips (stride; PT ≥12/language cap).
wav2vec2-lv60-espeak forced alignment (snapshot ae45363b…): 89 measured,
81 abstained (39 unmapped phones, 42 dropped/collapsed). **0/89 measured
clips have last-word end beyond cut+0.05 s** — gate passes on the
measured subset (≤1.5% allowed). BUT abstention concentrates in the
preregistered risk classes: AR 36/54 abstained (0 measured q-final
clips), PT 9/12 abstained (0 measured nasal-final clips), xh 11/12,
yo 10/12. Disposition: MEASURED-clean where measurable; INCONCLUSIVE
for AR/q and PT-nasal classes. Mitigations: pad 0.24 s + energy guard
in the builder; donor amendment below; sec.67 readout endpoints
(PT premature-stop, AR /q/ recall) catch gross damage.

## 6. Trim builds (dry run) + dose

`build_trim_manifests_sb.py` (sha 5bbf9eea; precedent builder sha
6d9e459d identical repo/staging): two-build replay manifests
row-equivalent and all target sha256 equal. Replay seconds
27143.2 → 26702.3 after guard (−441 s, −1.62%; frames ×12.5 likewise) —
below the 15% dose-confound flag; per-language saving in receipts
(yo 178.1 s largest; pt 11.7 s). Donor would save 81.8 s of 41895 (0.2%).

## Amendment to sec.67 (recorded before queueing)

Arm T01 donor = **verbatim R1** (not speech-bounds-trimmed); replay =
sb-trimmed build. Reason: donor trim effect is negligible (0.2% of
seconds; donor pool was already trimmed at build, census §2) while its
terminal-phone risk is precisely where the gate is blind (67% AR
abstention, emphatics unmapped in the recogniser vocab). The H1 active
ingredient — trailing-silence supervision — lives in the replay pool.
Everything else in sec.67 unchanged.

## Verdict

Phase-0 gates pass as amended: census complete, estimator named with
quantified divergence, energy guard active and receipted, terminal-phone
gate clean on measured subset with abstention caveat recorded, builds
deterministic, dose shift 1.62% « 15%. H1 screen may be queued on dgx1
after the sec.66 smoke/cells (single GPU serialization).
