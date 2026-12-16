# Voice-invariance first readout (D2, descriptive) — 2026-12-16

Design: `docs/SUPERVISED_TRACK.md` §27 D2 as amended §27.1. Panel:
`challenge_generator.py prompt_pairs` on 40 French donor rows (36 target
speakers, speaker-half A) × 3 prompt conditions = 120 rows
(`readout-input-r0r5/voiceinv/` on dgx2): donor = same-language donor-pool
prompts; parent = cross-language Italian parent-pool prompts (voice only);
unseen = French prompts from disjoint speaker-half B (tool fail-closed on
overlap). Checkpoint BAL-11@1000 EMA (dgx2-local). Generation PASS
(120/120 wavs after the filename-collision fix — per-condition filename
suffixes; `VOICE3` entry, manual preserve scoring after the cloned expect
count mismatch). Receipts: `VI-BAL1000-EMA/gen_voiceinv2` + preserve
recognition on dgx2.

## Per-condition results (recognition items grouped by filename suffix)

| condition | corpus PER | caps |
|---|---:|---:|
| donor (fr prompt) | 0.1048 | 1/40 |
| unseen speaker (fr) | 0.1109 | 1/40 |
| parent (it prompt) | 0.2750 | 2/40 |

Paired per-target-file mean ΔPER: unseen−donor **+0.0066** (20 worse /
15 better of 40 — speaker novelty within language costs ≈nothing);
parent−donor **+0.1754** (37 worse / 2 better).

## Reading (descriptive, confounded — no voice-invariance claim)

Within-language speaker invariance looks intact on this panel, but the
cross-language parent condition collapses PER — and the design cannot yet
separate (a) genuine donor-voice/language entanglement from (b) a
cross-language prompt-distribution shift (Italian voice acoustics feeding
French phonetic conditioning) or (c) covert voice-switching (generation
snapping back to a donor-like voice regardless of prompt — PER would not
detect it). Per Neon F6, no voice-invariance claim is quotable until a
speaker-similarity/leakage instrument exists (none packaged today) and
per-condition caps/duration/coverage are reported beside PER (caps here:
1/1/2 — not the driver). The parent-condition collapse is itself the
finding to explain: either the acquired French capability is bound to
French-language voice conditioning, or cross-language prompts are simply
out-of-distribution for the voice encoder path. Discriminators queued by
design: speaker-similarity leakage check + W2 baseline on the same panel
+ parent-language (it) target rows with fr prompts (reciprocal condition).
Trait-level readout is limited to PER until a French joint measurer passes
D1 codec closure (nasalization probe, Neon Q7 rank 1).
