# M3 target-blind soft-DP — feasibility status (2026-12-25 night)

Spec: `reviews/20261224_mac2/BD_PREREG.md` §M3. Tiny causal emission head on
Mimi latents (frozen) -> 10–14 broad IPA classes + silence; speaker-disjoint
AUC ≥ 0.80 held-out; soft forward DP with free-loop LLR on COMPLETE vs
TRUNC_ONLY / SUFFIX_SWAP / WRONG_TARGET / APPEND_BABBLE + reversed/babble
negatives; REAL_MIMI_RT vs FREE_RUN_GEN gap ≤ 0.05.

## What exists tonight (measured)

- FREE_RUN_GEN latents Z: captured. FREECAP/pt (D3A3000, 100 items, natural
  EOS) stores Z [step,2,32] + Z_steps per item; FREECAP/pt_mismatch (wrong-IPA
  generations, deterministic derangement, 0 fixed points) captured same night.
  Z is step-tagged and aligned with H taps (common-step intersection verified
  in freecap_eval loader).
- TF captures (D3A3000 cells) store NO Z key (older format: L4..L23 +
  z_pre_eos only). Consequence: Z-arm heads cannot be trained on TF cells;
  the capacity-matched H/Z/H+Z comparison must be trained free-running-side
  (freecap_eval "free_trained" block) or on a future TF capture with Z.
- REAL_MIMI_RT latents: NOT captured. No existing artifact encodes real pt
  audio through the Mimi codec into probe npz form. This is the blocking
  prerequisite for the M3 gap test (≤0.05) and for emission-head training
  with real-speech labels at scale.
- Frame-level class labels: words[] v3 gives word spans for pt (158/196 valid
  rows under documented tolerances; anchor_words_shifted_v3.jsonl). Phone
  timing inside words does not exist and must not be interpolated. Emission
  labels are therefore word-granular: frame -> broad class derived from the
  word's IPA (vowel-nasal / oral-vowel / nasal-cons / fricative / stop /
  affricate / liquid-glide classes), which caps achievable frame AUC and
  must be reported as a word-granular M3 feasibility bound, not phone-level.

## Discriminating experiment sequence (next LAN window, CPU-first)

1. Capture REAL_MIMI_RT: encode the 100 pt eval reference wavs (same manifest
   as FREECAP/pt) through Mimi; store latents step-tagged like FREECAP Z.
   Small GPU entry or CPU codec encode; receipt with codec revision hash.
2. Train emission head (tiny causal GRU or frame MLP on Z windows) on
   REAL_MIMI_RT with word-granular labels; speaker-disjoint split
   (even/odd speakers, screen_a convention). Gate AUC ≥ 0.80 held-out.
   Kill: AUC < 0.80 -> M3 emission path dead at word granularity; do not
   proceed to DP.
3. Soft forward DP (log-space, blank+repeat aware) over target class sequence
   derived from the item IPA (broad-class collapse, deterministic table
   receipted). Free-loop LLR = constrained completion score minus best
   alternative (truncated at each k, wrong-target). Evaluate COMPLETE
   (FREECAP/pt) vs WRONG_TARGET (FREECAP/pt_mismatch) terminal LLR AUC;
   TRUNC_ONLY/SUFFIX_SWAP/APPEND_BABBLE arms need TF-style manipulations on
   latents (frame cuts/inserts on REAL_MIMI_RT sequences — CPU-feasible once
   step 1 lands) + reversed-sequence negatives.
4. Gap test: emission AUC on FREE_RUN_GEN (step-2 head applied to FREECAP Z)
   vs REAL_MIMI_RT; gap ≤ 0.05 required to claim the head reads generated
   latents as well as real ones.
5. Deadlock/uncertainty: DP posterior entropy reported per item; abstention
   band pre-registered before any serving-adjacent use. Design-only until
   M4 R_oracle (owner ratings pending) — no serving claims from M3 tonight.

## Relation to variant-(a) free-trained block

freecap_eval's free-trained m_hat arms (H vs Z vs H+Z on FREECAP pt vs
pt_mismatch, speaker-disjoint) measure whether generated Z carries plan-
mismatch signal at all. A Z-arm AUC near 0.5 there would kill M3's premise
(target-blind latent verification) before step 2 spend; Z-arm success keeps
M3 alive but still requires steps 1–4. Results recorded in eval_v2 when
pt_mismatch capture completes.

NOT verified tonight: emission-head AUC, DP LLR behaviour, REAL_MIMI_RT gap.
M3 remains a labelled feasibility programme, not a validated mechanism.

## Step-2 screen result (2026-12-25 night, CPU, 0 GPU-h beyond captures)

REAL_RT captures completed: pt100 eval items (REALRT-PT6, 100/100, 0 failures)
and pt196 anchor items (REALRT-PT196, 196/196) in normalized latent space,
item-aligned by trace order.

Emission screen (`m3_emission.py`, receipt `m3_emission_v1.json`): 158
valid-words pt items, 28 speakers, speaker-disjoint split; frame features
[z(t-1),z(t),z(t+1)] 96-d; word-granular labels (SIL 19,855 / ORAL 8,434 /
NASAL 492 frames). Held-out AUCs: NASAL-vs-ORAL 0.681, SIL-vs-ORAL 0.825,
SIL-vs-NASAL 0.808. Gate (BD_PREREG M3, AUC >= 0.80 on the phonetic
contrast): NOT MET for NASAL-vs-ORAL.

Interpretation, both directions stated: (1) word-level labels cap the
achievable AUC (whole word labelled NASAL including its oral phones), so
0.681 does not prove Mimi latents lack nasal information at phone
granularity; (2) equally, nothing tonight shows phone-granular separability
>= 0.80 — the burden remains unmet. SIL contrasts pass 0.80, consistent with
latents encoding speech activity strongly. Next honest step if M3 is
pursued: phone-level labels from the FIXED-span recognizer alignment
(post S69-04 contract) used for emission training only, or nucleus-anchored
labels; plus the REAL_MIMI_RT vs FREE_RUN_GEN gap test (head applied to
FREECAP Z gave posterior means SIL 0.66 / ORAL 0.32 / NASAL 0.016 — sanity
only, no labels on eval100, no gap claim).

M3 status: feasibility screen NEGATIVE at word granularity; premise neither
proven nor killed at phone granularity. No serving use.

## Phone-granularity redo (2026-12-26 night): premise ALIVE

Emission head retrained on REAL_RT latents with PHONE-span labels (fixed
phone-index Viterbi on real pt audio, manifest IPA; broad classes;
speaker-disjoint, 28 speakers, 196 items, 35,611 frames;
receipt `m3_phone_v1.json`):
- VOWNAS-vs-VOW AUC 0.877, NAS-vs-VOW 0.932, STOP-vs-FRIC 0.942,
  VOW-vs-STOP 0.890 — all above the 0.80 gate that word-granular labels
  failed (0.681). AFFR class degenerate (1 frame; PT affricates split
  by expected_phones) — excluded from claims.
Conclusion: the word-granularity ceiling, not latent informativeness,
caused the step-2 failure. M3 soft-DP emission premise is supported at
phone granularity on real-audio latents. Still unproven: FREE_RUN_GEN
gap (head on generated latents), DP LLR behaviour, robustness to
rate/speaker beyond this panel. Next: apply phone-head to FREECAP Z
(generated) posteriors + DP prototype on RT sequences with
TRUNC/SUFFIX/WRONG_TARGET manipulations (CPU).
