# Helium XHigh H3 challenge — coordinator reconciliation

Date: 2026-12-29. Reviewer output: `HELIUM_ANSWER.txt` (26,398 bytes,
marker + 5 files confirmed; 3 files truncated in-bundle, disclosed by
the reviewer). Helium's verdict on the drafted L0→L1→L2 design: **NO —
not as drafted**; ranked verdict withholds GO for training and for
locking the contract as permanent. Every material finding below was
checked against source/receipts by the coordinator. Classes:
**CONFIRMED**, **ACCEPTED** (adopted into design/contract), **CORRECTED**
(error in an upstream subagent doc, errata appended), **DEFERRED**.

## Coordinator-verified facts added this window

- **Stage-0a Mac decomposition executed** (`stage0_mac/decompose_c0a0.py`,
  deterministic): paired C0→A0 (n=188): trail>2s 40→27 (−6.91pp, 95% CI
  [−11.70,−2.13], exact McNemar 17v4 p=0.007); Δlog(1+trail) −0.145
  [−0.216,−0.080]. By language: gain is **not yo-concentrated**
  (non-yo −6.10pp [−10.98,−1.83], McNemar 13v3 p=0.021; yo −12.5pp CI
  includes 0 at n=24 but Δlog1p −0.44 excludes 0). Helium's ≥80%-in-yo
  falsifier is **not triggered** (yo = 3 of 13 fewer >2s items).
- **STIT `speech_bounds` is an energy estimate**: verified in local
  mynah-stit source (`stit.speech_bounds/0` docstring: "They are energy
  ESTIMATES, not voice activity detection"; 20 ms RMS vs relative
  percentiles). UPB pin `8b9631f3…` re-check owed at LAN deployment.

## Accepted design changes (LAN_PLAN revised accordingly)

1. **Ordering replaced.** Old L0→L1→L2 (both contrasts vs L0) is replaced
   by Helium's stages: **Stage 0** CPU preflights P1/P2+/P3/P4+ (0 GPU-h;
   P1 mismatch = hard stop) → **Stage 1** conditional C0 re-gen on C2's
   exact bundle + `A0-raw` volatility probe fused with the Gate-0 C3
   capture audit (~0.3–0.6 GPU-h) → **Stage 2** `L2` first (P_filt =
   exact A0 kept filenames, untrimmed wavs; `A0 − L2` is the pure
   row-matched trimming contrast, A0 reused free) → **Stage 3** ONE
   contingent arm (L1 / L3_strat / L0+2nd seed). Happy path ≈0.85 GPU-h.
2. **Statistics replaced.** Co-primary endpoints: paired trail>2s with
   exact McNemar discordants + CI **and** continuous Δlog(1+trail);
   equivalence by TOST ([−2,+2]pp), never "CI includes 0 = equivalent";
   overall + yo/non-yo always; credit requires ≥65% of the verified gap
   with agreeing continuous endpoint; `dur_ratio<0.6` guardrail kept but
   supplemented by a terminal-completeness check where calibrated
   (dur_ratio cannot see a clipped 100–300 ms final consonant).
3. **P9 reframed.** Between fresh-fork C0/A0, ramped EMA is a variance
   amplifier (~57-step window; all 218 replay repeats land inside it),
   not a mean-shift confound. `A0-raw ≈ A0-EMA` does **not** test parent
   retention; retention is recorded UNTESTED pending a constant-0.999
   fork (deferred Stage 5). Volatility falsifier: |A0-raw − A0-EMA| ≥3pp
   or ≥3 caps → multi-step checkpoints + 2nd seed mandatory.
4. **New confounds recorded:** length-bucketing absence (Kyutai buckets,
   UPB shuffles), prompt-mate reassignment/singleton drops under
   filtering, repeat saturation inside the EMA window, non-equivalent
   trimming populations (L1−L0 on 7,021 ≠ A0−L2 on 5,323), batch-order
   divergence across pool sizes at seed 23.
5. **Contract demoted to provisional v0.1** with Helium §5 amendments
   applied: STIT-only corroboration rule, masked-row
   `quiet_final_verified` rule, R2 frame-math corrected (exact counts
   per policy; guarantee claim withdrawn), `eos_frame` →
   `post_speech_start_frame` with `eos_slot` reserved for `n_frames`,
   `encode_rounding_policy` declared, no destructive wav rewrites
   (sample offsets recorded), counter-ordering and LAN provenance
   companions specified. All test-pinned (24 tests).

## Corrections to subagent documents (errata appended in place)

- `PREPROCESS_AUDIT.md`: P9 falsifier logic withdrawn (item 3 above);
  P10 parent mislabel corrected (parent = D3A3000-EMA, not C0).
- `SILENCE_PRIOR.md`: "refuted" scoped to uncalibrated STIT ends;
  generated-trail figures attributed to A0 (27/188), C0 stated (40/188).

## Historical conclusions: adjudication

- **Overclaimed**: P9 attribution to C0→A0; A0-raw as P9 falsifier;
  unscoped "refuted" for silence-prior; `eos_weight=0.1` harmlessness by
  upstream parity (UPB lacks upstream's aligned trim, bucketing, and
  constant EMA — dilution risk stands until measured).
- **Underclaimed** (accepted as Stage-0 items): bucketing omission,
  prompt-mate effects, pre-trim lineage of `replay_pvdeespt_trim.jsonl`,
  `dropped_long` rescues, wav-rewrite quantization, parent's
  `trim_silence_env` (decided by P1/`config.json` read, T0 in the
  Arabic/Italian audit converges on the same read).
- **Arabic/Italian preprocessing hypotheses** (subagent D): A3 and I1
  code-closed against; A4 confined to the C2 label path; T0 checkpoint
  config read is the shared first discriminator. Kept separate from EOS.

## Verdict of this reconciliation

Helium's challenge is adopted in full where it is source-backed, which
is everywhere checked here. The LAN_PLAN H3 section is rewritten to
Stages 0–3 with Helium's falsifiers; M1 v2 remains sequenced *after*
H3 attribution and Gate-0, as the brief requires. No GO is granted by
this review for training, deployment changes, or contract permanence.
