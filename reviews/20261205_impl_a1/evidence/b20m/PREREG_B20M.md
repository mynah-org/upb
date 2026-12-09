# B20A mechanism — phonetic-specific supervision vs generic Tamil-domain adaptation (pre-registered 2026-12-05 ≈08:20 UTC, before
# any B20M training or generation)

## Question
B20A (verdict of record INCONCLUSIVE, checkpoints and records unchanged): realigning the released encoder on the B11 Tamil
backbone with Tamil rows restores ɻ access (S1 .071 → .899 = table .900); a replay-only control stays at .058. The review found
that the arms were not exposure-matched (5,657 vs 5,346 retained rows; the loader replica below shows the control consumed
+22.6 % frames, not the +11.4 % manifest estimate). Is the restoration driven by ɻ-specific label supervision, or by generic
adaptation to the Tamil domain (audio, speakers, prompts, channel)?

## Arms (encoder realignment, B20A recipe UNCHANGED: a20_realign.sh with train_cpe_distill.py, contextual_factorized, init
## released UPB-23 seed1, merged B11 teacher hf_v3_b11_lora4000 = 5fcce1d9, 800 updates, batch 8, lr 3e-4, layers 4,12,
## z/layer/flow/EOS 1/.5/.25/.1, feature v1, seed 20261201, max 20 s, prompt 5 s)
- **(i) ta** — the B20A Tamil arm, REUSED (B20A-enc-ta, checkpoint 1e383d95, manifest weekend/b20/data/ta_realign).
- **(ii) neut** — the SAME 5,747 rows, audio, prompts and sampler order; every ɻ in the Tamil labels becomes r (ɻː → rː). Exposure
  identical by construction (ledger: retained 5,657 / consumed frames 371,125 = (i)); 0 ɻ labels consumed, 1,015 consumed rows
  whose audio carries ɻ.
- **(iii) nor** — the 2,555 Tamil rows WITHOUT ɻ + the same 2,300 replay rows + 891 / 1 extra mls23 / mls7d replay rows
  (loader-safe units). Retained 5,659 (+0.04 %), consumed frames 371,778 (+0.18 %), Tamil consumed frames 148,078 = 72 % of (i):
  the Tamil-domain dose is lower by construction (no more ɻ-free Tamil rows exist outside the eval panel), reported not hidden.
- **(iv) rep** — replay only. Rule fixed now: (iv) is trained only if the loader-replica ledger shows retained rows AND consumed
  frames within ±2 % of (i). Otherwise the exactly matched replay control is **BLOCKED** (prerequisite: a short-utterance Mixed23
  replay pool, ≥ ≈3.5 k loader-safe rows averaging ≈6 s; the staged pools average 9–11 s per row, and at 800 × 8 draws equal
  consumed frames require equal mean row length), and the historical B20A control (retained −5.5 %, consumed frames +22.6 %, i.e.
  MORE replay dose, the conservative direction for a null control) is used as the replay reference, labelled as mismatched.
Loader replica (b20m_build.py): the trainer's own read_manifest / assign_independent_prompts / trim_edges / 20 s drop and its
sampler (random.Random(20261201), 800 × 8); validated against the real trainer counts (5,657 and 5,346 exactly); frames formula
checked against Mimi on 8 files. Each trainer run must report the ledger's retained-row count (else INCOMPLETE).
Eval-only safety: every train manifest passes data/eval_open/ta/tools/check_denylist.py (0 hits); no ta3_x eval / B40 hold file
or speaker in any extra row.

## Evaluation (b20m_access.py = B20A's b20_access.py, interfaces restricted to the new encoders)
B11 backbone, the same 107 ta3_x items, prompts, seeds 11 / 12, language "ta" with null fallback (B20A behaviour). Gate: realign_ta
regenerated at seed 11 on 3 items must be bitwise equal to the B20A-eval-r wavs; table / S1 / (i) / historical control outputs
are the B20A-eval-r wavs, rescored on CPU with PROBE_TOKENS_OUT. Evaluator: Tamil SSL L12 probes (ssl_probe_score.py unchanged).
Readout v2 (LM2 correction): fixed text-only expected-token contract (ta_contract.json, 883 tokens in validated cells), VALIDATED
(pair, position) cells only — primary ɻ|r MEDIAL, secondary ɖ|d MEDIAL — complete cases intersected per pair, all-expected (MF)
denominator, speaker → item resampling (2,000, seed 0) on both denominators. The open-licence Tamil dev panel (another agent) is a
separate later readout of the same checkpoints when it is ready; its sealed confirmation part is not used.

## Decision rule (primary ɻ|r medial; both denominators must agree)
- **PHONETIC_SPECIFIC_SUPPORTED:** d(i) − d(ii) ≥ .10 with lower 95 % > 0.
- **DOMAIN_ADAPTATION_SUPPORTED:** upper 95 % (d(i) − d(ii)) ≤ .10 AND lower 95 % (d(ii) − d(replay reference)) > 0.
- **BOTH_COMPONENTS:** the first condition AND lower 95 % (d(ii) − d(replay reference)) > 0.
- **INCONCLUSIVE:** anything else. TECHNICAL_FAILURE: parity / generation / ledger mismatch.
Descriptive: (iii) − replay (Tamil domain without ɻ carriers, 72 % Tamil dose), (ii) − (iii) (ɻ-carrier audio with neutral labels
vs no ɻ audio), each arm vs S1 / table, ɖ|d medial, FA. The B20A verdict of record is unchanged whatever the outcome.

## Budget
2 (or 3) × ≈16 min training + ≈12 min generation (642 clips) ≈ 45–60 GPU-min; booked 60. CPU scoring ≈45 min.
