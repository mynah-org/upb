# Reconciliation — independent prosody implementation reviews

| Finding | Reviewer | Classification | Evidence / action |
|---|---|---|---|
| typed lane and A0/A1 initialization are append-only and function-preserving | Neon, Muse | CONFIRMED | 93 focused tests, including zero boundary columns and event-bearing parity |
| evaluator/serving/inference forwarding must be paired and fail closed | Neon, Muse | CONFIRMED | paired-argument guards and evaluator contract tests |
| known boundary can disappear on punctuation-only IPA word | Muse | CONFIRMED NEW | encoder and manifest now reject known positions without a phonetic word-final token |
| A1 readout must use HEAD evaluator/bridge, not historical pinned evaluator | Muse | CONFIRMED NEW | smoke specification requires exact HEAD evaluator hash and readout before full training |
| smoke step override could accidentally launch 8,000 steps | Neon | CONFIRMED NEW, FIXED | `run_train.sh` now passes validated `STEPS`; launcher regression tests cover 10, 8000, empty, 0, nonnumeric and 8001; final Neon review returned GO for bounded smoke |
| receipts need exact sidecar and manifest chain | Neon, Muse | PARTIALLY CLOSED | builder verifies sidecar receipt, pool/sidecar hashes and emits matched manifest hashes; runtime worker preflight still must record them |

The reviews are independent implementation input, not scientific evidence or
owner authorization. Runtime claims remain provisional until the worker smoke
and exact A1 readout finish. Neon’s final bundle review was `GO` for the
10-step smoke only; it did not verify worker runtime behavior.
