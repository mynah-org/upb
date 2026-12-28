#!/usr/bin/env python3
"""Assemble the Neon round-3 inline bundle (<150KB) for the 2026-12-28 cont window."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "reviews/20261228_cont/neon/NEON_BUNDLE.md"

HEADER = """# Independent review request — UPB continuation window 2026-12-28 (round 3)

You are the independent scientific reviewer. Read-only: do not edit, execute,
launch, access credentials, or grant GO. Confirm the END OF INPUT marker and
the file count in your first line.

Context: UPB is one universal phonetic backbone (Pocket-TTS-derived flow
matching over IPA segments). Round 2 (bundle in reviews/20261228_eos2/neon/)
gave REVISE x5 on EOS/temporal designs; this round implements those
corrections on CPU and adds two new diagnostic lines (Arabic pronunciation
fidelity, expressive/temporal fidelity) plus an acquisition-readiness audit.
All new code is PROVISIONAL, Mac-only, zero GPU-h spent.

Questions:
Q1 (eosfix): Do cursor_contract/causal_labels/factorised_loss/splits actually
   implement the round-2 corrections (no terminal sentinel, pinned layout,
   row-0-only under CFG, causal A, log-space loss with zero A-gradient on
   C=0 frames, label-matched joint control, utterance/speaker-disjoint
   splits)? Find any remaining leakage, sentinel, or supervision-density
   confound. Are the negative controls decisive?
Q2 (Arabic): Is the frontend-vs-realization separation sound given the pack
   manifest gaps (null frontend_id/ipa_route/expected_ipa on ar rows, stale
   prompt_ipa on alt rows)? Is the A/B/C/D matched experiment (with an
   evaluator independent of the pack recognizer) identifiable and falsifiable?
   What is missing?
Q3 (expressive/fixed-Tv): Is the fixed-Tv post-Mimi prefix permutation design
   identifiable (identity/shuffle/reverse at fixed Tv, multiset preserved)?
   Do the IT acoustic findings (span compression, rate increase, pause
   halving, pitch-range compression) support a shared temporal-encoding
   deficit hypothesis over per-language frontend errors? What would falsify?
Q4 (LAN order): Sanity-check the dependency order and GPU-h estimates in the
   final block (S0 -> M0/M1 -> T-1 -> M2 -> Arabic A/B/C -> fixed-Tv ->
   KA-VEL2 census -> Amharic census -> permanent battery). Flag any experiment
   that should be dropped, merged, or gated differently.

Tag every material claim [MEASURED FACT], [HYPOTHESIS], or [UNVERIFIED].
End with a clear verdict per question.

"""

BLOCKS = [
    ("reviews/20261228_eos2/neon/RECONCILIATION.md", None),
    ("reviews/20261228_cont/eosfix/cursor_contract.py", None),
    ("reviews/20261228_cont/eosfix/causal_labels.py", None),
    ("reviews/20261228_cont/eosfix/factorised_loss.py", None),
    ("reviews/20261228_cont/eosfix/splits.py", None),
    ("reviews/20261228_cont/eosfix/EOSFIX.md", None),
    ("reviews/20261228_cont/eosfix/test_cursor_contract.py", None),
    ("reviews/20261228_cont/eosfix/test_factorised_loss.py", None),
    ("reviews/20261228_cont/arabic/ARABIC_DIAG.md", None),
    ("reviews/20261228_cont/expressive/EXPRESSIVE2.md", (130, 292)),
    ("reviews/20261228_cont/acquisition2/ACQ2.md", (360, 415)),
]


def main() -> None:
    parts = [HEADER]
    n = 0
    for rel, span in BLOCKS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        if span:
            text = "\n".join(text.splitlines()[span[0] - 1 : span[1]])
        n += 1
        parts.append(f"\n===== FILE {n}: {rel} =====\n{text}\n")
    parts.append("\nEND OF INPUT\n")
    bundle = "".join(parts)
    OUT.write_text(bundle, encoding="utf-8")
    print(f"files={n} bytes={len(bundle.encode('utf-8'))} out={OUT}")


if __name__ == "__main__":
    main()
