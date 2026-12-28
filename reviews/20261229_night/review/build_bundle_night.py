#!/usr/bin/env python3
"""Neon-XHigh night-review bundle (LAN window 2026-12-28/29). <150KB inline."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "reviews/20261229_night/review/NEON_BUNDLE_NIGHT.md"

HEADER = """# Independent review request — UPB LAN night 2026-12-28/29 (Neon XHigh)

Read-only review: do not edit, execute, launch, access credentials, or
grant GO. Confirm the END OF INPUT marker and file count in line 1.
You are asked to attack assumptions, not approve conclusions.

Tonight so far (coordinator-verified facts; challenge them):
- Worker dgx1 redeployed to HEAD 499618b4 (hash-verified), budget guard
  COMPLETE 230.859/380 GPU-h, STIT 8b9631f3, disk 341G free, queue drained.
- Stage -1 CPU: Amharic census executed two-build identical (16,866 rows /
  493 speakers exact; CH 3,187 tokens o1+o6 passes its gate; QW = 1 token;
  Q value UNFROZEN A1). KA-VEL2 census: staged FLEURS donor pool exhausted
  (461 rows; all 219 k' rows already used by KAVEL v1+v2; supply primary
  tokens = 0; counter validated against prep2 anchor 99/177/30/18).
  FLEURS ka_ge not in worker cache; CV ka absent.
- Arabic sec.d: pinned serving bundle consumes prompt_ipa only as a
  skip-guard (never acoustically); ar train pool 10,074 rows contain zero
  stress marks (Arm C dropped per round-3 gate); 2/10 diag ids sit in the
  staged heldout file, 4 in neither train nor heldout.
- R1(ii) strict-coverage recomputation over oracle spans: control gates
  pass (PT 0.9125, AR 0.9571 strict-complete at k=2); premature-band
  incomplete frac PT 4/18 (Wilson95 upper 0.452), AR 1/30 (upper 0.167);
  zero-premature premise holds at preregistered k=2, flips for PT at k=4.
- GPU Stage 0 queued/piped serially on dgx1: EOS battery preserve-panel
  baselines (D3A3000 raw running, D3b@3000-R1 EMA, D3A3000 EMA) plus S0
  parity pair (free-run capture without/with --attn cloned from a proven
  FREECAP-PT entry; planned identity comparison of wav hashes + EOS
  traces). Battery entries passed clone_guard with bundle rev e58f996.

Questions:
Q1 (upstream divergences): Attack the ranking D1 (target-end trimming) >
   D3 (CFG-guided EOS never trained) > D5 (end_on_pause). Is any rejected
   mechanism (min-frames, recurrent/FSM, threshold) actually still live?
   Is the SEQTRIM prevention evidence being over-read vs the inconclusive
   cure? What single experiment most discriminates D1 vs D3 vs on-manifold
   feedback (M0/M1) per GPU-hour?
Q2 (historical negatives + R1): Attack the three replication warrants
   R1/R2/R3 and any VALID NEGATIVE closures you judge premature (spot-check
   NEG-15/17/25/31 reasoning from the excerpts). Is k=2 the defensible
   primary for strict coverage given the PT k=4 flip, or is the premise
   actually reopened?
Q3 (Stage-0 execution): Attack the battery/S0 design as queued: raw+EMA
   baselines for D3A3000 (extra spend justified?), S0 parity via
   freecap+attn cloning (what identity metric exactly, what if armed
   capture perturbs silently?), Arabic arm-C drop and arm-B pool-IPA plan.
Q4 (next spend): Given budget 149.1 GPU-h remaining and §13.43 envelope,
   rank next GPU spends: M0/M1 on-manifold (torch port owed), trimmed-target
   continuation dose-form test (D1), guided-EOS anchor (D3), E-B end_on_pause
   serving A/B (D5), Arabic powered A/B, fixed-Tv. One schema only if you
   would kill an item outright.

Tag material claims [MEASURED FACT]/[HYPOTHESIS]/[UNVERIFIED]. End with a
verdict per question plus the single highest-value next experiment.

"""


def rng(path, a, b):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[a - 1 : b])


def whole(path):
    return (ROOT / path).read_text(encoding="utf-8")


BLOCKS = [
    ("upstream D1/D3/D5 + bottom line", lambda: rng("reviews/20261229_night/upstream/UPSTREAM_AUDIT.md", 222, 360)
     + "\n" + rng("reviews/20261229_night/upstream/UPSTREAM_AUDIT.md", 548, 575)),
    ("negatives audit counts + R1-R3 spec", lambda: rng("reviews/20261229_night/negatives/NEGATIVES_AUDIT.md", 55, 75)
     + "\n" + rng("reviews/20261229_night/negatives/NEGATIVES_AUDIT.md", 735, 845)),
    ("R1 receipt", lambda: whole("reviews/20261229_night/negatives/R1_RECEIPT.md")),
    ("Arabic sec.d receipt", lambda: whole("reviews/20261229_night/arabic/SEC_D_RECEIPT.md")),
    ("eosfix LAN prerequisites (EOSFIX.md 156-220)", lambda: rng("reviews/20261228_cont/eosfix/EOSFIX.md", 156, 220)),
]


def main():
    parts = [HEADER]
    for i, (title, fn) in enumerate(BLOCKS, 1):
        parts.append(f"\n===== FILE {i}: {title} =====\n{fn()}\n")
    parts.append("\nEND OF INPUT\n")
    bundle = "".join(parts)
    OUT.write_text(bundle, encoding="utf-8")
    print(f"files={len(BLOCKS)} bytes={len(bundle.encode())} out={OUT}")


if __name__ == "__main__":
    main()
