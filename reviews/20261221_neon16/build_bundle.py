#!/usr/bin/env python3
"""Assemble Neon #16 inline bundle (sanitized, <150KB) from repo receipts.

usage: build_bundle.py OUT.md [FT3_RECEIPT.md]
Prints byte count + END marker; asserts <150000 bytes.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
extra = Path(sys.argv[2]) if len(sys.argv) > 2 else None

PROMPT = """\
You are the independent scientific co-reviewer (Neon High) for the UPB universal phonetic backbone program. Read-only review: do not ask to edit files, run commands, or access anything beyond this bundle. Confirm in your first line: the END OF INPUT marker and the number of FILE sections.

Measured facts are in the receipts below; hypotheses are labelled as such there. Classify claims likewise in your answer. Five questions:

Q1 DOSE EXTENSION (section 61.4). Two-seed endpoint agreement at 2000 natural steps (q recall .352/.370, PT dual PASS both, ayn retained both). R1B dose curve: q .074/.241/.296/.333 at 500/1000/1500/2000, AUC .548/.732/.788/.833, delta CI-lo monotone rising, FA flat .05-.09, slope 1500->2000 +.037 recall (decelerating). Design (DOSE_EXTENSION_DESIGN.md): single package arm, 3000 steps seed 23, PT-context-expanded replay at matched speech-seconds (196 rows/28 speakers -> ~392 rows/50+ speakers from a 1033-file/55-speaker pool), EOS endpoints mandatory. Judge: (a) package vs dose-only vs context-only arms given the deceleration and the ALLOCATION grad-probe result; (b) LR schedule scaling options from the 2000 recipe (cosine-to-3000 vs warm restart implications); (c) seed choice (23 first for matches vs 11); (d) what outcome would falsify the consolidation reading vs memorization at 3000.

Q2 EOS. B3b official diagnose: PV late .360 (lowest arm; parent .50), PT premature .304 (worst arm; parent .174, A1 .280, A2 .100), caps8 2.26% pooled (item-effect >> seed-effect variance). Section 61.3 target-end-truth condition (PV late >= .40) NOT met -> arm closed. Judge: (a) is closing 61.3 right, or does PT premature .304 at 2000 dose itself motivate a boundary-targeted arm (and which mechanism, given late=fast/early=slow speech-rate split)? (b) rollout-state head refit diagnostic priority now? (c) EOS endpoints needed in the dose arm to separate dose vs seed for PT premature.

Q3 TRACK C. Falsifier-1 (PTACQ 2-pair mismatched donor): INCONCLUSIVE instrument (no pair with both valid matched+mismatched cells; off-manifold collapse both directions). Scaled TRIM25P falsifier (13 pairs, rotation donors, L12 alpha1.0) running/just-read (see FT3 section if present). v2 design: shared-prefix + span-only patching with built-in off-window/mismatched-span/alpha0 falsifiers and length-stratified readout. Judge: (a) is v2 the right successor, or should scaled whole-trajectory falsifier on TRIM25P decide first? (b) span definition risks (halo, token-to-step mapping); (c) what result pattern would upgrade section-57 causal claims from provisional.

Q4 PROMOTION PATH. q full form fails recall-point (>=.40) and CI-lo (>+.20) legs on both seeds at 2000 (recall .352/.370, CI-lo +.177/+.154, n_marked=54). Promotion requires all five Neon #15 gates. Judge: (a) what evidence legitimately closes the q legs (dose to 3000 extrapolation suggests recall ~.38-.42 — is that sufficient without panel enlargement, and is a larger probe panel a gate-form change requiring preregistration?); (b) sequencing of dose/context/EOS evidence toward a section-62 candidate; (c) anything in the current gate stack you would challenge as too weak/strong, with reasons.

Q5 REPLAY QUALITY. Grad probe: ALLOCATION (donor energy ~25x PT replay per batch, orthogonal). Q5 audit: PT erosion diffuse vowel drift, replay = 196 rows/28 speakers/2853s (~4 draws per unique row). Judge the context-expansion sourcing plan (matched speech-seconds, more speakers) vs alternatives (consolidation branch from 1000 steps; per-contrast replay targeting given diffuse erosion). What measurement in the D3 arm would discriminate context-diversity benefit from dose benefit?

End with a clear verdict per question and an overall recommendation. Distinguish measured facts from hypotheses throughout.
"""

def read(rel, limit=None):
    t = (ROOT / rel).read_text(encoding="utf-8")
    return t[:limit] if limit else t


parts = [PROMPT]
t = read("docs/SUPERVISED_TRACK.md")
parts.append("\n\n===== FILE: docs/SUPERVISED_TRACK.md (sections 60-61) =====\n" + t[t.index("## 60."):])
parts.append("\n\n===== FILE: reviews/20261220_s60/REPORT.md =====\n" + read("reviews/20261220_s60/REPORT.md"))
parts.append("\n\n===== FILE: reviews/20261220_eos_cpu/B3B_EOS.md =====\n" + read("reviews/20261220_eos_cpu/B3B_EOS.md"))
parts.append("\n\n===== FILE: reviews/20261220_eos_cpu/EOS_CPU.md (first 6000 chars) =====\n" + read("reviews/20261220_eos_cpu/EOS_CPU.md", 6000))
parts.append("\n\n===== FILE: reviews/20261220_s61prep/GRADPROBE_RECEIPT.md =====\n" + read("reviews/20261220_s61prep/GRADPROBE_RECEIPT.md"))
parts.append("\n\n===== FILE: reviews/20261220_s61prep/DOSE_EXTENSION_DESIGN.md =====\n" + read("reviews/20261220_s61prep/DOSE_EXTENSION_DESIGN.md"))
parts.append("\n\n===== FILE: reviews/20261220_trackc/FALSIFY1_RECEIPT.md =====\n" + read("reviews/20261220_trackc/FALSIFY1_RECEIPT.md"))
parts.append("\n\n===== FILE: reviews/20261220_trackc/TRACKC_V2_DESIGN.md =====\n" + read("reviews/20261220_trackc/TRACKC_V2_DESIGN.md"))
if extra and extra.exists():
    parts.append(f"\n\n===== FILE: {extra.name} =====\n" + extra.read_text(encoding="utf-8"))
else:
    parts.append("\n\n===== FILE: FT3 RECEIPT =====\n[PENDING at bundle build: scaled TRIM25P falsifier readout not yet available; treat Track C Q3 on design merits + falsifier-1 evidence only.]")

bundle = "".join(parts)
bundle = re.sub(r"/Users/[^\s\"']+", "HOME", bundle)
bundle = re.sub(r"gabriele@[^\s\"']+", "user@host", bundle)
bundle += "\n\nEND OF INPUT\n"
out.write_text(bundle, encoding="utf-8")
nbytes = len(bundle.encode("utf-8"))
print(f"bundle bytes={nbytes} sections={len(parts)} limit_ok={nbytes < 150000}")
assert nbytes < 150000
