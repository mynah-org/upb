#!/usr/bin/env python3
"""Assemble the Neon High inline bundle for the EOS2 review (<150k bytes)."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]


def rd(rel, lo=None, hi=None):
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    if lo is not None:
        lines = lines[lo - 1:hi]
    return "".join(lines)


parts = []
parts.append("""# Neon High independent review — UPB EOS/temporal architecture, round 2

You are an independent scientific co-investigator. Read-only review: do not
propose editing files, running commands, or launching jobs. Classify every
material claim as measured fact vs hypothesis. Your first line must confirm:
"MARKER CONFIRMED <n> files" and you must quote the END OF INPUT marker at
the end of this bundle verbatim in your last line.

Context: UPB is a compact multilingual TTS backbone (Pocket-TTS-derived,
single causal transformer stream, IPA prefix + voice prefix + acoustic
frames at 12.5 fps, EOS decided by a head on the acoustic latent z with a
countdown in serving). Repeated phonetic acquisitions succeed; temporal
generation (stopping, terminal silence, premature stops) is fragile.
Frozen-state EOS monitors were falsified as a class (linear probes on
frozen hidden states incl. an EOS tap carrying completion information do
not beat baselines free-running); induced representations via backbone
adaptation remain open. Previous round adopted: P0 = IPA-prefix
attention-cursor diagnostic + on-manifold flow-feedback training;
P1 = factorised linguistic-completion x acoustic-ending heads;
P2 = stop-gradient twin aux after words[] QA. This round audits the real
attention implementation, prototypes P0/P1 on CPU synthetics, revises a
causal terminal-silence gate, designs shared temporal supervision, and
prepares acquisitions.

## Questions

Q1 (P0 attention cursor): Given the audited implementation (diagnostic
extraction via SDPA side-band proxy; training-time terminal EOS slot;
CFG row 0 conditional), is the attention-cursor diagnostic well-posed?
Which confounders (attention sink, row-0-only signal, capture-vs-nocapture
97/100 non-identity, term10 off-by-one) could fake or mask a cursor?
Critique the falsification gates in the prototype README. Is
diagnostic-only extraction truly zero-overhead, and what gate proves it?

Q2 (P0+P1 factorisation): The CPU synthetic result is: with hard negatives
in training all head families saturate; only under compositional holdout
does conditional factorisation compose. Is the proposed LAN requirement
(hold out C x A cells from aux supervision) sufficient and identifiable?
What alternative simpler mechanisms beat factorisation here? Where can
target leakage or clock-only shortcuts enter through the A head
(silence-age definition) or the cursor features?

Q3 (combined P0+P1): Are the ablation switches (cursor-only / heads-only /
both / parent pass-through) identifiable as designed, or do interactions
(on-manifold feedback changing the very attention the cursor reads)
break attribution? Propose the minimal discriminating experiment matrix.

Q4 (terminal-silence gate v2): One false cut is proved unavoidable by any
energy-only causal rule (17.5 s pause). Is the pause-adaptive hangover +
completion-conditional backstop design sound, and is retaining 63% of
legit savings at 0 false cuts (proxy) the right operating point vs the
oracle? What would you require before any serving use?

Q5 (shared temporal state + rate): The temporal design proposes one
per-frame trunk (progress, boundary distance, pause-now) with rate as a
separate prefill scalar, and attributes rate non-transfer to learned
pooling from prompt/content decorrelation. Attack this: alternative
mechanisms, identifiability of the C-1 battery predictions, and whether
the shared trunk risks the same clock-shortcut failure. Rank P0/P1/P2
vs the shared-state screen by expected information per GPU-hour.

End with a clear verdict per question: PURSUE / REVISE / DROP, plus the
single most informative next experiment.

""")

def add(title, body):
    parts.append(f"\n===== FILE: {title} =====\n{body}")

add("reviews/20261228_eos2/attention/ATTENTION_AUDIT.md",
    rd("reviews/20261228_eos2/attention/ATTENTION_AUDIT.md"))
add("upbn/train.py lines 204-265 (assemble + forward excerpt)",
    rd("upbn/train.py", 204, 265))
add("experiments/r9/next/tf_attn.py lines 253-345 (attention proxy excerpt)",
    rd("experiments/r9/next/tf_attn.py", 253, 345))
add("reviews/20261228_eos2/proto/README.md",
    rd("reviews/20261228_eos2/proto/README.md"))
add("reviews/20261228_eos2/proto/cursor.py",
    rd("reviews/20261228_eos2/proto/cursor.py"))
add("reviews/20261228_eos2/proto/factorised_heads.py",
    rd("reviews/20261228_eos2/proto/factorised_heads.py"))
add("reviews/20261228_eos2/forensics/FORENSICS2.md lines 1-330",
    rd("reviews/20261228_eos2/forensics/FORENSICS2.md", 1, 330))
add("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 22-95 (premises+Q1 intro)",
    rd("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md", 22, 95))
add("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 116-211 (trunk, gradients, gates)",
    rd("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md", 116, 211))
add("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 231-288 (rate mechanism ranking)",
    rd("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md", 231, 288))
add("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 324-359 (C-1 predictions)",
    rd("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md", 324, 359))
add("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 440-525 (rate conditioning + ranked options)",
    rd("reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md", 440, 525))
add("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 92-157 (Q-series conflict + counting rule)",
    rd("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md", 92, 157))
add("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 293-396 (KA-VEL2 power + panel spec)",
    rd("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md", 293, 396))
add("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 397-463 (ranked acquisitions + readiness)",
    rd("reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md", 397, 463))
add("PLAN.md section 13.41", rd("PLAN.md", 2166, 2195))
add("reviews/20261228_eos/neon/RECONCILIATION.md (previous round)",
    rd("reviews/20261228_eos/neon/RECONCILIATION.md"))

parts.append("\n===== END OF INPUT =====\n")
text = "".join(parts)
text = text.replace("/Users/gabrielemastrapasqua", "~")
out = ROOT / "reviews/20261228_eos2/neon/NEON_BUNDLE.md"
out.write_text(text, encoding="utf-8")
n = len(text.encode("utf-8"))
print(f"bundle bytes={n} files={text.count('===== FILE:')} -> {out}")
assert n < 150000, "bundle too large"
assert "~/" not in text or "/Users/" not in text
