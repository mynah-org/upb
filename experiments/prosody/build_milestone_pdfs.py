#!/usr/bin/env python3
"""Build the current UPB milestone PDFs with ReportLab."""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


OUT = Path("output/pdf")
OUT.mkdir(parents=True, exist_ok=True)
BLUE = colors.HexColor("#1d4ed8")
DARK = colors.HexColor("#172033")
PALE = colors.HexColor("#eff6ff")
GREY = colors.HexColor("#475569")


styles = getSampleStyleSheet()
styles.add(ParagraphStyle("TitleUPB", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=DARK, spaceAfter=12))
styles.add(ParagraphStyle("SubtitleUPB", parent=styles["Normal"], fontSize=10.5, leading=14, textColor=GREY, spaceAfter=14))
styles.add(ParagraphStyle("H1UPB", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=BLUE, spaceBefore=8, spaceAfter=7))
styles.add(ParagraphStyle("H2UPB", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=DARK, spaceBefore=7, spaceAfter=5))
styles.add(ParagraphStyle("BodyUPB", parent=styles["BodyText"], fontSize=9.2, leading=13, spaceAfter=6))
styles.add(ParagraphStyle("SmallUPB", parent=styles["BodyText"], fontSize=7.6, leading=10, textColor=GREY, spaceAfter=4))
styles.add(ParagraphStyle("TableUPB", parent=styles["BodyText"], fontSize=7.1, leading=8.7, spaceAfter=0))
styles.add(ParagraphStyle("TableHeadUPB", parent=styles["TableUPB"], fontName="Helvetica-Bold", textColor=DARK))
styles.add(ParagraphStyle("CalloutUPB", parent=styles["BodyText"], fontSize=10, leading=14, backColor=PALE, borderColor=BLUE, borderWidth=.6, borderPadding=7, spaceBefore=5, spaceAfter=9))
styles.add(ParagraphStyle("CenterSmall", parent=styles["SmallUPB"], alignment=TA_CENTER))


def P(text, style="BodyUPB"):
    return Paragraph(escape(text).replace("\n", "<br/>"), styles[style])


def rich(text, style="BodyUPB"):
    return Paragraph(text, styles[style])


def table(data, widths=None, header=True, font=7.7):
    converted = []
    for row_index, row in enumerate(data):
        converted.append([
            cell if hasattr(cell, "wrap") else Paragraph(
                escape(str(cell)).replace("\n", "<br/>"),
                styles["TableHeadUPB" if header and row_index == 0 else "TableUPB"],
            )
            for cell in row
        ])
    t = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold" if header else "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("LEADING", (0, 0), (-1, -1), font + 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")), ("TEXTCOLOR", (0, 0), (-1, 0), DARK)]
    for row in range(1 if header else 0, len(data)):
        if row % 2:
            commands.append(("BACKGROUND", (0, row), (-1, row), colors.HexColor("#f8fafc")))
    t.setStyle(TableStyle(commands))
    return t


def chart(title, labels, values, ymax, suffix="%"):
    w, h = 160 * mm, 55 * mm
    d = Drawing(w, h)
    d.add(String(0, h - 10, title, fontName="Helvetica-Bold", fontSize=9, fillColor=DARK))
    x0, y0, bw, bh = 20, 12, w - 35, h - 27
    d.add(Rect(x0, y0, bw, bh, strokeColor=colors.HexColor("#94a3b8"), fillColor=None))
    n = len(values)
    step = bw / n
    for i, (lab, val) in enumerate(zip(labels, values)):
        bar_h = max(1, bh * val / ymax)
        x = x0 + i * step + step * .2
        d.add(Rect(x, y0, step * .6, bar_h, strokeColor=BLUE, fillColor=colors.HexColor("#60a5fa")))
        d.add(String(x + step * .3, y0 - 9, lab, textAnchor="middle", fontSize=7, fillColor=DARK))
        d.add(String(x + step * .3, y0 + bar_h + 3, f"{val:g}{suffix}", textAnchor="middle", fontSize=7, fillColor=DARK))
    return d


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.line(18 * mm, 14 * mm, 192 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 9 * mm, "UPB — scientific milestone 2026-12-14")
    canvas.drawRightString(192 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def build(path: Path, title: str, subtitle: str, story):
    frame = Frame(18 * mm, 18 * mm, 174 * mm, 258 * mm, id="normal")
    doc = BaseDocTemplate(str(path), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm, topMargin=17 * mm, bottomMargin=18 * mm)
    doc.addPageTemplates([PageTemplate(id="main", frames=frame, onPage=header_footer)])
    doc.build([P(title, "TitleUPB"), P(subtitle, "SubtitleUPB"), HRFlowable(width="100%", thickness=.7, color=BLUE, spaceAfter=12)] + story)


def technical_story():
    s = []
    s += [rich("<b>Milestone disposition.</b> Exploratory research result only. Neon High independently reviewed the corrected accounting. A0 and A1 remain research checkpoints; G1-original remains the immutable anchor. No public superiority claim and no new training are authorized by this report.", "CalloutUPB")]
    s += [P("This report consolidates the current UPB model evidence, the A0/A1 prosody campaign, the typed-boundary counterfactual, the current MIT frontend gate, and the reproducibility/listening artifacts. It distinguishes exploration, confirmation, and publication as separate evidence levels.")]
    s += [P("1. Scientific objective", "H1UPB")]
    s += [P("UPB seeks one compact shared phonetic backbone that can acquire phonetic capabilities from real speech, retain them, compose phonetic identities and modifiers including combinations never trained, and reuse them across languages and speakers without per-language models or added inference-time modules. Pocket TTS is the present experimental foundation, not the boundary of the objective.")]
    s += [P("The active research tracks are supervised model evolution (usable models, balanced replay and promotion gates) and compositional mechanisms (held-out composition, sequential acquisition and causal interventions). STIT is the separate, model-agnostic speech integrity and measurement toolkit.")]
    s += [P("2. Model genealogy and release identity", "H1UPB")]
    s += [table([
        ["Identity", "Role", "Disposition"],
        ["G1-original / W2-HYBRID", "Historical UPB-native anchor, seven-language pool, immutable checkpoint and public preview genealogy.", "Preserve unchanged; current anchor."],
        ["A0", "Same G1-era population and foundation with the prosody sidecar disabled.", "Exploratory matched control; not promoted."],
        ["A1", "Same population and foundation with typed boundary conditioning.", "Exploratory causal/mechanistic checkpoint; not promoted."],
        ["G1.1 candidate", "Partial MIT intervention for sw/xh/yo, historical routes retained for cs/en/hi/it.", "HELD: 612 unsafe + 2 alignment failures."],
    ], [35*mm, 75*mm, 64*mm])]
    s += [P("G1-original is not retroactively relabelled. Its historical eSpeak/route genealogy, checkpoint, public release and Reproducibility Pack remain separate from any recovered or enhanced derivation. The current G1.1 work is a new candidate derivation, not a correction of G1.")]
    s += [PageBreak(), P("3. A0/A1 campaign design", "H1UPB")]
    s += [P("A0 and A1 used the same 11,412-row training population, 142-row dev population, parent foundation, seed, recipe, 8,000 steps and checkpoint schema. The matched generation panel has 127 rows: cs 11, en 20, hi 20, it 20, sw 16, xh 20 and yo 20. Decoder settings were cfg 2.0, temperature 0.3, seed 11 and max 240 frames. A0 has no typed boundary events; A1 has 103 non-null boundary events in the panel and 97,588 known boundary positions.")]
    s += [table([
        ["Arm", "Checkpoint SHA-256 (prefix)", "Readout", "Conditioning"],
        ["A0", "e6732da1…0775d94d", "raw ea1771e…267545; EMA 77bfdc6a…cf787", "none"],
        ["A1", "0d516746…5adeb5", "raw 19bb48db…98f774; EMA 0f1052ca…d2b83", "typed boundaries"],
    ], [28*mm, 55*mm, 62*mm, 29*mm])]
    s += [P("Both full trainings and all matched generation contracts passed. A first generation-manifest adapter was defective for STIT; it produced the wrong schema and was discarded as an orchestration defect. The corrected manifest schema was used for the retained STIT observations; the defect did not change model checkpoints or result files.")]
    s += [P("4. Raw and EMA matched results", "H1UPB")]
    s += [table([
        ["Metric", "A0 raw", "A1 raw", "A0 EMA", "A1 EMA"],
        ["Median frames", "86", "93", "75", "77"],
        ["Median duration ratio", "1.1282", "1.1029", "0.9765", "0.9885"],
        ["Evaluator cap", "3/127 (2.36%)", "3/127 (2.36%)", "1/127 (0.79%)", "0/127 (0%)"],
        ["Evaluator frames==0 empty", "0%", "0%", "0%", "0%"],
        ["STIT internal pause", "11/124 (8.87%)", "9/124 (7.26%)", "7/120 (5.83%)", "12/122 (9.84%)"],
        ["STIT long trail", "96/124 (77.42%)", "98/124 (79.03%)", "89/120 (74.17%)", "95/122 (77.87%)"],
        ["STIT premature end", "14/124 (11.29%)", "15/124 (12.10%)", "11/120 (9.17%)", "12/122 (9.84%)"],
        ["STIT energy-empty", "3/127 (2.36%)", "3/127 (2.36%)", "7/127 (5.51%)", "5/127 (3.94%)"],
    ], [55*mm, 29*mm, 29*mm, 29*mm, 29*mm], font=7.1)]
    s += [P("STIT rows are not all paired for boolean measures: the denominators are measured rows and ABSTAINED rows remain missing. STIT silence/speech measures are energy estimates, not calibrated VAD, ASR, forced alignment or human naturalness.")]
    s += [chart("Evaluator cap rate — EMA matched panel", ["G1", "A0", "A1"], [2.36, .79, 0], 3, "%"), Spacer(1, 4)]
    s += [P("The EMA regime removes a raw-vs-EMA confound but does not confirm A1 prosody. A1 has zero evaluator caps and a duration ratio closer to one, yet its STIT internal-pause estimate is only a non-common-denominator energy proxy and its long-trail estimate remains high.")]
    s += [PageBreak(), P("5. Counterfactual boundary probe", "H1UPB")]
    s += [P("The preregistered probe held text, IPA, audio, prompt, seed and decoder fixed and replaced only boundary_events with null lists while preserving boundary_known. One unchanged event-bearing sentinel was required by the typed-panel contract and excluded from paired estimates.")]
    s += [table([
        ["Group", "Rows", "Result"],
        ["No original event", "48", "48/48 waveforms bit-identical between treatment and counterfactual."],
        ["Event-bearing", "78", "All 78 waveforms changed; 22 changed frame length; mean counterfactual−treatment duration +0.081 s."],
        ["All paired rows", "126", "Mean duration change +0.050 s; paired median 0."],
        ["Minor stratum", "17", "Mean +0.255 s counterfactual−treatment; 4 positive, 6 negative, 7 unchanged in CPU diagnostic."],
    ], [42*mm, 20*mm, 80*mm])]
    s += [P("The result is a causal statement about the typed input tensor under the tested raw-weight execution. It is not a causal statement about human-like pause semantics. The counterfactual direction is opposite to a naive pause-insertion hypothesis: removing events made the event-bearing outputs longer on average.")]
    s += [P("A CPU-only diagnostic found 11 lengthened, 11 shortened and 56 unchanged event-row durations after excluding the sentinel; quantiles were min −0.80 s, Q1 0, median 0, Q3 0 and max +4.40 s. Event slots do not include verified frame/time alignment, so no pre/post-boundary localisation was claimed.")]
    s += [P("Neon’s alternative mechanisms are: off-manifold boundary_known=true plus null events, generic conditioning drift and borderline EOS flips, a length/rate shortcut, and raw-weight single-seed instability. The cheapest discriminating suite is EMA generation-only: shifted-position, type-swap and boundary_known=false null controls, after a zero-GPU audit of saved waveforms.")]
    s += [P("6. G1-original comparison", "H1UPB")]
    s += [P("The raw G1 comparison uses its historical compatible encoder/evaluator because the checkpoint records encoder source 6e078808…, unlike current A0/A1. Raw G1 has median ratio 1.0676, median 91 frames, evaluator cap 18.11% and STIT energy-empty 4.72%; A0/A1 raw have 2.36% caps. The EMA comparison reduces this gap: G1 2.36% cap, A0 0.79%, A1 0%. This is context, not a clean superiority estimand, because encoder/evaluator revision, training lineage, frontend, inference conditioning and EMA schedule are not all matched.")]
    s += [PageBreak(), P("7. Frontend IPA track", "H1UPB")]
    s += [P("The candidate G1.1 derivation changes only the sw/xh/yo routes to owner-authored MIT tables while retaining historical routes for cs/en/hi/it. The latest deterministic v46a CPU audit covers all 11,412 rows: 3,464 candidate-rule clean, 9 cleanup-only, 612 unsafe and 2 Yoruba word-alignment failures; 7,325 rows have no MIT table and therefore remain historical routes.")]
    s += [table([
        ["Failure / status", "Count", "Interpretation"],
        ["Candidate-rule clean", "3,464", "Not yet a training gate: table lineage and licence audit still required."],
        ["Cleanup-only non-identity", "9", "Must remain explicit in the derivation receipt."],
        ["Unsafe transform", "612", "Fail-closed; no silent repair, fallback or exclusion."],
        ["Yoruba word alignment", "2", "Fail-closed; no invented alignment."],
        ["No MIT table", "7,325", "Historical cs/en/hi/it routes retained by design."],
    ], [55*mm, 25*mm, 62*mm])]
    s += [P("Unsafe rows are sw 32, xh 119 and yo 461. Dominant causes include hyphen removal, unmapped passthrough, combining-mark drops, word-count changes, unexpected edge mutations and schema-unknown characters. The sidecar hash is b9d252b1…50bd2a8f. G1.1 remains HELD; differences must not be interpreted as acoustic evidence until adjudication, immutable table provenance/licence records and a reviewed zero-unsafe matched pool exist.")]
    s += [P("The historical IPA frontend is part of G1-original’s identity. Relabelling it would confound frontend effects with prosody effects and violate the immutable genealogy.")]
    s += [P("8. Evidence level and claims", "H1UPB")]
    s += [table([
        ["Level", "Current UPB status"],
        ["Exploration", "PASS: typed boundary input is functionally active in the preregistered raw counterfactual; A0/A1 full training and EMA readouts are auditable."],
        ["Confirmation", "NOT REACHED: no calibrated pause/boundary metric, ASR/phonetic fidelity, paired intervals, held-out panel or blinded listening."],
        ["Publication", "NOT REACHED: no A1 or G1.1 capability claim; G1-original remains the immutable public anchor."],
    ], [35*mm, 107*mm])]
    s += [PageBreak(), P("9. Listening and reproducibility artifacts", "H1UPB")]
    s += [P("The offline listening pack is worker-local because generated audio remains on the DGX under the UPB storage policy. It contains 17 deterministic examples, 119 audio players, named G1-original/A0/A1 EMA variants, real references and shared prompts, a blind A/B A0-versus-A1 section with reveal, IPA and available row metrics, and an explicit held G1.1 section. The pack is not a public release and contains no punctuation-split demo.")]
    s += [P("Pack path: dgx:~/upb-runtime/exp/prosody/UPB_PROSODY_MILESTONE_PACK_20261214_v2.zip\nSHA-256: 435e5d6e458aa7b147ce8fd8c07b6e36e4dfe6e745ffe1dcf50f44d6ca388f15\nVerification: unzip -t PASS; all HTML audio references exist; 17 samples, 119 players; manifest contains no absolute worker paths. Orthographic text is shown as unavailable where the verified evaluation manifest does not contain it; no text was invented.")]
    s += [P("The permanent Dataset Reproducibility Contract requires source URLs/revisions, licences, exact IDs, transcripts and IPA, G2P/frontend versions and route, manifests/order/splits/seeds/hashes, exclusions, prosodic sidecars, deterministic builders, and the exact foundation/trainer/checkpoint linkage. G1-original, G1-recovered and G1-enhanced remain distinct. The G1 Reproducibility Pack is associated with the immutable G1 release and must not be used to relabel it.")]
    s += [P("10. Decision and next priorities", "H1UPB")]
    s += [P("Do not promote A1 over G1-original. Keep A0/A1 immutable as exploratory research checkpoints. Do not start a new training from this readout. The next scientifically justified work is: (1) calibrate and independently review the evaluator/STIT glue, diagnose the high long-trail rate, and listen blindly to saved EMA outputs; (2) run the preregistered EMA counterfactual controls for shifted position, type swap and unknown boundaries; (3) close the G1.1 frontend failure taxonomy and licence/provenance gate.")]
    s += [P("Review record: reviews/20261214_prosody/NEON_MILESTONE_REVIEW.md. Primary readout: reviews/20261214_prosody/MILESTONE_READOUT_20261214.md. Causal CPU diagnostic: reviews/20261214_prosody/CAUSAL_CPU_DIAGNOSTIC_20261214.md. These reports intentionally preserve what was not verified.")]
    return s


def short_story():
    s = []
    s += [rich("<b>In one sentence.</b> UPB has reached an auditable exploratory milestone: a typed boundary channel changes A1 generation under a controlled counterfactual, but there is not yet evidence that it produces natural, localized or intelligible prosody. G1-original remains the anchor.", "CalloutUPB")]
    s += [P("This short report is a scientific orientation document, not marketing material and not a model card.")]
    s += [P("1. Why UPB exists", "H1UPB")]
    s += [P("Multilingual TTS systems often accumulate language-specific models, phonemizers and inference workarounds. UPB asks a harder question: can a small shared backbone acquire phonetic structure from real speech, retain it, combine known pieces into unseen combinations, and reuse the result across languages and speakers? The goal is capability acquisition and composition, not merely a larger language list.")]
    s += [P("Mixed21/Mixed23 and historical Mixed systems are important ancestors and controls, but they are not the current scientific objective. UPB is the UPB-native line: a shared backbone, explicit phonetic representations, controlled data budgets, matched comparisons and an auditable lineage.")]
    s += [PageBreak()]
    s += [P("2. Backbone and representations", "H1UPB")]
    s += [P("The present foundation is Pocket TTS, used as an experimental starting point. UPB adds a shared phonetic encoder and a multilingual training recipe around the flow-matching backbone. IPA, stress, tone and boundary sidecars are data contracts; they are not interchangeable labels. A future model must report the frontend actually used by every row and must not silently fall back to another implementation.")]
    s += [P("The research is split into supervised evolution (Track S) and compositional mechanisms (Track C). A supervised improvement can be useful even when a zero-shot composition probe is inconclusive, but every promoted generation is re-tested on the compositional track.")]
    s += [PageBreak(), P("3. G1 and the current prosody question", "H1UPB")]
    s += [P("G1-original is the first UPB public research preview and is immutable. It was trained on the historical G1 pool and preserves its original frontend genealogy. A recovered Reproducibility Pack makes the pool recoverable without rewriting the model. A future G1.1 is a new derivation and must not be described as a repair of G1.")]
    s += [P("Listening to G1 suggested fast delivery, insufficient internal pauses and weak emphasis. The current hypothesis is that a better training recipe—typed prosodic boundaries, preserved punctuation/provenance, EOS discipline and duration-aware analysis—might help without an architectural rewrite. The key scientific separation is between linguistic punctuation, phonetic boundaries, acoustic pauses, duration and local rate.")]
    s += [P("A0 is a matched no-boundary control. A1 receives typed boundary information. Both trained for 8,000 steps on the same 11,412-row population. Their 127-row matched evaluation is an exploration, not a release test.")]
    s += [P("4. What the milestone shows", "H1UPB")]
    s += [table([
        ["Question", "Current answer"],
        ["Does A1 receive and use the typed channel?", "Exploratory yes: on raw weights, 78 event-bearing counterfactual rows changed; 48 no-event controls were bit-identical."],
        ["Does A1 learn natural pause semantics?", "Unknown. Removing events made event-bearing outputs longer on average; STIT is an energy heuristic."],
        ["Does A1 beat A0 on prosody?", "Not confirmed. EMA internal-pause flags use non-common denominators and differ only inside an uncalibrated proxy."],
        ["Does A1 replace G1-original?", "No. G1 remains the immutable anchor."],
        ["Is G1.1 ready?", "No. 612 unsafe and 2 alignment failures keep the partial-MIT frontend held."],
    ], [55*mm, 87*mm])]
    s += [P("The cleanest confirmed statement is deliberately narrow: the typed boundary tensor is causally active in the tested raw-weight execution. That statement is different from “the model understands pauses.”")]
    s += [PageBreak(), P("5. Prosody and frontend lessons", "H1UPB")]
    s += [P("Prosody cannot be validated by matching total duration or by inserting silence after punctuation. The saved A0/A1 outputs need calibrated VAD or forced alignment, intelligibility and phonetic checks, and blinded listening. The very high long-trail rate is itself a warning: it may be an EOS defect, a threshold problem, or a mismatch between energy heuristics and speech boundaries.")]
    s += [P("The causal probe also warns against an overly simple interpretation. Boundary events, boundary-known masks, EOS stopping and flow trajectories may interact. A null-event state with known boundaries can be off-manifold. The next cheap discriminator is an EMA generation-only suite that shifts boundary positions, swaps types and tests unknown boundaries, with CPU diagnostics first.")]
    s += [P("The frontend track is independent. The MIT tables for sw/xh/yo are being audited while cs/en/hi/it retain their historical routes. Unsafe Unicode normalization, combining marks, hyphens and word alignment must be resolved by versioned, licensed, deterministic rules. No rows are silently repaired or dropped to make a training gate pass.")]
    s += [P("6. What counts as progress", "H1UPB")]
    s += [table([
        ["Evidence level", "Meaning for UPB"],
        ["Exploration", "A controlled mechanism changes outputs or reveals a failure mode. Useful for hypotheses; not a capability claim."],
        ["Confirmation", "Matched controls, calibrated instruments, common-sample accounting, independent review and reproducible evidence support a model claim."],
        ["Publication", "The confirmed claim survives release, licence, provenance, listening and clean-reconstruction gates with exact artifacts approved by the owner."],
    ], [35*mm, 107*mm])]
    s += [PageBreak()]
    s += [P("7. Next steps", "H1UPB")]
    s += [P("First, ground the existing G1/A0/A1 EMA audio and review the evaluator. Second, run the minimal EMA causal controls without training. Third, close the MIT frontend adjudication and provenance gate. Only then should UPB choose between a corrected recipe continuation and a new anchor. The next training decision must be based on phonetic preservation, stopping, prosody, generalization and listening together—not on a single duration statistic.")]
    s += [P("Canonical references: docs/objectives.md; docs/SUPERVISED_TRACK.md; docs/NEXT_CYCLE.md; docs/PROSODY_AND_DURATION.md; reviews/20261214_prosody/MILESTONE_READOUT_20261214.md; reviews/20261214_prosody/NEON_MILESTONE_REVIEW.md.", "SmallUPB")]
    return s


def main():
    build(OUT / "upb_technical_report_20261214.pdf", "UPB technical research report", "A0/A1 prosody milestone, G1 genealogy, frontend gate and reproducibility — 14 December 2026", technical_story())
    build(OUT / "upb_vision_progress_20261214.pdf", "UPB vision and progress", "A compact scientific orientation for ML engineers — 14 December 2026", short_story())
    print(OUT / "upb_technical_report_20261214.pdf")
    print(OUT / "upb_vision_progress_20261214.pdf")


if __name__ == "__main__":
    main()

