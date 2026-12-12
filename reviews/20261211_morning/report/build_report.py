#!/usr/bin/env python3
"""UPB research report, 9-12 December 2026: editable source (the 9-11 December edition, HTML and PDF, is kept beside it). Numbers typed here are copied from the files named in
section 12; the held-out panel table and chart are read from xz2_contrasts.json (output of acq/xz/xz2_contrasts.py).
usage: build_report.py [XZ2_CONTRASTS.json] -> UPB_REPORT_20261209_12.html (print to PDF with a browser)"""
import html
import json
import sys
from pathlib import Path

import charts

HERE = Path(__file__).resolve().parent
X = json.load(open(sys.argv[1] if len(sys.argv) > 1 else HERE / "xz2_contrasts.json", encoding="utf-8"))
ALL = X["subsets"]["all"]
ENC = [e for e in ("HYBRID", "FLAT", "SHUF", "ATOM") if f"{e}:heldout" in ALL["absolute"]]
EXTRA = sorted({k.split(":")[0] for k in ALL["absolute"]} - set(ENC))
NAME = {"HYBRID": "hybrid", "FLAT": "flat", "SHUF": "shuffled", "ATOM": "atomic"}
for _e in EXTRA:
    NAME[_e] = (_e.replace("HYBRID", "hybrid").replace("FLAT", "flat").replace("SHUF", "shuffled").replace("ATOMana", "atomic, analogical row").replace("s2", ", seed 2").replace("s3", ", seed 3"))
f2 = lambda v: "n/a" if v is None else f"{v:.2f}"            # noqa: E731
ci = lambda c: "" if not c else f" [{c[0]:.2f}, {c[1]:.2f}]"   # noqa: E731
sg = lambda v: "n/a" if v is None else f"{v:+.2f}"           # noqa: E731


def table(head, rows, cls=""):
    return (f'<table class="{cls}"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def xz_abs(sub):
    rows = []
    for e in ENC:
        for role, lab in (("parent", "parent (no Kabyle)"), ("seen", "seen arm (all segments)"), ("heldout", "held-out arm (no zˤ)")):
            a = sub["absolute"][f"{e}:{role}"]
            r, fa, d = a["recall"], a["false_alarm"], a["discrimination"]
            rows.append([NAME[e], lab, f"{f2(r['rate'])}{ci(r['ci95'])}", f"{r['scored']}/{r['inventory']}", f"{f2(fa['rate'])}{ci(fa['ci95'])}", f"{fa['scored']}/{fa['inventory']}",
                         f"{sg(d['recall_minus_fa'])}{ci(d['ci95'])}", f"{f2(d['auc'])}{ci(d['auc_ci95'])}"])
    return table(["encoder", "system", "recall on zˤ [95% CI]", "scored / inventory", "false alarm on z [95% CI]", "scored / inventory", "recall − FA", "AUC of the probe score"], rows)


def xz_rel(sub):
    rows = []
    for e in ENC:
        p, rec = sub["parent"][e], sub["recovered"][e]
        rows.append([NAME[e], f"{sg(p['seen_minus_parent']['recall']['diff'])}{ci(p['seen_minus_parent']['recall']['ci95'])}",
                     f"{sg(p['heldout_minus_parent']['recall']['diff'])}{ci(p['heldout_minus_parent']['recall']['ci95'])}",
                     f"{sg(p['heldout_minus_seen']['recall']['diff'])}{ci(p['heldout_minus_seen']['recall']['ci95'])}",
                     f"{sg(rec['fraction'])}{ci(rec['ci95'])}"])
    return table(["encoder", "seen − parent (recall)", "held-out − parent (recall)", "held-out − seen (recall)", "fraction of the supervised gain recovered without zˤ"], rows)


def xz_direct(sub):
    rows = []
    for k, v in sub["direct"].items():
        a, b = k.split(" - ")
        if a not in ENC or b not in ENC:
            continue
        rows.append([f"{NAME[a]} − {NAME[b]}", f"{sg(v['heldout_recall']['diff'])}{ci(v['heldout_recall']['ci95'])}", str(v["heldout_recall"]["common_tokens"]),
                     f"{sg(v['heldout_false_alarm']['diff'])}{ci(v['heldout_false_alarm']['ci95'])}", f"{sg(v['heldout_discrimination']['diff'])}{ci(v['heldout_discrimination']['ci95'])}",
                     f"{sg(v['parent_relative_gain_difference']['diff'])}{ci(v['parent_relative_gain_difference']['ci95'])}", f"{sg(v['seen_recall']['diff'])}{ci(v['seen_recall']['ci95'])}"])
    return table(["held-out arms, A − B", "recall on zˤ", "common tokens", "false alarm on z", "recall − FA", "gain over own parent", "seen arms, recall"], rows)


def xz_strata():
    rows = []
    for name, lab in (("all", "all rows"), ("outside_standard_200", "rows outside the standard readout"), ("outside_standard_200_and_new_speaker", "…and speaker not in the standard readout"),
                      ("no_other_emphatic_in_sentence", "sentences with no other emphatic"), ("prompt_without_any_emphatic", "prompt text with no emphatic")):
        s = X["subsets"][name]
        if not s.get("absolute"):
            continue
        inv = s["inventory"]
        rows.append([lab, f"{inv['marked_tokens']} / {inv['plain_tokens']}", str(inv["speakers"])]
                    + [f"{f2(s['absolute'][f'{e}:heldout']['recall']['rate'])}{ci(s['absolute'][f'{e}:heldout']['recall']['ci95'])}" for e in ENC])
    return table(["subset", "zˤ / z tokens", "speakers"] + [f"{NAME[e]} held-out recall" for e in ENC], rows)


chart_xz = charts.grouped_bars(
    [(NAME[e], {r: (ALL["absolute"][f"{e}:{k}"]["recall"]["rate"],) + tuple(ALL["absolute"][f"{e}:{k}"]["recall"]["ci95"] or (None, None))
                for r, k in (("parent", "parent"), ("seen arm", "seen"), ("held-out arm (no zˤ in training)", "heldout"))}) for e in ENC],
    [("parent", charts.C["parent"]), ("seen arm", charts.C["seen"]), ("held-out arm (no zˤ in training)", charts.C["heldout"])],
    "Figure 2. Recall on zˤ, replacement held-out panel (150 tokens, 122 speakers; 95% CI over speakers)", ylabel="recall on zˤ")
chart_fa = charts.grouped_bars(
    [(NAME[e], {r: (ALL["absolute"][f"{e}:{k}"]["false_alarm"]["rate"],) + tuple(ALL["absolute"][f"{e}:{k}"]["false_alarm"]["ci95"] or (None, None))
                for r, k in (("parent", "parent"), ("seen arm", "seen"), ("held-out arm", "heldout"))}) for e in ENC],
    [("parent", charts.C["parent"]), ("seen arm", charts.C["seen"]), ("held-out arm", charts.C["heldout"])],
    "Figure 3. False alarm on the plain twin z (24 tokens, 22 speakers: wide intervals)", ylabel="false alarm on z", h=250)
B, O = charts.C["seen"], charts.C["heldout"]
chart_acq = charts.forest([
    ("flat, seed 2: q", .529, .405, .647, B), ("flat, seed 2: zˤ", .421, .200, .667, O), ("flat, seed 3: q", .569, .426, .707, B), ("flat, seed 3: zˤ", .579, .350, .833, O),
    ("flat + functional anchor: q", .556, .420, .688, B), ("flat + functional anchor: zˤ", .474, .250, .692, O), ("flat + history noise: q", .444, .311, .573, B), ("flat + history noise: zˤ", .474, .185, .765, O),
    ("flat, 2,000 steps: q", .556, .432, .681, B), ("flat, 2,000 steps: zˤ", .474, .269, .700, O), ("flat, voice dropout 0.5: q", .507, .373, .635, B), ("flat, voice dropout 0.5: zˤ", .368, .095, .650, O),
    ("flat, trimmed parent: q", .417, .289, .548, B), ("flat, trimmed parent: zˤ", .526, .312, .750, O), ("hybrid: q", .606, .494, .720, B), ("hybrid: zˤ", .737, .536, .929, O),
    ("shuffled (vs its parent): q", .394, .239, .538, B), ("shuffled (vs its parent): zˤ", .526, .278, .760, O)],
    "Figure 1. Acquisition: donor arm minus matched replay-only control, recall (paired, 95% CI)")
chart_caps = charts.hbars([(a, v, charts.C["fa"] if v > 27 else charts.C["parent"]) for a, v in (
    ("flat parent (historical readout)", 7), ("flat control, seed 1", 2), ("flat arm, seed 1", 5), ("flat control, seed 2", 29), ("flat arm, seed 2", 36), ("flat control, seed 3", 55), ("flat arm, seed 3", 100),
    ("flat control + anchor", 22), ("flat arm + anchor", 109), ("consistency control", 25), ("consistency arm", 114), ("flat control + history noise", 93), ("flat arm + history noise", 72),
    ("flat held-out (no zˤ), seed 1", 68), ("flat held-out (no zˤ), seed 3", 7), ("hybrid control", 1), ("hybrid arm", 0), ("hybrid held-out (no zˤ)", 74), ("shuffled arm", 1), ("shuffled held-out (no zˤ)", 88))],
    "Figure 4. Generations that reach the frame cap, of 551 per readout (raw weights)", 130)
chart_voice = charts.grouped_bars([(a, {"Kabyle voice": (k, None, None), "host-language voice": (h_, None, None)}) for a, k, h_ in (
    ("seed 1", .68, .47), ("seed 2", .66, .26), ("seed 3", .79, .39), ("2,000 st.", .66, .37), ("anchor", .66, .45), ("consist.", .55, .32), ("donor v.drop .8", .61, .37), ("v.drop .5", .63, .39), ("no speaker", .53, .34))],
    [("Kabyle voice", charts.C["seen"]), ("host-language voice", charts.C["heldout"])], "Figure 5. Recall on q in Kabyle text: Kabyle voice against host-language voices (38 tokens; flat arms)", h=250)

_J = [("real", 139, 121), ("parent", 38, 31), ("H1", 109, 78), ("H2", 117, 90), ("R1", 50, 45), ("R2", 91, 15),
      ("J-hyb 1", 104, 80), ("J-hyb 2", 108, 25), ("J-hyb 3", 121, 65), ("J-flat 1", 9, 7), ("J-flat 2", 34, 26), ("J-flat 3", 18, 17)]
chart_joint = charts.grouped_bars([(n, {"judged marked": (m / 150, None, None), "marked AND decoded as z": (b / 150, None, None)}) for n, m, b in _J],
    [("judged marked", charts.C["seen"]), ("marked AND decoded as z", charts.C["heldout"])],
    "Figure 6. Held-out zˤ (150 tokens): marked, and marked with the base decoded as z", h=270)

CSS = """@page{size:A4;margin:16mm 14mm}body{font-family:Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.38;color:#111;max-width:185mm;margin:auto}
h1{font-size:19pt;margin-bottom:2px}h2{font-size:13.5pt;margin-top:20px;border-bottom:1px solid #999;padding-bottom:2px;page-break-after:avoid}h3{font-size:11pt;margin-bottom:3px;page-break-after:avoid}
table{border-collapse:collapse;font-size:8.6pt;margin:6px 0 10px;width:100%}td,th{border:1px solid #aaa;padding:3px 5px;vertical-align:top;text-align:left}th{background:#eee}
.box{border:1px solid #888;background:#f6f6f6;padding:7px 10px;margin:8px 0}.m{color:#1b7f3b;font-weight:bold}.h{color:#b26a00;font-weight:bold}.p{color:#2456a6;font-weight:bold}
svg{max-width:100%;height:auto;margin:6px 0;page-break-inside:avoid}code{font-size:8.6pt}.small{font-size:8.8pt;color:#333}tr{page-break-inside:avoid}"""

inv = ALL["inventory"]
hy, fl = ALL["absolute"]["HYBRID:heldout"], ALL["absolute"]["FLAT:heldout"]
atom_done = "ATOM" in ENC
doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>UPB research report, 9–12 December 2026</title><style>{CSS}</style></head><body>
<h1>Universal Phonetic Backbone: research report, 9–12 December 2026</h1>
<div class="small">Private and local. Campaign R10 (corrected acquisition trainer, revisions 3–5) on two DGX workers. Status labels used throughout:
<span class="m">MEASURED</span> a number read from a completed, provenance-checked readout; <span class="h">HYPOTHESIS</span> an interpretation that the measurements support but do not establish;
<span class="p">PROPOSED</span> future work. A confidence interval that contains zero is not evidence of equivalence.</div>

<div class="box"><b>Summary.</b>
(1) <span class="m">MEASURED, replicated</span>: 1,000 steps of acquisition training make a flat-encoder backbone realise Kabyle segments it did not have (uvular q, emphatic zˤ), with recall up and twin false alarms down, on three seeds and on the hybrid and shuffled encoders.
(2) <span class="m">MEASURED, one seed</span>: with zˤ removed from training, the hybrid encoder's arm still realises it on {inv['marked_tokens']} held-out tokens ({inv['speakers']} speakers): recall {f2(hy['recall']['rate'])}{ci(hy['recall']['ci95'])} with false alarm {f2(hy['false_alarm']['rate'])};
the flat arm {f2(fl['recall']['rate'])} and the capacity-matched shuffled control {f2(ALL['absolute']['SHUF:heldout']['recall']['rate'])} stay at or below their parents. {("The atomic control, for which zˤ is an unknown segment, gives " + f2(ALL['absolute']['ATOM:heldout']['recall']['rate']) + ": the hybrid arm is above it by about 0.31, not by 0.5.") if atom_done else ""} <span class="h">HYPOTHESIS</span>: compositional use of phonetic features. Not yet an independent replication.
(3) <span class="m">MEASURED</span>: reuse of the acquired q under host-language voices is partial (recall falls from 0.61–0.79 to 0.26–0.47).
(4) <span class="m">MEASURED</span>: phone error on the parent languages changes by −0.02 to +0.03 with intervals that mostly contain zero; equivalence is not demonstrated.
(5) <span class="m">MEASURED</span>: a stopping regression (up to 21% of generations at the frame cap) that is present in replay-only controls, varies with seed and weights, and is mostly a non-speech tail after complete content.
(6) Two evaluation harness defects of the night were found by the gates, corrected and independently reviewed; no checkpoint was modified.</div>

<div class="box"><b>Update, evening of 11 December (day queue read; supersedes points 2 and 3 of the summary and the wording of section 5 where they differ).</b>
Source: <code>reviews/20261211_evening/READOUT.md</code>. Rates are "judged marked at the expected position" by the pair probe: modifier detection, not consonant identity.
<br>(a) <span class="m">MEASURED, three acquisition seeds of one parent</span>: with zˤ absent from acquisition the hybrid arm marks it at 0.73 / 0.71 / 0.81 (twin false alarm 0.04 / 0.00 / 0.08; 150 marked and 24 plain tokens, all scored); flat 0.20 / 0.09 / 0.18.
Paired hybrid − flat on recall − false alarm: +0.53 [0.39, 0.67], +0.62 [0.54, 0.70], +0.59 [0.47, 0.69]. The seeds share the parent: this is acquisition noise, not parent-to-parent variance.
<br>(b) <b>The shuffled arm is not a no-structure control for the emphatics</b> (its map left every emphatic with its true feature vector; ledger NDR-01). Its held-out rate is 0.22 / 0.45 / 0.50 over the three seeds: no single-factor reading of hybrid − shuffled is licensed, and "capacity-matched shuffled control" in the text below must be read with this.
<br>(c) <span class="m">MEASURED, one seed</span>: second held-out segment sˤ (57 marked, 45 plain tokens): hybrid 0.51 [0.37, 0.65] with false alarm 0.04 against a parent at 0.14; flat 0.46 and shuffled 0.47 reach about the same rate
(hybrid − flat on recall − false alarm +0.10 [−0.06, 0.27]: neither a difference nor an equivalence). <b>The hybrid advantage is measured for zˤ only.</b>
<span class="h">HYPOTHESIS</span> (untested): flat interpolates sˤ from the trained zˤ (131 tokens; same place and manner); the joint and uvular holdouts separate this from "a modifier applied to an unseen base".
<br>(d) Atomic arms: the &lt;unk&gt; row gives 0.42 and the analogical row 0.27 on held-out zˤ; the &lt;unk&gt; rate is above the atomic SEEN arm (0.40), so it is not read as a floor before the drift of that row is measured.
<br>(e) Cross-voice panels of the two hybrid arms: same pattern as the flat arms (q under the Kabyle voice 0.63, under host voices 0.42; 38 tokens): <b>INCONCLUSIVE</b>, the probe is not validated under a voice change.
<br>(f) Stop threshold −3 on the hybrid held-out arm: frame caps of the preservation set 51 → 16 of 188, Kabyle 8 → 2 of 200, no item cut, phone error unchanged; emphatic cells (9–19 tokens) too small to exclude a recall cost. A decoding setting, not a repaired head.
<br>(g) Budget at 20:12 UTC: 44.8 of 60 GPU-hours used. Code written on 11 December for the causal interventions was first executed on a worker that evening; its validation record is <code>reviews/20261211_evening/VALIDATION.md</code>.
<br>"Realise" in the text below means "the probe judges the token marked"; which consonant is produced is not measured.</div>

<div class="box"><b>Update, 12 December (night of 11 December and day of 12 December; details in section 14; where it differs it supersedes the text above and sections 5, 9, 11).</b>
Sources: <code>reviews/20261211_evening/NIGHT_READOUT.md</code> sections 8–24, <code>FINDINGS.md</code>.
<br>(a) <span class="m">MEASURED</span>: the pharyngeal feature of the input is necessary and sufficient for the MARK of held-out zˤ (0.73 untouched, 0.07 with the feature removed; injected on plain z 0.49 against 0.04), local to the token.
<br>(b) <span class="m">MEASURED</span>: with zˤ and sˤ both held out the hybrid marks zˤ at 0.69 / 0.72 / 0.81 over three acquisition seeds against flat 0.06 / 0.23 / 0.12 (rule fixed beforehand: REPLICATED for marking); a second hybrid parent gives 0.78.
<br>(c) <b>Read jointly with the base consonant (exploratory decode), that replication does not hold</b>: tokens marked AND decoded as z are 80 / 25 / 65 of 150 for the hybrid against 7 / 26 / 17 for flat (real recordings 121). Marking is not a realised phoneme.
<br>(d) <span class="m">MEASURED, negative</span>: a held-out q (core lane: place) is not composed — 0.05 against 0.78 when seen; it is realised as k (376 of 434). The seen arm's q is marked by the probe but decoded as q in 27 of 434 tokens: its q is UNVERIFIED.
<br>(e) Relational parents: verdict INCONCLUSIVE by the rule written beforehand; the larger marking gain (+0.37) loses the base (15 of 150 marked and z).
<br>(f) No completion rule passed its controls; no stop-head refit was released. No checkpoint holds two acquired capabilities; nothing is a release candidate.
<br>(g) Research anchor (owner's designation of 12 December, not a release): W2-HYBRID; alternative W2-HYBRID-P2; control W2-FLAT. Budget: 68.9 of 80 GPU-hours by the guard (measured use plus its margin).</div>

<h2>1. Objective</h2>
<p>One compact shared backbone that can acquire, retain, compose and reuse phonetic capabilities across languages and speakers, with no module added at inference time and no per-language model.
The campaign of 9–11 December tests four separable properties on one case (Kabyle added to a 7-language parent): <b>acquisition</b> of new segments, <b>preservation</b> of the parent languages,
<b>reuse</b> of an acquired segment under other voices and in other languages' text, and <b>composition</b> (a segment never seen in training, realised from its features). Each has its own gate; a gain on one is never read as a gain on another.</p>

<h2>2. Architecture as implemented</h2>
{charts.architecture()}
<p class="small">Source: <code>upbn/encoder.py</code> (pinned revisions 3 and 5), evaluator contracts. The four encoder arms share segmentation, word-boundary and stress bits, the language channel, the context blocks and the output projection;
they differ only in how one segment becomes a 256-dimensional vector.</p>
{table(["arm", "segment → vector", "what a never-seen segment gets", "parameters"], [
    ["atomic", "one embedding row per segment (229 rows in the parent; vocabulary extended by the donor's segments in revision 5)", "the &lt;unk&gt; row (after a stress-free fallback): no information about the segment", "862,593"],
    ["flat", "87-dimensional feature vector through a two-layer MLP", "its feature vector, through an MLP trained on other feature combinations", "891,265"],
    ["hybrid", "129-dimensional schema: strictly additive featural core + explicit gated modifier lane + low-rank interaction residual (rank 32, dropped per segment with p 0.3 in training)", "the sum of its core and modifier contributions, each trained on other segments; the interaction term is untrained for it", "856,291"],
    ["shuffled", "hybrid with a deranged segment → feature mapping for the known segments (same capacity and density)", "a feature vector whose parts carry no phonetics: control for capacity", "856,291"]])}
<p>Backbone: FlowLM, 24 layers, 311,918,850 trainable parameters, a flow head for the next audio-latent frame (12.5 frames/s) and a linear end-of-speech head (1,025 parameters, threshold −1).
Serving implication (<span class="m">MEASURED</span> only as parameter counts): the encoder is 0.28% of the backbone; a new language adds one row of the rank-16 language channel. Real-time factors were not measured in this campaign.</p>

<h2>3. Method</h2>
<p><b>Parents.</b> Four parents (one per arm) trained for 8,000 steps from the same English base model on 11,412 rows (22.3 h) of 7 languages: cs, en, hi, it, sw, xh, yo. Their training text holds no pharyngealised segment and no ʕ or ħ (audit, section 6).
<b>Acquisition.</b> 1,000 steps (batch 8: 4 donor rows + 4 replay rows; learning rate 1e-5 backbone, 2e-4 encoder; EMA 0.999), donor = Kabyle (up to 3,000 rows), with a contrastive "twin" margin on donor rows
(the same audio conditioned on the true text and on a text with one phone swapped, e.g. q→k; every random draw shared). Each donor arm has a matched <b>replay-only control</b> (same steps, seed, replay rows; no donor).
<b>Held-out arms.</b> Every donor row whose IPA holds zˤ is removed (899 of 9,793 rows) and zˤ leaves the margin; sˤ, tˤ, ðˤ, rˤ and plain z stay.
<b>Readouts.</b> One pinned evaluator (checkpoint, source and prompt contract checked per run; voice prompt = another recording of the same speaker with another text; seed 11, guidance 2).
Kabyle contrasts are judged per token by acoustic probes calibrated on real speech (validated cells: q|k, zˤ|z, sˤ|s, ħ|h; tˤ|t and ðˤ|ð are rejected cells and are never used for conclusions):
<b>recall</b> = marked tokens judged marked, <b>twin false alarm</b> = plain twin tokens judged marked. Parent languages: phone error of a phone recogniser on languages where it is calibrated. Stopping: frame caps, reported separately.
Parents are read with EMA weights, arms with raw weights (EMA readouts of the arms exist and are reported where they differ).</p>

<h2>4. Acquisition (replicated)</h2>
{chart_acq}
<p><span class="m">MEASURED.</span> Standard Kabyle panel (200 sentences; q 72 tokens, zˤ 19, sˤ 9, ħ 53; alignment coverage of the arms 72/72, 19/19; 5 real files unmappable and 9 tokens flagged, identical in every readout and in no rate).
Donor arm minus its matched control: q +0.53 [0.41, 0.65] (seed 2), +0.57 [0.43, 0.71] (seed 3); zˤ +0.42 [0.20, 0.67], +0.58 [0.35, 0.83]; twin false alarm on z −0.19 [−0.30, −0.08], −0.22 [−0.37, −0.08].
Seed 1 in absolute terms: q 0.63 against 0.09. The hybrid arm: q +0.61 [0.49, 0.72], zˤ +0.74 [0.54, 0.93]. The <b>shuffled</b> arm also acquires (q +0.39, zˤ +0.53 against its parent):
acquisition of seen segments does not need phonetic structure in the encoder. Variants on the flat arm (against the base arm, same seed):</p>
{table(["stage", "variant", "q recall, variant − base arm", "zˤ recall", "frame caps of 551", "reading"], [
    ["C1", "functional anchor to the parent", "+0.04 [−0.08, +0.17]", "+0.11 [−0.10, +0.32]", "109 (base 5)", "no gain shown; stopping worse"],
    ["C2", "trainable scope: head only", "−0.14 [−0.28, 0.00]", "−0.32 [−0.53, −0.11]", "21", "worse"],
    ["C2", "scope: body only", "−0.18 [−0.33, −0.03]", "−0.11 [−0.25, 0.00]", "8", "worse on q"],
    ["C2", "scope: no speaker projection", "−0.06 [−0.17, +0.07]", "0.00 [−0.22, +0.24]", "7", "no difference shown"],
    ["C3", "margin: symmetric", "−0.33 [−0.47, −0.22]", "−0.26 [−0.50, −0.07]", "25", "genuine negative"],
    ["C3", "margin: local frames", "+0.14 [0.00, +0.28]", "−0.05 [−0.24, +0.12]", "8", "possible gain on q, not replicated"],
    ["C4", "history noise", "−0.04 [−0.18, +0.10]", "+0.11 [−0.10, +0.33]", "72", "no gain shown; stopping worse"],
    ["C5", "consistency after acquisition (vs its control)", "−0.04 [−0.16, +0.07]", "0.00 [−0.16, +0.15]", "114 (control 25)", "no gain; stopping worse"],
    ["C5B", "donor voice dropout 0.8", "0.00 [−0.12, +0.12]", "+0.05 [−0.12, +0.25]", "11", "no difference shown"],
    ["EXT", "voice dropout 0.5 / flow batch 1 / 2,000 steps", "−0.06 / +0.07 / +0.01", "+0.05 / +0.11 / +0.05", "7 / 18 / 8", "no difference shown (sˤ has 9 tokens: insufficient power)"]])}
<p class="small">"No difference shown" = interval contains zero with 19–72 tokens: insufficient power to exclude effects below about ±0.15, not evidence of no effect.</p>

<h2>5. Compositionality: a held-out segment</h2>
<p><b>Question.</b> Is zˤ, never present in the arm's training rows, realised from its features (z + pharyngealisation, both trained on other segments)?
<b>Panel.</b> All 146 evaluation sentences that hold zˤ; {inv['marked_tokens']} zˤ tokens and {inv['plain_tokens']} plain z tokens scored on the real recordings (real speech: recall 0.96, false alarm 0.00); {inv['speakers']} speakers, none in training.
Voice prompts: another recording of the same speaker whose text does not hold zˤ. All systems on one machine, one evaluator, one scorer, identical prompts and seed. Coverage: every system scored {inv['marked_tokens']}/{inv['marked_tokens']} and {inv['plain_tokens']}/{inv['plain_tokens']} tokens (no missing token; bounds are therefore the point values).</p>
{chart_xz}
{xz_abs(ALL)}
{chart_fa}
<h3>Parent-relative acquisition and fraction recovered</h3>
{xz_rel(ALL)}
<p class="small">The parents do not discriminate zˤ from z (recall about equal to false alarm, AUC about 0.5): their "recall" is a bias of the probe on out-of-domain speech, not partial knowledge. The recovered fraction therefore mixes a bias shift with acquisition and must be read together with recall − FA and the AUC (table above).</p>
<h3>Direct matched contrasts between held-out arms (token-paired, speaker bootstrap)</h3>
{xz_direct(ALL)}
{("<h3>Further seeds and controls on the same panel (added by the day's queue)</h3>" + table(["system", "seen-arm recall", "held-out recall", "held-out false alarm", "held-out recall − FA", "held-out − parent"],
    [[NAME[e], f"{f2(ALL['absolute'][e + ':seen']['recall']['rate'])}", f"{f2(ALL['absolute'][e + ':heldout']['recall']['rate'])}{ci(ALL['absolute'][e + ':heldout']['recall']['ci95'])}",
      f2(ALL['absolute'][e + ':heldout']['false_alarm']['rate']), f"{sg(ALL['absolute'][e + ':heldout']['discrimination']['recall_minus_fa'])}{ci(ALL['absolute'][e + ':heldout']['discrimination']['ci95'])}",
      f"{sg(ALL['parent'][e]['heldout_minus_parent']['recall']['diff'])}{ci(ALL['parent'][e]['heldout_minus_parent']['recall']['ci95'])}"] for e in EXTRA])) if EXTRA else ""}
<h3>Robustness strata</h3>
{xz_strata()}
<p><span class="m">MEASURED.</span> The hybrid held-out arm realises zˤ on about seven tokens in ten with a low false alarm, and separates zˤ from z as well as its seen arm (AUC {f2(hy['discrimination']['auc'])} against {f2(ALL['absolute']['HYBRID:seen']['discrimination']['auc'])}).
The flat and shuffled held-out arms stay at their parents' level in recall; their probe scores shift a little towards the emphatic (AUC {f2(fl['discrimination']['auc'])} and {f2(ALL['absolute']['SHUF:heldout']['discrimination']['auc'])}) without crossing the decision threshold.
The result is the same outside the standard readout's rows, for speakers absent from it, in sentences with no other emphatic, and with prompts that hold no emphatic.
{("<b>Atomic control.</b> The atomic SEEN arm, which has a trained row for zˤ, reaches only " + f2(ALL['absolute']['ATOM:seen']['recall']['rate']) + " recall after the same 1,000 steps, and the atomic held-out arm, where zˤ is the unknown row, "
   + f2(ALL['absolute']['ATOM:heldout']['recall']['rate']) + ci(ALL['absolute']['ATOM:heldout']['recall']['ci95']) + " with false alarm " + f2(ALL['absolute']['ATOM:heldout']['false_alarm']['rate'])
   + ": the two do not differ (" + sg(ALL['parent']['ATOM']['heldout_minus_seen']['recall']['diff']) + ci(ALL['parent']['ATOM']['heldout_minus_seen']['recall']['ci95']) + "). So the floor of this panel for a model that cannot know which segment is asked is about 0.42, "
   "higher than the flat and shuffled held-out arms (which realise a plain z), and the hybrid held-out arm exceeds it by " + sg(-ALL['direct']['ATOM - HYBRID']['heldout_recall']['diff']) + " [" + f"{-ALL['direct']['ATOM - HYBRID']['heldout_recall']['ci95'][1]:.2f}, {-ALL['direct']['ATOM - HYBRID']['heldout_recall']['ci95'][0]:.2f}" + "]. "
   "Vocabulary in use verified row by row (unknown-row count of the held-out arm minus the seen arm equals the zˤ tokens on 200 standard rows and 146 panel rows).") if atom_done else "<b>The atomic control is still running at the time of this build</b> (its evaluation was refused during the night, section 10); this section will be rebuilt with it."}</p>
<p><b>Why the atomic control is weak, and what it does show.</b> In the atomic held-out arm zˤ has no row: it maps to &lt;unk&gt;, a representation with no information about the segment. It gives the floor of the panel for a model that cannot know which segment is asked, not a fair test of "an atomic encoder cannot compose".
The hybrid encoder keeps compositional information about the unseen segment (core features of z plus the modifier lane's pharyngealisation). A stronger control is prepared (section 11): the atomic row of zˤ initialised by analogy from the trained rows, row(z) + mean[row(Xˤ) − row(X)].</p>
<div class="box"><b>How this may be worded today.</b> "In one training run per arm, a hybrid feature encoder realised a pharyngealised segment that was absent from its acquisition data, on 150 held-out tokens from 122 unseen speakers, while a flat feature encoder and a capacity-matched shuffled-feature control did not."
<b>Not established:</b> independent replication (one seed; the standard panel's 19 tokens are a subset of this panel, not a replication); that the realised consonant keeps the voicing and place of z (the probe measures pharyngealisation of the pair zˤ|z, not consonant identity);
the absence of acoustic exposure (kept rows may contain emphatic allophones of z transcribed as plain; the base model's own training data is not on these machines); the role of each mechanism (modifier lane, interaction term); other segments; parents on raw weights.
The hybrid <i>seen</i> arm has a high false alarm on plain z (0.33 on 24 tokens) in this panel: an over-marking that the held-out arm does not show and that needs a larger plain-z sample.</div>

<h2>6. Exposure audit</h2>
{table(["level", "what was checked", "result"], [
    ["UPB parent training (verified)", "all 11,412 training rows and 464 dev rows of the four parents: zˤ and equivalent spellings (ˤ, ˁ, ˠ, tilde overlay, dot below, retracted root), any pharyngeal symbol", "0 occurrences of any of them; languages cs, en, hi, it, sw, xh, yo"],
    ["Acquisition data of the held-out arms (verified)", "kept donor rows (8,894 of 9,793): zˤ in the IPA, in the alternative G2P field, ẓ in the orthography", "0 rows; 899 rows removed; the margin's pair list has no zˤ"],
    ["Acoustic exposure (NOT verified)", "kept rows whose plain z is realised emphatic next to another emphatic (emphasis spreading), G2P errors", "not measured: to be probed on the training audio (CPU)"],
    ["Base model (NOT verified)", "training data of the English base model the parents start from", "not on these machines: historical exposure cannot be excluded from here"],
    ["Evaluation", "speakers of the panel against training speakers; prompt independence", "speakers disjoint by construction of the evaluation manifest; prompts = other recording, other text, no zˤ (146/146)"]])}

<h2>7. Cross-voice reuse (partial)</h2>
{chart_voice}
<p><span class="m">MEASURED</span> (reuse panel, flat arms; 38 q tokens, 46 sentences; paired intervals of the change in recall from Kabyle voice to host voice): seed 1 0.68 → 0.47 [−0.37, −0.06]; seed 2 0.66 → 0.26 [−0.56, −0.23]; seed 3 0.79 → 0.39 [−0.61, −0.19]; false alarms stay at 0.00–0.06.
No variant closes the gap: donor voice dropout 0.8 0.61 → 0.37, voice dropout 0.5 0.63 → 0.39, consistency 0.55 → 0.32, anchor 0.66 → 0.45.
In host-language text with one phone edited to q, the edit is realised more often than its control twin (seed 1: +0.28 [0.12, 0.44] under host voices, +0.47 [0.27, 0.63] under Kabyle voices).
zˤ under host voices: 11 tokens, intervals too wide to conclude. A smaller donor-host gap obtained by a lower donor recall is not counted as voice independence (consistency arm: both fall).</p>

<h2>8. Multilingual retention</h2>
<p><span class="m">MEASURED</span> (60 items of the calibrated parent languages, paired change of item-mean phone error, arm − control): seed 2 −0.004 [−0.021, +0.014]; seed 3 +0.027 [−0.001, +0.056]; hybrid −0.014 [−0.040, +0.011];
anchor pair +0.021 [+0.005, +0.036]; 2,000 steps −0.025 [−0.049, 0.000]; shuffled arm against its parent +0.032 [+0.011, +0.056] (worse).
<b>Reading:</b> no large loss is measured; equivalence is not demonstrated (60 items resolve about ±0.02–0.03). Swahili and Xhosa have 12 items each. Stopping failures are counted separately (next section) and are not visible in phone error.</p>

<h2>9. Stopping (EOS) regression: diagnosis</h2>
{chart_caps}
<p><span class="m">MEASURED.</span> (a) <b>Not caused by the donor</b>: replay-only controls regress too (seed 2: 29, seed 3: 55, history noise: 93 of 551). (b) <b>Unstable</b>: the same recipe gives 5, 36 and 100 caps on three seeds; raw and EMA weights of one run differ by up to 60 caps in either direction.
(c) <b>What capped recordings are</b> (recogniser-based estimate): on the parent languages 85–100% are complete content followed by a non-speech tail, 0–5 items per readout carry extra speech, the rest are incomplete; on Kabyle about two thirds are complete-then-tail and one third incomplete by the tail verdict.
(d) <b>Mechanism</b>: on capped items the EOS logit peaks at −2 to −4 (threshold −1): the head does not fire on the model's own free-running states. Yoruba is the most affected language in every arm, parents included.
(e) <b>Threshold intervention</b> (free running at −3, same checkpoint, items, seed, prompts; flat arm seed 3): caps 36 → 10 of 188 (parent languages), 36 → 21 of 200 (Kabyle), 26 → 8 of 168 (host voices);
no item of 188 loses two or more trailing reference phones; mean phone error −0.015. Exact stop-frame screen on Kabyle (below the served threshold the trajectory is identical up to the new stop): 0 truncations at −2, −3, −4 on three arms (95–120 items with a complete tail verdict each).
Kabyle contrast recall under the lower threshold was not re-scored: NOT VERIFIED.</p>
<p><span class="h">HYPOTHESIS</span>, consistent with the earlier D1 calibration (EOS playbook: a head refit on the model's own free-running states removed caps on the 21-language model without changing an acoustic weight):
any backbone training moves the states the 1,025-parameter head reads; the head needs refitting after each adaptation. A threshold shift removes about 70% of the caps without measured truncation but leaves the items whose logit never rises.
Also open: training targets keep their trailing silence (ledger RV-07, deferred); the arm trained from the trimmed-target parent shows no difference on seed 1, where the base arm had few caps (inconclusive).</p>

<h2>10. Implementation defects and their impact on conclusions</h2>
{table(["defect", "found by", "impact", "state"], [
    ["Revision-2 trainer: learned loss weight in the backbone group, unsynchronised dropout between true and twin text, voice always kept in the contrast pass, margin on the full objective (ledger RV-01…05)", "external training review, verified",
     "historical revision-2 arms are not valid evidence about the margin; the conclusion 'the hybrid arm acquires less q (0.38–0.42)' is withdrawn: on revision 3 the hybrid arm reaches 0.73", "VERIFIED corrected in revision 3"],
    ["Atomic checkpoints (revision 5) queued for evaluation on the revision-3 import path", "the evaluator's own source-identity check (refusal)", "six evaluations missing overnight; no wrong number produced", "PATCHED: import root, end-to-end smokes, independent review; six readouts and both cross checks COMPLETE"],
    ["Held-out panel given to the evaluator as its whole manifest: 100 of 146 rows had no prompt", "the wrapper's completeness check", "13 readouts invalid; the 46 generated rows used prompts that hold zˤ and are not comparable", "PATCHED: replacement panel, stricter completeness and identity check"],
    ["Probe scorer export differs between the two workers", "comparison during recovery", "no coverage / tail verdict for readouts scored on worker 2; rates unaffected", "CONFIRMED, mitigated (one scorer for the panel)"],
    ["Readout wrapper could reuse a stale generation; contrast analysis bounds one-sided; contract check weak on vocabulary", "two independent reviews of the recovery", "none on reported numbers (coverage complete, directories new)", "PATCHED with tests"]])}
<p class="small">Audit ledger: 259 findings (123 verified, 11 rejected, 125 unresolved: 59 patched awaiting verification, 32 confirmed, 34 deferred). Full reconciliation: <code>LEDGER_RECONCILIATION.md</code>.</p>

<h2>11. Next-stage priorities</h2>
{table(["#", "work", "what it decides", "GPU-hours (estimate from measured durations)"], [
    ["1", "<span class='p'>PROPOSED</span> Inference-only checks on the existing hybrid held-out checkpoint: zero the pharyngealisation modifier of zˤ; zero the interaction term; pseudo-emphatics that do not exist in Kabyle (dˤ, lˤ); matched carrier pairs without other emphatics; parents on raw weights; non-Kabyle prompts",
     "causal role of the modifier lane and of the interaction term; over-generalisation against composition; consonant identity; the EMA / raw and prompt confounds", "1.0 (needs a reviewed evaluator option for feature interventions)"],
    ["2", "Analogical atomic control: row(zˤ) = row(z) + mean[row(Xˤ) − row(X)] written into a derived copy of the atomic held-out checkpoint (parent untouched), panel + standard readout", "whether learned atomic rows already support the analogy: a fair non-compositional baseline", "0.4"],
    ["3", "Independent replication: hybrid, flat and shuffled seen + held-out arms on seeds 2 and 3 (hybrid and shuffled new; flat seed 3 exists), panel + standard readouts", "single-seed result against a reproducible property; seed variance", "5.5"],
    ["4", "Second held-out segment of the same lane (sˤ: 60 evaluation tokens, validated probe) and one of another lane (q: 444 tokens), hybrid / flat / shuffled", "generality beyond zˤ; a much larger plain-twin sample", "4.5"],
    ["5", "EOS: D1-style head refit on the free-running states of two arms (dump, CPU fit, free-running confirmation with the truncation checks of this report); the acoustic weights are not changed", "whether stopping is repaired with acquisition, completeness and retention intact", "2.0 (needs the trajectory dump ported to the native evaluator)"],
    ["6", "CPU only: probe the kept training audio for emphatic z; consonant identity of realised zˤ (voicing, place) on existing audio; plain-z false alarm on the standard panel's rows", "acoustic exposure; collapse onto a trained emphatic; the 0.33 false alarm of the hybrid seen arm", "0"]])}
<p>Total requested for the next stage: about 13.5 GPU-hours (items 1–5) on top of the current 36-hour authorisation, of which about 34 are consumed when the running queue ends. No broad trainer change and no hyperparameter sweep is proposed.</p>

<h2>12. Limitations</h2>
<p>One donor language and one held-out segment. One seed for every hybrid, shuffled and atomic arm. 24 plain-twin tokens on the held-out panel. Probes measure one contrast each; they do not establish full phonetic identity or naturalness; no listening test is part of the evidence.
Parents (EMA) and arms (raw) differ in the weights read. Preservation is measured on 60 items. The base model's training data is unknown here. Real-time factor, memory and serving latency were not measured.
The stopping regression affects all arm readouts: capped recordings are in every rate (not excluded), which can lower recall where content is incomplete.</p>

<h2>13. Reproducibility</h2>
{table(["item", "identity"], [
    ["Trainer revisions (pinned source lists)", "revision 3 <code>3195989e…</code>, revision 4 <code>b007b630…</code>, revision 5 <code>473ee7de…</code>; evaluator <code>eval_upb_native.py</code> sha <code>e1108354…</code>"],
    ["Parents (step 8,000, EMA)", "atomic <code>af2d4a28…</code>; flat, hybrid, shuffled: sha256 in each <code>runs/W2-*/train/checkpoint_008000.json</code>"],
    ["Held-out arms (step 1,000)", "hybrid <code>83692833…</code>; atomic seen <code>39cc6c53…</code>, atomic held-out <code>a69f52eb…</code>; others in their index files"],
    ["Held-out panel", "<code>panels/acq_xz/kab_zx2.jsonl</code> sha <code>af8bad11…</code> (146 rows, 151 tokens; source manifest sha <code>181f2da2…</code>)"],
    ["Readouts", "<code>runs/XZ2/&lt;SYSTEM&gt;</code> (worker 1), <code>runs/&lt;RUN&gt;/eval{,_ema}</code>; tables <code>summaries/overnight_20261210/tables_w1d.txt</code>, <code>tables_w2b.txt</code>; this morning <code>summaries/morning_20261211/</code>"],
    ["Analysis code", "repository branch research/upb: <code>experiments/r9/acq/xz/xz2_contrasts.py</code>, <code>eos/cap_anatomy.py</code>, <code>eos/truncation_check.py</code>, <code>acq/xz/exposure_audit.py</code>; tests <code>tests/test_xz_table.py</code>"],
    ["Compute", "GPU-hours of job wall time: worker 1 15.5 + worker 2 14.5 overnight; about 34 of 36 authorised when the morning queue ends"],
    ["Listening", "<code>listening_lab_packs/focus_20261211/pack/index.html</code> on worker 1 (tool: <code>tools/listening_lab</code>)"],
    ["Reviews", "<code>reviews/20261211_morning/NEON_V5_EVAL_REVIEW.md</code>, <code>NEON_CHECKS_REVIEW.md</code>; ledger <code>reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md</code>"]])}

<h2>14. Night of 11 December and 12 December: causal account, joint holdouts, identity, core lane</h2>
<p class="small">Scope of every number: Kabyle; the pair probe ("judged marked at the expected position"); whole panels, every token scored; speaker bootstrap intervals where given; one acquisition seed unless stated.
The base consonant is read with a phone recogniser's decode at the token (EXPLORATORY: no threshold, no pharyngealised symbols; the ceiling is the row of real recordings; no intervals). An acoustic voicing rule failed its calibration gate and is not used.</p>
<h3>14.1 What produces the mark (hybrid arm, zˤ held out)</h3>
{table(["intervention at inference", "zˤ judged marked"], [
    ["none", "0.73"], ["pharyngeal feature removed at the token", "0.07"], ["modifier lane zeroed", "0.09"], ["token's encoder output replaced by plain z's", "0.07"],
    ["only the neighbours' outputs replaced", "0.67"], ["interaction term removed", "0.69"], ["an untrained modifier of the same norm", "0.06"],
    ["modifier injected on plain z (111 tokens, no emphatic in the sentence)", "0.49 against 0.04 for the null edit (+0.45 [0.36, 0.55])"]])}
<p>Strength response: a threshold between 0.5 and 0.75 of the trained strength (three seeds). Above the trained strength the mark rises and the base degrades: decoded as z 0.87 / 0.85 / 0.75 / 0.47 / 0.20 at strengths 0.5 / 0.75 / 1 / 1.25 / 1.5; marked AND z 8 / 76 / 78 / 54 / 14 of 150.</p>
<h3>14.2 Held-out zˤ: marking and marking with the base</h3>
{chart_joint}
<p class="small">parent: hybrid parent 1 before acquisition. H1, H2: zˤ held out, hybrid parents 1 and 2. R1, R2: zˤ held out, relational parents 1 and 2. J: zˤ and sˤ both held out, hybrid and flat, acquisition seeds 1–3. Exploratory decode.</p>
{table(["system (150 zˤ tokens)", "judged marked", "decoded as z", "marked AND z"], [
    ["real recordings (ceiling)", "139", "130", "<b>121</b>"], ["hybrid parent 1 (no acquisition)", "38", "116", "31"], ["hybrid parent 1, zˤ held out", "109", "112", "<b>78</b>"],
    ["hybrid parent 2, zˤ held out", "117", "114", "<b>90</b>"], ["relational parent 1, zˤ held out", "50", "134", "45"], ["relational parent 2, zˤ held out", "91", "36", "<b>15</b>"],
    ["zˤ and sˤ held out, hybrid seeds 1 / 2 / 3", "104 / 108 / 121", "117 / 41 / 76", "<b>80 / 25 / 65</b>"], ["zˤ and sˤ held out, flat seeds 1 / 2 / 3", "9 / 34 / 18", "125 / 133 / 129", "<b>7 / 26 / 17</b>"]])}
<p>sˤ (57 tokens, same arms): marked AND decoded as s — hybrid 18 / 21 / 24, flat 7 / 8 / 11, real recordings 39. <b>Failed prediction, recorded</b>: the seed replication holds for marking (rule fixed beforehand, verdict kept as written) and not for the joint count on zˤ (two seeds of three).
In seed 2 the consonant at the position is decoded as v, a vowel, ð or nothing in 109 of 150 tokens.</p>
<h3>14.3 Core lane: q held out</h3>
{table(["system (434 q tokens, 73 k twins)", "q judged marked", "q decoded q / k / p", "marked AND decoded q", "twin k decoded k / ɡ"], [
    ["real recordings (54 q tokens of the emphatic panels)", "53 of 53", "33 / 2 / 1", "32 of 54", "34 / 1 of 53"], ["hybrid parent 1", "0.09", "0 / 369 / 8", "0", "60 / 0"],
    ["seen arm (q among the donor rows)", "0.78 [0.74, 0.82]", "27 / 113 / 121", "27", "26 / 26"], ["held-out arm", "0.05 [0.03, 0.07]", "0 / 376 / 5", "0", "52 / 1"]])}
<p><b>Not supported</b>: composition beyond the modifier lane. The held-out arm produces k. The seen arm's 0.78 is marking by the probe: the recogniser, which decodes q in 33 of 54 real tokens, decodes it in 27 of 434 there, and that arm's plain k is decoded as ɡ as often as k.
Either the q|k probe accepts a non-uvular stop (evaluator weakness) or the arm produces something the recogniser places elsewhere: unresolved; listening and a place measurement decide.</p>
<h3>14.4 What is and is not established</h3>
<p><span class="m">Established</span>: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for zˤ), with a causal account of the mark.
<b>Not established</b>: a complete held-out phoneme (base identity varies with the seed and degrades with strength); composition in the core lane; that phonetically true cores are needed (relational parents inconclusive); retention after a second acquisition; stopping after a continuation; reuse under other voices.</p>
<h3>14.5 Next cycle (prepared, nothing launched; <code>docs/NEXT_CYCLE.md</code>)</h3>
{table(["#", "question", "first step", "GPU-hours (estimate)"], [
    ["1", "Does a second acquisition keep the first capability (sequential against joint)?", "three arms from the q-held-out arm's weights, read on the three panels", "2.6"],
    ["2", "Can the modifier be applied without overwriting the base?", "per-segment strength at inference, then an identity term in the acquisition (new trainer revision, reviewed)", "0.6, then 1.8"],
    ["3", "Why is q not composed?", "cross-model patch of the q vector; exposure of the 13 pretraining rows; no training", "0.5"],
    ["4", "Reliable stopping", "a completion control set (CPU), then a head refit judged by it", "CPU, then 0.75"]])}
<p>Every arm is reported as marking AND base identity jointly, with target recall and twin false alarms. About 11 GPU-hours remain of the 80 authorised; stages 1–2 fit, the whole cycle needs a new authorisation.</p>
<h3>14.6 Identities added on 12 December</h3>
{table(["item", "identity"], [
    ["Research anchor W2-HYBRID (step 8,000)", "index sha256 <code>0eedf70c…29e5</code>, configuration <code>3df57abd…1b8f</code>"], ["Alternative W2-HYBRID-P2", "<code>d6dd111c…3f51</code>, configuration <code>74ca6fa6…1d64</code>"],
    ["Control W2-FLAT", "<code>43d28723…9c26</code>, configuration <code>210d79c1…7354</code>"],
    ["Tables and decodes", "<code>reviews/20261211_evening/results/night/iv_tables/</code>, <code>results/night/identity/summary_d12_*.json</code>"],
    ["Listening", "<code>listening_lab_packs/day_20261212/pack</code> on worker 1 (29 cases, 13 columns)"],
    ["Ledger", "384 findings; <code>reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md</code>"]])}

<h3>14.7 Corrections of the afternoon of 12 December (evaluator calibrated on real speech; readout sections 25–27)</h3>
<p>Identity rules were calibrated on real recordings with speakers split between fitting and testing; the first, two-class form had a defect found by the independent review (deleted tokens counted as positive; a third sound invisible) and was replaced by a one-against-the-rest rule (q: AUC 0.98; z: 0.995). With it:
the seen arm's q is judged q in <b>0.35</b> of the tokens (real recordings 0.97, parent and held-out arm 0.03) — a partial acquisition, not the 0.78 the pair probe marks;
held-out zˤ with its base, three seeds: hybrid <b>94 / 30 / 67</b> against flat 8 / 31 / 18 (real 132) — one seed at the flat level, and in that seed the sibilant frication is acoustically gone while plain z is intact.
Every purely acoustic rule failed its calibration and is used only descriptively. Code reading: the twin-margin term of the objective can be met by damaging the plain twin (plain k and h change in the seen arm); a corrected term is the first proposed experiment.
A cycle on sequential against joint acquisition (A = pharyngealised consonants, B = the pharyngeal fricative) is running with rules fixed beforehand; first result: the arm trained without B acquires A (110 of 150 marked and decoded z).</p>

<h2>15. UPB as a usable model (kept apart from the composition research)</h2>
<p class="small">Two objectives are judged separately: (A) a usable multilingual phonetic TTS model; (B) composition and incremental acquisition of phonetic capabilities. A negative result on (B) does not make a model unusable on its supported languages, and a preview never claims (B). Sources: <code>docs/MODEL_CAPABILITY.md</code>, <code>docs/RELEASE_POLICY.md</code>, <code>docs/RELEASE_REGISTRY.md</code>.</p>
<h3>15.1 Genealogy and candidates</h3>
{table(["", "Generation 0 — public preview <code>v0.1.0</code>", "<b>Generation 1 — W2-HYBRID (research anchor)</b>"], [
    ["what", "UPB encoder (0.89 M parameters) driving the FROZEN Mixed23 phoneme backbone", "backbone TRAINED with the UPB hybrid encoder from the open English 24-layer foundation (<code>kyutai/pocket-tts</code> <code>db04f0e</code>)"],
    ["languages", "23", "<b>7: cs en hi it sw xh yo</b>"],
    ["size", "encoder 3.6 MB + Mixed23", "316.0 M backbone parameters (24-layer transformer 302.1 M, flow net 9.8 M) + 0.86 M encoder; 1.27 GB float32"],
    ["new sounds", "cannot acquire (its card: no new sounds)", "can acquire (separate Kabyle arms; limits in section 14)"],
    ["inference", "public script, runs on CPU", "research evaluator only; export made today, no standalone loader"],
    ["status", "PUBLISHED 2026-12-02", "candidate <code>v0.2.0-preview.1</code> prepared, NOT published"]])}
<p>No checkpoint holds the seven languages plus an acquired capability that passed its gates: Kabyle is not a supported language of any candidate. "Universal10" does not exist.</p>
<h3>15.2 Exact candidate</h3>
<p>Research anchor W2-HYBRID, step 8,000, sha256 <code>0eedf70c…29e5</code> (full resumable checkpoint, worker 1). Inference export (EMA weights): <code>model.safetensors</code>, 1,267,527,004 bytes, sha256 <code>0cb301cc…be06</code>, every tensor verified equal to the anchor's EMA; generation parity with the anchor queued. Manifest and draft card: <code>releases/v0.2.0-preview.1/</code>.</p>
<h3>15.3 Verified language coverage, quality and reliability (EMA weights, guidance 2, two seeds; 2026-12-10)</h3>
{table(["language", "phone error [95 % CI]", "real-speech floor of the recogniser", "generations at the length cap", "reading"], [
    ["it", "0.191 [0.178, 0.202]", "0.191", "0 of 56", "at the floor"], ["en", "0.171 [0.153, 0.203]", "0.202", "1 of 60", "at the floor"],
    ["cs", "0.224 [0.204, 0.268]", "0.207", "0 of 46", "at the floor"], ["sw", "0.271 [0.244, 0.345]", "0.263", "0 of 42", "at the floor"],
    ["hi", "0.524 [0.507, 0.544]", "0.547", "1 of 60", "evaluator too weak to certify"], ["xh", "0.416 [0.355, 0.473]", "0.366", "2 of 60", "near the floor; weak evaluator"],
    ["yo", "0.441 [0.407, 0.460]", "0.446", "<b>19 of 60</b>", "stopping fails; tone not evaluated"]])}
<p>The non-EMA weights of the same step stop far less reliably (en 20 of 60 at the cap): only the EMA weights are exported. After a Kabyle acquisition the seven languages keep their error rates on 24 items each (not an equivalence) and stopping regresses.</p>
<h3>15.4 Capabilities</h3>
{table(["capability", "status"], [
    ["Intelligible synthesis of cs, en, it, sw from IPA", "<span class='m'>MEASURED</span> at the evaluator's real-speech floor"],
    ["hi, xh, yo", "measured with an evaluator that errs 0.37–0.55 on real speech: not certified"],
    ["Stopping", "reliable on six languages (0–2 of 42–60 at the cap); <b>fails on yo</b>"],
    ["Naturalness, listening quality", "NOT MEASURED (no listening test of this model on its languages)"],
    ["Voice cloning / speaker preservation", "NOT MEASURED (5-second prompts are used; no similarity score)"],
    ["Utterances longer than about 19 s", "NOT MEASURED"],
    ["Speed and memory", "incidental only: 0.20–0.44 × real time on the lab GPU with the research evaluator, model load included; no memory figure"],
    ["Comparison with EU14, AFR7, Mixed23, generation 0", "NO MATCHED EVIDENCE (other panels, frontends and scorers)"],
    ["Kabyle; held-out composition; sequential acquisition", "EXPERIMENTAL, separate checkpoints (section 14)"]])}
<h3>15.5 Release-readiness</h3>
<p><b>Generation 1 is a credible experimental-preview CANDIDATE, not a release candidate.</b> Blocking, in order: no loader outside the research tree; no listening, speaker-similarity or matched comparison with the released models; yo stopping; licence confirmation of the seven training sets; the owner's approval of the exact files. The honest product today is generation 0 (public, 23 languages); generation 1 is the anchor of the line that can learn new sounds.
Planned evaluations (about 1 GPU-hour, after the running cycle): the same 808-item panel through Mixed23 and generation 0; speaker similarity; a listening pack with human references, Mixed23, generation 0 and generation 1; long utterances and speed; a self-contained inference script.</p>
<h3>15.6 Release policy in one paragraph</h3>
<p>Artifact classes: public release (stable or experimental preview, immutable tag), research anchor (full resumable), scientific control, experimental arm (snapshot after its readouts), rolling recovery checkpoint. Versioning continues the public UPB repository: generation 0 = <code>v0.1.x</code>, generation 1 = <code>v0.2.x</code>, <code>-preview.k</code> for experimental previews, <code>v1.0.0</code> reserved for the first stable release. Every generation keeps its export, its anchor, exact revisions and hashes, provenance, capability matrix, regression results, limitations and a card. Independently trained weights are not merged; a new generation is trained and must pass regression gates before the previous one's experimental weights are retired. Nothing is uploaded without the owner's approval of the exact artifact.</p>
</body></html>"""
(HERE / "UPB_REPORT_20261209_12.html").write_text(doc, encoding="utf-8")
print("written", len(doc), "bytes; encoders", ENC)
