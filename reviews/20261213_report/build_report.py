#!/usr/bin/env python3
"""UPB scientific report, edition of 14 December 2026: editable source. It supersedes the summary of the 9-12 December
edition (reviews/20261211_morning/report, kept unchanged) and reuses its chart helpers. Every number typed here is
copied from a file named in section 13. usage: build_report.py -> UPB_SCIENTIFIC_REPORT_20261214.html (print to PDF
with a browser: see README.md)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261211_morning" / "report"))
import charts  # noqa: E402

C = charts.C


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


V, P, R, N = '<span class="m">VERIFIED</span>', '<span class="h">PRELIMINARY</span>', '<span class="r">REJECTED</span>', '<span class="p">PENDING</span>'

fig_per = charts.grouped_bars(
    [(l, {"real-speech floor": (f, None, None), "G1 (release candidate)": (g, None, None), "G0 (v0.1.0)": (g0, None, None), "Mixed23": (m, None, None)})
     for l, f, g, g0, m in (("it", .178, .173, .205, .195), ("cs", .211, .211, .215, .246), ("en", .239, .206, .230, .217), ("sw", .298, .261, .307, .374))],
    [("real-speech floor", C["parent"]), ("G1 (release candidate)", C["seen"]), ("G0 (v0.1.0)", C["heldout"]), ("Mixed23", C["ok"])],
    "Figure 2. Automatic phone error on the same 12 held-out sentences x 2 seeds per language (lower is better)", ymax=0.45, h=260, ylabel="phone error")
fig_cap = charts.grouped_bars(
    [(l, {"raw weights": (r / n, None, None), "EMA weights (released)": (e / n, None, None)}) for l, r, e, n in
     (("cs", 3, 0, 24), ("en", 9, 1, 24), ("hi", 2, 1, 24), ("it", 2, 0, 24), ("sw", 4, 0, 24), ("xh", 4, 1, 24), ("yo", 8, 7, 24), ("rw*", 2, 0, 20))],
    [("raw weights", C["heldout"]), ("EMA weights (released)", C["seen"])],
    "Figure 3. G1: share of generations that never stop (240-frame cap); raw 34 of 188, EMA 10 of 188", ymax=0.5, h=250, ylabel="share at the cap")
fig_shared = charts.hbars([("G1, EMA (release candidate)", 0.32, C["fa"]), ("G0 (v0.1.0 over Mixed23)", 0.13, C["parent"]), ("Mixed23", 0.05, C["parent"])],
                          "Figure 4. Share of normally stopped generations ending at a frame shared by >= 5 sentences of the same seed", 0.4)
fig_thr = charts.grouped_bars(
    [(t, {"still at the cap": (c / 188, None, None), "predicted cut before the end of speech": (e / 188, None, None)}) for t, c, e in (("-1 (default)", 10, 0), ("-2", 4, 3), ("-4", 0, 13), ("-6", 0, 19))],
    [("still at the cap", C["heldout"]), ("predicted cut before the end of speech", C["fa"])],
    "Figure 5. G1 EMA, offline replay of the stop threshold on 188 generations (default: early stops not estimated)", ymax=0.12, h=240, ylabel="share of 188")
fig_z = charts.hbars([("real recordings", 121, C["ok"]), ("parent before acquisition", 31, C["parent"]),
                      ("HELD OUT, twin term, seed 1", 80, C["heldout"]), ("HELD OUT, twin term, seed 2", 25, C["heldout"]), ("HELD OUT, twin term, seed 3", 65, C["heldout"]),
                      ("SEEN, plain, 2,000 steps, seed 1", 108, C["seen"]), ("SEEN, plain, 2,000 steps, seed 2", 92, C["seen"])],
                     "Figure 6. Kabyle zˤ: tokens marked AND decoded as z, of 150 (raw weights)", 150)
fig_q = charts.hbars([("real recordings", 108, C["ok"]), ("parent before acquisition", 10, C["parent"]), ("plain, 1,000 steps, seed 1", 27, C["seen"]), ("plain, 1,000 steps, seed 2", 29, C["seen"]),
                      ("plain, 2,000 steps, seed 1", 58, C["seen"]), ("plain, 2,000 steps, seed 2", 58, C["seen"])],
                     "Figure 7. Kabyle q (a new place of articulation, SEEN in training): tokens judged q, of 109", 120)

CSS = """@page{size:A4;margin:16mm 14mm}body{font-family:Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.38;color:#111;max-width:185mm;margin:auto}
h1{font-size:19pt;margin-bottom:2px}h2{font-size:13.5pt;margin-top:20px;border-bottom:1px solid #999;padding-bottom:2px;page-break-after:avoid}h3{font-size:11pt;margin-bottom:3px;page-break-after:avoid}
table{border-collapse:collapse;font-size:8.6pt;margin:6px 0 10px;width:100%}td,th{border:1px solid #aaa;padding:3px 5px;vertical-align:top;text-align:left}th{background:#eee}
.box{border:1px solid #888;background:#f6f6f6;padding:7px 10px;margin:8px 0}.m{color:#1b7f3b;font-weight:bold}.h{color:#b26a00;font-weight:bold}.p{color:#2456a6;font-weight:bold}.r{color:#b3261e;font-weight:bold}
svg{max-width:100%;height:auto;margin:6px 0;page-break-inside:avoid}code{font-size:8.6pt}.small{font-size:8.8pt;color:#333}tr{page-break-inside:avoid}pre{font-size:8.2pt;line-height:1.25;background:#f6f6f6;border:1px solid #bbb;padding:6px;page-break-inside:avoid}li{margin-bottom:2px}"""

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>UPB scientific report, 14 December 2026</title><style>{CSS}</style></head><body>
<h1>Universal Phonetic Backbone: scientific report, edition of 14 December 2026</h1>
<div class="small">Private and local. This edition replaces the executive summary of the 9–12 December edition (kept unchanged in the repository); earlier detailed sections are referenced, not repeated.
Status labels: {V} read from a completed readout whose provenance was checked (scope stated); {P} measured once, on few seeds, or on an exploratory measure — a lead, not a result;
{R} a hypothesis, design or claim that evidence or an independent review refuted; {N} queued or running, no result yet. A confidence interval that contains zero is not evidence of equivalence.
All quality figures are from automatic measures (one phone recogniser, calibrated probes, level-based audio observations): <b>no formal human listening score exists</b>. The owner has supplied an informal n=1 listening observation for the G1 pack; it is recorded separately and is not a score.</div>

<div class="box"><b>Executive summary (current evidence).</b>
<ol>
<li>{V} <b>UPB G1 is a usable multilingual IPA-to-speech model for four languages.</b> The jointly trained backbone and feature encoder (317 M parameters) reach the automatic recogniser's real-speech error on Italian, Czech, English and Swahili, not worse than the two earlier models of the family on the same sentences. Hindi, Xhosa and Yoruba were trained but cannot be judged by the recogniser.</li>
<li>{V} <b>A release candidate exists and is staged, not published</b>: <code>v0.2.0-preview.1</code>, 41 files, weights CC BY 4.0, standalone loader, every training row identified, two independent reviews reconciled. The refreshed owner-review pack has 12 rows and 24 default renders; it waits for the owner's listening and approval.</li>
<li>{V} <b>Stopping is G1's measured weakness</b>: 1.6 s of non-speech after a normal stop (real speech about 0.65 s), a stop time that partly follows the random seed, Yoruba not stopping in 7 of 24 generations, and five probably incomplete generations of 178. No lower stop threshold fixes it without cutting speech.</li>
<li>{V} <b>Plain supervised training acquires new sounds from real speech, and more steps help</b>: Kabyle emphatic zˤ marked with its base kept in 108 and 92 of 150 tokens at 2,000 steps (real speech 121); the new place of articulation q reaches 58 of 109 in both seeds (parent 10, real 108) — a partial acquisition. One hour of French is acquired in 500 steps.</li>
<li>{V} <b>Composition of an unseen sound is NOT established.</b> A held-out emphatic is <i>marked</i> reliably by the hybrid encoder (three seeds), but with the base consonant required the result splits by seed (80 / 25 / 65 of 150); a held-out new place (q) is not composed at all. The earlier headline "the hybrid encoder composes a held-out segment" is superseded.</li>
<li>{V} <b>Raw and averaged (EMA) weights behave oppositely in the anchor and in its continuations</b>: G1's EMA stops better than its raw weights; in every plain acquisition arm the EMA stops later. The weights to fork from and to ship in the next generation are therefore undecided.</li>
<li>{P} The loss of the base consonant in one seed sits in that seed's <b>encoder</b> (swap diagnostic), while the base stays linearly recoverable in every encoder: the failure is in how the backbone reads the encoder, not in missing information.</li>
<li>Independent reviews changed the course repeatedly in two days (section 10): two experiment designs refused before running, one mechanism reading reversed, the release held for licences and overclaims, real defects found in the loader and in the audit tool.</li>
<li>{N} Four seeds of a plain holdout (does plain supervision compose?), the Kabyle and French learning curves to 4,000 steps, a fully plain sequential chain, and the formal raw / EMA reading are queued or running on the two workers.</li>
</ol></div>

<div class="box"><b>Addendum, 14 December (release and research handover).</b>
<br>(a) {V} <b>G1 release pack refreshed without changing the checkpoint.</b> The main demo contains default renders only: punctuation-split, private references and corpus-speaker prompts are excluded. The candidate listening pack has 12 reference rows and 24 renders, with 36 HTML audio elements, no missing paths, ZIP integrity PASS and all renders stopping by EOS. STIT prompt/level/speech-bound outputs are labelled energy estimates, not calibrated VAD or truth. ASR, recognised IPA, WER, CER and phonetic error are not measured for this pack. One Xhosa reference is retained with an automated weak-level warning; two Swahili source texts are labelled NOT AVAILABLE. The two prompts are CC0 donors from `kyutai/tts-voices`, shown as cross-lingual prompts; native language and consent are not inferred from corpus speaker recordings.<br>
<br>(b) {V} <b>Prepublish staging is complete but publication is still blocked on owner review.</b> The 41-file staging self-test checked all 24 sample hashes and regenerated the first staged sample byte-identically. The exact <code>SHA256SUMS</code> hash is recorded in <code>releases/v0.2.0-preview.1/DECISION.md</code>; no Hugging Face upload occurred.<br>
<br>(c) {P} <b>Prosody/duration is a separate research line.</b> Informal listening reports faster speech, insufficient pauses and reduced emphasis relative to references. Competing hypotheses cover boundary representation, prompt-rate continuation, target trimming, decoder/EMA variance compression and text-to-EOS coupling. This does not alter G1 or promote an exploratory explanation to evidence.</div>

<div class="box"><b>Addendum, 13 December afternoon (readouts completed after the summary above was written; where they differ they supersede points 4, 5, 6 and 9).</b>
<br>(a) {V} <b>Raw against EMA, formal reading</b> (block 14.1): the averaged weights CHANGE the reading of the 2,000-step plain Kabyle arm — zˤ joint 108 → 86 of 150 (p 0.0003), with plain-k twins lost — while its second seed moves 92 → 101; on either weight set the bar of 100 is met in ONE seed. Phone error on the parent languages does not differ between raw and EMA; stopping does, in opposite directions (anchor: EMA 10 against raw 34 of 188 at the cap; 2,000-step arm: EMA 20 against raw 9). For the release candidate: EMA − raw phone error +0.006 [−0.007, 0.020] on the evaluated languages.
<br>(b) {P} <b>Learning curve to 4,000 steps, two seeds, EMA</b> (block N2, first readings; paired rules still owed): zˤ joint 116 / 110 (seed 1 at 3,000 / 4,000 steps) and 121 / 117 (seed 2), with intact twins, against 121 for real recordings — the first two-seed pass of plain supervision on this contrast. q keeps rising (120 / 121 of 434 at 4,000; real 261); sˤ reaches the level of real speech (37 / 39 of 57; real 39). <b>Cost: Swahili's phone error rises by 0.07–0.08 over the anchor at 4,000 steps in both seeds</b> (replay pool fixed while steps double). A third seed is queued; the chain's second stage was admitted by its rule and is queued.
<br>(c) {P} <b>Plain supervision with BOTH emphatic sibilants held out, two seeds, raw weights</b> (block C1): the held-out zˤ is marked with its base kept in 70 and 81 of 150 tokens (parent 31, real 121), the held-out sˤ in 19 and 22 of 57 (parent 8), plain twins unmarked, and the effect disappears when the pharyngealisation vector is switched off (5 of 150) — both seeds keep the base, unlike the twin-term arms. <b>By the registered rules the outcome is NOT READABLE</b>: one twin gate fails in one seed (plain s kept 33 of 45 against a bar of 36 that the untrained parent itself misses at 35). The gate was not weakened; a parent-referenced gate, written before the other two seeds were opened, gives a second, labelled verdict. What the evidence supports, with its limits (exploratory decode, one parent, one language, a probe that marks a quarter of the tokens on the parent): the twin term is not necessary for this parent to produce the held-out pair at 2,000 steps. The flat-encoder comparator is queued; calibrated identity re-scoring comes before any new training.
<br>(d) {V} A reproducible CPU check shows that the deployed trainer's exclusion and the stricter rule of the undeployed revision remove exactly the same rows on the manifest in use (1,218; 6,350; 5,081 for the three exclusions used): no holdout arm saw its held-out segment through another spelling.
<br>(e) {V} Release candidate: a clean environment with the same PyTorch build as the samples regenerates three shipped samples byte-identically.</div>

<h2>1. Objective and architecture</h2>
<p>UPB replaces the learned symbol table of a flow-matching text-to-speech model by an encoder of <b>articulatory features</b>, so that one backbone serves many languages from IPA, a new language adds data rather than modules, and — the research question — a sound never heard might be composed from features it has heard. Two objectives are judged apart since 12 December:
<b>Track S</b>, supervised evolution (new languages and sounds from real speech, replay, retention, successive releasable generations), and <b>Track C</b>, compositional transfer (held-out segments, base / modifier separation). A Track S release does not wait for Track C.</p>
{charts.architecture()}
<p class="small">Figure 1. Architecture (unchanged since the previous edition). The hybrid encoder has a core lane (place, manner, voicing), a gated modifier lane (for example pharyngealisation) and a low-rank interaction; 0.86 M parameters. G1's backbone (316.0 M) was trained WITH this encoder from the open English 24-layer foundation; generation 0 drove a frozen legacy backbone.</p>

<h2>2. Checkpoint genealogy</h2>
<pre>open English 24-layer foundation (Kyutai Pocket TTS, CC BY 4.0)
 ├─ legacy phoneme line (symbol table): EU14, AFR7 → Mixed23 (23 languages; published; not continued)
 │    └─ G0 = v0.1.0  UPB encoders over the FROZEN Mixed23 backbone        PUBLIC, 23 languages
 └─ W2-HYBRID, 8,000 steps, 7 languages, backbone + hybrid encoder trained jointly
      = G1  (immutable release and evolution anchor; sha256 0eedf70c…29e5)
      ├─ v0.2.0-preview.1 = G1's EMA weights, inference export              RELEASE CANDIDATE (staged)
      ├─ Track S arms (experimental, one language each, fork from G1's EMA)
      │    Kabyle plain: K0, K0b (1,000 steps) · K0L, K0Lb (2,000) · K0X, K0Xb (4,000, curve)
      │    Kabyle chain, fully plain: A0, A0b → A0B0 (conditional)
      │    French: FS0 (replay only) · FR1, FP1 (+ second seeds, 1 h) · FR3 (3 h)
      │            FX3, FX3b (3 h, 4,000 steps, curve)
      ├─ Track C arms (experimental): twin-term holdouts (three seeds), relational parents, q holdout,
      │    plain joint holdout {{zˤ, sˤ}}: PXZS1 … PXZS4
      └─ G2 (NOT STARTED): one consolidated run from G1 — prerequisites in section 12</pre>
<p class="small">No experimental arm is a release candidate. Weight merging of single-capability arms was tested and is not a consolidation.</p>

<h2>3. G1 release candidate <code>v0.2.0-preview.1</code></h2>
{fig_per}
{table(["language", "this release", "real-speech floor", "Mixed23", "G0 (v0.1.0)", "at the cap (of 24)", "status"], [
 ["it", "0.173", "0.178", "0.195", "0.205", "0", "evaluated"], ["cs", "0.211", "0.211", "0.246", "0.215", "0", "evaluated"], ["en", "0.206", "0.239", "0.217", "0.230", "1", "evaluated"], ["sw", "0.261", "0.298", "0.374", "0.307", "0", "evaluated"],
 ["xh", "0.330", "0.348", "0.474", "0.445", "1", "trained, not judged (floor above 0.30)"], ["hi", "0.515", "0.531", "0.508", "0.515", "1", "trained, not judged"], ["yo", "0.479", "0.454", "0.486", "0.479", "<b>7</b>", "trained, not judged; stopping unreliable"]])}
<p>{V} (12 December; the exact export through the shipped loader; one recogniser; intervals about ±0.03–0.05 per language, so "not worse", not "better"). French and Kabyle are not in the file and are not claimed.</p>
{table(["release requirement", "state"], [
 ["weights chosen by measurement", f"{V} EMA: 10 of 188 generations at the cap against 34 for raw; phone error of raw against EMA not tabulated"],
 ["identity", f"{V} export equals the anchor's EMA tensor by tensor; byte-identical audio on a 12-item check; loader checks file hashes against the manifest"],
 ["standalone inference", f"{V} shipped command line regenerates a shipped sample byte-identically from the staged directory alone; a clean environment built from the requirements installs and runs (same frame count; audio not byte-identical across torch builds)"],
 ["data and licences", f"{V} 11,412 rows identified: 7,621 FLEURS rows checked one by one against the corpus metadata, 2,583 Common Voice and 1,208 Multilingual LibriSpeech rows by file name only; corpora CC BY 4.0 or CC0; foundation CC BY 4.0 with prohibited-use terms carried in the card; weights CC BY 4.0, code MIT"],
 ["samples", f"{V} 24 default files, two CC0 donated voices, untrimmed; the separate owner-review pack has 12 real-reference rows and explicit unsupported metrics"],
 ["human listening", f"{N} no formal score; owner informal n=1 observation recorded; exact refreshed pack listening remains a condition of the upload"],
 ["independent review", f"{V} two reviewers, one reconciliation (section 10)"],
 ["readiness", "staged (41 files); <b>not uploaded</b>; waits for the owner's listening and approval of the exact files"]])}
<p><b>Limits of the automatic evaluation.</b> A phone recogniser does not measure naturalness, prosody, voice similarity or artefacts; it reads synthetic speech more easily than real speech (an error below the floor is not "better than human"); 12 sentences per language come from the same corpora as the training data; for three languages its own error on real speech is too high to judge anything.</p>

<h2>4. Stopping, raw against EMA, completion risks</h2>
{fig_cap}
<p class="small">* rw (Kinyarwanda) is not a trained language; shown for completeness.</p>
{table(["measure (G1, parent-language panel, 94 sentences x 2 seeds)", "raw", "EMA", "status"], [
 ["generations at the 240-frame cap", "34 of 188", "10 of 188", V], ["mean trailing non-speech, all generations", "3.86 s", "2.26 s (difference −1.60 s, 95 % interval −2.21 to −0.99)", V],
 ["trailing non-speech after a NORMAL stop (178 EMA stops)", "—", "mean 1.59 s, median 1.08 s, 26 % above 2 s (real recordings about 0.65 s)", V],
 ["probably incomplete speech (STIT premature-end flag)", "—", "5 of 178 (three sentences); not listened to", P],
 ["on two Kabyle test panels (a language G1 was not trained on)", "15 of 146 and 37 of 407 at the cap", "0 and 0", V]])}
{fig_shared}
<p>{V} <b>The stop time partly follows the noise seed, not the text.</b> With one seed, 17 of 94 sentences of seven languages stop at the same frame; the shared frames differ between seeds; sentences that end earlier wait in silence (median 1.7 s against 0.9 s). {P} Reading: after the speech ends the stop logit stays under the threshold (mean −6.6 in the following half second, threshold −1) and crosses it when the frame's noise favours it.</p>
{fig_thr}
<p>{V} (offline replay of the per-frame stop logit; "cut" uses a level-based estimate of the end of speech): no lower threshold removes the weakness without cutting speech on the parent languages. The original configuration (threshold −1) stays the default. {N} A calibration with completion and truncation checks per language set, and rules that need new generations (patience over several frames), are the next step <i>before</i> any training-side change.</p>
<p>{V} <b>Raw against EMA reverses in the continuations</b>: in the plain Kabyle and French arms the EMA weights stop about 0.9–1.6 s later than the raw weights (active speech equal). Distance raw → EMA: encoder 1.6–6.4 %, backbone 0.2–0.4 %, stop head 0.04 % — the stop head barely moves; what feeds it does. {V} A same-seed rerun of a training is not bitwise reproducible (encoders 2 % apart at step 2,000). {R} A learning-rate cool-down block meant to make the EMA stop like the raw weights was refused by its review before running (confounded design); interpolation and averaged-checkpoint probes on existing weights replace it ({N}).</p>

<h2>5. Track S: supervised incremental acquisition</h2>
{fig_z}{fig_q}
{table(["finding", "evidence", "status"], [
 ["Plain supervision (no twin term) acquires the Kabyle emphatics when they are in the data; 2,000 steps beat 1,000", "zˤ marked 121 / 111 of 150, marked with base z 108 / 92 (real 121; the registered bar of 100 is met in ONE seed, and the second seed fails the plain-k twin minimum, 44 of 73 against 45); sˤ marked 26 / 27 of 57, with base 23 / 22; two seeds", V],
 ["A new place of articulation (q) is acquired only partly", "judged q: 27 / 29 of 109 at 1,000 steps, 58 / 58 at 2,000 (parent 10, real speech 108)", V],
 ["Parent languages keep their error; stopping regresses after every continuation", "no evaluated language worse by more than 0.05 in any arm read; more generations at the cap", V],
 ["French, one hour: acquired at 500 steps, WORSE at 1,000", "error 0.135–0.146 at 500 steps (floor 0.178; 0.37 without French speech); all four one-hour arms worse at 1,000", V],
 ["Coverage-based selection of the training hour", "25 % more phone contexts at equal hours on CPU; the model-side advantage did not replicate on the second seed", R + " (as a shown advantage; not as 'no effect')"],
 ["A weight merge of two single-capability arms", "not a consolidation (diagnostic)", R],
 ["Kabyle learning curve to 4,000 steps, two seeds; fully plain sequential chain", "running", N],
 ["French at three hours to 4,000 steps, two seeds (decides the step count of G2 by a five-row rule fixed in advance)", "running (one seed per worker) after a failed first dispatch", N]])}
<p><b>Direction of G2</b> (not started): one consolidated run from the immutable G1 anchor on verified Kabyle and French data with replay of the seven languages and the plain objective. It needs first: the fork and export weights decided (raw / EMA), a stop gate with three numbers per seed (at the cap, trailing non-speech, share at a seed-shared frame), the French curve's verdict on the admissible number of steps, and promotion gates written before the run.</p>

<h2>6. Track C: compositional phonetic transfer</h2>
{table(["question", "result", "status"], [
 ["Is a held-out emphatic MARKED?", "hybrid 0.69 / 0.72 / 0.81 over three acquisition seeds against flat 0.06 / 0.23 / 0.12; the pharyngeal feature is necessary (0.73 → 0.07 when removed) and sufficient on a plain z (0.49 against 0.04)", V],
 ["Is it realised with its base consonant (joint identity)?", "marked AND decoded z: 80 / 25 / 65 of 150 (flat 7 / 26 / 17; real 121): seed-split", V + " — composition NOT established"],
 ["Is a held-out new place (q) composed?", "0.05 against 0.78 when seen; realised as k", V + " (negative)"],
 ["Does the twin-margin objective help?", "it can be satisfied by damaging the plain twin; it destroyed plain h in one setting; revision 6 detaches the twin", V + " (objective defect)"],
 ["Where is the base lost in the bad seed?", "swapping encoders between seeds moves the loss with the ENCODER; yet a linear reader recovers the base from every encoder and cannot tell the seeds apart", P],
 ["'The loss is in the backbone' (first reading of the linear probe)", "contradicted by the swap diagnostic already on file; corrected the same day", R],
 ["'Front normalisation erases the base'", "corrected: the probe's first reading was wrong", R],
 ["Does PLAIN supervision compose a held-out pair {zˤ, sˤ}? Four seeds, strength sweep, gates and five outcomes fixed in advance", "running / queued", N],
 ["Cross-voice access to an acquired sound", "partial in every arm; the probe is not validated under a voice change", "INCONCLUSIVE"]])}
<p><b>Unresolved hypotheses</b>: (i) the modifier lane absorbs average non-modifier features of the segments it was trained on, so an unseen base is pulled toward a seen one; (ii) the backbone reads base and modifier non-linearly from a representation in which they are linearly separable; (iii) seed sensitivity comes from the encoder's early training. Each has a named deciding experiment in the repository's cycle document.</p>

<h2>7. Sequential acquisition and retention</h2>
<p>{V} After a second acquisition stage the first capability is partly kept, in two seeds (110 / 111 tokens alone → 89 / 85 after the second stage). {P} With the corrected (non-repulsive) objective one seed keeps more. {N} A fully plain chain in two seeds, with its continuation conditional on a rule fixed beforehand.</p>

<h2>8. STIT: the measurement layer</h2>
<p>The Speech Training Integrity Toolkit is the model-independent measurement layer used by both tracks and by the release. Used or added in this period: paired comparisons with sentence-level bootstrap and exact paired tests; audio-only observations of generated speech (leading and trailing non-speech, active speech, seconds per phone, premature end, clipping, cap) from a generation manifest; a stop table that separates "never stopped" from "stopped late"; regression of a candidate against a baseline system.
The same observations run on real recordings (they gave the 0.65 s reference) and on any generator's output: they are how the seed-locked stop and the five probably incomplete generations were found, which the count of generations at the cap had not shown. {P} Energy-based speech-end values are estimates; a calibrated completion check per language is the next addition.</p>

<h2>9. Execution integrity</h2>
<p>{V} An execution audit reconciles every completed queue entry with its artefacts (hashes of checkpoint, panel and evaluator, file times inside the entry's window, completeness of panels, finite logs, checkpoint equal to its training's index): 50 entries and 49 raw / EMA pairs verified, none reused or failed. It keeps four levels apart — artefact integrity, generation provenance, evaluation completeness, scientific validity — and establishes only the first three. Its negative controls found a real defect in the tool itself (a training with a missing parent was reported as verified).</p>

<h2>10. Independent reviews and the corrections they caused</h2>
{table(["review (reviewer)", "finding", "consequence"], [
 ["learning-curve block, version 1 (two reviewers)", "undecidable rules, confounded arms", "REFUSED; version 2 written and run"],
 ["cool-down block (scientific reviewer)", "the design could not separate its hypothesis from a step-count effect", "REFUSED before running; replaced by evaluation-only probes"],
 ["Track C ranking (scientific reviewer)", "ranked next experiments without the swap diagnostic in its bundle", "ranking REJECTED with evidence; the linear-probe reading corrected"],
 ["release decision (scientific reviewer)", "HOLD: licences unread, data check incomplete, no human listening, trailing statistics conditioned on a subset, overclaims in the card", "row-level data check, terms read, statistics recomputed (1.3 s → 1.6 s), card rewritten; listening still open"],
 ["release packaging (implementation reviewer)", "loader generated unknown IPA symbols silently, accepted empty text and too-short voice prompts, defaulted to a device that fails on CPU", "fixed and tested; staging fails closed and runs the shipped command line"],
 ["execution audit, two rounds (implementation reviewer)", "a check named but not enforced, a class that could never occur, no controls for trainings", "closed with negative controls"],
 ["night blocks, pre-queue (scientific reviewer)", "a decision table that approved a failing branch; an asymmetric rule that would keep a passing subset of seeds", "rules amended before anything was queued"],
 ["trainer revision 7 (several rounds)", "remaining leaks in the feature-equality exclusion", "NOT deployed; pinned to no stage"],
 ["whole-project research and engineering review (third independent reviewer, 13 December)", "the budget guard counted an unreadable peer history as empty; the French curve's queue specification passed literal paths; the threshold replay did not account for every trace; a paired margin could pass on duplicated observations; one claim of the findings ledger was stronger than its numbers; resume, empty-pool and receipt-boundary gaps in the trainer and the data builder; no expected roster behind coverage figures", "confirmed against the live workers: the French curve HAD failed at dispatch (failed closed, re-run started); budget read live (94.5 of 140 GPU-hours) and the guard fixed; replay re-run with per-item accounting (numbers unchanged); paired bound fixed in STIT; the claim corrected; rosters, identity fixtures and trainer invariants owed and listed"]])}
<p class="small">Two reviewer channels are used, interchangeably provided: one for scientific decisions and release gates, one (read-only, enforced by configuration) for implementation reviews. Each review is stored with its prompt and a reconciliation that classifies every finding.</p>

<h2>11. Verified, preliminary, rejected, pending — at a glance</h2>
{table([V, P, R, N], [[
 "G1 at the recogniser's real-speech floor on it, cs, en, sw · EMA stops better than raw in G1 · trailing non-speech 1.6 s · seed-locked stop frames · plain supervision acquires seen Kabyle emphatics; 2,000 steps beat 1,000 · q partial · French 1 h at 500 steps · held-out emphatic marked, not reliably realised · held-out q not composed · EMA stops later in every plain continuation · every training row identified",
 "five probably incomplete generations · the bad seed's loss sits in its encoder · base linearly recoverable everywhere · noise-driven reading of the stop · retention better with the corrected objective (one seed)",
 "'the hybrid encoder composes a held-out segment' as a headline · 'the loss is in the backbone' · 'front normalisation erases the base' · selection advantage at one hour · weight merge as consolidation · cool-down block · a lower stop threshold as a fix on the parent languages · 'everything measured on one file through one code path' (release card)",
 "four-seed plain holdout · Kabyle and French curves to 4,000 steps · plain sequential chain · formal raw / EMA reading and module mixes · stop calibration with completion checks · human listening of G1 · G2"]])}

<h2>12. Next priorities and handover</h2>
<ol><li>Release: the owner's listening and approval; upload only then; G1 stays the immutable anchor.</li>
<li>Stopping: formal raw / EMA reading; inference-time calibration with completion and truncation checks; training-side change only if that fails.</li>
<li>Track S: read the two learning curves; decide fork weights and step count; write G2's promotion gates; second new language at the best dose.</li>
<li>Track C: read the four-seed plain holdout by its fixed outcomes and run the follow-up it names.</li>
<li>No further tooling unless it blocks one of the above.</li></ol>
<p><b>Handover (provider-independent).</b> The repository is the memory: the state file opens with a resume section (live queues, measured durations, the single manual dependency, pending owner decisions, ordered next actions); the release procedure is a ten-step document with current pointers (latest public model, candidate, internal anchor, what is eligible); every block has its pre-registration, queue specification, review and reconciliation in the repository. Any agent with shell access to the two workers can continue from those files; none runs on the workers.</p>

<h2>13. Sources</h2>
<p class="small"><code>releases/v0.2.0-preview.1/</code> (DECISION.md, MODEL_CARD.md, RELEASE.json, DATA_LICENCES.md) · <code>reviews/20261213_release/</code> (STOP_FRAMES.md, reviews, data_rows_check.json) · <code>reviews/20261214_release/</code> (Neon prosody/release review) · <code>docs/PROSODY_AND_DURATION.md</code> · <code>reviews/20261213_audit/AUDIT.md</code> · <code>reviews/20261213_ema/</code>, <code>_n2/</code>, <code>_trackc/</code>, <code>_e1/</code>, <code>_night/</code> · <code>docs/SUPERVISED_TRACK.md</code> (sections 9–17) · <code>docs/NEXT_CYCLE.md</code> (Block C1, Probe P2) · <code>docs/MODEL_CAPABILITY.md</code> · <code>docs/RELEASE_PROCESS.md</code> · <code>docs/GENEALOGY_AND_RELEASE_ROADMAP.md</code> · <code>FINDINGS.md</code> · <code>reviews/20261211_evening/NIGHT_READOUT.md</code> (sections 15–36.1) · previous edition: <code>reviews/20261211_morning/report/</code>.
Limits that qualify everything: one parent model, one new language family per experiment, two to three seeds, one recogniser, probes calibrated on specific contrasts, exploratory decoding for identity, no listening test.</p>
</body></html>"""
out = HERE / "UPB_SCIENTIFIC_REPORT_20261214.html"
out.write_text(doc, encoding="utf-8")
print(out, len(doc))
