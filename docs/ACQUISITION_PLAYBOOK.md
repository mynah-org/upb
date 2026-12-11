# Access or acquisition? Playbook for a phonetic capability the system does not produce

Private working guide (lab paths included). It comes from the Tamil retroflex case of 2026-12-01 … 12-03. The
publication-ready outline is `docs/upb/maintenance/adding-a-capability.md (a document of the sibling runtime repository; not in this one)` (branch `docs/upb`); keep the two in step.

## 0. The question

A sound is "not produced" for one of four different reasons. Each has a different, cheapest fix. Do not start with
training.

| reason | test that shows it | fix | cost in the Tamil case |
|---|---|---|---|
| the evaluator cannot hear it | real speech of held-out speakers scored by the evaluator | calibrate a probe first | 25 CPU-min |
| the label is wrong | orthography-rule audit of the IPA labels | corrected manifest (originals kept) | minutes |
| ACCESS: the backbone can make the sound, the text side does not ask for it | table-only training reaches the real-speech level | table rows, or the feature encoder | 30 GPU-min, no acoustic weight changed |
| ACQUISITION: the backbone cannot make it | table-only stays low, backbone adapter reaches real speech | adapter + table, with the new language in the batch | 5–35 GPU-min |

## 1. Order of work (each step gates the next)

1. **Exposure** (`stit atlas` on the training manifest): is the class absent, thin (one language), or present? Unique
   audio, not weighted rows. Tokenizer: does the symbol have a token or fall back to bytes?
2. **Labels** (`stit inventory --orthography RULES.json`): the spelling must agree with the IPA for the target and its
   twin. Tamil: the G2P wrote the alveolar geminate as a retroflex stop in 18 % of rows.
3. **Data** split by speaker AND by sentence text; novel-word list; replay rows from every existing language;
   `jobs/stit_preflight.sh RUN_DIR` must pass. Tamil: 174 of 257 evaluation rows shared text with training.
4. **Evaluator on real speech before any model**: hidden-state probe per target / twin pair, configuration fixed in
   advance (layer 12), fitted on training speakers, validated on held-out speakers with `stit contrast-validate`
   (pooled and by position). Use only validated cells; everything else is INCONCLUSIVE. A band-energy probe with AUC
   .72 produced a wrong "not shown" for two days.
5. **Baseline**: the unmodified backbone through its own table AND through the released encoder, scored by the probe.
   This says what already exists. Tamil: retroflex stops .6–.7 already (from Hindi), ɻ .09.
6. **Arms, same data, seed and steps** (trainer `r1_acquisition/train_r1.py`, jobs `r1_nl_train.sh` / `ta2_eval.sh`):
   `table_only` (access test), `lora` = adapter + table (acquisition), `replay_only` (training without the new
   language). Checkpoints every 500 steps; read the dose curve; stop when flat.
7. **Readout**: probe rate by phone × seen / novel word × arm, with the real-speech rate as the ceiling and the twin
   rate as the false-alarm check; the text-disjoint subset; preservation on the other languages; timing flags.
8. **Decision**:
   - table-only ≈ adapter ≈ real speech → ACCESS. No backbone change is needed for this sound; prefer the encoder.
   - table-only well below adapter → ACQUISITION. Keep the adapter (or merge it into a research backbone).
   - replay-only moves the twins → the recipe damages a language it does not contain: never adapt without it.
9. **Encoder**: the released encoder, untrained, on the adapted backbone. Sounds whose features it already composes
   are reached at once; a sound that was acquired together with new table rows is not (Tamil ɻ: .88 with the table,
   .18 with the encoder). Then: realignment = continue the encoder by distillation against the adapted backbone with
   the new language in the batch (`jobs/cpe_realign.sh`), with a replay-only control; measure the steps it needs.
10. **Reuse**: request the sound in another language (substitution benchmark) and rerun earlier negatives.
11. **Second seed** before any claim; listening before any release.

## 2. Results on record (Tamil, 11 held-out speakers, probe rate seen / novel word; one training seed unless stated)

| phone | Mixed23 | table only | adapter + table | replay only | released encoder on adapted backbone | real speech | verdict |
|---|---|---|---|---|---|---|---|
| ɖ | .64 / .63 | .93 / .86 | .94 / .95 | .48 / .50 | .95 / .94 | .96 / .94 | access |
| ʈ (medial cell valid) | .68 / .58 | .93 / .80 | .91 / .86 | .46 / .34 | .92 / .91 | 1.00 / .96 | access |
| ɭ (pooled cell valid; no token) | .63 / .74 | .69 / .84 | .74 / .87 | .72 / .52 | .79 / .88 | .71 / .87 | access (already near ceiling) |
| ɻ (no token, absent) | .09 / .00 | .58 / .33 | .97 / .50 | .43 / .25 | .18 / .00 | .95 / 1.00 | acquisition; encoder needs realignment |

Realignment (800 steps, 16 GPU-min, Tamil + replay rows): ɻ through the encoder on the adapted backbone .18 → .92 (table
.88, real .92); the same realignment without Tamil rows .11; stops unchanged. On unmodified Mixed23 the realigned encoder
gives ɻ .55 (the access share). Preservation on the 23 languages: see `NEXT.md` entry B5c.

Dose: most of the gain at 500 steps (about 5 GPU-min); ɻ keeps rising to 4000. Second training seed (1500 steps):
adapter within .06 of the first on every validated cell (ɻ .91, ɖ .96 / .95, ʈ .88 / .87). The table-only route is slower:
at 1500 steps about .8 on the stops and .32 on ɻ, at 4000 steps real-speech level on the stops and .58 on ɻ; give it at
least 4000 steps before reading it as the access ceiling. Text-disjoint sentences give the same picture. Other languages: voice cosine
.985 → .982, no cap at 1500 / 4000 steps.

## 3. Capabilities beyond the token inventory

ɭ has no token in Mixed23 (byte fallback) and no training data, yet the unmodified backbone already produces a
retroflex-like lateral in 63–74 % of cases and the released encoder, which never saw Tamil, reaches 71–81 %. Reading
(one case, pooled probe cell): place and manner the backbone knows separately (retroflex from Hindi stops, lateral
from every language) combine at the acoustic level without a dedicated token. This is the cheapest thing to test for
any new phone: generate through the encoder and score with a calibrated probe before training anything.

## 3b. WARNING on the adapter results above (2026-12-03 20:30)

The adapter arm in section 2 was trained with replay rows that broke the backbone's prompt contract for 16 languages
(the same recording as prompt and target). It acquired the Tamil sounds but raised the paired phone error of the other
languages by +.07 to +.16 (self-prompt languages only; table-only arm unaffected). Until the corrected-replay run
(`B9-ta3-*`) shows preservation, treat the adapter as evidence about acquisition, not as a usable backbone. Rules added:
replay rows must follow the training contract of the backbone being adapted (prompt = start of the recording or another
utterance of the same speaker, never the target itself); every adapter readout reports the paired phone error on every
other language, by language, next to voice similarity and timing flags.

## 4. Mistakes already made

- Reporting preservation from voice similarity and cap rate without reading the paired phone error by language.
- Replay rows whose voice prompt is the target recording itself (fine for a frozen-backbone encoder, harmful for backbone training).

- Concluding from an uncalibrated evaluator (twice: recogniser blind to the contrast; weak band-energy probe).
- Choosing the probe layer on the held-out speakers (inflated calibration).
- Training on uncorrected labels; evaluation text shared with training; relative audio paths in a manifest.
- A replay set containing rows of the new language (the first Tamil replay arm had 15).
- Reading "the encoder cannot do it" as "the backbone cannot do it" (and the reverse).
- Deriving a plan file for evaluation: the adapter is bound to its plan hash; filter at scoring time instead.

## 5. Where the pieces are

Worker B: `run/ta2/` (set, plan, audits), `regression/{mk_ta2,ssl_probe_calib,ssl_probe_score}.py`,
`regression/ta_acq/` (probes, readouts), jobs `r1_nl_train.sh`, `r1_nl_train_seed.sh`, `ta2_eval.sh`,
`stit_preflight.sh`. Worker A: `regression/{ta_upb,mk_realign}.py`, jobs `ta_upb.sh`, `ta_upb2.sh`, `cpe_realign.sh`,
research backbone `checkpoints/ta2_merged/hf_v3_ta_lora4000/` (Mixed23 + adapter, NOT a release). STIT: `atlas`,
`inventory`, `contrast-validate`, `preflight`, `regress`. Dated results: `NEXT.md`, entries B0–B5.


## 3c. Prompt-target contract (2026-12-03 night; root cause PROBABLE until the corrected-replay gate G9 is read)

- Replay / evaluation rows must be continuation (prompt = start, target = rest) or an independent recording of the same speaker;
  never the target file itself as prompt. Check with `stit training-contract MANIFEST --policy backbone` before any job.
- Recovery: rebuild rows (`regression/mk_replay_split.py`), rerun the replay-only control against immutable Mixed23, pass the
  automatic gate (`regression/preserve_gate.py`: content per language, voice, cap) AND contrast preservation, leakage, onset
  before promoting anything. The automatic gate alone only lets the next experiment start.
- The same overlap is in 53 frozen-backbone encoder trainings (released UPB-23 included) and 77 evaluations: see
  `overnight/contract_audit.md`. Effect on encoders not measured yet.


## 6. Update 2026-12-04 morning (appended; sections above unchanged)

Evidence for everything below: phone recogniser (content calibrated in cs de en es fr it only) and hidden-state probes
(validated on their own language and cells only). **No listening.** One training seed per arm. Sources:
`overnight/{adapt_gate_and_cumulative,kabyle_twin_fix,conditional_continuation,tamil_empty_eos,encoder_conditioning,
kabyle_realign}.md`, `NEXT.md` (entries 02:45, 05:25, 06:30 on 2026-12-04).

### 6.1 Corrected replay: root cause now SUPPORTED (supersedes the "PROBABLE" of §3b / §3c)

G9 (Tamil adapter, 1500 steps, `run/ta3`: replay rebuilt as prompt = start / target = rest, clean evaluation rows),
paired PER on the other languages vs immutable Mixed23:

| arm | defective replay (B3, `run/ta2`) | corrected replay (B9, `run/ta3`) |
|---|---|---|
| adapter + table | +.068 [+.048, +.087] (4000 steps) | −.021 [−.037, −.006], no language > +.10, voice −.003 |
| replay-only | +.225 | +.007 [−.009, +.024] |

Acquisition kept: ɻ .11 → .81, ɖ .61 → .93, ʈ .66 → .86–.91, ɭ .63 → .76–.89 (real speech .94 / .96 / .96 / .73–.87);
replay-only = base. Not single-variable in every respect: the evaluation prompts were also rebuilt (B3 eval rows had a
window of the target as prompt), and step counts differ (1500-step defective replications B3s2 showed the same damage;
B11 corrected 4000-step adapter: content PASS in AG11). lora500 (B9) FAILed the content gate only on cap rate +.057.
STIT public case study updated to SUPPORTED (integration branch, not pushed).

### 6.2 The full adaptation gate (frozen rule; `regression/adapt_gate.py`, sha `dd3d752c…`, worker B)

Five dimensions, rule written and hashed before any data was read, never changed after seeing results:
1. content (preserve_gate, unchanged); 2. completeness / EOS (empty, cap, trailing silence > 0.6 s, last reference
phone not reached, frames); 3. leakage (prefix echo + STIT leak flag, clean-prompt rows only); 4. onset (calibrated
languages, ≥ 10 items); 5. contrast preservation: 5a twin confusion (unmarked member judged marked, model − base), 5b
prior acquisitions vs the ORIGINAL acquisition checkpoint, 5c the 23 original languages (no validated probe: always
NOT_MEASURED). FAIL if any dimension FAILs; PASS only if 1, 2, 4, 5a PASS, 3 is `NOT_DETECTED (lower bound)` and 5b
PASS / not applicable; everything else INCONCLUSIVE.
- **Every PASS carries the flags** `leakage_evaluator_uncalibrated` (leakage is only ever "not detected", a lower bound)
  and `contrast_original_languages_not_measured`. A PASS is never reported without them.
- **A content-only gate (preserve_gate: content, voice, cap) is not validation.** It lets the next experiment start.
  K1 Kabyle passed it (GK1 +.009 [−.002, +.021]) and FAILed the full gate on twin confusion.
- Known-bad references FAIL as they should: B3 lora4000 (content +.068), B3 replay4000 (content +.225, empties +.023,
  prefix echo +.151 [+.102, +.201], every Tamil twin rises t .06→.33, d .08→.42, l .20→.53, n .09→.26, r .03→.18).
  B3 table4000 PASS + flags.
- STIT now enforces the same structure generically (`stit regress --adaptation backbone`: six dimensions incl. EOS
  calibration with a short stratum, twin confusion with `--acquired`, low-power reporting); see §6.5 and
  `overnight/stit_and_playbooks.md`.

### 6.3 Kabyle (CV17 subset, 6.6 h unique): acquisition, twin confusion, balanced recipe, contrastive recipe, encoder

**Acquisition (K1, lora4000 vs base, validated cells):** ħ|h .37 → .98; ħ|χ .66 → .97 (χ judged ħ .86 → .02); ħ judged
ʕ .63 → .03; q|k .16 → .72; zˤ .16 → .95; sˤ .00 → .55 (n 20); ðˤ medial / final .06 / .09 → .95 / .94 (real speech
.87 / .85). Dose (500 / 1500 / 4000): ħ|h .81 / .89 / .98, q .12 / .46 / .72, zˤ .30 / .69 / .95, sˤ 0 / .35 / .55,
ðˤ medial .31 / .82 / .95. Table-only barely moves (ħ|h .44, q .15, ðˤ .19–.24): for Kabyle the capability is NOT in
the backbone → acquisition (unlike the Tamil stops, which were access).

**Twin confusion h → ħ (5a FAIL):** plain h judged ħ .40 → .63, +.23 [+.03, +.43], 44 items (22 sentences × 2 seeds,
24 h tokens, 21 speakers, 22 words); grows with steps (+.08 / +.17 / +.23 at 500 / 1500 / 4000); same rate on the second
evaluation (AGK2). Diagnosis (`overnight/kabyle_twin_fix.md`): the cell is credible (leave-one-word-out +.16 … +.28;
real recordings of the same sentences: h judged ħ .083); Mixed23 makes no h/ħ distinction (h .40, ħ .37) and the
adapter pulls h TOWARD ħ; replay-only stays at .40 (= base) → the drift comes from Kabyle target training. Exposure in
fed rows h 476 vs ħ 1,707 tokens (1 : 3.6); replay h (~2.4 per step) does not prevent it → more replay h is not the
lever. The drift is not in the text-table rows (projection of Δ(h row) on (ħ − h) ≈ 0). No visible leak into other
languages' h (.326 → .347; EXPLORATORY, the ħ|h probe does not transfer: real German h judged ħ .71).

**Balanced recipe (K2 = `run/kab1c`, h-bearing rows drawn ×3; h : ħ exposure 0.28 → 0.90; everything else matched):**
the drift is gone, the gate is INCONCLUSIVE, not PASS. h judged ħ .396 → .375 (−.02 [−.21, +.17], 44 items; K1 was
.63); ðˤ|ð medial twin +.055 [−.02, +.13] inconclusive; frames −8.6 % on replay rows inconclusive; content +.003
[−.007, +.014] PASS; empties 0; cap −.03; long trail −.20; onset PASS; leakage not detected (lower bound); other twins
fall (χ judged ħ .86 → .05, ħ judged ʕ .63 → .03). Not promoted. Reading: LOW POWER on the h cell (22 sentences; a
PASS needs h ≤ ~.30), not a failure (§6.7). K2 actual GPU seconds: PENDING (`regression/kab_twin/k2_costs.*`).

**Contrastive recipe (KC, `regression/kab_contrast/train_r1_twin.py`):** teacher-forced twin margin (swap h ↔ ħ in the
text; the true text must fit the real audio better than the swapped one, both directions); weight 5e-4, margin 6.0
fixed from a CPU calibration; weight 0 bit-identical to `train_r1.py`. Ran because AGK3 was INCONCLUSIVE; trained (41
min wall). **Result: PENDING** (evaluation → GKC → AGKC → costs not read when this was written). Cannot constrain
free-running generation; one weight only.

**Encoder finding (`overnight/kabyle_realign.md`):** the released UPB-23 encoder's 69-D features keep ˤ and the
pharyngeal place, but the columns `pharyngealized` and `place_pharyngeal` were never active in UPB-23 training (no ˤ, ħ,
ʕ in its atomic vocabulary; AdamW weight decay 0) and sit at random init (column norms ~1.00 vs init .99, trained
columns 1.07–1.7) → emphatic vs plain encoder distance .18–.23, below every trained contrast. Not structurally
unreachable; realignment with Kabyle rows trains exactly these columns. Side defect: `ç` is `unknown_symbol` in feature
v1 (2,665 Kabyle tokens).
**Realignment preservation (KR5):** PRESERVED — adapted backbone + realigned encoder vs Mixed23 + UPB-23, calibrated
pooled −.007 [−.025, +.011] (n 164); realigned encoder on Mixed23 −.015 [−.031, −.002]; adapted backbone + table +.007.
**Access through the realigned encoder: PENDING** (KR4 killed by its 3,600 s timeout on a shared GPU; requeued KR4r /
KR9r).

### 6.4 Tamil empty outputs after adaptation → mandatory EOS check

The corrected Tamil adapters produce 1–3-frame (empty) outputs on a few Tamil items that Mixed23 renders: lora500 18,
lora1500 5, lora2500 4, lora4000 6 pairs of 620 (replay1500, no Tamil data, 66). Base never does. Length is the axis:
lora4000 items ≤ 16 ref phones 6 / 46 empty, > 16 phones 0 / 366 (speaker and length confounded: all short items come
from two speakers). This alone keeps both Tamil full gates INCONCLUSIVE: AG11 (lora4000) empty +.010 [.002, .021], AGTA
(lora1500 selected) +.0081 [.000, .019] vs limit .01 → cumulative chains CUM / CUM2 blocked (intended, not worked
around).
- `train_r1.py` freezes `out_eos`; it is in no saved delta: the adapted model reads Mixed23's head, while the adapter
  moved the states the head reads. EOS logit: a one- or two-step spike at frame 1–2 (up to +13), then ≈ −9.
- Pre-registered decisive test (EOS suppressed in the first frames, CPU): 5 / 8 recovered → INCONCLUSIVE under its rule
  (≥ 70 % needed). Two-word items recover 5 / 5 (early EOS false positive); the single word *pˈinnʌr* does not (the base
  itself seems to say the prompt text "X nˈoːkki" there; recogniser only) → two mechanisms.
- Head-refit chain TAE-dump → TAE-fit → TAE-eval → TAE-gate → TAE-fullgate (≈ 40 GPU-min, same frozen gate) prepared and
  queued after KC: **result PENDING**.
- **Rule from now on:** after every backbone adaptation, run the EOS check on a SHORT-utterance stratum (items ≤ N
  phones, paired vs the base, empties / last phone / cap / trailing silence), before the gate; report prompt-echo items
  separately. STIT: `stit regress --adaptation backbone --eos-short-phones 16` (`case:post-adaptation-eos-short-utterances`).
  `EOS_PLAYBOOK.md` §7.

### 6.5 Actual costs (GPU seconds; `regression/night/acquisition_costs.{txt,json}` on worker B unless noted)

Training (loop s = training loop from `progress.jsonl`; wall = queue job incl. caching and GPU dry run):

| run | arm | steps | loop s | wall s | audio fed h | unique target h |
|---|---|---|---|---|---|---|
| B3-ta2-lora | lora | 4000 | 2117 | 2318 | 65.7 | 3.78 |
| B3-ta2-replay_only | replay | 4000 | 2331 | 2424 | 78.1 | 0 |
| B3-ta2-table_only | table | 4000 | 1552 | 1742 | 65.7 | 3.78 |
| B3s2-ta2-lora / table | lora / table | 1500 | 825 / 572 | 1026 / 756 | 24.6 | 3.78 |
| B8-ta2-table_only | table | 4000→16000 | 4624 | 4715 | 197 | 3.78 |
| B9-ta3-lora | lora | 1500 | 712 | 886 | 21.2 | 3.78 |
| B9-ta3-replay_only | replay | 1500 | 749 | 822 | 22.4 | 0 |
| K1-kab1b-lora | lora | 4000 | 1746 | 2018 | 46.8 | 6.59 |
| K1-kab1b-replay_only | replay | 4000 | 2026 | 2108 | 59.6 | 0 |
| K1-kab1b-table_only | table | 4000 | 1367 | 1658 | 46.8 | 6.59 |
| K2-kab1c-lora (balanced) | lora | 4000 | PENDING | PENDING (est. ~36 min) | | 6.59 |
| KC-kab1c-twin-lora (contrastive) | lora | 4000 | PENDING | ~41 min wall (NEXT 06:30) | | 6.59 |

Evaluations (wall s / pure generation s): B3-eval-1 1212 / 1094, B3-eval-2 1246 / 1130, B3-eval-all-r1 4453 / 4160,
B3s2 2144 / 1981, B8 long 2905 / 2722, B9-ta3 2449 / 2264, K1-eval-table 3747 / 3532, K1-eval-1 2881 / 2674, K1-eval-2
3093 / 2870 (≈ 0.7–1.1 s per generated utterance incl. scoring). Other: Tamil EOS decisive test 0 GPU s (CPU);
Tamil realignment 800 steps 16 GPU-min (§2); clean-conditioning retrains E3 70 min / E3b 104 min wall on a shared GPU;
Kabyle realignment chain 2.9 GPU-h wall so far (KR4 killed by timeout). Worker A Tamil encoder realignments are not in
the table.
Reading: the acquisition itself is cheap (Tamil ɻ .69–.78 at 500 steps ≈ 5 GPU-min, .81 at 1500 = 712 GPU-s; Kabyle
4000 steps = 1,746 GPU-s); table-only is the expensive route for an acquisition sound (16,000 steps = 4,624 GPU-s for
ɻ ≤ .68). Evaluation + gate readouts cost about as much GPU as training.

### 6.6 Coverage loss: the clean-conditioning retrain (E2–E4b, `overnight/encoder_conditioning.md`, NEXT 06:30)

The clean UPB-23 manifest (overlapping prompt rows split into prompt = start / target = rest; unsplittable rows dropped)
lost 33 % of the affected languages' hours overall (train 21.08 → 14.11 h; rw −74 %, tr −60 %, lg −60 %, sw −56 %,
en/ha/yo ≈ −42 %) and six rare segments of the vocabulary corpus (d͡ʒʲ, pʼ, ŋ̩, ˈeːʰ, ˈœː, ˌr̩). Matched retrains:
calibrated pooled PER teacher .160 / released seed1 .161 / clean .148 / overlap-control .152; clean − released −.014
[−.028, −.001] (n 60); clean − overlap-control (same rows and hours: isolates conditioning) −.005 [−.013, +.004] → **no
measurable conditioning effect on the calibrated languages**; first-phone errors .23 → .15 (clean) / .20 (control).
Exploratory languages: clean +.012 [+.004, +.020] worse than released (+.011 vs control), rw +.096.
- **Decision: the released UPB-23 encoder is NOT replaced.** Fix the manifest builder (keep hours: cut where possible,
  independent prompts where not) before any future training on a cleaned manifest.
- **Rule:** run `stit coverage-loss BEFORE.jsonl AFTER.jsonl` before training on any cleaned / re-split manifest; FAIL
  (default > 50 % of a language's unique hours, or a phone / contrast member / vocabulary segment lost) blocks the
  training until fixed or recorded as a decision (`case:cleaning-coverage-loss`).
- Limits: one retrain seed; calibrated evidence on affected languages rests on cs and en only.

### 6.7 Low power → more independent items before more training

Several open gates are wide intervals with the estimate inside the pass region (K2 h cell −.02 [−.21, +.17] on 22
sentences; Tamil empties +.008 [.000, .019] vs a .01 limit; onset cells 24–41 items), not demonstrated harm. Rule (owner
brief 2026-12-04): separate LOW_POWER from REAL_EFFECT; for low power, extend the evaluation set with new independent
items (new sentences / speakers, chosen and frozen before the readout), keep thresholds and rule unchanged, re-read
the same checkpoints; train more only when the extended readout shows an effect. STIT reports `low_power` with an
approximate number of independent items needed, apart from `possible_effect`. The extended evaluation sets and gates
were delegated to a worker-B agent (`overnight/power_and_reconnect.md`, PENDING when this was written).

### 6.8 Mistakes added (2026-12-04)

- Treating a content-only gate PASS as validation of an adapter (K1 passed it and failed on twin confusion).
- Assuming a frozen EOS head is untouched by an adapter (it reads states the adapter moved).
- Reading a pooled per-language empty rate without a short-utterance stratum.
- Training on a cleaned manifest without auditing per-language hours and rare segments first.
- Reading a wide interval with a good estimate as a failure (or as a pass) instead of low power.
