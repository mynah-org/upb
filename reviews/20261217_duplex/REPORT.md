# Cross-project evidence review: pocket-duplex → UPB (2026-12-17)

Scope: read-only verification of `~/source/personal/pocket-duplex` transfer
claims against this repository's code, receipts and (read-only, text only)
worker files. No GPU, no queue edits, no worker writes, no code changes in
either project. Duplex is an independent programme (own budgets/queues/
goals); only evidence transfer is judged here.

Sources read in pocket-duplex: `research/UPB_TRANSFER.md` (C1–C6, T1–T6,
wave-3 delta), `research/wave2/w2-upb-benefits.md`,
`research/wave2/w2-live-conditioning.md`,
`research/wave3/w3-upb-transfer2.md`, `research/wave3/w3-trained-retention.md`,
`research/wave3/w3-controller-gt.md`, `research/wave3/w3-alt-backbones.md`,
`research/wave3/synthesis.md`, `research/EVIDENCE_LEDGER.md`,
`experiments/results-wave2-real.md`, `experiments/results-q3.md`,
`experiments/results-wave3-panel.md`, `experiments/results-forked-panel.md`.
Mynah-side code read read-only in `~/source/personal/mynah-s2s` where duplex
cites it (`hybrid/ears/nemotron.py`, `server.py`, `hybrid/langs.py`,
`hybrid/tts/pocket/own.py`).

UPB-side checks executed this review (CPU, text only): Swahili IPA
inventories of the G1 pool, `panel_test8`, and the ZS1 panel were segmented
with UPB's own `upbn.phonetics_v2` (feature_version=2, the
`build_for_corpus` setting, `upbn/encoder.py:208`) and parsed with
`upbn.schema_v3.parse`; worker access was `ls`/`sha256sum`/`grep` of text
files piped to local Python (no files written on workers). Pinned revisions
`e58f996`/`16ceef2` have identical `unknown_symbol` handling
(`git show …:upbn/schema_v3.py`).

Verdicts: **CONFIRMED-AFFECTS-UPB** (changes a UPB reading/action),
**CONSISTENT-NO-ACTION** (duplex restates/agrees with UPB evidence; nothing
changes), **CONFLICTS** (duplex claim contradicts UPB evidence),
**UNVERIFIABLE** (no adequate evidence either way on current artifacts).

## Bottom line

| # | Claim | Verdict |
|---|---|---|
| 1 | Swahili `sw-KE` prompt 67% `<unk>` (explicit) vs `auto` ≈ reference | **CONSISTENT-NO-ACTION** — mechanism is Nemotron ASR (Mynah ears), disjoint from every UPB Swahili path. Historical classes: G1 training sw **NOT AFFECTED**, PV retention sw **NOT AFFECTED**, ZS1 sw **NOT AFFECTED** (for this mechanism). One latent hygiene gap noted (§1.4). |
| 2 | CFG/EOS regime-boundness; per-regime EOS refits; guided-`z` budgets | **CONSISTENT-NO-ACTION** — UPB preregistered and ran the decoupled factorial/R-parity (§23, 2026-12-15) *before* duplex wave 3; the anchor-scope limit and the refit regime contract already exist verbatim on the UPB side. Duplex Q3b adds toy quantification, no UPB number changes. |
| 3 | Compositionality / identifiability / codec validity / alternative conditioning | **CONSISTENT-NO-ACTION**, except burst/VOT codec discriminability and the 200 Hz tap, which are **UNVERIFIABLE** (OPEN in both projects). No conflict found. |
| 4 | Retention under sequential / live adaptation | **UNVERIFIABLE** for trained retention (duplex has no valid trained arm); its mechanism warnings are **CONSISTENT** with UPB's SEQ/preservation failures but adjudicate none of them. |

No duplex receipt found in this review changes any UPB historical verdict,
gate or operating point. Details and cheapest discriminators per claim below.

---

## 1. Swahili prompt `<unk>`

### 1.1 Duplex statement

> "Prompt inversion (measured, Nemotron): explicit sw-KE prompt 67% unk vs
> auto near-reference — prompt-dictionary audits belong in UPB frontend QC
> too (fail-closed provenance catches this)."
> — `research/UPB_TRANSFER.md:65-67`

Primary receipt (`research/wave3/w3-controller-gt.md:28`, Finding A):
whole-clip offline decode of one clip `sw_01` → explicit `sw-KE` prompt 48
(the `processor_config.json` prompt-dictionary entry) gives 91 pieces,
**67% `<unk>`**; `auto` (101) and `en` (0) give 0% unk and near-reference
text. Root cause explicitly unresolved ("prompt-projector ordering … or
`prompt_id()` routing … was never validated"); the GRU/L15 path is
prompt-independent (projector sits after the L15 tap;
`nemotron.py:212-220` vs `:283-290`), so E-PD-02-lite medians are unaffected.
Synthesis concurs (`research/wave3/synthesis.md:14`;
`research/wave3/evidence-raw.json:46`). Limitations on the duplex side:
**n = 1 clip**, no WER number in the receipt ("near-reference" is a quoted
text comparison), root cause open.

Mechanism check in Mynah source (read this review): the prompt id is used
only in `NemotronASR.project()` (`hybrid/ears/nemotron.py:283-290`,
one-hot → prompt projector → encoder projector); the encoder and the L15
tap (`:272-273`) precede it. Shipped routing does select the explicit entry
for Swahili: `hybrid/langs.py:93` sets `asr_locale="sw-KE"` for `sw`, and
`prompt_id()` (`nemotron.py:429-434`) returns `prompts["sw-KE"]` = 48;
`hybrid/ears/server.py:31` aliases `sw → sw-KE` explicitly. So the blast
radius of the duplex finding is **Mynah's Swahili ASR transcripts** (and any
duplex ears work consuming them), not the L15 endpoint path.

### 1.2 What UPB actually used for Swahili

**Frontend route.** G1-original labels are the historical `data_N` manifest
(first-occurrence exact join, 11,412/11,412 rows), *not* the later MIT
relabel (`reviews/20261214_prosody/G1_IPA_PROVENANCE.md:8-11,67-71`). The
arm-N frontend receipt records frontend 2, snapshot `6e074bb`, espeak-ng
1.51, `sw backend * = espeak` (`:22-32`); the receipt does not prove the
executable route of every pre-existing `data_N` row (`:49-52`) — see §1.3
for why the verdict does not depend on that gap. The candidate MIT `sw`
table exists only in the later G1.1 derivation (sidecar-v2: sw unsafe 32,
unchanged between derivations; `reviews/20261215_research/MIT_COUNT_RECONCILIATION_20261215.md:25-27,64-66,72-74`),
whose status is serving-compatibility only (PASS with zero unknown symbols
on admitted rows; `STATE.md` A1/G1.1 entry), never a G1 training source.

**Encoder tokenization / `<unk>` handling.** UPB's measured parents
(W2-HYBRID, W2-FLAT) are feature encoders, not token lookups
(`reviews/20261214_readouts/ZS1.md:21-32`):

- `hybrid_v3`: segment → schema-v3 feature vector (`upbn/schema_v3.py:185-303`).
  A character outside `BASES_V2`/modifiers/stress/tone/punctuation sets the
  single `unknown_symbol` feature (`schema_v3.py:136,214-215`); the segment
  is still featurized from any known bases. There is **no `<unk>` token**
  in this path, and no prompt dictionary.
- `flat_v2`: same via `phonetics_v2.segment_feature_vector`
  (`unknown_symbol`, `phonetics_v2.py:338-339`).
- `atomic_fixed` (not used by W2-HYBRID/ZS1 parents): unseen segment →
  stress-free base → trained `<unk>` row (`upbn/encoder.py:6-8,398-405`);
  `unk_dropout=0.01` applies in training only (`encoder.py:99,438-440`).
- Inference loader (`inference/upb_tts.py:134-138,257-258`) counts
  `unknown_symbol` segments and can refuse them under `--strict-ipa`;
  generation otherwise proceeds with the unknown feature, by design and
  reported in `info["unknown_symbols"]`.

**Language conditioning.** Generation runs through
`standalone/run_generate.sh:121` (`--lang-mode true --unknown-language
null`) into the pinned evaluator, which requests the row's own language
when known and counts null fallbacks otherwise
(`scripts/eval_upb_native.py:707-713,564-566`). `sw` is a trained language
with an explicit profile (stress known, tone inapplicable, quantity known;
preview `cpe_config.json:9-17,39-43`), so historical sw generations used
the **sw `lang_film` row**, never an `auto`/null prompt — null enters only
as (a) training-time `lang_dropout=0.4` regularization with `w(null)=0`
structurally (`upbn/encoder.py:14-15,91,198`), or (b) counted fallback for
languages absent from a checkpoint's mapping. There is no ASR prompt id
anywhere in UPB: a repo-wide search for `nemotron|prompt_dictionary|sw-KE`
returns only co-resident Mynah paths in a worker storage audit, no UPB
code. Swahili scoring used the CTC recogniser with an explicit real-speech
floor that passes (0.263–0.298; `docs/MODEL_CAPABILITY.md:30,76`) — a
67%-unk recogniser could not produce that floor.

**Voice-prompt policy (PV).** `panel_test8` sw rows carry `self_prompt:
true` with a non-overlapping leading slice of the same recording
(`split.prompt_s ≤ target_start_s` enforced by
`scripts/eval_upb_native.py:108-113`); rows without an own prompt get a
same-speaker mate of different text (`:131-141`). The voice prompt is
audio (Mimi latents via `speaker_proj_weight`), never a text/ASR prompt.

### 1.3 Direct inventory measurements (this review)

Segmenter feature_version=2; `unknown_symbol` segments counted per
`schema_v3.parse`. All three corpora are clean — the verdict does not rely
on the arm-N route receipt:

| Corpus | Rows | Segments | `unknown_symbol` segments | Notes |
|---|---|---|---|---|
| G1 pool sw (`data/r9pool7s/train.jsonl`, SHA-256 `44005561…` verified on dgx2) | 2,000 | 75,972 | **0** | distinct chars include `ð ŋ ə ɟ ɡ ɣ ɲ ʃ θ x`, all known bases/modifiers; all rows `self_prompt` |
| `panel_test8` sw (dgx, SHA-256 `c1d64f18…` = the hash pinned in `experiments/nc1/run.sh:71`) | 21 in file (12/lang selected per PV run) | 630 | **0** | all 21 `self_prompt=true` with `prompt_audio` |
| ZS1 panel sw (`~/upb-runtime/exp/zs1/panel.jsonl`, dgx) | 16 | 472 | **0** | `prompt_audio` present; evaluator policy `explicit_independent` |

Generation records corroborate conditioning: in a PV generation directory
(B3@500 thr−2, dgx) all 42 sw records (21 rows × 2 seeds) carry
`requested_lang: "sw"`; in ZS1H-EMA `gen_zs1r` all 32 sw records do too.
(Caveat: the per-record `unknown_atomic_segments` field is vacuous for
hybrid arms — the encoder statistic it copies is only ever incremented in
the atomic arm, `upbn/encoder.py:401-402` — which is why the direct
inventory above, not the record field, is the evidence. See §1.4.)

### 1.4 Per-class verdicts and the one latent gap

| Historical class | Verdict (this mechanism) | Basis |
|---|---|---|
| G1 training sw rows | **NOT AFFECTED** | 0/75,972 unknown segments in the hash-verified pool; historical eSpeak-route labels; feature encoder (no `<unk>` token); sw row trained with dropout-to-null by design |
| PV retention sw cells (panel_test8) | **NOT AFFECTED** | 0/630 unknown segments; `lang-mode true` ⇒ sw FiLM row (42/42 records `requested_lang=sw` in checked generation); self-split voice prompts are audio, not ASR prompts; sw recogniser floor passes |
| ZS1 sw cells | **NOT AFFECTED** (re `<unk>`) | 0/472 unknown segments; same launcher/conditioning (32/32 records). ZS1's sw-inclusive verdicts remain INCONCLUSIVE for unrelated, already-recorded reasons (broken `lg` floor, prompts not a controlled cross-speaker test; `reviews/20261214_generation/RESULTS.md:17-34`) — nothing here changes that |
| Owner's "Swahili initial-segment" hypothesis / R1 sw retention cost (+0.0465/+0.0354 @4k) | **NOT AFFECTED** | No UPB receipt attributes any sw anomaly to unknown tokens; the inventory above excludes that cause for these corpora. The initial-segment hypothesis remains unverified on its own terms (`STATE.md:73-75`) |

**Overall verdict: CONSISTENT-NO-ACTION.** The duplex generalization
("prompt-dictionary audits belong in UPB frontend QC") transfers only as
already-existing practice: UPB's fail-closed provenance (hash-pinned pool,
evaluator contract, strict-IPA option) is exactly the discipline that
excludes this failure class, and the sw inventories are now measured
clean. One latent gap worth recording (coordinator-owned, not changed
here): the pinned evaluator's per-record fields
(`unknown_atomic_segments`, `zero_feature_segments`,
`scripts/eval_upb_native.py:723-726`) do not surface the hybrid arm's
`unknown_symbol` count, so a *future* panel containing a novel character
would featurize it silently (feature flag only). Cheapest discriminator/
hardening (CPU, minutes): run the inventory used here on every new panel
before generation, and/or add `unknown_symbol` to the evaluator record
emit — a small, separately reviewed code change.

---

## 2. CFG/EOS serving regimes and head-only refits

### 2.1 Duplex statements

- C1: "CFG load-bearing" is regime-bound (UPB cfg2/thr−1 only); every cited
  number needs `(cfg_flow, cfg_eos, thr, min-frames/tail, R)`
  (`research/UPB_TRANSFER.md:9-12`).
- Q3b (random-weight toy, `experiments/results-q3.md:13-27`): along-`w_eos`
  EOS drift@1 doubles under cfg2 (0.2620 → 0.5239, exact ×cfg); perp-`w`
  drift@1 is exactly 0.0000 in both regimes but by frame 10 grows to
  0.0150 (cond) vs 0.0460 (guided). Hence: guided EOS budgets must halve
  along-`w` steps; "perp = safe" survives one frame only.
- Real-trunk inference dz (`experiments/results-forked-panel.md:24-36`):
  perp steering leaves stop frames identical in 4/4 cells; along-`w`
  steers strongly under Regime-U (142→27 frames) but ≈ frozen under
  Regime-M — steering magnitude is regime-dependent. The same receipt
  carries an **unresolved anomaly** (identical frame counts across
  different texts within (regime, seed)) that voids its duration ratios
  until a text-swap control runs (`:17-22`).
- Wave-3 pilot (`experiments/results-wave3-panel.md`): 0/16 caps in both
  regimes, median duration ratio ≈1.09 — but its "Regime-M" is an
  M-proxy (cfg1/thr−4 through the UPB loop, **no** min-6/after-frames;
  true Regime-M still owed, `:5-6`). Duplex's own W3-1 fork specification
  (`research/wave3/w3-trained-retention.md:25,40-43`) corrects the earlier
  U1 shorthand that `synthesize(cfg=1, thr=-4)` reproduces Regime-M.

### 2.2 UPB verification

| Axis | UPB pinned evaluator / loader | Mynah (`own.py`) |
|---|---|---|
| Rows / R | cfg≠1 → R=2 `[cond, bos]`; cfg=1 → R=1 (`scripts/eval_upb_native.py:347-348`; `inference/upb_tts.py:142-145`) | single cond pass, no CFG anywhere (`own.py:47` region) |
| Guided z | `z = z_uncond + cfg·(z_cond − z_uncond)` (`eval…:372`; `upb_tts.py:166`) | — |
| EOS reads | guided z, thr −1.0, countdown 1, crossing frame **dropped**, no min-frames, cap 240 (`eval…:375-384,77-79`; `upb_tts.py:29,171-181`) | cond z, thr −4.0, `step ≥ 6` gate, then `guess+2` after-frames kept (`own.py:47,554,773-779,803`) |
| Anchor scope | cond pass only; "the serving-time guided combination … is NOT anchored" (`upbn/objective3.py:114-119`) | — |

Duplex's regime table is accurate against both codebases. The substantive
UPB-side facts duplex adds nothing to:

- **Decoupling already done.** UPB §23 preregistered (2026-12-15, before
  duplex wave 3) exactly the duplex A-3/T2 template: per-frame
  `eos_cond/eos_uncond/eos_guided` logging, 2×2 {C22,C11,C21,C12}
  factorial, R=2-forced with R1-vs-R2 parity (`docs/SUPERVISED_TRACK.md:1318-1326`).
  Read out: tomography hybrid direct+indirect; coupled Stage-2 arms all
  FAIL; decoupled (1.5, 2) caps 1/100 but ΔPER CI-upper +0.0161 and
  tail-del +8 FAIL (`STATE.md` CFG entries). FX3-500 cfg1 caps 54/100 vs
  cfg2 1/100 with guided EOS crossing +0.91 where cond-only sits at −6.14
  (`SUPERVISED_TRACK.md:1301-1304`) is the same phenomenon duplex cites.
- **Anchor scope already flagged UPB-side.** The `objective3` limit is
  stated verbatim in UPB code (above), §28 ran a *guided* audit (@500 GT:
  uncond drift −0.475 > cond −0.263, guided ≈ −0.05; `STATE.md`), and the
  anchor line closed for retention after the seed-23 replication failure
  (caps 13; `FINDINGS.md:317-322`). Q3b's ×cfg amplification is consistent
  with the exact affine algebra UPB already uses
  (`eos_guided = eos_uncond + cfg·(eos_cond−eos_uncond)`,
  `SUPERVISED_TRACK.md:1307`) and quantifies it on a toy; it does not
  reopen the seed-23 result.
- **Refit regime contract already UPB-side.** `docs/EOS_PLAYBOOK.md:29-35`:
  "The fit must contain the regimes that will be served: guidance values…
  short and long utterances." Mixed-type proven (caps→0, `:68-73`),
  PV500-type falsified as head-locus (`:108-116` — spike +13 then ≈−9;
  head/encoder grafts inert, backbone grafts double-dissociate,
  `FINDINGS.md:305-316`). Duplex U3/C2 restates this scope split
  correctly.

### 2.3 The D1 screen (PV-only fit → FR long-form breaks)

The tasking premise is corroborated by coordinator commit messages
(2026-12-17): D1 screen preregistered on B3@500
(`docs/SUPERVISED_TRACK.md:2069-2091`, §43); "PV-only refit eliminates PV
caps but stops prematurely on long French items" (commit `497b9504`);
multi-regime v2 (PV+FR dumps, hard negatives) offline replay "good rate
76/83 across regimes including FR 25/26", free-running confirmation queued
(commit `cea3a9d7`). **No receipt file for these outcomes exists in the
repo at review time; the confirmation readout is NOT verified here.**

Does duplex evidence explain the PV→FR break? Only on the orthogonal axis.
Duplex's regime axis is {cfg, thr, min-frames}: a head fitted under one
guidance regime need not transfer to another, and Q3b prices the headroom
change (×cfg along `w`). But PV and FR in the D1 screen are served in the
*same* cfg2/thr−1 regime; what the PV-only fit excluded was a
state-distribution stratum (long-form French items, different
length/prompt regime). That is precisely the playbook's existing contract
(short **and** long; split by item, `EOS_PLAYBOOK.md:33-42,59`), and the
TAE2 precedent (refit failed on non-Tamil replay because trajectories
came from a different prompt path; `reviews/20261217_eosrepair/REPORT.md:462-470`).
Duplex neither predicts nor contradicts the FR break; its U3
per-{cfg,thr} prescription is necessary but not sufficient — the
length/prompt stratification is the operative axis here, already in
UPB's playbook. Note also the standing bound: head *grafts* are inert for
PV500 caps (`FINDINGS.md:305-307`), so any D1 rescue is an empirical
screen result (fit-to-own-states), not a head-locus claim.

**Verdict: CONSISTENT-NO-ACTION.** Cheapest discriminators (coordinator-
owned, already in flight): (i) v2 joint-fit free-running confirmation
(queued); (ii) CPU offline replay of PV-only vs joint heads on the
existing FR dump trajectories before any further generation; (iii) only
if a cfg-transfer claim is wanted, dumps at cfg∈{1,2} on identical items
with cross-applied heads (offline replay is CPU; the dump generation is
GPU/queue work — not run here).

---

## 3. Compositionality, identifiability, codec, conditioning

### 3a Identifiability / claimable cells — CONSISTENT-NO-ACTION

Duplex B-1/B-2/B-4 (`research/wave2/w2-upb-benefits.md:37-43`) restate
UPB's own record accurately: no valid consonant holdout cell in G1
(20/113 types qualify, all vowels; effective hosts 1.0–1.8;
`FINDINGS.md:234`); marking ≠ identity (joint marked+base fails seed 2 of
3, `FINDINGS.md:143-145,160-165`); held-out q→k was extrapolation to an
untrained value, withdrawn as composition evidence
(`FINDINGS.md:245`); host-overlap is a working hypothesis "untested by
intervention" (`FINDINGS.md:163-165`). Duplex's genuinely new constraint —
preview (cs/en/hi/it/sw/xh/yo, no Kabyle, no emphasis profiles) cannot
rerun the Kabyle roster (`research/wave3/w3-upb-transfer2.md:45`) — is
verified against the staged `cpe_config.json` read this review
(languages `:9-17`; sw profile `:39-43`; xh all-unknown `:44-48`). Its
proposed U7 claimable-cell roster (occupancy + column-activity audit) is
methodologically sound and minutes of CPU, but UPB's capability atlas /
occupancy tooling already shipped 2026-12-15 (`STATE.md` infrastructure
entry); nothing in UPB's cell readings changes.

### 3b Injection point / late binding — CONSISTENT-NO-ACTION

Duplex B-3 (encoder near-additive yet backbone decides; patching Δ
preserved at encoder, lost downstream; L22→L23 late binding) matches
UPB's Lead B verbatim: Procrustes residual 0.248 encoder-side vs ≈0.7–0.94
downstream, L23-excluded sweep showing the last substituted layer wholly
determines output (`FINDINGS.md:329-352`), MP2+MP3 directional creation
(median retained 0.92–0.98; HM L18 abolition 0.095; `STATE.md`). Encoder
grafts are likewise inert for caps in both directions (seam caveat:
`cpe.lang_film.w` stayed with the base; `reviews/20261216_night_eos/REPORT.md`
row 2) — both projects' evidence points at the backbone response, not
the encoder surface. Duplex's forked-panel dz results (perp ≡ frozen
stops 4/4; along steers under guidance) are the inference-level analogue
of the same persistence phenomenon, with the anomaly caveat of §2.1.

### 3c Codec validity — envelope CONSISTENT; stops UNVERIFIABLE

- Duplex X1-lite (4 real clips, Mimi round-trip, 80 ms envelope corr
  0.991–1.000, RMS ratio 0.86–0.97; `experiments/results-wave2-real.md:28-35`)
  agrees with UPB's crude §13.10 reading (no contrast loses separability
  raw→round-trip; `FINDINGS.md:236`) and both sides state the same limit:
  stops are barely separable **even raw** (AUC 0.60–0.69), so no
  codec-destroys-stops or codec-acquits-stops verdict is licensed
  (duplex C3/U5; UPB `FINDINGS.md:236,243`). The 80 ms envelope instrument
  cannot resolve bursts/VOT by construction (duplex `w3-upb-transfer2.md:35`).
- UPB's per-contrast codec tiers are strictly stronger evidence than the
  duplex envelope receipt and are unaffected by it: D1 identity leg
  QUOTABLE (cross recall 0.9395, ΔFA +0.0107, coverage 1.0), nasalisation
  tiers QUOTABLE ×3, DE ç QUOTABLE incl. codec (`STATE.md:201-204,223,270`).
- The 200 Hz pre-downsample tap hypothesis (duplex C-4/E1) has **no UPB
  measurement** either way: **UNVERIFIABLE**. Cheapest discriminator
  (both projects owe it): per-contrast burst/VOT protocol at ≤5 ms hop,
  raw vs round-trip, PASS = raw AUC ≥0.80 and drop ≤0.05
  (`research/wave2/w2-upb-benefits.md:49`; duplex U5). CPU-plumbing on
  local wavs is feasible; calibrated real stop labels are the missing
  input on both sides.

### 3d Alternative conditioning (FiLM / perp-bias / voice refresh) — CONSISTENT, with a UPB tension duplex itself acknowledges

- FiLM at `cond_embed` leaving EOS first-order untouched is algebraically
  correct in the shared substrate: EOS and the flow head read the same
  last-position `z`; conditioning `z` (flow input) after the EOS tap
  cannot move that frame's logit (`own.py:551-556` structure; UPB
  `scripts/eval_upb_native.py:371-375`). Duplex itself bans unqualified
  "EOS untouched" (Q3b trajectory persistence, §2.1) — consistent with
  UPB patching (§3b).
- Perp-`w` one-frame exactness requires `z_proj=None`; duplex verified
  its absence in both staged safetensors and live
  (`experiments/results-wave3-panel.md:26-27`). That receipt covers the
  staged preview/foundation only; any DGX lineage checkpoint needs its
  own assert (duplex states this; UPB evaluator reads `z_proj` if present,
  `eval_upb_native.py:368-369`).
- Tension (no direct conflict): UPB grafts show the **flow_net is inert**
  for the PV4000 macro failure while the transformer rescues it
  (`FINDINGS.md:372-376`), and drift+acquisition co-locate in L0–17
  (`FINDINGS.md:417-419`). A flow-side FiLM is therefore, on UPB evidence,
  a probe/actuator for mode/prosody — not a lever on backbone-resident
  retention/stopping failures. Duplex §2.4/§3 ranks it exactly that way
  (below content listening, above z-bias), so the positions do not
  conflict; UPB evidence simply caps what FiLM-style conditioning could
  rescue.
- Voice-door refresh zero-shot rejection (duplex §2.5) is consistent with
  UPB's prompt findings (prompt carries speaker/language/channel;
  cross-language prompts collapse PER, confounded; `STATE.md:152-153`).

**Claim 3 overall: CONSISTENT-NO-ACTION** (sub-verdicts: 3a/3b/3d
consistent; 3c envelope consistent, stops/tap UNVERIFIABLE).

---

## 4. Retention under sequential / live adaptation

### 4.1 Duplex statements

Duplex has **no trained retention result** to transfer:

- Trained-toy Q3 arms are INSTRUMENT-INVALID: frozen control caps 64/64
  in both regimes/seeds — "teacher-forced EOS does not transfer to this
  free-running loop. No arm comparison licensed"
  (`experiments/results-q3.md:3-11`). Any future duplex retention gate
  must first show the frozen control stopping free-running (duplex's own
  §2 rule in `w3-upb-transfer2.md:23`).
- The forked-panel dz arms are inference-only steering; the receipt
  explicitly states "This is NOT trained retention: no weights updated;
  PER/quality … unmeasured" (`experiments/results-forked-panel.md:32-35`).
- Arms A1–A4 (refit screen / FiLM / ⊥-along bias / top-2+guided anchor)
  are a **specification**, unrun on a trained trunk, with the PER leg
  blocked locally (`research/wave3/w3-trained-retention.md:67-79`);
  A2's mode-label→loss mapping is not yet designed (wave-3 synthesis D/H3).

### 4.2 UPB verification

UPB's sequential record is measured and negative for every remedy tested
at s11: SEQ DE→ES degrades DE retention Δ+0.037 (CI>0, PER 0.079→0.121)
with ES acquired normally; capability replay Δ+0.0369 FAIL, encoder
freeze Δ+0.0324 FAIL (gate ≤+0.0185), replay+anchor Δ+0.0360 FAIL
(control Δ+0.0372); Phase-A gradients: backbone cosines ≈0, encoder
−0.167 (`FINDINGS.md:390-396`; `reviews/20261217_night3/RECEIPT.md:26-34`).
Structurally: "No checkpoint holds two acquired capabilities"
(`FINDINGS.md:253-254`); dose is language-specific, no universal knee
(`FINDINGS.md:387-389`).

Consistency analysis:

- Duplex's mechanism warnings align with, and are already embodied in,
  UPB readings: TF-clean ≠ free-running-safe (B3: TF memorisation pattern
  abolished at half dose, free-running PV4000 still fails;
  `FINDINGS.md:365-372`); single-seed rescues are kill-only (anchor
  seed-11 caps 1 → seed-23 caps 13; `FINDINGS.md:317-322`) — duplex T6
  restates UPB's own rule.
- Duplex explains none of the SEQ remedy failures: its candidate
  explanations (guided-z anchor scope; perp/FiLM containment) are untested
  on a trained trunk, and UPB's own guided audit already measured guided
  drift ≈ −0.05 @500 while the anchor still failed replication (§2.2).
  The encoder-freeze failure is particularly informative against
  containment-by-freezing intuitions: freezing the encoder did not
  protect a backbone-resident capability — the same locus conclusion as
  the grafts (§3b).
- Live-conditioning (per-frame user audio into the trunk) has no duplex
  measurement at any fidelity (streaming-Mimi parity unexercised;
  `own.py` encode `state=None`); UPB has no live-conditioning arm either.
  Nothing to transfer in either direction beyond the shared substrate
  constraints (prefix-only conditioning, shared-z EOS coupling).

**Verdict: UNVERIFIABLE** (trained-retention transfer — duplex instrument
invalid / arms unrun), with mechanism warnings **CONSISTENT-NO-ACTION**.
Cheapest discriminator is duplex-side instrument repair, not a UPB
experiment: a toy trunk whose frozen control stops free-running on ≥90%
of items (currently 0/64), then A2/A3 arms in both regimes × 2 seeds
under duplex's own caps/PER-proxy bounds. Until that gate passes, no
duplex retention number may be cited against SEQ +0.037 or the
preservation-screen failures.

---

## 5. Cross-cutting items (UPB_TRANSFER C/T lists)

| Item | Status against UPB evidence |
|---|---|
| C1 regime-bound CFG | Confirmed (§2); UPB §23 predates duplex wave 3 |
| C2 refit scope split | Confirmed; playbook-enacted (§2.2) |
| C3 codec-stops OPEN | Confirmed (§3c) |
| C4 streaming-L15 cause | Not verified here (outside priority claims); duplex E-PD-02-lite is plumbing-only by its own receipt |
| C5 250-window covers encode | Code-checked: context mask applies in attention for any pass (`own.py:510-511`); exercised-parity still owed duplex-side |
| C6 E/D containment | Confirmed mechanically (shared z, §3d); quantified by Q3b toy + UPB patching |
| T1 guided-z anchoring | Scope limit already verbatim UPB-side; benefit unproven either side (§2.2) |
| T2 regime statement + R-parity | Already UPB §23 template |
| T3 injection point | Already UPB Lead B (§3b) |
| T4 dose-by-hull + EMA-age | Dose-by-language confirmed UPB-side (`FINDINGS.md:387-389`); a *prospective* hull-distance predictor is not yet frozen/run on either side — **UNVERIFIABLE** as a predictor, no action implied |
| T5 dual-tier validity gate | Already UPB practice (QUOTABLE tiers, §3c); lane-occupancy atlas shipped 2026-12-15 |
| T6 single-seed = kill-only | Already UPB rule (anchor seed-23) |

## 6. Explicit NOT-verified list

1. Duplex sw prompt root cause (projector ordering vs `prompt_id`
   routing) — not reproduced here; duplex evidence is one clip (`sw_01`),
   no WER in receipt. End-to-end impact on shipped Mynah sw sessions not
   sampled here (code path only).
2. Duplex forked-panel frame-count anomaly (fork bug vs seed/voice
   dominance) — unresolved duplex-side; its duration ratios were not
   relied on. M-proxy ≠ true Regime-M in the wave-3 pilot (duplex-stated).
3. D1-screen outcomes beyond commit messages + §43 preregistration:
   PV-only-refit caps→0 / FR-premature wording (commit `497b9504`), v2
   joint replay 76/83 FR 25/26 (commit `cea3a9d7`) — no receipt file in
   repo at review time; free-running confirmation readout not read.
4. Burst/VOT codec discriminability for any contrast, and the 200 Hz
   tap advantage — OPEN/unmeasured both projects.
5. Any duplex trained-retention effect (Q3 instrument-invalid; A1–A4
   unrun; PER blocked) and any guided-z-anchor benefit on a trained trunk.
6. Hull-distance as a *prospective* dose predictor (no frozen metric run).
7. Per-row executable frontend receipt for every historical `data_N`
   sw line (arm-N receipt identifies the recipe; the §1.3 inventory was
   measured directly on the hash-verified pool instead).
8. Atomic-arm (`atomic_fixed`) sw fallback counts — not applicable to the
   measured parents (hybrid/flat); not computed.
9. Duplex C4/U6 streaming-L15 regime factorial and E-PD-02-lite GT
   validity beyond the receipts' own plumbing-only labels — outside the
   four priority claims, not re-litigated here.
10. Worker-side generation *quality* for any duplex panel (voices were
    mismatched lg/sw clips for Italian IPA in duplex pilots; PER leg
    blocked duplex-side) — no duplex audio was listened to or rescored.

## 7. Method note

Files created by this review: only this report under
`reviews/20261217_duplex/`. Worker access was read-only
(`ls`/`sha256sum`/`grep` on text/config, piped locally); no queue, budget,
or deployed-tree interaction. Duplex and Mynah trees were read, never
written. All line pointers above were read in the cited bodies this
session; `REPORTED`-grade duplex citations of UPB were re-checked against
UPB primary receipts where load-bearing (FINDINGS, playbook, §23/§43,
evaluator/encoder source, pool/panel inventories).
