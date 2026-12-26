# Second-generation phonetic composer — architecture audit + synthetic prototype (2026-12-28)

Status: Mac-only audit and CPU prototype. Zero SSH, zero DGX/GPU, no downloads.
Local sources read in full: `upbn/encoder.py` (483 lines), `upbn/phonetics_v2.py`
(488), `upbn/schema_v3.py` (317); `PLAN.md` §13.1–13.16 (esp. 13.1, 13.6 lines
913–970, 13.7, 13.14, 13.15); `FINDINGS.md` identifiability section;
`reviews/20261225_phonetic/ATLAS.md` and `KA_DOSE_READOUT_V1.md`;
`reviews/20261226_macwindow/COMPOSITIONAL_DESIGN.md`. Prototype:
`composer_prototype.py` + `composer_prototype_results.json` in this directory
(torch 2.7.1 CPU, numpy 2.2.6, deterministic seeds).

**Headline.** The live composer is *not* purely additive: it is a gated-additive
core plus per-modifier vectors plus a zero-initialised rank-32 interaction
residual (`front()`, `upbn/encoder.py:444-452`). On trained phones that residual
measures only ~4% of the core norm and leave-one-out phone prediction is cosine
0.992 — the encoder is near-additive in practice (PLAN §13.1.1). The one measured
composition success (held-out emphatic zˤ, block C1/PXZS) and its failure mode
(base erosion above trained modifier strength, seed-dependent) are traced in
PLAN §13.7 to a backbone-side identifiability confound amplified by fixed-norm
geometry — **not** to a demonstrated insufficiency of the additive encoder.
Nothing measured so far shows a more expressive encoder composer would help;
that is a hypothesis, and the synthetic prototype below shows both why it might
(host-dependent modifier effects) and how easily it instead memorises seen
combinations. The recommended LAN test is therefore a falsifiable matched-pair
experiment (ka leave-one-host-out), not a rollout.

---

## 1. Audit of the actual encoder

### 1.1 Feature schemas (what a "segment" is before any learning)

- v2 (`upbn/phonetics_v2.py`): 87-D binary vector (`FEATURE_DIM`, line 170) from
  105 bases (+`ᵻ` in `BASES_V2`, line 289), places/manners/heights/backness plus
  modifier flags (`SPACING_MODIFIERS` line 27, `COMBINING` line 43), stress and
  Chao tones. Segmentation bundles diacritics into one segment token
  (`segment_word`, lines 225–265).
- v3 (`upbn/schema_v3.py`): 129-D (`FEATURE_DIM`, line 52) in lanes
  (`LANES`, lines 56–62): core 0–74 (8 segment flags + two articulatory events
  e1/e2 × 33 event names), **modifier 74–107 (33 names**, lines 42–43, incl.
  `ejective`, `pharyngealized`, stress), tone 107–122 (15), state 122–128 (6),
  unknown 128–129. `boundary_mode="typed"` appends 5 dims → 134
  (`feature_dim`, lines 89–92). Segmentation is shared v2, `feature_version=2`
  (`EncoderConfig.segmenter`, `encoder.py:126-128`).
- Verified by execution on this Mac: `p` vs `pʼ`, `k` vs `kʼ`, `z` vs `zˤ` differ
  by exactly one v3 feature (`mod_ejective` / `mod_pharyngealized`). The IPA
  toggle is a one-bit intervention (also `COMPOSITIONAL_DESIGN.md` §2.1).

### 1.2 `hybrid_v3` front — the composition site (`upbn/encoder.py:184-196, 434-452`)

```python
core = additive(cat[x[..., :74], x[..., 107:]])        # Linear(96->256, bias=False)
gate = sigmoid(mod_gate(core)) * x[..., 74:107]        # mod_gate: Linear(256->33)
h    = core + mod_scale * (gate @ modifier)            # modifier: (33, 256)
inter = inter_out(gelu(inter_in(x)))                   # 129->32->256, dropped p=0.3 in training
return h + inter
```

Precisely:

- **Host/core.** All non-modifier lanes (core events, tone, state, unknown,
  boundaries) are summed through one bias-free linear map `additive`
  (256×96; typed mode 256×101). There is no per-host embedding table in this arm —
  host identity enters only as articulatory features.
- **Modifier.** One learned vector per modifier name (`modifier`, init
  `randn*0.5`, row norm ≈8.0 at init, measured locally). Contribution is
  `mod_scale · Σ_k gate_k · modifier_k` over active modifiers: **linear across
  modifiers** (no pairwise term in this part), host-dependent only through the
  scalar gate `gate_k = σ(mod_gate(core)_k) · x_k` (gate weight zero-init, bias
  2.0 → σ≈0.88 at init, `encoder.py:190-192`; locally measured gate for ejective
  on pʼ = 0.881).
- **Interaction residual.** `inter_in (129->32) → GELU → inter_out (32->256)`,
  `inter_out` zero-initialised ("starts strictly additive", line 196), dropped
  per segment with p=0.3 in training (lines 449–451, config line 98). This is the
  *only* host×modifier cross term, it sees the raw feature vector including the
  modifier lane, and at init it is exactly zero (verified locally: max norm 0.0).
- Measured on trained checkpoints (PLAN §13.1.1, FINDINGS identifiability table):
  interaction residual norm 0.15 vs core 3.67 (4%); each trained phone predicted
  from others' features at cosine 1.000 median at the front, 0.992 after context
  blocks; flat_v2 MLP arm 0.976. Modifier norm ≈1.75× core in trained hybrids,
  and in block C1 essentially stayed at its random init (5.28–5.31 across seeds,
  PLAN §13.7) — "emphatic" there is a large random direction, near-orthogonal to
  base features, applied identically to every host.

Other arms for contrast: `flat_v2` is an MLP over the 87-D v2 vector
(`encoder.py:182-183`, `front` 442–443); `atomic_fixed` is a per-segment embedding
table + 4-bit prosody linear (lines 175–180, 441) — the only arm with host-ID
embeddings, and the only one with `add_segments` (lines 298–323).

### 1.3 After composition: language FiLM, context, projection (`encoder.py:454-461`)

`front → front_norm (LayerNorm) → lang_film → 2× ContextBlock → out_norm →
out_proj (256->1024) → renormalise to norm out_gain=32 per segment (masked)`.

- Language conditioning is a **low-rank FiLM already in production**:
  `LowRankLanguageFiLM` (lines 148–161), rank 16: `γ,β = w(lang) @ basis_{γ,β}`,
  `w(null)=0` structurally, 40% language dropout in training. Any FiLM-by-modifier
  proposal (§3b) is therefore a reuse of an existing pattern, applied at segment
  level instead of utterance level.
- `ContextBlock`s (lines 131–145) are depthwise ConvNeXt over the segment
  sequence (kernels 3 and 5, symmetric padding → **non-causal across segments**:
  a segment's composed vector is mixed with both neighbours before the backbone),
  then pointwise GELU MLP 256→512→256.
- The final renormalisation to a fixed norm is the zero-sum geometry of PLAN
  §13.1.2/D2: as modifier strength grows the base share falls (0.65 at 1.25×,
  0.44 at 2× in C1), contributing to the strength->1 cliff.

### 1.4 Where composed embeddings enter the causal stream

`upbn/objective3.py`: `native_loss3` computes `text_emb = enc(batch["pack"])`
(line ~146) and `assemble(fl, history, text_emb, …)` splices text tokens as the
prefix before audio history; `_backbone_z` (lines 88–94) runs the Pocket
flow-LM transformer and gathers audio-frame states after the prefix. The stock
text conditioner is bypassed (`fl.conditioner.embed.weight.requires_grad_(False)`,
`upbn/acquire3.py:192`, comment "bypassed by the encoder"). So each segment is
**one prefix token** at d_model=1024; the backbone's causal attention over
(prefix + audio) is where a composed vector must be *used* compositionally —
the encoder only guarantees a well-formed input vector. This is PLAN's D1
diagnosis (§13.2): nothing in the flow loss rewards factorised use of it.

### 1.5 Checkpoint compatibility surface

Checkpoints (`upbn/acquire3.py:735-737` save; `460-469` load): payload keys
`model`, `cpe` (= encoder `state_dict()`), `cpe_config` (= `cfg.to_json()`), `ema`
(keys `model.<name>` / `cpe.<name>`), `optimizer`, sampler/RNG/config. Loading is
**strict**: `build_encoder` does `load_state_dict(state, strict=True)`
(`encoder.py:475-479`), model likewise (`acquire3.py:496`), and
`EncoderConfig.from_json` rejects any `encoder_schema != "upbn/1"` (lines
120–124). Consequences for a composer change:

| change | touched keys (encoder namespace; checkpoint adds `cpe.` in EMA) | load consequence |
|---|---|---|
| add residual pathway (FiLM-modifier / bilinear / MLP), zero-init output | new keys only, e.g. `comp_v.weight`, `comp_e`, `comp_u.weight` | strict load fails on unexpected keys → needs partial-load path; backbone `model.*` unaffected |
| widen `interaction_rank` (matched control) | shapes of `inter_in.weight` (32,129), `inter_out.weight` (256,32) | shape mismatch → partial copy (keep first 32 rows/cols) |
| change `additive.weight` (256,96), `modifier` (33,256), `mod_gate.*` | core composition weights | incompatible unless copied exactly; any width change to d_enc (256) breaks `front_norm`, `lang_film.*`, `ctx_blocks.*`, `out_proj.*` too |
| factorised blocks (§3e) | `additive.weight` becomes block-diagonal; possibly `out_proj` | partial-copy at best; treat as new encoder behind same backbone |

Precedent for safe partial load exists: the typed-boundary expansion copies the
base-width arm and zero-pads only the new input columns of `additive.weight` /
`inter_in.weight` (`encoder.py:225-252`). A composer must follow the same pattern
and add a regression test: **at init, composed output bit-identical to parent**
(zero-init output layer), for random feature assignments including unattested
combinations. Parameter counts at d_enc=256, boundary none, 2 languages
(constructed locally): hybrid_v3 total 856,211 — front (additive 24,576 +
modifier 8,448 + gate 8,481 + inter 12,352 + scale 1) = 53,858; context blocks
≈527k and `out_proj` 263,168 dominate. Typed mode total 857,651.

Serving-cost note (argument, not measured): the composer runs once per segment
when the text prefix is encoded (~10–50 segments/utterance), not per audio
frame; the 24-layer backbone per frame dominates. Any front-end variant in §3
is <1% of encoder FLOPs. Serving cost should not drive this choice; backbone-side
conditioning (PLAN I8, §3e note) would be a different, expensive change.

---

## 2. Compositionality evidence: measured vs hypothesis

| claim | status | evidence |
|---|---|---|
| Both encoders are near-additive maps of articulatory features; one-feature neighbours well separated (cos 0.79 hybrid output) | MEASURED (weights, 2 parents) | PLAN §13.1.1–13.1.2, §13.6; FINDINGS identifiability table |
| Held-out zˤ (never trained) is marked and keeps base z in most seeds: hybrid recall 0.73/0.71/0.81, twin FA ≤0.08; hybrid−flat +0.53..+0.62 (3 seeds, 1 parent); replicated on 2nd parent (0.78) | MEASURED (marking-level probe; validity limited: marking ≠ identity) | FINDINGS C1 rows; ATLAS §2 (g)=PARTIAL, seed 2 joint = flat level |
| Modifier is causally necessary/sufficient for the marking (ablation 0.73→0.07; lane-zero 0.09; plain-z injection +0.45) | MEASURED | FINDINGS C1 causal rows |
| Dose response: following-vowel cue graded, saturates ≤1.0×; consonant cue cliffs 1→1.25× (decoded-as-z 110–117 → 24–96/150), sibilance erodes; voicing unchanged. Trained host ðˤ shows no cliff. Real zˤ consonant shift −178 Hz vs model −427..−954 Hz | MEASURED on existing audio (exploratory signal measures) | PLAN §13.6 dose/locus tables; §13.7 host-specificity |
| Cliff cause: backbone confound (emphatic seen only on non-sibilants, 65% ðˤ) primary; fixed-norm dilution amplifier. Encoder input identical across seeds (cos 0.97–1.00 per host) while acoustics differ 2–4× | MEASURED inputs + acoustics; causal attribution is the investigators' joint conclusion, geodesic separator test designed but (in these records) not yet run | PLAN §13.7 |
| sˤ held-out composition (hybrid−flat +0.10 [−0.06,0.27], single holdout) | INCONCLUSIVE (neither difference nor equivalence); probe later failed real-speech calibration | FINDINGS; ATLAS §2 |
| Core-lane composition: held-out q realised as k (0.05 vs 0.78 seen) | NEGATIVE for that form — but q's uvular place had **no trained host**, so it tests extrapolation to an unseen feature *value*, not composition of trained values | FINDINGS core-lane row; PLAN §13.1.3 correction, §6.2 |
| ka (Georgian) ejective acquisition on trained hosts pʼ/kʼ: D1000 recall lab .625 (10/16), vel .500 (7/14); Δ-vs-FS0 points +.437/+.429; parent velar ASP-FA .508 collapses ≤.08 with donor, stays .35–.43 under FS0 | MEASURED at point level; **CI-lo leg NOT established** (n=14–16/place, no cluster bootstrap); Manski worst-case Δ bounds include zero at s=1 | `KA_DOSE_READOUT_V1.md`; `COMPOSITIONAL_DESIGN.md` §0/App.A |
| ka ejective **composition onto a never-trained host** (H3) | **NOT TESTED** — lab+vel both trained in the screen; LOHO-vel arm designed (§3.2 of COMPOSITIONAL_DESIGN), not run. H2 (held-out contexts) also untested; H4 (cheaper later acquisition) untested | COMPOSITIONAL_DESIGN §1 |
| Hull exposure for ejectives before ka: affricates only, 73 tokens; stop ejectives effectively absent. G1 hull: 70 bases, ~70 (base,modifier) combos, 12 modifier names | VERIFIED counts | ATLAS §1 |
| Pair/triple coverage predicts composition (every feature-value pair seen together on ≥2 hosts) | HYPOTHESIS (necessary condition at most); pair-cover criterion proposed §13.8, predictions registered for ZS1 | PLAN §13.8; FINDINGS hypotheses |
| "Additive encoder is insufficient for composition" | **HYPOTHESIS, not measured.** Measured facts point the other way for the encoder itself: near-additive map, well-formed held-out inputs, seed-identical inputs with divergent acoustics. The deficit is demonstrated in backbone use + data design + norm geometry | PLAN §13.1–13.7, §13.15 ranking (interface-normalisation first; multiplicative modifiers "rejected for the interface" there — a scoping decision, not a falsification) |

Track C/C1 in one line: a **spreading** modifier (pharyngealisation, realised
largely on the following vowel) transfers to an unseen host under the hybrid
encoder, with base erosion that grows with strength and varies by seed. No
record shows composition for a feature realised *inside* a fast segment
(stop voicing/place, ejective laryngeal timing) — ka H3 is exactly that open
test, and the 12.5 fps codec (1–2 frames per stop) is a standing confound
(PLAN D3, §13.4 stage 0.2: is the codec latent even additive per feature?).

---

## 3. Minimal alternatives

Costs at current inventory: d_enc=256, n_mod=33, feature_dim=129 (134 typed),
interaction_rank=32. "Composer" = replacement/augmentation of `front()` only;
backbone untouched unless stated.

**(a) Additive baseline (current).** `core + mod_scale·(gate⊙m)@modifier +
inter(x)`, inter zero-init + dropout. Params: front 53,858 of 856,211 encoder.
Expressivity: modifier effect is a host-independent direction (scalar gate
only); cross terms only via the rank-32 residual (measured 4% of core —
capacity present, apparently unused). Identifiability: high — direction shared
across hosts by construction. Checkpoint: full strict compatibility (it is the
parent). Overfit risk: lowest; its failure mode is under-expression, observed
as backbone-side snapping/erosion, not encoder memorisation.

**(b) FiLM conditioning by modifier.** Modifier embedding generates per-coordinate
gain/bias on the core: `h = core⊙(1+γ(m)) + β(m)`, low-rank as in existing
language FiLM: table 33×16=528 + bases 2·16·256=8,192 ≈ **8,720** (replaces or
supplements the 8,448 modifier table). Expressivity: host-dependent *scaling*
along learned coordinates (formant-like shifts are roughly this), no rotation
across coordinates unless γ/β go through a mixing basis. Identifiability:
medium — γ basis shares rotation symmetry with the core map. Zero-init β bases
→ starts exactly additive. Overfit: moderate; γ can quietly encode "host class"
through core coordinates. Natural multi-modifier form: γ/β of summed embeddings
(additive in mods) or sequential application (product of gains — gives pairwise
interaction for free).

**(c) Low-rank bilinear host×modifier (prototype choice).**
`Δ = U((V·core)⊙E[m])`, r=16: V 256×16=4,096 + U 16×256=4,096 + E 33×16=528 =
**8,720** (+1.0% of encoder; r=32 → 17,408). Expressivity: each modifier is a
shared low-rank operator on the core — rotation+scaling in an r-dim subspace,
host-dependent by construction, zero-init U starts additive. Identifiability:
medium-high — the operator is shared across hosts (cannot memorise a combo
without using it on other hosts), up to V/E/U scale symmetries. Overfit: the
real risk, quantified in §4 — unregularised it memorises seen combos; needs the
encoder's existing discipline (zero-init + per-segment dropout on the residual,
as `interaction_dropout=0.3` already does for `inter`). Multi-modifier:
`E[agg]=Σ E[m_k]` keeps it additive across mods; pairwise mod×mod needs an
extra quadratic term in `E[agg]` (cheap at r=16: 256 params + projection).

**(d) Small shared residual composer MLP.** `Δ = MLP([core; Σ gate_k·mod_k])`
512→64→256 ≈ **49k** params (512→32→256 ≈ 25k). Expressivity: universal —
contains (a)–(c) approximately. Identifiability: **low** — core identifies the
host, so the MLP can become a combo lookup; this is the same trap as widening
`inter` (which is already an MLP on raw x, 12,352 params, and learned only 4%).
Overfit risk highest at current scales (~100 segment types in hull, most
modifier×host cells empty — ATLAS §1: 0 of 113 G1 types are valid held-out
consonant cells). Checkpoint: new keys, partial-load, zero-init last layer.

**(e) Factorised articulatory representation (disjoint blocks).** Split d_enc
into per-axis blocks (place / manner / laryngeal / secondary / vowel-quality /
tone / prosody), each axis mapped only into its block (direct sum, PLAN §13.15
owner condition: separation must survive to backbone input — block-diagonal
projection, no whole-vector LayerNorm after, per-block norms). Params ≈ same
additive count or less (block-diagonal `additive` 96→256 full is 24,576;
block-diagonal with matching in/out splits is strictly fewer). Expressivity at
the encoder: additive *within* blocks, no cross-axis terms at all — deliberately;
cross-axis composition is pushed to the backbone, which then cannot dilute one
axis with another's norm (fixes D2 zero-sum). Identifiability: highest by
construction, *provided* everything downstream of the group maps is block-wise
and verified bit-wise (PLAN §13.15 test). Checkpoint: **incompatible-ish** —
`additive.weight` shape/meaning changes; needs the typed-expansion copy pattern
or a fresh encoder under the same backbone (backbone loads strict, encoder
partial). This is the PLAN-ranked interface fix (§13.15 #1), orthogonal to
(b)/(c): (e) decides *where* axes live, (c) decides *how* a modifier acts.

**(f) Multi-modifier interaction handling.** Current: strictly Σ_k (linear).
Segments can carry several modifiers (e.g. labialised+ejective), and phonetically
interactions are real (aspiration×ejection are mutually exclusive laryngeal
settings on the same gesture; length×gemination pooled in hull counts).
Options ranked by cost: sequential FiLM (b) — interactions free; bilinear (c)
with summed embeddings — additive across mods unless a quadratic-in-agg term is
added; explicit pairwise tables — 33·32/2 × r, only identifiable if ≤33×32/2
pairs actually occur in training data (they mostly do not: hull modifier mass is
concentrated in `long` 41k, `nasalized` 7k, `aspirated` 3.8k tokens, ATLAS §1).
Any (f) claim needs a data census first; at current scales treat pairwise terms
as unidentifiable and prefer the sequential/summed-embedding forms.

| option | added params @256 | starts = parent? | host-dependence | identifiability | main risk |
|---|---|---|---|---|---|
| (a) current | 0 (front 53,858) | — | scalar gate only | high | backbone snapping (measured) |
| (b) FiLM-mod | ~8,720 (r16) | yes, zero-init β | per-coordinate gain | medium | gain basis encodes host class |
| (c) bilinear r16 | 8,720 | yes, zero-init U | low-rank operator/core | med-high | combo memorisation w/o dropout (§4) |
| (d) residual MLP | ~25–49k | yes, zero-init out | arbitrary | low | lookup-table composer |
| (e) disjoint blocks | ≤0 (fewer) | no (new interface) | none at encoder | highest* | backbone re-entangles at input proj; bigger change |
| (f) multi-mod terms | 0–few k (factored) | yes | mod×mod | low at current data | fitting empty cells |

*provided the §13.15 block-wise verification is implemented.

**Why (c) for the prototype:** it is the smallest change that adds the one
capability (a) lacks — a modifier effect that *varies with the host* in a shared,
low-rank way, which is the shape of the measured zˤ failure (non-sibilant
consonant shift applied to a sibilant) — at 1% param cost, zero-init to the
parent function, reusing the encoder's existing dropout discipline. It is not
the PLAN §13.15 first-ranked interface (that is (e)); (c) and (e) compose and
are not rivals. FiLM (b) is the close second and the natural fallback if (c)
fails its falsifier.

---

## 4. Synthetic prototype (`composer_prototype.py`)

Design: miniature of `front()` — learned host embeddings (20 hosts × 32-D,
norm 3.0) + modifier vectors (6 × 32-D, norm 2.0). Additive model adds a
matched-parameter **additive** extra pathway `Ua(Ha[host]+Ea[mod])` (r=10) so
any win is attributable to the host×modifier product, not parameter count:
additive 1,412 params vs bilinear 1,392 (additive has *more*). Bilinear:
`U((V·core)⊙E[mod])`, r=8, U zero-init (starts exactly additive, like
`inter_out`). Split is compositional: 3 hosts held out per modifier (18/120
combos), every host and modifier seen with other partners. Train targets carry
N(0,0.02) noise; test clean. 4,000 full-batch Adam steps, 5 replicates
(GT seed × init seed paired across models). Regimes differ only in ground truth:

- **A** `y = h + m` — additive exactly correct.
- **B** `y = h + m + U_t((V_t h)⊙E_t[m])`, interaction mean norm 1.2 — bilinear family.
- **C** `y = h + m + tanh(hW_t)@S_t[m]`, interaction norm 1.2 — generic nonlinear, **not** in bilinear family.

Verbatim output of the delivered run (`python3 reviews/20261228_archwindow/composer_prototype.py`, 45.6 s):

```
params: additive=1412  bilinear=1392  (additive has 20 more)
== A_additive (mean inter norm=0.00) ==
  additive  heldout relMSE 0.0003 +- 0.0000 | cos 0.9998 | train relMSE 0.0003
  bilinear  heldout relMSE 0.0212 +- 0.0165 | cos 0.9899 | train relMSE 0.0003
== B_bilinear (mean inter norm=1.20) ==
  additive  heldout relMSE 0.1616 +- 0.0222 | cos 0.9165 | train relMSE 0.0882
  bilinear  heldout relMSE 0.0007 +- 0.0001 | cos 0.9997 | train relMSE 0.0004
== C_generic_nonlinear (mean inter norm=1.20) ==
  additive  heldout relMSE 0.1378 +- 0.0097 | cos 0.9316 | train relMSE 0.0797
  bilinear  heldout relMSE 0.2034 +- 0.0655 | cos 0.9180 | train relMSE 0.0369
```

Reading, honestly:

1. **B is decisive but partly by construction** (GT is in the bilinear family):
   held-out relMSE 0.0007 vs 0.1616 at matched params. It proves the mechanism
   can represent and *generalise* host-dependent modifier effects from seen
   combos alone — the exact capability in question — nothing more.
2. **A: unregularised bilinear loses in relative terms** (0.0212 vs 0.0003,
   cos 0.990 vs 1.000) while fitting train equally well — it spends the
   interaction term on seen combos. Absolute error is still small, but by the
   "must not lose there by much" criterion the delivered (unregularised)
   variant is **not** satisfactory. See the sweep note below.
3. **C is the warning**: bilinear fits train far better (0.037 vs 0.080) yet is
   *worse* on held-out combos (0.203 vs 0.138) — textbook interaction-term
   memorisation when the true interaction is outside the family. This is the
   same signature as the real `inter` residual being free to hide host-specific
   memorisation (`COMPOSITIONAL_DESIGN.md` §2.3.2 anticipates exactly this).

Exploratory sweep (this session, inline code, 3 replicates, **not** in the
delivered script — treat as unverified-as-deliverable): adding per-sample
dropout p=0.3 on the extra/interaction term of *both* models (mirroring
`interaction_dropout`, `encoder.py:449-451`) gives A: add 0.0004 / bil 0.0012;
B: 0.1552 / 0.0108; C: 0.1374 / **0.1151** (bilinear now wins C too). Weight
decay 1e-3 on the extra pathway alone: A tie 0.0003/0.0003; B 0.0267; C 0.1103.
Stronger (wd 3e-3 + dropout) switches the interaction off (B bil 0.1181).
Conclusion: **regularisation of the composer residual toward additive is
load-bearing**, and any LAN implementation must include it (dropout ≤0.3) plus
the init-identity test. Also note the prototype's hosts are embedding IDs; the
real encoder's hosts are feature vectors, so an unseen real segment is an unseen
*feature combination* through a shared linear map — the real additive core
generalises over hosts more cheaply than this miniature suggests. The prototype
isolates the composer term; it does not simulate the backbone, codec, or data
confounds that PLAN §13.7 identifies as primary.

---

## 5. Recommended LAN experiment (not queued; needs review + owner GO)

**Question.** On a fast-segment laryngeal modifier with a never-trained host,
does a zero-init bilinear composer (c) beat a parameter-matched additive control
on held-out-host realisation with base identity intact?

**Design** (reuses the reviewed ka LOHO template, `COMPOSITIONAL_DESIGN.md`
§3.2/§4 verbatim where possible):

- Parent: D3a@3000 seed 23 EMA (the ka screen's parent; SHA re-hashed on worker,
  symmetric deployment verified). Backbone loads strict; encoder partial-loads:
  all existing `cpe.*` keys copied, new composer keys zero-init. Gate: composer
  arm output bit-identical to parent at init on a fixed text battery (incl.
  unattested combos) — training does not start until this passes.
- Arms (same parent, recipe, seed, donor slice, steps):
  1. **Control (matched):** current hybrid_v3 with `interaction_rank` widened
     32→54 (+≈8,480 params in the existing residual — the additive family's own
     nonlinear channel spends the same budget as the composer).
  2. **Composer:** hybrid_v3 + bilinear residual r=16 on (core × modifier agg),
     +8,720 params, U zero-init, residual dropout 0.3 (config
     `interaction_dropout` semantics), multi-modifier via summed E.
  3. Parent zero-shot + FS0 (replay-only) as existing references (no new train).
- Donor slice: ka rows with pʼ/tʼ/t͡sʼ/t͡ʃʼ ejectives, **every row containing kʼ
  excluded** (row-level, `apply_compositional_holdout` semantics). Recipe:
  `acquire3` joint scope, donor-share 0.25, twin-weight 0, constant LR,
  flow-batch-multiplier 4, saves 100/250/500/1000 steps (common contract,
  COMPOSITIONAL_DESIGN §3). 1 seed first; second seed only on pass.
- Measurer-gated legs (all required, claim ceiling = marking-level):
  - *Licence:* trained places (pʼ) pass the H1 gate form in the composer arm
    (else INCONCLUSIVE for transfer, not negative).
  - *Primary:* held-out kʼ passes the same form — recall_EJ ≥.40 OR
    Δ-vs-FS0 ≥+.30 with CI-lo ≥+.20 (paired sentence-cluster bootstrap ≥10k,
    per-token dump retrofit is a Stage-0 prerequisite), FA_RTASP ≤.05 pt
    (CI-up ≤.15), FA_TTSplain ≤.10, AUC ≥.85; worst-neighbour margin >0 vs
    plain twin kʰ **and** vs affricate template tʃʼ; coverage + Manski bounds
    reported beside every rate. Panels sized ≥40 aligned EJ tokens/place
    (Stage-0 power computation; if ka dev cannot supply them, do not queue).
  - *Causal:* IPA-toggle battery (kʼ↔kʰ identity, wrong-modifier kʷ/kː,
    distant-span insertion) on ≥2 prompt voices; retention dual-bulk + EOS
    guardrail diagnostics at each dose (AR legs mandatory — AR degraded
    dose-monotonically in the ka screen).
  - *Comparison:* primary verdict is composer − matched-control on held-out
    kʼ (recall − FA), paired CI — not vs parent alone.
- **Falsifiers.** (i) Composer ≤ control on held-out kʼ (CI includes ≤0) with
  trained-place licence passing → bilinear composer rejected for this form;
  fallback is FiLM (b) under the same protocol, once. (ii) Both arms pass
  trained places and fail held-out kʼ → encoder composer is not the limiting
  factor (consistent with §13.7); stop encoder-composer line, next lever is
  backbone-side (I9-bal balanced hosts / §13.15 interface (e)), not a bigger
  composer. (iii) Composer improves seen-fit only → memorisation signature
  (prototype regime C); reject regardless of held-out point estimates.
- **Cost from prior arms:** COMPOSITIONAL_DESIGN §7 calibrates 1000-step ka arm
  at ~1.3 GPU-h train + generations. Two arms + toggle/generation readouts ≈
  **3–4 GPU-h for the 1-seed pair**; conditional second-seed replication
  +≈3 GPU-h. Stage-0 CPU prerequisites (per-token dump + bootstrap on existing
  wavs, panel sizing, init-identity test + partial-load implementation and
  independent review per `docs/REVIEW_POLICY.md`) = 0 GPU-h but block queueing.

---

## 6. NOT verified

- Actual checkpoint `state_dict` key names/shapes/SHAs on either worker — §1.5
  names come from `UPBEncoder.__init__` construction on this Mac; no checkpoint
  file exists locally. GLAN-side enumeration + SHA receipts required.
- No GPU/DGX run of anything in §5; GPU-h figures are transplanted from
  COMPOSITIONAL_DESIGN's D3a-calibrated estimates, not measured for these arms.
- The §4 regularisation sweep (dropout/wd) was run inline, 3 replicates, and is
  **not** in the delivered `composer_prototype.py`; only the unregularised
  5-replicate numbers are quoted from the script + its JSON. Re-running the
  sweep as a script option is owed before citing it as a result.
- Prototype regimes are synthetic ground truths chosen by the author; regime B
  is in-family for the alternative (stated wherever quoted). No backbone, codec
  frame-rate, alignment, or real-data confound is simulated.
- Serving-cost claim (§1.5) is a FLOP/placement argument; no timing was measured.
- Multi-modifier interaction (§3f) is analysed, not prototyped.
- ka H3/H2/H4, the §13.7 geodesic separator test, and the §13.8 pair-coverage
  predictions remain unrun in the records read; D3a@3000 as "current parent"
  follows COMPOSITIONAL_DESIGN's common contract — coordinator to confirm
  against live STATE/registry on LAN (STATE.md head is dated 2026-12-15 with a
  2026-12-27 Mac-window note; promoted-parent currency was not re-verified here).
- Whether the deployed hybrid checkpoints' `inter` residual carries the trained
  modifier effect host-by-host (COMPOSITIONAL_DESIGN §2.3.2 genealogy) — needs
  worker weights; it would sharpen §5's prior but does not change the design.

## Amendment 2026-12-28 (Neon High — bilinear LAN proposal DROPPED)

Neon verdict Q1: DROP the bilinear-composer LAN experiment. Accepted
grounds: (1) Regime A held-out blowups (rep1 0.0436, >40× noise floor)
show unregularized bilinear gauge instability even when truth is
additive; Regime C (generic structured nonlinearity — the realistic
phonetic prior) loses to additive. Bilinear wins only when truth is
exactly bilinear-family, for which there is no UPB evidence. (2) The
prototype miniature omits the real front-end's `mod_gate` and `inter`
MLP+dropout (C2) — it discriminates the math, not the deployed map.
(3) Zero-init *replacement* transplant breaks step-0 identity on
trained parents (C3); augment-only is a different, confounded form.
Surviving hypothesis: the existing gated-additive + `inter` MLP is
the L2 form (see PLASTICITY_DESIGN). Reopening condition (0 GPU-h):
real-data LOCO residual audit on cached multi-modifier features
(≥3 modifiers, real phonetics_v2 vectors): additive vs mod_gate vs
inter-MLP(dropout) vs regularized bilinear; bilinear reopens only if
it beats inter-MLP by ≥15% relative LOCO MSE without regressing
additive-only pairs. §5's matched-pair GPU experiment is NOT queued.
