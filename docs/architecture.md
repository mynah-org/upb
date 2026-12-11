# Architecture and phonetic representation

- **Backbone**: Pocket TTS FlowLM, 24 layers, flow matching over codec latents at 12.5 frames per second; a linear
  head `flow_lm.out_eos` (1,025 parameters) on the guidance-combined state decides stopping (served threshold −1;
  a readout at −3 on 2026-12-11 is an exploratory diagnosis, not a new default).
- **Encoder** (`upbn/encoder.py`, class `UPBEncoder`): IPA text → segments (`upbn/phonetics_v2.py`) → per-segment
  vector → layer norm → low-rank language FiLM → two context blocks (kernels 3 and 5, receptive field ±3 segments)
  → projection → L2 norm × gain. It replaces the backbone's text conditioning.
- **Arms** (`cfg.arm`): `atomic_fixed` (embedding row per segment, `<unk>` row for unseen), `flat_v2` (features → MLP),
  `hybrid_v3` and `hybrid_v3_shuffled`.
- **Hybrid front**: `core = additive(x without the modifier lane)`; `gate = sigmoid(mod_gate(core)) * x[modifier lane]`;
  `h = core + mod_scale * (gate @ modifier)`; plus `inter = inter_out(gelu(inter_in(x)))`, dropped per token in
  training (30 %). The modifier rows start at random initialisation and are trained only where a modifier occurs.
- **Schema v3** (`upbn/schema_v3.py`): 129 features in lanes `core`, `modifier`, `tone`, `state`, `unknown`.
  An emphatic differs from its plain twin by one bit (`mod_pharyngealized`); voicing is privative.
- **Shuffled arm**: `cfg.shuffle_map` sends a stress-free segment key to the segment whose TRUE vector is used; a key
  absent from the map keeps its own vector (this is the defect of the historical control: ledger NDR-01).
- **Checkpoints**: one file with `model`, `cpe` (encoder state), `cpe_config`, `ema`, `config`, optimiser state.
  Evaluation reads raw or EMA weights explicitly. A derived checkpoint is a new file with a whole-checkpoint
  equality proof (`experiments/r9/next/derive_*.py`).
- **Languages**: parents on seven languages (cs, en, hi, it, sw, xh, yo); Kabyle is the acquisition language.
