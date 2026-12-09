# Earlier proposals (Fable, Neon, Astra, DeepSeek): recovery map for the weekend programme (5 December 2026)

**Sources**
- `IDEA_INVENTORY.md`: the merged audits plus the 4 December update.
- `integration/`: fable_v2, fable_v3, neon_v2, deepseek_v2, agentA_neon_fable, agentB_repr, agentD_artifacts.
- Worker-side folders: `~/upb-independent-reviews/`, `neon-experiments/`, `deepseek-experiments/`, `fable-*`.

"Astra" proposals are not found under that name in these folders. They are carried in the merged audits only.

**Rule:** a negative obtained under a known defect is not a rejection. The known defects are the unguided generic path,
window-of-target prompts, the blind Tamil recogniser, EOS supervision off and defective replay rows.

| Idea (source) | Status before this weekend | Weekend mapping |
|---|---|---|
| Speaker vs language disentanglement (Neon H5 / D4, Fable E6-B, DeepSeek 7.4) | VI-A localised voice prefix layers 6–11. VI-B, A31F and A31 FAIL for the tested configs. A31 lead not replicated. | **A track:** A31 factor isolation (length / position / projection / pooling). Neon **E_lang** (explicit language-realisation embedding with dropout; code exists, never run) is a candidate arm after the isolation screen. |
| Held-out feature composition (DeepSeek E10, Fable E8) | U3; A20 FAIL for the factorised interface; table sub-piece signal. | **A track:** A20P (piece intervention), then A20H (hybrid modifier lane), both branches prepared. |
| Multi-donor same-feature acquisition (Neon D3, DeepSeek E-XFER) | U7G, A10: no host transfer for the tested mixtures. | Not repeated. The pilot's exposure ledger carries it forward. |
| DeepSeek E2 shared-symbol realisation probe + clean K2 | K2C clean ran. U5 design only: it needs a VOT / aspiration measure absent from STIT. | **NOT TESTED.** The missing capability is a calibrated VOT / aspiration STIT component, which the pilot's Hindi aspiration claims also need. CPU work, if time permits; never a gate before calibration. |
| Task-vector merge (DeepSeek E7) | C-MERGE A2 NAIVE_ADDITION_PARTIAL; B25 FAIL (dev, underpowered); DEVX: sum11 close to KC on q / ðˤ. | **B track:** B-LAYER-MERGE (H-layer) and B-CONFLICT-600 (H-conflict), distinct from targeted consolidation (H-target = B30U-S). |
| Init × input 2×2 (Fable E7) | A30 BLOCKED. | **A track:** A30-BRIDGE on both parents. **Reuse DeepSeek `pkgA_interface` / `pkgB_rekey`** (integration/deepseek_v2, agentB_repr) before writing new bridge code. Known failure causes are in `DEEPSEEK_B1_FAILURE_REPORT.md` (ID parity, occupancy audit). |
| Shared-noise minimal-pair batching, KC generalised to every twin (Neon 6.4) | KC validated for h/ħ only. | **B track candidate (H-twin)** after H-layer and H-conflict. **A track:** the voice-twin variant is listed later in the queue. |
| Stage-U phoneme-aware exposure weighting (Fable, DeepSeek E8) | Never replicated (Czech ř). | Related to B30U / B30U-S (carrier upweighting). Report B30U-S as an instance of exposure targeting, with that lineage. |
| Mixed-segmentation migration without a table reset (Fable × Neon, B37 / B39 / B45) | INCONCLUSIVE recovery: B37 stopped, B45 duration blow-up. | **B track:** input to the G2P v2 repair design (118 new tokenizer rows), after G2P-CROSS isolates the cause. |
| Two-branch text guidance on adapted backbones; guidance distillation (Neon U1, Road C) | Not on adapted backbones (Q2). | **A track:** B10-POLICY (guidance factor on B11). |
| Negative / contrastive phonetic CFG (Neon Road A) | Effect sizes on calibrated cells only. | Candidate B10-POLICY level, if the driver allows it without new model code. |
| Causal feature directions / steering (DeepSeek E3, P5C3) | P-DOSE: selective, monotonic response; acoustics INCONCLUSIVE. | No weekend slot. Revisit with a validated acoustic endpoint. |
| Per-head attention alignment as a localiser (Neon, Fable × Neon) | Never validated against forced alignment. | Possible STIT locator component (CPU). Not a gate. |
| Donor set-cover over a three-layer atlas (Neon §9) | Only the label layer existed. | **A track:** pilot sentinel donor selection and exposure ledger. |
| Duration-explicit NAR student, sub-frame conditioning, SAE dictionary, meta-training, REPA / SSL auxiliary, CFG distillation (DeepSeek, Fable, Neon) | Diagnostic-only ideas. | Parked until a cheaper test locates a bottleneck. Quantity ideas wait for a valid length instrument. |
