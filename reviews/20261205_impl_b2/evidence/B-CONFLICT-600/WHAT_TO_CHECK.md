# B-CONFLICT-600: what to check (one page)

Goal: an ordinary vs PCGrad (donor-only projection) vs update-norm-matched comparison of 600-step consolidation from
sum11 on the B30U carrier / replay plan. Please review for correctness and for confounds between arms. Files:
`code/train_r1_twin_pcgrad.py` (new trainer; `code/DIFF_vs_parent.patch` against `code/train_r1_twin.py`, the parent
trainer that produced B30U-S), `code/test_pcgrad.py`, `code/bc_train.sh` (GPU job), `code/w2_head.sh`,
`PREREG_BCONFLICT.md`, `smoke/` (fixture output, dry runs of all three modes, the two earlier failed dry runs),
`REQUIRES_BC`, `EXPECT_*.json`.

1. **Loss decomposition.** Each row group (ta, kab, replay) is one forward on its sub-batch, normalised by the FULL
   minibatch frame count (flow) and shifted-mask count (EOS); twin hinge split by row (kab only). Is
   Σ_g L_g exactly the parent's batch loss form? Does padding inside a sub-batch change any row's loss relative to the
   full batch (variable text-prefix lengths, causal masks, EOS target frame)? Any term silently dropped (w_preserve is
   refused; drift is logging only)?
2. **RNG / matching.** The python minibatch RNG is untouched (same draws as the parent). Torch RNG: per-group forwards
   consume noise / t / CFG-dropout draws in a fixed group order (sorted names) in every mode, so the three arms see the
   same stream. Is anything mode-dependent before the gradient is formed? (The parent single-forward run B30U-S has
   different draws: it is a reference, not the ordinary arm.)
3. **PCGrad.** `pcgrad_combine`: global dot over all trainables (LoRA factors + text table), fixed sorted order,
   projection against the other donor's ORIGINAL gradient, replay never projected. Correct w.r.t. Yu et al. 2020 for two
   tasks? Should the text table be excluded from the dot product (sparse rows per language)?
4. **Equal gradient evaluations.** All modes call autograd.grad once per present group; ordinary sums them. Any path
   where one mode does more or less work, or where clipping (clip_grad_norm_ 1.0 on the combined gradient) interacts
   differently with the projection?
5. **Norm-matched control.** normmatch rescales the realised parameter update u_t (post-AdamW) to PCG's recorded
   ‖u_t‖ per step, while AdamW state follows the ordinary gradient. Is this the right control for "update-norm matched",
   and is the rescale applied to exactly the trainables (and nothing else)? Steps where PCG had no projection: scale ≈ 1?
6. **Group gradients with allow_unused.** A group can miss some parameters (e.g. table rows); zeros are used. Fine?
7. **Diagnostics.** grad_log.jsonl: group loss, per-row flow mean, gradient norms, donor cosine, projected flag,
   combined norm, update norm, normmatch scale. Enough to report "loss split by donor and replay" and conflict frequency?
8. **Decision rule.** PREREG: lost-cell gain PCG − ORD ≥ .10 with lower > 0 in both denominators, PCG − NMO lower > 0,
   no v2 material loss, triage net harm lower ≤ .05; "projection inactive" if < 5 % of steps have cos < 0. Is this rule
   adequate given the underpowered dev Tamil cells (DEV_POWER: P(NI | Δ = 0) .12–.55) and the reused DEVX panel?
9. **Export / serving.** Export = sum11 + trainer delta vs immutable Mixed23 with parity ≤ 1e-5; renders via the unchanged
   wk_gen.py; 36-clip bitwise control tie. Anything missing for serving parity through natural EOS?
10. **Smoke evidence.** Two bugs were found by the CPU dry runs and fixed before this bundle (a misplaced
    `@torch.no_grad()` decorator; shared-graph multi-backward impossible with pocket's RunOnlyInputGrad). Is any other
    path untested (CUDA only, normmatch with a real 600-step reference)?
