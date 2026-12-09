# Smoke notes (CPU, scratch base sum11_w2 = 03078725, 24 target + 16 replay rows, 2 steps)
- test_pcgrad.py: 6 synthetic fixtures PASS (opposing / agreeing / orthogonal donors, global dot over tensor lists,
  single donor, inputs untouched).
- v1 dry runs FAILED: a misplaced @torch.no_grad() (inherited from the z_of decorator) made the group losses
  non-differentiable. Fixed. Logs: smoke/bc_dry_pcgrad_v1_nograd_bug.log.
- v2 dry runs FAILED: one shared forward with per-group autograd.grad(retain_graph=True) is impossible because the
  pocket LSD flow loss uses RunOnlyInputGrad, whose backward frees its inner graph. Fixed by one forward per row group
  (normalised by the full-batch denominators). Logs: smoke/bc_dry_pcgrad_v2_sharedgraph.log.
- v3 (current code): pcgrad / ordinary / normmatch dry runs PASS (rows, 10,394,624 trainables, step-0 parity 0.0,
  restoration PASS). With the real plan the first 24 target rows are all Tamil, so ordinary and pcgrad are numerically
  identical step by step (same RNG stream; group losses 0.0876 / 0.1903 and update norms 9.83e-4 / 1.488e-3 in both)
  and the normmatch scale is 1.000 exactly.
- Mixed-donor dry run (smoke-only plan with ta / kab interleaved, smoke/bc_mixplan_SMOKE_ONLY_plan.json): three groups,
  donor cosines +.058 and +.025 (no projection fired in 2 steps). The in-model projection branch is therefore covered
  only by the fixtures; the near-zero cosines also flag a "projection inactive" risk, which the PREREG reports.
- Parent trainer dry run on the same rows: restoration PASS (reference).
