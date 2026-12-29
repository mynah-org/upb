# Local-only research artifacts — DGX pull/restore procedure (2026-12-29)

`experiments/`, `reviews/`, `EXPERIMENTS.jsonl`, `EXPERIMENTS.md` are gitignored
local-only artifacts (AGENTS.md). Already-public operational infrastructure moved
to tracked paths: `tools/r9/`, `tools/nc1/`, `tools/prosody/`, `tools/s1/`,
`runtime/cpe/neon_cpe/` keeps only previously approved production code.
The scientific ledger records and all ongoing R&D implementations
(M-R2/C3/R_cap+/G-50Hz/H3, incl. controller/replay/g50_dp/verifier/serving
prototypes and their tests) are local-only under `reviews/`, regardless of
prior commits. Trainer behavior is unchanged (`upbn/` references to old
paths were docstring prose only).

## On a DGX checkout that still tracks the old paths — BEFORE pulling

Pulling the cleanup commit will delete formerly tracked files under
`experiments/` and `reviews/` from the working tree. Back up first:

```
cd <upb checkout>
BK=~/upb-local-backup-$(date +%Y%m%d)
mkdir -p "$BK"
find experiments reviews -type f | wc -l > "$BK/manifest_before.txt" 2>/dev/null || true
tar -cf - experiments reviews EXPERIMENTS.jsonl EXPERIMENTS.md | gzip -1 > "$BK/artifacts.tar.gz"
shasum -a 256 "$BK/artifacts.tar.gz" > "$BK/artifacts.tar.gz.sha256"
# verify: shasum -a 256 -c "$BK/artifacts.tar.gz.sha256"  (adjust embedded path if needed)
```

## Pull and restore continuity

```
git pull
# recreate local continuity symlinks (operational trees now live in tools/):
for sub in r9 nc1 prosody s1; do ln -sfn "../tools/$sub" "experiments/$sub"; done
# verify what survived:
find experiments reviews -type f | wc -l   # reviews/ content intact (untracked files never deleted by pull)
tar -tzf "$BK/artifacts.tar.gz" | wc -l    # compare with backup listing
git status --porcelain -- experiments reviews EXPERIMENTS.jsonl EXPERIMENTS.md  # must be empty (ignored)
```

Notes:
- Deployed `$STAGE` trees are separate checkouts pinned by hash; they are not
  touched by this pull. Redeploy from the new `tools/` paths at the next LAN
  window and record deployed SHA-256 as usual; never update a tree with a
  RUNNING entry.
- If local modifications exist under the old tracked paths, `git pull` may
  refuse — that is the backup working as intended. Resolve after backup.
- Historical commits still contain formerly tracked artifacts; no history
  rewrite was performed.

## Private R&D synchronization to LAN devices (permanent procedure)

Public Git is not the complete source of truth for active R&D. For experimental
work on an authorized worker (DGX1 = UPB only; DGX2 = Pocket Duplex only):

1. **Manifest first (Mac):** build the bundle manifest for exactly the code to
   deploy, e.g.
   `find reviews/20261229_c3 reviews/20261229_arch reviews/20261229_prep reviews/20261229_h3 -name '*.py' -type f | sort | xargs shasum -a 256 > PRIVATE_BUNDLE_MANIFEST.sha256`
   (reference copy: `reviews/20261229_prep/PRIVATE_BUNDLE_MANIFEST.sha256`).
2. **Transfer:** incremental rsync over SSH of only the required files into the
   worker's staging/private tree. **No `--delete` by default.** Never overwrite
   an active training environment or a deployed tree with a RUNNING entry.
3. **Verify (worker):** `sha256sum -c PRIVATE_BUNDLE_MANIFEST.sha256` against the
   transferred tree; any mismatch/missing file = fail closed, do not launch.
4. **Record in the run receipt:** public source revision (`git rev-parse HEAD`),
   bundle digest (sha256 of the manifest), trainer pin hash, worker environment
   fingerprint (interpreter/torch/STIT versions), checkpoint hashes.
5. **Reproducibility:** keep the manifest + receipts in the local dated review
   dir with incremental private backups (Mac:
   `~/source/personal/upb-local-backup-20261229/`). A public commit hash alone
   does not identify a run containing local-only code.

Validation is split: public CI covers stable tracked code from a clean clone;
the private R&D suite (experimental code/fixtures/regressions) runs locally and
on the worker from the synced bundle. Public CI green never implies private
validation green.
