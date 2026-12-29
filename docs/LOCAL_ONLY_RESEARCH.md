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
