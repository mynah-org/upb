# Pending G2P implementation diff

`g2p-onset-amharic-pending.patch` is the exact Git-generated diff from the
canonical `g2p-tables-relabel` worktree after the bounded SW/AM audit. It is
preserved here because the shared worktree metadata and Git object store are
not writable in the current execution environment.

| field | value |
|---|---|
| worktree | `.work/wt-g2p` |
| parent commit | `ab7f155a0559f554da55158af19ddbf4f0e8a019` |
| patch SHA256 | `77d7707df931feeea97065932695a2db69308dacce521e56a96d43b5acc2c515` |
| tests | `826 passed` (`test_g2p_v2_packs.py`, `test_g2p_versions.py`, `test_phoneme_tts.py`) |
| required next action | apply/commit this patch in the official G2P worktree after narrowly granting write access to its `.git/worktrees/wt-g2p` metadata and shared object store |

No public push or release action is implied. The worktree remains intact for
the narrowly scoped commit operation; no repository copy was created.
