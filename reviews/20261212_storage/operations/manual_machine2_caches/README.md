# Machine 2: rebuildable directories and verified staging copies removed, 2026-12-12 09:23-09:25 UTC

**Free space measured: 684.6 GiB before, 731.8 GiB after (+47.1 GiB).**

| removed | entries | GiB gained | verification before removal |
|---|---|---|---|
| install-test download cache of 20 November (`f2-setup-test/hf/hub`) | 246 | 13.3 | 5 public repositories; each cached revision still served by the hub (HTTP 200); every blob equal to its content hash; no environment, link, script, unit or queue entry points into it |
| install-test virtual environment (`f3-setup-test/f3-venv`) | 35,091 | 5.9 | base interpreter is the system one; rebuilt by the setup script (its log is kept); no dependency |
| fresh-install download cache of 21 November (`fresh_w001/hf/hub`) | 873 | 12.5 | as the first |
| fresh-install virtual environment (`fresh_w001/f3-venv`) | 5,495 | 0.3 | as the second |
| dry-run copy of 2 November (`fv21dry`): files byte-identical to the live file at the mapped path | 58,153 | 15.2 | sha256 of the copy and of the live file equal, different inodes; both hashes recorded |

Kept: the logs, traces, demos and repository clone of the install tests; the 10 small manifests of `fv21dry` that
have no identical live counterpart; `itsnap` whole (the only copy on the machine of an Italian training mix of 30
October, 27 GiB, part of it not rebuildable from public sources).

Procedure: `../../manual/remove_tree.py`, `../../manual/remove_verified_copies.py`. The per-file manifests stay on
the machine (`~/storage_audit_20261212/manual_caches/`); their sha256:

```
d274af25a0074d06252b44a70ade784c5abc44bbe65e56efeb9ed15aa478e688  f2_setup_test_hf_hub.jsonl
2f7dc7988e270fdc7b2cf3ef66d848ee8a5ca3308dd6eafb48ea2fa6350a36d9  f3_setup_test_venv.jsonl
c6751c46e1443a54b56228f00c0c5b26d9fe0124ad9a10bc637bb3e10565d1cd  fresh_w001_hf_hub.jsonl
545f668087106469918b93dc31ed9896ffe0b8fe61d85ec7d393ed7197fcfb1f  fresh_w001_venv.jsonl
e3a260f118f7160c782022d786a529fc486abb2aae431c6a93b26cb171fdf368  fv21dry_copies.jsonl
```
