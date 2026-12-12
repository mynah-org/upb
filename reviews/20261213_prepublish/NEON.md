Confirmed: `END-OF-BUNDLE-MARKER-7Q4` is visible.

Independent review of [prepublish_check.py](tools/release/prepublish_check.py) and [test_prepublish_check.py](tests/test_prepublish_check.py).

---

### Verdict

- **Usable as an ADVISORY check now?** **Only with caveats (manual local pre-flight, NOT via `--install-hook`).** It catches obvious single-line `/home/<name>/`, plain RFC 1918 IPs, common token prefixes, and a subset of banned filenames in the net diff, but it gives **false reassurance** on commit history, renames, binary/archive formats, and `++` diff lines, and its `--install-hook` mode will break normal pushes (new branches, untracked scratch files) while letting dirty commits through.
- **Usable as a BLOCKING gate?** **NO (REJECT / HOLD).** It fails open on committed-then-deleted secrets, dirty `HEAD` masked by a clean working tree, diff-header injection (`++ /dev/null`), renamed/binary/LFS/symlink/submodule artifacts, missing explicit deny lists, and unreadable files; it ignores `pre-push` stdin refs; it has 0% test coverage of `main()` and git integration; and it enforces none of the repository's commit-attribution or release-approval/hash rules.

---

### 1. Check-by-check analysis (matches, false negatives, false positives, unenforced rules)

#### A. `personal-path` ([prepublish_check.py](tools/release/prepublish_check.py#L34-L36), [L55-L59](tools/release/prepublish_check.py#L55-L59))
- **Matches:** `(?<![\w.~-])/(?:home|Users)/([A-Za-z0-9][A-Za-z0-9._-]*)(?=/|\b)` when group 1 (lowercased) is not in `GENERIC_ACCOUNTS`. (Note: `not name.startswith(("$", "<", "{"))` on L57 is dead code because the regex already requires `[A-Za-z0-9]` as the first character.)
- **Concrete false negatives (missed):**
  - **Home path in a JSONL result table:** plain `{"path": "/home/alice/x"}` *is* matched, **but** JSON-escaped slashes `{"path": "\/home\/alice\/x"}` miss; macOS APFS `/System/Volumes/Data/Users/alice/x`, mounted `/mnt/home/alice/x`, `/var/home/alice/x` all miss because the char before `/` is `\w` (blocked by `(?<![\w.~-])`); Windows paths `C:\Users\alice\x` / `C:\\Users\\alice\\x` miss; lowercase `/users/alice/x` (valid on macOS) misses.
  - **User name inside a path / tilde:** `~alice/upb`, `/data/alice/runs/exp1`, `/tmp/alice_eval`, `alice@host:/work` all miss (unless the username is in an active local deny list).
  - **`/home/ubuntu/...`:** `"ubuntu"` is in `GENERIC_ACCOUNTS`, so real paths on Ubuntu/DGX workers using that account pass silently.
- **Concrete false positives:**
  - Web/API/doc paths like `href="/home/index.html"`, `/home/about`, `/home/dashboard` match (`name="index.html"`).
  - Common container/CI homes not in `GENERIC_ACCOUNTS`: `/home/vscode/...`, `/home/node/...`, `/home/jovyan/...`, `/home/ec2-user/...`.

#### B. `private-address` ([prepublish_check.py](tools/release/prepublish_check.py#L37), [L60-L61](tools/release/prepublish_check.py#L60-L61))
- **Matches:** `(?<![0-9.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![0-9.])`.
- **Concrete false negatives (missed):**
  - **IPv4 in prose or DNS suffix:** `"Host is 192.168.1.20."` and `{"host": "10.0.0.5.nip.io"}` are **missed** because the trailing `.` trips `(?![0-9.])`. (Plain `{"ip": "192.168.1.20"}` in JSON *is* matched.)
  - **Non-RFC-1918 addresses & internal hostnames:** Tailscale/CGNAT `100.64.12.34` (`100.64.0.0/10`), link-local/cloud metadata `169.254.169.254`, public static IPs (`34.120.55.12`), IPv6 (`fd00::1234`, `fe80::1`), and internal hostnames (`dgx-01.local`, `worker1.corp.internal`, `box.tail12345.ts.net`, SSH aliases) are **all missed**.
- **Concrete false positives:**
  - `\d{1,3}` does not bound octets to `0..255`: `id 10.999.888.777` matches.
  - 4-part version strings / OIDs starting with `10.`: `version 10.0.1.2` matches.
  - Documentation CIDR examples (`10.0.0.0/8`, `192.168.0.0/16`) match.

#### C. `secret` ([prepublish_check.py](tools/release/prepublish_check.py#L38-L45), [L62-L64](tools/release/prepublish_check.py#L62-L64))
- **Matches:** `hf_`, `\bsk-`, `\bgh[pousr]_` / `github_pat_`, `\bAKIA`, `\bxox[abprs]-`, and `-----BEGIN [A-Z ]*PRIVATE KEY-----`.
- **Concrete false negatives (missed):**
  - **Token split over two lines:** `"hf_AAAA..."\n"BBBB..."` or wrapped YAML/JSON/env values miss completely because `scan_line` is strictly line-by-line.
  - **Private key blocks:** `-----BEGIN PGP PRIVATE KEY BLOCK-----` misses (`BLOCK` comes after `PRIVATE KEY`); `AGE-SECRET-KEY-1...`, PuTTY `PuTTY-User-Key-File-2:`, WireGuard `PrivateKey = ...`, JWK `"d": ...`, and headerless base64 key bodies miss.
  - **`\b` prefix bypass:** `key_sk-<30 chars>`, `my_ghp_<36 chars>`, `aws_AKIA...` miss because `_` is a word char (`\w`).
  - **Missing credential families:** Google/GCP API keys (`AIza...`), AWS secret access keys (40-char) & `ASIA` temporary keys, GitLab `glpat-`, PyPI `pypi-`, npm `npm_`, W&B keys, JWTs (`eyJ...`), URL basic auth (`https://alice:s3cr3t@host/repo.git`), generic `Authorization: Bearer ...` / `password=...`.
- **Concrete false positives:**
  - **`\bsk-[A-Za-z0-9_-]{24,}` matches Slovak (`sk`) experiment/run IDs** (e.g. `sk-phoneme-acquisition-step-8000`) — a direct hazard in a multilingual phonetics repo.

#### D. `denied-word` ([prepublish_check.py](tools/release/prepublish_check.py#L65-L69), [L111-L115](tools/release/prepublish_check.py#L111-L115))
- **Matches:** Case-insensitive literal substring match against lines in `$UPB_PREPUBLISH_DENY` or `~/.config/upb/prepublish_deny.txt`.
- **Concrete false negatives:**
  - Absent by default (silently skips all client/person/company/host checks).
  - Never checked on **filenames/paths** (`scan_name` does not take `deny`) or **commit messages** — `client_acme_notes.pdf` or a commit message naming a client passes.
  - Indented comments (`  # comment`) become deny entries; inline comments (`acme # client`) become `"acme # client"` and never match `"acme"`.
- **Concrete false positives:**
  - Substring match without word boundaries: short names (`dan`, `max`, `art`, `val`, `rob`) match `standard`, `maximum`, `part`, `eval`, `probe`.

#### E. `artifact` and diff/tree handling ([prepublish_check.py](tools/release/prepublish_check.py#L46-L49), [L73-L94](tools/release/prepublish_check.py#L73-L94), [L163-L184](tools/release/prepublish_check.py#L163-L184))
- **Matches:** Exact basename in `ARTIFACT_NAMES`, case-insensitive suffix in `ARTIFACT_SUFFIXES`, or `size > 5 MiB`.
- **Concrete false negatives (missed):**
  - **Double extensions & missing formats:** `dump.tar.gz`, `a.tar.xz`, `a.tar.bz2`, `a.tar.zst` (all end in `.gz`/`.xz`/`.bz2`/`.zst`, not `.tar`), `.parquet`, `.arrow`, `.h5`/`.hdf5`, `.pkl`/`.pickle`, `.m4a`, `.aac`, `.aiff`, `.mp4`, `.sqlite`/`.db`, `.pdf`, `.docx`, `.pfx`/`.jks` — any of these `<= 5 MiB` passes completely unscanned because `git diff` prints `Binary files ... differ` (no `+` lines) and `scan_name` allows the suffix.
  - **Case-sensitive `ARTIFACT_NAMES` & variants:** `.ENV`, `Credentials.json`, `ID_RSA`, `.env.local`, `.env.production`, `.npmrc`, `.pypirc`, `id_ecdsa` all miss.
  - **Diff-parser injection & `++` drop ([L87-L94](tools/release/prepublish_check.py#L87-L94)):**
    - Any file containing the line `++ /dev/null` produces `+` + `++ /dev/null` = `+++ /dev/null` in the diff; L88 sets `path = None` and **stops scanning the rest of that file**.
    - Any file containing `++ b/<allowlisted-path>` hijacks `path` to the allowlisted path for the rest of the file.
    - Any added line starting with `++` (e.g. `++hf_...`, `++count`) becomes `+++...` in the diff and is **silently dropped** by `not line.startswith("+++")` on L92 (also corrupting subsequent line numbers).
  - **Files added then deleted in commit range:** missed completely (see Q2).
  - **Renamed / copied / type-changed files:** `--diff-filter=AM` on L175 omits `R`, `C`, and `T`. Renaming `notes.txt` -> `.env` or `data.txt` -> `weights.pt` bypasses `scan_name` completely.
  - **Submodules (`160000`):** never traversed; `os.path.getsize` returns directory inode size (default mode) or `None` (`--all` mode sees `-`). `.gitmodules` URLs with private hosts/creds are not checked.
  - **Git LFS pointers:** ~130-byte text pointer passes the 5 MiB limit for any unlisted suffix (e.g. `.parquet`, `.tar.gz`), and no check detects `version https://git-lfs.github.com/spec/v1` or `filter=lfs`.
  - **Symlinks pointing outside the repo:** mode `120000` is never checked; relative/external targets like `../../../etc/passwd` or `/data/weights.pt` pass; broken symlinks fail `os.path.exists(p)` on L175 and are silently dropped even if named `.env` or `model.pt`; live symlinks are followed by `os.path.getsize` and untracked `open()`.
  - **Self-weakening allowlist:** a commit can add `{"rule": "secret", "path": "*", "reason": "ok"}` to `config/prepublish_allow.json`, and the tool reads the modified working-tree allowlist and returns `OK`.

#### F. Repository rules silently NOT covered at all
1. **No agent/vendor attribution in commits** (`Co-authored-by:`, commit message bodies, author/committer metadata): never inspected.
2. **Release-policy enforcement** (owner's explicit approval of exact files; release records naming exact files and SHA-256 hashes): not implemented at all.
3. **Commit messages & tags**: never scanned for secrets, hosts, or denied words.

---

### 2. What it reads (working tree vs index vs push range)

- **Default mode ([L173-L184](tools/release/prepublish_check.py#L173-L184)):** runs `git diff --unified=0 --no-color <base>` (which compares `<base>` directly to the **working tree**, ignoring the index and all intermediate commits) **plus** all untracked non-ignored files via `git ls-files --others --exclude-standard`.
- **`--all` mode ([L163-L171](tools/release/prepublish_check.py#L163-L171)):** compares empty tree to **`HEAD` only** (ignores staged changes, working tree, untracked files, and pre-`HEAD` history), while reading `config/prepublish_allow.json` from the working tree.
- **`--install-hook` ([L145](tools/release/prepublish_check.py#L145), [L152-L161](tools/release/prepublish_check.py#L152-L161)):** installs a `pre-push` hook that **ignores git's `pre-push` stdin (`<local_ref> <local_oid> <remote_ref> <remote_oid>`) and remote arguments**.

**Content that WILL be pushed but ESCAPES the check:**
1. **Commit-then-delete in range:** Commit 1 adds `.env` / secret / 50 MiB `.pt`; Commit 2 deletes it. Net diff `base..working_tree` is empty -> exits `0`, and `git push` publishes Commit 1 to history forever.
2. **Dirty `HEAD`, clean working tree:** Commit 1 (`HEAD`) contains a secret or `model.pt`; the user removes/reverts it in the working tree without committing. `git diff base` sees the clean working tree -> exits `0`, while `git push` pushes `HEAD`.
3. **Pushing a different ref or remote:** `git push origin other-branch`, `git push origin v1.0`, or `git push public main` (when `@{upstream}` is `origin/main`) checks the current branch's `@{upstream}..working_tree`, not what is being pushed.
4. **Git config / path quoting:** `diff.mnemonicPrefix=true` changes `b/` to `w/` (breaking path matching and allowlists); `core.quotePath=true` (default) octal-quotes non-ASCII paths so `os.path.exists(p)` returns `False` and drops them from `changed`.

**Content that will NOT be pushed but FAILS / breaks the check:**
1. **Untracked files & unstaged edits:** `git push` does not push untracked files or working-tree edits, yet the `pre-push` hook blocks on them (and `open(p).read()` on L180 loads arbitrarily large untracked binaries into RAM).
2. **New branches / detached `HEAD`:** `git rev-parse --abbrev-ref @{upstream}` fails with exit `2` on every first push of a new branch (`git push -u origin feat`), incentivizing `git push --no-verify`.
3. **Diverged upstream:** `git diff base` is two-dot, so commits on `upstream` not yet pulled into `HEAD` appear reversed as your changes.

---

### 3. Failure handling & denominators

**Paths where errors/edge cases silently end in exit `0` / `OK` (or wrong exit code):**
- **`_sizes()` ([L135-L142](tools/release/prepublish_check.py#L135-L142)):** catches `(CalledProcessError, OSError, ValueError)` and returns `size = None` -> `scan_name` skips the 5 MiB size limit and passes. (Also `rev` parameter is unused dead code.)
- **Unreadable untracked file ([L179-L182](tools/release/prepublish_check.py#L179-L182)):** `except OSError: continue` silently skips unreadable files (e.g. `chmod 0000` or symlink to directory) and can exit `0`.
- **Missing explicit `UPB_PREPUBLISH_DENY` ([L111-L114](tools/release/prepublish_check.py#L111-L114)):** if the user explicitly sets `UPB_PREPUBLISH_DENY=/typo/path`, `os.path.exists` is `False` -> silently returns `()` and exits `0`.
- **Broken symlinks / quoted paths / working-tree-deleted committed files ([L175](tools/release/prepublish_check.py#L175)):** `if os.path.exists(p)` silently drops them.
- **Decoding errors (`errors="replace"` on L132, L180):** UTF-16 files (`.env`, `.csv`, `.json`) are either treated as binary by git (0 lines scanned) or decoded with embedded `\x00` bytes (no regex matches) -> exits `0`.
- **Unknown CLI flags ([L152-L173](tools/release/prepublish_check.py#L152-L173)):** `--base=HEAD~1` (with `=`), `--help`, or typos like `--al` are silently ignored and fall through to default `@{upstream}` scan.
- **Malformed `config/prepublish_allow.json` ([L100-L104](tools/release/prepublish_check.py#L100-L104)):** `{}` silently passes as empty allowlist; `null`, `42`, or non-string `"path": 123` raises unhandled `TypeError` -> exits **`1`** (misreported as "findings") instead of **`2`** ("could not run").
- **Unclosed file handles:** `open(...)` is called without `with` in 4 places (`load_allow`, `load_deny`, `--install-hook`, untracked read).
- **What DOES exit `2` cleanly:** missing `git` (`FileNotFoundError` is `OSError`), bad `--base` ref (`CalledProcessError`), `--base` with missing arg (`IndexError`), invalid JSON (`JSONDecodeError` is `ValueError`), non-UTF-8 deny file (`UnicodeDecodeError` is `ValueError`), and pre-existing different `pre-push` hook.

**Denominators:** **None are reported.** L191 prints only `{len(found)} finding(s)`. It never states commits scanned, files scanned, added lines scanned, binary files skipped, unreadable/unstatable files skipped, findings suppressed by allowlist, or deny-list entry count. An empty/broken scan looks identical to a full scan.

---

### 4. Tests audit ([test_prepublish_check.py](tests/test_prepublish_check.py))

**Mutations that survive all tests:**
1. Replace `main()`, `load_deny()`, `_sizes()`, `_git()`, and `HOOK` with `return 0` -> **100% of tests still pass** (zero coverage of CLI, git, hook, or deny-list loading).
2. Delete `(?![0-9.])` from `PRIVATE_ADDRESS` -> passes (no trailing-digit/dot negative test like `"10.0.0.1.2"`).
3. Restrict `172.(16..31)` to `172.(16|31)` and change `\d{1,3}` to `\d+` -> passes.
4. Delete `github_pat_`, `gh[ousr]_`, `xox[aprs]-`, and non-OPENSSH PEM keys from `SECRETS`; remove `\b` from `AKIA` -> passes.
5. Delete 18 of 21 `ARTIFACT_SUFFIXES` and 5 of 7 `ARTIFACT_NAMES` -> passes.
6. Replace `fnmatch.fnmatch(path, a["path"])` with `path == a["path"]` in `allowed()` -> passes (glob matching is never tested in `allowed()`).
7. Remove `if not allowed(...)` on `names` ([L126](tools/release/prepublish_check.py#L126)) -> passes (artifact allowlisting is never tested).
8. Remove `a.get("rule")`, `a.get("path")`, and `isinstance(a, dict)` checks in `load_allow()` -> passes (only blank `"reason"` is tested).
9. Delete `not name.startswith(("$", "<", "{"))` on L57 -> passes (it is dead code, and `test_generic_and_relative_paths_pass` L30 falsely gives the impression it is being exercised).

**Weak / misleading tests:**
- [test_the_checker_and_this_test_pass_the_check](tests/test_prepublish_check.py#L95-L99) passes `names=[]`, `allow=[]`, `deny=()` and synthesizes a fake diff instead of calling `main()`.
- [test_secrets_are_found_and_never_printed](tests/test_prepublish_check.py#L47-L55) checks `check()` output only, not `main()` stdout/stderr.
- [test_only_added_lines_are_read_with_their_line_numbers](tests/test_prepublish_check.py#L67-L71) tests a tiny synthetic diff and never exercises real `git diff` output, binary files, renames, context lines, or `++` content lines.

**Missing known-answer fixtures:** A real `tmp_path` git repo testing: commit-then-delete; dirty `HEAD` + clean working tree; `pre-push` stdin refs (including new branch & non-HEAD ref); renames (`R`), copies (`C`), type changes (`T`), symlinks (valid & broken, inside & outside repo), submodules, LFS pointers, non-ASCII filenames, `diff.mnemonicPrefix=true`, `++ /dev/null` and `+++secret` lines, binary `.tar.gz`/`.parquet`, `load_deny()` edge cases, exit code `2` failure paths, and known false-positive traps (`sk-*` run IDs, `/home/index.html`, `10.0.1.2`).

---

### 5. Machine-specific or person-specific leaks in the tool/tests

**No sensitive leaks found.** Neither file contains real usernames, hostnames, IPs, credentials, client/company names, or absolute local paths (`HOOK` uses `git rev-parse --show-toplevel`; tests use `alice`, `bob.smith`, `ACME Corp`). Minor non-sensitive operational details worth noting:
- `.hf_token` / `.hf_token.rw` in `ARTIFACT_NAMES` and `upb-runtime` in the test reflect local naming conventions (low sensitivity).
- `"ubuntu"` in `GENERIC_ACCOUNTS` is a policy hazard (exempts real Ubuntu/DGX worker paths), not a leak in the file itself.
- `/dev/null` (L164) and `#!/bin/sh` + `python3` (L145) assume POSIX + `python3` on `PATH` (portability note, not a leak).

---

### 6. Summary Table & Minimal Changes Before Gate Use

| Item | Status | Severity | Concrete input | Minimal fix |
|---|---|---|---|---|
| Commit-then-delete & dirty-`HEAD` escape | Defect | **Critical** | Commit 1 adds `hf_...` or `model.pt`; Commit 2 (or working tree) deletes it; `git push` pushes Commit 1 | Scan every commit `c` in push range (`rev-list`) against its parent(s) via `git diff-tree -p` / `cat-file`, never rely on net `base..working_tree` for push gating |
| `pre-push` hook ignores stdin & remote | Defect | **Critical** | `git push -u origin new-branch` (fails exit 2); `git push origin dirty-branch` while on clean `main` (passes exit 0) | Add `--pre-push` mode reading `<local_ref> <local_oid> <remote_ref> <remote_oid>` from stdin; scan `remote_oid..local_oid` (or `^--remotes` for new branch) |
| Diff parser `+++ /dev/null` & `++` drop | Defect | **Critical** | File containing `++ /dev/null\nhf_<34>` or `++hf_<34>` or `++ b/EXPERIMENTS.jsonl` | Track hunk line counts (`+start,count`) in `added_lines()` and only treat `diff --git`/`+++ `/`@@` as headers outside hunk bodies; pass `--no-ext-diff --no-textconv --src-prefix=a/ --dst-prefix=b/ -c core.quotepath=false` |
| Renamed / copied / type-changed files missed | Defect | **High** | `git mv notes.txt .env` or `git mv a.txt weights.pt` | Use `--diff-filter=AMCRT` (or `--no-renames` with `AMCT`) and check destination path + blob size via `git cat-file -s <rev>:<path>` |
| Binary / archive / dataset formats <= 5 MiB | Gap | **High** | `dump.tar.gz` (100 B), `data.parquet` (4 MiB), `clip.m4a`, `.ENV`, `.env.local` | Match multi-suffix archives (`.tar.gz`, `.tar.xz`, `.tar.bz2`, `.tar.zst`), add `.gz/.xz/.bz2/.zst/.parquet/.arrow/.h5/.hdf5/.pkl/.m4a/.sqlite/.pdf/.pfx/.jks`, lowercase `ARTIFACT_NAMES`, prefix-match `.env.*`, flag/report all binary blobs explicitly |
| Symlinks outside repo, LFS pointers, submodules | Gap | **High** | `ln -s /etc/passwd x`, broken symlink `.env`, 130 B LFS pointer for `.parquet`, submodule `160000` | Inspect tree modes (`120000` symlink target must resolve inside repo; `160000` submodule reported/flagged); detect `version https://git-lfs.github.com/spec/v1` in added lines |
| Fail-open errors & missing denominators | Defect | **High** | `UPB_PREPUBLISH_DENY=/missing`, unreadable file (`chmod 0000`), `allow.json` = `null`, unknown `--base=main` | Use `argparse`; fail exit `2` on explicit missing `UPB_PREPUBLISH_DENY`, unreadable/unstatable files, non-list/invalid-type `allow.json`; print denominators (commits, files, lines, binaries, skipped, allowlisted, deny words) |
| Untracked files block pushes & RAM blowup | Defect | **High** | Local untracked 2 GB `.pt` or scratch `.md` during `git push` | Separate push mode (commits in push range only) from explicit `--working-tree` pre-commit mode; never `.read()` binary or >`MAX_BYTES` files into RAM |
| IPv4 trailing-dot miss & non-RFC1918 / FP | Defect | **Medium** | Misses `192.168.1.20.`, `100.64.12.34`, `169.254.169.254`, `fd00::1`, `dgx.local`; FP on `10.0.1.2`, `10.999.888.777` | Bound octets to `0..255`; use `(?![0-9])(?!(?:\.[0-9]))` instead of `(?![0-9.])`; add `100.64.0.0/10` (CGNAT/Tailscale), `169.254.0.0/16`, IPv6 ULA/link-local |
| `personal-path` misses & web-route FP | Defect | **Medium** | Misses `\/home\/alice`, `/System/Volumes/Data/Users/alice`, `C:\Users\alice`, `/users/alice`, `~alice/`; FP on `/home/index.html` | Case-insensitive home match + `\\` / `\/` + `~user/` + `/mnt/home/` + `/System/Volumes/Data/Users/`; remove dead L57 check; remove `"ubuntu"` from `GENERIC_ACCOUNTS` (or warn); filter obvious web assets like `index.html` or require path context |
| `secret` misses & Slovak `sk-*` FP | Defect | **Medium** | Misses `-----BEGIN PGP PRIVATE KEY BLOCK-----`, `AIza...`, `glpat-`, `key_sk-...`, URL creds, 2-line split tokens; FP on `sk-phoneme-acquisition-step-8000` | Allow `PRIVATE KEY(?: BLOCK)?-----`; tighten `sk-` (`sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{24,}` with entropy/digit-or-case mix to avoid hyphenated English words like `sk-phoneme-...`); drop `\b` before `_`-prefixed tokens (`(?<![A-Za-z0-9])`); add `AIza`, `glpat-`, `pypi-`, `ASIA`, URL `://user:pass@` |
| `denied-word` substring FP & path/msg gap | Defect | **Medium** | Deny word `dan` matches `standard`; `client_acme.pdf` or commit message passes | Word-boundary matching by default (with optional substring syntax), fix `w.strip().startswith("#")`, scan filenames and commit messages too |
| Unenforced commit attribution & allowlist tamper | Gap | **Medium** | Commit with `Co-authored-by: ...` or commit adding `{"rule":"secret","path":"*","reason":"ok"}` to `config/prepublish_allow.json` | Scan commit messages/trailers for vendor/AI attribution; report every change to `config/prepublish_allow.json` and every suppressed finding count |
| Zero `main()` / git integration tests | Gap | **High** | Replacing `main()` with `return 0` passes all tests | Add `tmp_path` git integration tests + mutation-killing unit tests for every row above |

#### What MUST remain a human decision (cannot be delegated to this tool)
1. **Plain-language private/client/business facts** (non-structured mentions of people, partners, unpublished results, internal architecture, or re-identifiable metadata).
2. **Approving `config/prepublish_allow.json` exceptions** (reviewing whether a glob/rule exemption is narrowly scoped and justified — never auto-trusted from the same unreviewed commit).
3. **Public model/weight/card release GO** (owner's explicit approval of the exact release file list, SHA-256 checksums, license/model card, and capability claims — a separate release manifest verifier can check hash equality against an approved manifest, but approval itself is human).
4. **Judging ambiguous matches** (e.g., whether a public IP or hostname is a public reference vs an internal machine, or whether a binary/dataset sample is cleared for public release).

---

### What was NOT verified
- `pytest` was not executed against [test_prepublish_check.py](tests/test_prepublish_check.py), and [prepublish_check.py](tools/release/prepublish_check.py) was not run against the live repository's git tree or `config/prepublish_allow.json` (read-only code review in a workspace-scoped sandbox). All concrete regex, filename, and diff-parser examples cited above were executed and verified in an isolated Python run against the exact code from the reviewed files.
