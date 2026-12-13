#!/usr/bin/env python3
"""Pre-publication check: personal paths, secrets and artifacts that should not be pushed.

    python3 tools/release/prepublish_check.py                 what a push would publish: upstream..HEAD + uncommitted
    python3 tools/release/prepublish_check.py --base REV      the same against another base
    python3 tools/release/prepublish_check.py --all           every tracked file (an inventory; history is NOT changed)
    python3 tools/release/prepublish_check.py --install-hook  run the default check before every `git push`

Exit 0 = nothing found, 1 = findings, 2 = the check could not run. Only ADDED lines are read by default, so
historical evidence that already holds an old absolute path stays as it is and does not block a push; a new line
that repeats one does. A matched secret is never printed: the report shows the rule, the file and the line number.

What it looks for
  personal-path  a home directory with a real account name (/home/NAME/, /Users/NAME/); write /home/user or a
                 path relative to the repository instead
  private-address  an RFC 1918 address
  secret         access tokens and private keys by their public prefixes
  denied-word    a word of the local deny list (one per line in the file named by UPB_PREPUBLISH_DENY, default
                 ~/.config/upb/prepublish_deny.txt; never committed: it is where account, client and person names go)
  artifact       an added file that is a weight, audio, archive or credential file by name, or larger than 5 MiB
Exceptions: config/prepublish_allow.json, a list of {"rule", "path" (glob), "reason"}; every exception needs a reason.

It is a net for mistakes, not a proof: a private fact in plain words passes. Read what you publish.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys

_HOME = "/(?:ho" + "me|Us" + "ers)/"
GENERIC_ACCOUNTS = {"user", "username", "name", "you", "me", "ubuntu", "runner", "shared", "example", "somebody", "account"}
PERSONAL_PATH = re.compile(r"(?<![\w.~-])" + _HOME + r"([A-Za-z0-9][A-Za-z0-9._-]*)(?=/|\b)")
PRIVATE_ADDRESS = re.compile(r"(?<![0-9.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![0-9.])")
SECRETS = [
    ("hub token", re.compile("hf" + r"_[A-Za-z0-9]{30,}")),
    ("api key", re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{24,}")),
    ("forge token", re.compile(r"\b(?:gh[pousr]" + r"_[A-Za-z0-9]{30,}|github" + r"_pat_[A-Za-z0-9_]{30,})")),
    ("cloud key id", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    ("chat token", re.compile(r"\bxox" + r"[abprs]-[A-Za-z0-9-]{20,}")),
    ("private key", re.compile("-----BEGIN [A-Z ]*PRIVATE" + " KEY-----")),
]
ARTIFACT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".gguf", ".bin", ".npy", ".npz", ".wav", ".flac", ".mp3",
                     ".ogg", ".opus", ".tar", ".tgz", ".zip", ".7z", ".pem", ".key", ".p12")
ARTIFACT_NAMES = (".env", "id_rsa", "id_ed25519", "credentials.json", ".netrc", ".hf_token", ".hf_token.rw")
MAX_BYTES = 5 * 1024 * 1024


def scan_line(text: str, deny: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(rule, detail) for one added line. The detail of a secret names its kind, never its value."""
    out: list[tuple[str, str]] = []
    for m in PERSONAL_PATH.finditer(text):
        name = m.group(1)
        if name.lower() not in GENERIC_ACCOUNTS and not name.startswith(("$", "<", "{")):
            out.append(("personal-path", "home directory of a named account"))
            break
    if PRIVATE_ADDRESS.search(text):
        out.append(("private-address", "private network address"))
    for kind, rx in SECRETS:
        if rx.search(text):
            out.append(("secret", kind))
    low = text.lower()
    for word in deny:
        if word and word.lower() in low:
            out.append(("denied-word", "a word of the local deny list"))
            break
    return out


def scan_name(path: str, size: int | None) -> list[tuple[str, str]]:
    base = path.rsplit("/", 1)[-1]
    out = []
    if base in ARTIFACT_NAMES or base.lower().endswith(ARTIFACT_SUFFIXES):
        out.append(("artifact", "file type that is not published from this repository"))
    if size is not None and size > MAX_BYTES:
        out.append(("artifact", f"{size / 1048576:.1f} MiB (limit {MAX_BYTES // 1048576})"))
    return out


def added_lines(diff: str):
    """(path, line number, text) for every added line of a unified diff made with --unified=0."""
    path, n = None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = None if line[4:] == "/dev/null" else line[4:].split("\t")[0].removeprefix("b/")
        elif line.startswith("@@"):
            m = re.match(r"@@ -\S+ \+(\d+)", line)
            n = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++") and path is not None:
            yield path, n, line[1:]
            n += 1


def load_allow(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    allow = json.load(open(path, encoding="utf-8"))
    for a in allow:
        if not (isinstance(a, dict) and a.get("rule") and a.get("path") and str(a.get("reason", "")).strip()):
            raise ValueError(f"{path}: every exception needs rule, path and a reason: {a!r}")
    return allow


def allowed(allow: list[dict], rule: str, path: str) -> bool:
    return any(a["rule"] == rule and fnmatch.fnmatch(path, a["path"]) for a in allow)


def load_deny() -> tuple[str, ...]:
    p = os.environ.get("UPB_PREPUBLISH_DENY") or os.path.expanduser("~/.config/upb/prepublish_deny.txt")
    if not os.path.exists(p):
        return ()
    return tuple(w.strip() for w in open(p, encoding="utf-8") if w.strip() and not w.startswith("#"))


def check(diff: str, names: list[tuple[str, int | None]], allow: list[dict], deny: tuple[str, ...] = ()) -> list[str]:
    found = []
    for path, n, text in added_lines(diff):
        for rule, detail in scan_line(text, deny):
            if not allowed(allow, rule, path):
                found.append(f"{path}:{n}: {rule}: {detail}")
    for path, size in names:
        for rule, detail in scan_name(path, size):
            if not allowed(allow, rule, path):
                found.append(f"{path}: {rule}: {detail}")
    return found


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, errors="replace").stdout


def _sizes(paths: list[str], rev: str | None) -> list[tuple[str, int | None]]:
    out = []
    for p in paths:
        try:
            out.append((p, int(_git("cat-file", "-s", f"{rev}:{p}")) if rev else os.path.getsize(p)))
        except (subprocess.CalledProcessError, OSError, ValueError):
            out.append((p, None))
    return out


HOOK = "#!/bin/sh\n# installed by tools/release/prepublish_check.py --install-hook\nexec python3 \"$(git rev-parse --show-toplevel)/tools/release/prepublish_check.py\"\n"


def main(argv: list[str]) -> int:
    try:
        top = _git("rev-parse", "--show-toplevel").strip()
        os.chdir(top)
        if "--install-hook" in argv:
            hook = os.path.join(_git("rev-parse", "--git-path", "hooks").strip(), "pre-push")
            if os.path.exists(hook) and open(hook).read() != HOOK:
                print(f"refused: {hook} exists and is not this hook", file=sys.stderr)
                return 2
            os.makedirs(os.path.dirname(hook), exist_ok=True)
            open(hook, "w").write(HOOK)
            os.chmod(hook, 0o755)
            print("installed: pre-push hook")
            return 0
        allow, deny = load_allow("config/prepublish_allow.json"), load_deny()
        if "--all" in argv:
            empty = _git("hash-object", "-t", "tree", "/dev/null").strip()
            diff = _git("diff", "--unified=0", "--no-color", empty, "HEAD")
            names = []
            for row in _git("ls-tree", "-r", "-l", "HEAD").splitlines():  # mode type hash size<TAB>path
                meta, path = row.split("\t", 1)
                size = meta.split()[-1]
                names.append((path, int(size) if size.isdigit() else None))
            scope = "every tracked file"
        else:
            base = argv[argv.index("--base") + 1] if "--base" in argv else _git("rev-parse", "--abbrev-ref", "@{upstream}").strip()
            diff = _git("diff", "--unified=0", "--no-color", base)  # base..working tree: commits not pushed and uncommitted changes
            changed = [p for p in _git("diff", "--name-only", "--diff-filter=AM", base).splitlines() if os.path.exists(p)]
            untracked = _git("ls-files", "--others", "--exclude-standard").splitlines()
            names = _sizes(changed + untracked, None)
            for p in untracked:  # an untracked file is not in the diff: read it as added
                try:
                    body = open(p, encoding="utf-8", errors="replace").read()
                except OSError:
                    continue
                diff += f"\n+++ b/{p}\n@@ -0,0 +1 @@\n" + "".join("+" + ln + "\n" for ln in body.splitlines())
            scope = f"added since {base}, uncommitted and untracked files included"
    except (subprocess.CalledProcessError, ValueError, IndexError, OSError) as e:
        print(f"the check could not run: {getattr(e, 'stderr', '') or e}", file=sys.stderr)
        return 2
    found = check(diff, names, allow, deny)
    for f in found:
        print(f)
    print(f"prepublish check ({scope}): {len(found)} finding(s)" + ("" if found else ", OK") + ("" if deny else "; no local deny list"))
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
