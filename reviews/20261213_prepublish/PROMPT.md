You are an independent reviewer (role: Neon, high effort). Review a NEW, not yet used tool before anybody relies on it: tools/release/prepublish_check.py, a check run before anything is pushed to a PUBLIC repository or published as a model release. Its author was interrupted (the session that wrote it was lost); the file and its tests are as found, never reviewed, never used. Decide whether it is complete and correct for what its own docstring claims, and what it silently does not cover.

Repository rules it is supposed to help enforce (from the agents guide): never commit credentials, host addresses, weights, audio, datasets, client material, or client / company / private-person names; no public model upload without the owner's approval of the exact files; no agent or vendor attribution in commits; release records must name exact files and hashes.

Questions:
1. For each check the tool performs: what exactly it matches, concrete inputs it MISSES (false negatives: an IPv4 address in a JSON table, a home path inside a JSONL result table, a token split over two lines, a private key block, an internal host name, a user name inside a path, binary or large files, files added and then deleted in the commit range, renamed files, submodules, LFS pointers, symlinks pointing outside the repository), and inputs it wrongly refuses (false positives that will make people bypass it).
2. What it reads: the working tree, the index, or the commit range to be pushed? Can content that will be pushed escape because it is in a commit but not in the working tree, or the reverse? How does it treat untracked files?
3. Failure handling: any path where an error (git not available, unreadable file, decoding error, an empty range) ends in exit 0 or in a PASS line? Are denominators stated (files examined, files skipped and why)?
4. Tests: mutations of the tool that the tests let live; tests that cannot fail; missing known-answer fixtures.
5. Is anything in it specific to one machine or one person (which would itself be a leak when published)?
6. Minimal list of changes before it may be used as a gate, and what must stay a human decision.
Give a table (item, status, severity, concrete input, minimal fix) and a verdict: usable as an ADVISORY check now? as a blocking gate?

===== FILE tools/release/prepublish_check.py =====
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

===== FILE tests/test_prepublish_check.py =====
"""The pre-publication check: what it must catch, what it must let through, and that it never prints a secret.
Every offending string is assembled at run time so that this file passes the check it tests."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepublish_check", ROOT / "tools/release/prepublish_check.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

HOME, MAC = "/ho" + "me/", "/Us" + "ers/"
TOKEN = "hf" + "_" + "A1b2" * 9
KEY = "-----BEGIN OPENSSH PRIVATE" + " KEY-----"


def rules(text, deny=()):
    return [r for r, _ in pc.scan_line(text, deny)]


@pytest.mark.parametrize("text", [
    f"out = {HOME}alice/upb-runtime/exp", f"see {MAC}alice/source/x.md", f'"{HOME}alice"', f"{MAC}bob.smith/x",
])
def test_a_named_home_directory_is_found(text):
    assert rules(text) == ["personal-path"]


@pytest.mark.parametrize("text", [
    f"{HOME}user/upb-runtime", f"{MAC}username/x", f"{HOME}$USER/x", f"{HOME}<name>/x", "~/upb-runtime/exp", "docs/home/alice/x",
    f"{HOME}Ubuntu/x", "." + MAC + "alice/x",
])
def test_generic_and_relative_paths_pass(text):
    assert rules(text) == []


@pytest.mark.parametrize("text,found", [
    ("ssh " + ".".join(["192", "168", "1", "20"]), True), (".".join(["10", "0", "0", "7"]) + ":8765", True),
    (".".join(["172", "16", "4", "1"]), True), (".".join(["172", "31", "255", "1"]), True),
    (".".join(["172", "32", "0", "1"]), False), ("version 10.2.1", False), (".".join(["1", "10", "0", "0", "1"]), False),
    ("8.8.8.8", False), ("110.1.2.3", False),
])
def test_private_addresses(text, found):
    assert (rules(text) == ["private-address"]) is found


@pytest.mark.parametrize("text", [
    f"token={TOKEN}", KEY, "sk" + "-" + "a" * 30, "gh" + "p_" + "b" * 36, "AK" + "IA" + "A" * 16, "xox" + "b-" + "1" * 24,
])
def test_secrets_are_found_and_never_printed(text):
    found = pc.scan_line(text)
    assert [r for r, _ in found] == ["secret"]
    report = pc.check(f"+++ b/a.txt\n@@ -0,0 +1 @@\n+{text}\n", [], [])
    assert len(report) == 1 and report[0].startswith("a.txt:1: secret: ")
    assert text not in report[0] and text[-12:] not in report[0]


def test_short_lookalikes_are_not_secrets():
    assert rules("hf" + "_hub and sk" + "-learn and the task" + "-force") == []


def test_deny_list_is_case_insensitive_and_absent_by_default():
    assert rules("Report for ACME Corp", ("acme",)) == ["denied-word"]
    assert rules("Report for ACME Corp") == []


def test_only_added_lines_are_read_with_their_line_numbers():
    diff = (f"--- a/x.md\n+++ b/x.md\n@@ -3,1 +3,2 @@\n-{HOME}alice/old\n+fine\n+{HOME}alice/new\n"
            f"--- a/gone.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-{HOME}alice/removed\n"
            f"--- /dev/null\n+++ b/y.md\n@@ -0,0 +1 @@\n+{TOKEN}\n")
    assert [f.split(": ")[0] + ": " + f.split(": ")[1] for f in pc.check(diff, [], [])] == ["x.md:4: personal-path", "y.md:1: secret"]


@pytest.mark.parametrize("path,size,found", [
    ("runs/a/checkpoint_008000.pt", 10, True), ("x/model.safetensors", 10, True), ("clip.WAV", 10, True), (".env", 10, True),
    ("sub/.hf_token.rw", 10, True), ("docs/big.md", pc.MAX_BYTES + 1, True), ("docs/ok.md", pc.MAX_BYTES, False),
    ("tools/export.py", None, False), ("notes/environment.md", 10, False),
])
def test_artifacts_by_name_and_size(path, size, found):
    assert bool(pc.scan_name(path, size)) is found


def test_an_exception_is_per_rule_and_path_and_needs_a_reason(tmp_path):
    diff = f"+++ b/EXPERIMENTS.jsonl\n@@ -0,0 +1 @@\n+{HOME}alice/x {TOKEN}\n"
    allow = [{"rule": "personal-path", "path": "EXPERIMENTS.jsonl", "reason": "historical evidence"}]
    assert [f.split(": ")[1] for f in pc.check(diff, [], allow)] == ["secret"]  # the other rule still applies
    assert len(pc.check(diff.replace("EXPERIMENTS.jsonl", "other.jsonl"), [], allow)) == 2
    p = tmp_path / "allow.json"
    p.write_text('[{"rule": "secret", "path": "*", "reason": " "}]')
    with pytest.raises(ValueError):
        pc.load_allow(str(p))
    assert pc.load_allow(str(tmp_path / "missing.json")) == []


def test_the_checker_and_this_test_pass_the_check():
    for f in ("tools/release/prepublish_check.py", "tests/test_prepublish_check.py"):
        body = (ROOT / f).read_text()
        diff = f"+++ b/{f}\n@@ -0,0 +1 @@\n" + "".join("+" + ln + "\n" for ln in body.splitlines())
        assert pc.check(diff, [], []) == []


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker.