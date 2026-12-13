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
