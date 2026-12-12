"""experiments/nc1/fetch.sh: a generation directory is published only when every file's SHA-256 equals the peer's.
The peer is a directory; `ssh` is a script on PATH that runs the remote command there and can be told to fail in
the ways a real transfer fails. Each case runs the same scenario from a plain caller and from one with
`set -euo pipefail` (third independent review: a failed pipe used to end such a caller before the quarantine)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

FETCH = Path(__file__).resolve().parents[1] / "experiments" / "nc1" / "fetch.sh"
pytestmark = pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "tar", "sha256sum", "xargs")), reason="needs bash, tar, sha256sum")

SSH = r'''#!/bin/bash
# fake ssh: drops options and the host, runs the command with HOME = the peer's home; FAKE_MODE breaks it on purpose
opts=""; while [[ "$1" == -o ]]; do opts="$opts $2"; shift 2; done
echo "$opts" >> "$FAKE_PEER_HOME/../ssh_options.txt"
shift
cmd="$*"; export HOME="$FAKE_PEER_HOME"
case "${FAKE_MODE:-ok}:$cmd" in
  unreachable:*) exit 255 ;;
  drop:*"tar cf"*) bash -c "$cmd" | head -c 700; exit 255 ;;                 # the connection dies mid-stream
  garbage:*"tar cf"*) head -c 4096 /dev/urandom; exit 0 ;;                   # not an archive
  truncate:*"tar cf"*) d=$(mktemp -d); cp -R "$HOME/upb-runtime/exp/nc1/A" "$d/A"   # same files, one of them shorter
       f=$(find "$d/A" -name 'a.wav'); head -c 100 "$f" > "$f.t" && mv "$f.t" "$f"; (cd "$d/A" && tar cf - -- g); rc=$?; rm -rf "$d"; exit $rc ;;
  flip:*"tar cf"*) d=$(mktemp -d); cp -R "$HOME/upb-runtime/exp/nc1/A" "$d/A"       # same files and sizes, one byte differs
       f=$(find "$d/A" -name 'a.wav'); printf 'X' | dd of="$f" bs=1 seek=10 conv=notrunc 2>/dev/null; (cd "$d/A" && tar cf - -- g); rc=$?; rm -rf "$d"; exit $rc ;;
  nosums:*sha256sum*) exit 1 ;;                                               # the peer cannot compute the list
  halfsums:*sha256sum*) bash -c "$cmd" | head -1 ;;                           # the list is cut: no end marker
  sshfail:*"tar cf"*) bash -c "$cmd"; exit 255 ;;                             # a whole archive, but ssh reports a failure
  slow:*"tar cf"*) sleep 1; bash -c "$cmd" ;;
  banner:*sha256sum*) echo "Welcome to the peer"; bash -c "$cmd" ;;
  *) bash -c "$cmd" ;;
esac
'''


def world(tmp):
    peer = tmp / "peer"; g = peer / "upb-runtime/exp/nc1/A/g"; (g / "sub").mkdir(parents=True)
    (g / "results.json").write_text('{"status": "COMPLETE"}')
    (g / "a.wav").write_bytes(bytes(range(256)) * 8); (g / "sub" / "b c.wav").write_bytes(b"\x01" * 3000)
    fake = tmp / "bin"; fake.mkdir(); (fake / "ssh").write_text(SSH); (fake / "ssh").chmod(0o755)
    x = tmp / "here"; x.mkdir()
    return peer, x, fake


def fetch(tmp, mode="ok", strict=False, arm="A", name="g"):
    peer, x, fake = world(tmp) if not (tmp / "peer").exists() else (tmp / "peer", tmp / "here", tmp / "bin")
    # strict: the function is a PLAIN statement under errexit (on the left of `||` bash switches errexit off inside it
    # and no errexit defect could ever show); the exit trap reports how the caller ended
    if strict:
        call = f"trap 'echo RC=$?' EXIT\nupb_fetch \"{arm}\" \"{name}\"\n"
    else:
        call = f'rc=0; upb_fetch "{arm}" "{name}" || rc=$?\necho "RC=$rc"\n'
    script = ("set -euo pipefail\n" if strict else "") + f'X="{x}"; UPB_PEER_SSH=peer; . "{FETCH}"\n' + call
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", "FAKE_PEER_HOME": str(peer), "FAKE_MODE": mode}
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=120)
    return r, x


STRICT = pytest.mark.parametrize("strict", [False, True], ids=["plain", "errexit"])


@STRICT
def test_a_complete_transfer_is_published_with_its_manifest(tmp_path, strict):
    r, x = fetch(tmp_path, strict=strict)
    assert "RC=0" in r.stdout, r.stdout + r.stderr
    assert (x / "A/g/a.wav").read_bytes() == bytes(range(256)) * 8 and (x / "A/g/sub/b c.wav").stat().st_size == 3000
    lines = (x / "A/g.fetch_manifest.sha256").read_text().splitlines()
    assert len(lines) == 3 and all(len(l.split("  ", 1)[0]) == 64 for l in lines)
    assert not [p for p in (x / "A").iterdir() if p.name.startswith(".fetch_")]
    r, _ = fetch(tmp_path, mode="unreachable", strict=strict)                # present here: the peer is not asked again
    assert "RC=0" in r.stdout


@STRICT
@pytest.mark.parametrize("mode", ["truncate", "flip", "drop", "garbage", "nosums", "halfsums", "sshfail"])
def test_a_bad_transfer_publishes_nothing_and_is_set_aside(tmp_path, mode, strict):
    r, x = fetch(tmp_path, mode=mode, strict=strict)
    assert "RC=2" in r.stdout, r.stdout + r.stderr                           # the caller is still alive and sees the error
    assert "fetch error" in r.stderr
    assert not (x / "A/g").exists() and not (x / "A/g.fetch_manifest.sha256").exists()
    names = [p.name for p in (x / "A").iterdir()]
    assert len(names) == 1 and names[0].startswith(".fetch_failed_g."), names


@STRICT
def test_an_unreachable_peer_is_an_error_and_a_missing_directory_is_not_ready(tmp_path, strict):
    r, x = fetch(tmp_path, mode="unreachable", strict=strict)
    assert "RC=2" in r.stdout and not (x / "A").exists()
    r, x = fetch(tmp_path, strict=strict, name="g_absent")
    assert "RC=1" in r.stdout and not (x / "A").exists()


def test_a_login_banner_is_not_part_of_the_checksum_list(tmp_path):
    r, x = fetch(tmp_path, mode="banner")
    assert "RC=0" in r.stdout, r.stdout + r.stderr


def test_names_that_are_not_plain_are_refused_before_any_command(tmp_path):
    for arm, name in (("..", "g"), ("A", "-g"), ("A", "g;id"), ("A/..", "g"), ("A", "")):
        r, x = fetch(tmp_path, arm=arm, name=name)
        assert "RC=2" in r.stdout and not list(x.iterdir()), (arm, name)


def test_an_unfinished_directory_already_here_is_kept_aside_not_overwritten(tmp_path):
    peer, x, _ = world(tmp_path)
    (x / "A/g").mkdir(parents=True); (x / "A/g/old.wav").write_bytes(b"old")   # no results.json: unfinished
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout, r.stdout + r.stderr
    aside = [p for p in (x / "A").iterdir() if p.name.startswith("g.partial_")]
    assert len(aside) == 1 and (aside[0] / "old.wav").read_bytes() == b"old" and (x / "A/g/results.json").exists()


# --- fourth independent review of 2026-12-13 ------------------------------------------------------------------------
def test_every_ssh_call_is_non_interactive_and_bounded(tmp_path):
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout
    calls = (tmp_path / "ssh_options.txt").read_text().splitlines()
    assert len(calls) == 3 and all("BatchMode=yes" in c and "ConnectTimeout=" in c and "ServerAliveInterval=" in c and "ServerAliveCountMax=" in c for c in calls), calls


@STRICT
def test_links_in_the_transferred_tree_are_refused(tmp_path, strict):
    peer, x, _ = world(tmp_path)
    g = peer / "upb-runtime/exp/nc1/A/g"
    os.symlink("/nonexistent/only/on/the/peer.wav", g / "extra_link.wav")
    r, x = fetch(tmp_path, strict=strict)
    assert "RC=2" in r.stdout and "links or special files" in r.stderr and not (x / "A/g").exists(), r.stdout + r.stderr


def test_results_json_as_a_link_is_refused(tmp_path):
    peer, x, _ = world(tmp_path)
    g = peer / "upb-runtime/exp/nc1/A/g"
    (g / "results.json").unlink(); (peer / "real.json").write_text("{}"); os.symlink(str(peer / "real.json"), g / "results.json")
    r, x = fetch(tmp_path)
    assert "RC=" in r.stdout and "RC=0" not in r.stdout and not (x / "A/g").exists(), r.stdout + r.stderr


def test_a_file_name_that_needs_escaping_is_refused_not_skipped(tmp_path):
    peer, x, _ = world(tmp_path)
    (peer / "upb-runtime/exp/nc1/A/g" / "a\\b.wav").write_bytes(b"zz")
    r, x = fetch(tmp_path)
    assert "RC=2" in r.stdout and not (x / "A/g").exists(), r.stdout + r.stderr


def test_concurrent_calls_publish_one_copy_and_never_nest(tmp_path):
    peer, x, fake = world(tmp_path)
    script = f'X="{x}"; UPB_PEER_SSH=peer; . "{FETCH}"\nrc=0; upb_fetch A g || rc=$?\necho "RC=$rc"\n'
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", "FAKE_PEER_HOME": str(peer), "FAKE_MODE": "slow"}
    procs = [subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) for _ in range(4)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert all("RC=0" in o for o, _ in outs), outs
    assert sorted(p.name for p in (x / "A/g").iterdir()) == ["a.wav", "results.json", "sub"]            # no g inside g
    assert (x / "A/g/a.wav").read_bytes() == bytes(range(256)) * 8 and (x / "A/g.fetch_manifest.sha256").exists()
    assert len([p for p in (x / "A").iterdir() if p.name.startswith(".fetch_duplicate_g.")]) == 3       # the other copies are kept aside
    assert not [p for p in (x / "A").iterdir() if p.name.startswith((".fetch_g.", ".fetch_failed_")) or ".pending." in p.name]


def test_unset_settings_or_missing_arguments_are_an_error_not_a_dead_caller(tmp_path):
    for body in ("upb_fetch A", "unset X; upb_fetch A g", "unset UPB_PEER_SSH; upb_fetch A g", "upb_fetch"):
        r = subprocess.run(["bash", "-c", f'set -euo pipefail\nX="{tmp_path}"; UPB_PEER_SSH=peer; . "{FETCH}"\nrc=0; {body} || rc=$?\necho "RC=$rc"\n'], capture_output=True, text=True)
        assert "RC=2" in r.stdout and "unbound" not in r.stderr, (body, r.stdout, r.stderr)


def test_a_dangling_link_in_place_of_the_destination_is_set_aside(tmp_path):
    peer, x, _ = world(tmp_path)
    (x / "A").mkdir(); os.symlink(str(tmp_path / "nowhere"), x / "A/g")
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout and (x / "A/g/results.json").is_file() and not (x / "A/g").is_symlink(), r.stdout + r.stderr


# --- independent adversarial review of 2026-12-13 (U-22) ---------------------------------------------------------------
def test_case_a_directory_already_here_is_not_verified_by_its_results_file_alone(tmp_path):
    """The reviewer's probe: a directory holding only an INCOMPLETE results.json, no list, peer unreachable -> 0."""
    peer, x, _ = world(tmp_path)
    (x / "A/g").mkdir(parents=True); (x / "A/g/results.json").write_text('{"status": "INCOMPLETE"}')
    r, x = fetch(tmp_path, mode="unreachable")
    assert "RC=2" in r.stdout and "without a verified list" in r.stderr, r.stdout + r.stderr
    r, x = fetch(tmp_path)                                                   # the peer answers: this is not its directory
    assert "RC=2" in r.stdout and "differs from the peer" in r.stderr and (x / "A/g/results.json").read_text() == '{"status": "INCOMPLETE"}'
    assert not (x / "A/g.fetch_manifest.sha256").exists()


def test_a_directory_generated_here_or_equal_to_the_peer_is_accepted_and_a_legacy_one_gets_its_list(tmp_path):
    peer, x, _ = world(tmp_path)
    (x / "A/local_gen").mkdir(parents=True); (x / "A/local_gen/results.json").write_text("{}")
    r, x = fetch(tmp_path, name="local_gen")                                 # the peer does not have it: generated here
    assert "RC=0" in r.stdout and not (x / "A/local_gen.fetch_manifest.sha256").exists()
    import shutil
    shutil.copytree(peer / "upb-runtime/exp/nc1/A/g", x / "A/g")             # a transfer from before the lists existed
    (x / "A/g/probe_input.json").write_text("{}")                            # plus a file the scorer added here
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout and len((x / "A/g.fetch_manifest.sha256").read_text().splitlines()) == 3, r.stdout + r.stderr
    r, x = fetch(tmp_path, mode="unreachable")                               # with its list it needs the peer no more
    assert "RC=0" in r.stdout


def test_a_fetched_directory_that_changed_afterwards_is_refused(tmp_path):
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout
    (x / "A/g/extra_from_the_scorer.json").write_text("{}")
    assert "RC=0" in fetch(tmp_path, mode="unreachable")[0].stdout          # added files are not part of the transfer
    (x / "A/g/a.wav").write_bytes(b"\xff" + (x / "A/g/a.wav").read_bytes()[1:])
    r, x = fetch(tmp_path, mode="unreachable")
    assert "RC=2" in r.stdout and "no longer equals its verified list" in r.stderr
    (x / "A/g/a.wav").unlink()
    assert "RC=2" in fetch(tmp_path)[0].stdout


# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
def test_case_a_list_that_holds_only_the_end_marker_or_is_not_a_list_verifies_nothing(tmp_path):
    """A list holding the marker line alone matched the marker of the local sums: a corrupted file passed."""
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout
    (x / "A/g/a.wav").write_bytes(b"corrupted")
    good = (x / "A/g.fetch_manifest.sha256").read_text()
    for bad in ("UPBSUM-END\n", "", "not a list\n", good.splitlines()[0] + "\n" if "results.json" not in good.splitlines()[0] else good.splitlines()[1] + "\n", good + "UPBSUM-END\n"):
        (x / "A/g.fetch_manifest.sha256").write_text(bad)
        r, _ = fetch(tmp_path, mode="unreachable")
        assert "RC=2" in r.stdout, (bad[:40], r.stdout, r.stderr)
    (x / "A/g.fetch_manifest.sha256").write_text(good)
    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout          # the right list still sees the corrupted file


def test_case_a_directory_here_that_holds_only_part_of_the_peers_files_is_refused(tmp_path):
    peer, x, _ = world(tmp_path)
    (x / "A/g").mkdir(parents=True)
    (x / "A/g/results.json").write_text((peer / "upb-runtime/exp/nc1/A/g/results.json").read_text())   # the same results file, the audio missing
    r, x = fetch(tmp_path)
    assert "RC=2" in r.stdout and "differs from the peer" in r.stderr and not (x / "A/g.fetch_manifest.sha256").exists()
    assert not [p for p in (x / "A").iterdir() if ".pending." in p.name]


def test_file_names_with_pattern_characters_are_compared_literally(tmp_path):
    import shutil
    peer, x, _ = world(tmp_path)
    g = peer / "upb-runtime/exp/nc1/A/g"
    (g / "a+b[0].wav").write_bytes(b"one"); (g / "a.b.wav").write_bytes(b"two")
    shutil.copytree(g, x / "A/g")
    assert "RC=0" in fetch(tmp_path)[0].stdout                              # a legacy copy equal to the peer's gets its list
    (x / "A/g/a+b[0].wav").write_bytes(b"ONE")
    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout
    (x / "A/g/a+b[0].wav").write_bytes(b"one"); (x / "A/g/axb.wav").write_bytes(b"two"); (x / "A/g/a.b.wav").unlink()   # "a.b" must not match "axb"
    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout


def test_case_a_directory_here_without_a_list_is_refused_when_it_holds_a_link(tmp_path):
    import shutil
    peer, x, _ = world(tmp_path)
    shutil.copytree(peer / "upb-runtime/exp/nc1/A/g", x / "A/g")
    os.symlink("/nonexistent", x / "A/g/extra")
    r, x = fetch(tmp_path)
    assert "RC=2" in r.stdout and "links or special files" in r.stderr and not (x / "A/g.fetch_manifest.sha256").exists()


# --- second verification (2026-12-13) ------------------------------------------------------------------------------------
def test_case_a_file_replaced_by_one_whose_name_only_starts_the_same_is_seen(tmp_path):
    """The list is compared by WHOLE lines: a.wav missing and a.wav.bak present with the same bytes is not a.wav."""
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout
    (x / "A/g/a.wav").rename(x / "A/g/a.wav.bak")
    r, _ = fetch(tmp_path, mode="unreachable")
    assert "RC=2" in r.stdout and "no longer equals its verified list" in r.stderr


def test_case_a_directory_here_without_a_list_is_refused_for_an_escaped_name_or_when_it_is_itself_a_link(tmp_path):
    import shutil
    peer, x, _ = world(tmp_path)
    g = peer / "upb-runtime/exp/nc1/A/g"
    (g / "a\\b.wav").write_bytes(b"zz")
    shutil.copytree(g, x / "A/g")
    r, x = fetch(tmp_path)
    assert "RC=2" in r.stdout and not (x / "A/g.fetch_manifest.sha256").exists(), r.stdout + r.stderr
    (g / "a\\b.wav").unlink(); shutil.rmtree(x / "A/g")
    real = tmp_path / "elsewhere"; shutil.copytree(g, real); os.symlink("/nonexistent", real / "extra")
    os.symlink(str(real), x / "A/g")                                         # the directory is a link to a tree that holds a link
    r, x = fetch(tmp_path)
    assert "RC=2" in r.stdout and "is a link" in r.stderr and not (x / "A/g.fetch_manifest.sha256").exists(), r.stdout + r.stderr
