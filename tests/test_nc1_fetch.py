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
while [[ "$1" == -o ]]; do shift 2; done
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
    script = ("set -euo pipefail\n" if strict else "") + f'X="{x}"; UPB_PEER_SSH=peer; . "{FETCH}"\nrc=0; upb_fetch "{arm}" "{name}" || rc=$?\necho "RC=$rc"\n'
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
@pytest.mark.parametrize("mode", ["truncate", "flip", "drop", "garbage", "nosums"])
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
