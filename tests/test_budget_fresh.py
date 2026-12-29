"""Budget stale-output guard (2026-12-29 incident regression)."""
import os
import sys
import time

import pytest

sys.path.insert(0, "standalone")
from budget import check_fresh  # noqa: E402


def test_fresh_file_passes(tmp_path):
    p = tmp_path / "out.json"
    p.write_text("{}")
    check_fresh(str(p), time.time() - 60)  # written after run start: no raise


def test_stale_file_refused(tmp_path):
    p = tmp_path / "out.json"
    p.write_text("{}")
    old = time.time() - 3600
    os.utime(p, (old, old))
    with pytest.raises(SystemExit, match="stale"):
        check_fresh(str(p), time.time())


def test_missing_file_refused(tmp_path):
    with pytest.raises(SystemExit, match="not written"):
        check_fresh(str(tmp_path / "nope.json"), time.time())
