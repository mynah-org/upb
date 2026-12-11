"""tools/pinned.json: every tool the campaign runs by hash is in this repository with those bytes."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_pinned_tool_is_in_the_repository_with_its_hash():
    for t in json.loads((ROOT / "tools" / "pinned.json").read_text())["tools"]:
        if ":" in t["repo"]:
            data = subprocess.run(["git", "show", t["repo"]], cwd=ROOT, capture_output=True, check=True).stdout
        else:
            data = (ROOT / t["repo"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert digest == t["sha256"] if "sha256" in t else digest.startswith(t["sha256_prefix"]), t["name"]
