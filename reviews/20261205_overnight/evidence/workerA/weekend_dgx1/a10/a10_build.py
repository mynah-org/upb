"""A10 build = u7_build.py UNCHANGED except the prompt-assignment seed (20261202 = the A10 training seed, so the
manifest prompts are those of an independent seed; train_r1 keeps manifest-supplied prompts).
usage: a10_build.py SELECTION.json OUT_ROOT SUMMARY.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
import u7_build as B  # noqa: E402
_orig = B.assign_prompts
B.assign_prompts = lambda rows, pool, seed: _orig(rows, pool, 20261202)
B.NAMES = {"a": "a10_a_kab40_core2", "b": "a10_b_kabar40_core2", "c": "a10_c_kab120_core2"}
if __name__ == "__main__":
    B.main()
