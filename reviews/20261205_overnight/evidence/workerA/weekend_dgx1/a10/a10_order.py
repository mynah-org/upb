"""A10 realised-exposure order = u7_order.py UNCHANGED with the sampler replayed at the A10 training seed 20261202.
usage: a10_order.py OUT.json ARM_DIR ... [--k 48]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
import u7_sampler as SM  # noqa: E402
SM.SEED = 20261202
import u7_order as O  # noqa: E402
if __name__ == "__main__":
    O.main()
