#!/usr/bin/env python3
"""Audit step 1: assert the KAEJ train config denominates minima at D=6000.

usage: config_check.py CONFIG_JSON OUT_JSON
Writes the pinned fields + D = steps*(batch_size - round(batch_size*donor_share)).
Exit 0 iff D==6000, steps==1000, batch_size==8, donor_share==0.25 (the recipe
every minimum in VULNERABILITY_TABLE.json is denominated against); else 3.
"""
import json
import sys
from pathlib import Path


def main(argv):
    cfg_path, out_path = argv[1], argv[2]
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    steps = cfg.get("steps")
    batch = cfg.get("batch_size")
    share = cfg.get("donor_share")
    draws = None
    if isinstance(steps, int) and isinstance(batch, int) and isinstance(share, (int, float)):
        draws = steps * (batch - round(batch * share))
    rec = {
        "config": cfg_path,
        "steps": steps,
        "batch_size": batch,
        "donor_share": share,
        "max_replay_rows": cfg.get("max_replay_rows"),
        "replay_languages": cfg.get("replay_languages"),
        "D_expected_replay_draws": draws,
        "matches_KAEJ_recipe_D6000": draws == 6000 and steps == 1000 and batch == 8 and share == 0.25,
    }
    Path(out_path).write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if rec["matches_KAEJ_recipe_D6000"] else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
