"""Fetch named files of the Common Voice 17 mirror into data/kab_raw/hf_cache (unauthenticated, token=False).
usage: cv_fetch.py FILE [FILE ...]   (paths inside the dataset repo)"""
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
CACHE = Path.home() / "fable-upb-staging/data/kab_raw/hf_cache"
for f in sys.argv[1:]:
    p = hf_hub_download("fsicoli/common_voice_17_0", f, repo_type="dataset", cache_dir=str(CACHE), token=False)
    print("GOT", f, Path(p).stat().st_size, p, flush=True)
