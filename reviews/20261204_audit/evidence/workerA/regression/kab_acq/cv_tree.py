"""List the Common Voice 17 mirror files for one locale (sizes), unauthenticated."""
import sys
from huggingface_hub import HfApi
api = HfApi(token=False); lang = sys.argv[1]
for d in (f"transcript/{lang}", f"audio/{lang}/train", f"audio/{lang}/dev", f"audio/{lang}/test"):
    try:
        fs = [f for f in api.list_repo_tree("fsicoli/common_voice_17_0", d, repo_type="dataset") if hasattr(f, "size")]
        print(d, len(fs), "files", round(sum(f.size for f in fs) / 1e9, 2), "GB")
        for f in fs[:12]: print("  ", f.path, f.size)
    except Exception as e: print(d, "ERR", repr(e)[:200])
