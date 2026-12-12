#!/usr/bin/env bash
# UPB's own Python environment WITHOUT a second copy of the packages: a new virtual environment whose site-packages
# are hard links to the files of an existing environment on the same file system (no extra disk; the new environment
# stays whole if the source environment is later changed or removed). Editable installs of other projects are left
# out. The package list is written beside it (requirements.lock) and is the reproducible definition.
# usage: make_env.sh SOURCE_VENV [DEST=~/upb-env]
set -euo pipefail
SRC=${1:?source venv}; DST=${2:-$HOME/upb-env}
test -x "$SRC/bin/python"; test ! -e "$DST"
BASE=$(sed -n 's/^home *= *//p' "$SRC/pyvenv.cfg"); VER=$("$SRC/bin/python" -c 'import sys; print(f"python{sys.version_info[0]}.{sys.version_info[1]}")')
"$BASE/$VER" -m venv --without-pip "$DST"
SP="$DST/lib/$VER/site-packages"
cp -al "$SRC/lib/$VER/site-packages/." "$SP/"
# editable installs point into other projects' source trees: not part of UPB's environment
find "$SP" -maxdepth 1 \( -name '__editable__*' -o -name '*.egg-link' -o -name '_virtualenv.p*' \) -print -exec rm -f {} + | sed 's/^/left out: /'
"$DST/bin/python" - <<'PY' > "$DST/requirements.lock"
import importlib.metadata as m
rows = sorted({f"{d.metadata['Name']}=={d.version}" for d in m.distributions() if d.metadata['Name']}, key=str.lower)
print("\n".join(rows))
PY
"$DST/bin/python" -c 'import sys, torch, numpy, soundfile; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(), "prefix", sys.prefix)'
echo "packages: $(wc -l < "$DST/requirements.lock"); extra disk: $(du -sh --apparent-size "$DST" | cut -f1) apparent, hard-linked"
