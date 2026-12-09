#!/bin/bash
# Fetch CV17-ar test (shards 1-7; shard 0 already at ~/ft/data/ar_a1) and validation (0-7) from the ungated
# fixie-ai/common_voice_17_0 mirror at revision 34f78a4 (same revision as AR-A1). No token. Also MASC transcript CSVs.
set -u
R=34f78a43893414e7b6e271ba94c1d5e05f18b239
D=~/disk/ft-audio/ar_donor_20261204/raw/cv17_ar
for s in test validation; do for i in 0 1 2 3 4 5 6 7; do
  [ $s = test ] && [ $i = 0 ] && continue
  f=$D/$s-0000$i-of-00008.parquet
  [ -s $f ] || curl -sfL --retry 3 -o $f.part https://huggingface.co/datasets/fixie-ai/common_voice_17_0/resolve/$R/ar/$s-0000$i-of-00008.parquet && mv $f.part $f
  echo $s $i $(stat -c %s $f 2>/dev/null)
done; done
M=~/disk/ft-audio/ar_donor_20261204/raw/masc_meta
for p in transcript/train/train.csv transcript/test/test.csv transcript/dev/dev.csv README.md; do
  curl -sfL --retry 3 -o $M/$(basename $p) https://huggingface.co/datasets/pain/MASC/resolve/99bfbcb394b70e43d6f4ff21a9f61496808b3574/$p; echo $p $?
done
curl -sfL -o $D/README_fixie.md https://huggingface.co/datasets/fixie-ai/common_voice_17_0/resolve/$R/README.md
echo FETCH_DONE
