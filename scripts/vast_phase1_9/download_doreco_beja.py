#!/usr/bin/env python3
import csv, os, urllib.request
from pathlib import Path
ROOT=Path(os.environ.get('UPB_ROOT','/root/upb-remote')); D=next((ROOT/'datasets').glob('doreco/cldf-datasets-doreco-*/cldf')); out=ROOT/'datasets/doreco_beja'; out.mkdir(parents=True,exist_ok=True)
wanted={'doreco_beja1238_BEJ_MV_NARR_05_eritrea':'BEJ_MV_NARR_05_eritrea.wav','doreco_beja1238_BEJ_MV_NARR_36_HUNCHBACK':'BEJ_MV_NARR_36_HUNCHBACK.wav'}
for row in csv.DictReader((D/'media.csv').open()):
 if row['ID'] in wanted:
  p=out/wanted[row['ID']]
  if not p.exists(): urllib.request.urlretrieve(row['Download_URL'],p)
  print(row['ID'],p,p.stat().st_size,row['Download_URL'])
