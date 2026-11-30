#!/usr/bin/env python3
"""Prepare a speaker-disjoint DoReCo Beja /a:/ versus /a/ corpus."""
import csv, json, os, glob
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(os.environ.get('UPB_ROOT','/root/upb-remote')); D=Path(glob.glob(str(ROOT/'datasets/doreco/cldf-datasets-doreco-*/cldf'))[0]); SOURCE=ROOT/'datasets/doreco_beja'; OUT=ROOT/'datasets/doreco_beja_quantity'
FILES={
 'doreco_beja1238_BEJ_MV_NARR_05_eritrea': ('BEJ_MV_NARR_05_eritrea.wav','train','beja1238_AA'),
 'doreco_beja1238_BEJ_MV_NARR_36_HUNCHBACK': ('BEJ_MV_NARR_36_HUNCHBACK.wav','test','beja1238_ZH'),
}
def main():
 OUT.mkdir(parents=True,exist_ok=True); mapping={}
 with (D.parent/'etc/orthography.tsv').open() as f:
  for r in csv.DictReader(f,delimiter='\t'): mapping[r['Grapheme']]=r['IPA']
 examples={}; words={}
 with (D/'examples.csv').open(newline='') as f:
  for r in csv.DictReader(f):
   if r['Language_ID']=='beja1238' and r['File_ID'] in FILES: examples[r['ID']]=r
 with (D/'words.csv').open(newline='') as f:
  for r in csv.DictReader(f):
   if r['Language_ID']=='beja1238' and r['File_ID'] in FILES: words[r['wd_ID']]=r
 phones={eid:[] for eid in examples}
 for p in csv.DictReader((D/'phones.csv').open(newline='')):
  w=words.get(p['wd_ID'])
  if w and w['Example_ID'] in phones: phones[w['Example_ID']].append(p)
 cache={}
 for fid,(fn,split,spk) in FILES.items():
  arr,sr=sf.read(SOURCE/fn,dtype='float32'); arr=arr.mean(1) if arr.ndim==2 else arr; cache[fid]=(np.asarray(arr),int(sr))
 rows=[]; counts={'long':0,'short':0}
 for eid,ex in examples.items():
  phs=sorted(phones[eid],key=lambda r:float(r['start']))
  usable=[p for p in phs if p['Token_Type']=='xsampa' and p['ph'] in mapping]
  targets=[p for p in usable if p['ph'] in {'a:','a'}]
  if not targets or not usable: continue
  start,end=float(ex['start']),float(ex['end']); dur=end-start
  if not 0.25<=dur<=6.0: continue
  fid=ex['File_ID']; arr,sr=cache[fid]; lo=max(0,int(start*sr)); hi=min(len(arr),int(end*sr)); clip=arr[lo:hi]
  if sr!=24000: clip=resample_poly(clip,24000,sr).astype('float32')
  wavdir=OUT/'audio'/fid; wavdir.mkdir(parents=True,exist_ok=True); wav=wavdir/f'{eid}.wav'; sf.write(wav,clip,24000,subtype='PCM_16')
  trs=[]
  for p in targets:
   typ='long' if p['ph']=='a:' else 'short'; trs.append({'xsampa':p['ph'],'ipa':mapping[p['ph']],'type':typ,'start_s':float(p['start'])-start,'end_s':float(p['end'])-start,'duration_s':float(p['duration'])}); counts[typ]+=1
  rows.append({'id':eid,'language':'bej','source_language':'Beja','file_id':fid,'speaker':FILES[fid][2],'source_audio':str(SOURCE/FILES[fid][0]),'audio':str(wav),'start_s':start,'end_s':end,'duration_s':dur,'ipa':' '.join(mapping[p['ph']] for p in usable),'targets':trs,'annotation':'DoReCo 2.0 phone tier, X-SAMPA converted via orthography.tsv','license_note':'DoReCo contribution license and source citation must be retained','split':FILES[fid][1]})
 rows.sort(key=lambda r:r['id']); (OUT/'metadata.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)); (OUT/'summary.json').write_text(json.dumps({'status':'COMPLETE','rows':len(rows),'target_counts':counts,'files':FILES,'contrast':'same X-SAMPA base a versus quantity-marked a:; speaker-disjoint train/test','limitations':['two Beja speakers/files','fieldwork phone annotations require outlier inspection','not evidence of Mixed23 competence'], 'mapping':str(D.parent/'etc/orthography.tsv')},indent=2)+'\n'); print(json.dumps({'rows':len(rows),'target_counts':counts},indent=2))
if __name__=='__main__': main()
