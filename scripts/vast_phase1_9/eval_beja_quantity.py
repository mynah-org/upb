#!/usr/bin/env python3
"""Real-speech and Mimi codec audit for same-identity Beja a vs a: quantity."""
import json, math, os, statistics, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import init_states
ROOT=Path('/root/upb-remote'); MODEL=ROOT/'hf_v3'; DATA=ROOT/'datasets/doreco_beja_quantity'; OUT=ROOT/'artifacts/phase6_beja_quantity';
def dp(a,b): return (statistics.mean(a)-statistics.mean(b))/math.sqrt((statistics.variance(a)+statistics.variance(b))/2)
def main():
 OUT.mkdir(parents=True,exist_ok=True); rows=[json.loads(x) for x in (DATA/'metadata.jsonl').read_text().splitlines()]; targets=[{**r,'target':t} for r in rows for t in r['targets']]; selected=[]
 for speaker in ('beja1238_AA','beja1238_ZH'):
  for typ in ('short','long'):
   pool=[x for x in targets if x['speaker']==speaker and x['target']['type']==typ]; selected.extend(pool[:100])
 os.chdir(MODEL); model=TTSModel.load_model(config='model.yaml').to('cuda').eval(); model.mimi.eval(); rec=[]
 with torch.no_grad():
  for item in selected:
   source,sr=sf.read(item['audio'],dtype='float32'); source=source.mean(1) if source.ndim==2 else source; lo=max(0,int(item['target']['start_s']*sr)); hi=min(len(source),int(item['target']['end_s']*sr)); seg=source[lo:hi].astype('float64'); lat=model.mimi.encode_to_latent(torch.from_numpy(source)[None,None].cuda()).float(); steps=int(model.mimi.encoder_frame_rate/model.mimi.frame_rate); state=init_states(model.mimi,batch_size=1,sequence_length=lat.shape[1]*steps+256); restored=model.mimi.decode_from_latent(lat,state).detach().float().cpu().numpy().reshape(-1)[:len(source)]; recon=restored[lo:min(hi,len(restored))].astype('float64'); n=min(len(seg),len(recon)); seg=seg[:n]; recon=recon[:n]; err=seg-recon; snr=10*np.log10((np.sum(seg*seg)+1e-12)/(np.sum(err*err)+1e-12)); corr=float(np.corrcoef(seg,recon)[0,1]) if n>1 and np.std(seg)>1e-8 and np.std(recon)>1e-8 else 0.0; rec.append({'speaker':item['speaker'],'type':item['target']['type'],'phone':item['target']['ipa'],'duration_s':item['target']['duration_s'],'codec_snr_db':float(snr),'codec_corr':corr,'example_id':item['id'],'file_id':item['file_id']})
 short=[x['duration_s'] for x in rec if x['type']=='short']; long=[x['duration_s'] for x in rec if x['type']=='long']; out={'status':'COMPLETE','selected_targets':len(rec),'speakers':sorted({x['speaker'] for x in rec}),'short_n':len(short),'long_n':len(long),'short_mean_s':statistics.mean(short),'long_mean_s':statistics.mean(long),'short_median_s':statistics.median(short),'long_median_s':statistics.median(long),'duration_dprime':dp(short,long),'codec_snr_mean_db':statistics.mean(x['codec_snr_db'] for x in rec),'codec_corr_mean':statistics.mean(x['codec_corr'] for x in rec),'codec_snr_by_type':{k:statistics.mean(x['codec_snr_db'] for x in rec if x['type']==k) for k in ('short','long')},'interpretation':'Same X-SAMPA base a versus quantity-marked a:; DoReCo phone boundaries are calibration reference; Mimi metrics are reconstruction diagnostics, not synthetic control.'}; out['records']=rec; (OUT/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
if __name__=='__main__': main()
