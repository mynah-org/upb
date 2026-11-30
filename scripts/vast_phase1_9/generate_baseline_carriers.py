#!/usr/bin/env python3
import os, sys
from pathlib import Path
import soundfile as sf
import torch
sys.path.insert(0,'/root/upb-pocket-tts')
from pocket_tts import TTSModel
ROOT=Path('/root/upb-remote'); OUT=Path(os.environ.get('UPB_BASELINE_OUT',str(ROOT/'artifacts/phase8_baseline_carriers'))); OUT.mkdir(parents=True,exist_ok=True)
MODEL=ROOT/'hf_v3'; VOICE=ROOT/'voices/alba-mackenna/casual.wav'
SHORT=os.environ.get('UPB_BASELINE_SHORT','a'); LONG=os.environ.get('UPB_BASELINE_LONG','aː')
with torch.no_grad():
 os.chdir(MODEL); m=TTSModel.load_model(config='model.yaml').cuda().eval(); state=m.get_state_for_audio_prompt(str(VOICE))
 for cid,ph in [('short',SHORT),('long',LONG)]:
  text=f'b {ph} b'
  for seed in (11,29):
   torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
   w=m.generate_audio(state,text,frames_after_eos=3,copy_state=True).detach().float().cpu().reshape(-1)
   sf.write(OUT/f'baseline_{cid}_s{seed}.wav',w.numpy(),m.sample_rate,subtype='PCM_16')
print('COMPLETE')
