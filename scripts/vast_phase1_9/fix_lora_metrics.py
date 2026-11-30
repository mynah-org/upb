#!/usr/bin/env python3
import json, math
from pathlib import Path
import safetensors.torch
root=Path('/root/upb-remote')
pack=root/'artifacts/phase5_quantity_lora/lora_cond_rank8_alpha8_300'
w=safetensors.torch.load_file(str(pack/'adapter.safetensors'))
norm=math.sqrt(sum(float((x.float()**2).sum()) for x in w.values()))
p=pack/'metrics.json'
d=json.loads(p.read_text())
d['trainable_norm_final']=norm
d['adapter_norm_definition']='down/up tensors only'
p.write_text(json.dumps(d,indent=2)+'\n')
(root/'artifacts/phase5_quantity_lora/summary.json').write_text(json.dumps(d,indent=2)+'\n')
print(norm)
