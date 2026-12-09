#!/usr/bin/env python3
"""emit queue entries: mk.py 'ID|DEP1,DEP2|TIMEOUT|COMMAND|HYPOTHESIS' ..."""
import json,sys
out=[]
for a in sys.argv[1:]:
    i,dep,to,cmd,hyp=a.split("|",4)
    out.append({"id":i,"status":"PENDING","command":cmd,"depends":[d for d in dep.split(",") if d],
      "allow_dependency_status":["PASS","FAIL","INCONCLUSIVE","FAILED","SKIPPED","COMPLETE"],"timeout_s":int(to),
      "result_file":"{run_dir}/results.json","hypothesis":hyp,"package":"fable-upb-staging/jobs"})
print(json.dumps(out,ensure_ascii=False))
