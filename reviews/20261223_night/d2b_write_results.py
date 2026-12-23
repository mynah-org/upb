"""Write worker results.json from the trainer exit code (argv[1]).

usage: python3 d2b_write_results.py <rc>   (cwd = queue run dir)
"""
import json
import sys

rc = int(sys.argv[1])
status = "COMPLETE" if rc == 0 else "FAILED"
with open("results.json", "w") as f:
    json.dump({"status": status, "rc": rc}, f)
print("WROTE results.json", status, rc)
