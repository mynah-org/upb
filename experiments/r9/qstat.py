#!/usr/bin/env python3
"""One line per entry of a campaign queue. usage: qstat.py QUEUE.json"""
import json
import sys

for j in json.load(open(sys.argv[1])):
    print(j["status"], j["id"], j.get("raw_status", ""), j.get("returncode", ""),
          j.get("started_at", "")[11:16], j.get("finished_at", "")[11:16], j.get("run_id", ""))
