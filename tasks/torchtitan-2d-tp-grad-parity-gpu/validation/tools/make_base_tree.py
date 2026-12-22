#!/usr/bin/env python3
"""Write tests/base_tree.json: mode and git blob id of every file under torchtitan/ at Base.

Usage: make_base_tree.py <torchtitan git checkout> <base commit> <output json>
"""
import json
import subprocess
import sys

repo, base, out = sys.argv[1:4]
listing = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--full-tree", base, "torchtitan"],
                         check=True, capture_output=True, text=True).stdout
files = {}
for line in listing.splitlines():
    meta, path = line.split("\t", 1)
    mode, kind, sha = meta.split()
    assert kind == "blob", line
    files[path] = [mode, sha]
with open(out, "w") as f:
    json.dump({"base_commit": base, "files": files}, f, indent=0, sort_keys=True)
    f.write("\n")
print(len(files), "entries")
