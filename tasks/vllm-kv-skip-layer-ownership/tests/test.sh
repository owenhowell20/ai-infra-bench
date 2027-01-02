#!/bin/bash
set -uo pipefail

PY=/usr/bin/python3

# 1. Stop leftover agent processes first (convergent /proc reaper that exempts
#    only PID 1 and its verified startup keepalive), before touching anything.
cleanup_rc=0
stop_agent() {
  /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin "$PY" -I -c '
import pwd, sys
sys.path.insert(0, "/tests")
import verifier_lib
verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=200)
'
}
stop_agent || cleanup_rc=$?

# 2. Root-only /tests, fail-closed reward, clean verifier log directory.
/usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin "$PY" -I - <<'PROTECT'
import os
import stat
import sys
from pathlib import Path

root = Path("/tests")
paths = [root]
for parent, dirs, files in os.walk(root, followlinks=False):
    paths.extend(Path(parent) / name for name in dirs + files)
for path in paths:
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise SystemExit(f"unsupported verifier upload entry: {path}")
    if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
        raise SystemExit(f"multiply-linked verifier upload: {path}")
for path in paths:
    os.chown(path, 0, 0, follow_symlinks=False)
    os.chmod(path, 0o700 if path.is_dir() else 0o600)

sys.path.insert(0, "/tests")
import float_reward
import verifier_lib

logs = Path("/logs/verifier")
Path("/logs").mkdir(exist_ok=True)
verifier_lib.sanitize_verifier_log_dir(logs)
(logs / "rubric.json").unlink(missing_ok=True)
float_reward.write_float_reward_atomic(logs / "reward.txt", 0.0, also_write_json=True, rubric=None)
PROTECT
chmod 700 /tests

# 3. Grade on the GPU assigned to this trial; candidate engines run unprivileged.
grade_rc=0
if [ "$cleanup_rc" -eq 0 ]; then
  gpu_env=()
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && gpu_env+=("CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}")
  [ -n "${NVIDIA_VISIBLE_DEVICES:-}" ] && gpu_env+=("NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES}")
  timeout 6600 /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin "${gpu_env[@]}" \
    "$PY" -I /tests/grade.py --repo /workspace/vllm --output /logs/verifier || grade_rc=$?
else
  echo "agent processes are still running; not grading"
fi

# 4. Fail closed on any grading error.
if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin "$PY" -I - <<'FAILCLOSED'
import sys
from pathlib import Path

sys.path.insert(0, "/tests")
import float_reward

float_reward.write_float_reward_atomic(
    Path("/logs/verifier/reward.txt"), 0.0, also_write_json=True, rubric=None
)
FAILCLOSED
fi
chmod -R a+rX /logs/verifier
exit 0
