#!/bin/bash
# Trusted entry point (runs as root). Candidate code only ever runs inside the
# agent-user torchrun workers launched by grade.py on the task GPUs
# (CUDA_VISIBLE_DEVICES is passed through). Every failure path publishes 0.0.
set -uo pipefail
umask 022
PY=/usr/bin/python3

stop_agent() {
  "$PY" -I -c 'import pwd, sys; sys.path.insert(0, "/tests"); import verifier_lib; verifier_lib.terminate_agent_processes(pwd.getpwnam("agent").pw_uid, max_rounds=100)'
}

# Stop leftover agent processes before touching /tests or /logs/verifier (#134).
cleanup_rc=0
stop_agent || cleanup_rc=$?

chown -R root:root /tests
chmod 700 /tests
chmod 600 /tests/*.py
chmod 700 /tests/test.sh
mkdir -p /logs/verifier
"$PY" -I - <<'INIT'
import sys
from pathlib import Path
sys.path.insert(0, "/tests")
import verifier_lib
from float_reward import write_float_reward_atomic
verifier_lib.sanitize_verifier_log_dir(Path("/logs/verifier"))
write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
INIT

cd /
grade_rc=0
if [ "$cleanup_rc" -eq 0 ]; then
  env -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP -u LD_PRELOAD \
    "$PY" -I /tests/grade.py 2>&1 | tee /logs/verifier/grade.log
  grade_rc=${PIPESTATUS[0]}
  stop_agent || cleanup_rc=$?
else
  echo "agent processes are still running; not grading" >&2
fi

if [ "$cleanup_rc" -ne 0 ] || [ "$grade_rc" -ne 0 ]; then
  "$PY" -I - <<'FALLBACK'
import sys
from pathlib import Path
sys.path.insert(0, "/tests")
from float_reward import write_float_reward_atomic
write_float_reward_atomic(Path("/logs/verifier/reward.txt"), 0.0, rubric=None)
FALLBACK
fi
chmod -R a+rX /logs/verifier
exit 0
