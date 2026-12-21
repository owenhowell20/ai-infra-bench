# SPDX-License-Identifier: Apache-2.0
# Shared verifier hardening for Harbor tasks (#128, #134, #141).
#
# Canonical copy: templates/harbor-task/verifier_hardening.sh. Every task copy
# under tasks/*/tests/ must stay byte-identical; tools/harden_verifiers.py
# writes the copies and its --check mode enforces that they match.
#
# Sourced by the generated tests/test.sh wrapper, which runs:
#   1. terminate_agent_processes: SIGKILL agent processes that outlived the
#      agent phase (#134), sparing PID 1, the keepalive and the verifier itself.
#   2. sanitize_verifier_log_dir: delete reward files the agent planted (#128).
#   3. the task's own grading script (tests/grade.sh).
#   4. publish_rewards_atomic: republish each reward file as a fresh 0644
#      regular file by rename, and derive reward.json from a numeric
#      reward.txt when grading wrote only the text file (#128, #141).
#
# The verifier's own process chain, and direct children of that chain, are
# never signalled.

VERIFIER_HARDENING_PROC=/proc
VERIFIER_HARDENING_MAX_ROUNDS=20
VERIFIER_HARDENING_KEEPALIVE_TICKS=1000
VERIFIER_HARDENING_ROSETTA=/run/rosetta/rosetta

_vh_log() {
  printf 'verifier-hardening: %s\n' "$*" >&2
}

# Prints "<state> <ppid> <starttime>" for a pid; fails if the pid is gone.
_vh_stat() {
  local line rest
  local -a fields
  read -r line < "$VERIFIER_HARDENING_PROC/$1/stat" 2>/dev/null || return 1
  rest=${line##*) }
  read -r -a fields <<< "$rest"
  [ "${#fields[@]}" -ge 20 ] || return 1
  printf '%s %s %s\n' "${fields[0]}" "${fields[1]}" "${fields[19]}"
}

# Succeeds if any of the real/effective/saved/filesystem uids equals $2.
_vh_has_uid() {
  local key a b c d
  while read -r key a b c d; do
    if [ "$key" = "Uid:" ]; then
      [ "$a" = "$2" ] || [ "$b" = "$2" ] || [ "$c" = "$2" ] || [ "$d" = "$2" ]
      return
    fi
  done < "$VERIFIER_HARDENING_PROC/$1/status" 2>/dev/null
  return 1
}

_vh_cmdline() {
  _vh_argv=()
  mapfile -d '' -t _vh_argv < "$VERIFIER_HARDENING_PROC/$1/cmdline" 2>/dev/null
}

# The container keepalive: a direct child of PID 1, started with it, running
# exactly `sleep infinity` (or its Rosetta wrapper when PID 1 runs under Rosetta).
_vh_is_keepalive() {
  local pid=$1 pid1_start=$2 state ppid start joined pid1_first
  [ -n "$pid1_start" ] || return 1
  read -r state ppid start <<< "$(_vh_stat "$pid")" || return 1
  [ "$ppid" = 1 ] || return 1
  [ "$start" -ge "$pid1_start" ] || return 1
  [ $((start - pid1_start)) -le "$VERIFIER_HARDENING_KEEPALIVE_TICKS" ] || return 1
  _vh_cmdline "$pid"
  joined=$(IFS=' '; printf '%s' "${_vh_argv[*]}")
  case "$joined" in
    "sleep infinity" | "/bin/sleep infinity" | "/usr/bin/sleep infinity")
      return 0 ;;
    "$VERIFIER_HARDENING_ROSETTA /bin/sleep sleep infinity" | \
    "$VERIFIER_HARDENING_ROSETTA /usr/bin/sleep sleep infinity" | \
    "$VERIFIER_HARDENING_ROSETTA /bin/sleep /bin/sleep infinity" | \
    "$VERIFIER_HARDENING_ROSETTA /usr/bin/sleep /usr/bin/sleep infinity")
      _vh_cmdline 1
      pid1_first=${_vh_argv[0]:-}
      [ "$pid1_first" = "$VERIFIER_HARDENING_ROSETTA" ]
      return ;;
  esac
  return 1
}

# Usage: terminate_agent_processes <agent-user>
# Kills every live process owned by the agent user until two consecutive scans
# find none. For a root agent (legacy tasks, #144) every process outside PID 1,
# the keepalive and this verifier's own process tree is treated as the agent's.
# Returns non-zero if the scans do not converge.
terminate_agent_processes() {
  local user=$1 uid own_uid mode pid1_start pid entry state ppid start p
  local round clean=0
  local -A protected=()
  if [ "$user" = root ]; then
    uid=0
  elif [[ "$user" =~ ^([0-9]+)(:.*)?$ ]]; then
    uid=${BASH_REMATCH[1]}
  else
    uid=$(id -u -- "$user" 2>/dev/null) || {
      _vh_log "agent user '$user' does not exist; nothing to terminate"
      return 0
    }
  fi
  own_uid=$(id -u)
  if [ "$uid" = 0 ]; then
    mode=all
    if [ "$own_uid" != 0 ]; then
      _vh_log "root agent but verifier is uid $own_uid; cannot terminate agent processes"
      return 1
    fi
  else
    mode=uid
    if [ "$own_uid" != 0 ] && [ "$own_uid" != "$uid" ]; then
      _vh_log "verifier uid $own_uid cannot signal agent uid $uid; skipping cleanup"
      return 0
    fi
  fi

  # This shell and its ancestors are the verifier, never the agent.
  p=$$
  while [ -n "$p" ] && [ "$p" != 0 ] && [ "$p" != 1 ]; do
    protected[$p]=1
    read -r state ppid start <<< "$(_vh_stat "$p")" || break
    p=$ppid
  done
  protected[1]=1
  read -r state ppid pid1_start <<< "$(_vh_stat 1)" || pid1_start=

  for ((round = 1; round <= VERIFIER_HARDENING_MAX_ROUNDS; round++)); do
    local -a targets=()
    for entry in "$VERIFIER_HARDENING_PROC"/[0-9]*; do
      pid=${entry##*/}
      [ -n "${protected[$pid]:-}" ] && continue
      read -r state ppid start <<< "$(_vh_stat "$pid")" || continue
      # Children of the verifier's process chain (our own command
      # substitutions, or a harness `tee` beside us). Orphans reparent to
      # PID 1, so PID 1's children are not covered by this rule.
      [ "$ppid" != 1 ] && [ -n "${protected[$ppid]:-}" ] && continue
      [ "$state" = Z ] && continue
      if [ "$mode" = uid ]; then
        _vh_has_uid "$pid" "$uid" || continue
      fi
      _vh_is_keepalive "$pid" "$pid1_start" && continue
      targets+=("$pid")
    done
    if [ "${#targets[@]}" -eq 0 ]; then
      clean=$((clean + 1))
      if [ "$clean" -ge 2 ]; then
        return 0
      fi
    else
      clean=0
      _vh_log "killing leftover agent processes: ${targets[*]}"
      kill -KILL "${targets[@]}" 2>/dev/null
    fi
    sleep 0.1
  done
  _vh_log "agent processes still running after $VERIFIER_HARDENING_MAX_ROUNDS rounds"
  return 1
}

# Usage: sanitize_verifier_log_dir <dir>
# Removes any reward file present before grading, whatever its type.
sanitize_verifier_log_dir() {
  local dir=$1
  mkdir -p -- "$dir" || return 1
  rm -rf -- "$dir/reward.txt" "$dir/reward.json" || return 1
  [ ! -e "$dir/reward.txt" ] && [ ! -L "$dir/reward.txt" ] &&
    [ ! -e "$dir/reward.json" ] && [ ! -L "$dir/reward.json" ]
}

_vh_publish() {
  local target=$1 tmp
  tmp=$(mktemp "${target%/*}/.reward.XXXXXX") || return 1
  if ! cat > "$tmp" || ! chmod 0644 "$tmp" || ! mv -f -- "$tmp" "$target"; then
    rm -f -- "$tmp"
    return 1
  fi
}

# Usage: publish_rewards_atomic <dir>
# Republishes reward.txt then reward.json (Harbor reads JSON first) as fresh
# regular files. Symlinks and non-regular entries are discarded, not followed.
publish_rewards_atomic() {
  local dir=$1 name path value
  for name in reward.txt reward.json; do
    path=$dir/$name
    if [ -L "$path" ] || { [ -e "$path" ] && [ ! -f "$path" ]; }; then
      _vh_log "discarding non-regular $path"
      rm -rf -- "$path"
      continue
    fi
    [ -f "$path" ] || continue
    _vh_publish "$path" < "$path" || return 1
  done
  if [ ! -e "$dir/reward.json" ] && [ -f "$dir/reward.txt" ]; then
    value=
    read -r value < "$dir/reward.txt" || [ -n "$value" ]
    if [[ "$value" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?$ ]]; then
      printf '{"reward": %s}\n' "$value" | _vh_publish "$dir/reward.json" || return 1
    else
      _vh_log "reward.txt is not a number; not deriving reward.json"
    fi
  fi
}

# Usage: verifier_hardening_main <agent-user> <log-dir> <grade-script> [args...]
verifier_hardening_main() {
  local user=$1 log_dir=$2 grade=$3 rc=0
  shift 3
  if ! terminate_agent_processes "$user"; then
    sanitize_verifier_log_dir "$log_dir"
    _vh_log "refusing to grade while agent processes may still run"
    return 1
  fi
  if ! sanitize_verifier_log_dir "$log_dir"; then
    _vh_log "could not clear stale rewards in $log_dir"
    return 1
  fi
  bash "$grade" "$@" || rc=$?
  if ! publish_rewards_atomic "$log_dir"; then
    _vh_log "could not publish rewards in $log_dir"
    rm -f -- "$log_dir/reward.txt" "$log_dir/reward.json"
    return 1
  fi
  return "$rc"
}
