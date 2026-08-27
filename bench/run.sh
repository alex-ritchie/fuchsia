#!/bin/bash
# Retry wrapper.
#
# transformers' weight loading deadlocks intermittently on this stack
# (all threads in futex_do_wait, 0% CPU, no timeout of its own -- observed
# 2026-08-27, torch 2.13.0+cu132 / transformers 5.16.1). It is not our code
# and it succeeds on retry, so we bound each attempt and retry rather than
# letting a benchmark hang a whole session.
TIMEOUT="${FUCHSIA_TIMEOUT:-900}"
ATTEMPTS="${FUCHSIA_ATTEMPTS:-4}"
export FUCHSIA_LOAD_WATCHDOG="${FUCHSIA_LOAD_WATCHDOG:-90}"
for i in $(seq 1 "$ATTEMPTS"); do
  timeout "$TIMEOUT" python -u "$@" && exit 0
  code=$?
  echo "[run.sh] attempt $i failed (exit $code); retrying" >&2
  for p in $(pgrep -f "^python -u ${1}" 2>/dev/null); do kill -9 "$p"; done
  sleep 3
done
echo "[run.sh] gave up after $ATTEMPTS attempts" >&2
exit 1
