#!/bin/bash
# Several hu reveal simulations side by side inside ONE GPU reservation (the shared queue gives a GPU to one job at a
# time, and one simulation hardly uses it). Simulation only: no robot is touched.
#   tspgpu --ram-gib G -L hu-batch bash jobs/connected_hu_batch.sh PARALLEL CASES_FILE
# CASES_FILE: one line of demos.connected_hu arguments per case, each with its own --tag. '#' starts a comment line.
# G must cover PARALLEL simulations (see "peak" in the log). Overall progress: "progress N/TOTAL" cases started.
set -uo pipefail
cd "$(dirname "$0")/.."
N="$1"; FILE="$2"
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "PARALLEL must be a positive number"; exit 2; }
mapfile -t CASES < <(grep -vE '^[[:space:]]*(#|$)' "$FILE")
TOTAL=${#CASES[@]}; [ "$TOTAL" -gt 0 ] || { echo "no cases in $FILE"; exit 2; }
LOGS="outputs/connected_sim/hu/batch_$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOGS"; echo "logs in $LOGS"
trap 'echo "stopping"; trap - TERM INT; kill $(jobs -p) 2>/dev/null; wait; exit 143' TERM INT
run() {   # case number, arguments: the exit status and peak memory go to the job log
  local t0=$SECONDS s=0
  read -r -a args <<< "$2"
  /usr/bin/time -f "%M" -o "$LOGS/$1.peak" bash jobs/connected_hu.sh "${args[@]}" > "$LOGS/$1.log" 2>&1 & 
  local p=$!; trap 'pkill -TERM -P $p 2>/dev/null; kill $p 2>/dev/null; wait $p' TERM; wait $p; s=$?
  echo "case $1 exit $s $((SECONDS - t0)) s peak $(( $(tail -1 "$LOGS/$1.peak") / 1024 )) MiB: $2"
  return $s
}
fail=0; running=0
for i in "${!CASES[@]}"; do
  if [ "$running" -ge "$N" ]; then wait -n || fail=1; running=$((running - 1)); fi
  echo "progress $((i + 1))/$TOTAL"
  run "$((i + 1))" "${CASES[$i]}" & running=$((running + 1))
done
while [ "$running" -gt 0 ]; do wait -n || fail=1; running=$((running - 1)); done
echo "all $TOTAL cases finished in $SECONDS s, failed: $fail"; exit $fail
