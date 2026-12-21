#!/bin/bash
# Whole hands with HuBot's arms playing its turns (scripts/simulate_turns.py --arms): synthetic table, the real
# turn_flow, no cameras, no arms, no GPU work. 80 hands: 40 with real camera noise, 20 hard, 20 with fast people.
# Submit it through the queue:
#   tspgpu --ram-gib 2 -L turn-sim-arms bash jobs/turn_sim_arms.sh OUTDIR [all|real|hard|fast]
# Prints "progress N/80" over all hands.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1
export TMPDIR="${TMPDIR_SIM:-$PWD/.tmp}"
out="$1"
mkdir -p "$out" "$TMPDIR"
py="${MAHJONG_VENV:-.venv}/bin/python"
total=80
done_=0
only="${2:-all}"   # all, or one of real, hard, fast
run() {   # hands seed noise operator_s pace
    local hands=$1 seed=$2 noise=$3 op=$4 pace=$5
    # the script's own "progress i/hands" becomes the job's overall count
    "$py" -u -m scripts.simulate_turns --arms --hands "$hands" --seed "$seed" --noise "$noise" --operator-s "$op" \
        --pace "$pace" --out "$out" 2>&1 \
        | while IFS= read -r line; do      # line by line: mawk would hold the lines back in a pipe
            if [[ $line =~ ^progress\ ([0-9]+)/[0-9]+$ ]]; then echo "progress $((done_ + BASH_REMATCH[1]))/$total"; else printf '%s\n' "$line"; fi
        done
    done_=$((done_ + hands))
}
echo "turn_sim_arms: real 40, hard 20, fast 20 -> $out"
case "$only" in
    all) run 40 100 real 1.5 1.0; run 20 200 hard 1.5 1.0; run 20 300 real 1.0 0.5 ;;
    real) total=40; run 40 100 real 1.5 1.0 ;;
    hard) total=20; run 20 200 hard 1.5 1.0 ;;
    fast) total=20; run 20 300 real 1.0 0.5 ;;
    *) echo "unknown set $only"; exit 2 ;;
esac
echo "turn_sim_arms done"
