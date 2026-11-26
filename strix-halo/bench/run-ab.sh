#!/bin/bash
# Template A/B run (this is the 2026-11-26 RUN16, generalized). Edit the BIN paths and the stage list.
# Each stage: restart server -> decode bench (rewrite, novel; 2 reps) -> 3.4k-token prefill -> 60k-context decode+prefill.
# POWER GUARD: refuses to run a stage unless the battery is charging/full and >= 50%.
#   A weak USB-C charger can show "AC online" while the battery drains and the EC throttles the APU,
#   silently invalidating every number. On battery, decode is ~-30% and prefill ~-50%.
cd "$(dirname "$0")"; OUT=${OUT:-results.txt}
BAT=/sys/class/power_supply/BAT0
pwr_ok() { [ ! -d $BAT ] || { [ "$(cat $BAT/status)" != Discharging ] && [ "$(cat $BAT/capacity)" -ge 50 ]; }; }
until pwr_ok; do sleep 60; done

A=${A:-$HOME/repos/build-a/build/bin/llama-server}   # e.g. baseline / previous production
B=${B:-$HOME/repos/build-b/build/bin/llama-server}   # e.g. candidate

echo "=== RUN $(date +%F' '%T) platform=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)" >> $OUT
stage() { # name bin nmax extra...
  local name=$1 bin=$2 nmax=$3; shift 3
  until pwr_ok; do echo "$(date +%T) waiting for power" >> $OUT; sleep 120; done
  echo "##### $(date +%T) $name extra=[n_max $nmax $*] bat=$(cat $BAT/status 2>/dev/null)/$(cat $BAT/capacity 2>/dev/null)% platform=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)" >> $OUT
  ./serve.sh $bin --spec-draft-n-max $nmax "$@" >> $OUT || { echo "SERVER DIED $name" >> $OUT; grep -m4 -E 'ASSERT|error|abort|not found|invalid' serve.log | cut -c1-200 >> $OUT; return 1; }
  python3 bench.py --tag "$name" --only rewrite,novel --reps 2 | tee -a $OUT
  python3 prefill.py --tag "$name-pp" --n 4096 --reps 2 | tee -a $OUT
  [ "$SKIP60K" = 1 ] || python3 bench.py --tag "$name-ctx60000" --only rewrite,novel --reps 1 --prefill 60000 --max-tokens 256 | tee -a $OUT
}
stage A $A 7
stage B $B 7
SKIP60K=1 stage B-n8 $B 8
SKIP60K=1 stage A-again $A 7     # drift check: re-run the first arm at the end
pkill -x 'llama-server.*'
echo "=== RUN DONE $(date +%T)" >> $OUT
