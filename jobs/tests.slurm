#!/bin/bash
#SBATCH --job-name=tests
#SBATCH --partition=all
#SBATCH --cpus-per-task=5
#SBATCH --mem=7G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.log
# Every test, in parts that run side by side. The scoring environment first, then the training one.
cd /scratch/network/$USER/skate/ollie; export OMP_NUM_THREADS=1 MUJOCO_GL=egl WARP_CACHE_PATH=/scratch/network/$USER/skate/warp-cache-cpu
A=../evalenv/bin/python; B=../blinkmimic/.venv/bin/python; d=$(mktemp -d)
part() { n=$1; shift; "$@" > $d/$n 2>&1; echo "$n: $(grep -E '^Ran|^OK|^FAILED' $d/$n | tr '\n' ' ')"; grep -E -A 15 '^(ERROR|FAIL):' $d/$n; }
part ride $A -m unittest tests.test_ride tests.test_tre_plan tests.test_tre_reference tests.test_stairs.GeometryTests tests.test_stairs.ScorerTests &
part stairs $B -m unittest tests.test_stairs &
part board $A -m unittest tests.test_board tests.test_reference tests.test_skate &
part physics $B -m unittest tests.test_train -k contact -k shoves -k short_foot -k warp -k kinematics -k rotations -k round_trips -k integration &
part reward $B -m unittest tests.test_train -k reward -k reference -k two_tricks -k shaking -k bouncing -k planted -k lost -k starts -k shortcuts &
part learning $B -m unittest tests.test_train -k gradient -k windows -k resume -k ignores -k no_gradient &
wait; echo done
