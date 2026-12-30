#!/bin/bash
# The full test for both tricks on flat ground and down 1, 2 and 3 stairs, side by side. usage: full_test_all.sh policy.pt [N] [FIRST]
cd "$(dirname "$0")"
for t in ollie "ollie down 1" "ollie down 2" "ollie down 3" "tre flip" "tre flip down 1" "tre flip down 2" "tre flip down 3"; do
  sbatch --parsable --output=full-%j.log full_test.slurm "$1" "$t" ${2:-100} ${3:-0}
done | tr '\n' ' '
