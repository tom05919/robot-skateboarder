#!/bin/bash
# Inside the sandbox: train on flat ground and 1, 2 and 3 stairs. usage: train.sh NAME extra trainer arguments
cd /root/skate; n=$1; shift; s=runs/m6/ref
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WARP_CACHE_PATH=/root/warp-cache CC=/root/cc
exec trainenv/bin/python -m src.train --algo wm --ref runs/m3/ref/cue.npz,runs/m5/ref/tre_wait.npz,$s/ollie_1.npz,$s/ollie_2.npz,$s/ollie_3.npz,$s/tre_flip_1.npz,$s/tre_flip_2.npz,$s/tre_flip_3.npz \
  --out runs/m6/$n --pi-hidden 256,128 --smooth 2 --save-minutes 5 "$@"
