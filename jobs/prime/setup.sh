#!/bin/bash
# Runs inside a fresh Prime sandbox. Builds the training and scoring environments next to an unpacked copy of the repository.
# The sandbox only needs to reach pypi.org, files.pythonhosted.org, download.pytorch.org and download-r2.pytorch.org.
set -e
cd /root/skate; pip install -q uv 2>&1 | grep -v notice || true
export UV_HTTP_TIMEOUT=300
scoring() {
  [ -d evalenv ] || uv venv -q --python 3.11 evalenv
  uv pip install -q --python evalenv/bin/python "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q --python evalenv/bin/python mujoco==4.2.0 numpy==2.2.3 pillow imageio-ffmpeg
}
training() {
  [ -d trainenv ] || uv venv -q --python 3.11 trainenv
  uv pip install -q --python trainenv/bin/python "torch==2.9.0" mujoco==3.11.0 mujoco-warp==3.11.0 warp-lang==1.16.0 numpy pillow imageio-ffmpeg ziglang
}
scoring & a=$!
training & b=$!
wait $a; wait $b
cp jobs/prime/cc.sh /root/cc; chmod +x /root/cc; mkdir -p /root/lib; ln -sf /usr/local/nvidia/lib64/libcuda.so.1 /root/lib/libcuda.so
trainenv/bin/python -c "import torch,mujoco,mujoco_warp,warp; print(torch.__version__,torch.cuda.get_device_name(),mujoco.__version__)"
evalenv/bin/python -c "import torch,mujoco; print('scoring in MuJoCo',mujoco.__version__)"
echo ready
