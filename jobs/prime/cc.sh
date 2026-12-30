#!/bin/bash
# PyTorch needs a C compiler to build its fast version, and the slim image has none. This one comes from PyPI (package ziglang).
exec /root/skate/trainenv/bin/python -m ziglang cc "$@" -L/root/lib
