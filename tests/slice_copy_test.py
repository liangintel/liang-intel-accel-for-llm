#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify and time SliceCopier H2D / D2H on one GPU (XPU or CUDA), with whatever backend the env selects.

    IAXL_DSA_GD_ENABLE=1 IAXL_DSA_WQS=wq0.0 python3 tests/slice_copy_test.py [--gpu 0]
"""

import argparse
import os
import time

import torch

from iaxl import torch_ext
from iaxl.tensor_ops import SliceCopier

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--total-mb", type=int, default=512)
args = parser.parse_args()

accel = torch.xpu if torch_ext.device_type == "xpu" else torch.cuda
device = torch.device(torch_ext.device_type, args.gpu)
accel.set_device(args.gpu)
total = args.total_mb << 20
gpu_all = torch.empty(total, dtype=torch.uint8, device=device)
host_all = torch.empty(total, dtype=torch.uint8, pin_memory=True)
print(f"backend={'dsa' if os.getenv('IAXL_DSA_GD_ENABLE') == '1' else device.type} gpu={args.gpu} "
      f"wqs={os.getenv('IAXL_DSA_WQS')}")
print(f"{'block':>8} {'h2d GB/s':>9} {'d2h GB/s':>9}  verify")
failed = False
for block_kb in (4, 16, 64, 128, 256, 512, 1024, 4096):
    block = block_kb << 10
    count = total // block
    gpu = gpu_all[: count * block].view(count, block)
    host = host_all[: count * block].view(count, block)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(block_kb)).tolist()
    rates, ok = [], True
    for direction in ("h2d", "d2h"):
        if direction == "h2d":
            host.random_(0, 256)
            gpu.zero_()
            copier = SliceCopier(host, 0, order, out=gpu)
        else:
            gpu.random_(0, 256)
            host.zero_()
            copier = SliceCopier(gpu, 0, order, out=host)
        best = float("inf")
        for i in range(4):
            accel.synchronize()
            start = time.perf_counter()
            copier.copy()
            elapsed = time.perf_counter() - start
            if i:
                best = min(best, elapsed)
        copier.close()
        accel.synchronize()
        # Host row i pairs with GPU block order[i].
        ok &= torch.equal(gpu[torch.tensor(order, device=device)].cpu(), host)
        rates.append(count * block / best / 1e9)
    failed |= not ok
    print(f"{block_kb:>6}KB {rates[0]:9.2f} {rates[1]:9.2f}  {'ok' if ok else 'FAIL'}", flush=True)
raise SystemExit(1 if failed else 0)
