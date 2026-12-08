"""GPU 上只测模型 A 的网络前向：输入 640x640 随机张量，同步后计时；比较 batch 1 和 batch 8、FP32 和 FP16，看瓶颈在 GPU 还是主机 CPU 发射。

  CUDA_VISIBLE_DEVICES=1 python src/gpu_micro.py     # 在 bench 目录里运行（models/final/detect.pt），写 results/gpu_micro.json
"""
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO

net = YOLO("models/final/detect.pt").model.cuda().eval()
net = net.fuse()
out = {}
for half in (False, True):
    m = net.half() if half else net.float()
    for bs in (1, 8):
        x = torch.rand(bs, 3, 640, 640, device="cuda", dtype=torch.half if half else torch.float)
        with torch.inference_mode():
            for _ in range(20):
                m(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n = 100
            for _ in range(n):
                m(x)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) / n * 1000
        out[f"{'FP16' if half else 'FP32'}_batch{bs}"] = {"每次前向_ms": round(wall, 2), "每张_ms": round(wall / bs, 2)}
# 用 profiler 看 GPU 实际在算的时间
with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                              torch.profiler.ProfilerActivity.CUDA]) as prof:
    x = torch.rand(1, 3, 640, 640, device="cuda")
    m = net.float()
    for _ in range(10):
        m(x)
    torch.cuda.synchronize()
ka = prof.key_averages()
gpu_ms = sum(e.self_device_time_total for e in ka) / 1000 / 10
launches = sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")) / 10
out["FP32_batch1_GPU实际计算_ms"] = round(gpu_ms, 2)
out["每次前向的kernel发射次数"] = launches
out["GPU"] = torch.cuda.get_device_name(0)
Path("results").mkdir(exist_ok=True)
Path("results/gpu_micro.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
