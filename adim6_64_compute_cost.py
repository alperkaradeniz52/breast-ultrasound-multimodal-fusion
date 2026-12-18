# -*- coding: utf-8 -*-
"""
Step 6.4 - computational cost of the locked model (no training, no data).

Architectures are built exactly as at inference (ConvNeXt-Tiny with a 2-class head, DINOv2 ViT-S/14 + LoRA last2 r8 + MLP head);
random weights are used because the compute does not depend on the weight values. Preprocessing (mask-based ROI / context cropping,
resizing, normalisation) and host-to-device copies are NOT included: the input is a 1 x 3 x 224 x 224 tensor.
  parameters  : total (inference) and trainable (as trained: ConvNeXt fully fine-tuned; LoRA = adapters + head)
  MACs        : torch.utils.flop_counter.FlopCounterMode (FLOPs / 2; counts convolutions, matmuls and fused attention) and
                fvcore FlopCountAnalysis (counts multiply-adds; does not count fused attention), 224 x 224, batch 1
  latency     : batch 1, 20 warm-up runs then 100 timed runs, mean +- SD in ms per image; GPU fp32, GPU fp16 autocast (the setting used by the
                pipeline) and CPU fp32 with the default number of threads
  GPU memory  : peak torch.cuda.max_memory_allocated with all models of the configuration resident (weights + activations), fp32
Ensembles are run as sequential single-image forward passes of all members.
"""

from datetime import datetime
from pathlib import Path
import json
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from fvcore.nn import FlopCountAnalysis

import adim6_common as a6
import stage17h_single_locked_udiat_external_evaluation as h
import stage17f_c_development_only_late_fusion as fc

REPS, WARM = 100, 20


def params(m):
    tot = sum(p.numel() for p in m.parameters())
    # trainable as trained: ConvNeXt -> all; LoRA classifier -> adapters + head (backbone frozen, requires_grad False)
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return tot, tr


def torch_macs(m, x):
    m.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fcm:
        m(x)
    return fcm.get_total_flops() / 2.0


def fvcore_macs(m, x):
    m.eval()
    try:
        fa = FlopCountAnalysis(m, x)
        fa.unsupported_ops_warnings(False)
        fa.uncalled_modules_warnings(False)
        return float(fa.total())
    except Exception as e:  # reported, not hidden
        return float("nan")


def time_models(models, x, device, amp=False):
    ts = []
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp else (lambda: torch.autocast("cpu", enabled=False))
    with torch.no_grad():
        for it in range(WARM + REPS):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with ctx():
                for m in models:
                    torch.softmax(m(x), dim=1)
            if device == "cuda":
                torch.cuda.synchronize()
            if it >= WARM:
                ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts)), float(np.std(ts, ddof=1))


def gpu_peak(models, x):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        for m in models:
            torch.softmax(m(x), dim=1)
        torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    out = a6.EXP / "adim6_64_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    rec = fc.get_record(ctx["records_df"], ctx["L"]["L"], 0)
    lora_cfg = h.read_json(Path(rec["result_json_path"]))["config"]
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x_cpu = torch.randn(1, 3, 224, 224)
    x_gpu = x_cpu.to(dev)

    def make_convnext():
        return h.build_cnn_model("convnext_tiny")

    def make_lora():
        return h.build_lora_model(lora_cfg, torch.device("cpu"))

    singles = {"ConvNeXt-Tiny (one model, ROI or context view)": make_convnext, "DINOv2-ViT-S/14 + LoRA last2 r8 (one model)": make_lora}
    configs = [("ConvNeXt-Tiny, one model", [make_convnext]), ("DINOv2-LoRA last2 r8, one model", [make_lora]),
               ("ConvNeXt-Tiny ROI ensemble (5 models)", [make_convnext] * 5), ("ConvNeXt-Tiny context ensemble (5 models)", [make_convnext] * 5),
               ("DINOv2-LoRA ensemble (5 models)", [make_lora] * 5),
               ("Locked fusion (15 models: 5 ConvNeXt ROI + 5 ConvNeXt context + 5 DINOv2-LoRA)", [make_convnext] * 5 + [make_convnext] * 5 + [make_lora] * 5)]
    # per-architecture MACs once
    arch = {}
    for name, mk in [("convnext", make_convnext), ("lora", make_lora)]:
        m = mk().eval()
        arch[name] = {"params": params(m), "macs_torch": torch_macs(m, x_cpu), "macs_fvcore": fvcore_macs(m, x_cpu)}
        del m
    print({k: {kk: vv for kk, vv in v.items()} for k, v in arch.items()}, flush=True)

    rows = []
    for label, makers in configs:
        names = ["convnext" if mk is make_convnext else "lora" for mk in makers]
        tot = sum(arch[n]["params"][0] for n in names)
        tr = sum(arch[n]["params"][1] for n in names)
        macs_t = sum(arch[n]["macs_torch"] for n in names)
        macs_f = sum(arch[n]["macs_fvcore"] for n in names)
        # build models (random weights) once per configuration
        models_cpu = [mk().eval() for mk in makers]
        t_cpu = time_models(models_cpu, x_cpu, "cpu")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        models_gpu = [m.to(dev).eval() for m in models_cpu]
        t_gpu = time_models(models_gpu, x_gpu, "cuda", amp=False)
        t_amp = time_models(models_gpu, x_gpu, "cuda", amp=True)
        peak = gpu_peak(models_gpu, x_gpu)
        rows.append({"configuration": label, "n_models": len(makers), "params_total_M": tot / 1e6, "params_trainable_M": tr / 1e6,
                     "GMACs_torch_flop_counter": macs_t / 1e9, "GMACs_fvcore": macs_f / 1e9,
                     "gpu_fp32_ms_mean": t_gpu[0], "gpu_fp32_ms_sd": t_gpu[1], "gpu_fp16_autocast_ms_mean": t_amp[0], "gpu_fp16_autocast_ms_sd": t_amp[1],
                     "cpu_fp32_ms_mean": t_cpu[0], "cpu_fp32_ms_sd": t_cpu[1], "gpu_peak_memory_MB_all_models_resident_fp32": peak})
        print(rows[-1], flush=True)
        del models_cpu, models_gpu
        torch.cuda.empty_cache()
    tab = pd.DataFrame(rows)
    try:
        drv = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    except Exception:
        drv = "unknown"
    try:
        cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"], text=True).strip()
    except Exception:
        cpu = platform.processor()
    env = {"gpu_name_driver_memory": drv, "cpu": cpu, "torch_cpu_threads": torch.get_num_threads(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
           "python": platform.python_version(), "input": "1x3x224x224, batch 1, preprocessing and host-device copies excluded",
           "timing": f"{WARM} warm-up + {REPS} timed runs, mean +- SD (ms per image)", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    tab.to_csv(out / "tablo_hesaplama_maliyeti.csv", index=False, encoding="utf-8-sig")
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    cols = list(tab.columns)
    f = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"] + ["| " + " | ".join(f(r[c]) for c in cols) + " |" for _, r in tab.iterrows()]
    note = ("# Computational cost of the locked model\n\n" + docstring_note() + "\n\nEnvironment: " + "; ".join(f"{k}: {v}" for k, v in env.items()) + "\n\n")
    (out / "tablo_hesaplama_maliyeti.md").write_text(note + "\n".join(lines) + "\n", encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_64.txt").write_text(str(out), encoding="utf-8")
    print(f"[DONE] {out}")


def docstring_note():
    return ("Random weights, identical architecture. Parameters: total at inference / trainable as trained (ConvNeXt-Tiny fully fine-tuned; DINOv2-LoRA: adapters "
            "and MLP head only, backbone frozen). MACs at 224 x 224, batch 1 from two counters: torch FlopCounterMode (FLOPs/2; includes fused attention) and fvcore "
            "(multiply-adds; fused attention is not counted, so the ViT value is slightly lower). Latency: batch 1, sequential single-image passes, softmax included, "
            "preprocessing and host-to-device copies excluded; the 'fp16 autocast' column is the setting used by the study's inference code. GPU memory: peak allocated with "
            "all members of the configuration resident.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
