"""Benchmark the Metal causal-conv1d against the PyTorch MPS fallback.

The fallback is what transformers' Mamba/Mamba2 run on a Mac without the
kernel: a padded depthwise F.conv1d (+ SiLU) for prefill/training, and the
roll-and-sum conv_state update for decode.

    python dev/bench_mps.py                    # dev build from this checkout
    CAUSAL_CONV1D_BACKEND=local python dev/bench_mps.py
    python dev/bench_mps.py --json out.json

Shapes follow Mamba (d_inner 1536, 5120) and Mamba2 (conv dim 2560/5376),
channel-last like the HF Mamba2 code path, width 4, fp16/bf16/fp32.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from kernel_loader import load  # noqa: E402


def timeit(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def torch_fwd(x, w, b):
    L = x.shape[-1]
    return F.silu(F.conv1d(x, w.unsqueeze(1).to(x.dtype), b.to(x.dtype), padding=w.shape[1] - 1, groups=x.shape[1])[..., :L])


def torch_update(x, conv_state, w, b):
    # transformers MambaMixer.slow_forward decode path
    conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
    conv_state[:, :, -1] = x
    out = torch.sum(conv_state * w.to(x.dtype), dim=-1) + b.to(x.dtype)
    return F.silu(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    cc, device = load()
    assert device.type == "mps"
    rows = []

    def add(kind, shape, dtype, t_kernel, t_torch, err):
        row = dict(kind=kind, shape=shape, dtype=str(dtype).replace("torch.", ""),
                   kernel_ms=round(t_kernel, 4), torch_ms=round(t_torch, 4),
                   speedup=round(t_torch / t_kernel, 2), max_abs_err=err)
        rows.append(row)
        print(f"{kind:9s} {str(shape):26s} {row['dtype']:9s} kernel {t_kernel:8.3f} ms  torch {t_torch:8.3f} ms"
              f"  x{row['speedup']:5.2f}  err {err:.2e}")

    torch.manual_seed(0)
    width = 4
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        for (B, C, L) in [(1, 1536, 2048), (4, 1536, 1024), (1, 5376, 2048), (8, 2560, 512), (1, 5120, 8192)]:
            # channel-last like HF Mamba2: (B, L, C) transposed
            x = torch.randn(B, L, C, device=device, dtype=dtype).transpose(1, 2)
            w = torch.randn(C, width, device=device, dtype=torch.float32) * 0.5
            b = torch.randn(C, device=device, dtype=torch.float32) * 0.5
            out_k = cc.causal_conv1d_fn(x, w, b, activation="silu")
            out_t = torch_fwd(x, w, b)
            err = (out_k.float() - out_t.float()).abs().max().item()
            tk = timeit(lambda: cc.causal_conv1d_fn(x, w, b, activation="silu"), iters=args.iters)
            tt = timeit(lambda: torch_fwd(x, w, b), iters=args.iters)
            add("fwd", (B, C, L), dtype, tk, tt, err)

            xg = x.detach().requires_grad_()
            wg = w.detach().requires_grad_()
            bg = b.detach().requires_grad_()
            g = torch.randn_like(out_k)

            def kernel_fb():
                o = cc.causal_conv1d_fn(xg, wg, bg, activation="silu")
                torch.autograd.grad(o, (xg, wg, bg), g)

            def torch_fb():
                o = torch_fwd(xg, wg, bg)
                torch.autograd.grad(o, (xg, wg, bg), g)

            dk = torch.autograd.grad(cc.causal_conv1d_fn(xg, wg, bg, activation="silu"), (xg, wg, bg), g)
            dt = torch.autograd.grad(torch_fwd(xg, wg, bg), (xg, wg, bg), g)
            err = (dk[0].float() - dt[0].float()).abs().max().item()
            tk = timeit(kernel_fb, iters=args.iters)
            tt = timeit(torch_fb, iters=args.iters)
            add("fwd+bwd", (B, C, L), dtype, tk, tt, err)

        for (B, C) in [(1, 1536), (8, 1536), (1, 5376), (32, 5376)]:
            x = torch.randn(B, C, device=device, dtype=dtype)
            w = torch.randn(C, width, device=device, dtype=torch.float32) * 0.5
            b = torch.randn(C, device=device, dtype=torch.float32) * 0.5
            s0 = torch.randn(B, C, width, device=device, dtype=dtype)
            s_k, s_t = s0.clone(), s0.clone()
            out_k = cc.causal_conv1d_update(x, s_k, w, b, activation="silu")
            out_t = torch_update(x, s_t, w, b)
            err = max((out_k.float() - out_t.float()).abs().max().item(), (s_k.float() - s_t.float()).abs().max().item())
            tk = timeit(lambda: cc.causal_conv1d_update(x, s_k, w, b, activation="silu"), iters=args.iters * 10)
            tt = timeit(lambda: torch_update(x, s_t, w, b), iters=args.iters * 10)
            add("update", (B, C), dtype, tk, tt, err)

    if args.json:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        meta = dict(chip=chip, macos=platform.mac_ver()[0], torch=torch.__version__)
        Path(args.json).write_text(json.dumps(dict(meta=meta, rows=rows), indent=2))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
