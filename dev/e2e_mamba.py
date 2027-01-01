"""End-to-end check in a real model: transformers Mamba on MPS, with its torch
depthwise conv as is vs. replaced by this kernel. Everything else (including
the sequential torch selective scan) is identical in both runs.

    pip install transformers
    python dev/e2e_mamba.py --json e2e.json
"""
import argparse, gc, json, statistics, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# transformers first: it would pick up a `causal_conv1d` module by itself otherwise.
from transformers import AutoTokenizer, MambaForCausalLM  # noqa: E402
import transformers.models.mamba.modeling_mamba as mm  # noqa: E402
import build_local  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sync = torch.mps.synchronize
cc = build_local.load()
calls = dict(fn=0, update=0)


def k_fn(x, weight, bias=None, activation=None, **kw):
    calls["fn"] += 1
    return cc.causal_conv1d_fn(x, weight, bias, activation=activation)


def k_update(x, conv_state, weight, bias=None, activation=None):
    calls["update"] += 1
    return cc.causal_conv1d_update(x, conv_state, weight, bias, activation=activation)


IMPL = dict(torch=(mm.causal_conv1d_fn, mm.causal_conv1d_update), kernel=(k_fn, k_update))
SCAN, STATE = mm.mamba_selective_scan, mm.mamba_selective_state_update


def use(name):
    mm.causal_conv1d_fn, mm.causal_conv1d_update = IMPL[name]


def timed(f):
    sync(); t = time.perf_counter(); r = f(); sync()
    return (time.perf_counter() - t) * 1e3, r


def paired(f, n):
    """Median ms per impl, alternating the order so drift hits both alike."""
    t = dict(torch=[], kernel=[])
    for i in range(n + 1):
        for k in (("torch", "kernel") if i % 2 else ("kernel", "torch")):
            use(k); dt = timed(f)[0]
            if i: t[k].append(dt)
    return {k: statistics.median(v) for k, v in t.items()}, {k: (min(v), max(v)) for k, v in t.items()}


def capture(run, name):
    """Inputs of every call to modeling_mamba.<name> during run()."""
    orig, seen = getattr(mm, name), []

    def spy(*a, **kw):
        d = lambda t: t.detach().clone(memory_format=torch.preserve_format) if torch.is_tensor(t) else t
        seen.append(([d(t) for t in a], {k: d(v) for k, v in kw.items()}))
        return orig(*a, **kw)

    setattr(mm, name, spy)
    try: run()
    finally: setattr(mm, name, orig)
    return seen


def replay(f, seen, grad, n=5):
    """Median ms of f alone over all captured layers (fwd, or fwd+bwd)."""
    def go():
        for a, kw in seen:
            if not grad:
                f(*a, **kw); continue
            q = lambda t: t.detach().requires_grad_() if torch.is_tensor(t) and t.is_floating_point() else t
            a2, kw2 = [q(t) for t in a], {k: q(v) for k, v in kw.items()}
            f(*a2, **kw2).sum().backward()
    with torch.set_grad_enabled(grad):
        return statistics.median([timed(go)[0] for _ in range(n + 1)][1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="state-spaces/mamba-130m-hf")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.mps.set_per_process_memory_fraction(0.8)  # fail instead of swapping
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok((ROOT / "README.md").read_text(), return_tensors="pt").input_ids[0]
    model = MambaForCausalLM.from_pretrained(args.model, dtype=torch.float32).to("mps").train()
    out = dict(torch=torch.__version__, model=args.model, train=[], prefill=[], decode=[])

    print("== train step (fwd+bwd, fp32)")
    for B, L in [(1, 32), (1, 64), (2, 32), (1, 128), (2, 64), (4, 32)]:
        x = ids[: B * L].view(B, L).to("mps")

        def step():
            model.zero_grad(set_to_none=True)
            o = model(x, labels=x, use_cache=False); o.loss.backward(); return o

        res = {}
        for k in ("torch", "kernel"):
            use(k); before = calls["fn"]; o = step()
            assert (calls["fn"] - before) == (model.config.num_hidden_layers if k == "kernel" else 0)
            res[k] = (o.loss.item(), o.logits.detach().cpu(), torch.cat([p.grad.flatten().cpu() for p in model.parameters()]))
            del o
        (lt, gt, dt), (lk, gk, dk) = res["torch"], res["kernel"]
        med, rng = paired(lambda: step() and None, args.iters)
        use("torch")
        conv_in = capture(step, "causal_conv1d_fn"); scan_in = capture(step, "mamba_selective_scan")
        model.zero_grad(set_to_none=True)
        ct, ck = replay(IMPL["torch"][0], conv_in, True), replay(k_fn, conv_in, True)
        sc = replay(SCAN, scan_in, True, n=3)
        r = dict(B=B, L=L, torch_ms=med["torch"], kernel_ms=med["kernel"], range_ms=rng, conv_torch_ms=ct, conv_kernel_ms=ck,
                 scan_ms=sc, loss_torch=lt, loss_kernel=lk, logit_max=(gt - gk).abs().max().item(),
                 grad_rel=((dt - dk).norm() / dt.norm()).item())
        out["train"].append(r)
        print(f"B{B} L{L}: torch {med['torch']:.1f} ms  kernel {med['kernel']:.1f} ms  x{med['torch']/med['kernel']:.3f}"
              f" | alone: conv {ct:.2f} -> {ck:.2f} ms, scan {sc:.1f} ms | share of torch step: conv {ct/med['torch']:.2%}, scan {sc/med['torch']:.1%}"
              f" | loss {lt:.6f} / {lk:.6f}, logit max diff {r['logit_max']:.1e}, grad rel diff {r['grad_rel']:.1e}"
              f" | range {rng}", flush=True)
        del conv_in, scan_in, res; gc.collect(); torch.mps.empty_cache()

    model.eval()
    for dtype in (torch.float32, torch.float16):
        model.to(dtype); name = str(dtype)[6:]
        with torch.no_grad():
            x = ids[:256].view(1, -1).to("mps")
            f = lambda: model(x, use_cache=False).logits
            use("torch"); a = f().float(); use("kernel"); b = f().float()
            med, _ = paired(f, args.iters)
            use("torch"); conv_in = capture(f, "causal_conv1d_fn"); scan_in = capture(f, "mamba_selective_scan")
            ct, ck, sc = replay(IMPL["torch"][0], conv_in, False), replay(k_fn, conv_in, False), replay(SCAN, scan_in, False, 3)
            r = dict(dtype=name, B=1, L=256, torch_ms=med["torch"], kernel_ms=med["kernel"], conv_torch_ms=ct, conv_kernel_ms=ck, scan_ms=sc,
                     logit_max=(a - b).abs().max().item(), top1_agree=(a.argmax(-1) == b.argmax(-1)).float().mean().item())
            out["prefill"].append(r); print("== prefill", r, flush=True)
            del conv_in, scan_in; torch.mps.empty_cache()

            for B in (1, 8):
                n, toks, logs = 64, {}, {}

                def decode(keep=None):
                    o = model(ids[:16].repeat(B, 1).to("mps"), use_cache=True)
                    c = getattr(o, "cache_params", None) or o.past_key_values
                    key = "cache_params" if hasattr(o, "cache_params") else "past_key_values"
                    t = o.logits[:, -1].argmax(-1, keepdim=True); t.cpu()
                    seq, lg = [t], []
                    sync(); t0 = time.perf_counter()
                    for _ in range(n):
                        o = model(t, use_cache=True, **{key: c})
                        t = o.logits[:, -1].argmax(-1, keepdim=True); t.cpu()  # a real loop reads the token
                        seq.append(t); lg.append(o.logits[:, -1])
                    dt = time.perf_counter() - t0
                    if keep is not None: keep[0], keep[1] = torch.cat(seq, 1).cpu(), torch.stack(lg).float().cpu()
                    return dt

                times = dict(torch=[], kernel=[])
                for i in range(args.iters + 1):
                    for k in (("torch", "kernel") if i % 2 else ("kernel", "torch")):
                        use(k); before = calls["update"]; keep = [None, None]; dt = decode(keep)
                        assert (calls["update"] - before) == (n * model.config.num_hidden_layers if k == "kernel" else 0)
                        toks[k], logs[k] = keep
                        if i: times[k].append(dt)
                use("torch"); upd = capture(decode, "causal_conv1d_update"); stt = capture(decode, "mamba_selective_state_update")
                per = lambda f, s: replay(f, s, False, 3) / n
                t, k = (statistics.median(times[q]) / n * 1e3 for q in ("torch", "kernel"))
                r = dict(dtype=name, B=B, torch_ms_tok=t, kernel_ms_tok=k, torch_tok_s=B * 1e3 / t, kernel_tok_s=B * 1e3 / k,
                         range_ms_tok={q: (min(v) / n * 1e3, max(v) / n * 1e3) for q, v in times.items()},
                         conv_torch_ms=per(IMPL["torch"][1], upd), conv_kernel_ms=per(k_update, upd), ssm_ms=per(STATE, stt),
                         same_tokens=torch.equal(toks["torch"], toks["kernel"]), logit_max=(logs["torch"] - logs["kernel"]).abs().max().item())
                out["decode"].append(r); print("== decode", r, flush=True)
    if args.json: Path(args.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
