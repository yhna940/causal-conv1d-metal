"""CPU emulation of the Metal kernels, for checking the math without a Mac.

Each function follows the per-element formulas in causal_conv1d.metal (same
padded-position indexing, seq_idx masks, recomputed SiLU gradient, dfinal /
dinitial handling and update state walk), vectorised over (batch, dim) with
torch on fp32, then rounded to the output dtype the way the kernels store.

It does NOT run the Metal code itself. Its job is to catch mistakes in the
backward formulas and in the Python glue before the code ever reaches a Mac;
`load()` returns a package whose `ops` are these functions, so the unchanged
Python interface (autograd Function, dilation, varlen) runs on top of it.
"""

import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn.functional as F


def _xcat(x, init, W):
    """cat(initial_states or zeros, x) along seqlen, as fp32: padded index = pos + W - 1."""
    B, C, L = x.shape
    pad = init.float() if init is not None else x.new_zeros(B, C, W - 1, dtype=torch.float32)
    return torch.cat([pad, x.float()], dim=-1)


def _seqcat(seq_idx, has_init, W):
    """seq_idx of each padded position (state belongs to token 0's sequence, else none)."""
    B, L = seq_idx.shape
    if has_init:
        pad = seq_idx[:, :1].expand(B, W - 1)
    else:
        pad = seq_idx.new_full((B, W - 1), -1)
    return torch.cat([pad, seq_idx], dim=-1)


def _pre(x, weight, bias, seq_idx, init):
    B, C, L = x.shape
    W = weight.shape[1]
    xc = _xcat(x, init, W)
    w = weight.float()
    acc = x.new_zeros(B, C, L, dtype=torch.float32)
    if bias is not None:
        acc += bias.float()[None, :, None]
    if seq_idx is not None:
        sc = _seqcat(seq_idx, init is not None, W)
    for j in range(W):
        term = w[None, :, j, None] * xc[..., j : j + L]
        if seq_idx is not None:
            term = term * (sc[:, j : j + L] == seq_idx)[:, None, :]
        acc += term
    return acc


def _grad_pre(x, weight, bias, seq_idx, init, dout, silu):
    g = dout.float()
    if silu:
        pre = _pre(x, weight, bias, seq_idx, init)
        s = torch.sigmoid(pre)
        g = g * (s * (1 + pre * (1 - s)))
    if seq_idx is not None:
        g = g * (seq_idx >= 0)[:, None, :]
    return g


def causal_conv1d_fwd(x, weight, bias, seq_idx, initial_states, out, final_states_out, silu_activation):
    W = weight.shape[1]
    assert 2 <= W <= 8
    acc = _pre(x, weight, bias, seq_idx, initial_states)
    if silu_activation:
        acc = F.silu(acc)
    if seq_idx is not None:
        acc = acc.masked_fill((seq_idx < 0)[:, None, :], 0.0)
    out.copy_(acc.to(out.dtype))
    if final_states_out is not None:
        L = x.shape[-1]
        xc = _xcat(x, initial_states, W)
        final_states_out.copy_(xc[..., L : L + W - 1].to(final_states_out.dtype))


def causal_conv1d_bwd(x, weight, bias, dout, seq_idx, initial_states, dfinal_states, dx, dweight, dbias,
                      dinitial_states, silu_activation):
    B, C, L = x.shape
    W = weight.shape[1]
    w = weight.float()
    g = _grad_pre(x, weight, bias, seq_idx, initial_states, dout, silu_activation)

    # dx[l] = sum_j w[j] * g[l + W-1 - j]  (same sequence, lo < L) + dfinal
    gpad = torch.cat([g, g.new_zeros(B, C, W - 1)], dim=-1)
    if seq_idx is not None:
        spad = torch.cat([seq_idx, seq_idx.new_full((B, W - 1), -2)], dim=-1)
    acc = g.new_zeros(B, C, L)
    for j in range(W):
        sh = W - 1 - j
        term = w[None, :, j, None] * gpad[..., sh : sh + L]
        if seq_idx is not None:
            term = term * (spad[:, sh : sh + L] == seq_idx)[:, None, :]
        acc += term
    if dfinal_states is not None:
        for k in range(W - 1):
            l = L - (W - 1) + k
            if l >= 0:
                acc[..., l] += dfinal_states[..., k].float()
    dx.copy_(acc.to(dx.dtype))

    # dinitial_states[k] = sum_j w[j] * g[k - j]  (0 <= k-j < L, state's sequence) + dfinal[k - L]
    if dinitial_states is not None:
        di = g.new_zeros(B, C, W - 1)
        for k in range(W - 1):
            for j in range(W):
                lo = k - j
                if lo < 0 or lo >= L:
                    continue
                term = w[None, :, j] * g[..., lo]
                if seq_idx is not None:
                    term = term * (seq_idx[:, lo] == seq_idx[:, 0])[:, None]
                di[..., k] += term
            if dfinal_states is not None and k - L >= 0:
                di[..., k] += dfinal_states[..., k - L].float()
        dinitial_states.copy_(di.to(dinitial_states.dtype))

    # dweight[c, j] += sum_{b,l} g * x[l - (W-1) + j] (same sequence);  dbias[c] += sum g
    xc = _xcat(x, initial_states, W)
    if seq_idx is not None:
        sc = _seqcat(seq_idx, initial_states is not None, W)
    for j in range(W):
        term = g * xc[..., j : j + L]
        if seq_idx is not None:
            term = term * (sc[:, j : j + L] == seq_idx)[:, None, :]
        dweight[:, j] += term.sum(dim=(0, 2))
    if dbias is not None:
        dbias += g.sum(dim=(0, 2))


def causal_conv1d_update(x, conv_state, weight, bias, out, silu_activation, cache_seqlens, conv_state_indices):
    B, C, L = x.shape
    W = weight.shape[1]
    sl = conv_state.shape[2]
    w = weight.float()
    bias_v = bias.float() if bias is not None else torch.zeros(C)
    for b in range(B):
        sb = int(conv_state_indices[b]) if conv_state_indices is not None else b
        if sb < 0:
            out[b].zero_()
            continue
        st = conv_state[sb]  # (C, sl), a view: writes go to conv_state
        xv = [torch.zeros(C) for _ in range(W)]
        adv = L
        if cache_seqlens is None:
            for i in range(sl - adv - (W - 1)):
                st[:, i] = st[:, i + adv]
            for i in range(W - 1):
                sv = st[:, sl - (W - 1) + i].clone()
                dst = sl - adv - (W - 1) + i
                if dst >= 0:
                    st[:, dst] = sv
                xv[i] = sv.float()
        else:
            upd = int(cache_seqlens[b]) % sl - (W - 1)
            if upd < 0:
                upd += sl
            for i in range(W - 1):
                xv[i] = st[:, upd].float()
                upd = upd + 1 - sl if upd + 1 >= sl else upd + 1
        for i in range(adv):
            xi = x[b, :, i]
            if cache_seqlens is None:
                dst = sl - adv + i
                if dst >= 0:
                    st[:, dst] = xi
            else:
                st[:, upd] = xi
                upd = upd + 1 - sl if upd + 1 >= sl else upd + 1
            xv[W - 1] = xi.float()
            acc = bias_v.clone()
            for j in range(W):
                acc += w[:, j] * xv[j]
            if silu_activation:
                acc = F.silu(acc)
            out[b, :, i] = acc.to(out.dtype)
            xv = xv[1:] + [None]


def load():
    """Import torch-ext/causal_conv1d with its `_ops` replaced by this emulator."""
    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="cc1d_emul_"))
    pkg = tmp / "causal_conv1d"
    shutil.copytree(root / "torch-ext" / "causal_conv1d", pkg)
    (pkg / "_ops.py").write_text(
        "import types, sys\n"
        "_e = sys.modules['cc1d_emulate_impl']\n"
        "ops = types.SimpleNamespace(causal_conv1d_fwd=_e.causal_conv1d_fwd,"
        " causal_conv1d_bwd=_e.causal_conv1d_bwd, causal_conv1d_update=_e.causal_conv1d_update)\n"
        "def add_op_namespace_prefix(name):\n    return 'cc1d_emul::' + name\n"
    )
    sys.modules["cc1d_emulate_impl"] = sys.modules[__name__]
    spec = importlib.util.spec_from_file_location("causal_conv1d", pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["causal_conv1d"] = mod
    spec.loader.exec_module(mod)
    return mod
