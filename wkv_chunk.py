"""Chunk-parallel bidirectional WKV6 based on chunk_rwkv6 of flash-linear-attention (fla).
Replaces the serial kernel in cuda/wkv6_cuda.cu.

Install: pip install flash-linear-attention
         On Windows Triton is also needed: pip install triton-windows (matching the torch version)

Relation to wkv6_cuda.cu (ew = -exp(w), decay d_t = exp(ew_t)):
  forward scan   y1_t = r_t · (S_{t-1} + u ⊙ k_t v_t^T),  S_t = diag(d_t) S_{t-1} + k_t v_t^T   (standard RWKV6, chunk_rwkv6)
  backward scan  y2_t = r_t · S'_{t+1},                   S'_t = diag(d_t) S'_{t+1} + k_t v_t^T   (chunk_rwkv6 on the reversed sequence, u = 0)
  output         y = y1 + y2
Both kernels compute the same operator in a different order; the results agree up to floating-point error.
The backward pass is provided by fla and has no T <= 4096 limit.
"""
import inspect

import torch

try:
    from fla.ops.rwkv6 import chunk_rwkv6
    _ERR = None
except Exception as e:  # without fla the CUDA kernel can still be used
    chunk_rwkv6, _ERR = None, e

_KW = None

# Optional speed-ups (off by default; the default path is the one used in the paper)
FUSE_BIDIR = False   # True: both directions are stacked along the head dimension (H -> 2H) and computed in one call; mathematically equivalent
WKV_DTYPE = None     # None = float32; torch.bfloat16 / torch.float16: r/k/v/u in half precision, the decay ew stays float32


def _kwargs():
    """Keyword arguments for chunk_rwkv6. Older fla versions have head_first (default True, i.e. [B,H,T,K]); newer ones use [B,T,H,K]."""
    global _KW
    if _KW is None:
        p = inspect.signature(chunk_rwkv6).parameters
        _KW = {'scale': 1.0}                 # must be 1.0; the fla default is K**-0.5
        if 'head_first' in p:
            _KW['head_first'] = False
    return _KW


def run_chunk_rwkv6(B, T, C, H, r, k, v, w, u):
    """Same arguments as RUN_CUDA_RWKV6: r/k/v/w are [B,T,C], w is the raw value before -exp, u is [H,N]. Returns [B,T,C] float32."""
    if chunk_rwkv6 is None:
        raise ImportError(f'WKV_KERNEL="chunk" requires flash-linear-attention: {_ERR}')
    N = C // H
    f = lambda x: x.float().contiguous().view(B, T, H, N)
    r, k, v = f(r), f(k), f(v)
    ew = (-torch.exp(w.float())).contiguous().view(B, T, H, N)
    u = u.float().contiguous().view(H, N)
    kw = _kwargs()
    dt = WKV_DTYPE
    if dt is not None:
        r, k, v = r.to(dt), k.to(dt), v.to(dt)

    if FUSE_BIDIR:
        fl = lambda x: x.flip(1)
        cat = lambda x: torch.cat([x, fl(x)], dim=2).contiguous()          # [B,T,2H,N]
        u2 = torch.cat([u, torch.zeros_like(u)], dim=0).contiguous()       # u = 0 for the backward half
        if dt is not None:
            u2 = u2.to(dt)
        y = chunk_rwkv6(cat(r), cat(k), cat(v), cat(ew), u2, **kw)[0].float()
        return (y[:, :, :H] + y[:, :, H:].flip(1)).reshape(B, T, C)

    uu = u.to(dt) if dt is not None else u
    y1 = chunk_rwkv6(r, k, v, ew, uu, **kw)[0].float()
    fl = lambda x: x.flip(1).contiguous()
    y2 = chunk_rwkv6(fl(r), fl(k), fl(v), fl(ew), torch.zeros_like(uu), **kw)[0].float()
    return (y1 + y2.flip(1)).reshape(B, T, C)
