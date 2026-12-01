"""双向 WKV6 的分块并行实现（基于 flash-linear-attention 的 chunk_rwkv6），用来替换 cuda/wkv6_cuda.cu 的串行核。

安装：pip install flash-linear-attention
      Windows 还需要 Triton：pip install triton-windows（版本要和 torch 匹配，见 triton-windows 的说明）

与 wkv6_cuda.cu 的对应关系（ew = -exp(w)，衰减 d_t = exp(ew_t)）：
  正向扫描  y1_t = r_t · (S_{t-1} + u ⊙ k_t v_t^T),  S_t = diag(d_t) S_{t-1} + k_t v_t^T   ← 标准 RWKV6，即 chunk_rwkv6
  反向扫描  y2_t = r_t · S'_{t+1},                   S'_t = diag(d_t) S'_{t+1} + k_t v_t^T   ← 序列翻转后 u=0 的 chunk_rwkv6
  输出 y = y1 + y2
两者是同一个算子，只是计算顺序不同，结果应在浮点误差内一致（用 check_chunk.py 验证）。
反向传播由 fla 提供，也没有 T ≤ 4096 的限制。
"""
import inspect

import torch

try:
    from fla.ops.rwkv6 import chunk_rwkv6
    _ERR = None
except Exception as e:  # 没装 fla 时不影响原来的 cuda 核
    chunk_rwkv6, _ERR = None, e

_KW = None

# 推理加速开关（默认关闭，与已验证的实现完全相同；打开前先用 profile_rwkv.py 看输出差异）
FUSE_BIDIR = False   # True：正反两个方向拼到 head 维（H→2H）一次算完，调用次数减半、并行度翻倍；数学上等价
WKV_DTYPE = None     # None = float32；torch.bfloat16 / torch.float16：r/k/v/u 用半精度算，衰减 ew 保持 float32


def _kwargs():
    """fla 不同版本的参数不一样：旧版有 head_first（默认 True，即 [B,H,T,K]），新版默认 [B,T,H,K]。"""
    global _KW
    if _KW is None:
        p = inspect.signature(chunk_rwkv6).parameters
        _KW = {'scale': 1.0}                 # 必须显式给 1.0，fla 默认是 K**-0.5
        if 'head_first' in p:
            _KW['head_first'] = False
    return _KW


def run_chunk_rwkv6(B, T, C, H, r, k, v, w, u):
    """参数和 RUN_CUDA_RWKV6 完全相同：r/k/v/w 为 [B,T,C]，w 是 -exp 之前的原始值，u 为 [H,N]。返回 [B,T,C] float32。"""
    if chunk_rwkv6 is None:
        raise ImportError(f'WKV_KERNEL="chunk" 需要 flash-linear-attention：{_ERR}')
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
        u2 = torch.cat([u, torch.zeros_like(u)], dim=0).contiguous()       # 反向那一半 u=0
        if dt is not None:
            u2 = u2.to(dt)
        y = chunk_rwkv6(cat(r), cat(k), cat(v), cat(ew), u2, **kw)[0].float()
        return (y[:, :, :H] + y[:, :, H:].flip(1)).reshape(B, T, C)

    uu = u.to(dt) if dt is not None else u
    y1 = chunk_rwkv6(r, k, v, ew, uu, **kw)[0].float()
    fl = lambda x: x.flip(1).contiguous()
    y2 = chunk_rwkv6(fl(r), fl(k), fl(v), fl(ew), torch.zeros_like(uu), **kw)[0].float()
    return (y1 + y2.flip(1)).reshape(B, T, C)
