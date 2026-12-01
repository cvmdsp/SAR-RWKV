
import os
import warnings
# 根据你的GPU设置对应的架构
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load
import numpy as np
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange
import math


HEAD_SIZE = 24
T_MAX = 4096

# ===== RWKV 经典 token-shift 初始化（model.py 的改写版，其余结构不变）=====
# 与 RWKV-6 / Vision-RWKV / URWKV 相同：设 r = 1 - l/N（l、N 的取法见下面的 DEPTH_INDEX），
# c 为通道序号、ramp_c = c/C，则 token-shift 系数初始化为
#   SSM: mu_k = 1 - ramp^r,  mu_v = 1 - (ramp^r + 0.3*(l/(N-1))),  mu_r = 1 - ramp^(0.5 r)
#   CFM: mu_k = mu_r = 1 - ramp^r（CFM 新增 token-shift，原 model.py 的 CFM 没有）
# 浅层（r≈1）各通道从"全取邻居"到"全取自身"线性分布，越深（r→0）越偏向取自身。
# 混合公式沿用 model.py / RWKV-6 的写法：x + mu * (shift(x) - x)。
CLASSIC_SHIFT_SSM = True    # False：SSM 用原来的常数 0.9 / 0.9 / 0.6
CLASSIC_SHIFT_CFM = True    # False：CFM 不做 token-shift（与原 model.py 相同）
MIX_GATE = 'none'           # 'none'：去掉 CFM 的门控 g，CFM 输出 = AFF 输出
                            # 'depth'：保留 g，初始化为 1 - l/N（与原 model.py 相同）
DEPTH_INDEX = 'block'       # 'block'：l 为全网 block 序号 0..23、N=24（RWKV / Vision-RWKV 的做法），
                            #          token-shift、衰减 w、u、g 的深度初始化都按 block 逐个变化
                            # 'module'：l 为 RWKVM 序号 0..3、N=4，同一 RWKVM 内 6 个 block 相同（原 model.py）
GAMMA_ON_BRANCH = True      # True：x = x + γ⊙F(LN(x))（Vision-RWKV / URWKV 的 layer scale 写法）
                            # False：x = γ⊙x + F(LN(x))（原 model.py：γ 乘在残差上）
FIX_LN0 = True              # True：ln0 只加在全网第一个 block（RWKV 的做法）
                            # False：RWKVM1 的 6 个 block 每个都对残差流做一次 ln0（原 model.py 的行为）
LEARNABLE_RHO = True       # True：Top-K 保留比例 ρ 用直通估计（STE）变成可学习（与 model_learnrho.py 相同）
                            # 训练时由 train.py --learn_rho 打开；推理时保持 False 即可
                            # （前向都是硬 Top-K，与可学习版至多差 1 个位置）
RHO_TAU = 0.05              # 软 mask 的温度：越小越接近硬阈值


def classic_maa(n_embd, layer_id, n_layer):
    """返回 (ramp^r, ratio_0_to_1, r)，r = ratio_1_to_almost0。与 RWKV-6 源码一致。"""
    ratio_0_to_1 = layer_id / max(n_layer - 1, 1)
    ratio_1_to_almost0 = 1.0 - layer_id / n_layer
    ddd = torch.arange(n_embd, dtype=torch.float32).reshape(1, 1, n_embd) / n_embd
    return ddd, ratio_0_to_1, ratio_1_to_almost0

# 加载CUDA WKV算子
this_dir = os.path.dirname(os.path.abspath(__file__))
cpp_path = os.path.join(this_dir, 'cuda', 'wkv6_op.cpp')
cu_path = os.path.join(this_dir, 'cuda', 'wkv6_cuda.cu')
def get_cuda_arch():
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability(0)
        return f"-gencode=arch=compute_{capability[0]}{capability[1]},code=sm_{capability[0]}{capability[1]}"
    return ""
wkv6_cuda = load(name="wkv6_v2_v9",
                 sources=[cpp_path, cu_path],
                 verbose=True,
                 extra_cuda_cflags=["-res-usage",
                                    "--use_fast_math",
                                    "-O3",
                                    "-Xptxas=-O3",
                                    "--extra-device-vectorization",
                                    f"-D_N_={HEAD_SIZE}",
                                    f"-D_T_={T_MAX}",
                                    get_cuda_arch()]
                 )


class WKV_6(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, T, C, H, r, k, v, w, u):
        r = r.contiguous().float()
        k = k.contiguous().float()
        v = v.contiguous().float()
        w = w.contiguous().float()
        u = u.contiguous().float()
        with torch.no_grad():
            ctx.B = B
            ctx.T = T
            ctx.C = C
            ctx.H = H
            assert r.is_contiguous()
            assert k.is_contiguous()
            assert v.is_contiguous()
            assert w.is_contiguous()
            assert u.is_contiguous()
            ew = (-torch.exp(w.float())).contiguous()
            ctx.save_for_backward(r, k, v, ew, u)
            y = torch.empty((B, T, C), device=r.device, dtype=torch.float32,
                            memory_format=torch.contiguous_format)
            wkv6_cuda.forward(B, T, C, H, r, k, v, ew, u, y)
            return y

    @staticmethod
    def backward(ctx, gy):
        with torch.no_grad():
            B = ctx.B
            T = ctx.T
            C = ctx.C
            H = ctx.H
            assert gy.is_contiguous()
            r, k, v, ew, u = ctx.saved_tensors
            gr = torch.empty((B, T, C), device=gy.device, requires_grad=False,
                             dtype=torch.float32, memory_format=torch.contiguous_format)
            gk = torch.empty((B, T, C), device=gy.device, requires_grad=False,
                             dtype=torch.float32, memory_format=torch.contiguous_format)
            gv = torch.empty((B, T, C), device=gy.device, requires_grad=False,
                             dtype=torch.float32, memory_format=torch.contiguous_format)
            gw = torch.empty((B, T, C), device=gy.device, requires_grad=False,
                             dtype=torch.float32, memory_format=torch.contiguous_format)
            gu = torch.empty((B, C), device=gy.device, requires_grad=False,
                             dtype=torch.float32, memory_format=torch.contiguous_format)
            wkv6_cuda.backward(B, T, C, H, r, k, v, ew, u, gy, gr, gk, gv, gw, gu)
            gu = torch.sum(gu, 0).view(H, C // H)
            return (None, None, None, None, gr, gk, gv, gw, gu)

WKV_KERNEL = 'chunk'          # 'cuda'：原来的串行核 cuda/wkv6_cuda.cu；'chunk'：分块并行（wkv_chunk.py，需要 flash-linear-attention）


def RUN_CUDA_RWKV6(B, T, C, H, r, k, v, w, u):
    if WKV_KERNEL == 'chunk':
        from wkv_chunk import run_chunk_rwkv6
        return run_chunk_rwkv6(B, T, C, H, r, k, v, w, u)
    return WKV_6.apply(B, T, C, H, r, k, v, w, u)


def q_shift_multihead(input, shift_pixel=1, head_dim=HEAD_SIZE,
                      patch_resolution=None, with_cls_token=False):
    """
    多头位移机制
    每个head的不同通道关注不同的空间方向
    """
    B, N, C = input.shape
    assert C % head_dim == 0
    assert head_dim % 4 == 0
    if with_cls_token:
        cls_tokens = input[:, [-1], :]
        input = input[:, :-1, :]
    input = input.transpose(1, 2).reshape(
        B, -1, head_dim, patch_resolution[0], patch_resolution[1])
    B, _, _, H, W = input.shape
    output = torch.zeros_like(input)
    # 四个方向的位移
    output[:, :, 0:int(head_dim):4, :, shift_pixel:W] = \
        input[:, :, 0:int(head_dim):4, :, 0:W - shift_pixel]
    output[:, :, 1:int(head_dim):4, :, 0:W - shift_pixel] = \
        input[:, :, 1:int(head_dim):4, :, shift_pixel:W]
    output[:, :, 2:int(head_dim):4, shift_pixel:H, :] = \
        input[:, :, 2:int(head_dim):4, 0:H - shift_pixel, :]
    output[:, :, 3:int(head_dim):4, 0:H - shift_pixel, :] = \
        input[:, :, 3:int(head_dim):4, shift_pixel:H, :]
    if with_cls_token:
        output = output.reshape(B, C, N - 1).transpose(1, 2)
        output = torch.cat((output, cls_tokens), dim=1)
    else:
        output = output.reshape(B, C, N).transpose(1, 2)
    return output


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x


class AdaptiveFrequencyMixer(nn.Module):
    """
    自适应频率混合模块
    """

    def __init__(self, channels, num_freq_bands=4):
        super(AdaptiveFrequencyMixer, self).__init__()
        self.channels = channels
        self.num_freq_bands = num_freq_bands

        # 使用register_buffer而不是None，避免重复创建
        self.register_buffer('dct_matrix_h_cached', None, persistent=False)
        self.register_buffer('dct_matrix_w_cached', None, persistent=False)
        self.register_buffer('current_h', torch.tensor(0), persistent=False)
        self.register_buffer('current_w', torch.tensor(0), persistent=False)

        # 频率分段自适应权重
        self.freq_weights = nn.Parameter(torch.ones(num_freq_bands, channels))

        # 频率门控网络
        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, num_freq_bands * channels, 1),
            nn.Sigmoid()
        )

        # 频率增强投影
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1)
        )

    def create_dct_matrix(self, N, device):
        """创建DCT变换矩阵 - 直接在目标设备上创建"""
        n = torch.arange(N, dtype=torch.float32, device=device).reshape((1, N))
        k = torch.arange(N, dtype=torch.float32, device=device).reshape((N, 1))
        dct_matrix = torch.sqrt(torch.tensor(2.0 / N, device=device)) * torch.cos(
            math.pi * k * (2 * n + 1) / (2 * N))
        dct_matrix[0, :] = 1 / math.sqrt(N)
        return dct_matrix

    def get_dct_matrices(self, H, W, device):
        """智能缓存管理"""
        # 检查是否需要更新缓存
        # 用缓存矩阵自身的尺寸判断，不用 .item()（.item() 每次都让 GPU 同步，也会打断 torch.compile）
        need_update_h = (self.dct_matrix_h_cached is None or
                         self.dct_matrix_h_cached.shape[0] != H or self.dct_matrix_h_cached.device != device)
        need_update_w = (self.dct_matrix_w_cached is None or
                         self.dct_matrix_w_cached.shape[0] != W or self.dct_matrix_w_cached.device != device)

        if need_update_h:
            self.dct_matrix_h_cached = self.create_dct_matrix(H, device)
            self.current_h = torch.tensor(H, device=device)

        if need_update_w:
            self.dct_matrix_w_cached = self.create_dct_matrix(W, device)
            self.current_w = torch.tensor(W, device=device)

        return self.dct_matrix_h_cached, self.dct_matrix_w_cached

    def dct_2d_batch(self, x):
        """
        批量二维DCT变换 - 一次处理所有通道
        x: [B, C, H, W]
        返回: [B, C, H, W]
        """
        B, C, H, W = x.shape
        dct_h, dct_w = self.get_dct_matrices(H, W, x.device)

        # 重塑为 [B*C, H, W] 以便批量矩阵乘法
        x_reshaped = x.reshape(B * C, H, W)

        # 批量DCT: [H, H] @ [B*C, H, W] @ [W, W]^T
        # 先做列变换: [B*C, H, W] @ [W, W]^T = [B*C, H, W]
        temp = torch.matmul(x_reshaped, dct_w.t())

        # 再做行变换: [H, H] @ [B*C, H, W] = [B*C, H, W]
        result = torch.matmul(dct_h.unsqueeze(0), temp)

        return result.reshape(B, C, H, W)

    def idct_2d_batch(self, x):
        """
        批量二维逆DCT变换 - 一次处理所有通道
        x: [B, C, H, W]
        返回: [B, C, H, W]
        """
        B, C, H, W = x.shape
        dct_h, dct_w = self.get_dct_matrices(H, W, x.device)

        # 重塑为 [B*C, H, W]
        x_reshaped = x.reshape(B * C, H, W)

        # 批量IDCT: [H, H]^T @ [B*C, H, W] @ [W, W]
        temp = torch.matmul(dct_h.t().unsqueeze(0), x_reshaped)
        result = torch.matmul(temp, dct_w)

        return result.reshape(B, C, H, W)

    def get_band_masks(self, H, W, device):
        """
        并行创建所有频段掩码
        返回: [num_freq_bands, H, W]
        """
        if not hasattr(self, '_band_masks_cache') or self._band_masks_cache.shape[-2:] != (H, W):
            h_coords = torch.arange(H, device=device).view(-1, 1).expand(H, W)
            w_coords = torch.arange(W, device=device).view(1, -1).expand(H, W)
            freq_dist = torch.sqrt((h_coords.float() / H) ** 2 + (w_coords.float() / W) ** 2)
            freq_dist = freq_dist / freq_dist.max()

            # 并行创建所有频段的掩码
            band_indices = torch.arange(self.num_freq_bands, device=device).view(-1, 1, 1)
            lower = band_indices.float() / self.num_freq_bands
            upper = (band_indices.float() + 1) / self.num_freq_bands

            # [num_freq_bands, H, W]
            band_masks = ((freq_dist.unsqueeze(0) >= lower) &
                          (freq_dist.unsqueeze(0) < upper)).float()

            # 最后一个频段包含所有剩余频率
            band_masks[-1] = (freq_dist >= (self.num_freq_bands - 1) / self.num_freq_bands).float()

            self._band_masks_cache = band_masks

        return self._band_masks_cache

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        """
        x: [B, C, H, W]
        返回: [B, C, H, W] 频率增强后的特征
        """
        B, C, H, W = x.shape
        x = x.float()  # 确保使用float32

        # 批量DCT变换到频率域 - 一次处理所有通道
        freq_map = self.dct_2d_batch(x)  # [B, C, H, W]

        # 获取频段掩码
        band_masks = self.get_band_masks(H, W, x.device)  # [num_freq_bands, H, W]

        # 内容自适应的频率门控
        gate = self.freq_gate(x)  # [B, num_freq_bands * C, 1, 1]
        gate = gate.view(B, self.num_freq_bands, C, 1, 1)

        # 结合静态和动态频率权重
        combined_weights = self.freq_weights.view(1, self.num_freq_bands, C, 1, 1) * gate
        # [B, num_freq_bands, C, 1, 1]

        # 并行应用所有频段的权重
        # freq_map: [B, C, H, W] -> [B, 1, C, H, W]
        # band_masks: [num_freq_bands, H, W] -> [1, num_freq_bands, 1, H, W]
        # combined_weights: [B, num_freq_bands, C, 1, 1]

        freq_map_expanded = freq_map.unsqueeze(1)  # [B, 1, C, H, W]
        band_masks_expanded = band_masks.unsqueeze(0).unsqueeze(2)  # [1, num_freq_bands, 1, H, W]

        # 并行计算所有频段的加权频率 [B, num_freq_bands, C, H, W]
        weighted_bands = freq_map_expanded * combined_weights * band_masks_expanded

        # 对所有频段求和 [B, C, H, W]
        weighted_freq = weighted_bands.sum(dim=1)

        # 批量逆DCT变换回空间域 - 一次处理所有通道
        spatial_map = self.idct_2d_batch(weighted_freq)  # [B, C, H, W]

        # 频率增强投影
        enhanced = self.freq_proj(spatial_map)

        return enhanced


class AdaptiveFeatureFusion(nn.Module):
    """
    自适应特征融合（推荐）
    结合全局门控、局部门控和残差连接
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        self.dim = dim

        # 全局门控（类似SENet）
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim * 2, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim // reduction, dim * 2, 1),
            nn.Sigmoid()
        )

        # 局部门控
        self.local_gate = nn.Sequential(
            nn.Conv1d(dim * 2, dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim, 2, 1),
        )

        # 特征增强
        self.enhance = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

        # 可学习的温度参数
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x_dense, x_sparse):
        """n_head
        x_dense, x_sparse: [B, T, C]
        """
        B, T, C = x_dense.shape

        # 拼接特征
        x_cat = torch.cat([x_dense, x_sparse], dim=-1)  # [B, T, 2C]
        x_cat_t = x_cat.permute(0, 2, 1)  # [B, 2C, T]

        # 全局门控（通道注意力）
        global_weights = self.global_gate(x_cat_t)  # [B, 2C, 1]
        global_weights = global_weights.permute(0, 2, 1)  # [B, 1, 2C]

        # 应用全局门控
        x_cat_gated = x_cat * global_weights  # [B, T, 2C]

        # 分离两个分支
        x_dense_gated = x_cat_gated[:, :, :C]
        x_sparse_gated = x_cat_gated[:, :, C:]

        # 局部门控（空间注意力）
        x_cat_t = x_cat.permute(0, 2, 1)  # [B, 2C, T]
        local_logits = self.local_gate(x_cat_t)  # [B, 2, T]
        local_weights = torch.softmax(local_logits / self.temperature, dim=1)  # [B, 2, T]
        local_weights = local_weights.permute(0, 2, 1).unsqueeze(-1)  # [B, T, 2, 1]

        # 堆叠特征
        x_stack = torch.stack([x_dense_gated, x_sparse_gated], dim=2)  # [B, T, 2, C]

        # 局部加权融合
        output = (x_stack * local_weights).sum(dim=2)  # [B, T, C]

        # 特征增强
        output = output + self.enhance(output)

        return output

class SparseRWKV_Branch(nn.Module):
    """稀疏RWKV分支 - 使用完整时间衰减机制"""

    def __init__(self, n_embd, n_head, n_layer, layer_id, shift_pixel=1):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.shift_pixel = shift_pixel

        # 稀疏度控制
        self.sparse_ratio = nn.Parameter(torch.tensor(0.7))

        # 稀疏分支的位移参数
        if CLASSIC_SHIFT_SSM:
            ddd, r01, r10 = classic_maa(n_embd, layer_id, n_layer)
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, r10))
            self.time_maa_v = nn.Parameter(1.0 - (torch.pow(ddd, r10) + 0.3 * r01))
            self.time_maa_r = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * r10))
        else:
            self.time_maa_k = nn.Parameter(torch.ones(1, 1, n_embd) * 0.9)
            self.time_maa_v = nn.Parameter(torch.ones(1, 1, n_embd) * 0.9)
            self.time_maa_r = nn.Parameter(torch.ones(1, 1, n_embd) * 0.6)

        # ===== 时间衰减初始化 =====
        with torch.no_grad():
            ratio_0_to_1 = self.layer_id / max(self.n_layer - 1, 1)

            # 层次化衰减速度
            decay_speed = torch.ones(self.n_embd)
            for n in range(self.n_embd):
                decay_speed[n] = -6 + 5 * (n / (self.n_embd - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
            self.time_decay = nn.Parameter(decay_speed.reshape(1, 1, self.n_embd))

            # 动态衰减调整参数
            TIME_DECAY_EXTRA_DIM = 16
            self.time_decay_w1 = nn.Parameter(torch.zeros(self.n_embd, TIME_DECAY_EXTRA_DIM))
            self.time_decay_w2 = nn.Parameter(torch.zeros(TIME_DECAY_EXTRA_DIM, self.n_embd).uniform_(-1e-2, 1e-2))

            # 添加time_faaaa参数（u）
            tmp = torch.zeros(self.n_embd)
            for n in range(self.n_embd):
                zigzag = ((n + 1) % 3 - 1) * 0.1
                tmp[n] = ratio_0_to_1 * (1 - (n / (self.n_embd - 1))) + zigzag
            self.time_faaaa = nn.Parameter(tmp.reshape(self.n_head, self.head_size))
        # ========================================================

        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.output = nn.Linear(n_embd, n_embd, bias=False)

        self.ln_x = nn.LayerNorm(n_embd)

    def sparse_gate(self, x):
        """Top-K 门控。LEARNABLE_RHO=False：与原 model.py 相同，ρ 无梯度。
        LEARNABLE_RHO=True：与 model_learnrho.py 相同的直通估计——前向是硬 Top-K
        （保留 importance 最大的约 ρT 个位置），反向把它看作 sigmoid((q-(1-ρ))/τ) 求导，
        q=(rank+0.5)/T 是按 importance 排名的分位数，这样 ρ 能拿到梯度。"""
        B, T, C = x.shape
        if not LEARNABLE_RHO:
            with torch.no_grad():
                importance = torch.norm(x, dim=-1, keepdim=False)  # [B, T]
                k = max(1, int(T * torch.sigmoid(self.sparse_ratio).item()))
                _, topk_indices = torch.topk(importance, k, dim=1, sorted=False)
                mask = torch.zeros(B, T, 1, device=x.device, dtype=x.dtype)
                mask.scatter_(1, topk_indices.unsqueeze(-1), 1.0)
            return mask

        rho = torch.sigmoid(self.sparse_ratio.float())                  # 保留比例，有梯度
        with torch.no_grad():
            importance = torch.norm(x.float(), dim=-1)                  # [B, T]
            rank = importance.argsort(dim=1).argsort(dim=1).float()     # 0..T-1，越大越重要
            q = (rank + 0.5) / T                                        # (0,1) 上均匀
            hard = (q >= 1.0 - rho.detach()).float()
            hard = torch.maximum(hard, (rank == T - 1).float())         # 至少保留 1 个位置
        soft = torch.sigmoid((q - (1.0 - rho)) / RHO_TAU)
        mask = hard + soft - soft.detach()                              # 前向 = hard，反向走 soft
        return mask.unsqueeze(-1).to(x.dtype)

    def forward(self, x, patch_resolution):
        B, T, C = x.size()

        # 使用更大位移距离
        xx = q_shift_multihead(x, shift_pixel=self.shift_pixel,
                               head_dim=self.head_size, patch_resolution=patch_resolution) - x

        xk = x + xx * self.time_maa_k
        xv = x + xx * self.time_maa_v
        xr = x + xx * self.time_maa_r

        r = self.receptance(xr)
        k = self.key(xk)
        v = self.value(xv)

        # 稀疏门控
        sparse_mask = self.sparse_gate(k)
        k = k * sparse_mask

        # ===== 动态时间衰减计算 =====
        xw = x  # 或者可以像密集分支一样: x + xx * time_maa_w
        ww = torch.tanh(xw @ self.time_decay_w1) @ self.time_decay_w2
        w = self.time_decay + ww
        # ====================================

        # WKV计算，使用可学习的u参数
        x = RUN_CUDA_RWKV6(B, T, C, self.n_head, r, k, v, w, u=self.time_faaaa)

        x = self.ln_x(x)
        x = self.output(x)
        return x

class ImprovedVRWKV_ChannelMix(nn.Module):
    """
    改进的RWKV通道混合层
    融合自适应频率混合和通道shuffle

    """

    def __init__(self, n_embd, n_layer, layer_id, hidden_rate=4,
                  num_freq_bands=4, shuffle_mode='after'):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.shuffle_mode = shuffle_mode

        hidden_sz = hidden_rate * n_embd

        # RWKV通道混合分支
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance.init_scale = 0
        self.value.init_scale = 0

        # 经典 token-shift（RWKV ChannelMix 的做法）
        if CLASSIC_SHIFT_CFM:
            ddd, _, r10 = classic_maa(n_embd, layer_id, n_layer)
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, r10))
            self.time_maa_r = nn.Parameter(1.0 - torch.pow(ddd, r10))

        # 自适应频率混合分支
        self.freq_mixer = AdaptiveFrequencyMixer(
            channels=n_embd,
            num_freq_bands=num_freq_bands
        )

        # 双分支融合权重
        self.branch_weights = nn.Parameter(torch.tensor([0.5, 0.5]))

        # 层衰减门控
        if MIX_GATE == 'depth':
            ratio = 1.0 - (layer_id / n_layer)
            self.mix_gate = nn.Parameter(torch.ones(1, 1, n_embd) * ratio)

        self.fusion = AdaptiveFeatureFusion(n_embd, reduction=4)

        self.conv_scale = nn.Parameter(torch.ones(n_embd))
        self.conv1b3 = nn.Sequential(
            nn.Conv2d(n_embd, n_embd, 1, stride=1),
            nn.InstanceNorm2d(n_embd),
            nn.GELU(),
        )
        self.conv1a3 = nn.Sequential(
            nn.Conv2d(n_embd, n_embd, 1, stride=1),
            nn.InstanceNorm2d(n_embd),
            nn.GELU(),
        )
        self.conv33 = nn.Sequential(
            nn.Conv2d(n_embd, n_embd, 3, stride=1, padding=1, bias=False, groups=n_embd),
            nn.InstanceNorm2d(n_embd),
            nn.SiLU(),
        )
    def forward(self, x, patch_resolution=None):
        B, T, C = x.size()
        shortcut = x

        shortcut_for_branches = shortcut

        # 分支1: 自适应频率混合
        if patch_resolution is not None:
            h, w = patch_resolution
            x_conv = shortcut.view(B, h, w, C).permute(0, 3, 1, 2).contiguous()
            out_conv = self.conv1a3(self.conv33(self.conv1b3(x_conv)))
            out_conv = out_conv.permute(0, 2, 3, 1).contiguous().view(B, T, C)
            shortcut_for_branches = out_conv * self.conv_scale + x

            x_freq_input = shortcut_for_branches.view(B, h, w, C).permute(0, 3, 1, 2).contiguous()
            x_freq = self.freq_mixer(x_freq_input)
            x_freq = x_freq.permute(0, 2, 3, 1).contiguous().view(B, T, C)

        else:
            h = w = int(math.sqrt(T))
            if h * w == T:
                x_freq_input = shortcut_for_branches.view(B, h, w, C).permute(0, 3, 1, 2).contiguous()
                x_freq = self.freq_mixer(x_freq_input)
                x_freq = x_freq.permute(0, 2, 3, 1).contiguous().view(B, T, C)
            else:
                x_freq = torch.zeros_like(x)

        # 分支2: RWKV通道混合
        if CLASSIC_SHIFT_CFM:
            if patch_resolution is None:
                hw = int(math.sqrt(T))
                patch_resolution = (hw, hw)
            xx = q_shift_multihead(shortcut_for_branches, shift_pixel=1,
                                   patch_resolution=patch_resolution) - shortcut_for_branches
            xk = shortcut_for_branches + xx * self.time_maa_k
            xr = shortcut_for_branches + xx * self.time_maa_r
        else:
            xr, xk = shortcut_for_branches, shortcut_for_branches  # 使用相同的输入
        k = self.key(xk)
        k = torch.square(torch.relu(k))
        kv = self.value(k)
        r = torch.sigmoid(self.receptance(xr))
        x_rwkv = r * kv

        out = self.fusion(x_rwkv,x_freq)

        # 层衰减融合
        if MIX_GATE == 'depth':
            out = out * self.mix_gate + shortcut * (1 - self.mix_gate)

        return out

class RWKV_Block(nn.Module):
    """RWKV块"""

    def __init__(self, n_embd, n_head, n_layer, layer_id,
                 shift_mode='q_shift_multihead', shift_pixel=1,
                 drop_path=0., hidden_rate=3, init_mode='fancy',
                 post_norm=False, with_cp=False, is_first=None):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # is_first 由 BasicLayer 给出；为 None 时退回原来的判断
        self.has_ln0 = (self.layer_id == 0) if is_first is None else is_first
        if self.has_ln0:
            self.ln0 = nn.LayerNorm(n_embd)

        # 改进的空间混合
        self.att = SparseRWKV_Branch(
            n_embd, n_head, n_layer, layer_id,
            shift_pixel=shift_pixel
        )

        # 改进的通道混合
        self.ffn = ImprovedVRWKV_ChannelMix(
            n_embd, n_layer, layer_id,
            hidden_rate=hidden_rate, num_freq_bands=6
        )

        self.post_norm = post_norm
        self.gamma1 = nn.Parameter(torch.ones(n_embd), requires_grad=True)
        self.gamma2 = nn.Parameter(torch.ones(n_embd), requires_grad=True)
        self.with_cp = with_cp

    def forward(self, x, patch_resolution=None):
        if self.has_ln0:
            x = self.ln0(x)
        if GAMMA_ON_BRANCH:
            if self.post_norm:
                x = x + self.drop_path(self.gamma1 * self.ln1(self.att(x, patch_resolution)))
                x = x + self.drop_path(self.gamma2 * self.ln2(self.ffn(x, patch_resolution)))
            else:
                x = x + self.drop_path(self.gamma1 * self.att(self.ln1(x), patch_resolution))
                x = x + self.drop_path(self.gamma2 * self.ffn(self.ln2(x), patch_resolution))
        elif self.post_norm:
            x = self.gamma1 * x + self.drop_path(self.ln1(self.att(x, patch_resolution)))
            x = self.gamma2 * x + self.drop_path(self.ln2(self.ffn(x, patch_resolution)))
        else:
            x = self.gamma1 * x + self.drop_path(self.att(self.ln1(x), patch_resolution))
            x = self.gamma2 * x + self.drop_path(self.ffn(self.ln2(x), patch_resolution))
        return x


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, n_head, n_layer, layer_id,
                 shift_mode='q_shift_multihead', init_mode='fancy', shift_pixel=1,
                 drop_path=0., hidden_rate=3, post_norm=False, with_cp=False,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        def ids(i):
            # 返回 (用于深度初始化的 layer_id, n_layer)
            if DEPTH_INDEX == 'block':          # 假定各 RWKVM 的 block 数相同（depths=[6,6,6,6]）
                return layer_id * depth + i, n_layer * depth
            return layer_id, n_layer

        self.blocks = nn.ModuleList([
            RWKV_Block(
                n_embd=dim, n_head=n_head, n_layer=ids(i)[1], layer_id=ids(i)[0],
                shift_mode=shift_mode, shift_pixel=shift_pixel,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                hidden_rate=hidden_rate, init_mode=init_mode,
                post_norm=post_norm, with_cp=with_cp,
                is_first=(layer_id == 0 and i == 0) if FIX_LN0 else (layer_id == 0),
            )
            for i in range(depth)
        ])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class RWKV_RSTB(nn.Module):
    """残差RWKV Transformer块"""

    def __init__(self, dim, input_resolution, depth, n_head, n_layer, layer_id,
                 shift_mode='q_shift_multihead', init_mode='fancy', shift_pixel=1,
                 drop_path=0., hidden_rate=3, post_norm=False, with_cp=False,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim, input_resolution=input_resolution, depth=depth, n_head=n_head,
            n_layer=n_layer, layer_id=layer_id, shift_mode=shift_mode, init_mode=init_mode,
            shift_pixel=shift_pixel, drop_path=drop_path, hidden_rate=hidden_rate,
            post_norm=post_norm, with_cp=with_cp, norm_layer=norm_layer,
            downsample=downsample, use_checkpoint=use_checkpoint
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1)
            )

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


class RWKV_LRRNet(nn.Module):
    """
    改进的RWKV低秩迭代去噪网络
    集成了双RWKV分支空间混合和自适应频率通道混合
    """

    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=64, depths=[6, 6, 6, 6], mlp_ratio=4.,
                 shift_mode='q_shift_multihead', init_mode='fancy',
                 shift_pixel=1, hidden_rate=3,
                 post_norm=False, with_cp=False,
                 drop_rate=0.1, drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, img_range=1., resi_connection='1conv',
                 **kwargs):
        super().__init__()

        num_in_ch = in_chans
        num_out_ch = in_chans
        self.img_range = img_range

        # 图像归一化
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)

        self.mlp_ratio = mlp_ratio

        # 1. 浅层特征提取
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # 2. 深层特征提取
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim

        # Patch嵌入
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # Patch反嵌入
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # DropPath衰减
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 构建RWKV-LRR层
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RWKV_RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                n_head=2,
                n_layer=self.num_layers,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                layer_id=i_layer,
                shift_mode=shift_mode,
                init_mode=init_mode,
                shift_pixel=shift_pixel,
                hidden_rate=hidden_rate,
                post_norm=post_norm,
                with_cp=with_cp,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        # 深层特征提取的最后一个卷积层
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1)
            )

        # 3. 图像重建
        self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if getattr(m, 'init_scale', 1) == 0:
                nn.init.constant_(m.weight, 0)
            else:
                trunc_normal_(m.weight, std=0.02 * getattr(m, 'init_scale', 1))
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size)

        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x):
        H, W = x.shape[2:]

        # 图像归一化
        x_normalized = x * self.img_range

        # 浅层特征提取
        x_first = self.conv_first(x_normalized)

        # 深层特征提取
        res = self.conv_after_body(self.forward_features(x_first)) + x_first

        # 图像重建
        x_denoised = self.conv_last(res)

        # 反归一化
        output = x_denoised / self.img_range

        # 确保输出在合理范围
        output = torch.clamp(output, 0, 1)

        return output

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        flops += H * W * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops() if hasattr(layer, 'flops') else 0
        flops += H * W * 3 * self.embed_dim * self.embed_dim
        return flops


# ===== 训练辅助函数（可学习 ρ）=====
def make_param_groups(model, lr=1e-4, weight_decay=1e-4, rho_lr=1e-3):
    """AdamW 参数组：sparse_ratio 单独一组，不加 weight decay（否则被拉向 ρ=0.5），学习率 rho_lr。"""
    rho_p, others = [], []
    for n, p in model.named_parameters():
        (rho_p if n.endswith('sparse_ratio') else others).append(p)
    return [{'params': others, 'lr': lr, 'weight_decay': weight_decay},
            {'params': rho_p, 'lr': rho_lr, 'weight_decay': 0.0}]


def get_rhos(model):
    """返回 {block 名: ρ}，ρ = sigmoid(sparse_ratio)。"""
    return {n[:-len('.att.sparse_ratio')]: float(torch.sigmoid(p.detach()))
            for n, p in model.named_parameters() if n.endswith('.att.sparse_ratio')}


# ============================================================
# 10. 测试和使用示例
# ============================================================

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("改进的RWKV-LRR低秩迭代去噪网络")
    print("双RWKV分支 + 自适应频率混合")
    print("=" * 60)

    # 创建模型
    model = RWKV_LRRNet(
        img_size=256,
        patch_size=1,
        in_chans=1,
        embed_dim=48,
        depths=[6, 6, 6, 6],
        mlp_ratio=2.,
        shift_mode='q_shift_multihead',
        init_mode='fancy',
        shift_pixel=1,
        hidden_rate=3,
        post_norm=False,
        with_cp=False,
        drop_rate=0.1,
        drop_path_rate=0.1,
        img_range=1.,
        resi_connection='3conv',
    ).to(device)

    # 测试前向传播
    x = torch.randn(1, 1, 256, 256).to(device)
    print(f"\n输入形状: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"输出形状: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    print("\n" + "=" * 60)
    print("模型架构总结:")
    print("=" * 60)
    print("空间混合: 双RWKV分支 (密集全局 + 稀疏局部)")
    print("通道混合: 自适应频率混合 + RWKV通道混合")
    print("=" * 60)


    from thop import profile, clever_format
    import time
    x = torch.zeros((1, 1, 128, 128)).type(torch.FloatTensor).cuda()
    model = model
    # print(model)
    model.cuda()

    since = time.time()
    y = model(x)
    print("time", time.time() - since)

    flops, params = profile(model, inputs=(x,))
    flops, params = clever_format([flops, params], '%.3f')
    print('flops', flops)
    print('params', params)