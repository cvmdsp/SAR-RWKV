
import os
import warnings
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

# ===== Initialization (RWKV-style token shift, depth-dependent decay) =====
# As in RWKV-6 / Vision-RWKV: with r = 1 - l/N (l and N, see DEPTH_INDEX),
# channel index c and ramp_c = c/C, the token-shift coefficients are initialized as
#   SSM: mu_k = 1 - ramp^r,  mu_v = 1 - (ramp^r + 0.3*(l/(N-1))),  mu_r = 1 - ramp^(0.5 r)
#   CFM: mu_k = mu_r = 1 - ramp^r
# In shallow blocks (r ~ 1) the channels range from 'all neighbour' to 'all self'; deeper blocks (r -> 0) lean to 'self'.
# Mixing: x + mu * (shift(x) - x), as in RWKV-6.
CLASSIC_SHIFT_SSM = True    # False: constant SSM token-shift coefficients 0.9 / 0.9 / 0.6
CLASSIC_SHIFT_CFM = True    # False: no token shift in CFM
MIX_GATE = 'none'           # 'none': no output gate g in CFM, the CFM output is the AFF output
                            # 'depth': keep g, initialized to 1 - l/N
DEPTH_INDEX = 'block'       # 'block': l is the block index 0..23 over the whole network, N = 24 (as in RWKV / Vision-RWKV);
                            #          the depth-dependent initialization of token shift, decay w, u and g varies per block
                            # 'module': l is the RWKVM index 0..3, N = 4; the 6 blocks of one RWKVM are initialized alike
GAMMA_ON_BRANCH = True      # True: x = x + γ⊙F(LN(x)) (layer scale on the branch, as in Vision-RWKV)
                            # False: x = γ⊙x + F(LN(x)) (γ on the residual)
FIX_LN0 = True              # True: ln0 only in the first block of the network (as in RWKV)
                            # False: ln0 in each of the 6 blocks of RWKVM1
LEARNABLE_RHO = True       # True: the Top-K retention ratio ρ is learned with a straight-through estimator (STE)
                            # set by train.py --learn_rho; the forward pass is a hard Top-K in both cases

RHO_TAU = 0.05              # temperature of the soft mask used for the gradient (smaller = closer to the hard threshold)


def classic_maa(n_embd, layer_id, n_layer):
    """Returns (ramp, ratio_0_to_1, r) with r = ratio_1_to_almost0, as in the RWKV-6 code."""
    ratio_0_to_1 = layer_id / max(n_layer - 1, 1)
    ratio_1_to_almost0 = 1.0 - layer_id / n_layer
    ddd = torch.arange(n_embd, dtype=torch.float32).reshape(1, 1, n_embd) / n_embd
    return ddd, ratio_0_to_1, ratio_1_to_almost0

# CUDA WKV kernel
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

WKV_KERNEL = 'chunk'          # 'cuda': serial kernel cuda/wkv6_cuda.cu; 'chunk': chunk-parallel (wkv_chunk.py, needs flash-linear-attention)


def RUN_CUDA_RWKV6(B, T, C, H, r, k, v, w, u):
    if WKV_KERNEL == 'chunk':
        from wkv_chunk import run_chunk_rwkv6
        return run_chunk_rwkv6(B, T, C, H, r, k, v, w, u)
    return WKV_6.apply(B, T, C, H, r, k, v, w, u)


def q_shift_multihead(input, shift_pixel=1, head_dim=HEAD_SIZE,
                      patch_resolution=None, with_cls_token=False):
    """
    Multi-head token shift:
    the channel groups of each head are shifted in different spatial directions.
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
    # shifts in four directions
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
    Adaptive Frequency Mixing (AFM): reweights radial bands of the 2-D DCT spectrum.
    """

    def __init__(self, channels, num_freq_bands=4):
        super(AdaptiveFrequencyMixer, self).__init__()
        self.channels = channels
        self.num_freq_bands = num_freq_bands

        # register_buffer instead of None, so the cache is not re-created
        self.register_buffer('dct_matrix_h_cached', None, persistent=False)
        self.register_buffer('dct_matrix_w_cached', None, persistent=False)
        self.register_buffer('current_h', torch.tensor(0), persistent=False)
        self.register_buffer('current_w', torch.tensor(0), persistent=False)

        # static band weights
        self.freq_weights = nn.Parameter(torch.ones(num_freq_bands, channels))

        # content-adaptive band gate
        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, num_freq_bands * channels, 1),
            nn.Sigmoid()
        )

        # output projection
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1)
        )

    def create_dct_matrix(self, N, device):
        """DCT-II transform matrix, created directly on the target device."""
        n = torch.arange(N, dtype=torch.float32, device=device).reshape((1, N))
        k = torch.arange(N, dtype=torch.float32, device=device).reshape((N, 1))
        dct_matrix = torch.sqrt(torch.tensor(2.0 / N, device=device)) * torch.cos(
            math.pi * k * (2 * n + 1) / (2 * N))
        dct_matrix[0, :] = 1 / math.sqrt(N)
        return dct_matrix

    def get_dct_matrices(self, H, W, device):
        """Cache the DCT matrices for the current input size."""
        # rebuild the cache only if the size changed
        # compare with the cached matrix size instead of .item() (avoids a GPU sync)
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
        Batched 2-D DCT of all channels.
        x: [B, C, H, W]
        Returns: [B, C, H, W]
        """
        B, C, H, W = x.shape
        dct_h, dct_w = self.get_dct_matrices(H, W, x.device)

        # reshape to [B*C, H, W] for batched matrix multiplication
        x_reshaped = x.reshape(B * C, H, W)

        # batched DCT: [H, H] @ [B*C, H, W] @ [W, W]^T
        # columns first: [B*C, H, W] @ [W, W]^T = [B*C, H, W]
        temp = torch.matmul(x_reshaped, dct_w.t())

        # then rows: [H, H] @ [B*C, H, W] = [B*C, H, W]
        result = torch.matmul(dct_h.unsqueeze(0), temp)

        return result.reshape(B, C, H, W)

    def idct_2d_batch(self, x):
        """
        Batched 2-D inverse DCT of all channels.
        x: [B, C, H, W]
        Returns: [B, C, H, W]
        """
        B, C, H, W = x.shape
        dct_h, dct_w = self.get_dct_matrices(H, W, x.device)

        # reshape to [B*C, H, W]
        x_reshaped = x.reshape(B * C, H, W)

        # batched IDCT: [H, H]^T @ [B*C, H, W] @ [W, W]
        temp = torch.matmul(dct_h.t().unsqueeze(0), x_reshaped)
        result = torch.matmul(temp, dct_w)

        return result.reshape(B, C, H, W)

    def get_band_masks(self, H, W, device):
        """
        Masks of all frequency bands.
        Returns: [num_freq_bands, H, W]
        """
        if not hasattr(self, '_band_masks_cache') or self._band_masks_cache.shape[-2:] != (H, W):
            h_coords = torch.arange(H, device=device).view(-1, 1).expand(H, W)
            w_coords = torch.arange(W, device=device).view(1, -1).expand(H, W)
            freq_dist = torch.sqrt((h_coords.float() / H) ** 2 + (w_coords.float() / W) ** 2)
            freq_dist = freq_dist / freq_dist.max()

            # masks of all bands at once
            band_indices = torch.arange(self.num_freq_bands, device=device).view(-1, 1, 1)
            lower = band_indices.float() / self.num_freq_bands
            upper = (band_indices.float() + 1) / self.num_freq_bands

            # [num_freq_bands, H, W]
            band_masks = ((freq_dist.unsqueeze(0) >= lower) &
                          (freq_dist.unsqueeze(0) < upper)).float()

            # the last band contains all remaining frequencies
            band_masks[-1] = (freq_dist >= (self.num_freq_bands - 1) / self.num_freq_bands).float()

            self._band_masks_cache = band_masks

        return self._band_masks_cache

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        """
        x: [B, C, H, W]
        Returns: [B, C, H, W] frequency-reweighted features
        """
        B, C, H, W = x.shape
        x = x.float()  # float32

        # 2-D DCT of all channels
        freq_map = self.dct_2d_batch(x)  # [B, C, H, W]

        # band masks
        band_masks = self.get_band_masks(H, W, x.device)  # [num_freq_bands, H, W]

        # content-adaptive band gate
        gate = self.freq_gate(x)  # [B, num_freq_bands * C, 1, 1]
        gate = gate.view(B, self.num_freq_bands, C, 1, 1)

        # combine static and content-adaptive band weights
        combined_weights = self.freq_weights.view(1, self.num_freq_bands, C, 1, 1) * gate
        # [B, num_freq_bands, C, 1, 1]

        # apply the weights of all bands
        # freq_map: [B, C, H, W] -> [B, 1, C, H, W]
        # band_masks: [num_freq_bands, H, W] -> [1, num_freq_bands, 1, H, W]
        # combined_weights: [B, num_freq_bands, C, 1, 1]

        freq_map_expanded = freq_map.unsqueeze(1)  # [B, 1, C, H, W]
        band_masks_expanded = band_masks.unsqueeze(0).unsqueeze(2)  # [1, num_freq_bands, 1, H, W]

        # weighted spectrum of each band [B, num_freq_bands, C, H, W]
        weighted_bands = freq_map_expanded * combined_weights * band_masks_expanded

        # sum over bands [B, C, H, W]
        weighted_freq = weighted_bands.sum(dim=1)

        # inverse DCT back to the spatial domain
        spatial_map = self.idct_2d_batch(weighted_freq)  # [B, C, H, W]

        # output projection
        enhanced = self.freq_proj(spatial_map)

        return enhanced


class AdaptiveFeatureFusion(nn.Module):
    """
    Adaptive Feature Fusion (AFF):
    global (channel) gate, local (spatial) gate and residual connection.
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        self.dim = dim

        # global gate (SE-like)
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim * 2, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim // reduction, dim * 2, 1),
            nn.Sigmoid()
        )

        # local gate
        self.local_gate = nn.Sequential(
            nn.Conv1d(dim * 2, dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim, 2, 1),
        )

        # feature enhancement
        self.enhance = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

        # learnable temperature
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x_dense, x_sparse):
        """n_head
        x_dense, x_sparse: [B, T, C]
        """
        B, T, C = x_dense.shape

        # concatenate the two branches
        x_cat = torch.cat([x_dense, x_sparse], dim=-1)  # [B, T, 2C]
        x_cat_t = x_cat.permute(0, 2, 1)  # [B, 2C, T]

        # global gate (channel attention)
        global_weights = self.global_gate(x_cat_t)  # [B, 2C, 1]
        global_weights = global_weights.permute(0, 2, 1)  # [B, 1, 2C]

        # apply the global gate
        x_cat_gated = x_cat * global_weights  # [B, T, 2C]

        # split the two branches
        x_dense_gated = x_cat_gated[:, :, :C]
        x_sparse_gated = x_cat_gated[:, :, C:]

        # local gate (spatial attention)
        x_cat_t = x_cat.permute(0, 2, 1)  # [B, 2C, T]
        local_logits = self.local_gate(x_cat_t)  # [B, 2, T]
        local_weights = torch.softmax(local_logits / self.temperature, dim=1)  # [B, 2, T]
        local_weights = local_weights.permute(0, 2, 1).unsqueeze(-1)  # [B, T, 2, 1]

        # stack the features
        x_stack = torch.stack([x_dense_gated, x_sparse_gated], dim=2)  # [B, T, 2, C]

        # locally weighted fusion
        output = (x_stack * local_weights).sum(dim=2)  # [B, T, C]

        # feature enhancement
        output = output + self.enhance(output)

        return output

class SparseRWKV_Branch(nn.Module):
    """Sparse Spatial Mix (SSM): bidirectional WKV with Top-K gated keys and data-dependent decay."""

    def __init__(self, n_embd, n_head, n_layer, layer_id, shift_pixel=1):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.shift_pixel = shift_pixel

        # sparsity (rho = sigmoid(sparse_ratio))
        self.sparse_ratio = nn.Parameter(torch.tensor(0.7))

        # token-shift parameters
        if CLASSIC_SHIFT_SSM:
            ddd, r01, r10 = classic_maa(n_embd, layer_id, n_layer)
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, r10))
            self.time_maa_v = nn.Parameter(1.0 - (torch.pow(ddd, r10) + 0.3 * r01))
            self.time_maa_r = nn.Parameter(1.0 - torch.pow(ddd, 0.5 * r10))
        else:
            self.time_maa_k = nn.Parameter(torch.ones(1, 1, n_embd) * 0.9)
            self.time_maa_v = nn.Parameter(torch.ones(1, 1, n_embd) * 0.9)
            self.time_maa_r = nn.Parameter(torch.ones(1, 1, n_embd) * 0.6)

        # ===== decay initialization =====
        with torch.no_grad():
            ratio_0_to_1 = self.layer_id / max(self.n_layer - 1, 1)

            # depth-dependent decay speed
            decay_speed = torch.ones(self.n_embd)
            for n in range(self.n_embd):
                decay_speed[n] = -6 + 5 * (n / (self.n_embd - 1)) ** (0.7 + 1.3 * ratio_0_to_1)
            self.time_decay = nn.Parameter(decay_speed.reshape(1, 1, self.n_embd))

            # data-dependent decay adjustment
            TIME_DECAY_EXTRA_DIM = 16
            self.time_decay_w1 = nn.Parameter(torch.zeros(self.n_embd, TIME_DECAY_EXTRA_DIM))
            self.time_decay_w2 = nn.Parameter(torch.zeros(TIME_DECAY_EXTRA_DIM, self.n_embd).uniform_(-1e-2, 1e-2))

            # bonus u (time_faaaa)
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
        """Top-K gate on the keys. LEARNABLE_RHO=False: rho gets no gradient.
        LEARNABLE_RHO=True: straight-through estimator. The forward pass is a hard Top-K
        (keeps the ~rho*T positions with the largest importance); the backward pass uses the gradient of
        sigmoid((q-(1-rho))/tau), where q=(rank+0.5)/T is the importance quantile, so that rho gets a gradient."""
        B, T, C = x.shape
        if not LEARNABLE_RHO:
            with torch.no_grad():
                importance = torch.norm(x, dim=-1, keepdim=False)  # [B, T]
                k = max(1, int(T * torch.sigmoid(self.sparse_ratio).item()))
                _, topk_indices = torch.topk(importance, k, dim=1, sorted=False)
                mask = torch.zeros(B, T, 1, device=x.device, dtype=x.dtype)
                mask.scatter_(1, topk_indices.unsqueeze(-1), 1.0)
            return mask

        rho = torch.sigmoid(self.sparse_ratio.float())                  # retention ratio, with gradient
        with torch.no_grad():
            importance = torch.norm(x.float(), dim=-1)                  # [B, T]
            rank = importance.argsort(dim=1).argsort(dim=1).float()     # 0..T-1, larger = more important
            q = (rank + 0.5) / T                                        # uniform in (0, 1)
            hard = (q >= 1.0 - rho.detach()).float()
            hard = torch.maximum(hard, (rank == T - 1).float())         # keep at least one position
        soft = torch.sigmoid((q - (1.0 - rho)) / RHO_TAU)
        mask = hard + soft - soft.detach()                              # forward: hard, backward: soft
        return mask.unsqueeze(-1).to(x.dtype)

    def forward(self, x, patch_resolution):
        B, T, C = x.size()

        # token shift
        xx = q_shift_multihead(x, shift_pixel=self.shift_pixel,
                               head_dim=self.head_size, patch_resolution=patch_resolution) - x

        xk = x + xx * self.time_maa_k
        xv = x + xx * self.time_maa_v
        xr = x + xx * self.time_maa_r

        r = self.receptance(xr)
        k = self.key(xk)
        v = self.value(xv)

        # sparse gate
        sparse_mask = self.sparse_gate(k)
        k = k * sparse_mask

        # ===== data-dependent decay =====
        xw = x
        ww = torch.tanh(xw @ self.time_decay_w1) @ self.time_decay_w2
        w = self.time_decay + ww
        # ====================================

        # WKV with the learnable bonus u
        x = RUN_CUDA_RWKV6(B, T, C, self.n_head, r, k, v, w, u=self.time_faaaa)

        x = self.ln_x(x)
        x = self.output(x)
        return x

class ImprovedVRWKV_ChannelMix(nn.Module):
    """
    Channel Frequency Mixing (CFM):
    channel mixing and adaptive frequency mixing (AFM), fused by AFF.

    """

    def __init__(self, n_embd, n_layer, layer_id, hidden_rate=4,
                  num_freq_bands=4, shuffle_mode='after'):
        super().__init__()
        self.layer_id = layer_id
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.shuffle_mode = shuffle_mode

        hidden_sz = hidden_rate * n_embd

        # channel-mixing branch
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance.init_scale = 0
        self.value.init_scale = 0

        # token shift (as in RWKV ChannelMix)
        if CLASSIC_SHIFT_CFM:
            ddd, _, r10 = classic_maa(n_embd, layer_id, n_layer)
            self.time_maa_k = nn.Parameter(1.0 - torch.pow(ddd, r10))
            self.time_maa_r = nn.Parameter(1.0 - torch.pow(ddd, r10))

        # adaptive frequency mixing branch
        self.freq_mixer = AdaptiveFrequencyMixer(
            channels=n_embd,
            num_freq_bands=num_freq_bands
        )

        # fusion of the two branches
        self.branch_weights = nn.Parameter(torch.tensor([0.5, 0.5]))

        # depth-dependent gate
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

        # branch 1: adaptive frequency mixing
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

        # branch 2: channel mixing
        if CLASSIC_SHIFT_CFM:
            if patch_resolution is None:
                hw = int(math.sqrt(T))
                patch_resolution = (hw, hw)
            xx = q_shift_multihead(shortcut_for_branches, shift_pixel=1,
                                   patch_resolution=patch_resolution) - shortcut_for_branches
            xk = shortcut_for_branches + xx * self.time_maa_k
            xr = shortcut_for_branches + xx * self.time_maa_r
        else:
            xr, xk = shortcut_for_branches, shortcut_for_branches  # same input
        k = self.key(xk)
        k = torch.square(torch.relu(k))
        kv = self.value(k)
        r = torch.sigmoid(self.receptance(xr))
        x_rwkv = r * kv

        out = self.fusion(x_rwkv,x_freq)

        # gated output
        if MIX_GATE == 'depth':
            out = out * self.mix_gate + shortcut * (1 - self.mix_gate)

        return out

class RWKV_Block(nn.Module):
    """RWKV block: SSM + CFM."""

    def __init__(self, n_embd, n_head, n_layer, layer_id,
                 shift_mode='q_shift_multihead', shift_pixel=1,
                 drop_path=0., hidden_rate=3, init_mode='fancy',
                 post_norm=False, with_cp=False, is_first=None):
        super().__init__()
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # is_first is given by BasicLayer; fall back to layer_id == 0 if None
        self.has_ln0 = (self.layer_id == 0) if is_first is None else is_first
        if self.has_ln0:
            self.ln0 = nn.LayerNorm(n_embd)

        # spatial mixing (SSM)
        self.att = SparseRWKV_Branch(
            n_embd, n_head, n_layer, layer_id,
            shift_pixel=shift_pixel
        )

        # channel mixing (CFM)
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
            # returns (layer_id, n_layer) for the depth-dependent initialization
            if DEPTH_INDEX == 'block':          # assumes equal depths, e.g. [6, 6, 6, 6]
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
    """Residual group of RWKV blocks (RWKVM)."""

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

    def __init__(self, img_size=64, patch_size=1, in_chans=3,
                 embed_dim=64, depths=[6, 6, 6, 6], mlp_ratio=4.,
                 shift_mode='q_shift_multihead', init_mode='fancy',
                 shift_pixel=1, hidden_rate=3,
                 post_norm=False, with_cp=False,
                 drop_rate=0.1, drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, img_range=1., resi_connection='3conv',
                 **kwargs):
        super().__init__()

        num_in_ch = in_chans
        num_out_ch = in_chans
        self.img_range = img_range

        # image normalization
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)

        self.mlp_ratio = mlp_ratio

        # 1. shallow feature extraction
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # 2. deep feature extraction
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim

        # patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # patch unembedding
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # build the RWKVM layers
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

        # last convolution of the deep feature extraction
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

        # 3. image reconstruction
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

        # image normalization
        x_normalized = x * self.img_range

        # shallow features
        x_first = self.conv_first(x_normalized)

        # deep features
        res = self.conv_after_body(self.forward_features(x_first)) + x_first

        # reconstruction
        x_denoised = self.conv_last(res)

        # de-normalization
        output = x_denoised / self.img_range

        # clamp the output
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


# ===== Training helpers (learnable rho) =====
def make_param_groups(model, lr=1e-4, weight_decay=1e-4, rho_lr=1e-3):
    """AdamW parameter groups: sparse_ratio in its own group without weight decay (which would pull rho to 0.5) and with lr rho_lr."""
    rho_p, others = [], []
    for n, p in model.named_parameters():
        (rho_p if n.endswith('sparse_ratio') else others).append(p)
    return [{'params': others, 'lr': lr, 'weight_decay': weight_decay},
            {'params': rho_p, 'lr': rho_lr, 'weight_decay': 0.0}]


def get_rhos(model):
    """Returns {block name: rho} with rho = sigmoid(sparse_ratio)."""
    return {n[:-len('.att.sparse_ratio')]: float(torch.sigmoid(p.detach()))
            for n, p in model.named_parameters() if n.endswith('.att.sparse_ratio')}


# ============================================================
# Quick test
# ============================================================

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("SAR-RWKV")
    print("SSM + CFM")
    print("=" * 60)

    # build the model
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

    # test forward pass
    x = torch.randn(1, 1, 256, 256).to(device)
    print(f"\nInput shape: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"Output shape: {output.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    print("\n" + "=" * 60)
    print("Architecture:")
    print("=" * 60)
    print("Spatial mixing: SSM (sparse bidirectional WKV)")
    print("Channel mixing: CFM (channel mixing + AFM, fused by AFF)")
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