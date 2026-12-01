import os
import os
import argparse
import math

# 在 import torch 之前添加
os.environ['PYTHONWARNINGS'] = 'ignore'

import warnings
warnings.filterwarnings('ignore')
import cv2
import random
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.backends import cudnn
from torch.utils.data import Dataset, DataLoader
import PIL
# if not hasattr(PIL, '__version__'):
#     # 手动创建兼容属性
#     PIL.__version__ = getattr(PIL, '_version', 'unknown')
#     PIL.PILLOW_VERSION = PIL.__version__

# 现在可以安全导入
from torchmetrics.image import StructuralSimilarityIndexMeasure
import setuptools  # 必须先导入setuptools来修补distutils
import distutils._msvccompiler  # 强制加载该模块
from torchvision.utils import save_image
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_np
import pytorch_msssim

# ============================================================
# 1. 数据集定义：仅加载GT图像，在线加Gamma噪声
# ============================================================
def add_gamma_noise(image, L=None):
    if L is None:
        L = int(np.random.choice([1, 2, 3, 4]))
    assert isinstance(L, int)
    img_max = np.max(image)

    img_size_numpy=image.shape
    rows=img_size_numpy[0]
    columns=img_size_numpy[1]
    s = np.zeros((1,rows, columns))
    for k in range(0,L):
        gamma = np.abs( np.random.randn(1,rows,columns) + np.random.randn(1,rows,columns)*1j )**2/2
        s = s + gamma
    s_amplitude = np.sqrt(s/L).squeeze(0)
    if len(image.shape) >= 3:
        s_amplitude = s_amplitude[:, :, np.newaxis]

    noisy_image = np.multiply(image, s_amplitude)
    # mean = 0
    # img_p5 = np.percentile(image, 50)
    # std = noise_level * img_p5
    # noise = np.random.normal(mean, std, image.shape)
    # noisy_image = image + noise
    return np.clip(noisy_image, 0, img_max)

# ===== 空间相关斑点 =====
# CORR_SPECKLE=False：训练集用逐像素独立的斑点（add_gamma_noise）。
# CORR_SPECKLE=True：训练集改用空间相关斑点（add_corr_gamma_noise），验证集仍用独立斑点；
#                    论文 Table IX 的四个 ρ 初值模型用的是这个设置。
CORR_SPECKLE = True
CORR_P_WHITE = 0.3      # 以这个概率取 σ=0（独立斑点），保住模拟数据集上的性能
CORR_SIGMA_MAX = 1.5    # 其余情况 σ ~ U(0, CORR_SIGMA_MAX)；1.5 对应相邻像素强度相关系数约 0.8


def _corr_kernel(sigma):
    """与 gen_corr_speckle.py 相同的一维高斯核：平方和归一化为 1，平滑后复高斯场方差不变。"""
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return (k / np.sqrt(np.sum(k ** 2))).astype(np.float32), r


def add_corr_gamma_noise(image, L=None, sigma=None, p_white=None, sigma_max=None):
    """add_gamma_noise 的空间相关版本：先用高斯核平滑每一视的复高斯场，再按原方式求强度、
    L 视平均、开方得幅度、乘到干净图上、截断到干净图最大值。σ=0 时与 add_gamma_noise 完全相同。

    image: HxW 或 HxWxC，float
    L:     视数，None 时与原函数一样从 {1,2,3,4} 随机取
    sigma: 高斯核标准差（像素），None 时按 p_white / sigma_max 随机取
    """
    if L is None:
        L = int(np.random.choice([1, 2, 3, 4]))
    assert isinstance(L, int)
    if p_white is None:
        p_white = CORR_P_WHITE
    if sigma_max is None:
        sigma_max = CORR_SIGMA_MAX
    if sigma is None:
        sigma = 0.0 if np.random.rand() < p_white else float(np.random.uniform(0, sigma_max))
    img_max = np.max(image)
    rows, columns = image.shape[0], image.shape[1]

    if sigma > 0:
        k, pad = _corr_kernel(sigma)
    else:
        pad = 0
    s = np.zeros((rows, columns))
    for _ in range(L):
        re = np.random.randn(rows + 2 * pad, columns + 2 * pad).astype(np.float32)
        im = np.random.randn(rows + 2 * pad, columns + 2 * pad).astype(np.float32)
        if sigma > 0:
            # 先在扩大 pad 的场上滤波再裁掉边缘，避免边界填充引入额外相关
            re = cv2.sepFilter2D(re, -1, k, k, borderType=cv2.BORDER_REFLECT)[pad:-pad, pad:-pad]
            im = cv2.sepFilter2D(im, -1, k, k, borderType=cv2.BORDER_REFLECT)[pad:-pad, pad:-pad]
        s = s + (re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2) / 2
    s_amplitude = np.sqrt(s / L)
    if len(image.shape) >= 3:
        s_amplitude = s_amplitude[:, :, np.newaxis]

    noisy_image = np.multiply(image, s_amplitude)
    return np.clip(noisy_image, 0, img_max)


class SARTrainDataset(Dataset):
    def __init__(self, root, mode='train'):
        self.paths = sorted([
            os.path.join(root, f)
            for f in os.listdir(root)
            if f.lower().endswith(('.png', '.jpg', '.tif'))
        ])
        self.transform = transforms.ToTensor()
        self.mode = mode  # 'train' or 'val'

        if mode == 'valid' and len(self.paths) > 50:
            self.paths = random.sample(self.paths, 50)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.paths[idx]).convert('L'), dtype=np.float32) / 255.0

        h, w = img.shape
        target_size = (256, 256)

        # === Step 1: 填充或随机裁剪到 256×256 ===
        if h <= target_size[1] or w <= target_size[0]:
            top = (target_size[1] - h) // 2
            bottom = target_size[1] - h - top
            left = (target_size[0] - w) // 2
            right = target_size[0] - w - left
            img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                     borderType=cv2.BORDER_CONSTANT, value=0)
        elif h > target_size[1] or w > target_size[0]:
            # 训练集：随机裁剪
            if self.mode == 'train':
                top = np.random.randint(0, h - 255)
                left = np.random.randint(0, w - 255)
            else:
                # 验证集：中心裁剪
                top = (h - 256) // 2
                left = (w - 256) // 2
            img = img[top:top + 256, left:left + 256]

        # === Step 2: 添加 Gamma 噪声 ===
        if CORR_SPECKLE and self.mode == 'train':
            noisy = add_corr_gamma_noise(img)
        else:
            noisy = add_gamma_noise(img)

        if self.mode == 'train':
            # === Step 3: 再随机裁剪 64×64 patch（只用于训练）===
            patch_size = 64
            top = np.random.randint(0, 256 - patch_size + 1)
            left = np.random.randint(0, 256 - patch_size + 1)
            img_patch = img[top:top + patch_size, left:left + patch_size]
            noisy_patch = noisy[top:top + patch_size, left:left + patch_size]
        else:
            img_patch = img
            noisy_patch = noisy

        clean = self.transform(img_patch)
        noisy = self.transform(noisy_patch)
        return noisy.float(), clean.float()

class USARTrainDataset(Dataset):
    """
    SAR 图像去噪数据集
    文件结构:
        root/
        ├── GTruth/   # 干净图像
        ├── train/    # 训练噪声图像
        ├── val/      # 验证噪声图像
    """
    def __init__(self, root, mode='train'):
        self.mode = mode.lower()  # 'train' or 'val'
        assert self.mode in ['train', 'val'], "mode必须是 'train' 或 'val'"

        # 路径定义
        self.clean_root = os.path.join(root, "GTruth")
        self.noisy_root = os.path.join(root, self.mode)

        # 获取噪声图像路径列表
        self.noisy_paths = sorted([
            os.path.join(self.noisy_root, f)
            for f in os.listdir(self.noisy_root)
            if f.lower().endswith(('.png', '.jpg', '.tiff'))
        ])

        # 若验证集过大，可随机取50张
        if self.mode == 'val' and len(self.noisy_paths) > 50:
            self.noisy_paths = random.sample(self.noisy_paths, 50)

        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        # === Step 1: 读取图像 ===
        noisy_path = self.noisy_paths[idx]
        filename = os.path.basename(noisy_path)
        clean_path = os.path.join(self.clean_root, filename)

        # 检查clean是否存在
        if not os.path.exists(clean_path):
            raise FileNotFoundError(f"找不到匹配的GTruth图像: {clean_path}")

        noisy_img = np.array(Image.open(noisy_path).convert('L'), dtype=np.float32) / 255.0
        clean_img = np.array(Image.open(clean_path).convert('L'), dtype=np.float32) / 255.0

        h, w = noisy_img.shape
        target_size = (256, 256)

        # === Step 2: 填充或裁剪到256×256 ===
        def pad_or_crop(img):
            h, w = img.shape
            if h < 256 or w < 256:
                top = (256 - h) // 2
                bottom = 256 - h - top
                left = (256 - w) // 2
                right = 256 - w - left
                img = cv2.copyMakeBorder(img, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0)
            elif h > 256 or w > 256:
                if self.mode == 'train':
                    top = np.random.randint(0, h - 255)
                    left = np.random.randint(0, w - 255)
                else:
                    top = (h - 256) // 2
                    left = (w - 256) // 2
                img = img[top:top + 256, left:left + 256]
            return img

        noisy_img = pad_or_crop(noisy_img)
        clean_img = pad_or_crop(clean_img)

        # === Step 3: 训练时再裁剪小patch ===
        if self.mode == 'train':
            patch_size = 64
            top = np.random.randint(0, 256 - patch_size + 1)
            left = np.random.randint(0, 256 - patch_size + 1)
            noisy_img = noisy_img[top:top + patch_size, left:left + patch_size]
            clean_img = clean_img[top:top + patch_size, left:left + patch_size]

        # === Step 4: 转Tensor ===
        noisy_tensor = self.transform(noisy_img).float()
        clean_tensor = self.transform(clean_img).float()

        return noisy_tensor, clean_tensor
# ============================================================
# 3. 损失函数与评估指标
# ============================================================

def tv_loss(x):
    dx = torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])
    dy = torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])
    return torch.mean(dx) + torch.mean(dy)

def nuclear_norm(x):
    B, C, H, W = x.shape
   #x_flat = x.view(B*C, H, W)
    x_flat = x.reshape(B * C, H, W)

    _, S, _ = torch.linalg.svd(x_flat, full_matrices=False)
    return torch.mean(S.sum(dim=1))


def psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse.item() == 0:
        return 100.0
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def compute_ssim(pred, target):
    """
    pred, target: torch.Tensor, shape [1, 1, H, W], values in [0,1]
    返回 float SSIM
    """
    pred_np = pred.squeeze().detach().cpu().numpy()
    target_np = target.squeeze().detach().cpu().numpy()
    return ssim_np(target_np, pred_np, data_range=1.0)

def multiplicative_cycle_loss(noisy, denoised, eps=1e-6):
    ratio = (noisy + eps) / (denoised + eps)
    recon = denoised * ratio.clamp(min=0.5, max=2.0)
    return torch.mean((torch.log(noisy + eps) - torch.log(recon + eps))**2)

def structure_consistency_loss(noisy, denoised):
    return 1 - pytorch_msssim.ssim(denoised, noisy, data_range=1.0)

def frequency_consistency_loss(noisy, denoised):
    f_noisy = torch.fft.rfft2(noisy)
    f_denoised = torch.fft.rfft2(denoised)
    mag_noisy = torch.abs(f_noisy)
    mag_denoised = torch.abs(f_denoised)
    return F.l1_loss(mag_noisy, mag_denoised)

def speckle_stat_loss(noisy, denoised, eps=1e-6):
    """散斑统计一致性 (乘性噪声) — 对数域KL散度"""
    log_noisy = torch.log(noisy + eps)
    log_denoised = torch.log(denoised + eps)
    mu_n, sigma_n = log_noisy.mean(), log_noisy.std()
    mu_d, sigma_d = log_denoised.mean(), log_denoised.std()

    kl = torch.log(sigma_d / sigma_n + eps) + (sigma_n**2 + (mu_n - mu_d)**2) / (2 * sigma_d**2) - 0.5
    return kl

def texture_consistency_loss(noisy, denoised, patch=5, eps=1e-6):
    """局部方差一致性：保证纹理粗细不被平滑掉"""
    kernel = torch.ones(1, 1, patch, patch, device=noisy.device) / (patch * patch)
    mean_noisy = F.conv2d(noisy, kernel, padding=patch//2)
    mean_denoised = F.conv2d(denoised, kernel, padding=patch//2)

    var_noisy = F.conv2d(noisy**2, kernel, padding=patch//2) - mean_noisy**2
    var_denoised = F.conv2d(denoised**2, kernel, padding=patch//2) - mean_denoised**2

    return F.l1_loss(var_denoised, var_noisy)

def uloss(noisy, denoised,tv_wight=0.005,eps=1e-8,mstv_loss_fn=None):

    loss_dict = {}
    ssim_loss = structure_consistency_loss(noisy, denoised)
    loss_dict['ssim_loss'] = ssim_loss.item()

    # rc_loss = multiplicative_cycle_loss(noisy, denoised, eps)
    # loss_dict['rc_loss'] = rc_loss.item()

    mstv_loss_val = mstv_loss_fn(denoised)
    loss_dict['mstv'] = mstv_loss_val.item()

    contrast_term = torch.mean(torch.abs((denoised - denoised.mean()) - (noisy - noisy.mean())))
    loss_dict['contrast_term'] = contrast_term.item()

    frequency_loss = frequency_consistency_loss(noisy, denoised)
    loss_dict['frequency_loss'] = frequency_loss.item()

    kl=speckle_stat_loss(noisy, denoised)
    loss_dict['kl'] = kl.item()

    tcl=texture_consistency_loss(noisy, denoised)
    loss_dict['tcl'] = tcl.item()

    total_loss = (ssim_loss + mstv_loss_val*tv_wight + contrast_term + 0.1* frequency_loss + tcl)

    loss_dict['total'] = total_loss.item()

    return total_loss, loss_dict


class MultiScaleAdaptiveTVLoss(nn.Module):
    """
    并行多尺度自适应 TV Loss
    """
    def __init__(self, scales=[3,5,7], eps=1e-3, alpha=1.0, beta=0.5):
        super().__init__()
        self.scales = scales
        self.eps = eps
        self.alpha = alpha
        self.beta = beta

        # 创建卷积核，存放为 [num_scales,1,k,k]，k不同则用列表存储
        self.kernels = nn.ParameterList([
            nn.Parameter(torch.ones(1,1,k,k)/ (k*k), requires_grad=False)
            for k in scales
        ])

    def _local_entropy(self, x):
        """
        使用 group conv 一次性处理所有通道与多尺度
        """
        B, C, H, W = x.shape
        num_scales = len(self.scales)
        x_ = x.reshape(B * C, 1, H, W)

        #x_ = x.view(B*C, 1, H, W)  # 将通道展开以便 grouped conv

        entropy_list = []

        for idx, k in enumerate(self.scales):
            pad = k // 2
            # 卷积计算局部均值
            mean = F.conv2d(x_, self.kernels[idx], padding=pad, groups=1)
            mean_sq = F.conv2d(x_**2, self.kernels[idx], padding=pad, groups=1)
            var = (mean_sq - mean**2).clamp(min=self.eps)
            entropy = -(var * torch.log(var + self.eps))
            entropy_list.append(entropy)

        # 多尺度熵平均
        entropy_avg = torch.stack(entropy_list, dim=0).mean(dim=0)
        return entropy_avg.view(B, C, H, W)

    def forward(self, x):
        # 水平和垂直梯度
        diff_h = x[:, :, :, 1:] - x[:, :, :, :-1]
        diff_v = x[:, :, 1:, :] - x[:, :, :-1, :]

        # 多尺度局部熵
        entropy = self._local_entropy(x)

        # 边缘幅值
        grad_mag = torch.sqrt(F.pad(diff_h.abs(), (0,1,0,0))**2 +
                              F.pad(diff_v.abs(), (0,0,0,1))**2 + self.eps)

        # 权重融合
        weights = 1.0 / (entropy.pow(self.alpha) + self.beta * grad_mag + 0.1)

        weights_h = weights[:, :, :, :-1]
        weights_v = weights[:, :, :-1, :]

        loss_h = (diff_h.abs() * weights_h).mean()
        loss_v = (diff_v.abs() * weights_v).mean()

        return 0.5 * (loss_h + loss_v)

LEARN_RHO = False   # 由 --learn_rho 设置


def create_optimizer_scheduler(model, lr=1e-4, epochs=50):
    """创建优化器和学习率调度器"""
    if LEARN_RHO:
        # 可学习 ρ：sparse_ratio 单独一组，不加 weight decay，学习率 1e-3（与 train_learnrho.py 相同）
        from model import make_param_groups
        params = make_param_groups(model, lr=lr, weight_decay=1e-4, rho_lr=1e-3)
    else:
        params = model.parameters()
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4  # 添加权重衰减
    )

    # Cosine退火调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6
    )

    return optimizer, scheduler
class DGLoss(nn.Module) :
    def __init__(self, loss_function, device) :
        # Inheritance
        super(DGLoss, self).__init__()

        # Initialize Device
        self._device_ = device

        # Initialize Loss Function
        self._loss_function_ = loss_function

    def forward(self, inputs, preds, targets) :
        # Get Loss
        loss_denominator = self._loss_function_(preds, targets)
        loss_numerator = self._loss_function_(inputs, targets)

        # Calculate DG Loss
        dg_loss = torch.log10(loss_denominator / loss_numerator)

        return dg_loss


class DGLossV4(nn.Module):
    """改进的比值loss,对称处理"""

    def __init__(self, loss_function, device, epsilon=1e-8, margin=0.0):
        super(DGLossV4, self).__init__()
        self._device_ = device
        self._loss_function_ = loss_function
        self.epsilon = epsilon
        self.margin = margin  # 容忍度

    def forward(self, inputs, preds, targets):
        loss_pred = self._loss_function_(preds, targets)
        loss_input = self._loss_function_(inputs, targets)

        # 确保loss为正
        loss_input = torch.clamp(loss_input, min=self.epsilon)
        loss_pred = torch.clamp(loss_pred, min=self.epsilon)

        # 归一化loss差异
        loss_diff = (loss_pred - loss_input) / (loss_input + self.epsilon)

        # 只惩罚预测更差的情况 (loss_diff > margin)
        dg_loss = torch.relu(loss_diff - self.margin)

        return dg_loss

def lrr_loss_enhanced(output, target,
                      input,
                      mstv_loss_fn=None,
                      DGloss_fn=None,
                      λ_mse=0.5,
                      λ_l1=0.5,
                      λ_sparse=0.0,
                      λ_tv=0.0,
                      λ_mstv=0.0):
    """
    增强的LRR损失函数 - 集成多尺度自适应TV

    Args:
        output: 网络输出的去噪图像 [B,C,H,W]
        target: 干净的GT图像 [B,C,H,W]
        z: 低秩分量特征 [B,C,H,W]
        e: 稀疏分量特征 [B,C,H,W]
        P: 边缘图 [B,1,H,W]
        mstv_loss_fn: MultiScaleAdaptiveTVLoss实例
        λ_mse: MSE损失权重
        λ_l1: L1损失权重
        λ_sparse: 稀疏约束权重
        λ_tv: 普通TV约束权重
        λ_mstv: 多尺度自适应TV权重
    """
    loss_dict = {}

    # 1. 主重建损失
    mse_loss = F.mse_loss(output, target)
    loss_dict['mse'] = mse_loss.item()

    # 2. L1损失(对Gamma噪声更鲁棒)
    l1_loss = F.l1_loss(output, target)
    loss_dict['l1'] = l1_loss.item()

    # 4. 普通TV约束
    tv_loss_val = 0.0
    if λ_tv > 0:
        tv_loss_val = tv_loss(output)
        loss_dict['tv'] = tv_loss_val.item()

    # 5. 多尺度自适应TV
    mstv_loss_val = 0.0
    if mstv_loss_fn is not None and λ_mstv > 0:
        mstv_loss_val = mstv_loss_fn(output)
        loss_dict['mstv'] = mstv_loss_val.item()


    # 组合损失
    total_loss = (λ_mse * mse_loss +
                  λ_l1 * l1_loss +
                  λ_tv * tv_loss_val +
                  λ_mstv * mstv_loss_val
                  )

    loss_dict['total'] = total_loss.item()

    return total_loss, loss_dict

class ProgressiveLossScheduler:
    """
    渐进式损失调度器 - 逐步引入正则化项
    """

    def __init__(self, total_epochs, λ_mse=0.5, λ_l1=0.5, λ_mstv=0.005):
        self.total_epochs = total_epochs
        self.w_mse, self.w_l1, self.w_mstv = λ_mse, λ_l1, λ_mstv

    def get_loss_weights(self, epoch):
        """
        返回当前epoch的损失权重

        阶段1 (0-20%): 只用重建损失(MSE+L1),快速收敛
        阶段2 (20-50%): 引入稀疏约束
        阶段3 (50-100%): 引入TV和多尺度自适应TV
        """
        #progress = epoch / self.total_epochs


        λ_mse = self.w_mse
        λ_l1 = self.w_l1

        # 基础重建损失权重

        # 稀疏约束 - 从epoch 10开始线性增加
        if epoch < 50:
            λ_sparse = 0.0
        else:
            λ_sparse = min(0.01, (epoch/self.total_epochs - 0.2) * 0.025)

        # TV约束 - 从epoch 25开始
        if epoch < 150:
            λ_mstv = 0.0
            λ_tv = 0.0
        else:
            λ_mstv = min(self.w_mstv, (epoch/self.total_epochs - 0.5) * 0.01)
            λ_tv = min(0.005, (epoch/self.total_epochs - 0.5) * 0.002)

        return {
            'λ_mse': λ_mse,
            'λ_l1': λ_l1,
            'λ_sparse': λ_sparse,
            'λ_tv': 0,
            'λ_mstv': λ_mstv
        }


# ============================================================
# 1. 模型预热函数
# ============================================================
def warmup_model(model, device, img_size=64, in_chans=1):
    """
    模型预热，确保所有缓存都被初始化
    包括DCT矩阵、CUDA WKV状态、稀疏门控等
    """
    print("=" * 60)
    print("🔥 模型预热中...")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        # 预热主网络
        dummy_input = torch.randn(2, in_chans, img_size, img_size).to(device)
        _ = model(dummy_input)
        torch.cuda.synchronize()

        # 预热更大尺寸（如果验证集用256）
        if img_size < 256:
            dummy_input_large = torch.randn(1, in_chans, 256, 256).to(device)
            _ = model(dummy_input_large)
            torch.cuda.synchronize()

    print("预热完成！")
    torch.cuda.empty_cache()

    # 打印内存使用
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / 1024 ** 3
        reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
        print(f"📊 GPU内存 - 已分配: {allocated:.2f}GB | 已缓存: {reserved:.2f}GB")
    print("=" * 60)


# ============================================================
# 2. 改进的训练函数
# ============================================================
def train_lrrnet_improved(
        model,
        dataset_root="./dataset_root",
        epochs=50,
        batch_size=16,
        lr=1e-4,
        device="cuda",
        resume=False,
        resume_from=None,
        use_amp=True,  # 混合精度训练
        accumulation_steps=1,  # 梯度累积
        output_dir="experiments/default",
        λ_mse=0.5,
        λ_l1=0.5,
        λ_tv=0.0,
        λ_mstv=0.005
):
    """
    改进的训练函数 - 修复速度骤降问题

    Args:
        model: RWKV_LRRNet模型
        dataset_root: 数据集根目录
        epochs: 训练轮数
        batch_size: 批次大小
        lr: 学习率
        device: 设备
        resume: 是否恢复训练（用 latest.pth）
        resume_from: 指定从哪个 checkpoint 继续（如 epoch_120.pth），优先于 resume
        use_amp: 是否使用混合精度训练（可节省内存和加速）
        accumulation_steps: 梯度累积步数
        output_dir: 输出目录（checkpoint和samples）
        λ_mse: MSE损失权重
        λ_l1: L1损失权重
        λ_tv: 普通TV约束权重
        λ_mstv: 多尺度自适应TV权重
    """

    # ===== 1. 初始化设置 =====
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    sample_dir = os.path.join(output_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    # 启用cudnn优化
    cudnn.benchmark = True
    cudnn.deterministic = False

    # ===== 2. 数据集加载 =====

    train_set = SARTrainDataset(os.path.join(dataset_root, "train"), mode='train')
    valid_set = SARTrainDataset(os.path.join(dataset_root, "val"), mode='val')

    # 优化DataLoader设置
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,  # 关键：避免worker重启
        prefetch_factor=2,
        drop_last=True  # 避免最后一个不完整batch
    )

    valid_loader = DataLoader(
        valid_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # ===== 3. 优化器和调度器 =====
    optimizer, scheduler = create_optimizer_scheduler(model, lr=1e-4, epochs=epochs)

    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    loss_scheduler = ProgressiveLossScheduler(total_epochs=epochs, λ_mse=λ_mse, λ_l1=λ_l1, λ_mstv=λ_mstv)
    mstv_loss_fn = MultiScaleAdaptiveTVLoss(
        scales=[3, 5, 7],
        eps=1e-3,
        alpha=1.0,
        beta=0.5
    ).to(device)
    dgloss_fn = DGLossV4(nn.MSELoss(),device=device)
    # ===== 4. 恢复训练 =====
    start_epoch = 0
    checkpoint_path = os.path.join(ckpt_dir, "latest.pth")
    # --resume_from 指定某个 epoch_N.pth；只给 --resume 则用 latest.pth
    resume_path = resume_from or (checkpoint_path if resume else None)

    if resume_path:
        assert os.path.exists(resume_path), f'找不到 {resume_path}'
        print(f"➡️  Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model"],strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        # 原代码只存不读 scheduler，续训时余弦学习率会从头开始（lero/ratio1 的 last_epoch=42/58 就是这样来的）
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        else:  # 没存 scheduler 的老权重：快进到对应 epoch
            for _ in range(start_epoch):
                scheduler.step()
        if scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        # 检查余弦学习率是否续上：实际值应等于按 start_epoch 算出的理论值
        lr_now = optimizer.param_groups[0]['lr']
        lr_exp = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * start_epoch / epochs)) / 2
        ok = abs(lr_now - lr_exp) <= 0.01 * lr_exp
        print(f"   从 epoch {start_epoch} 继续 | scheduler.last_epoch={scheduler.last_epoch} | "
              f"lr={lr_now:.3e}，理论值 {lr_exp:.3e} {'✅ 已续上' if ok else '❌ 不一致'}")
        if not ok:
            print("   ⚠️ 这个权重里的 scheduler 本身可能已被重置过（是在旧代码续训后保存的），"
                  "建议换一个更早的 epoch_N.pth")

    # ===== 5. 模型预热（关键步骤！）=====
    warmup_model(model, device, img_size=64, in_chans=1)

    # ===== 6. 训练循环 =====
    for epoch in range(start_epoch, epochs + 1):
        print(f"\n{'=' * 60}")
        print(f"📅 Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")

        # ---------- 训练阶段 ----------
        loss_weights = loss_scheduler.get_loss_weights(epoch)
        model.train()

        total_loss = 0
        loss_components = {
            'mse': 0, 'l1': 0, 'mstv': 0, 'total': 0
        }

        # 优化的训练循环
        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")

        for batch_idx, (noisy, clean) in enumerate(pbar):
            # 非阻塞传输
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            # 混合精度前向传播
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(noisy)
                loss, loss_dict = lrr_loss_enhanced(
                    output, clean,noisy,
                    mstv_loss_fn=mstv_loss_fn,
                    DGloss_fn=dgloss_fn,
                    **loss_weights
                )
                loss = loss / accumulation_steps  # 梯度累积

            # 反向传播
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # 梯度累积和优化器步骤
            if (batch_idx + 1) % accumulation_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                #  使用set_to_none=True更快
                optimizer.zero_grad(set_to_none=True)

            #  定期清理CUDA缓存
            if batch_idx % 50 == 0 and batch_idx > 0:
                torch.cuda.empty_cache()

            # 记录损失
            loss_val = loss.item() * accumulation_steps
            total_loss += loss_val

            for key in loss_dict:
                if key in loss_components:
                    loss_components[key] += loss_dict[key]

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss_val:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })

            # 及时释放不需要的变量
            del loss, output

        # 训练epoch结束
        avg_loss = total_loss / len(train_loader)
        print(f"\n📊 Training Results:")
        print(f"   Average Loss: {avg_loss:.6f}")
        for key in loss_components:
            avg_val = loss_components[key] / len(train_loader)
            print(f"   {key}: {avg_val:.6f}")

        # 记录每个 block 学到的 ρ（写到 output_dir/rho_log.jsonl）
        if LEARN_RHO:
            from model import get_rhos
            import json as _json
            _rhos = get_rhos(model)
            _v = list(_rhos.values())
            print(f"🎯 rho: mean {sum(_v)/len(_v):.4f}  min {min(_v):.4f}  max {max(_v):.4f}")
            with open(os.path.join(output_dir, 'rho_log.jsonl'), 'a') as _f:
                _f.write(_json.dumps({'epoch': epoch, 'rho': _rhos}) + '\n')

        # 更新学习率
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"📉 Learning Rate: {current_lr:.2e}")

        #  Epoch结束清理
        torch.cuda.empty_cache()

        # ---------- 验证阶段 ----------
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            psnr_list = []
            ssim_list = []

            # GPU batch SSIM
            ssim_metric = StructuralSimilarityIndexMeasure(
                data_range=1.0
            ).to(device)

            with torch.inference_mode():  # 比torch.no_grad()更高效
                # 随机选择样例保存
                num_samples_to_save = 10
                total_val_imgs = len(valid_loader.dataset)
                save_indices = random.sample(
                    range(total_val_imgs),
                    min(num_samples_to_save, total_val_imgs)
                )
                idx_counter = 0
                pbar_val = tqdm(valid_loader, desc="Validation")

                for noisy, clean in pbar_val:
                    noisy = noisy.to(device, non_blocking=True)
                    clean = clean.to(device, non_blocking=True)

                    # 混合精度推理
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        output = model(noisy)

                    # PSNR计算
                    mse = torch.mean((output - clean) ** 2)
                    if mse.item() > 0:
                        psnr_val = 20 * torch.log10(1.0 / torch.sqrt(mse))
                        psnr_list.append(psnr_val.item())

                    # SSIM计算
                    ssim_val = ssim_metric(output, clean)
                    ssim_list.append(ssim_val.item())

                    # 保存样例
                    for b in range(noisy.size(0)):
                        if idx_counter in save_indices:
                            save_path = (f"{sample_dir}/"
                                         f"epoch_{epoch}_img{idx_counter}.png")
                            save_image(
                                torch.cat([noisy[b], output[b], clean[b]], dim=-1),
                                save_path
                            )
                        idx_counter += 1

                    # 更新进度条
                    if len(psnr_list) > 0:
                        pbar_val.set_postfix({
                            'PSNR': f'{np.mean(psnr_list):.2f}',
                            'SSIM': f'{np.mean(ssim_list):.4f}'
                        })

            avg_psnr = np.mean(psnr_list) if psnr_list else 0
            avg_ssim = np.mean(ssim_list) if ssim_list else 0

            print(f"\n🎯 Validation Results:")
            print(f"   PSNR: {avg_psnr:.2f} dB")
            print(f"   SSIM: {avg_ssim:.4f}")

            #验证后清理
            torch.cuda.empty_cache()

        # ---------- 保存checkpoint ----------
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        if scaler:
            state["scaler"] = scaler.state_dict()

        # 定期保存完整checkpoint
        if epoch % 10 == 0 or epoch == epochs:
            torch.save(state,
                       f"{ckpt_dir}/epoch_{epoch}.pth")

        # 总是保存latest用于恢复
        torch.save(state, checkpoint_path)

        # 打印内存使用
        if torch.cuda.is_available() and epoch % 10 == 0:
            allocated = torch.cuda.memory_allocated(device) / 1024 ** 3
            reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
            print(f"\n💾 GPU Memory - Allocated: {allocated:.2f}GB | Reserved: {reserved:.2f}GB")

    print("\n" + "=" * 60)
    print(" Training completed!")
    print("=" * 60)


# ============================================================
# 3. 主程序
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RWKV SAR Denoising Training')
    parser.add_argument('--dataset', type=str, required=True,
                        help='path to dataset root containing train/ and val/ subdirs')
    parser.add_argument('--output', type=str, default="./experiments/sar_rwkv",
                        help='output directory for checkpoints and samples')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--resume', action='store_true', default=False)
    parser.add_argument('--resume_from', type=str, default=None,
                        help='从指定 checkpoint 继续，如 ...\\checkpoints\\epoch_120.pth')
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--λ_mse', type=float, default=0.5)
    parser.add_argument('--λ_l1', type=float, default=0.5)
    parser.add_argument('--λ_tv', type=float, default=0.0)
    parser.add_argument('--λ_mstv', type=float, default=0.005)
    parser.add_argument('--rho', type=float, default=None,
                        help='Top-K 保留比例 ρ（0~1）。不给则保持原来的 σ(0.7)≈0.668；'
                             '与 --learn_rho 同时给时作为可学习 ρ 的初值')
    parser.add_argument('--learn_rho', action='store_true', default=True,
                        help='ρ 用直通估计变成可学习（每个 block 各自学），每个 epoch 记录到 output/rho_log.jsonl')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    import model
    from model import RWKV_LRRNet  # 经典 token-shift 版本
    LEARN_RHO = args.learn_rho
    model.LEARNABLE_RHO = args.learn_rho
    print(f" 经典模型 | 可学习 ρ: {'开' if args.learn_rho else '关'}")

    print("=" * 60)
    print(" RWKV去噪网络")
    print("=" * 60)

    # 创建模型
    model = RWKV_LRRNet(
        img_size=64,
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
        resi_connection='1conv',
    ).to(device)

    # ρ 扫描：把所有 block 的 sparse_ratio 设成 logit(ρ)。它本来就没有梯度（Top-K 里用了 .item()），
    # 这里再关掉 requires_grad，保证 200 个 epoch 里一直是这个值。权重里存的就是这个值，test.py 直接加载即可。
    if args.rho is not None:
        assert 0 < args.rho <= 1, '--rho 应在 (0, 1]'
        raw = math.log(args.rho / (1 - args.rho)) if args.rho < 1 else 20.0
        n = 0
        for name, p in model.named_parameters():
            if name.endswith('sparse_ratio'):
                with torch.no_grad():
                    p.fill_(raw)
                if not args.learn_rho:
                    p.requires_grad_(False)
                n += 1
        assert n == 24, f'应有 24 个 sparse_ratio，实际 {n}'
        print(f" ρ = {args.rho}（sparse_ratio = {raw:.4f}，共 {n} 个 block）")

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" Total Parameters: {total_params / 1e6:.2f}M")
    print(f" Trainable Parameters: {trainable_params / 1e6:.2f}M")
    print(f" Loss weights: λ_mse={args.λ_mse}, λ_l1={args.λ_l1}, λ_tv={args.λ_tv}, λ_mstv={args.λ_mstv}")

    # 开始训练
    train_lrrnet_improved(
        model,
        dataset_root=args.dataset,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        resume=args.resume,
        resume_from=args.resume_from,
        use_amp=args.use_amp,
        accumulation_steps=args.accumulation_steps,
        λ_mse=args.λ_mse,
        λ_l1=args.λ_l1,
        λ_tv=args.λ_tv,
        λ_mstv=args.λ_mstv
    )