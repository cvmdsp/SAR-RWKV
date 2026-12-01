import os
import os
import argparse
import math

# Silence warnings (set before importing torch)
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

from torchmetrics.image import StructuralSimilarityIndexMeasure
import setuptools  # import setuptools first so that it patches distutils
import distutils._msvccompiler  # needed on Windows for the JIT build of the CUDA kernel
from torchvision.utils import save_image
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_np
import pytorch_msssim

# ============================================================
# 1. Datasets: clean images only, speckle is added online
# ============================================================
def add_gamma_noise(image, L=None):
    """Fully developed, spatially uncorrelated multiplicative amplitude speckle.

    The intensity of each look is |z|^2 / 2 with z complex Gaussian; L looks are averaged,
    the square root gives the amplitude speckle, which multiplies the clean image.
    The result is clipped at the maximum of the clean image.
    L is drawn uniformly from {1, 2, 3, 4} if not given.
    """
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
    return np.clip(noisy_image, 0, img_max)

# ===== Spatially correlated speckle =====
# CORR_SPECKLE = False: the training set uses spatially uncorrelated speckle (add_gamma_noise).
# CORR_SPECKLE = True:  the training set uses spatially correlated speckle (add_corr_gamma_noise);
#                       the validation set still uses uncorrelated speckle.
#                       The four models of Table IX in the paper were trained with this setting.
CORR_SPECKLE = True
CORR_P_WHITE = 0.3      # probability of sigma = 0 (uncorrelated speckle)
CORR_SIGMA_MAX = 1.5    # otherwise sigma ~ U(0, CORR_SIGMA_MAX); 1.5 gives an adjacent-pixel correlation of about 0.8


def _corr_kernel(sigma):
    """1-D Gaussian kernel normalized to unit energy (same as gen_corr_speckle.py),
    so that the variance of the smoothed complex Gaussian field is unchanged."""
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return (k / np.sqrt(np.sum(k ** 2))).astype(np.float32), r


def add_corr_gamma_noise(image, L=None, sigma=None, p_white=None, sigma_max=None):
    """Spatially correlated version of add_gamma_noise.

    The real and imaginary parts of the complex Gaussian field of each look are smoothed with a
    Gaussian kernel; everything else (look averaging, amplitude, multiplication, clipping) is the
    same as in add_gamma_noise. With sigma = 0 the two functions are identical.

    image: HxW or HxWxC, float
    L:     number of looks; drawn from {1, 2, 3, 4} if None
    sigma: standard deviation of the Gaussian kernel in pixels; drawn using p_white / sigma_max if None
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
            # filter a padded field and crop the border, so that the padding adds no extra correlation
            re = cv2.sepFilter2D(re, -1, k, k, borderType=cv2.BORDER_REFLECT)[pad:-pad, pad:-pad]
            im = cv2.sepFilter2D(im, -1, k, k, borderType=cv2.BORDER_REFLECT)[pad:-pad, pad:-pad]
        s = s + (re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2) / 2
    s_amplitude = np.sqrt(s / L)
    if len(image.shape) >= 3:
        s_amplitude = s_amplitude[:, :, np.newaxis]

    noisy_image = np.multiply(image, s_amplitude)
    return np.clip(noisy_image, 0, img_max)


class SARTrainDataset(Dataset):
    """Clean grayscale images in `root`; speckle is simulated on the fly."""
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

        # Step 1: pad or crop to 256x256
        if h <= target_size[1] or w <= target_size[0]:
            top = (target_size[1] - h) // 2
            bottom = target_size[1] - h - top
            left = (target_size[0] - w) // 2
            right = target_size[0] - w - left
            img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                     borderType=cv2.BORDER_CONSTANT, value=0)
        elif h > target_size[1] or w > target_size[0]:
            if self.mode == 'train':
                # random crop for training
                top = np.random.randint(0, h - 255)
                left = np.random.randint(0, w - 255)
            else:
                # center crop for validation
                top = (h - 256) // 2
                left = (w - 256) // 2
            img = img[top:top + 256, left:left + 256]

        # Step 2: add speckle
        if CORR_SPECKLE and self.mode == 'train':
            noisy = add_corr_gamma_noise(img)
        else:
            noisy = add_gamma_noise(img)

        if self.mode == 'train':
            # Step 3: random 64x64 patch (training only)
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
    Dataset with pre-generated noisy images (not used by the default training).
    Directory layout:
        root/
        ├── GTruth/   # clean images
        ├── train/    # noisy training images
        ├── val/      # noisy validation images
    """
    def __init__(self, root, mode='train'):
        self.mode = mode.lower()  # 'train' or 'val'
        assert self.mode in ['train', 'val'], "mode must be 'train' or 'val'"

        self.clean_root = os.path.join(root, "GTruth")
        self.noisy_root = os.path.join(root, self.mode)

        self.noisy_paths = sorted([
            os.path.join(self.noisy_root, f)
            for f in os.listdir(self.noisy_root)
            if f.lower().endswith(('.png', '.jpg', '.tiff'))
        ])

        # use at most 50 random images for validation
        if self.mode == 'val' and len(self.noisy_paths) > 50:
            self.noisy_paths = random.sample(self.noisy_paths, 50)

        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        # Step 1: read the noisy image and the clean image with the same file name
        noisy_path = self.noisy_paths[idx]
        filename = os.path.basename(noisy_path)
        clean_path = os.path.join(self.clean_root, filename)

        if not os.path.exists(clean_path):
            raise FileNotFoundError(f"Clean image not found in GTruth: {clean_path}")

        noisy_img = np.array(Image.open(noisy_path).convert('L'), dtype=np.float32) / 255.0
        clean_img = np.array(Image.open(clean_path).convert('L'), dtype=np.float32) / 255.0

        h, w = noisy_img.shape
        target_size = (256, 256)

        # Step 2: pad or crop to 256x256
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

        # Step 3: random 64x64 patch (training only)
        if self.mode == 'train':
            patch_size = 64
            top = np.random.randint(0, 256 - patch_size + 1)
            left = np.random.randint(0, 256 - patch_size + 1)
            noisy_img = noisy_img[top:top + patch_size, left:left + patch_size]
            clean_img = clean_img[top:top + patch_size, left:left + patch_size]

        # Step 4: to tensor
        noisy_tensor = self.transform(noisy_img).float()
        clean_tensor = self.transform(clean_img).float()

        return noisy_tensor, clean_tensor
# ============================================================
# 2. Losses and metrics
# ============================================================

def tv_loss(x):
    """Standard (anisotropic) total variation."""
    dx = torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])
    dy = torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])
    return torch.mean(dx) + torch.mean(dy)

def nuclear_norm(x):
    B, C, H, W = x.shape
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
    pred, target: torch.Tensor, shape [1, 1, H, W], values in [0, 1]
    Returns the SSIM as a float.
    """
    pred_np = pred.squeeze().detach().cpu().numpy()
    target_np = target.squeeze().detach().cpu().numpy()
    return ssim_np(target_np, pred_np, data_range=1.0)

# ---- Losses for training without clean images (not used by the default training) ----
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
    """KL divergence between Gaussian fits of the log-domain statistics (multiplicative speckle)."""
    log_noisy = torch.log(noisy + eps)
    log_denoised = torch.log(denoised + eps)
    mu_n, sigma_n = log_noisy.mean(), log_noisy.std()
    mu_d, sigma_d = log_denoised.mean(), log_denoised.std()

    kl = torch.log(sigma_d / sigma_n + eps) + (sigma_n**2 + (mu_n - mu_d)**2) / (2 * sigma_d**2) - 0.5
    return kl

def texture_consistency_loss(noisy, denoised, patch=5, eps=1e-6):
    """L1 distance between local variances, to keep the texture scale."""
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
    Multi-scale adaptive TV (MSTV) loss.

    A first-order TV term weighted pixel-wise by
        Omega = 1 / (E^alpha + beta * |grad| + 0.1),
    where E is an entropy-like measure -v*log(v) of the local variance v, averaged over the
    window sizes in `scales`, and |grad| is the gradient magnitude.
    """
    def __init__(self, scales=[3,5,7], eps=1e-3, alpha=1.0, beta=0.5):
        super().__init__()
        self.scales = scales
        self.eps = eps
        self.alpha = alpha
        self.beta = beta

        # one box filter per window size
        self.kernels = nn.ParameterList([
            nn.Parameter(torch.ones(1,1,k,k)/ (k*k), requires_grad=False)
            for k in scales
        ])

    def _local_entropy(self, x):
        """Entropy-like measure of the local variance, averaged over all window sizes."""
        B, C, H, W = x.shape
        num_scales = len(self.scales)
        x_ = x.reshape(B * C, 1, H, W)

        entropy_list = []

        for idx, k in enumerate(self.scales):
            pad = k // 2
            # local mean and variance
            mean = F.conv2d(x_, self.kernels[idx], padding=pad, groups=1)
            mean_sq = F.conv2d(x_**2, self.kernels[idx], padding=pad, groups=1)
            var = (mean_sq - mean**2).clamp(min=self.eps)
            entropy = -(var * torch.log(var + self.eps))
            entropy_list.append(entropy)

        entropy_avg = torch.stack(entropy_list, dim=0).mean(dim=0)
        return entropy_avg.view(B, C, H, W)

    def forward(self, x):
        # horizontal and vertical differences
        diff_h = x[:, :, :, 1:] - x[:, :, :, :-1]
        diff_v = x[:, :, 1:, :] - x[:, :, :-1, :]

        entropy = self._local_entropy(x)

        # gradient magnitude
        grad_mag = torch.sqrt(F.pad(diff_h.abs(), (0,1,0,0))**2 +
                              F.pad(diff_v.abs(), (0,0,0,1))**2 + self.eps)

        # pixel-wise weight
        weights = 1.0 / (entropy.pow(self.alpha) + self.beta * grad_mag + 0.1)

        weights_h = weights[:, :, :, :-1]
        weights_v = weights[:, :, :-1, :]

        loss_h = (diff_h.abs() * weights_h).mean()
        loss_v = (diff_v.abs() * weights_v).mean()

        return 0.5 * (loss_h + loss_v)

LEARN_RHO = False   # set by --learn_rho


def create_optimizer_scheduler(model, lr=1e-4, epochs=50):
    """AdamW with cosine annealing."""
    if LEARN_RHO:
        # learnable rho: sparse_ratio in its own group, without weight decay and with lr 1e-3
        from model import make_param_groups
        params = make_param_groups(model, lr=lr, weight_decay=1e-4, rho_lr=1e-3)
    else:
        params = model.parameters()
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6
    )

    return optimizer, scheduler
class DGLoss(nn.Module) :
    def __init__(self, loss_function, device) :
        super(DGLoss, self).__init__()
        self._device_ = device
        self._loss_function_ = loss_function

    def forward(self, inputs, preds, targets) :
        loss_denominator = self._loss_function_(preds, targets)
        loss_numerator = self._loss_function_(inputs, targets)

        dg_loss = torch.log10(loss_denominator / loss_numerator)

        return dg_loss


class DGLossV4(nn.Module):
    """Relative loss that penalizes only predictions worse than the input (not used in the total loss)."""

    def __init__(self, loss_function, device, epsilon=1e-8, margin=0.0):
        super(DGLossV4, self).__init__()
        self._device_ = device
        self._loss_function_ = loss_function
        self.epsilon = epsilon
        self.margin = margin

    def forward(self, inputs, preds, targets):
        loss_pred = self._loss_function_(preds, targets)
        loss_input = self._loss_function_(inputs, targets)

        loss_input = torch.clamp(loss_input, min=self.epsilon)
        loss_pred = torch.clamp(loss_pred, min=self.epsilon)

        loss_diff = (loss_pred - loss_input) / (loss_input + self.epsilon)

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
    Training loss: λ_mse * MSE + λ_l1 * L1 + λ_tv * TV + λ_mstv * MSTV.

    Args:
        output: denoised image [B,C,H,W]
        target: clean image [B,C,H,W]
        input: noisy image [B,C,H,W]
        mstv_loss_fn: MultiScaleAdaptiveTVLoss instance
        DGloss_fn: not used
        λ_mse, λ_l1, λ_tv, λ_mstv: loss weights
        λ_sparse: not used
    """
    loss_dict = {}

    mse_loss = F.mse_loss(output, target)
    loss_dict['mse'] = mse_loss.item()

    l1_loss = F.l1_loss(output, target)
    loss_dict['l1'] = l1_loss.item()

    tv_loss_val = 0.0
    if λ_tv > 0:
        tv_loss_val = tv_loss(output)
        loss_dict['tv'] = tv_loss_val.item()

    mstv_loss_val = 0.0
    if mstv_loss_fn is not None and λ_mstv > 0:
        mstv_loss_val = mstv_loss_fn(output)
        loss_dict['mstv'] = mstv_loss_val.item()


    total_loss = (λ_mse * mse_loss +
                  λ_l1 * l1_loss +
                  λ_tv * tv_loss_val +
                  λ_mstv * mstv_loss_val
                  )

    loss_dict['total'] = total_loss.item()

    return total_loss, loss_dict

class ProgressiveLossScheduler:
    """
    Loss weights per epoch. The MSE and L1 weights are constant; the MSTV term is switched on
    at 75% of the training (epoch 150 of 200) and its weight then grows linearly as
    min(λ_mstv, 0.01 * (epoch / total_epochs - 0.5)).
    """

    def __init__(self, total_epochs, λ_mse=0.5, λ_l1=0.5, λ_mstv=0.005):
        self.total_epochs = total_epochs
        self.w_mse, self.w_l1, self.w_mstv = λ_mse, λ_l1, λ_mstv

    def get_loss_weights(self, epoch):
        """Returns the loss weights for the given epoch (passed to lrr_loss_enhanced)."""


        λ_mse = self.w_mse
        λ_l1 = self.w_l1

        # λ_sparse is not used by lrr_loss_enhanced
        if epoch < 50:
            λ_sparse = 0.0
        else:
            λ_sparse = min(0.01, (epoch/self.total_epochs - 0.2) * 0.025)

        # MSTV from epoch 150; the plain TV term is not used (λ_tv is returned as 0)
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
# 3. Warm-up
# ============================================================
def warmup_model(model, device, img_size=64, in_chans=1):
    """
    Runs a few forward passes so that all caches (DCT matrices, band masks, CUDA kernels)
    are built before training.
    """
    print("=" * 60)
    print("Warming up the model...")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        # training patch size
        dummy_input = torch.randn(2, in_chans, img_size, img_size).to(device)
        _ = model(dummy_input)
        torch.cuda.synchronize()

        # validation image size
        if img_size < 256:
            dummy_input_large = torch.randn(1, in_chans, 256, 256).to(device)
            _ = model(dummy_input_large)
            torch.cuda.synchronize()

    print("Warm-up done.")
    torch.cuda.empty_cache()

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / 1024 ** 3
        reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
        print(f"GPU memory - allocated: {allocated:.2f} GB | reserved: {reserved:.2f} GB")
    print("=" * 60)


# ============================================================
# 4. Training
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
        use_amp=True,  # mixed-precision training
        accumulation_steps=1,  # gradient accumulation
        output_dir="experiments/default",
        λ_mse=0.5,
        λ_l1=0.5,
        λ_tv=0.0,
        λ_mstv=0.005
):
    """
    Trains the model.

    Args:
        model: RWKV_LRRNet
        dataset_root: directory with train/ and val/ subdirectories of clean images
        epochs: number of epochs
        batch_size: batch size
        lr: learning rate
        device: device
        resume: resume from <output_dir>/checkpoints/latest.pth
        resume_from: resume from the given checkpoint (e.g. epoch_120.pth); overrides resume
        use_amp: mixed-precision training
        accumulation_steps: gradient accumulation steps
        output_dir: output directory (checkpoints/ and samples/)
        λ_mse, λ_l1, λ_mstv: loss weights (see ProgressiveLossScheduler)
        λ_tv: not used
    """

    # ===== 1. Setup =====
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    sample_dir = os.path.join(output_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    cudnn.benchmark = True
    cudnn.deterministic = False

    # ===== 2. Data =====

    train_set = SARTrainDataset(os.path.join(dataset_root, "train"), mode='train')
    valid_set = SARTrainDataset(os.path.join(dataset_root, "val"), mode='val')

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True
    )

    valid_loader = DataLoader(
        valid_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # ===== 3. Optimizer, schedulers, losses =====
    optimizer, scheduler = create_optimizer_scheduler(model, lr=1e-4, epochs=epochs)

    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    loss_scheduler = ProgressiveLossScheduler(total_epochs=epochs, λ_mse=λ_mse, λ_l1=λ_l1, λ_mstv=λ_mstv)
    mstv_loss_fn = MultiScaleAdaptiveTVLoss(
        scales=[3, 5, 7],
        eps=1e-3,
        alpha=1.0,
        beta=0.5
    ).to(device)
    dgloss_fn = DGLossV4(nn.MSELoss(),device=device)
    # ===== 4. Resume =====
    start_epoch = 0
    checkpoint_path = os.path.join(ckpt_dir, "latest.pth")
    # --resume_from gives a specific epoch_N.pth; --resume alone uses latest.pth
    resume_path = resume_from or (checkpoint_path if resume else None)

    if resume_path:
        assert os.path.exists(resume_path), f'Checkpoint not found: {resume_path}'
        print(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model"],strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1

        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        else:
            for _ in range(start_epoch):
                scheduler.step()
        if scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        # check that the cosine learning rate continues from the expected value
        lr_now = optimizer.param_groups[0]['lr']
        lr_exp = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * start_epoch / epochs)) / 2
        ok = abs(lr_now - lr_exp) <= 0.01 * lr_exp
        print(f"   Continuing from epoch {start_epoch} | scheduler.last_epoch={scheduler.last_epoch} | "
              f"lr={lr_now:.3e}, expected {lr_exp:.3e} {'(ok)' if ok else '(MISMATCH)'}")
        if not ok:
            print("   Warning: the scheduler state in this checkpoint seems to have been reset; "
                  "consider resuming from an earlier epoch_N.pth")

    # ===== 5. Warm-up =====
    warmup_model(model, device, img_size=64, in_chans=1)

    # ===== 6. Training loop =====
    for epoch in range(start_epoch, epochs + 1):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")

        # ---------- training ----------
        loss_weights = loss_scheduler.get_loss_weights(epoch)
        model.train()

        total_loss = 0
        loss_components = {
            'mse': 0, 'l1': 0, 'mstv': 0, 'total': 0
        }

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")

        for batch_idx, (noisy, clean) in enumerate(pbar):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(noisy)
                loss, loss_dict = lrr_loss_enhanced(
                    output, clean,noisy,
                    mstv_loss_fn=mstv_loss_fn,
                    DGloss_fn=dgloss_fn,
                    **loss_weights
                )
                loss = loss / accumulation_steps

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # optimizer step (with gradient clipping) every accumulation_steps batches
            if (batch_idx + 1) % accumulation_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)

            if batch_idx % 50 == 0 and batch_idx > 0:
                torch.cuda.empty_cache()

            loss_val = loss.item() * accumulation_steps
            total_loss += loss_val

            for key in loss_dict:
                if key in loss_components:
                    loss_components[key] += loss_dict[key]

            pbar.set_postfix({
                'loss': f'{loss_val:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })

            del loss, output

        avg_loss = total_loss / len(train_loader)
        print(f"\nTraining results:")
        print(f"   Average Loss: {avg_loss:.6f}")
        for key in loss_components:
            avg_val = loss_components[key] / len(train_loader)
            print(f"   {key}: {avg_val:.6f}")

        # log the learned rho of every block to <output_dir>/rho_log.jsonl
        if LEARN_RHO:
            from model import get_rhos
            import json as _json
            _rhos = get_rhos(model)
            _v = list(_rhos.values())
            print(f"rho: mean {sum(_v)/len(_v):.4f}  min {min(_v):.4f}  max {max(_v):.4f}")
            with open(os.path.join(output_dir, 'rho_log.jsonl'), 'a') as _f:
                _f.write(_json.dumps({'epoch': epoch, 'rho': _rhos}) + '\n')

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.2e}")

        torch.cuda.empty_cache()

        # ---------- validation (every 5 epochs and at the end) ----------
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            psnr_list = []
            ssim_list = []

            ssim_metric = StructuralSimilarityIndexMeasure(
                data_range=1.0
            ).to(device)

            with torch.inference_mode():
                # save up to 10 random validation results (noisy | output | clean)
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

                    with torch.cuda.amp.autocast(enabled=use_amp):
                        output = model(noisy)

                    mse = torch.mean((output - clean) ** 2)
                    if mse.item() > 0:
                        psnr_val = 20 * torch.log10(1.0 / torch.sqrt(mse))
                        psnr_list.append(psnr_val.item())

                    ssim_val = ssim_metric(output, clean)
                    ssim_list.append(ssim_val.item())

                    for b in range(noisy.size(0)):
                        if idx_counter in save_indices:
                            save_path = (f"{sample_dir}/"
                                         f"epoch_{epoch}_img{idx_counter}.png")
                            save_image(
                                torch.cat([noisy[b], output[b], clean[b]], dim=-1),
                                save_path
                            )
                        idx_counter += 1

                    if len(psnr_list) > 0:
                        pbar_val.set_postfix({
                            'PSNR': f'{np.mean(psnr_list):.2f}',
                            'SSIM': f'{np.mean(ssim_list):.4f}'
                        })

            avg_psnr = np.mean(psnr_list) if psnr_list else 0
            avg_ssim = np.mean(ssim_list) if ssim_list else 0

            print(f"\nValidation results:")
            print(f"   PSNR: {avg_psnr:.2f} dB")
            print(f"   SSIM: {avg_ssim:.4f}")

            torch.cuda.empty_cache()

        # ---------- checkpoints ----------
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        if scaler:
            state["scaler"] = scaler.state_dict()

        # epoch_N.pth every 10 epochs and at the end
        if epoch % 10 == 0 or epoch == epochs:
            torch.save(state,
                       f"{ckpt_dir}/epoch_{epoch}.pth")

        # latest.pth every epoch (for resuming)
        torch.save(state, checkpoint_path)

        if torch.cuda.is_available() and epoch % 10 == 0:
            allocated = torch.cuda.memory_allocated(device) / 1024 ** 3
            reserved = torch.cuda.memory_reserved(device) / 1024 ** 3
            print(f"\nGPU memory - allocated: {allocated:.2f} GB | reserved: {reserved:.2f} GB")

    print("\n" + "=" * 60)
    print(" Training completed!")
    print("=" * 60)


# ============================================================
# 5. Main
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SAR-RWKV training')
    parser.add_argument('--dataset', type=str, required=True,
                        help='path to dataset root containing train/ and val/ subdirs')
    parser.add_argument('--output', type=str, default="./experiments/sar_rwkv",
                        help='output directory for checkpoints and samples')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--resume', action='store_true', default=False)
    parser.add_argument('--resume_from', type=str, default=None,
                        help='resume from the given checkpoint, e.g. .../checkpoints/epoch_120.pth')
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--λ_mse', type=float, default=0.5)
    parser.add_argument('--λ_l1', type=float, default=0.5)
    parser.add_argument('--λ_tv', type=float, default=0.0)
    parser.add_argument('--λ_mstv', type=float, default=0.005)
    parser.add_argument('--rho', type=float, default=None,
                        help='initial Top-K retention ratio rho in (0, 1]; if not given, '
                             'sparse_ratio keeps its default 0.7, i.e. rho = sigmoid(0.7) = 0.668')
    parser.add_argument('--learn_rho', action='store_true', default=True,
                        help='learn rho in every block with a straight-through estimator; '
                             'the learned values are logged to <output>/rho_log.jsonl every epoch')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    import model
    from model import RWKV_LRRNet
    LEARN_RHO = args.learn_rho
    model.LEARNABLE_RHO = args.learn_rho
    print(f" Learnable rho: {'on' if args.learn_rho else 'off'}")

    print("=" * 60)
    print(" SAR-RWKV")
    print("=" * 60)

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

    # Initial rho: sparse_ratio = logit(rho) in all 24 blocks. With --learn_rho (default) it is
    # then trained; without it, requires_grad is switched off and rho stays fixed.
    if args.rho is not None:
        assert 0 < args.rho <= 1, '--rho must be in (0, 1]'
        raw = math.log(args.rho / (1 - args.rho)) if args.rho < 1 else 20.0
        n = 0
        for name, p in model.named_parameters():
            if name.endswith('sparse_ratio'):
                with torch.no_grad():
                    p.fill_(raw)
                if not args.learn_rho:
                    p.requires_grad_(False)
                n += 1
        assert n == 24, f'expected 24 sparse_ratio parameters, found {n}'
        print(f" rho = {args.rho} (sparse_ratio = {raw:.4f}, {n} blocks)")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" Total Parameters: {total_params / 1e6:.2f}M")
    print(f" Trainable Parameters: {trainable_params / 1e6:.2f}M")
    print(f" Loss weights: λ_mse={args.λ_mse}, λ_l1={args.λ_l1}, λ_tv={args.λ_tv}, λ_mstv={args.λ_mstv}")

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
