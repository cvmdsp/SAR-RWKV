"""生成空间相关的斑点测试集。

训练时的斑点（train.py 里的 add_gamma_noise）是逐像素独立的：每个像素各取一个复高斯数。
真实 SAR 的斑点由于成像系统的冲激响应（PSF）和过采样，相邻像素是相关的，表现为 1~3 像素的颗粒。
本脚本先用高斯核平滑复高斯场来模拟这种相关性，然后完全按 add_gamma_noise 的方式生成幅度斑点
（L 视平均 + 乘到干净图上 + 截断到干净图最大值），只有"空间相关"这一处不同。

sigma=0 时与训练噪声完全相同，可作为对照组。

用法：
    python gen_corr_speckle.py --clean /path/to/clean_images --out /path/to/corr_speckle
可选参数：
    --sigmas 0 0.5 0.75 1.0 1.5   高斯核标准差（像素），越大颗粒越大
    --looks 1 2 4                视数
    --max-images 100             最多用多少张干净图
输出目录结构（每个组合一个子目录）：
    out/sigma0.75_L1/GT/xxx.png
    out/sigma0.75_L1/LQ/xxx.png
另外会生成 out/correlation.csv，记录每个 sigma 实测的相邻像素强度相关系数（横向/纵向）。
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image


def gauss_kernel(sigma):
    """一维高斯核，归一化为平方和为 1，这样平滑后复高斯场的方差不变（强度均值仍为 1）。"""
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / np.sqrt(np.sum(k ** 2))


def smooth(field, sigma):
    """可分离的二维高斯平滑（先沿行再沿列），只用 numpy。"""
    if sigma <= 0:
        return field
    k = gauss_kernel(sigma)
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 1, field)
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 0, f)
    return f


def speckle_amplitude(rows, cols, L, sigma, rng):
    """L 视、空间相关的幅度斑点，均值意义与 train.py 的 add_gamma_noise 相同。"""
    pad = max(1, int(np.ceil(4 * sigma))) if sigma > 0 else 0
    s = np.zeros((rows, cols))
    for _ in range(L):
        re = smooth(rng.standard_normal((rows + 2 * pad, cols + 2 * pad)), sigma)
        im = smooth(rng.standard_normal((rows + 2 * pad, cols + 2 * pad)), sigma)
        s += (re ** 2 + im ** 2) / 2          # 单视强度，均值 1
    return np.sqrt(s / L)


def lag1_corr(a):
    """强度图的相邻像素相关系数（横向、纵向）。"""
    a = a - a.mean()
    v = (a * a).mean()
    return (a[:, 1:] * a[:, :-1]).mean() / v, (a[1:, :] * a[:-1, :]).mean() / v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', required=True, help='干净图像目录（灰度或彩色均可，会转灰度）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--sigmas', type=float, nargs='+', default=[0, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument('--looks', type=int, nargs='+', default=[1, 2, 4])
    ap.add_argument('--max-images', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.clean)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')))
    names = names[:args.max_images]
    print(f'{len(names)} 张干净图')

    # 实测相关系数：用一块 512x512 的单视斑点强度估计
    rng = np.random.default_rng(12345)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'correlation.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sigma', 'lag1_corr_horizontal', 'lag1_corr_vertical'])
        for sg in args.sigmas:
            inten = speckle_amplitude(512, 512, 1, sg, rng) ** 2
            ch, cv = lag1_corr(inten)
            w.writerow([sg, f'{ch:.3f}', f'{cv:.3f}'])
            print(f'sigma={sg:<5} 相邻像素强度相关系数 横向 {ch:.3f} 纵向 {cv:.3f}')

    for sg in args.sigmas:
        for L in args.looks:
            d = os.path.join(args.out, f'sigma{sg:g}_L{L}')
            os.makedirs(os.path.join(d, 'GT'), exist_ok=True)
            os.makedirs(os.path.join(d, 'LQ'), exist_ok=True)
            # 每个组合用固定种子，保证可复现
            rng = np.random.default_rng(args.seed + int(sg * 1000) * 10 + L)
            for n in names:
                img = np.asarray(Image.open(os.path.join(args.clean, n)).convert('L'), dtype=np.float64)
                amp = speckle_amplitude(img.shape[0], img.shape[1], L, sg, rng)
                noisy = np.clip(img * amp, 0, img.max())   # 与 add_gamma_noise 相同：截断到干净图最大值
                stem = os.path.splitext(n)[0] + '.png'
                Image.fromarray(img.round().astype(np.uint8)).save(os.path.join(d, 'GT', stem))
                Image.fromarray(noisy.round().astype(np.uint8)).save(os.path.join(d, 'LQ', stem))
            print(f'完成 {d}')


if __name__ == '__main__':
    main()
