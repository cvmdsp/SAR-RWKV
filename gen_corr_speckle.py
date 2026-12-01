"""Generate test sets with spatially correlated speckle.

The training speckle (add_gamma_noise in train.py) is independent from pixel to pixel.
Here the complex Gaussian field of each look is first smoothed with a Gaussian kernel to
introduce spatial correlation; everything else is the same as in add_gamma_noise
(L-look averaging, multiplication with the clean image, clipping at its maximum).

sigma = 0 gives exactly the training speckle and can be used as the reference.

Usage:
    python gen_corr_speckle.py --clean /path/to/clean_images --out /path/to/corr_speckle
Options:
    --sigmas 0 0.5 0.75 1.0 1.5   standard deviation of the Gaussian kernel in pixels
    --looks 1 2 4                 numbers of looks
    --max-images 100              maximum number of clean images
Output (one subdirectory per combination):
    out/sigma0.75_L1/GT/xxx.png
    out/sigma0.75_L1/LQ/xxx.png
out/correlation.csv lists the measured adjacent-pixel intensity correlation
(horizontal / vertical) for each sigma.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image


def gauss_kernel(sigma):
    """1-D Gaussian kernel normalized to unit energy, so that the variance of the smoothed
    complex Gaussian field is unchanged (mean intensity stays 1)."""
    r = max(1, int(np.ceil(4 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / np.sqrt(np.sum(k ** 2))


def smooth(field, sigma):
    """Separable 2-D Gaussian smoothing (rows, then columns), numpy only."""
    if sigma <= 0:
        return field
    k = gauss_kernel(sigma)
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 1, field)
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 0, f)
    return f


def speckle_amplitude(rows, cols, L, sigma, rng):
    """L-look spatially correlated amplitude speckle, normalized as in add_gamma_noise."""
    pad = max(1, int(np.ceil(4 * sigma))) if sigma > 0 else 0
    s = np.zeros((rows, cols))
    for _ in range(L):
        re = smooth(rng.standard_normal((rows + 2 * pad, cols + 2 * pad)), sigma)
        im = smooth(rng.standard_normal((rows + 2 * pad, cols + 2 * pad)), sigma)
        s += (re ** 2 + im ** 2) / 2          # single-look intensity, mean 1
    return np.sqrt(s / L)


def lag1_corr(a):
    """Adjacent-pixel correlation coefficient of an intensity image (horizontal, vertical)."""
    a = a - a.mean()
    v = (a * a).mean()
    return (a[:, 1:] * a[:, :-1]).mean() / v, (a[1:, :] * a[:-1, :]).mean() / v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', required=True, help='directory of clean images (converted to grayscale)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--sigmas', type=float, nargs='+', default=[0, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument('--looks', type=int, nargs='+', default=[1, 2, 4])
    ap.add_argument('--max-images', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.clean)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')))
    names = names[:args.max_images]
    print(f'{len(names)} clean images')

    # measured correlation, estimated from a 512x512 single-look speckle intensity
    rng = np.random.default_rng(12345)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'correlation.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sigma', 'lag1_corr_horizontal', 'lag1_corr_vertical'])
        for sg in args.sigmas:
            inten = speckle_amplitude(512, 512, 1, sg, rng) ** 2
            ch, cv = lag1_corr(inten)
            w.writerow([sg, f'{ch:.3f}', f'{cv:.3f}'])
            print(f'sigma={sg:<5} adjacent-pixel intensity correlation: horizontal {ch:.3f}, vertical {cv:.3f}')

    for sg in args.sigmas:
        for L in args.looks:
            d = os.path.join(args.out, f'sigma{sg:g}_L{L}')
            os.makedirs(os.path.join(d, 'GT'), exist_ok=True)
            os.makedirs(os.path.join(d, 'LQ'), exist_ok=True)
            # fixed seed per combination for reproducibility
            rng = np.random.default_rng(args.seed + int(sg * 1000) * 10 + L)
            for n in names:
                img = np.asarray(Image.open(os.path.join(args.clean, n)).convert('L'), dtype=np.float64)
                amp = speckle_amplitude(img.shape[0], img.shape[1], L, sg, rng)
                noisy = np.clip(img * amp, 0, img.max())   # clipped at the clean maximum, as in add_gamma_noise
                stem = os.path.splitext(n)[0] + '.png'
                Image.fromarray(img.round().astype(np.uint8)).save(os.path.join(d, 'GT', stem))
                Image.fromarray(noisy.round().astype(np.uint8)).save(os.path.join(d, 'LQ', stem))
            print(f'done: {d}')


if __name__ == '__main__':
    main()
