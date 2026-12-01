"""Denoise SAR amplitude images with a trained SAR-RWKV model.

    python test.py --ckpt experiments/sar_rwkv/checkpoints/epoch_200.pth \
                   --input /path/to/noisy_images --output results/

--input can be a directory of images or a single image. Images are read as
single-channel (grayscale) amplitude images scaled to [0, 1]; the denoised
images are written to --output with the same file names.
"""
import argparse
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from model import RWKV_LRRNet

IMG_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def build_model():
    # Same configuration as in train.py
    return RWKV_LRRNet(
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
    )


def main():
    ap = argparse.ArgumentParser(description='SAR-RWKV inference')
    ap.add_argument('--ckpt', required=True, help='checkpoint saved by train.py (epoch_N.pth)')
    ap.add_argument('--input', required=True, help='image file or directory of images')
    ap.add_argument('--output', required=True, help='output directory')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt['model'], strict=False)
    model.eval()

    if os.path.isdir(args.input):
        paths = sorted(os.path.join(args.input, f) for f in os.listdir(args.input)
                       if f.lower().endswith(IMG_EXT))
    else:
        paths = [args.input]
    os.makedirs(args.output, exist_ok=True)

    to_tensor = transforms.ToTensor()
    with torch.no_grad():
        for p in tqdm(paths, desc='Denoising'):
            x = to_tensor(Image.open(p).convert('L')).unsqueeze(0).to(device)
            y = model(x)
            save_image(y, os.path.join(args.output, os.path.basename(p)))
    print(f'{len(paths)} images written to {args.output}')


if __name__ == '__main__':
    main()
