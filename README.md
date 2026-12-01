# SAR-RWKV

PyTorch implementation of **SAR-RWKV: SAR Image Denoising Based on Sparse Attention Receptance Weighted Key-Value Network**.

SAR-RWKV is a despeckling network for single-channel SAR amplitude images. It has three main parts:

- **Sparse Spatial Mix (SSM).** A bidirectional RWKV-6 weighted key–value (WKV) operator. A content-adaptive Top-K gate is applied to the keys, so only the locations with the strongest key responses write into the global context. The retention ratio ρ of each block is learned with a straight-through estimator.
- **Channel Frequency Mixing (CFM).** A local depthwise-convolution path, then two parallel branches: channel mixing, and Adaptive Frequency Mixing (AFM), which reweights radial bands of the orthonormal 2-D DCT spectrum. The two branches are combined by an Adaptive Feature Fusion (AFF) module.
- **Multi-Scale Total Variation (MSTV) loss.** A first-order TV term, weighted pixel-wise by an entropy-like measure of the local variance (window sizes 3, 5, 7) and by the gradient magnitude.

## Files

| File | Description |
|---|---|
| `model.py` | SAR-RWKV network (`RWKV_LRRNet`) |
| `wkv_chunk.py` | Chunk-parallel bidirectional WKV6 based on [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (used by default) |
| `cuda/` | Serial CUDA WKV6 kernel (alternative, set `WKV_KERNEL = 'cuda'` in `model.py`) |
| `train.py` | Training with online speckle simulation and the L1 + MSE + MSTV loss |
| `test.py` | Inference on a folder of noisy images |
| `run_rho_sweep.py` | Trains one model for each initial retention ratio ρ |
| `gen_corr_speckle.py` | Generates test sets with spatially correlated speckle |

## Requirements

- Python 3.10+
- PyTorch 2.x with CUDA. With the default chunk kernel you also need Triton; with the serial CUDA kernel you need a compiler for the JIT build.

```bash
pip install -r requirements.txt
```

## Data

Training uses clean grayscale images only, and speckle is added online. Put the images in:

```
dataset_root/
  train/   *.png | *.jpg | *.tif
  val/     *.png | *.jpg | *.tif
```

In the paper, the clean images are 1000 images from the UC Merced Land Use dataset, converted to grayscale. Each image is padded or cropped to 256×256. Training uses random 64×64 patches.

Speckle is simulated as fully developed multiplicative amplitude speckle. The number of looks L is drawn uniformly from {1, 2, 3, 4}, and the speckled amplitude is clipped at the maximum of the clean image (`add_gamma_noise` in `train.py`).

## Training

```bash
python train.py --dataset /path/to/dataset_root --output experiments/sar_rwkv \
                --epochs 200 --batch_size 4 --rho 0.7
```

- **Loss.** The defaults are `--λ_l1 0.5 --λ_mse 0.5 --λ_mstv 0.005`. The MSTV term is switched on at epoch 150 of 200. Its weight then grows linearly as min(λ_MSTV, 0.01(e/E − 0.5)), where e is the current epoch and E is the total number of epochs.
- **Retention ratio.** `--rho` sets the initial ρ. ρ is learned in every block (`--learn_rho` is on by default).
- **Optimizer.** AdamW (weight decay 1e-4; none on ρ) with cosine annealing.
- **Outputs.** Checkpoints are saved to `<output>/checkpoints/epoch_N.pth`. The learned ρ of every block is logged to `<output>/rho_log.jsonl`.
- **Spatially correlated speckle.** Set `CORR_SPECKLE = True` at the top of `train.py`. The complex Gaussian field is then smoothed with a Gaussian kernel whose standard deviation is 0 with probability 0.3 and otherwise drawn from U(0, 1.5) pixels. The four models of Table IX in the paper were trained with this setting.

Training all four initial retention ratios (0.3, 0.5, 0.7, 0.9):

```bash
python run_rho_sweep.py --dataset /path/to/dataset_root --output experiments/rho_sweep --batch_size 4
```

## Testing

```bash
python test.py --ckpt experiments/sar_rwkv/checkpoints/epoch_200.pth \
               --input /path/to/noisy_images --output results/
```

Images are read as single-channel images scaled to [0, 1]. The denoised images are saved with the same file names.

## Correlated-speckle test sets

```bash
python gen_corr_speckle.py --clean /path/to/clean_images --out corr_speckle \
                           --sigmas 0 0.5 0.75 1.0 1.5 --looks 1 2 4
```

This writes one `GT/` + `LQ/` folder pair for each (σ, L) combination. It also writes `correlation.csv`, which lists the measured correlation coefficient between adjacent pixels for each σ (about 0, 0.07, 0.40, 0.61, and 0.80).

## Citation

The paper is under review at *IEEE Transactions on Aerospace and Electronic Systems*. The citation will be added after publication.
