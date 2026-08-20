# Video Diffusion

A compact conditional video-generation model built from scratch in PyTorch. It
learns to generate short grayscale video clips using a 3D-convolutional U-Net
trained with a denoising diffusion (DDPM) objective. Trained on Moving MNIST —
a self-generating dataset of digits bouncing around a canvas — so the whole
project runs on a single consumer GPU without any external data downloads.

## Why this design

Training a full text-to-video model from scratch is compute-prohibitive. This
project instead demonstrates the core ideas behind modern video generators at a
tractable scale:

- **3D convolutions** throughout the U-Net, so the network models *motion*
  across frames rather than treating each frame independently.
- **Spatial-only downsampling** (`stride=(1, 2, 2)`) to preserve temporal
  resolution while reducing spatial cost — a common gotcha when moving from 2D
  to 3D U-Nets.
- **DDPM** formulation kept deliberately simple and readable, so the diffusion
  math is easy to follow.

## Structure

- `src/dataset.py` — Moving MNIST dataset (generates clips on the fly)
- `src/blocks.py` — sinusoidal timestep embedding + 3D residual block
- `src/model.py` — 3D U-Net denoiser
- `src/diffusion.py` — DDPM forward/reverse process and sampler
- `src/train.py` — training loop
- `src/generate.py` — sampling + GIF export

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python -m src.train --epochs 50 --batch_size 16
```

Downloads MNIST automatically and writes `checkpoint.pt`. Expect a few hours on
a single GPU for reasonable samples.

## Generate

```bash
python -m src.generate --ckpt checkpoint.pt --path sample.gif
```

Produces a 16-frame, 64×64 GIF of generated motion.

## Possible extensions

- **DDIM sampling** to cut generation from 1000 steps to ~50.
- **Class conditioning** on digit identity for controllable output.
- **Text conditioning** via a small prompt embedding for a mini text-to-video.
