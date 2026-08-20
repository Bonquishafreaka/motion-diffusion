import argparse
import torch
import imageio

from .model import VideoUNet
from .diffusion import Diffusion


@torch.no_grad()
def generate_gif(ckpt="checkpoint.pt", path="sample.gif",
                 n_frames=16, size=64, fps=8, device="cuda"):
    model = VideoUNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    diff = Diffusion(model, device=device)

    vid = diff.sample((1, 1, n_frames, size, size))[0, 0]   # [T,H,W]
    frames = (((vid + 1) / 2) * 255).clamp(0, 255).byte().cpu().numpy()
    imageio.mimsave(path, frames, fps=fps)
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint.pt")
    p.add_argument("--path", default="sample.gif")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    generate_gif(ckpt=args.ckpt, path=args.path, device=args.device)
