import argparse
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms

from .dataset import MovingMNIST
from .model import VideoUNet
from .diffusion import Diffusion


def train(epochs=50, batch_size=16, lr=2e-4, device="cuda", ckpt="checkpoint.pt"):
    mnist = MNIST(root="./data", train=True, download=True,
                  transform=transforms.ToTensor())
    mnist_data = mnist.data.float() / 255.0            # [N, 28, 28]

    ds = MovingMNIST(mnist_data)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4)

    model = VideoUNet().to(device)
    diff = Diffusion(model, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    for ep in range(epochs):
        for step, clip in enumerate(dl):
            clip = clip.squeeze(2).permute(0, 2, 1, 3, 4).to(device)  # -> [B,1,T,H,W]
            loss = diff.loss(clip)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 100 == 0:
                print(f"epoch {ep} step {step} loss {loss.item():.4f}")
        torch.save(model.state_dict(), ckpt)
    return diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt", default="checkpoint.pt")
    args = p.parse_args()
    train(args.epochs, args.batch_size, args.lr, args.device, args.ckpt)
