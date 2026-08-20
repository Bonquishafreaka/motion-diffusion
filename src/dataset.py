import torch
import numpy as np
from torch.utils.data import Dataset


class MovingMNIST(Dataset):
    def __init__(self, mnist_data, num_frames=16, img_size=64, n_digits=2, length=10000):
        self.mnist = mnist_data          # tensor [N, 28, 28], values 0-1
        self.num_frames = num_frames
        self.img_size = img_size
        self.n_digits = n_digits
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        canvas = np.zeros((self.num_frames, self.img_size, self.img_size), dtype=np.float32)
        for _ in range(self.n_digits):
            digit = self.mnist[np.random.randint(len(self.mnist))].numpy()
            d = digit.shape[0]
            x, y = np.random.randint(0, self.img_size - d, size=2)
            vx, vy = np.random.randint(-4, 5, size=2)
            for t in range(self.num_frames):
                x = np.clip(x + vx, 0, self.img_size - d)
                y = np.clip(y + vy, 0, self.img_size - d)
                if x in (0, self.img_size - d): vx = -vx
                if y in (0, self.img_size - d): vy = -vy
                canvas[t, y:y+d, x:x+d] = np.maximum(canvas[t, y:y+d, x:x+d], digit)
        clip = torch.from_numpy(canvas).unsqueeze(1)   # [T, 1, H, W]
        return clip * 2 - 1                            # scale to [-1, 1]
