import torch
import torch.nn.functional as F


class Diffusion:
    def __init__(self, model, timesteps=1000, device="cuda"):
        self.model = model
        self.T = timesteps
        self.device = device
        betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alphas = 1 - betas
        self.acp = torch.cumprod(self.alphas, dim=0)          # alpha-bar
        self.betas = betas

    def q_sample(self, x0, t, noise):
        ab = self.acp[t][:, None, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, x0):
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=self.device)
        noise = torch.randn_like(x0)
        pred = self.model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, shape):
        x = torch.randn(shape, device=self.device)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            pred = self.model(x, t)
            a, ab, beta = self.alphas[i], self.acp[i], self.betas[i]
            mean = (x - beta / (1 - ab).sqrt() * pred) / a.sqrt()
            x = mean + (beta.sqrt() * torch.randn_like(x) if i > 0 else 0)
        return x.clamp(-1, 1)
