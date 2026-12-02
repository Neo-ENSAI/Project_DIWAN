import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class DiffusionSchedule:
    """
    Diffusion Schedule
    """

    def __init__(self, schedule: str, T: int):
        if schedule == "linear":
            betas = self.linear_schedule(T)
        elif schedule == "cosine":
            betas = self.cosine_schedule(T)
        else:
            raise ValueError(f"Unknown schedule : '{schedule}'")

        self.T = T
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = torch.cumprod(self.alphas)  

    def linear_schedule(T: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
        """
        Linear computation of beta_t (DDPM original)
        """

        return torch.linspace(beta_start, beta_end, T)

    def cosine_schedule(T, s: float = 0.008) -> torch.Tensor:
        """
        Cosine computation of beta_t (Nichols & al. 2021)
        """

        t = torch.linspace(0, T, T + 1)
        f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])

        return betas.clamp(1e-8, 0.999)

    def to(self, device: str): 
        """
        Move tensor on GPU
        """

        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)

        return self


class Diffusion:
    """
    Diffusion Modele
    """

    def __init__(self, schedule: DiffusionSchedule, model: nn.Module, noise_type: str = "gaussian"):
        self.schedule = schedule
        self.model = model
        if noise_type in ["gaussian", "poisson"]:
            self.noise_type = noise_type
        else:
            raise ValueError(f"Unkwown noise type : {self.noise_type}")

    def sample_noise(self, x_0: torch.Tensor):
        """
        Get the pur noise image, use to generate x_T or in the noisy forward process
        """
        if self.noise_type == "gaussian":
            return torch.randn_like(x_0)
        elif self.noise_type == "poisson":
            # TODO
            pass
            
    def q_process(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """
        Forward noisy porcess, noising the image x_0
        
        Formula : x_t = sqrt(alpha_bar_t) · x_0 + sqrt(1 - alpha_bar_t) * epsilon   
        from DDPM article
        """
        
        epsilon = noise
        sab = self.schedule.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        somab = self.schedule.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)

        return sab * x_0 + somab * epsilon

    def loss(self, x_0: torch.Tensor, t: int):
        """
        Compute the loss between the noise prediction model and the real noise added
        """
        noise = self.sample_noise(x_0)
        x_t = self.q_process(x_0, t, noise)
        pred = self.model(x_t, t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_process(self, shape, device):
        """
        Backward noisy processus, denoising the image x_t (INFERENCE)

        Formula : ...
        from DDPM article
        """
        x = torch.randn(shape, device=device)

        for t in reversed(range(self.schedule.T)):

            # Shape transformaton because each image of the batch need a t for prediction
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long) 
            pred_noise = self.model(x, t_batch)

            # Adding random noise to avoid determinisme
            if t > 0:
                z = torch.randn_like(x)
            else:
                z = torch.zeros_like(x)

            alpha = self.schedule.alphas[t]
            alpha_bar = self.schedule.alpha_bar[t]
            beta = self.schedule.betas[t]

            x = (1 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1 - alpha_bar)) * pred_noise
            ) + torch.sqrt(beta) * z

        return x



# Modèle pris d'un cours sur medium.com
# https://medium.com/@jakubstrawadev/diffusion-models-from-scratch-in-pytorch-a-step-by-step-guide-5ff4bb93ab73

class DiffusionUNet(nn.Module):
    """
    A simplified UNet-like architecture for diffusion-style models
    using time-step (and optional label) conditioning.

    Architecture outline (example with channels (64, 128, 256, 512, 1024)):
        Input (B, img_ch, H, W)
          -> stem conv -> 64
          -> Down stages: 64->128->256->512->1024  (each halves spatial dims)
          -> Up stages (mirrored with skip concatenation)
          -> final 1x1 conv -> (B, img_ch, H, W)

    Args:
        img_channels (int): Number of channels in input/output images.
        time_dim (int): Time embedding dimension.
        label_conditioning (bool): Whether to accept label conditioning.
        channel_sequence (Sequence[int]): Sequence of feature channel widths.
    """
    def __init__(
        self,
        img_channels: int = 3,
        time_dim: int = 128,
        label_conditioning: bool = False,
        channel_sequence: Sequence[int] = (64, 128, 256, 512, 1024)
    ):
        super().__init__()
        self.time_dim = time_dim
        self.label_conditioning = label_conditioning

        # Stem
        self.stem = nn.Conv2d(img_channels, channel_sequence[0], 3, padding=1)

        # Down path
        self.down_blocks = nn.ModuleList([
            UNetStage(c_in, c_out, time_dim, label_conditioning, downsample=True)
            for c_in, c_out in zip(channel_sequence, channel_sequence[1:])
        ])

        # Up path (reverse order)
        rev_channels = channel_sequence[::-1]
        self.up_blocks = nn.ModuleList([
            UNetStage(c_in, c_out, time_dim, label_conditioning, downsample=False)
            for c_in, c_out in zip(rev_channels, rev_channels[1:])
        ])

        # Output projection
        self.head = nn.Conv2d(channel_sequence[0], img_channels, 1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, *, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x (Tensor): Input batch of images (B, C, H, W).
            timesteps (Tensor): Shape (B,) time step indices.
            labels (Optional[Tensor]): Shape (B, 1) label tensor if label conditioning is enabled.

        Returns:
            Tensor: Output tensor of same shape as input `x`.
        """
        skips = []
        h = self.stem(x)

        # Encoder / downsampling path (store skips)
        for down in self.down_blocks:
            h = down(h, timesteps, labels=labels)
            skips.append(h)

        # Decoder / upsampling path (use reversed skips)
        for up, skip in zip(self.up_blocks, reversed(skips)):
            # Concatenate current features with corresponding skip
            h = up(torch.cat([h, skip], dim=1), timesteps, labels=labels)

        return self.head(h)

