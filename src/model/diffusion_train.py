import math
import torch
import torch.nn as nn
import torch.nn.functional as F



# Phase 1 : Le noise schedule 


class DiffusionSchedule:
    """
    Diffusion class
    """

    def __init__(self, schedule: str, T, betas):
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

    def cosine_schedule():
        """
        Cosine computation of beta_t ()
        """
        pass





# Phase 2 : Les fonctions de bruitage

class NoiseProcess:
    """

    """

    def __init__(self, schedule, noise_params, noise_type="gaussian"):
        """
        Initialization of the parameters
        """
        self.schedule = schedule
        self.noise_type = noise_type
        self.noise_params = noise_params 

    def sample_noise(self, x0):
        """
        Get a sample from a noise distribution
        """
        if self.noise_type == "gaussian":
            return torch.randn_like(x0)
        elif self.noise_type == "poisson":
            #TODO
            pass
        else:
            raise ValueError(f"Unknown noise : '{noise_type}'")
            


    def forward_process_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """
        Computing the forward porcess on diffusion :
        
        x_t = sqrt(alpha_bar_t) · x0 + sqrt(1 - alpha_bar_t) * epsilon   
        """
        
        epsilon = noise
        sab = self.schedule.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        somab = self.schedule.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)

        return sab * x0 + somab * epsilon, noise


    def loss(self, model, x0: torch.Tensor):
        """
        Compute the loss of the model
        """
        t = torch.randint(0, self.schedule.T, (x0.shape[0],), device=x0.device)
        noise = self.sample_noise(x0)
        x_t = self.forward_process(x0, t, noise)
        pred = model(x_t, t)
        return F.mse_loss(pred, noise)


    def sample_xT(self, shape, device):
        """
        Starting point of sampling for backward process (depends on the noise)
        """
        if self.noise_type == "gaussian":
            return torch.randn(shape, device=device)
        elif self.noise_type == "poisson":
            #TODO
            pass


# Phase 3 : Le dataset et la gestion des données


x_sample = torch.tensor(np.stack([ct_img, ls_img], axis=0), dtype=torch.float32)
x_sample = x_sample.unsqueeze(0)     # (2, H, W) → (1, 2, H, W)


# Phase 4 : Le réseau epsilon_theta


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

