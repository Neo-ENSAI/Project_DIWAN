import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal timestep embedding followed by a small MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return self.mlp(emb)


class ResBlock(nn.Module):
    """Residual conv block with timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        groups1 = min(8, in_ch)
        while in_ch % groups1 != 0 and groups1 > 1:
            groups1 -= 1

        groups2 = min(8, out_ch)
        while out_ch % groups2 != 0 and groups2 > 1:
            groups2 -= 1

        self.norm1 = nn.GroupNorm(groups1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.norm2 = nn.GroupNorm(groups2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.shortcut(x)


class diffUNet(nn.Module):
    """
    Minimal conditional diffusion U-Net.
    Input x: (B, 3, H, W) -> [noisy_HS (x_t), LS, CT]
    Input t: (B,)         -> diffusion timestep
    Output:  (B, 1, H, W) -> predicted noise eps
    """

    def __init__(self, in_channels: int = 3, out_ch: int = 1, base_ch: int = 32, time_dim: int = 128):
        super().__init__()
        chs = [base_ch, base_ch * 2, base_ch * 4]
        self.time_mlp = SinusoidalTimeEmb(time_dim)

        self.inc = nn.Conv2d(in_channels, chs[0], kernel_size=3, padding=1)
        self.enc1 = ResBlock(chs[0], chs[0], time_dim)
        self.enc2 = ResBlock(chs[0], chs[1], time_dim)
        self.enc3 = ResBlock(chs[1], chs[2], time_dim)

        self.pool = nn.MaxPool2d(2)
        self.bot1 = ResBlock(chs[2], chs[2] * 2, time_dim)
        self.bot2 = ResBlock(chs[2] * 2, chs[2], time_dim)

        self.up3 = nn.ConvTranspose2d(chs[2], chs[2], kernel_size=2, stride=2)
        self.dec3 = ResBlock(chs[2] * 2, chs[1], time_dim)

        self.up2 = nn.ConvTranspose2d(chs[1], chs[1], kernel_size=2, stride=2)
        self.dec2 = ResBlock(chs[1] * 2, chs[0], time_dim)

        self.up1 = nn.ConvTranspose2d(chs[0], chs[0], kernel_size=2, stride=2)
        self.dec1 = ResBlock(chs[0] * 2, chs[0], time_dim)

        self.out_conv = nn.Conv2d(chs[0], out_ch, kernel_size=1)

    @staticmethod
    def _upsample_and_cat(up_layer: nn.Module, x_dec: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_up = up_layer(x_dec)
        if x_up.shape[-2:] != x_skip.shape[-2:]:
            x_up = F.interpolate(x_up, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x_skip, x_up], dim=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(timesteps)

        h0 = self.inc(x)
        e1 = self.enc1(h0, t_emb)
        e2 = self.enc2(self.pool(e1), t_emb)
        e3 = self.enc3(self.pool(e2), t_emb)

        b = self.bot2(self.bot1(self.pool(e3), t_emb), t_emb)

        d3 = self.dec3(self._upsample_and_cat(self.up3, b, e3), t_emb)
        d2 = self.dec2(self._upsample_and_cat(self.up2, d3, e2), t_emb)
        d1 = self.dec1(self._upsample_and_cat(self.up1, d2, e1), t_emb)

        return self.out_conv(d1)


class diffUnetTrainer:
    """
    Conditional DDPM trainer for medical image reconstruction.
    Dataloader batches yield (cond, target):
      cond:   (B, 2, H, W) -> [LS, CT]
      target: (B, 1, H, W) -> HS
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_epochs: int = 30,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        sample_steps: int | None = None,
        device: torch.device | str = "cpu",
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.max_epochs = max_epochs
        self.num_timesteps = num_timesteps
        self.sample_steps = sample_steps or num_timesteps
        self.device = torch.device(device)
        self.history: dict[str, list[float]] = {
            "train_noise_loss": [],
            "val_noise_loss": [],
            "val_recon_mse": [],
        }

        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_ab = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_1m_ab = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_ab * x0 + sqrt_1m_ab * noise

    def _noise_loss_batch(self, cond: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bsz = target.size(0)
        t = torch.randint(0, self.num_timesteps, (bsz,), device=self.device, dtype=torch.long)
        noise = torch.randn_like(target)
        x_t = self.q_sample(target, t, noise)
        model_in = torch.cat([x_t, cond], dim=1)
        pred_noise = self.model(model_in, t)
        return self.criterion(pred_noise, noise)

    def _run_noise_epoch(self, dataloader, train: bool) -> float:
        self.model.train(train)
        total_loss = 0.0
        n_samples = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for cond, target in dataloader:
                cond = cond.to(self.device, non_blocking=True).float()
                target = target.to(self.device, non_blocking=True).float()

                if train:
                    self.optimizer.zero_grad()

                loss = self._noise_loss_batch(cond, target)

                if train:
                    loss.backward()
                    self.optimizer.step()

                bsz = target.size(0)
                total_loss += loss.item() * bsz
                n_samples += bsz

        return total_loss / max(n_samples, 1)

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """
        Reconstruct HS from cond = [LS, CT] of shape (B, 2, H, W).
        Uses strided timesteps when steps < num_timesteps for faster previewing.
        """
        self.model.eval()
        cond = cond.to(self.device).float()
        bsz, _, h, w = cond.shape
        x_t = torch.randn((bsz, 1, h, w), device=self.device)

        n_steps = min(steps or self.sample_steps, self.num_timesteps)
        step_indices = torch.linspace(
            self.num_timesteps - 1, 0, steps=n_steps, device=self.device
        ).long()

        for idx, step in enumerate(step_indices):
            step_int = int(step.item())
            t = torch.full((bsz,), step_int, device=self.device, dtype=torch.long)
            pred_noise = self.model(torch.cat([x_t, cond], dim=1), t)

            alpha_bar_t = self.alphas_cumprod[step_int]
            x0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)

            if idx < len(step_indices) - 1:
                prev_step = int(step_indices[idx + 1].item())
                alpha_bar_prev = self.alphas_cumprod[prev_step]
                # DDIM-style deterministic/light-stochastic transition for clean, fast previews
                direction = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev, min=0.0)) * pred_noise
                x_t = torch.sqrt(alpha_bar_prev) * x0_pred + direction
            else:
                x_t = x0_pred

        return x_t

    @torch.no_grad()
    def evaluate_reconstruction_mse(self, dataloader, max_batches: int = 2, steps: int = 50) -> float:
        """Compute MSE between reconstructed HS and ground-truth HS on a subset of batches."""
        mse_sum = 0.0
        n_samples = 0
        for b_idx, (cond, target) in enumerate(dataloader):
            if b_idx >= max_batches:
                break
            cond = cond.to(self.device, non_blocking=True).float()
            target = target.to(self.device, non_blocking=True).float()
            recon = self.sample(cond, steps=steps)
            batch_mse = F.mse_loss(recon, target, reduction="mean").item()
            bsz = target.size(0)
            mse_sum += batch_mse * bsz
            n_samples += bsz
        return mse_sum / max(n_samples, 1)

    def fit(self, train_dataloader, validation_dataloader=None, recon_every: int = 5):
        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._run_noise_epoch(train_dataloader, train=True)
            self.history["train_noise_loss"].append(train_loss)

            log_msg = f"Epoch {epoch:02d}/{self.max_epochs:02d} | train_noise_loss: {train_loss:.6f}"

            if validation_dataloader is not None:
                val_loss = self._run_noise_epoch(validation_dataloader, train=False)
                self.history["val_noise_loss"].append(val_loss)
                log_msg += f" | val_noise_loss: {val_loss:.6f}"

                if epoch % recon_every == 0 or epoch == self.max_epochs:
                    recon_mse = self.evaluate_reconstruction_mse(validation_dataloader)
                    self.history["val_recon_mse"].append(recon_mse)
                    log_msg += f" | val_recon_mse: {recon_mse:.6f}"

            print(log_msg)

        return self.history