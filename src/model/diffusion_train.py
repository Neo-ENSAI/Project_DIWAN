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
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bar = self.alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1 - self.alpha_bar).sqrt()

    @staticmethod
    def linear_schedule(T: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
        """
        Linear computation of beta_t (DDPM original)
        """

        return torch.linspace(beta_start, beta_end, T)

    @staticmethod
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
        if noise_type != "gaussian":
            raise ValueError(f"DDPM requires Gaussian noise, got {noise_type!r}")
        self.noise_type = noise_type

    def sample_noise(self, x_0: torch.Tensor):
        """
        Get the pur noise image, use to generate x_T or in the noisy forward process
        """
        return torch.randn_like(x_0)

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

    def loss(self, x_0: torch.Tensor, condition: torch.Tensor, t: torch.Tensor
        ):
        """
        Compute the loss between the noise prediction model and the real noise added
        x0 l'ensemble des elts d'un batch
        """
        noise = self.sample_noise(x_0)
        x_t = self.q_process(x_0, noise=noise, t=t)
        pred = self.model(torch.cat([x_t, condition], dim=1), t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_process(self, shape, condition, device):
        """
        Backward noisy processus, denoising the image x_t (INFERENCE)

        Formula : ...
        from DDPM article
        """
        x = torch.randn(shape, device=device)

        for t in reversed(range(self.schedule.T)):

            # Shape transformaton because each image of the batch need a t for prediction
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            pred_noise = self.model(torch.cat([x, condition], dim=1), t_batch)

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


class DiffusionTrainer:
    """Train a conditional DDPM on batches of (CT and LS, HS)."""

    def __init__(self, diffusion: Diffusion, optimizer, device):
        self.diffusion = diffusion
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.diffusion.schedule.to(self.device)

    def _fit_normalization(self, train_loader):
        # Estimate one range per channel from the training split.
        lower = torch.full((3,), float("inf"))
        upper = torch.full((3,), -float("inf"))
        for condition, hs in train_loader:
            images = torch.cat((condition, hs), dim=1)
            lower = torch.minimum(lower, images.amin(dim=(0, 2, 3)).cpu())
            upper = torch.maximum(upper, images.amax(dim=(0, 2, 3)).cpu())

        if not (torch.isfinite(lower).all() and torch.isfinite(upper).all()):
            raise ValueError("Expected finite CT, LS and HS values in a nonempty training split")
        self.lower = lower.to(self.device).view(1, 3, 1, 1)
        span = (upper - lower).to(self.device).view(1, 3, 1, 1)
        self.span = torch.where(span > 0, span, 1.0)

    def _normalize(self, images, channels):
        images = images.to(self.device, dtype=torch.float32)
        return 2 * (images - self.lower[:, channels]) / self.span[:, channels] - 1

    def _run_epoch(self, loader, training):
        self.diffusion.model.train(training)
        total_loss = 0.0
        sample_count = 0

        with torch.set_grad_enabled(training):
            for condition, hs in loader:
                condition = self._normalize(condition, slice(0, 2))
                hs = self._normalize(hs, slice(2, 3))

                # Draw one diffusion timestep per image.
                t = torch.randint(self.diffusion.schedule.T, (hs.shape[0],), device=self.device)
                if training:
                    self.optimizer.zero_grad()

                # Diffusion.loss noises HS, predicts the noise and computes the MSE.
                loss = self.diffusion.loss(hs, condition, t)
                if training:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * hs.shape[0]
                sample_count += hs.shape[0]

        if sample_count == 0:
            raise ValueError("Expected a nonempty training or validation loader")
        return total_loss / sample_count

    def fit(self, train_loader, validation_loader, epochs):
        self._fit_normalization(train_loader)
        for epoch in range(1, epochs + 1):
            train_loss = self._run_epoch(train_loader, training=True)
            validation_loss = self._run_epoch(validation_loader, training=False)
            print(
                f"Époque {epoch}/{epochs} | "
                f"MSE bruit train {train_loss:.6f} | validation {validation_loss:.6f}",
                flush=True,
            )

    @torch.no_grad()
    def sample(self, condition):
        """Reconstruct HS and return it in the original dose scale."""
        self.diffusion.model.eval()
        condition = self._normalize(condition, slice(0, 2))
        batch, _, height, width = condition.shape
        hs = self.diffusion.p_process((batch, 1, height, width), condition, self.device)
        return (hs + 1) * 0.5 * self.span[:, 2:3] + self.lower[:, 2:3]
