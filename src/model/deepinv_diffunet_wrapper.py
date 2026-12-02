import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
import deepinv as dinv


class DiffUNetWrapper(nn.Module):
    """
    Minimal wrapper around deepinv.models.DiffUNet for:
      - Input x:         (B, 3, H, W) -> [noisy_HS, LS, CT]
      - Input timesteps: (B,)         -> integer or float timestep
      - Output:          (B, 1, H, W) -> predicted noise eps
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        num_timesteps: int = 1000,
        pretrained: str = None,
        pad_multiple: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_timesteps = num_timesteps
        self.pad_multiple = pad_multiple

        sig = inspect.signature(dinv.models.DiffUNet.__init__)
        kwargs = {}
        if "pretrained" in sig.parameters:
            kwargs["pretrained"] = pretrained

        self.net = dinv.models.DiffUNet(**kwargs)

        # Ensure first conv accepts `in_channels` (e.g., 3)
        first_conv_name, first_conv = self._find_conv(self.net, from_end=False)
        if first_conv is not None and first_conv.in_channels != in_channels:
            new_first = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                dilation=first_conv.dilation,
                groups=1,
                bias=first_conv.bias is not None,
            )
            self._replace_module(self.net, first_conv_name, new_first)

        # Ensure last conv outputs `out_channels` (e.g., 1)
        last_conv_name, last_conv = self._find_conv(self.net, from_end=True)
        if last_conv is not None and last_conv.out_channels != out_channels:
            new_last = nn.Conv2d(
                last_conv.in_channels,
                out_channels,
                kernel_size=last_conv.kernel_size,
                stride=last_conv.stride,
                padding=last_conv.padding,
                dilation=last_conv.dilation,
                groups=1,
                bias=last_conv.bias is not None,
            )
            self._replace_module(self.net, last_conv_name, new_last)

    @staticmethod
    def _find_conv(module: nn.Module, from_end: bool = False):
        items = list(module.named_modules())
        if from_end:
            items = reversed(items)
        for name, mod in items:
            if isinstance(mod, nn.Conv2d):
                return name, mod
        return None, None

    @staticmethod
    def _replace_module(root: nn.Module, target_name: str, new_module: nn.Module) -> None:
        parts = target_name.split(".")
        parent = root
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)

    def _pad_to_multiple(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if not self.pad_multiple:
            return x, (x.shape[-2], x.shape[-1])
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (self.pad_multiple - h % self.pad_multiple) % self.pad_multiple
        pad_w = (self.pad_multiple - w % self.pad_multiple) % self.pad_multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, (h, w)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        x_padded, (orig_h, orig_w) = self._pad_to_multiple(x)

        # Map integer timesteps [0, T-1] to normalized [0, 1] sigma/timestep values
        t_norm = timesteps.float().clamp(min=0) / max(self.num_timesteps - 1, 1)

        # deepinv DiffUNet typically expects (x, sigma/timestep)
        try:
            out = self.net(x_padded, t_norm)
        except TypeError:
            # Fallback if a specific deepinv version expects a scalar float
            out = self.net(x_padded, float(t_norm.mean().item()))

        out = out[..., :orig_h, :orig_w]
        if out.shape[1] != self.out_channels:
            out = out[:, : self.out_channels, :, :]
        return out