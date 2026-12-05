import math
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn

from .VIVNet_arch import VIVNet as RestorationPrior
from .arch_util import LayerNorm
from .igt import GlobalWindowRouter


class UncertaintyGatedFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, num_heads, bias, img_ch=3):
        super().__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.patch_size = 8

        self.dim = dim
        self.num_heads = num_heads
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by positive num_heads ({num_heads})")
        self.head_dim = self.dim // self.num_heads
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )

        self.fft = nn.Parameter(
            torch.zeros((
                self.num_heads,
                self.head_dim,
                1,
                1,
                self.patch_size,
                self.patch_size // 2 + 1,
            ))
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        # Training-only projections must not change backbone initialization.
        with torch.random.fork_rng(devices=[]):
            self.scale_out = nn.Sequential(nn.ELU(), nn.Conv2d(hidden_features, img_ch, 1))
            nn.init.normal_(self.scale_out[-1].weight, std=0.01)
            nn.init.constant_(self.scale_out[-1].bias, math.log(math.expm1(0.05)))

    def forward(self, x, return_aux=False):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)

        x_patch = rearrange(
            x,
            "b (c d) (h patch1) (w patch2) -> b c d h w patch1 patch2",
            c=self.num_heads,
            patch1=self.patch_size,
            patch2=self.patch_size,
        )
        x_patch_fft = torch.fft.rfft2(x_patch.float())
        x_patch_fft = x_patch_fft + x_patch_fft * self.fft
        x_patch = torch.fft.irfft2(x_patch_fft, s=(self.patch_size, self.patch_size))
        x = rearrange(
            x_patch,
            "b c d h w patch1 patch2 -> b (c d) (h patch1) (w patch2)",
            patch1=self.patch_size,
            patch2=self.patch_size,
        )

        if not return_aux:
            return x
        # No detach: uncertainty supervision must reach x2 and its DWConv.
        log_scale = (F.softplus(self.scale_out(x2).float()) + 1e-4).log()
        return x, log_scale


class DirectionalScan(nn.Module):
    def __init__(
            self,
            d_model,
            patch=8,
            d_state=8,
            d_conv=3,
            expand=2.0,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.patch_size = patch
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(
            self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs
        )
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.GELU()

        self.x_proj = (
            nn.Linear(
                self.d_inner,
                (self.dt_rank + self.d_state * 2),
                bias=False,
                **factory_kwargs,
            ),
        )
        self.x_proj_weight = nn.Parameter(
            torch.stack([t.weight for t in self.x_proj], dim=0)
        )
        del self.x_proj

        self.dt_projs = (
            self.dt_init(
                self.dt_rank,
                self.d_inner,
                dt_scale,
                dt_init,
                dt_min,
                dt_max,
                dt_init_floor,
                **factory_kwargs,
            ),
        )
        self.dt_projs_weight = nn.Parameter(
            torch.stack([t.weight for t in self.dt_projs], dim=0)
        )
        self.dt_projs_bias = nn.Parameter(
            torch.stack([t.bias for t in self.dt_projs], dim=0)
        )
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, device=device, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=1, device=device, merge=True)

        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        self.selective_scan = selective_scan_fn

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(
            self.d_inner, self.d_model, bias=bias, **factory_kwargs
        )

    @staticmethod
    def dt_init(
            dt_rank,
            d_inner,
            dt_scale=1.0,
            dt_init="random",
            dt_min=0.001,
            dt_max=0.1,
            dt_init_floor=1e-4,
            **factory_kwargs,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)

        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True


        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x, route):
        """Reorder pixels, reorder windows, scan once, then invert both orders."""
        batch, channels, height, width = x.shape
        ps = self.patch_size
        nh, nw = height // ps, width // ps
        length = height * width
        pixel_order, window_order, inverse_order = route
        patches = rearrange(x, "b c (h p) (w q) -> b (h w) c (p q)", p=ps, q=ps)
        patches = patches.gather(-1, pixel_order[:, :, None, :].expand_as(patches))
        patches = patches.gather(1, window_order[:, :, None, None].expand_as(patches))
        sequence = rearrange(patches, "b n c s -> b c (n s)")

        projected = torch.einsum("b d l, k c d -> b k c l", sequence, self.x_proj_weight)
        dt, B, C = projected.split((self.dt_rank, self.d_state, self.d_state), dim=2)
        dt = torch.einsum("b k r l, k d r -> b k d l", dt, self.dt_projs_weight)
        output = self.selective_scan(
            sequence.float(), dt.reshape(batch, -1, length).contiguous().float(),
            -torch.exp(self.A_logs.float()), B.float(), C.float(), self.Ds.float(),
            z=None, delta_bias=self.dt_projs_bias.float().reshape(-1),
            delta_softplus=True, return_last_state=False,
        )
        patches = rearrange(output, "b c (n s) -> b n c s", n=nh * nw, s=ps * ps)
        patches = patches.gather(1, inverse_order[:, :, None, None].expand_as(patches))
        restored = torch.empty_like(patches)
        restored.scatter_(-1, pixel_order[:, :, None, :].expand_as(patches), patches)
        return rearrange(restored, "b (h w) c (p q) -> b c (h p) (w q)",
                         h=nh, w=nw, p=ps, q=ps)

    def forward(self, x, route):
        x, z = self.in_proj(rearrange(x, "b c h w -> b h w c")).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        x = rearrange(self.forward_core(x, route), "b c h w -> b h w c")
        x = self.out_proj(self.out_norm(x) * F.gelu(z))
        return rearrange(x, "b h w c -> b c h w")


class DirectionalBlock(nn.Module):
    def __init__(self, dim, ffn_scale, num_heads, bias, patch_size,
                 img_ch=3):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.directional_scan = DirectionalScan(d_model=dim, patch=patch_size)
        self.norm2 = LayerNorm(dim)
        self.frequency_ffn = UncertaintyGatedFFN(dim, ffn_scale, num_heads, bias, img_ch)
        with torch.random.fork_rng(devices=[]):
            self.rgb_out = nn.Conv2d(dim, img_ch, 1)
            nn.init.zeros_(self.rgb_out.weight)
            nn.init.zeros_(self.rgb_out.bias)

    def forward(self, x, route, return_aux=False):
        x = x + self.directional_scan(self.norm1(x), route)
        if not return_aux:
            return x + self.frequency_ffn(self.norm2(x))
        feature, log_scale = self.frequency_ffn(self.norm2(x), return_aux=True)
        x = x + feature
        return x, {"rgb_residual": self.rgb_out(x), "log_scale": log_scale}


class DirectionalStage(nn.Module):
    def __init__(self, dim, depth, ffn_scale, num_heads, bias, patch_size,
                 img_ch=3):
        super().__init__()
        self.blocks = nn.ModuleList([
            DirectionalBlock(dim, ffn_scale, num_heads, bias, patch_size,
                             img_ch)
            for _ in range(depth)
        ])

    def forward(self, x, route, return_aux=False):
        records = []
        for block in self.blocks:
            if return_aux:
                x, record = block(x, route, return_aux=True)
                records.append(record)
            else:
                x = block(x, route)
        return (x, records) if return_aux else x



class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False),
            nn.Conv2d(n_feat, n_feat * 2, 3, stride=1, padding=1, bias=False),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(n_feat, n_feat // 2, 3, stride=1, padding=1, bias=False),
        )

    def forward(self, x):
        return self.body(x)

"""Sum Sobel gradient products within each window."""
def window_structure_tensor(img, sobel_x, sobel_y, patch_size, padding_mode="zeros"):
    if padding_mode not in ("zeros", "reflect"):
        raise ValueError(
            f"padding_mode must be 'zeros'/'reflect', got {padding_mode!r}"
        )
    gray = img.mean(dim=1, keepdim=True)
    if padding_mode == "reflect":
        gray = F.pad(gray, (1, 1, 1, 1), mode="reflect")
        grad_x = F.conv2d(gray, sobel_x)
        grad_y = F.conv2d(gray, sobel_y)
    else:
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)

    def patch_sum(t):
        return rearrange(
            t,
            "b 1 (nh ph) (nw pw) -> b (nh nw) (ph pw)",
            ph=patch_size,
            pw=patch_size,
        ).sum(-1)

    return (
        patch_sum(grad_x.square()),
        patch_sum(grad_y.square()),
        patch_sum(grad_x * grad_y),
    )


def make_pixel_paths(patch_size):
    size = patch_size
    half = size // 2
    paths = {}
    for mode in (0, 1, 3, 4, 5, 6, 7, 8):
        lines = {}
        for y in range(size):
            for x in range(size):
                if mode == 0:
                    line, along = x, y
                elif mode == 1:
                    line, along = y, x
                elif mode == 3:
                    line, along = x + y, y
                elif mode == 4:
                    line, along = y - x, y
                elif mode == 5:
                    line, along = x - int(y >= half), y
                elif mode == 6:
                    line, along = y - int(x >= half), x
                elif mode == 7:
                    line, along = x + int(y >= half), y
                else:
                    line, along = y + int(x >= half), x
                lines.setdefault(line, []).append((along, y * size + x))
        paths[mode] = [
            index for line in sorted(lines)
            for _, index in sorted(lines[line])
        ]
    # Map gradient bins to pixel paths aligned with local textures.
    mode_order = (0, 7, 3, 8, 1, 6, 4, 5)
    return torch.tensor(
        [paths[mode] for mode in mode_order],
        dtype=torch.long,
    )


class DirMamba(nn.Module):
    """One VIVNet call; reuse the three scale-specific routes in all blocks."""
    def __init__(self, img_ch=3, dim=48, block_nums=(6, 6, 12), patch_size=8,
                 ffn_scale=3, num_heads=(2, 4, 8), bias=False, preprocessor=None,
                 sobel_padding="zeros", scan_backend="auto",
                 scan_content_weight=1.0, scan_alignment_weight=1.0,
                 scan_continuity_weight=0.5, scan_endpoint_weight=0.25,
                 uncertainty=None):
        super().__init__()
        if len(block_nums) != 3 or len(num_heads) != 3:
            raise ValueError("block_nums and num_heads must each contain three values")
        if patch_size < 1 or any(depth < 1 for depth in block_nums):
            raise ValueError("patch_size and all block depths must be positive")
        if sobel_padding not in ("zeros", "reflect"):
            raise ValueError("sobel_padding must be zeros/reflect")
        self.patch_size = patch_size
        self.pad_multiple = 4 * math.lcm(patch_size, 8)
        self.sobel_padding = sobel_padding
        self.uncertainty_config = dict(aux_weight=0.05, loss_weight=0.01)
        self.uncertainty_config.update(uncertainty or {})
        for key in ("aux_weight", "loss_weight"):
            value = self.uncertainty_config[key]
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"uncertainty.{key} must be finite and nonnegative")
        self.preprocessor = self.load_preprocessor(preprocessor)
        self.window_router = GlobalWindowRouter(
            patch_size, scan_backend, scan_content_weight, scan_alignment_weight,
            scan_continuity_weight, scan_endpoint_weight,
        )
        self.register_buffer("pixel_paths", make_pixel_paths(patch_size))
        self.register_buffer("sobel_x", torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3), persistent=False)

        def stage(level):
            return DirectionalStage(dim * 2 ** level, block_nums[level], ffn_scale,
                                    num_heads[level], bias, patch_size, img_ch)

        self.expand = nn.Conv2d(img_ch, dim, 3, padding=1, bias=bias)
        self.enc1 = stage(0)
        self.down1 = Downsample(dim)
        self.enc2 = stage(1)
        self.down2 = Downsample(dim * 2)
        self.enc3 = stage(2)
        self.dec3 = stage(2)
        self.up2 = Upsample(dim * 4)
        self.dec2 = stage(1)
        self.up1 = Upsample(dim * 2)
        self.dec1 = stage(0)
        self.tail = nn.Conv2d(dim, img_ch, 3, padding=1, bias=bias)

    @staticmethod
    def load_preprocessor(config):
        if not config or not config.get("checkpoint"):
            raise ValueError("Set network_g.preprocessor.checkpoint in the CDD configuration")
        path = Path(config["checkpoint"]).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        if not path.is_file():
            raise FileNotFoundError(f"network_g.preprocessor.checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        key = config.get("checkpoint_key", "params")
        if key and key not in checkpoint:
            raise KeyError(f"Missing checkpoint_key {key!r} in the restoration prior at {path}")
        state = checkpoint[key] if key else checkpoint
        for prefix in ("module.", "net."):
            if state and all(name.startswith(prefix) for name in state):
                state = {name[len(prefix):]: value for name, value in state.items()}
        model = RestorationPrior(**config.get("kwargs", {}))
        model.load_state_dict(state, strict=True)
        return model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.preprocessor.eval()
        return self

    @torch.no_grad()
    def build_routes(self, prior):
        routes = []
        # Preserve nearest resizing of the complete padded direction prior.
        for level in range(3):
            if level:
                prior = F.interpolate(prior, scale_factor=0.5, mode="nearest")
            tensor = window_structure_tensor(prior, self.sobel_x, self.sobel_y,
                                             self.patch_size, self.sobel_padding)
            jxx, jyy, jxy = tensor
            theta = (0.5 * torch.atan2(2 * jxy, jxx - jyy)) % torch.pi
            bins = torch.floor((theta + torch.pi / 16) / (torch.pi / 8)).long() % 8
            pixel_order = self.pixel_paths[bins]
            nh, nw = (value // self.patch_size for value in prior.shape[-2:])
            order, inverse = self.window_router(tensor, pixel_order, nh, nw)
            routes.append((pixel_order, order, inverse))
        return routes

    def restore(self, image, routes, return_aux=False, valid_hw=None):
        stages = []
        valid_hw = image.shape[-2:] if valid_hw is None else valid_hw

        def run_stage(group, feature, level, name):
            result = group(feature, routes[level], return_aux=return_aux)
            if not return_aux:
                return result
            feature, records = result
            input_image = F.interpolate(image, size=feature.shape[-2:],
                                        mode="bilinear", align_corners=False)
            vh, vw = (math.ceil(value / 2 ** level) for value in valid_hw)
            stages.append({
                "name": name, "level": level, "valid_hw": (vh, vw),
                "predictions": [input_image + record["rgb_residual"] for record in records],
                "log_scales": [record["log_scale"] for record in records],
            })
            return feature

        enc1 = run_stage(self.enc1, self.expand(image), 0, "enc1")
        enc2 = run_stage(self.enc2, self.down1(enc1), 1, "enc2")
        x = run_stage(self.enc3, self.down2(enc2), 2, "enc3")
        x = self.up2(run_stage(self.dec3, x, 2, "dec3"))
        x = self.up1(run_stage(self.dec2, enc2 + x, 1, "dec2"))
        x = run_stage(self.dec1, enc1 + x, 0, "dec1")
        restored = image + self.tail(x)
        if not return_aux:
            return restored
        return restored, {
            "stages": stages, "padded_hw": tuple(image.shape[-2:]),
            "loss_weights": {"rgb": self.uncertainty_config["aux_weight"],
                             "uncertainty": self.uncertainty_config["loss_weight"]},
        }

    def forward(self, image, return_aux=False):
        height, width = image.shape[-2:]
        pad_h, pad_w = (-height) % self.pad_multiple, (-width) % self.pad_multiple
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
        with torch.no_grad(), torch.autocast(device_type=image.device.type, enabled=False):
            # Run the frozen prior once to build routes at three scales.
            routes = self.build_routes(self.preprocessor(image.float()))
        result = self.restore(image, routes, return_aux, valid_hw=(height, width))
        if not return_aux:
            return result[..., :height, :width]
        restored, info = result
        return restored[..., :height, :width], info

