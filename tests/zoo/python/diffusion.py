"""DDPM's U-Net (Ho et al., 2020) for the zoo (zoo.py), as its paper's code builds it (and
pytorch_diffusion's port of it: the modules' names), at a smaller size: a sinusoidal embedding of the
timestep through two Linear layers ("temb.dense.0", ".1", SiLU between); levels of ResNet blocks
(GroupNorm, SiLU, a 3 x 3 convolution, the time embedding's projection added, GroupNorm, SiLU, a
3 x 3 convolution, the input added, through a 1 x 1 convolution where the channels change), an
attention block at the resolutions named (GroupNorm, 1 x 1 convolutions q, k, v and proj_out, one
head over the positions), a 3 x 3 convolution of stride 2 down (padded after, as TensorFlow's
"SAME"), and back up nearest-neighbour doubling and a 3 x 3 convolution, the skips joined after;
the middle's block, attention, block; GroupNorm, SiLU and a 3 x 3 convolution to the noise. Called
on noisy images (channels first) and their timesteps [batch, 1]; the noise channels last, as the
port gives it. Its state_dict names each attention's q, k, v and proj_out as q_proj, k_proj,
v_proj and o_proj, 1 x 1 kernels made matrices, as the port's MultiHeadAttention reads them.
Dropout at 0."""

import math

import torch
import torch.nn.functional as F


def timestep_embedding(timesteps, dim):
    """DDPM's sinusoidal embedding of timesteps [batch]: sines then cosines of half `dim` frequencies."""
    half = dim // 2
    frequencies = torch.exp(torch.arange(half, dtype=timesteps.dtype, device=timesteps.device) * -(math.log(10000) / (half - 1)))
    angles = timesteps[:, None] * frequencies[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def normalization(channels, groups):
    return torch.nn.GroupNorm(groups, channels, eps=1e-6)


class ResnetBlock(torch.nn.Module):
    def __init__(self, channels, out, temb, groups):
        super().__init__()
        self.norm1 = normalization(channels, groups)
        self.conv1 = torch.nn.Conv2d(channels, out, 3, padding=1)
        self.temb_proj = torch.nn.Linear(temb, out)
        self.norm2 = normalization(out, groups)
        self.conv2 = torch.nn.Conv2d(out, out, 3, padding=1)
        self.nin_shortcut = torch.nn.Conv2d(channels, out, 1) if channels != out else None

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x))) + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h


class AttnBlock(torch.nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.norm = normalization(channels, groups)
        self.q, self.k, self.v, self.proj_out = (torch.nn.Conv2d(channels, channels, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        batch, channels, height, width = h.shape
        q = self.q(h).reshape(batch, channels, height * width).permute(0, 2, 1)
        k = self.k(h).reshape(batch, channels, height * width)
        weights = torch.softmax(torch.bmm(q, k) * channels ** -0.5, dim=2)
        v = self.v(h).reshape(batch, channels, height * width)
        h = torch.bmm(v, weights.permute(0, 2, 1)).reshape(batch, channels, height, width)
        return x + self.proj_out(h)


class Level(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = torch.nn.ModuleList()
        self.attn = torch.nn.ModuleList()


class Sampling(torch.nn.Module):
    """A down- (stride 2, padded after) or upsampling (nearest, doubled) 3 x 3 convolution ("conv")."""

    def __init__(self, channels, down):
        super().__init__()
        self.down = down
        self.conv = torch.nn.Conv2d(channels, channels, 3, stride=2 if down else 1, padding=0 if down else 1)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1))) if self.down else self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class DdpmUNet(torch.nn.Module):
    def __init__(self, options):
        super().__init__()
        ch, mults, blocks, groups = options["ch"], options["mults"], options["blocks"], options["groups"]
        attention, resolution = set(options["attention"]), options["resolution"]
        self.ch, self.blocks, self.levels = ch, blocks, len(mults)
        temb = 4 * ch
        self.temb = torch.nn.Module()
        self.temb.dense = torch.nn.ModuleList([torch.nn.Linear(ch, temb), torch.nn.Linear(temb, temb)])
        self.conv_in = torch.nn.Conv2d(3, ch, 3, padding=1)
        in_mults = (1,) + tuple(mults)
        self.down = torch.nn.ModuleList()
        size = resolution
        for level, mult in enumerate(mults):
            down = Level()
            block_in, block_out = ch * in_mults[level], ch * mult
            for _ in range(blocks):
                down.block.append(ResnetBlock(block_in, block_out, temb, groups))
                block_in = block_out
                if size in attention:
                    down.attn.append(AttnBlock(block_in, groups))
            if level != len(mults) - 1:
                down.downsample = Sampling(block_in, True)
                size //= 2
            self.down.append(down)
        self.mid = torch.nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in, temb, groups)
        self.mid.attn_1 = AttnBlock(block_in, groups)
        self.mid.block_2 = ResnetBlock(block_in, block_in, temb, groups)
        self.up = torch.nn.ModuleList()
        for level in reversed(range(len(mults))):
            up = Level()
            block_out, skip_in = ch * mults[level], ch * mults[level]
            for block in range(blocks + 1):
                if block == blocks:
                    skip_in = ch * in_mults[level]
                up.block.append(ResnetBlock(block_in + skip_in, block_out, temb, groups))
                block_in = block_out
                if size in attention:
                    up.attn.append(AttnBlock(block_in, groups))
            if level != 0:
                up.upsample = Sampling(block_in, False)
                size *= 2
            self.up.insert(0, up)
        self.norm_out = normalization(block_in, groups)
        self.conv_out = torch.nn.Conv2d(block_in, 3, 3, padding=1)

    def forward(self, x, timesteps):
        temb = timestep_embedding(timesteps[:, 0], self.ch)
        temb = self.temb.dense[1](F.silu(self.temb.dense[0](temb)))
        skips = [self.conv_in(x)]
        for level in range(self.levels):
            for block in range(self.blocks):
                h = self.down[level].block[block](skips[-1], temb)
                if len(self.down[level].attn) > 0:
                    h = self.down[level].attn[block](h)
                skips.append(h)
            if level != self.levels - 1:
                skips.append(self.down[level].downsample(skips[-1]))
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(skips[-1], temb)), temb)
        for level in reversed(range(self.levels)):
            for block in range(self.blocks + 1):
                h = self.up[level].block[block](torch.cat([h, skips.pop()], dim=1), temb)
                if len(self.up[level].attn) > 0:
                    h = self.up[level].attn[block](h)
            if level != 0:
                h = self.up[level].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h))).permute(0, 2, 3, 1)

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        for key in [key for key in state if key.endswith((".q.weight", ".k.weight", ".v.weight", ".proj_out.weight", ".q.bias", ".k.bias", ".v.bias", ".proj_out.bias"))]:
            module, name, kind = key.rsplit(".", 2)
            value = state.pop(key)
            state[f"{module}.{'o' if name == 'proj_out' else name}_proj.{kind}"] = value[:, :, 0, 0] if kind == "weight" else value
        return state


def ddpm_unet(options):
    return DdpmUNet(options)
