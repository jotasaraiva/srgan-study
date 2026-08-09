"""Generator and discriminator architectures.

`RRDBNet` below is intentionally the *full-size* official Real-ESRGAN/ESRGAN
architecture (num_feat=64, num_block=23, num_grow_ch=32) -- not a compact
custom variant. Loading the official pretrained checkpoint
(`RealESRGAN_x4plus.pth`, see `src/pretrained.py`) via `load_state_dict`
requires every layer's shape *and* name to match the checkpoint exactly, so
the class names/attributes below (`conv_first`, `body`, `conv_body`,
`conv_up1`, `conv_up2`, `conv_hr`, `conv_last`) mirror BasicSR's
`basicsr/archs/rrdbnet_arch.py` layer-for-layer rather than an
independently-styled reimplementation. This is a hand-port rather than a
`pip install basicsr` dependency: basicsr/realesrgan haven't been updated
since 2022 and import `torchvision.transforms.functional_tensor`, a module
removed in torchvision>=0.17 (this project pins torchvision>=0.28), so
installing them would crash on import. The architecture itself is public
and small enough to vendor directly; only the *weights* come from upstream.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class ResidualDenseBlock(nn.Module):
    """One dense block: 5 convs with growing-channel concatenation, output
    scaled by 0.2 and added back to the input (residual)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class NewRRDB(nn.Module):
    """Residual-in-Residual Dense Block: three ResidualDenseBlocks in
    sequence, output scaled by 0.2 and added back to the block input."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RealESRGAN(nn.Module):
    """ESRGAN/Real-ESRGAN generator: a stack of RRDB blocks at the input
    resolution, followed by nearest-neighbor + conv upsampling stages.

    Defaults (num_feat=64, num_block=23, num_grow_ch=32, scale=4) match
    `RealESRGAN_x4plus.pth` exactly -- required for `load_state_dict` to
    succeed. The RRDB trunk runs at the *input* resolution (128x128 for our
    real LR images), so most of the compute happens before the two 2x
    upsampling stages that reach 512x512 -- this keeps inference tractable
    despite the ~16.7M-parameter trunk.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
        scale: int = 4,
    ):
        super().__init__()
        assert scale == 4, "RealESRGAN_x4plus weights are 4x-only"
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[NewRRDB(num_feat, num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class OldRRDB(nn.Module):
    """Same three-ResidualDenseBlock RRDB as `RRDB` above, but with the
    original pre-BasicSR-refactor ESRGAN attribute names (`RDB1/2/3` instead
    of `rdb1/2/3`) -- see `RRDBNetLegacy`."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.RDB1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.RDB2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.RDB3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class BSRGAN(nn.Module):
    """Identical architecture to `RRDBNet` (same math, same shapes -- this is
    the same network, just as originally named before BasicSR's refactor
    renamed `RRDB_trunk`->`body`, `trunk_conv`->`conv_body`, `upconv1/2`->
    `conv_up1/2`, `HRconv`->`conv_hr`). Public checkpoints saved before that
    refactor -- e.g. BSRGAN's (Zhang et al., ICCV 2021) -- use these original
    names, so this class lets `load_state_dict(strict=True)` load them
    directly with no key remapping, at the cost of duplicating the ~15-line
    class body above under the old names. `src/pretrained.py` picks whichever
    class matches a given checkpoint's naming convention.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
        scale: int = 4,
    ):
        super().__init__()
        assert scale == 4, "BSRGAN weights are 4x-only"
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.RRDB_trunk = nn.Sequential(
            *[OldRRDB(num_feat, num_grow_ch) for _ in range(num_block)]
        )
        self.trunk_conv = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.upconv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.upconv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.HRconv = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.trunk_conv(self.RRDB_trunk(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.upconv1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.upconv2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.HRconv(feat)))


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator with spectral norm on every conv, used only by
    the optional fine-tune stage in `src/train.py`. Judges local patch
    realism rather than one global verdict -- a good match for spatially
    repetitive rainforest/river texture. Spectral norm caps each layer's
    Lipschitz constant at zero extra backward-pass cost, the cheapest lever
    against D-overpowers-G, which is the most likely instability failure
    mode when adapting on only 100 real images.
    """

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()

        def sn_conv(c_in, c_out, stride):
            return spectral_norm(nn.Conv2d(c_in, c_out, 3, stride, 1))

        self.net = nn.Sequential(
            sn_conv(in_ch, base, 1), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base, base, 2), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base, base * 2, 1), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base * 2, base * 2, 2), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base * 2, base * 4, 1), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base * 4, base * 4, 2), nn.LeakyReLU(0.2, inplace=True),
            sn_conv(base * 4, base * 4, 1), nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, 1, 3, 1, 1)),
        )

    def forward(self, x):
        return self.net(x)
