"""U-Net colorization model for Task 2.1 (Member 2).

Interface (agreed in the team plan):  forward(L [B,1,H,W] in [-1,1]) -> ab [B,2,H,W] in [-1,1].
The model never outputs RGB; lab_to_rgb(L, ab) does that afterwards for metrics and figures.

Shapes for a 128x128 input:

    L 1x128x128 --gray RGB + normalize--> 3x128x128
      encoder (scratch ResNet from Task 1, head dropped):
        stem       -> 64x64x64
        layers[0]  -> 64x64x64     skip s1
        layers[1]  -> 128x32x32    skip s2
        layers[2]  -> 256x16x16    skip s3
        layers[3]  -> 512x8x8      bottleneck
      decoder (4 up blocks, each doubles the size):
        up1: 512x8x8   + s3 -> 256x16x16
        up2: 256x16x16 + s2 -> 128x32x32
        up3: 128x32x32 + s1 -> 64x64x64
        up4: 64x64x64  + L  -> 32x128x128
        head: 1x1 conv + tanh -> ab 2x128x128

The three parts are separate classes so each can be swapped on its own (requirements, Spec 5.2):
    ScratchResNetEncoder  L -> list of feature maps   (could be replaced by a ResNet-50 encoder)
    UNetDecoder           feature maps + L -> ab      (only needs the encoder's channel counts)
    ColorizationUNet      joins any encoder with any decoder
The loss is not in this file: see src/training/colorization_losses.py.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.data.color import l_to_gray_rgb
from src.models.scratch_resnet import EXPERIMENT_9_STEM_STRIDE, ScratchResNet
from src.training.train_scratch_resnet import DEFAULT_MEAN, DEFAULT_STD, load_checkpoint

# Channels of s1, s2, s3 and the bottleneck (the handoff table, section 3).
SCRATCH_RESNET_CHANNELS = (64, 128, 256, 512)


# ----------------------------------------------------------------------------- encoder
class ScratchResNetEncoder(nn.Module):
    """The Task 1 scratch ResNet without its classification head: L -> [s1, s2, s3, bottleneck]."""

    channels = SCRATCH_RESNET_CHANNELS

    def __init__(self, classifier: nn.Module):
        super().__init__()
        # Safety check against the Milestone 1 bug (22.6% instead of 56.04%): the checkpoint was
        # trained with stem stride 2. A stride has no weights, so a wrong stride would load
        # without any error and silently give feature maps twice as large.
        stride = classifier.stem[0].stride
        if stride != (EXPERIMENT_9_STEM_STRIDE, EXPERIMENT_9_STEM_STRIDE):
            raise ValueError(f"The encoder's stem stride must be {EXPERIMENT_9_STEM_STRIDE}, got {stride}")

        # Keep only the feature extractor. pool, dropout and fc (the 200-class head) are dropped:
        # colorization needs the spatial feature maps, not a class score.
        self.stem = classifier.stem
        self.layers = classifier.layers  # nn.ModuleList of 4 stages, so layers[i] can be indexed

        # The encoder was trained on RGB normalized with the TRAIN split's mean/std. Stored as
        # buffers so .to(device) moves them with the model. persistent=False: they are not saved
        # in checkpoints, they always come from train_scratch_resnet.py (one source of truth).
        self.register_buffer("mean", torch.tensor(DEFAULT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(DEFAULT_STD).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, L: torch.Tensor) -> torch.Tensor:
        """L [B,1,H,W] in [-1,1] -> the normalized 3-channel image the encoder was trained on."""
        # Lab -> RGB loses precision in float16, so this step always runs in float32, even when
        # training uses mixed precision (autocast).
        with torch.autocast(device_type=L.device.type, enabled=False):
            gray_rgb = l_to_gray_rgb(L.float())  # [B,3,H,W] in [0,1], with R = G = B
        return (gray_rgb - self.mean) / self.std

    def forward(self, L: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(self.preprocess(L))  # 64 x H/2 x W/2
        features = []
        for stage in self.layers:  # each stage's output is kept as a skip connection
            x = stage(x)
            features.append(x)
        return features  # [s1 (64, H/2), s2 (128, H/4), s3 (256, H/8), bottleneck (512, H/16)]


# ----------------------------------------------------------------------------- decoder
class UpBlock(nn.Module):
    """Double the size, join the skip connection, then two 3x3 convolutions."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        # Learned upsampling: 2x2 kernel with stride 2 doubles H and W and changes the channels.
        # The kernel windows don't overlap, so it does not create checkerboard patterns.
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        # After concatenation the block sees out_channels + skip_channels channels.
        # bias=False because the BatchNorm right after it has its own bias.
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)                    # e.g. 512x8x8 -> 256x16x16
        x = torch.cat([x, skip], dim=1)   # add the encoder's detail at this size (channel axis)
        return self.conv(x)


class UNetDecoder(nn.Module):
    """[s1, s2, s3, bottleneck] + L -> ab in [-1, 1]. Only needs the encoder's channel counts."""

    def __init__(self, encoder_channels=SCRATCH_RESNET_CHANNELS, last_channels: int = 32):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels  # 64, 128, 256, 512 for the scratch ResNet
        self.up1 = UpBlock(c4, c3, c3)                 # 8   -> 16,  joins s3
        self.up2 = UpBlock(c3, c2, c2)                 # 16  -> 32,  joins s2
        self.up3 = UpBlock(c2, c1, c1)                 # 32  -> 64,  joins s1
        # The stem already halved the size, so no encoder map exists at 128x128.
        # L itself (1 channel) is the full-resolution skip: it carries the sharp edges.
        self.up4 = UpBlock(c1, 1, last_channels)       # 64  -> 128, joins L
        # 1x1 convolution: 32 features per pixel -> the 2 color channels a and b.
        self.head = nn.Conv2d(last_channels, 2, kernel_size=1)

    def forward(self, features: list[torch.Tensor], L: torch.Tensor) -> torch.Tensor:
        s1, s2, s3, bottleneck = features
        x = self.up1(bottleneck, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        x = self.up4(x, L.to(x.dtype))
        # tanh squashes any value into (-1, 1): exactly the scaled ab range from src/data/color.py.
        return torch.tanh(self.head(x))


# ----------------------------------------------------------------------------- full model
def _temporary_freeze_encoder(encoder: nn.Module) -> None:
    """TEMPORARY freeze helper, colorization only.

    TODO(Member 5): replace with shared freeze() from load_encoder module.

    1. requires_grad = False: the optimizer never changes the encoder's weights.
    2. eval(): BatchNorm uses its saved running mean/var instead of updating them from each batch.
       (BatchNorm statistics are not weights, so step 1 alone would not stop them from changing.)
    ColorizationUNet.train() below keeps the encoder in eval() mode afterwards.
    """
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval()


class ColorizationUNet(nn.Module):
    """forward(L [B,1,H,W] in [-1,1]) -> ab [B,2,H,W] in [-1,1]. H and W must be multiples of 16."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            _temporary_freeze_encoder(self.encoder)

    def train(self, mode: bool = True) -> "ColorizationUNet":
        # model.train() normally switches EVERY submodule to training mode, which would make the
        # frozen encoder's BatchNorm update its statistics again. Put the encoder back in eval().
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        if L.dim() != 4 or L.shape[1] != 1:
            raise ValueError(f"Expected L of shape [B,1,H,W], got {tuple(L.shape)}")
        if L.shape[2] % 16 or L.shape[3] % 16:
            # 4 halvings in the encoder, 4 doublings in the decoder: other sizes don't line up.
            raise ValueError(f"H and W must be multiples of 16, got {tuple(L.shape[2:])}")
        features = self.encoder(L)
        return self.decoder(features, L)


def build_colorization_model(encoder: str = "scratch_resnet", checkpoint: Path | str | None = None,
                             freeze_encoder: bool = False, decoder_last_channels: int = 32,
                             device: torch.device | str = "cpu") -> ColorizationUNet:
    """Build the model from config values.

    checkpoint: the Task 1 encoder (outputs/baseline/best.pth). None = random weights, which is
    only for unit tests and --smoke checks, never for real results.
    """
    device = torch.device(device)
    if encoder != "scratch_resnet":
        # The ResNet-50 comparison (a later experiment) will be added here as another branch.
        raise ValueError(f"Unknown encoder {encoder!r}; available: 'scratch_resnet'")
    if checkpoint is not None:
        # load_checkpoint builds the model with stem stride 2 and loads it with strict=True.
        classifier, _ = load_checkpoint(Path(checkpoint), device)
    else:
        classifier = ScratchResNet(stem_stride=EXPERIMENT_9_STEM_STRIDE)
    model = ColorizationUNet(
        ScratchResNetEncoder(classifier),
        UNetDecoder(ScratchResNetEncoder.channels, last_channels=decoder_last_channels),
        freeze_encoder=freeze_encoder,
    )
    return model.to(device)
