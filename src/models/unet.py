import torch
from torch import nn


class ConvBlock(nn.Module):
    """Convolutional block with two conv layers, batch norm, and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None, kernel_size: int = 3):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=kernel_size, padding="same")
        self.batch_norm1 = nn.BatchNorm2d(mid_channels)

        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=kernel_size, padding="same")
        self.batch_norm2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.batch_norm2(x)
        x = self.relu(x)

        return x


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        mid_channels: list[int],
        kernel_size: int,
        max_pool_kernel_size: int,
        up_kernel_size: int,
        up_stride: int,
        dropout_p: float,
    ):
        super().__init__()

        # ==================================================
        # Encoder
        # ==================================================
        self.encoders = nn.ModuleList(
            [
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=mid_channels[0],
                    kernel_size=kernel_size,
                )
            ]
        )
        self.encoders.extend(
            [
                ConvBlock(
                    in_channels=mid_channels[i],
                    out_channels=mid_channels[i + 1],
                    kernel_size=kernel_size,
                )
                for i in range(len(mid_channels) - 2)
            ]
        )
        self.max_pool = nn.MaxPool2d(kernel_size=max_pool_kernel_size)

        # ==================================================
        # Bottleneck
        # ==================================================
        self.bottleneck_layer = ConvBlock(
            in_channels=mid_channels[-2],
            out_channels=mid_channels[-1],
            kernel_size=kernel_size,
        )
        self.dropout = nn.Dropout2d(p=dropout_p)

        # ==================================================
        # Decoder
        # ==================================================
        self.decoders = nn.ModuleList(
            [
                ConvBlock(
                    in_channels=mid_channels[i],
                    out_channels=mid_channels[i - 1],
                    kernel_size=kernel_size,
                )
                for i in reversed(range(1, len(mid_channels)))
            ]
        )

        self.upconvs = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    in_channels=mid_channels[i],
                    out_channels=mid_channels[i - 1],
                    kernel_size=up_kernel_size,
                    stride=up_stride,
                )
                for i in reversed(range(1, len(mid_channels)))
            ]
        )

        # Output Layer
        self.final_conv = nn.Conv2d(mid_channels[0], n_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.max_pool(x)

        x = self.bottleneck_layer(x)
        x = self.dropout(x)

        skips = reversed(skips)
        for upconv, skip, decoder in zip(self.upconvs, skips, self.decoders):
            x = upconv(x)
            x = torch.cat((x, skip), dim=1)  # Along 'channel' dimension.
            x = decoder(x)

        x = self.dropout(x)

        return self.final_conv(x)
