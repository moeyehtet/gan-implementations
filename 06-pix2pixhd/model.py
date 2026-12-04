import torch
import torch.nn as nn

class ConvBlockG(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class ConvBlockD(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, apply_instancenorm=True):
        super().__init__()

        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
        if apply_instancenorm:
            layers.append(nn.InstanceNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class ConvTransposeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
        super().__init__()

        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, reflection_padding, kernel_size, stride=1, padding=0):
        super().__init__()

        self.main = nn.Sequential(
            nn.ReflectionPad2d(reflection_padding),
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(reflection_padding),
            nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding),
            nn.InstanceNorm2d(out_channels)
        )

        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.main(x) + self.shortcut(x)

class G1F(nn.Module):
    def __init__(self, in_channels=3, out_channels=512):
        super().__init__()

        self.model = nn.Sequential(
            nn.ReflectionPad2d(3),
            ConvBlockG(in_channels, 64, kernel_size=7, stride=1, padding=0),
            ConvBlockG(64, 128, kernel_size=3, stride=2, padding=1),
            ConvBlockG(128, 256, kernel_size=3, stride=2, padding=1),
            ConvBlockG(256, out_channels, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.model(x)

class G1R(nn.Module):
    def __init__(self, in_channels=512, out_channels=512):
        super().__init__()

        self.model = nn.Sequential(
            ResidualBlock(in_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
        )

    def forward(self, x):
        return self.model(x)

class G1B(nn.Module):
    def __init__(self, in_channels=512, out_channels=64):
        super().__init__()

        self.model = nn.Sequential(
            ConvTransposeBlock(in_channels, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            ConvTransposeBlock(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            ConvTransposeBlock(128, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        return self.model(x)

class G1(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            G1F(),
            G1R(),
            G1B()
        )

    def forward(self, x):
        return self.model(x)

class G2F(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()

        self.model = nn.Sequential(
            nn.ReflectionPad2d(3),
            ConvBlockG(in_channels, 32, kernel_size=7, stride=1, padding=0),
            ConvBlockG(32, 64, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.model(x)

class G2R(nn.Module):
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()

        self.model = nn.Sequential(
            ResidualBlock(in_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
            ResidualBlock(out_channels, out_channels, reflection_padding=1, kernel_size=3, stride=1, padding=0),
        )

    def forward(self, x):
        return self.model(x)

class G2B(nn.Module):
    def __init__(self, in_channels=64, out_channels=3):
        super().__init__()

        self.model = nn.Sequential(
            ConvTransposeBlock(in_channels, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReflectionPad2d(3),
            nn.Conv2d(32, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class G2(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()

        self.local_features = G2F(in_channels, out_channels=64)
        self.residual_blocks = G2R(in_channels=64, out_channels=64)
        self.upsample = G2B(in_channels=64, out_channels=3)

    def forward(self, x, global_features):
        local_features = self.local_features(x)

        if local_features.shape != global_features.shape:
            raise ValueError(
                f"Feature shapes must match for addition: "
                f"Local: {local_features.shape} vs Global: {global_features.shape}"
            )

        fused_features = local_features + global_features
        residual_output = self.residual_blocks(fused_features)
        return self.upsample(residual_output)

class Discriminator(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()

        self.model = nn.Sequential(
           ConvBlockD(in_channels, 64, kernel_size=4, stride=2, padding=1, apply_instancenorm=False),
           ConvBlockD(64, 128, kernel_size=4, stride=2, padding=1, apply_instancenorm=True),
           ConvBlockD(128, 256, kernel_size=4, stride=2, padding=1, apply_instancenorm=True),
           ConvBlockD(256, 512, kernel_size=4, stride=1, padding=1, apply_instancenorm=True),
           nn.Conv2d(512, out_channels, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x, y):
        input = torch.cat([x, y], dim=1)
        
        features = []
        for layer in self.model[:-1]:
            input = layer(input)
            features.append(input)

        pred = self.model[-1](input)

        return pred, features
