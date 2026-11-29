import torch
import torch.nn as nn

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
            nn.InstanceNorm2d(out_channels),
        )

        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.main(x) + self.shortcut(x)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, reflection_padding=None):
        super().__init__()

        layers = []
        if reflection_padding:
            layers.append(nn.ReflectionPad2d(reflection_padding))
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
        layers.append(nn.InstanceNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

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

class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()

        # convolution
        self.conv1 = ConvBlock(in_channels, 64, kernel_size=7, stride=1, padding=0, reflection_padding=3)
        self.conv2 = ConvBlock(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv3 = ConvBlock(128, 256, kernel_size=3, stride=2, padding=1)

        # residual blocks
        self.res1 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res2 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res3 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res4 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res5 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res6 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res7 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res8 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        self.res9 = ResidualBlock(256, 256, reflection_padding=1, kernel_size=3, stride=1, padding=0)
        
        # transpose convolution
        self.convtranspose1 = ConvTransposeBlock(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convtranspose2 = ConvTransposeBlock(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)

        # final output
        self.final = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.conv1(x)
        d2 = self.conv2(d1)
        d3 = self.conv3(d2)
        r1 = self.res1(d3)
        r2 = self.res2(r1)
        r3 = self.res3(r2)
        r4 = self.res4(r3)
        r5 = self.res5(r4)
        r6 = self.res6(r5)
        r7 = self.res7(r6)
        r8 = self.res8(r7)
        r9 = self.res9(r8)
        u1 = self.convtranspose1(r9)
        u2 = self.convtranspose2(u1)

        return self.final(u2)

class Discriminator(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        def block(in_channels, out_channels, kernel_size, stride=1, padding=0, apply_instancenorm=True):
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)]
            if apply_instancenorm:
                layers.append(nn.InstanceNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, 64, kernel_size=4, stride=2, padding=1, apply_instancenorm=False),
            *block(64, 128, kernel_size=4, stride=2, padding=1),
            *block(128, 256, kernel_size=4, stride=2, padding=1),
            *block(256, 512, kernel_size=4, stride=1, padding=1),
            nn.Conv2d(512, out_channels, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, x):
        return self.model(x)
