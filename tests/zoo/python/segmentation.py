"""A U-Net for the zoo (zoo.py), which neither torchvision nor transformers has: as its paper
describes it (Ronneberger et al., 2015), with the convolutions padded (padding 1, so that the
image keeps its size) and batch normalization after each, as it is commonly trained today: a
double convolution at each of five widths, a 2 x 2 max pooling down between them, and back up a
transposed convolution of 2 x 2 and stride 2, its result joined with the skip of the same width
(skip first) and convolved twice; a 1 x 1 convolution to the classes' scores. Its scores are
channels last, [batch, height, width, classes], as the port gives them."""

import torch


class DoubleConv(torch.nn.Sequential):
    """Two 3 x 3 convolutions (padding 1, no bias), each with batch normalization and ReLU."""

    def __init__(self, channels, filters):
        super().__init__(
            torch.nn.Conv2d(channels, filters, 3, padding=1, bias=False), torch.nn.BatchNorm2d(filters), torch.nn.ReLU(),
            torch.nn.Conv2d(filters, filters, 3, padding=1, bias=False), torch.nn.BatchNorm2d(filters), torch.nn.ReLU())


class UNet(torch.nn.Module):
    def __init__(self, classes, widths):
        super().__init__()
        self.inc = DoubleConv(3, widths[0])
        self.downs = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.MaxPool2d(2), DoubleConv(a, b)) for a, b in zip(widths, widths[1:]))
        ups = list(zip(widths[-1:0:-1], widths[-2::-1]))
        self.ups = torch.nn.ModuleList(torch.nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in ups)
        self.convs = torch.nn.ModuleList(DoubleConv(2 * b, b) for _, b in ups)
        self.outc = torch.nn.Conv2d(widths[0], classes, 1)

    def forward(self, images):
        skips = [self.inc(images)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips.pop()
        for up, conv in zip(self.ups, self.convs):
            x = conv(torch.cat([skips.pop(), up(x)], dim=1))
        return self.outc(x).permute(0, 2, 3, 1)


def unet(options):
    return UNet(options["classes"], options.get("widths", [32, 64, 128, 256, 512]))
