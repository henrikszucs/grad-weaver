"""Models of sequences for the zoo (zoo.py), forecasting one value from a series [batch, steps,
features]: a recurrent layer of torch.nn (LSTM or GRU, batch_first) whose last step's output a
Linear makes one value; and a temporal convolutional network (Bai et al., 2018) as its paper
describes it, without weight normalization (which GradWeaver has no layer of) and dropout at 0:
levels of two dilated causal convolutions (padded on both sides, the last outputs cut off), each
with ReLU, and a residual sum (a 1 x 1 convolution where the channels change), then ReLU; the
last step's channels through a Linear.

PyTorch's LSTM has two biases, the input's and the state's, both trained: the port's LSTM has
them too (recurrentBias), and a GRU's two are GradWeaver's GRU's with resetAfter."""

import torch


class Recurrent(torch.nn.Module):
    """A recurrent layer ("rnn") over the series and a Linear ("head") of its last step's output."""

    def __init__(self, kind, features, units):
        super().__init__()
        self.rnn = getattr(torch.nn, kind)(features, units, batch_first=True)
        self.head = torch.nn.Linear(units, 1)

    def forward(self, series):
        outputs, _ = self.rnn(series)
        return self.head(outputs[:, -1])


def lstm(options):
    return Recurrent("LSTM", options["features"], options["units"])


def gru(options):
    return Recurrent("GRU", options["features"], options["units"])


class TemporalBlock(torch.nn.Module):
    """Two dilated causal convolutions with ReLU, and the residual sum, then ReLU."""

    def __init__(self, channels, filters, kernel, dilation):
        super().__init__()
        self.cut = (kernel - 1) * dilation
        self.conv1 = torch.nn.Conv1d(channels, filters, kernel, padding=self.cut, dilation=dilation)
        self.conv2 = torch.nn.Conv1d(filters, filters, kernel, padding=self.cut, dilation=dilation)
        self.downsample = torch.nn.Conv1d(channels, filters, 1) if channels != filters else None

    def forward(self, x):
        y = torch.relu(self.conv1(x)[..., :-self.cut])
        y = torch.relu(self.conv2(y)[..., :-self.cut])
        return torch.relu(y + (x if self.downsample is None else self.downsample(x)))


class Tcn(torch.nn.Module):
    """Levels of TemporalBlock ("blocks.<i>"), dilation 2^i, and a Linear ("head") of the last step."""

    def __init__(self, features, filters, levels, kernel):
        super().__init__()
        self.blocks = torch.nn.ModuleList(TemporalBlock(features if level == 0 else filters, filters, kernel, 2 ** level) for level in range(levels))
        self.head = torch.nn.Linear(filters, 1)

    def forward(self, series):
        x = series.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, :, -1])


def tcn(options):
    return Tcn(options["features"], options["filters"], options["levels"], options["kernel"])
