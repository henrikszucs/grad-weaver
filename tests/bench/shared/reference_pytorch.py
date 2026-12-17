"""The benchmarks of tests/bench/ in PyTorch (see reference.py): the models of workloads.mjs, with
GradWeaver's initializers (He-normal kernels and zero biases; Glorot for attention; embeddings
uniform in [-0.05, 0.05]), epsilons and optimizer settings, trained in float32 (no TF32 on an
NVIDIA GPU), with cuDNN choosing its convolution algorithms by trying them (cudnn.benchmark), as
training scripts of fixed shapes usually do. The samples stay in host memory; each pass gathers
its shuffled samples into pinned memory (allocated once, before the timing), from which each batch
goes to the GPU without waiting, as a DataLoader with pin_memory does, while the GPU computes.
Images are channels first, PyTorch's own layout. Classes are one-hot targets, as GradWeaver's.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def version():
    return torch.__version__


def missing():
    return "no CUDA GPU here"


def configure(threads):
    """Nothing to set up front: PyTorch changes its threads at any time."""


def devices(wanted, threads=None):
    """The devices to run on: CUDA if there is a GPU; the CPU with all its threads, and with one
    (GradWeaver's "js" backend runs on one), or with `threads` only."""
    found = []
    if "gpu" in wanted and torch.cuda.is_available() and threads is None:
        found.append({"device": "cuda", "threads": None, "describe": {"device": "cuda", "name": torch.cuda.get_device_name(0)}})
    if "cpu" in wanted:
        for threads in [threads] if threads else [torch.get_num_threads(), 1]:
            found.append({"device": "cpu", "threads": threads, "describe": {"device": "cpu", "threads": threads}})
    return found


def he_normal(module):
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)


class Network(nn.Module):
    """Dense layers, after 3 x 3 convolutions ("same", relu) each with 2 x 2 max pooling, if any."""

    def __init__(self, spec):
        super().__init__()
        benchmark = spec["benchmark"]
        layers = []
        if benchmark.get("filters"):
            height, width, channels = spec["shape"]
            for filters in benchmark["filters"]:
                layers += [nn.Conv2d(channels, filters, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2)]
                channels, height, width = filters, height // 2, width // 2
            layers.append(nn.Flatten())
            features = channels * height * width
        else:
            features = spec["shape"][0]
        for units in benchmark["hidden"]:
            layers += [nn.Linear(features, units), nn.ReLU()]
            features = units
        layers.append(nn.Linear(features, spec["outputs"]))
        self.layers = nn.Sequential(*layers)
        he_normal(self)

    def forward(self, x):
        return self.layers(x)


class Block(nn.Module):
    """Causal attention, then two Dense layers, each with LayerNormalization before it and a
    residual connection."""

    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, eps=1e-3)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.dense_norm = nn.LayerNorm(width, eps=1e-3)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        he_normal(self)
        # Glorot for each projection of its own, as GradWeaver's: PyTorch packs the query's, key's
        # and value's into one weight, whose Glorot limit would be smaller.
        for weight in [*self.attention.in_proj_weight.chunk(3), self.attention.out_proj.weight]:
            nn.init.xavier_uniform_(weight)

    def forward(self, x, mask):
        normed = self.attention_norm(x)
        x = x + self.attention(normed, normed, normed, attn_mask=mask, need_weights=False, is_causal=True)[0]
        return x + self.down(F.gelu(self.up(self.dense_norm(x)), approximate="tanh"))


class Transformer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        settings = spec["benchmark"]["transformer"]
        context, width = settings["context"], settings["width"]
        self.embedding = nn.Embedding(spec["outputs"], width)
        self.positions = nn.Parameter(torch.empty(context, width))
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        nn.init.uniform_(self.positions, -0.05, 0.05)
        self.blocks = nn.ModuleList([Block(width, settings["heads"]) for _ in range(settings["blocks"])])
        self.norm = nn.LayerNorm(width, eps=1e-3)
        self.scores = nn.Linear(width, spec["outputs"])
        he_normal(self.scores)
        self.register_buffer("mask", torch.triu(torch.full((context, context), float("-inf")), diagonal=1))

    def forward(self, tokens):
        x = self.embedding(tokens) + self.positions
        for block in self.blocks:
            x = block(x, self.mask)
        return self.scores(self.norm(x))


def measure(spec, arrays, device):
    """Trains on a device ({ device, threads }) and times it: { msPerStep, samplesPerSecond,
    answers } (the scores of the test samples afterwards)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    if device["threads"]:
        torch.set_num_threads(device["threads"])
    torch.manual_seed(0)
    where = torch.device(device["device"])
    kind, outputs = spec["kind"], spec["outputs"]
    model = (Transformer if kind == "tokens" else Network)(spec).to(where)
    channels_first = (lambda x: x.transpose(0, 3, 1, 2)) if spec["benchmark"].get("filters") else (lambda x: x)
    inputs = torch.from_numpy(np.ascontiguousarray(channels_first(arrays["trainX"])))
    targets = torch.from_numpy(arrays["trainY"].astype(np.int64 if kind == "tokens" else np.float32))
    if kind == "tokens":
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.004, eps=1e-7)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    batch, warmup, steps = spec["benchmark"]["batch"], spec["warmup"], spec["steps"]

    def loss_of(scores, truths):
        if kind == "regression":
            return F.mse_loss(scores, truths)
        if kind == "tokens":
            return F.cross_entropy(scores.reshape(-1, outputs), truths.reshape(-1))
        return F.cross_entropy(scores, truths)

    # Where each pass gathers its shuffled samples: pinned memory for a GPU, allocated once for the
    # longest pass. Each pass ends waiting for the GPU, so the next may fill it again.
    longest = (steps - warmup) * batch
    gathered = [torch.empty((longest, *values.shape[1:]), dtype=values.dtype, pin_memory=where.type == "cuda") for values in (inputs, targets)]

    def train(first, count):
        """count steps over the samples of steps first to first + count, shuffled; their loss."""
        order = torch.randperm(count * batch) + first * batch
        shuffled = [torch.index_select(values, 0, order, out=into[:count * batch]) for values, into in zip((inputs, targets), gathered)]
        total = torch.zeros((), device=where)
        for step in range(count):
            x, y = (values[step * batch:(step + 1) * batch].to(where, non_blocking=True) for values in shuffled)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.detach()
        return float(total)

    model.train()
    train(0, warmup)
    times = []
    for _ in range(spec["runs"]):
        start = time.perf_counter()
        train(warmup, steps - warmup)
        times.append((time.perf_counter() - start) * 1000 / (steps - warmup))
    model.eval()
    with torch.no_grad():
        answers = model(torch.from_numpy(np.ascontiguousarray(channels_first(arrays["testX"]))).to(where)).float().cpu().numpy()
    ms = float(np.median(times))
    return {"msPerStep": ms, "samplesPerSecond": batch / ms * 1000, "answers": answers}
