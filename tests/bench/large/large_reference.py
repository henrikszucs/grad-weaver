# The networks of large.mjs in PyTorch, timed the same way: a later training step, a later
# evaluation (the loss, without gradients) and a later prediction (the median, after two seconds
# of each, so that the GPU has reached its clocks), on made-up data, in float32. For reading beside large.mjs's numbers; large_profile_reference.py profiles them.
#
#   .venvs/pytorch/Scripts/python tests/bench/large/large_reference.py            (bin/python elsewhere)
#   ... --networks resnet50      these networks (comma-separated)
#   ... --devices cuda,cpu       these devices (default: cuda where there is one, and cpu)
#   ... --threads 8              threads on the CPU (default 8)
#   ... --runs 5                 steps and predictions timed (default 5)
#   ... --precision default      on CUDA: "default", PyTorch's own (TF32 in cuDNN's convolutions, not in
#                                its products); "float32", TF32 off, the arithmetic of GradWeaver's
#                                backends; "tf32", TF32 everywhere; "bf16", mixed precision
#                                (autocast to bfloat16, on tensor cores) with TF32 beside it, as large
#                                trainings run. tf32 and bf16 also let cuDNN try its algorithms
#                                (cudnn.benchmark), as training scripts of fixed shapes do
#   ... --guide                  as PyTorch's tuning guide says besides: channels-last images and
#                                the optimizer fused into one kernel (fused=True)
#   ... --compile max-autotune   the model through torch.compile in this mode (default,
#                                reduce-overhead, max-autotune); it needs Triton, which PyTorch's
#                                Linux builds bring (WSL), not its Windows ones

import argparse
import statistics
import time

import torch
from torch import nn


def convolution(inputs, filters, size, stride, activation=True):
    layers = [nn.Conv2d(inputs, filters, size, stride, size // 2, bias=False), nn.BatchNorm2d(filters)]
    if activation:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Bottleneck(nn.Module):
    def __init__(self, inputs, filters, stride, project):
        super().__init__()
        self.body = nn.Sequential(
            convolution(inputs, filters, 1, 1),
            convolution(filters, filters, 3, stride),
            convolution(filters, 4 * filters, 1, 1, False))
        self.shortcut = convolution(inputs, 4 * filters, 1, stride, False) if project else nn.Identity()

    def forward(self, x):
        return torch.relu(self.shortcut(x) + self.body(x))


def resnet50():
    layers = [convolution(3, 64, 7, 2), nn.MaxPool2d(3, 2, 1)]
    inputs = 64
    for stage, (filters, blocks) in enumerate([(64, 3), (128, 4), (256, 6), (512, 3)]):
        for block in range(blocks):
            layers.append(Bottleneck(inputs, filters, 2 if block == 0 and stage > 0 else 1, block == 0))
            inputs = 4 * filters
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(inputs, 1000)]
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.joined, self.output = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.hidden, self.projection = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        batch, steps, width = x.shape
        heads = lambda part: part.view(batch, steps, self.heads, width // self.heads).transpose(1, 2)
        query, key, value = (heads(part) for part in self.joined(self.norm1(x)).split(width, dim=2))
        attended = nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        x = x + self.output(attended.transpose(1, 2).reshape(batch, steps, width))
        return x + self.projection(nn.functional.gelu(self.hidden(self.norm2(x)), approximate="tanh"))


# GPT-2 small as large-networks.mjs builds it: 1024 tokens, the scores from the tokens' table.
class Gpt2(nn.Module):
    def __init__(self, context=1024, width=768, heads=12, vocabulary=50257):
        super().__init__()
        self.tokens, self.positions = nn.Embedding(vocabulary, width), nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(12)))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        x = self.tokens(x) + self.positions(torch.arange(x.shape[1], device=x.device))
        return self.norm(self.blocks(x)) @ self.tokens.weight.T


def tokens(count):
    made = (torch.arange(1025) * 7919 + 13) % 50257
    return made[:1024].repeat(count, 1), made[1:].repeat(count, 1)


sgd = lambda model, **more: torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, **more)

# For each network: its module, a batch of inputs and targets, its optimizer, and the batches
# of large.mjs.
NETWORKS = {
    "resnet50": {
        "create": resnet50,
        "batch": lambda count: (torch.full((count, 3, 224, 224), 0.5), torch.full((count,), 7)),
        "optimizer": sgd,
        "sizes": {"cuda": 16, "cpu": 2},
    },
    "gpt2": {
        "create": Gpt2,
        "batch": tokens,
        "optimizer": lambda model, **more: torch.optim.AdamW(model.parameters(), lr=0.0001, **more),
        "sizes": {"cuda": 4, "cpu": 1},
    },
}


def timed(run, device):
    start = time.perf_counter()
    run()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def warmed(run, device, seconds=2):
    """Runs `run` for `seconds`: an idle GPU takes a second or so to reach its clocks, and a
    median of a few runs from cold is up to 1.7 times too long."""
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        timed(run, device)


def configure(precision):
    """The arithmetic of --precision (see the top of the file)."""
    if precision != "default":
        torch.backends.cuda.matmul.allow_tf32 = precision != "float32"
        torch.backends.cudnn.allow_tf32 = precision != "float32"
        torch.backends.cudnn.benchmark = precision in ("tf32", "bf16")


def prepared(name, device, precision="default", guide=False, compiled=None):
    """A network ready to run: (model, count, step, evaluate, predict), each a function of no
    arguments that runs once."""
    network = NETWORKS[name]
    count = network["sizes"][device]
    model = network["create"]().to(device)
    x, y = (tensor.to(device) for tensor in network["batch"](count))
    if guide and x.dim() == 4:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    optimizer = network["optimizer"](model, **({"fused": True} if guide and device == "cuda" else {}))
    forward = torch.compile(model, mode=compiled) if compiled else model
    # Scores of several positions per sample ([batch, steps, classes]) count one by one.
    loss = lambda scores, targets: nn.functional.cross_entropy(scores.flatten(0, -2), targets.flatten())

    # Mixed precision: the forward pass in bfloat16 where autocast takes it, the weights float32.
    mixed = lambda: torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=precision == "bf16")

    def step():
        model.train()
        optimizer.zero_grad()
        with mixed():
            value = loss(forward(x), y)
        value.backward()
        optimizer.step()

    def evaluate():
        model.eval()
        with torch.no_grad(), mixed():
            return float(loss(forward(x), y))

    def predict():
        model.eval()
        with torch.no_grad(), mixed():
            forward(x)

    return model, count, step, evaluate, predict


def measure(name, device, runs, precision="default", guide=False, compiled=None):
    model, count, step, evaluate, predict = prepared(name, device, precision, guide, compiled)

    warmed(step, device)
    steps = statistics.median(timed(step, device) for _ in range(runs))
    warmed(predict, device)
    predictions = statistics.median(timed(predict, device) for _ in range(runs))
    warmed(evaluate, device)
    evaluations = statistics.median(timed(evaluate, device) for _ in range(runs))
    parameters = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{name} in PyTorch on {device} ({precision}{', guide' if guide else ''}{f', compiled {compiled}' if compiled else ''}): {parameters:.1f} M parameters, batch {count}; "
          f"{steps:.1f} ms a step ({steps / count:.1f} ms a sample), "
          f"{predictions:.1f} ms a batch predicted ({predictions / count:.1f} ms a sample), "
          f"{evaluations:.1f} ms a batch evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", default=",".join(NETWORKS))
    parser.add_argument("--devices", default="cuda,cpu" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--precision", default="default", choices=["default", "float32", "tf32", "bf16"])
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--compile", default=None, choices=["default", "reduce-overhead", "max-autotune"])
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    configure(arguments.precision)
    for device in arguments.devices.split(","):
        for name in arguments.networks.split(","):
            measure(name, device, arguments.runs, arguments.precision, arguments.guide, arguments.compile)
