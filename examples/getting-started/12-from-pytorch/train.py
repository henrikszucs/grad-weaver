# The PyTorch side of 12-from-pytorch: trains a small network that tells three kinds of signal
# apart (sine, square, sawtooth) and writes its weights to model.safetensors, with a few signals
# and the scores PyTorch gives them to check.json, so that main.mjs can check its copy. The two
# files are committed: run this only to make them again.
#
# Run it:  python examples/getting-started/12-from-pytorch/train.py
# It needs torch and safetensors (pip install torch safetensors) and takes a few seconds.

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

STEPS = 64
KINDS = ["sine", "square", "sawtooth"]
HERE = Path(__file__).parent

generator = torch.Generator().manual_seed(1)


def uniform(count, low, high):
    return low + (high - low) * torch.rand(count, 1, generator=generator)


def signals(count):
    """Signals of 64 steps, as main.mjs makes them: a kind, 2 to 6 cycles, a phase, an
    amplitude of 0.5 to 1.5 and noise of 0.1."""
    kinds = torch.randint(0, len(KINDS), (count,), generator=generator)
    cycles = uniform(count, 2, 6)
    phase = uniform(count, 0, 1)
    amplitude = uniform(count, 0.5, 1.5)
    turns = cycles * torch.arange(STEPS) / STEPS + phase
    fraction = turns - torch.floor(turns)
    waves = torch.stack([torch.sin(2 * math.pi * turns), torch.where(fraction < 0.5, 1.0, -1.0), 2 * fraction - 1])
    chosen = waves[kinds, torch.arange(count)]
    noise = 0.1 * torch.randn(count, STEPS, generator=generator)
    # PyTorch's convolutions take channels first: [signals, 1 channel, steps].
    return (amplitude * chosen + noise).unsqueeze(1), kinds


# The network that main.mjs builds again, layer for layer.
model = nn.Sequential(
    nn.Conv1d(1, 16, 5, padding=2),
    nn.BatchNorm1d(16),
    nn.ReLU(),
    nn.Conv1d(16, 16, 5, padding=2),
    nn.BatchNorm1d(16),
    nn.ReLU(),
    nn.AdaptiveAvgPool1d(1),
    nn.Flatten(),
    nn.Linear(16, len(KINDS))
)
torch.manual_seed(1)
for module in model.modules():
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()

inputs, kinds = signals(3000)
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_of = nn.CrossEntropyLoss()
model.train()
for epoch in range(10):
    order = torch.randperm(len(inputs), generator=generator)
    for start in range(0, len(inputs), 50):
        batch = order[start:start + 50]
        optimizer.zero_grad()
        loss = loss_of(model(inputs[batch]), kinds[batch])
        loss.backward()
        optimizer.step()

model.eval()
test_inputs, test_kinds = signals(1000)
with torch.no_grad():
    accuracy = (model(test_inputs).argmax(1) == test_kinds).float().mean().item()
print(f"PyTorch: {accuracy:.1%} of 1000 new signals told apart")

# The weights, as the state dict holds them: keys "0.weight", "1.running_mean", ... A state
# dict saved with torch.save() becomes such a file the same way.
save_file({key: value.contiguous() for key, value in model.state_dict().items()}, HERE / "model.safetensors")

# A few signals and PyTorch's scores for them, for main.mjs to compare with its own: the signals
# rounded to 6 decimals first, so that both compute from the same numbers.
check_inputs, check_kinds = signals(8)
check_inputs = torch.round(check_inputs * 1e6) / 1e6
with torch.no_grad():
    scores = model(check_inputs)
rows = lambda values: ",\n".join(f"        {json.dumps(row)}" for row in values)
(HERE / "check.json").write_text(
    "{\n"
    f'    "kinds": {json.dumps(check_kinds.tolist())},\n'
    f'    "signals": [\n{rows([[round(value, 6) for value in signal[0].tolist()] for signal in check_inputs])}\n    ],\n'
    f'    "scores": [\n{rows([[round(value, 6) for value in row] for row in scores.tolist()])}\n    ]\n'
    "}\n"
)
