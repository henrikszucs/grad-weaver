# PyTorch's side of custom-loop.mjs, in a process of its own: a training loop of PyTorch's own
# (forward, loss, backward, optimizer.step()) over the benchmarks' networks (reference_pytorch.py's
# Network and Transformer, as compare.mjs trains them: Adam, AdamW for the Transformer) and
# torchvision's ResNet-18 of 10 classes on 32 x 32 images (SGD with momentum), on its CPU or on
# CUDA, on random samples of their shapes held on the host (pinned for CUDA, each batch moved as
# it is used). After a warm-up (the first batches once; on CUDA for 8 s, so that the GPU is at
# its clocks, as custom-loop-cases.mjs warms GradWeaver's), rounds of `steps` steps, the last
# one's loss read; the least round's time. Prints a line of JSON per network.
#
#   python tests/bench/training/custom_loop_reference.py <cpu|cuda> [--quick] [--threads n]
#          [--networks mnist-cnn,cifar10-cnn,shakespeare,resnet18] [--precision float32|bfloat16]

import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared"))
from reference_pytorch import Network, Transformer  # noqa: E402


def flag(name, otherwise):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else otherwise


device = sys.argv[1]
quick = "--quick" in sys.argv
networks = flag("--networks", "mnist-cnn,cifar10-cnn,shakespeare,resnet18").split(",")
precision = flag("--precision", "float32")
warmup, steps, rounds, warm_up = (2, 5, 1, 1.0) if quick else (4, 20, 3, 8.0)

# What workloads.mjs says of each benchmark, as compare.mjs hands it to reference_pytorch.py.
NETWORKS = {
    "mnist-cnn": {"benchmark": {"filters": [32, 64], "hidden": [64], "batch": 128}, "shape": [28, 28, 1], "outputs": 10, "kind": "classes"},
    "cifar10-cnn": {"benchmark": {"filters": [32, 64, 64], "hidden": [64], "batch": 128}, "shape": [32, 32, 3], "outputs": 10, "kind": "classes"},
    "shakespeare": {"benchmark": {"transformer": {"context": 64, "width": 64, "heads": 4, "blocks": 2}, "batch": 64}, "shape": [64], "outputs": 65, "kind": "tokens"},
    "resnet18": {"benchmark": {"batch": 32}, "shape": [32, 32, 3], "outputs": 10, "kind": "labels"},
}


def emit(line):
    print(json.dumps({"framework": "PyTorch", "backend": device, "precision": precision, **line}), flush=True)


if device == "cuda" and not torch.cuda.is_available():
    emit({"error": "no CUDA device here"})
    sys.exit(0)
if device == "cpu":
    torch.set_num_threads(int(flag("--threads", "8")))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True
cast = torch.bfloat16 if precision == "bfloat16" else None
where = torch.device(device)


def made(name, spec):
    """The model and its optimizer, as compare.mjs's reference trains it (resnet18: SGD)."""
    torch.manual_seed(0)
    if name == "resnet18":
        model = torchvision.models.resnet18(num_classes=spec["outputs"]).to(where)
        return model, torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    model = (Transformer if spec["kind"] == "tokens" else Network)(spec).to(where)
    if spec["kind"] == "tokens":
        return model, torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.004, eps=1e-7)
    return model, torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)


def batches_of(spec, count):
    """count batches of random samples on the host: [(x, y)], images channels first."""
    batch, outputs = spec["benchmark"]["batch"], spec["outputs"]
    generator = torch.Generator().manual_seed(count)
    pinned = where.type == "cuda"
    found = []
    for _ in range(count):
        if spec["kind"] == "tokens":
            x = torch.randint(0, outputs, (batch, *spec["shape"]), generator=generator)
            y = torch.randint(0, outputs, (batch, *spec["shape"]), generator=generator)
        else:
            height, width, channels = spec["shape"]
            x = torch.rand((batch, channels, height, width), generator=generator)
            labels = torch.randint(0, outputs, (batch,), generator=generator)
            y = labels if spec["kind"] == "labels" else F.one_hot(labels, outputs).float()
        found.append((x.pin_memory() if pinned else x, y.pin_memory() if pinned else y))
    return found


def step(model, optimizer, spec, x, y):
    """One step of the loop, its loss on the device."""
    x, y = x.to(where, non_blocking=True), y.to(where, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=cast, enabled=cast is not None):
        scores = model(x)
    scores = scores.float()
    if spec["kind"] == "tokens":
        loss = F.cross_entropy(scores.reshape(-1, spec["outputs"]), y.reshape(-1))
    else:
        loss = F.cross_entropy(scores, y)
    loss.backward()
    optimizer.step()
    return loss.detach()


for name in networks:
    spec = NETWORKS.get(name)
    if spec is None:
        emit({"network": name, "error": f"no network \"{name}\""})
        continue
    model, optimizer = made(name, spec)
    model.train()
    batches = batches_of(spec, warmup + steps)

    def train(chosen):
        for x, y in chosen:
            loss = step(model, optimizer, spec, x, y)
        float(loss)

    started = time.perf_counter()
    train(batches[:warmup])
    while device == "cuda" and time.perf_counter() - started < warm_up:
        train(batches[:warmup])
    times = []
    for _ in range(rounds):
        started = time.perf_counter()
        train(batches[warmup:])
        times.append((time.perf_counter() - started) * 1000 / steps)
    emit({"network": name, "batch": spec["benchmark"]["batch"], "way": "a loop", "ms": round(min(times), 2)})
