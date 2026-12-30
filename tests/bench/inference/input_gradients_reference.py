# PyTorch's side of input-gradients.mjs, in a process of its own: torchvision's ResNet-18 of 10
# classes on 32 x 32 images, in inference mode, on its CPU or on CUDA, at each batch size: a
# prediction (no_grad), and a prediction with the gradient of each image's score of class
# `sample % classes` with respect to the images (torch.autograd.grad), each read on the host; the
# median of calls after a warm-up, and the first call apart. Prints a line of JSON per case.
#
#   python tests/bench/inference/input_gradients_reference.py <cpu|cuda> [--quick] [--threads n]
#          [--batches 1,32] [--precision float32|bfloat16]

import json
import statistics
import sys
import time

import torch
import torchvision


def flag(name, otherwise):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else otherwise


device = sys.argv[1]
quick = "--quick" in sys.argv
batches = [int(each) for each in flag("--batches", "1,32").split(",")]
precision = flag("--precision", "float32")
CLASSES = 10


def emit(line):
    print(json.dumps({"framework": "PyTorch", "backend": device, "precision": precision, **line}), flush=True)


if device == "cuda" and not torch.cuda.is_available():
    emit({"error": "no CUDA device here"})
    sys.exit(0)
if device == "cpu":
    torch.set_num_threads(int(flag("--threads", "8")))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cast = torch.bfloat16 if precision == "bfloat16" else None


def timed(once, warmup=2 if quick else 5, calls=5 if quick else 30):
    """The milliseconds of once(): the first call, and the median of `calls` after `warmup` more."""
    def call():
        started = time.perf_counter()
        once()
        return (time.perf_counter() - started) * 1000
    first = call()
    for _ in range(warmup):
        call()
    times = [call() for _ in range(calls)]
    return {"firstMs": round(first, 2), "ms": round(statistics.median(times), 2)}


torch.manual_seed(18)
model = torchvision.models.resnet18(num_classes=CLASSES).to(device).eval()


def predict(x):
    with torch.no_grad(), torch.autocast(device_type=device, dtype=cast, enabled=cast is not None):
        model(x).float().cpu()


def with_gradient(x):
    x = x.detach().requires_grad_()
    with torch.autocast(device_type=device, dtype=cast, enabled=cast is not None):
        scores = model(x)
    scores = scores.float()
    picks = torch.arange(scores.shape[0], device=scores.device) % CLASSES
    (gradient,) = torch.autograd.grad(scores.gather(1, picks[:, None]).sum(), x)
    scores.detach().cpu()
    gradient.cpu()


for batch in batches:
    x = torch.rand(batch, 3, 32, 32, device=device) * 2 - 1
    emit({"batch": batch, "case": "predict()", **timed(lambda: predict(x))})
    emit({"batch": batch, "case": "ops.predict() and the gradient", **timed(lambda: with_gradient(x))})
