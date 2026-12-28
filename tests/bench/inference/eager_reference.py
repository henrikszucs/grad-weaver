# PyTorch's eager ops timed on its CPU (one thread) or on CUDA, in a process of its own: the cases
# of eager.mjs, as eager-cases.mjs times GradWeaver's. Its ops return at once, on CUDA with the
# work queued, so a case gives the time of a call (callUs) and of many calls and one wait for the
# device at the end (throughputUs, per call). Prints a line of JSON per case.
#
#   python tests/bench/inference/eager_reference.py <cpu|cuda> [--quick]

import json
import statistics
import sys
import time

import torch

device = sys.argv[1]
quick = "--quick" in sys.argv
torch.set_grad_enabled(False)
if device == "cpu":
    torch.set_num_threads(1)


def emit(line):
    print(json.dumps({"framework": "PyTorch", "backend": device, **line}), flush=True)


if device == "cuda" and not torch.cuda.is_available():
    emit({"error": "no CUDA device here"})
    sys.exit(0)


def settle():
    if device == "cuda":
        torch.cuda.synchronize()


def timed(once, calls=30 if quick else 300, seconds=0.3 if quick else 2, count=20 if quick else 200):
    for _ in range(5):
        once()
    settle()
    times = []
    start = time.perf_counter()
    while len(times) < 10 or (len(times) < calls and time.perf_counter() - start < seconds):
        begin = time.perf_counter()
        once()
        times.append(time.perf_counter() - begin)
    settle()
    begin = time.perf_counter()
    for _ in range(count):
        once()
    settle()
    return {"callUs": round(statistics.median(times) * 1e6, 1), "throughputUs": round((time.perf_counter() - begin) * 1e6 / count, 1)}


def first(once):
    settle()
    begin = time.perf_counter()
    once()
    settle()
    return round((time.perf_counter() - begin) * 1e3, 3)


generator = torch.Generator().manual_seed(1)


def tensor_of(shape):
    return (torch.rand(shape, generator=generator) - 0.5).to(device)


emit({"case": "version", "version": torch.__version__})
CASES = [
    ("exp", [1, 1000, 1000000], lambda x, y: torch.exp(x)),
    ("add", [1, 1000, 1000000], lambda x, y: x + y),
    ("mul by a number", [1000], lambda x, y: x * 0.5),
    ("reduceSum", [1000000], lambda x, y: torch.sum(x)),
]
for label, sizes, call in CASES:
    for size in sizes:
        x, y = tensor_of([size]), tensor_of([size])
        emit({"case": label, "size": size, "firstMs": first(lambda: call(x, y)), **timed(lambda: call(x, y))})

a, b = tensor_of([1000, 1000]), tensor_of([1000, 1000])
count = 3 if device == "cpu" else 50
emit({"case": "matmul", "size": 1000000, "firstMs": first(lambda: a @ b), **timed(lambda: a @ b, calls=10, count=count)})

firsts = []
for k in range(1, 6):
    x = tensor_of([1000 + 7 * k])
    firsts.append(first(lambda: torch.exp(x)))
emit({"case": "exp, a new shape each call", "firstMs": firsts})

for size in [1000, 1000000]:
    x = tensor_of([size])

    def chain():
        y = x
        for _ in range(5):
            y = y * 0.5 + 1
        return y

    options = {"calls": 10 if quick else 100, "count": 10 if quick else 100}
    emit({"case": "10 element-wise ops", "size": size, "eager": timed(chain, **options)})

x = tensor_of([1000])
times = []
for _ in range(30 if quick else 300):
    begin = time.perf_counter()
    torch.exp(x).cpu()
    times.append(time.perf_counter() - begin)
emit({"case": "exp and data()", "size": 1000, "callUs": round(statistics.median(times[5:]) * 1e6, 1)})

latents, noise, wanted = (tensor_of([1, 4, 64, 64]) for _ in range(3))
now, then = 0.6, 0.7


def ddim():
    guided = noise + 7.5 * (wanted - noise)
    clean = (latents - (1 - now) ** 0.5 * guided) / now ** 0.5
    return then ** 0.5 * clean + (1 - then) ** 0.5 * guided


emit({"case": "DDIM step", "size": 16384, "eager": timed(ddim, calls=10 if quick else 100, count=10 if quick else 100)})
