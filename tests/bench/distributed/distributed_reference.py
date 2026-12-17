"""The benchmarks' networks trained by PyTorch on one process and on two, as distributed-compare.mjs
asks, for GradWeaver's distribution to be measured beside them: the models of reference_pytorch.py
(GradWeaver's initializers, Adam), made-up samples, each process on CPU threads of its own, the two
joined by gloo over TCP on this computer.

    python tests/bench/distributed/distributed_reference.py '<spec as JSON>'

The spec: { benchmark, shape, outputs, mode, threads, steps, warmup, runs, period, microbatches,
port }, mode one of
- "one": one process trains the batch;
- "ddp": DistributedDataParallel, each process half of every batch, the gradients averaged
  (all-reduce) at every step: GradWeaver's divided batches;
- "local-sgd": each process trains whole batches of its own, the weights averaged every `period`
  steps (PeriodicModelAverager, as PostLocalSGD does after its warm-up): GradWeaver's rounds;
- "pipeline": the network cut in two after half of its layers, a process each, GPipe's schedule over
  `microbatches` parts of every batch (torch.distributed.pipelining): GradWeaver's sections in parts.

It prints one line of JSON: { msPerBatch, version }, the milliseconds per batch of `batch` samples
(in local SGD a step trains two batches, one in each process), the median of `runs` timed passes of
`steps` steps after `warmup`; or { error }.
"""

import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared"))
from reference_pytorch import Network  # noqa: E402


def samples(spec, count):
    """Made-up inputs (channels first for images) and one-hot targets of `count` samples."""
    shape = spec["shape"]
    if spec["benchmark"].get("filters"):
        shape = [shape[2], shape[0], shape[1]]
    generator = torch.Generator().manual_seed(1)
    x = torch.rand((count, *shape), generator=generator)
    y = F.one_hot(torch.arange(count) % spec["outputs"], spec["outputs"]).float()
    return x, y


def timed(spec, step):
    """`warmup` calls of step(index), then the median of `runs` passes of `steps` calls, in ms per call."""
    for index in range(spec["warmup"]):
        step(index)
    times = []
    for _ in range(spec["runs"]):
        if dist.is_initialized():
            dist.barrier()
        start = time.perf_counter()
        for index in range(spec["steps"]):
            step(index)
        if dist.is_initialized():
            dist.barrier()
        times.append((time.perf_counter() - start) * 1000 / spec["steps"])
    times.sort()
    return times[len(times) // 2]


def adam(parameters):
    return torch.optim.Adam(parameters, lr=0.001, eps=1e-7)


def one(spec):
    torch.manual_seed(0)
    model = Network(spec)
    optimizer = adam(model.parameters())
    batch = spec["benchmark"]["batch"]
    x, y = samples(spec, batch)

    def step(_):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    return timed(spec, step)


def ddp(spec, rank):
    from torch.nn.parallel import DistributedDataParallel
    torch.manual_seed(0)
    model = DistributedDataParallel(Network(spec))
    optimizer = adam(model.parameters())
    half = spec["benchmark"]["batch"] // 2
    x, y = samples(spec, half)

    def step(_):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    return timed(spec, step)


def local_sgd(spec, rank):
    from torch.distributed.algorithms.model_averaging.averagers import PeriodicModelAverager
    torch.manual_seed(0)
    model = Network(spec)
    optimizer = adam(model.parameters())
    averager = PeriodicModelAverager(period=spec["period"], warmup_steps=0)
    x, y = samples(spec, spec["benchmark"]["batch"])

    def step(_):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
        averager.average_parameters(model.parameters())
    # Two batches a step, one in each process.
    return timed(spec, step) / 2


def pipeline(spec, rank):
    from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
    torch.manual_seed(0)
    layers = list(Network(spec).layers)
    # The cut after half of the layers that hold weights but the scores' (rounded up), and what
    # holds none after them, as distributed-compare.mjs places them.
    weighted = [index for index, layer in enumerate(layers) if any(True for _ in layer.parameters())][:-1]
    cut = weighted[(len(weighted) + 1) // 2 - 1] + 1
    while cut < len(layers) and not any(True for _ in layers[cut].parameters()):
        cut += 1
    part = torch.nn.Sequential(*(layers[:cut] if rank == 0 else layers[cut:]))
    stage = PipelineStage(part, rank, 2, torch.device("cpu"))
    schedule = ScheduleGPipe(stage, spec["microbatches"], loss_fn=lambda scores, truths: F.cross_entropy(scores, truths))
    optimizer = adam(part.parameters())
    x, y = samples(spec, spec["benchmark"]["batch"])

    def step(_):
        optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            schedule.step(x)
        else:
            schedule.step(target=y)
        optimizer.step()
    return timed(spec, step)


def process(rank, spec, results):
    torch.set_num_threads(spec["threads"])
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{spec['port']}", rank=rank, world_size=2)
    try:
        ms = {"ddp": ddp, "local-sgd": local_sgd, "pipeline": pipeline}[spec["mode"]](spec, rank)
        if rank == 0:
            results.put(ms)
    finally:
        dist.destroy_process_group()


def main():
    spec = json.loads(sys.argv[1])
    try:
        if spec["mode"] == "one":
            torch.set_num_threads(spec["threads"])
            ms = one(spec)
        else:
            context = mp.get_context("spawn")
            results = context.SimpleQueue()
            mp.start_processes(process, args=(spec, results), nprocs=2, start_method="spawn")
            ms = results.get()
        print(json.dumps({"msPerBatch": ms, "version": torch.__version__}), flush=True)
    except Exception as error:  # Reported, so that the other measurements go on.
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}), flush=True)


if __name__ == "__main__":
    main()
