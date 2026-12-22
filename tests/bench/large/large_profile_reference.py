# Where PyTorch's time goes on CUDA in the networks of large_reference.py (step 1 of
# docs/plans/done/2026-12-16-faster-than-pytorch.md): a training step, an evaluation and a prediction
# profiled by torch.profiler, each kernel's GPU time given to the aten op that launched it and
# summed by the same kinds of work as large-profile.mjs gives GradWeaver's (products,
# convolutions, attention, normalization, reductions, the optimizer, element-wise work and copies),
# then the kernels that took the most.
#
#   .venvs/pytorch/Scripts/python tests/bench/large/large_profile_reference.py      (bin/python elsewhere)
#   ... --networks gpt2          these networks (comma-separated)
#   ... --precision bf16         as large_reference.py's: default, float32, tf32, bf16
#   ... --guide                  channels-last images and the fused optimizer
#   ... --runs 3 --top 10        runs profiled, kernels listed

import argparse
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from large_reference import NETWORKS, configure, prepared, warmed  # noqa: E402

# An aten op's name -> its kind of work, by the first pattern it holds.
KINDS = [
    ("attention", "attention"),
    ("convolution", "convolutions"), ("conv2d", "convolutions"), ("cudnn_conv", "convolutions"),
    ("mm", "products"), ("matmul", "products"), ("linear", "products"), ("baddbmm", "products"),
    ("batch_norm", "normalization"), ("layer_norm", "normalization"),
    ("softmax", "reductions"), ("nll_loss", "reductions"), ("cross_entropy", "reductions"), ("sum", "reductions"), ("mean", "reductions"),
    ("adam", "optimizer"), ("sgd", "optimizer"), ("_foreach", "optimizer"),
    ("copy", "element-wise and copies"), ("to", "element-wise and copies"), ("contiguous", "element-wise and copies"),
]


def kind_of(op):
    name = op.removeprefix("aten::").lower()
    for pattern, kind in KINDS:
        if pattern in name:
            return kind
    return "element-wise and copies"


def report(title, prof, runs, top):
    ops = [event for event in prof.key_averages() if event.device_type.name == "CPU" and event.self_device_time_total > 0]
    kernels = [event for event in prof.key_averages() if event.device_type.name == "CUDA"]
    total = sum(event.self_device_time_total for event in kernels) / runs / 1000
    print(f"\n  {title}: GPU {total:.1f} ms over {round(sum(event.count for event in kernels) / runs)} kernels")
    kinds = {}
    for event in ops:
        kinds[kind_of(event.key)] = kinds.get(kind_of(event.key), 0) + event.self_device_time_total / runs / 1000
    for kind, ms in sorted(kinds.items(), key=lambda item: -item[1]):
        print(f"  {ms:8.2f} {100 * ms / total:5.1f}%  {kind}")
    print("  kernels:")
    for event in sorted(kernels, key=lambda event: -event.self_device_time_total)[:top]:
        print(f"  {event.self_device_time_total / runs / 1000:8.2f} {round(event.count / runs):4d}x  {event.key[:100]}")


def profiled(name, precision, guide, runs, top):
    model, count, step, evaluate, predict = prepared(name, "cuda", precision, guide)
    print(f"\n{name} in PyTorch on cuda ({precision}{', guide' if guide else ''}), batch {count}")
    for title, run in [("a training step", step), ("an evaluation of a batch", evaluate), ("a prediction of a batch", predict)]:
        # Two seconds first, so that the GPU has reached its clocks.
        warmed(run, "cuda")
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(runs):
                run()
            torch.cuda.synchronize()
        report(title, prof, runs, top)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", default=",".join(NETWORKS))
    parser.add_argument("--precision", default="default", choices=["default", "float32", "tf32", "bf16"])
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--top", type=int, default=10)
    arguments = parser.parse_args()
    configure(arguments.precision)
    for network in arguments.networks.split(","):
        profiled(network, arguments.precision, arguments.guide, arguments.runs, arguments.top)
