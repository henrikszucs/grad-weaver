# The cases of large-products.mjs in PyTorch on CUDA: each product (torch.matmul of operands of
# the case's stored shapes, transposed as the case says) and each convolution (F.conv2d, and its
# input's and kernel's gradients through torch.nn.grad) at the case's shapes and settings, in each
# precision (float32 with TF32 off, TF32, bfloat16 operands with float32 sums), convolutions both
# channels last and channels first, the faster counting, with cudnn.benchmark. Each is timed by
# CUDA events, the median of `runs` passes of about 40 ms of calls (timed()). Prints one line of JSON per precision:
# { precision, ms: [per case] }.
#
#   python tests/bench/large/large_products_reference.py <cases.json> --precisions float32,tf32,bf16 --runs 10

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

PRECISIONS = {"float32": (torch.float32, False), "tf32": (torch.float32, True), "bf16": (torch.bfloat16, True)}


def tensor(shape, dtype, layout=None):
    made = torch.rand(shape, device="cuda", dtype=torch.float32).sub_(0.5).to(dtype)
    return made.contiguous(memory_format=layout) if layout is not None else made


def nchw(shape):
    """A shape of GradWeaver's channels-last layout [n, h, w, c] as PyTorch's [n, c, h, w]."""
    return [shape[0], shape[3], shape[1], shape[2]]


def settings(attrs, kernel):
    """PyTorch's stride, padding, dilation and groups for GradWeaver's convolution settings.
    "same" pads half the kernel on each side, as torchvision's networks do (the results' sizes
    are those of GradWeaver's, which may pad one more on one side); pads given by positions
    ([top, bottom, left, right], PyTorch's padding as layers take it) pad the top's and the left's
    on both sides."""
    dilation = attrs["dilations"] or [1, 1]
    if attrs.get("pads"):
        padding = [attrs["pads"][0], attrs["pads"][2]]
    elif attrs["padding"] == "same":
        padding = [dilation[axis] * (kernel[axis] - 1) // 2 for axis in range(2)]
    else:
        padding = [0, 0]
    return {"stride": attrs["strides"], "padding": padding, "dilation": dilation, "groups": attrs["groups"]}


def call_of(case, dtype, layout):
    """A function of no arguments that runs the case once."""
    op, attrs, operands = case["op"], case["attrs"], case["operands"]
    if op.startswith("matmul") or op == "dense":
        made = []
        for operand in operands:
            value = tensor(operand["shape"], dtype)
            if "permutation" in operand:
                # A transpose without axes reverses them all, as GradWeaver's.
                value = value.permute(operand["permutation"] or list(reversed(range(value.dim()))))
            made.append(value)
        return lambda: torch.matmul(made[0], made[1])
    first, second = operands[0]["shape"], operands[1]["shape"]
    if op == "conv2d":
        kernel_size = second[:2]
        x = tensor(nchw(first), dtype, layout)
        weight = tensor([second[3], second[2], second[0], second[1]], dtype, layout)
        return lambda: F.conv2d(x, weight, **settings(attrs, kernel_size))
    if op == "conv2dTranspose":
        # The input's gradient: the gradient of the output (first) through the kernel (second).
        kernel_size = second[:2]
        grad = tensor(nchw(first), dtype, layout)
        weight = tensor([second[3], second[2], second[0], second[1]], dtype, layout)
        size = nchw(case["output"])
        return lambda: torch.nn.grad.conv2d_input(size, weight, grad, **settings(attrs, kernel_size))
    if op == "conv2dKernelGradient":
        # The kernel's gradient: the image (first) and the gradient of the output (second).
        out = case["output"]
        kernel_size = out[:2]
        x = tensor(nchw(first), dtype, layout)
        grad = tensor(nchw(second), dtype, layout)
        size = [out[3], out[2], out[0], out[1]]
        return lambda: torch.nn.grad.conv2d_weight(x, size, grad, **settings(attrs, kernel_size))
    raise ValueError(f"no case of {op}")


def timed(call, runs):
    """Milliseconds per call: the median of `runs` passes of as many calls as make about 40 ms
    (at most 40), so that the GPU keeps its clocks, as large-products.mjs repeats its cases."""
    def per_call(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            call()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / repeats

    for _ in range(3):
        call()
    repeats = max(1, min(40, round(40 / max(per_call(1), 0.01))))
    per_call(repeats)
    return statistics.median(per_call(repeats) for _ in range(runs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases")
    parser.add_argument("--precisions", default="float32,tf32,bf16")
    parser.add_argument("--runs", type=int, default=10)
    arguments = parser.parse_args()
    with open(arguments.cases, encoding="utf-8") as file:
        cases = json.load(file)
    torch.backends.cudnn.benchmark = True
    for precision in arguments.precisions.split(","):
        dtype, tf32 = PRECISIONS[precision]
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        times = []
        for case in cases:
            layouts = [None] if case["op"].startswith("matmul") else [torch.channels_last, torch.contiguous_format]
            times.append(min(timed(call_of(case, dtype, layout), arguments.runs) for layout in layouts))
        print(json.dumps({"precision": precision, "ms": times}), flush=True)


if __name__ == "__main__":
    main()
