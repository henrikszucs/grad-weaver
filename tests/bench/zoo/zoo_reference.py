"""The zoo's networks in PyTorch (docs/plans/2026-12-20-model-zoo.md, step 2), as zoo.mjs asks:
each the model that the zoo's tests compare with (tests/zoo/python/: torchvision's), on made-up
samples of the batch zoo.mjs takes, timed as zoo.mjs times GradWeaver: a training step as the
mean of `steps` steps in a row (the GPU waited for at their end), the least of `runs`; a
prediction as the mean of 20, each waited for, the least of three; each after 3 s of warm-up, so
that the GPU has reached its clocks. float32 without TF32 (the arithmetic of GradWeaver's
backends); bfloat16 under autocast, the weights in float32. cuDNN chooses its algorithms by trying
them (cudnn.benchmark), as training scripts of fixed shapes do. The batch stays on the device.

    python tests/bench/zoo/zoo_reference.py <spec.json>

spec.json: { networks: [{ name, batch, cpuBatch, pytorch: { model, options, inputs, shape,
classes, optimizer } }], cases ([{ device: "cuda" | "cpu", precision: "float32" | "bfloat16" }]),
threads, steps, runs }. Prints a line of JSON per network and case: { framework, version, network,
device, precision, batch, step, prediction } (ms), or { ..., error }.
"""

import importlib
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "zoo", "python"))


def timed(run, device):
    start = time.perf_counter()
    run()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def warmed(run, device, seconds=3):
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        timed(run, device)


def inputs_of(spec, batch):
    """Made-up inputs of `batch` samples, as zoo.mjs's networks make them: images (from a sine,
    channels first), or token ids (a pattern, the last `padding` of each row 0) and their types."""
    if spec["inputs"] == "images":
        size = math.prod(spec["shape"])
        return [torch.sin(torch.arange(batch * size, dtype=torch.float32) * 0.37).reshape(batch, *spec["shape"]).permute(0, 3, 1, 2)]
    steps, padding, vocabulary = spec["steps"], spec["padding"], spec["vocabulary"]
    at = torch.arange(batch * steps, dtype=torch.int64)
    ids = ((at * 7919 + 13) % (vocabulary - 1000) + 1000).reshape(batch, steps)
    ids[:, steps - padding:] = 0
    return [ids, torch.zeros_like(ids)]


def optimizer_of(settings, parameters):
    if settings["name"] == "sgd":
        return torch.optim.SGD(parameters, lr=settings["learningRate"], momentum=settings.get("momentum", 0))
    if settings["name"] == "adamw":
        betas = (settings.get("beta1", 0.9), settings.get("beta2", 0.999))
        return torch.optim.AdamW(parameters, lr=settings["learningRate"], betas=betas, eps=settings["epsilon"], weight_decay=settings["weightDecay"])
    raise ValueError("unknown optimizer " + settings["name"])


def measure(network, device, precision, steps, runs):
    spec = network["pytorch"]
    module, function = spec["model"].rsplit(".", 1)
    torch.manual_seed(0)
    model = getattr(importlib.import_module(module), function)(spec["options"]).to(device)
    batch = network["batch"] if device == "cuda" else network["cpuBatch"]
    x = [tensor.contiguous().to(device) for tensor in inputs_of(spec, batch)]
    y = (torch.arange(batch) % spec["classes"]).to(device)
    optimizer = optimizer_of(spec["optimizer"], model.parameters())
    cast = lambda: torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=precision == "bfloat16")

    def step():
        optimizer.zero_grad()
        with cast():
            scores = model(*x)
        F.cross_entropy(scores.float(), y).backward()
        optimizer.step()

    def steps_in_a_row():
        for _ in range(steps):
            step()

    def predict():
        with torch.no_grad(), cast():
            model(*x)

    def twenty_predictions():
        for _ in range(20):
            predict()
            if device == "cuda":
                torch.cuda.synchronize()

    model.train()
    warmed(step, device)
    step_ms = min(timed(steps_in_a_row, device) / steps for _ in range(runs))
    model.eval()
    warmed(predict, device)
    prediction_ms = min(timed(twenty_predictions, device) / 20 for _ in range(3))
    return {"batch": batch, "step": step_ms, "prediction": prediction_ms}


def main(path):
    with open(path, encoding="utf-8") as file:
        spec = json.load(file)
    torch.set_num_threads(spec["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    for network in spec["networks"]:
        for case in spec["cases"]:
            device, precision = case["device"], case["precision"]
            row = {"framework": "pytorch", "version": torch.__version__, "network": network["name"], "device": device, "precision": precision}
            if device == "cuda" and not torch.cuda.is_available():
                row["error"] = "no CUDA here"
            else:
                try:
                    row.update(measure(network, device, precision, spec["steps"], spec["runs"]))
                except Exception as error:  # a network one framework cannot run is reported, not fatal
                    row["error"] = f"{type(error).__name__}: {error}"
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
