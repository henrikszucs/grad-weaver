"""The PyTorch side of a model of the zoo (tests/zoo/; docs/plans/2026-12-20-model-zoo.md): the
model as PyTorch's own implementation builds it (a function of a module of this folder: vision.py
for torchvision's), its starting weights, and what the zoo compares with GradWeaver's, each in
float64 (the reference), in float32 on the CPU and on CUDA (TF32 off), and in bfloat16 under
autocast (on CUDA where there is one): the predictions of a batch in inference mode, one training
step of SGD in training mode (each tensor's change), and a short run's losses, step by step. The
test writes a folder (spec.json, and each array as raw little-endian values, <name>.bin) and runs

    python tests/zoo/python/zoo.py <folder>

which writes into it initial.safetensors (the starting weights, float32), step-<run>.safetensors
(each tensor's change in the training step, in float64), with `onnx` model.onnx (the model in
inference mode, as PyTorch's exporter writes it) and results.json: { versions, runs: [{ name,
predictions, step: { loss, inferenceLoss (the step's batch's loss in inference mode), file },
losses }] }.

spec.json: { model ("module.function"), options (the function's), seed, inputs ("images": channels
last, made channels first here; "tokens": as they are), arrays ({ name: { dtype, shape } }), predict: { x }, step: { x, y,
learningRate }, run: { x, y, batch, optimizer: { name: "sgd" | "adamw", ..., schedule? } }, loss
("crossEntropy"), precisions (those the test compares in: the runs of others are left out) }.

A batch normalization keeps the batch's variance in its moving average in GradWeaver (Keras's),
the unbiased one in PyTorch: each step's change of a running_var is written as GradWeaver's would
be, from the count of values the layer normalized (the plan's "Where it stands").
"""

import copy
import importlib
import json
import math
import os
import sys

import numpy
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DTYPES = {"float32": numpy.float32, "float64": numpy.float64, "int32": numpy.int32}


def array(folder, spec, name):
    info = spec["arrays"][name]
    values = numpy.fromfile(os.path.join(folder, name + ".bin"), dtype=DTYPES[info["dtype"]])
    return torch.from_numpy(values.reshape(info["shape"]))


def model_inputs(spec, x, dtype, device):
    if spec["inputs"] == "images":
        x = x.permute(0, 3, 1, 2)
    return x.contiguous().to(device=device, dtype=dtype if x.is_floating_point() else x.dtype)


def inputs_of(folder, spec, names, dtype, device, rows=slice(None)):
    """The model's inputs: the arrays `names` (one name, or a list of them, one per input), their
    samples `rows`."""
    return [model_inputs(spec, array(folder, spec, name)[rows], dtype, device) for name in (names if isinstance(names, list) else [names])]


def loss_of(spec, scores, y):
    # A 16-bit model's scores in float32, as autocast takes them to a loss; float64's as they are.
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    if spec["loss"] == "crossEntropy":
        return F.cross_entropy(scores, y.long())
    raise ValueError("unknown loss " + spec["loss"])


def cosine_rate(schedule, step):
    """GradWeaver's CosineDecay (as Keras's): a line from initialLearningRate to warmupTarget over
    warmupSteps, then half a cosine from it down to alpha of it over decaySteps."""
    initial, decay, alpha = schedule["initialLearningRate"], schedule["decaySteps"], schedule.get("alpha", 0)
    target, warmup = schedule.get("warmupTarget"), schedule.get("warmupSteps", 0)
    cosine = lambda rate, done: rate * ((1 - alpha) * 0.5 * (1 + math.cos(math.pi * done)) + alpha)
    if target is None:
        return cosine(initial, min(step, decay) / decay)
    at = min(step, warmup + decay)
    return (target - initial) * (at / warmup) + initial if at < warmup else cosine(target, (at - warmup) / decay)


def optimizer_of(settings, parameters):
    """The optimizer of `settings`, and its scheduler, or None: a `schedule` (cosine) in place of a
    learning rate, as GradWeaver's takes one."""
    schedule = settings.get("schedule")
    rate = 1.0 if schedule else settings["learningRate"]
    if settings["name"] == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=rate, momentum=settings.get("momentum", 0))
    elif settings["name"] == "adamw":
        betas = (settings.get("beta1", 0.9), settings.get("beta2", 0.999))
        optimizer = torch.optim.AdamW(parameters, lr=rate, betas=betas, eps=settings["epsilon"], weight_decay=settings["weightDecay"])
    else:
        raise ValueError("unknown optimizer " + settings["name"])
    return optimizer, (torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_rate(schedule, step)) if schedule else None)


def runs_here(precisions):
    """Each run: (name, dtype of the weights, dtype of autocast or None, device), of the
    precisions the test compares in. float64-cpu is the reference; the others measure how far
    PyTorch's own runs are from it."""
    runs = [("float64-cpu", torch.float64, None, "cpu"), ("float32-cpu", torch.float32, None, "cpu")]
    if torch.cuda.is_available():
        runs += [("float64-cuda", torch.float64, None, "cuda"), ("float32-cuda", torch.float32, None, "cuda"), ("bfloat16-cuda", torch.float32, torch.bfloat16, "cuda")]
    else:
        # bfloat16 under autocast on the CPU takes ten times as long as on CUDA: only without it.
        runs.append(("bfloat16-cpu", torch.float32, torch.bfloat16, "cpu"))
    return [run for run in runs if run[0] == "float64-cpu" or run[0].split("-")[0] in precisions]


def autocast(device, dtype):
    return torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None)


def norm_counts(model):
    """The values each batch normalization normalizes per channel in a forward pass, by module name."""
    counts = {}
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
            def hook(module, args, name=name):
                counts[name] = args[0].numel() // args[0].shape[1]
            hooks.append(module.register_forward_pre_hook(hook))
    return counts, hooks


def step_changes(model, initial, counts):
    """Each floating tensor's change from `initial`, in float64; a running_var's as GradWeaver's."""
    changes = {}
    state = model.state_dict()
    for key, start in initial.items():
        if not start.is_floating_point():
            continue
        before = start.double()
        after = state[key].detach().double().cpu()
        module = key.rpartition(".")[0]
        if key.endswith(".running_var") and module in counts:
            share = model.get_submodule(module).momentum
            n = counts[module]
            # PyTorch's: (1 - share) before + share * unbiased; GradWeaver's takes the batch's.
            unbiased = (after - (1 - share) * before) / share
            after = (1 - share) * before + share * unbiased * (n - 1) / n
        changes[key] = (after - before).contiguous()
    return changes


def compare(folder, spec, start, name, dtype, cast, device):
    model = copy.deepcopy(start).to(device=device, dtype=dtype)
    model.eval()
    x = inputs_of(folder, spec, spec["step"]["x"], dtype, device)
    y = array(folder, spec, spec["step"]["y"]).to(device)
    with torch.no_grad(), autocast(device, cast):
        predictions = model(*inputs_of(folder, spec, spec["predict"]["x"], dtype, device))
        # The loss of the step's batch in inference mode: what a model imported from ONNX trains from.
        inference_loss = loss_of(spec, model(*x), y).item()
    predictions = predictions.double().cpu().flatten().tolist()

    initial = {key: value.detach().clone().cpu() for key, value in start.state_dict().items()}
    model.train()
    counts, hooks = norm_counts(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=spec["step"]["learningRate"])
    optimizer.zero_grad()
    with autocast(device, cast):
        scores = model(*x)
    loss = loss_of(spec, scores, y)
    loss.backward()
    optimizer.step()
    for hook in hooks:
        hook.remove()
    file = "step-" + name + ".safetensors"
    save_file(step_changes(model, initial, counts), os.path.join(folder, file))
    step = {"loss": loss.item(), "inferenceLoss": inference_loss, "file": file}

    model = copy.deepcopy(start).to(device=device, dtype=dtype)
    model.train()
    run = spec["run"]
    optimizer, scheduler = optimizer_of(run["optimizer"], model.parameters())
    ys = array(folder, spec, run["y"])
    losses = []
    for begin in range(0, ys.shape[0], run["batch"]):
        x = inputs_of(folder, spec, run["x"], dtype, device, slice(begin, begin + run["batch"]))
        y = ys[begin:begin + run["batch"]].to(device)
        optimizer.zero_grad()
        with autocast(device, cast):
            scores = model(*x)
        loss = loss_of(spec, scores, y)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
    return {"name": name, "predictions": predictions, "step": step, "losses": losses}


def export_onnx(folder, spec, start):
    """The model in inference mode as PyTorch's current exporter writes it (dynamo, one file, the
    batch a dimension of its own): model.onnx, for gw.model.import()."""
    model = copy.deepcopy(start).eval()
    [example] = inputs_of(folder, spec, spec["predict"]["x"], torch.float32, "cpu", slice(0, 2))
    batch = torch.export.Dim("batch")
    torch.onnx.export(model, (example,), os.path.join(folder, "model.onnx"), dynamo=True, input_names=["x"], dynamic_shapes={"x": {0: batch}}, external_data=False, verbose=False)


def main(folder):
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as file:
        spec = json.load(file)
    # The arithmetic of GradWeaver's backends: no TF32, and no algorithm chosen by its speed.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    module, function = spec["model"].rsplit(".", 1)
    torch.manual_seed(spec["seed"])
    start = getattr(importlib.import_module(module), function)(spec["options"])
    save_file({key: value.contiguous() for key, value in start.state_dict().items()}, os.path.join(folder, "initial.safetensors"))
    if spec.get("onnx"):
        export_onnx(folder, spec, start)
    runs = [compare(folder, spec, start, *run) for run in runs_here(spec["precisions"])]
    versions = {"torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as file:
        json.dump({"versions": versions, "runs": runs}, file)


if __name__ == "__main__":
    main(sys.argv[1])
