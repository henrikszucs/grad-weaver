"""The PyTorch side of a model of the zoo (tests/zoo/; docs/plans/done/2026-12-20-model-zoo.md): the
model as PyTorch's own implementation builds it (a function of a module of this folder: vision.py
for torchvision's), its starting weights, and what the zoo compares with GradWeaver's, each in
float64 (the reference), in float32 on the CPU and on CUDA (TF32 off), and in bfloat16 under
autocast, and where the test asks, in float16 under autocast with GradScaler (each on CUDA where
there is one): the predictions of a batch in inference mode, one training step of SGD in training
mode (each tensor's change), and a short run's losses, step by step. The
test writes a folder (spec.json, and each array as raw little-endian values, <name>.bin) and runs

    python tests/zoo/python/zoo.py <folder>

which writes into it initial.safetensors (the starting weights, float32), predictions-<run>.bin
(the predictions, float64 values one after another), step-<run>.safetensors (each tensor's change
in the training step, in float64), with `onnx` model.onnx (the model in inference mode, as
PyTorch's exporter writes it by default, its batch normalizations folded into the convolutions)
and model-unfolded.onnx (exported with optimize=False, which keeps them apart), with
predict.gradient gradient-<run>.bin (the gradient of the predictions' scores with respect to the
images, gradients.py, float64 values channels last), and results.json:
{ versions, runs: [{ name, predictions (the file), gradient (the file, with predict.gradient), step: { loss, inferenceLoss (the step's batch's
loss in inference mode), file }, losses, skipped (of float16: the steps GradScaler skipped, { step,
run }), fineTuning (with `onnx`, of the float64 and float32
runs: the losses of `rounds` steps of SGD at `learningRate` on the step's batch in inference mode,
as a model imported from ONNX trains), written, decoded }], text, onnx: { normalizations (the
model's BatchNorm modules), folded and kept (the BatchNormalization nodes of model.onnx and of
model-unfolded.onnx) }, and of a beam search the reference's candidates }.

spec.json: { model ("module.function"), options (the function's), seed, inputs ("images": channels
last, made channels first here; "images-and-steps": those and timesteps; "tokens" and "series": as
they are), arrays ({ name: { dtype, shape } }),
predict: { x, gradient (true: the images' gradient too) }, step: { x, y, learningRate }, run: { x, y, batch, optimizer: { name: "sgd" |
"adamw", ..., schedule? }, epochs (of its batches, 1 by default) } (a y of several names: the first is the classes, the others the
targets the port's other losses take, which the loss here makes from them), loss ("crossEntropy":
of each sample's classes, or of each step's of a sequence, or each pixel's; "crossEntropyDice":
that and the Dice loss of the probabilities, added; "meanSquaredError" and "huber" (delta): of
the values y holds),
ignoreClass (a class that counts no loss, as PyTorch's ignore_index), labelSmoothing (of the
cross-entropy), onnx (false, or the ONNX path's fine-tuning: { learningRate, rounds }), precisions (those the test compares in: the runs of others are left out), changes (the
step's changes written: { keys, a regular expression of the keys, and rows, { key: the first rows
written of that tensor } }; all by default), generate ({ x, the prompt [1, steps], or a list of
the model's inputs of which the prompt is the one at `input` (a translator's source and target),
and length }: a language model's `written`, the tokens its write() gives after the prompt, given
the other inputs before the prompt and the length after; `text`, the prompt and the reference's
tokens written; and `decoded`, the scores of a forward pass along that text after the prompt, a
row per token, in decoded-<run>.bin as the predictions, which the decoding pass gives a step at a
time), and with `beams` and `stop` (a token or a list of them) also a beam search's (beams.py):
`searched`, the tokens it writes, `searchedAlong`, the sums of log-probabilities along the
reference's finished candidates, and of the reference its `trace` and `candidates` }.

A batch normalization's running_var is compared as PyTorch keeps it: the ports' take the batch's
unbiased variance too (movingVariance "unbiased").
"""

import copy
import importlib
import json
import math
import os
import re
import sys

import numpy
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from beams import searched_by  # noqa: E402
from gradients import input_gradient  # noqa: E402

DTYPES = {"float32": numpy.float32, "float64": numpy.float64, "int32": numpy.int32}


def array(folder, spec, name):
    info = spec["arrays"][name]
    values = numpy.fromfile(os.path.join(folder, name + ".bin"), dtype=DTYPES[info["dtype"]])
    return torch.from_numpy(values.reshape(info["shape"]))


def classes_of(folder, spec, names, rows=slice(None)):
    """The classes, an array of `names` (one name, or a list whose first it is), its samples `rows`."""
    return array(folder, spec, names[0] if isinstance(names, list) else names)[rows]


def model_inputs(spec, x, dtype, device):
    # Images channels last made channels first: of "images-and-steps", the images (4 axes) alone.
    if spec["inputs"] == "images" or (spec["inputs"] == "images-and-steps" and x.dim() == 4):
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
    if spec["loss"] == "meanSquaredError":
        return F.mse_loss(scores, y.to(scores.dtype))
    if spec["loss"] == "huber":
        return F.huber_loss(scores, y.to(scores.dtype), delta=spec.get("delta", 1.0))
    # The classes on the last axis: a sequence's steps (an image's pixels) are samples.
    entropy = F.cross_entropy(scores.flatten(0, -2), y.long().flatten(), ignore_index=spec.get("ignoreClass", -100), label_smoothing=spec.get("labelSmoothing", 0.0))
    if spec["loss"] == "crossEntropy":
        return entropy
    if spec["loss"] == "crossEntropyDice":
        # As gw.losses.Dice (Keras's): 1 - 2 Σ y ŷ / (Σ y + Σ ŷ + 1e-7) over each sample's values,
        # the mean over the batch.
        probabilities = scores.softmax(dim=-1)
        truth = F.one_hot(y.long(), scores.shape[-1]).to(probabilities.dtype)
        axes = tuple(range(1, scores.dim()))
        dice = 1 - 2 * (truth * probabilities).sum(axes) / (truth.sum(axes) + probabilities.sum(axes) + 1e-7)
        return entropy + dice.mean()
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
    learning rate, as GradWeaver's takes one. What the settings leave out is torch.optim's default,
    which GradWeaver's optimizers of form "pytorch" take too."""
    schedule = settings.get("schedule")
    rate = 1.0 if schedule else settings["learningRate"]
    if settings["name"] == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=rate, momentum=settings.get("momentum", 0))
    elif settings["name"] == "adamw":
        betas = (settings.get("beta1", 0.9), settings.get("beta2", 0.999))
        given = {"eps": settings.get("epsilon"), "weight_decay": settings.get("weightDecay")}
        optimizer = torch.optim.AdamW(parameters, lr=rate, betas=betas, **{name: value for name, value in given.items() if value is not None})
    else:
        raise ValueError("unknown optimizer " + settings["name"])
    return optimizer, (torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_rate(schedule, step)) if schedule else None)


def runs_here(precisions):
    """Each run: (name, dtype of the weights, dtype of autocast or None, device), of the
    precisions the test compares in. float64-cpu is the reference; the others measure how far
    PyTorch's own runs are from it."""
    runs = [("float64-cpu", torch.float64, None, "cpu"), ("float32-cpu", torch.float32, None, "cpu")]
    if torch.cuda.is_available():
        runs += [("float64-cuda", torch.float64, None, "cuda"), ("float32-cuda", torch.float32, None, "cuda"), ("bfloat16-cuda", torch.float32, torch.bfloat16, "cuda"), ("float16-cuda", torch.float32, torch.float16, "cuda")]
    else:
        # 16-bit autocast on the CPU takes ten times as long as on CUDA: only without it.
        runs += [("bfloat16-cpu", torch.float32, torch.bfloat16, "cpu"), ("float16-cpu", torch.float32, torch.float16, "cpu")]
    return [run for run in runs if run[0] == "float64-cpu" or run[0].split("-")[0] in precisions]


def autocast(device, dtype):
    return torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None)


def scaler_of(device, dtype):
    """GradScaler with its defaults where autocast is float16, as PyTorch's recipe for float16
    trains; else one that is off, whose scale(), step() and update() are the plain backward and
    step."""
    return torch.amp.GradScaler(device, enabled=dtype == torch.float16)


def skipped_by(scaler):
    """The steps a scaler skipped: each halved its scale, which no run here is long enough to
    double (2,000 steps)."""
    return round(math.log2(65536 / scaler.get_scale())) if scaler.is_enabled() else None


def step_changes(model, initial, chosen):
    """Each floating tensor's change from `initial`, in float64. `chosen`: the spec's
    `changes`, which tensors (and of which only the first rows)."""
    changes = {}
    state = model.state_dict()
    keys, rows = re.compile(chosen.get("keys", "")), chosen.get("rows", {})
    for key, start in initial.items():
        if not start.is_floating_point() or not keys.search(key):
            continue
        before = start.double()
        after = state[key].detach().double().cpu()
        changes[key] = (after - before)[:rows.get(key)].contiguous()
    return changes


def compare(folder, spec, start, name, dtype, cast, device, reference):
    """A run's results; `reference` the reference's (None for the reference itself): the others'
    scores along a text and a beam search's candidates are along its."""
    text = reference.get("text") if reference else None
    model = copy.deepcopy(start).to(device=device, dtype=dtype)
    model.eval()
    x = inputs_of(folder, spec, spec["step"]["x"], dtype, device)
    y = classes_of(folder, spec, spec["step"]["y"]).to(device)
    with torch.no_grad(), autocast(device, cast):
        predictions = model(*inputs_of(folder, spec, spec["predict"]["x"], dtype, device))
        # The loss of the step's batch in inference mode: what a model imported from ONNX trains from.
        inference_loss = loss_of(spec, model(*x), y).item()
        if spec.get("generate"):
            given = inputs_of(folder, spec, spec["generate"]["x"], dtype, device)
            at = spec["generate"].get("input", 0)
            prompt = given[at]
            written = model.write(*given, spec["generate"]["length"]).cpu().tolist()
            text = text if text is not None else prompt[0].tolist() + written
            along = [torch.tensor([text], device=device) if index == at else each for index, each in enumerate(given)]
            decoded = model(*along)[0, prompt.shape[1] - 1:len(text) - 1]
            searched = searched_by(model, given, at, spec["generate"], reference) if spec["generate"].get("beams") else {}
    file = "predictions-" + name + ".bin"
    predictions.double().cpu().contiguous().numpy().tofile(os.path.join(folder, file))
    predictions = file
    gradient = None
    if spec["predict"].get("gradient"):
        images = inputs_of(folder, spec, spec["predict"]["x"], dtype, device)[0]
        gradient = "gradient-" + name + ".bin"
        input_gradient(model, images, autocast(device, cast)).double().cpu().contiguous().numpy().tofile(os.path.join(folder, gradient))

    initial = {key: value.detach().clone().cpu() for key, value in start.state_dict().items()}
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=spec["step"]["learningRate"])
    scaler = scaler_of(device, cast)
    optimizer.zero_grad()
    with autocast(device, cast):
        scores = model(*x)
    loss = loss_of(spec, scores, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    file = "step-" + name + ".safetensors"
    save_file(step_changes(model, initial, spec.get("changes", {})), os.path.join(folder, file))
    step = {"loss": loss.item(), "inferenceLoss": inference_loss, "file": file}
    skipped = {"step": skipped_by(scaler)}

    model = copy.deepcopy(start).to(device=device, dtype=dtype)
    model.train()
    run = spec["run"]
    optimizer, scheduler = optimizer_of(run["optimizer"], model.parameters())
    scaler = scaler_of(device, cast)
    ys = classes_of(folder, spec, run["y"])
    losses = []
    # Its batches, over `epochs` epochs (1 by default; a graph's run takes the one sample, its graph, again).
    for begin in [begin for _ in range(run.get("epochs", 1)) for begin in range(0, ys.shape[0], run["batch"])]:
        x = inputs_of(folder, spec, run["x"], dtype, device, slice(begin, begin + run["batch"]))
        y = ys[begin:begin + run["batch"]].to(device)
        optimizer.zero_grad()
        with autocast(device, cast):
            scores = model(*x)
        loss = loss_of(spec, scores, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
    skipped["run"] = skipped_by(scaler)
    result = {"name": name, "predictions": predictions, "step": step, "losses": losses, "skipped": skipped}
    if gradient is not None:
        result["gradient"] = gradient
    if spec.get("onnx") and cast is None:
        result["fineTuning"] = fine_tuning(folder, spec, start, dtype, device)
    if spec.get("generate"):
        result["decoded"] = "decoded-" + name + ".bin"
        decoded.double().cpu().contiguous().numpy().tofile(os.path.join(folder, result["decoded"]))
        result.update(written=written, text=text, **searched)
    return result


def fine_tuning(folder, spec, start, dtype, device):
    """The losses of fine-tuning in inference mode, as a model imported from ONNX trains (its batch
    normalizations' averages as they are, no dropout): SGD at the ONNX path's rate on the step's
    batch, `rounds` times, each loss before its step."""
    model = copy.deepcopy(start).to(device=device, dtype=dtype).eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=spec["onnx"]["learningRate"])
    x = inputs_of(folder, spec, spec["step"]["x"], dtype, device)
    y = classes_of(folder, spec, spec["step"]["y"]).to(device)
    losses = []
    for _ in range(spec["onnx"]["rounds"]):
        optimizer.zero_grad()
        loss = loss_of(spec, model(*x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def export_onnx(folder, spec, start):
    """The model in inference mode as PyTorch's current exporter writes it (dynamo, one file, the
    batch a dimension of its own), for gw.model.import(): model.onnx by default, which folds each
    batch normalization into the convolution before it (the exporter's optimization), and
    model-unfolded.onnx with optimize=False, which keeps them apart. Gives the model's BatchNorm
    modules and each file's BatchNormalization nodes: { normalizations, folded, kept }."""
    import onnx

    model = copy.deepcopy(start).eval()
    [example] = inputs_of(folder, spec, spec["predict"]["x"], torch.float32, "cpu", slice(0, 2))
    batch = torch.export.Dim("batch")
    counts = {"normalizations": sum(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())}
    for file, optimize, count in (("model.onnx", True, "folded"), ("model-unfolded.onnx", False, "kept")):
        path = os.path.join(folder, file)
        torch.onnx.export(model, (example,), path, dynamo=True, optimize=optimize, input_names=["x"], dynamic_shapes={"x": {0: batch}}, external_data=False, verbose=False)
        counts[count] = sum(node.op_type == "BatchNormalization" for node in onnx.load(path).graph.node)
    return counts


def main(folder):
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as file:
        spec = json.load(file)
    # The arithmetic of GradWeaver's backends: no TF32, and no algorithm chosen by its speed.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # The same sums from one run to the next, since PyTorch's runs are the yardstick: index_add_
    # on CUDA sums by atomics in any order (the graph networks' distances in bfloat16 moved by ten
    # times between runs, failing one now and then), and in a fixed order with this. An op with no
    # such way runs as before and warns on stderr, which a run that succeeds does not show.
    torch.use_deterministic_algorithms(True, warn_only=True)
    module, function = spec["model"].rsplit(".", 1)
    torch.manual_seed(spec["seed"])
    start = getattr(importlib.import_module(module), function)(spec["options"])
    save_file({key: value.contiguous() for key, value in start.state_dict().items()}, os.path.join(folder, "initial.safetensors"))
    exported = export_onnx(folder, spec, start) if spec.get("onnx") else None
    # The reference runs first: the others' scores along a text are along its.
    runs = []
    for run in runs_here(spec["precisions"]):
        runs.append(compare(folder, spec, start, *run, runs[0] if runs else None))
    versions = {"torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as file:
        json.dump({"versions": versions, "runs": runs, "text": runs[0].get("text"), "candidates": runs[0].get("candidates"), "onnx": exported}, file)


if __name__ == "__main__":
    main(sys.argv[1])
