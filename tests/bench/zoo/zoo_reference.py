"""The zoo's networks in PyTorch (docs/plans/done/2026-12-20-model-zoo.md, step 2), as zoo.mjs asks:
each the model that the zoo's tests compare with (tests/zoo/python/: torchvision's), on made-up
samples of the batch zoo.mjs takes, timed as zoo.mjs times GradWeaver: a training step as the
mean of `steps` steps in a row (the GPU waited for at their end), the least of `runs`; a
prediction as the mean of 20, each waited for, the least of three; each after 3 s of warm-up, so
that the GPU has reached its clocks. float32 without TF32 (the arithmetic of GradWeaver's
backends); bfloat16 under autocast, the weights in float32. cuDNN chooses its algorithms by trying
them (cudnn.benchmark), as training scripts of fixed shapes do. The batch stays on the device.

    python tests/bench/zoo/zoo_reference.py <spec.json>

spec.json: { networks: [{ name, batch, cpuBatch, pytorch: { model, options, inputs ("images",
"segmentation", "images-and-steps", "tokens", "text", "pairs", "series", "graph", "table",
"ratings", "transitions" or "states"), shape, steps,
features,
nodes, numbers, vocabularies, users, items, padding, vocabulary, classes,
loss (cross-entropy, "crossEntropyDice": with the Dice loss added, or "meanSquaredError"),
optimizer } }], cases ([{ device:
"cuda" | "cpu", precision: "float32" | "bfloat16" }]),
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
    """Made-up inputs of `batch` samples and their classes, as zoo.mjs's networks make them: images
    (from a sine, channels first), and for a segmentation a class of each pixel (a pattern); token
    ids (a pattern, the last `padding` of each row 0) and their types; or a text's token ids (the
    pattern), whose classes are the same moved by one."""
    classes = torch.arange(batch) % spec.get("classes", 1)
    rows = torch.arange(batch, dtype=torch.int64)
    if spec["inputs"] == "table":
        # A row's numbers (from a sine) and each category from a pattern, as networks.mjs makes them.
        numbers = torch.sin((rows[:, None] * spec["numbers"] + torch.arange(spec["numbers"])) * 0.37).float()
        return [numbers] + [((rows * 7 + k) % count)[:, None] for k, count in enumerate(spec["vocabularies"])], classes
    if spec["inputs"] in ("transitions", "states"):
        # Made-up states of a cart-pole (and the next, and the transition: action, reward 1, not done).
        state = lambda offset: torch.sin((rows[:, None] * 4 + torch.arange(4) + offset) * 0.37).float() * 0.05
        if spec["inputs"] == "states":
            return [state(0)], torch.zeros(batch, 2)
        transition = torch.stack([(rows % 2).float(), torch.ones(batch), torch.zeros(batch)], dim=1)
        return [state(0), state(1), transition], torch.zeros(batch, 1)
    if spec["inputs"] == "ratings":
        return [((rows * 13) % spec["users"])[:, None], ((rows * 29) % spec["items"])[:, None]], (rows % 5 + 1).float()[:, None]
    if spec["inputs"] == "graph":
        # A graph a sample: its nodes' features, and a class each.
        nodes, features = spec["nodes"], spec["features"]
        values = torch.sin(torch.arange(batch * nodes * features, dtype=torch.float32) * 0.37)
        return [values.reshape(batch, nodes, features)], (torch.arange(batch * nodes) % spec["classes"]).reshape(batch, nodes)
    if spec["inputs"] == "series":
        # A series as the images' values, and a value to forecast.
        values = torch.sin(torch.arange(batch * spec["steps"] * spec["features"], dtype=torch.float32) * 0.37)
        return [values.reshape(batch, spec["steps"], spec["features"])], torch.sin(torch.arange(batch, dtype=torch.float32) * 0.5)[:, None]
    if spec["inputs"] == "images-and-steps":
        # Noisy images (channels first), their timesteps, and the noise to tell (channels last).
        size = math.prod(spec["shape"])
        images = torch.sin(torch.arange(batch * size, dtype=torch.float32) * 0.37).reshape(batch, *spec["shape"])
        return [images.permute(0, 3, 1, 2), ((rows * 37) % 1000).float()[:, None]], torch.cos(images)
    if spec["inputs"] in ("images", "segmentation"):
        size = math.prod(spec["shape"])
        images = torch.sin(torch.arange(batch * size, dtype=torch.float32) * 0.37).reshape(batch, *spec["shape"]).permute(0, 3, 1, 2)
        if spec["inputs"] == "segmentation":
            height, width = spec["shape"][:2]
            pixels = torch.arange(height * width, dtype=torch.int64)
            classes = ((torch.arange(batch, dtype=torch.int64)[:, None] + 7 * pixels) % spec["classes"]).reshape(batch, height, width)
        return [images], classes
    steps, vocabulary = spec["steps"], spec["vocabulary"]
    pattern = lambda at: (at * 7919 + 13) % (vocabulary - 1000) + 1000
    at = (torch.arange(batch, dtype=torch.int64)[:, None] * steps + torch.arange(steps, dtype=torch.int64)).flatten()
    ids = pattern(at).reshape(batch, steps)
    if spec["inputs"] == "text":
        return [ids], pattern(at + 1).reshape(batch, steps)
    if spec["inputs"] == "pairs":
        # A source's and a target's tokens (patterns, no padding), the classes the target's moved by one.
        pair = lambda at, offset: (at * 7919 + offset) % (vocabulary - 3) + 3
        return [pair(at, 13).reshape(batch, steps), pair(at, 29).reshape(batch, steps)], pair(at + 1, 29).reshape(batch, steps)
    ids[:, steps - spec["padding"]:] = 0
    return [ids, torch.zeros_like(ids)], classes


def optimizer_of(settings, parameters):
    if settings["name"] == "sgd":
        return torch.optim.SGD(parameters, lr=settings["learningRate"], momentum=settings.get("momentum", 0))
    if settings["name"] == "adamw":
        betas = (settings.get("beta1", 0.9), settings.get("beta2", 0.999))
        return torch.optim.AdamW(parameters, lr=settings["learningRate"], betas=betas, eps=settings["epsilon"], weight_decay=settings["weightDecay"])
    raise ValueError("unknown optimizer " + settings["name"])


def loss_of(spec, scores, y):
    """The loss of a network's spec: the mean squared error, or cross-entropy with the classes on the
    last axis (a text's steps, an image's pixels, are samples), with the Dice loss added."""
    if spec.get("loss") == "meanSquaredError":
        return F.mse_loss(scores, y)
    if spec.get("loss") == "huber":
        return F.huber_loss(scores, y)
    loss = F.cross_entropy(scores.flatten(0, -2), y.flatten(), label_smoothing=spec.get("labelSmoothing", 0.0))
    if spec.get("loss") == "crossEntropyDice":
        # As gw.losses.Dice: 1 - 2 Σ y ŷ / (Σ y + Σ ŷ + 1e-7) over each sample, the batch's mean.
        probabilities = scores.softmax(dim=-1)
        truth = F.one_hot(y, scores.shape[-1]).to(probabilities.dtype)
        axes = tuple(range(1, scores.dim()))
        loss = loss + (1 - 2 * (truth * probabilities).sum(axes) / (truth.sum(axes) + probabilities.sum(axes) + 1e-7)).mean()
    return loss


def measure(network, device, precision, steps, runs):
    spec = network["pytorch"]
    module, function = spec["model"].rsplit(".", 1)
    torch.manual_seed(0)
    model = getattr(importlib.import_module(module), function)(spec["options"]).to(device)
    batch = network["batch"] if device == "cuda" else network["cpuBatch"]
    inputs, classes = inputs_of(spec, batch)
    x = [tensor.contiguous().to(device) for tensor in inputs]
    y = classes.to(device)
    optimizer = optimizer_of(spec["optimizer"], model.parameters())
    cast = lambda: torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=precision == "bfloat16")

    def step():
        optimizer.zero_grad()
        with cast():
            scores = model(*x)
        loss_of(spec, scores.float(), y).backward()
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
