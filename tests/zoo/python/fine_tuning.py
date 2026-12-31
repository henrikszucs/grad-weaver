"""The PyTorch side of the zoo's fine-tuning (tests/zoo/fine-tuning.test.js; step 4 of
docs/plans/done/2026-12-31-nested-models.md): torchvision's MobileNetV3-Small with its published
ImageNet weights, exported to ONNX as PyTorch's exporter writes it, for GradWeaver to import and
nest (model.onnx, its batch normalizations folded into the convolutions, and model-unfolded.onnx,
with optimize=False, which keeps them apart: zoo.py's export_onnx()); its features and pooling, the
network cut before its classifier, under a new nn.Linear of `classes` scores (seeded); and two runs
on the run's batches, each with its optimizer, in each precision the test compares in (runs_here()):
`frozen`, the network's weights fixed (requires_grad False) and only the new layer trained, and
`whole`, every weight trained; the network in inference mode in both (eval(): its batch
normalizations' averages as they are, as the Nested layer's inference pass has them). The test
writes a folder (spec.json, and each array as raw little-endian values, as zoo.py's) and runs

    python tests/zoo/python/fine_tuning.py <folder>

which writes into it model.onnx, model-unfolded.onnx, head.safetensors (the new layer's starting
weight [classes, features] and bias, float32), <mode>-<run>.safetensors (each trained tensor's
change over the run, float64, by its key: "features.0.0.weight", "head.weight") and results.json:
{ versions, onnx: { normalizations, folded, kept }, runs: [{ name, frozen: { losses, file }, whole:
{ losses, file } }] }, each run's losses step by step, each before its step (null where one is not
finite: a run that diverged).

spec.json: { weights (torchvision's .pth), classes, seed, inputs ("images"), loss ("crossEntropy"),
arrays, run: { x, y, batch }, optimizers: { frozen, whole } (each { name: "sgd", learningRate,
momentum }: the whole network takes a gentler rate), precisions }.
"""

import copy
import json
import math
import os
import sys

import torch
import torchvision
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zoo import autocast, classes_of, export_onnx, inputs_of, loss_of, optimizer_of, runs_here  # noqa: E402


class FineTuned(torch.nn.Module):
    """The network's features and pooling, flattened, under a new last layer `head`."""

    def __init__(self, network, head):
        super().__init__()
        self.features = network.features
        self.avgpool = network.avgpool
        self.head = head

    def forward(self, images):
        return self.head(torch.flatten(self.avgpool(self.features(images)), 1))


def fine_tuned(folder, spec, start, mode, dtype, cast, device):
    """A run of `mode` ("frozen" or "whole"): its losses, and each trained tensor's change."""
    model = copy.deepcopy(start).to(device=device, dtype=dtype).eval()
    if mode == "frozen":
        for parameter in [*model.features.parameters(), *model.avgpool.parameters()]:
            parameter.requires_grad_(False)
    trained = {key for key, parameter in model.named_parameters() if parameter.requires_grad}
    initial = {key: value.detach().double().cpu().clone() for key, value in model.state_dict().items()}
    run = spec["run"]
    optimizer, _ = optimizer_of(spec["optimizers"][mode], [parameter for parameter in model.parameters() if parameter.requires_grad])
    ys = classes_of(folder, spec, run["y"])
    losses = []
    for begin in range(0, ys.shape[0], run["batch"]):
        [x] = inputs_of(folder, spec, run["x"], dtype, device, slice(begin, begin + run["batch"]))
        y = ys[begin:begin + run["batch"]].to(device)
        optimizer.zero_grad()
        with autocast(device, cast):
            scores = model(x)
        loss = loss_of(spec, scores, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item() if math.isfinite(loss.item()) else None)
    state = model.state_dict()
    changes = {key: (state[key].detach().double().cpu() - initial[key]).contiguous() for key in sorted(trained)}
    unchanged = all(torch.equal(state[key].detach().double().cpu(), initial[key]) for key in initial if key not in trained)
    if not unchanged:
        raise RuntimeError(f"a tensor that does not train changed in the {mode} run")
    return losses, changes


def main(folder):
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as file:
        spec = json.load(file)
    # The arithmetic of GradWeaver's backends, as zoo.py's main().
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    network = torchvision.models.mobilenet_v3_small(dropout=0.0)
    network.load_state_dict(torch.load(spec["weights"], map_location="cpu", weights_only=True))
    # The whole ImageNet network, as a file to import: GradWeaver's side cuts it.
    exported = export_onnx(folder, {**spec, "predict": {"x": spec["run"]["x"]}}, network)
    torch.manual_seed(spec["seed"])
    head = torch.nn.Linear(network.classifier[0].in_features, spec["classes"])
    save_file({"weight": head.weight.detach().contiguous(), "bias": head.bias.detach().contiguous()}, os.path.join(folder, "head.safetensors"))
    start = FineTuned(network, head)
    runs = []
    for name, dtype, cast, device in runs_here(spec["precisions"]):
        result = {"name": name}
        for mode in ("frozen", "whole"):
            losses, changes = fine_tuned(folder, spec, start, mode, dtype, cast, device)
            file = f"{mode}-{name}.safetensors"
            save_file(changes, os.path.join(folder, file))
            result[mode] = {"losses": losses, "file": file}
        runs.append(result)
    versions = {"torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as file:
        json.dump({"versions": versions, "onnx": exported, "runs": runs}, file)


if __name__ == "__main__":
    main(sys.argv[1])
