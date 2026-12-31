"""MobileNetV3-Small fine-tuned in PyTorch, as zoo-fine-tuning.mjs times it in GradWeaver (step 4 of
docs/plans/done/2026-12-31-nested-models.md): torchvision's network with its published ImageNet
weights, cut before its classifier (its features and pooling, flattened) under a new nn.Linear of
`classes` scores, in inference mode (eval()), on made-up images of `size` x `size` (as
zoo_reference.py makes them): a training step with the network frozen (requires_grad False, the new
layer alone trained), one with the whole of it trained, and a prediction, timed as zoo_reference.py
times its networks. float32 without TF32; bfloat16 under autocast, the weights in float32. And the
network as PyTorch's exporter writes it to ONNX, for GradWeaver's side to import:

    python tests/bench/zoo/zoo_fine_tuning_reference.py export <weights.pth> <size> <folder>
    python tests/bench/zoo/zoo_fine_tuning_reference.py time <spec.json>

`export` writes model.onnx (its batch normalizations folded into the convolutions, the exporter's
default) and model-unfolded.onnx (optimize=False, which keeps them apart) into the folder.
spec.json: { weights, classes, size, batch, cpuBatch, rates ({ frozen, whole }: SGD's { learningRate,
momentum }), cases ([{ device: "cuda" | "cpu", precision: "float32" | "bfloat16" }]), threads,
steps, runs }. `time` prints a line of JSON per case: {
framework, version, device, precision, batch, frozen, whole, prediction } (ms), or { ..., error }.
"""

import json
import sys
import time

import torch
import torch.nn.functional as F
import torchvision


def network_of(weights):
    network = torchvision.models.mobilenet_v3_small(dropout=0.0)
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return network.eval()


def export(weights, size, folder):
    network = network_of(weights)
    example = torch.randn(2, 3, size, size)
    batch = torch.export.Dim("batch")
    for name, optimize in (("model.onnx", True), ("model-unfolded.onnx", False)):
        torch.onnx.export(network, (example,), f"{folder}/{name}", dynamo=True, optimize=optimize, input_names=["x"], dynamic_shapes={"x": {0: batch}}, external_data=False, verbose=False)


class FineTuned(torch.nn.Module):
    """The network's features and pooling, flattened, under a new last layer of `classes` scores."""

    def __init__(self, network, classes):
        super().__init__()
        self.features = network.features
        self.avgpool = network.avgpool
        self.head = torch.nn.Linear(network.classifier[0].in_features, classes)

    def forward(self, images):
        return self.head(torch.flatten(self.avgpool(self.features(images)), 1))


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


def measure(spec, device, precision):
    torch.manual_seed(0)
    model = FineTuned(network_of(spec["weights"]), spec["classes"]).to(device).eval()
    batch = spec["batch"] if device == "cuda" else spec["cpuBatch"]
    size = spec["size"]
    count = batch * size * size * 3
    x = torch.sin(torch.arange(count, dtype=torch.float32) * 0.37).reshape(batch, size, size, 3).permute(0, 3, 1, 2).contiguous().to(device)
    y = (torch.arange(batch) % spec["classes"]).to(device)
    cast = lambda: torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=precision == "bfloat16")
    result = {"batch": batch}
    for mode in ("frozen", "whole"):
        for parameter in [*model.features.parameters(), *model.avgpool.parameters()]:
            parameter.requires_grad_(mode == "whole")
        rate = spec["rates"][mode]
        optimizer = torch.optim.SGD([parameter for parameter in model.parameters() if parameter.requires_grad], lr=rate["learningRate"], momentum=rate["momentum"])

        def step():
            optimizer.zero_grad()
            with cast():
                scores = model(x)
            F.cross_entropy(scores.float(), y).backward()
            optimizer.step()

        def steps_in_a_row():
            for _ in range(spec["steps"]):
                step()

        warmed(step, device)
        result[mode] = min(timed(steps_in_a_row, device) / spec["steps"] for _ in range(spec["runs"]))

    def predict():
        with torch.no_grad(), cast():
            model(x)

    def twenty_predictions():
        for _ in range(20):
            predict()
            if device == "cuda":
                torch.cuda.synchronize()

    warmed(predict, device)
    result["prediction"] = min(timed(twenty_predictions, device) / 20 for _ in range(3))
    return result


def main(path):
    with open(path, encoding="utf-8") as file:
        spec = json.load(file)
    torch.set_num_threads(spec["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    for case in spec["cases"]:
        device, precision = case["device"], case["precision"]
        row = {"framework": "pytorch", "version": torch.__version__, "device": device, "precision": precision}
        if device == "cuda" and not torch.cuda.is_available():
            row["error"] = "no CUDA here"
        else:
            try:
                row.update(measure(spec, device, precision))
            except Exception as error:  # a case one framework cannot run is reported, not fatal
                row["error"] = f"{type(error).__name__}: {error}"
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        main(sys.argv[2])
