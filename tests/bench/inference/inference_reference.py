"""Times inference of a benchmark of tests/bench/ in PyTorch, ONNX Runtime and TensorFlow (Keras),
as inference.mjs asks: the models of workloads.mjs (PyTorch's of reference_pytorch.py, Keras's of
reference_tensorflow.py; ONNX Runtime runs PyTorch's, exported to ONNX for each batch size), in
float32 (no TF32 on an NVIDIA GPU). A call is a whole prediction, as a server makes one: the batch
from host memory to the device, the model, and its scores back in host memory. The first calls,
which compile and choose algorithms, are not timed; then the median of `runs` timed passes of
`calls` calls each. inference.mjs writes the benchmark into a folder (spec.json, inputs.bin) and runs

    python tests/bench/inference/inference_reference.py <folder> --framework pytorch|onnxruntime|tensorflow [--devices cpu,gpu] [--threads n]

which prints one line of JSON per device and batch size: { framework, version, device, name,
threads, batch, msPerCall, samplesPerSecond, parameters }, or { framework, device, error }.
ONNX Runtime runs in PyTorch's Python, which exports the models: pip install onnx onnxscript
onnxruntime-gpu (its CUDA provider finds the CUDA libraries that PyTorch brings).
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings

import numpy as np

NAMES = {"pytorch": "PyTorch", "onnxruntime": "ONNX Runtime", "tensorflow": "TensorFlow"}


def emit(line):
    print(json.dumps(line), flush=True)


def load(folder):
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as file:
        spec = json.load(file)
    inputs = np.fromfile(os.path.join(folder, "inputs.bin"), dtype=np.dtype(spec["dtype"]).newbyteorder("<"))
    return spec, inputs.reshape([-1, *spec["shape"]])


def timed(spec, call):
    """The median milliseconds of a call, after the calls and the passes that are not timed: passes
    until two in a row agree within spec["settle"]["tolerance"], at most spec["settle"]["most"]."""
    for _ in range(spec["warmup"]):
        call()

    def one_pass():
        start = time.perf_counter()
        for _ in range(spec["calls"]):
            call()
        return (time.perf_counter() - start) * 1000 / spec["calls"]

    settle = spec.get("settle", {"tolerance": 0.05, "most": 0})
    last = one_pass()
    for _ in range(settle["most"]):
        following = one_pass()
        if abs(following - last) <= settle["tolerance"] * last:
            break
        last = following
    times = []
    for _ in range(spec["runs"]):
        start = time.perf_counter()
        for _ in range(spec["calls"]):
            call()
        times.append((time.perf_counter() - start) * 1000 / spec["calls"])
    return float(np.median(times))


def batches(spec, inputs, prepare):
    """Each batch size's inputs, made ready for the framework by `prepare` (not timed)."""
    return [(batch, prepare(np.ascontiguousarray(inputs[:batch]))) for batch in spec["batches"]]


def torch_devices(torch, wanted, threads):
    """CUDA if there is a GPU; the CPU with all of PyTorch's threads and with one, or `threads`."""
    found = []
    if "gpu" in wanted and torch.cuda.is_available():
        found.append(("cuda", None, {"device": "cuda", "name": torch.cuda.get_device_name(0)}))
    if "cpu" in wanted:
        for count in [threads] if threads else [torch.get_num_threads(), 1]:
            found.append(("cpu", count, {"device": "cpu", "threads": count}))
    return found


def run_pytorch(spec, inputs, wanted, threads):
    import torch
    from reference_pytorch import Network, Transformer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    channels_first = spec["benchmark"].get("filters")
    prepare = (lambda x: torch.from_numpy(x.astype(np.int64))) if spec["kind"] == "tokens" else (lambda x: torch.from_numpy(x.transpose(0, 3, 1, 2).copy() if channels_first else x))
    for device, count, describe in torch_devices(torch, wanted, threads):
        if count:
            torch.set_num_threads(count)
        torch.manual_seed(0)
        model = (Transformer if spec["kind"] == "tokens" else Network)(spec).to(device).eval()
        parameters = sum(parameter.numel() for parameter in model.parameters())
        for batch, x in batches(spec, inputs, prepare):
            def call():
                with torch.inference_mode():
                    return model(x.to(device)).cpu()
            yield {"version": torch.__version__, **describe, "batch": batch, "ms": timed(spec, call), "parameters": parameters}


def run_onnxruntime(spec, inputs, wanted, threads):
    import torch
    import onnxruntime as ort
    from reference_pytorch import Network, Transformer
    warnings.filterwarnings("ignore")
    logging.getLogger("torch").setLevel(logging.ERROR)
    ort.set_default_logger_severity(3)
    torch.manual_seed(0)
    model = (Transformer if spec["kind"] == "tokens" else Network)(spec).eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    channels_first = spec["benchmark"].get("filters")
    prepare = (lambda x: x.astype(np.int64)) if spec["kind"] == "tokens" else (lambda x: x.transpose(0, 3, 1, 2).copy() if channels_first else x)
    # One model of fixed shapes for each batch size, as GradWeaver compiles one for each.
    exported = {batch: torch.onnx.export(model, (torch.from_numpy(x),), dynamo=True, verbose=False).model_proto.SerializeToString() for batch, x in batches(spec, inputs, prepare)}
    found = []
    if "gpu" in wanted and "CUDAExecutionProvider" in ort.get_available_providers():
        found.append((["CUDAExecutionProvider"], None, {"device": "cuda", "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))
    if "cpu" in wanted:
        for count in [threads] if threads else [torch.get_num_threads(), 1]:
            found.append((["CPUExecutionProvider"], count, {"device": "cpu", "threads": count}))
    for providers, count, describe in found:
        for batch, x in batches(spec, inputs, prepare):
            options = ort.SessionOptions()
            if count:
                options.intra_op_num_threads = count
            session = ort.InferenceSession(exported[batch], options, providers=providers)
            if session.get_providers()[0] != providers[0]:
                raise RuntimeError(f"{providers[0]} did not start (it ran on {session.get_providers()[0]})")
            feeds = {session.get_inputs()[0].name: x}
            yield {"version": ort.__version__, **describe, "batch": batch, "ms": timed(spec, lambda: session.run(None, feeds)), "parameters": parameters}


def run_tensorflow(spec, inputs, wanted, threads):
    import reference_tensorflow as reference
    reference.configure(threads)
    tf, keras = reference.tf, reference.keras
    tf.config.experimental.enable_tensor_float_32_execution(False)
    found = reference.devices(wanted, threads)
    if not found:
        raise RuntimeError(reference.missing())
    for device in found:
        keras.utils.set_random_seed(0)
        with tf.device(device["device"]):
            model = (reference.transformer if spec["kind"] == "tokens" else reference.network)(spec)
            for batch, x in batches(spec, inputs, lambda x: x):
                yield {"version": tf.__version__, **device["describe"], "batch": batch, "ms": timed(spec, lambda: model.predict_on_batch(x)), "parameters": model.count_params()}


def main():
    parser = argparse.ArgumentParser(description="Times inference of a benchmark of tests/bench/.")
    parser.add_argument("folder")
    parser.add_argument("--framework", required=True, choices=list(NAMES))
    parser.add_argument("--devices", default="cpu,gpu")
    parser.add_argument("--threads", type=int, default=None)
    options = parser.parse_args()
    spec, inputs = load(options.folder)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared"))
    name = NAMES[options.framework]
    run = {"pytorch": run_pytorch, "onnxruntime": run_onnxruntime, "tensorflow": run_tensorflow}[options.framework]
    try:
        for measured in run(spec, inputs, options.devices.split(","), options.threads):
            ms = measured.pop("ms")
            emit({"framework": name, **measured, "msPerCall": ms, "samplesPerSecond": measured["batch"] / ms * 1000})
    except Exception as error:  # Not installed, or a device that would not start.
        emit({"framework": name, "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
