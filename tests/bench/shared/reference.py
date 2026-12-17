"""Trains a benchmark of tests/bench/ in PyTorch and in TensorFlow (Keras), as compare.mjs asks:
the model, data, batch size, optimizer and steps that GradWeaver trains, timed the same way
(the first steps, which compile, not timed; then the median of `runs` timed passes over the other
steps). compare.mjs writes the benchmark into a folder (spec.json, and the samples as raw
little-endian arrays) and runs

    python tests/bench/shared/reference.py <folder> [--frameworks pytorch,tensorflow] [--devices cpu,gpu] [--threads n]

which prints one line of JSON per framework and device (compare.mjs runs one framework at a time,
and TensorFlow once more with --threads 1, the CPU threads it is limited to from its start): { framework, version, device, name,
threads, msPerStep, samplesPerSecond, result }, or { framework, device, error }. The models are
in reference_pytorch.py and reference_tensorflow.py; a framework that is not installed is
reported as such.
"""

import argparse
import importlib
import json
import os
import sys

import numpy as np

FRAMEWORKS = {"pytorch": "PyTorch", "tensorflow": "TensorFlow"}


def load(folder):
    """The benchmark's description and its samples: trainX, trainY, testX, testY."""
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as file:
        spec = json.load(file)
    arrays = {}
    for name, array in spec["arrays"].items():
        values = np.fromfile(os.path.join(folder, f"{name}.bin"), dtype=np.dtype(array["dtype"]).newbyteorder("<"))
        arrays[name] = values.reshape(array["shape"])
    return spec, arrays


def result_of(spec, answers, truths):
    """As resultOf() in workloads.mjs: accuracy of the highest score, or the mean absolute error."""
    if spec["kind"] == "regression":
        return {"meanAbsoluteError": float(np.mean(np.abs(answers.reshape(-1) - truths.reshape(-1)))) * 100000}
    scores = answers.reshape(-1, spec["outputs"])
    # Classes are one-hot rows; tokens are class numbers.
    classes = np.argmax(truths, axis=1) if spec["kind"] == "classes" else truths.reshape(-1)
    return {"accuracy": float(np.mean(np.argmax(scores, axis=1) == classes))}


def emit(line):
    print(json.dumps(line), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Trains a benchmark of tests/bench/ in PyTorch and TensorFlow.")
    parser.add_argument("folder")
    parser.add_argument("--frameworks", default="pytorch,tensorflow")
    parser.add_argument("--devices", default="cpu,gpu")
    parser.add_argument("--threads", type=int, default=None)
    options = parser.parse_args()
    spec, arrays = load(options.folder)
    devices = options.devices.split(",")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for framework in options.frameworks.split(","):
        name = FRAMEWORKS[framework]
        try:
            module = importlib.import_module(f"reference_{framework}")
        except Exception as error:  # Not installed, or installed but broken (missing CUDA libraries).
            emit({"framework": name, "error": f"not installed or not working ({type(error).__name__}: {error})"})
            continue
        module.configure(options.threads)
        found = module.devices(devices, options.threads)
        if not found:
            emit({"framework": name, "version": module.version(), "error": module.missing()})
        for device in found:
            try:
                measured = module.measure(spec, arrays, device)
                result = result_of(spec, measured.pop("answers"), arrays["testY"])
                emit({"framework": name, "version": module.version(), **device["describe"], **measured, "result": result})
            except Exception as error:  # A framework that fails on one device still runs the others.
                emit({"framework": name, **device["describe"], "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
