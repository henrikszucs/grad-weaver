// importWeights() of safetensors files in PyTorch's layouts: for every torch.nn module of the table
// (src/model/import/pytorch.js), and parameters of no module at their own keys, PyTorch saves a
// module with random weights and computes its outputs, and a model of the layers that do the same
// work, given those weights, must compute them
// within float32 precision. Inputs and outputs are channels last on our side; the script moves
// the channels for the modules that take them first. Skipped where no Python has torch and
// safetensors (a failure under GRADWEAVER_STRICT, as on CI: strict.js).

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { numbers } from "../helpers/recurrent-reference.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch", "safetensors"], "pytorch");
const skip = problem ?? false;
requireOnStrict("a Python with PyTorch and safetensors is here", problem);

const L = gw.layers;

// Builds each case's module with random weights (running variances positive), saves its
// state_dict as <name>.safetensors, and prints its outputs, flattened, by case.
const SCRIPT = `import json, sys
import torch
from safetensors.torch import save_file
nn = torch.nn
cases = json.load(open(sys.argv[1]))
results = {}
for case in cases:
    torch.manual_seed(case["seed"])
    module = eval(case["module"])
    module.eval()
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            if tensor.is_floating_point():
                if name.endswith("running_var"):
                    tensor.uniform_(0.5, 2)
                else:
                    tensor.normal_(0, 0.5)
        inputs = [torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape) for values, dtype, shape in case["inputs"]]
        if case["channelsFirst"]:
            inputs = [x.movedim(-1, 1) for x in inputs]
        output = eval(case["call"])
        if isinstance(output, tuple):
            output = output[0]
        if case["channelsFirst"]:
            output = output.movedim(1, -1)
    save_file({key: value.contiguous() for key, value in module.state_dict().items()}, sys.argv[2] + "/" + case["name"] + ".safetensors")
    results[case["name"]] = output.flatten().tolist()
print(json.dumps(results))
`;

// Each case: the module (Python), how it is called on `inputs` (default: module(*inputs)), whether
// it takes channels first, the shapes of our inputs (without the batch of 2; `dtype` theirs, by
// default float32), and our layers
// (inputs -> output), with `names` for importWeights() (default: every layer at the root).
const CASES = [
    { "name": "linear", "module": "nn.Linear(5, 3)", "inputs": [[5]], "layers": ([x]) => new L.Dense({ "units": 3, "name": "linear" }).connect(x) },
    { "name": "conv1d", "module": "nn.Conv1d(3, 4, 3, stride=2)", "channelsFirst": true, "inputs": [[9, 3]], "layers": ([x]) => new L.Conv1D({ "filters": 4, "kernelSize": 3, "strides": 2, "name": "conv" }).connect(x) },
    { "name": "conv2d", "module": "nn.Conv2d(4, 6, (3, 2), groups=2, dilation=(1, 2))", "channelsFirst": true, "inputs": [[6, 7, 4]], "layers": ([x]) => new L.Conv2D({ "filters": 6, "kernelSize": [3, 2], "groups": 2, "dilationRate": [1, 2], "name": "conv" }).connect(x) },
    { "name": "conv3d", "module": "nn.Conv3d(2, 3, 2)", "channelsFirst": true, "inputs": [[3, 4, 3, 2]], "layers": ([x]) => new L.Conv3D({ "filters": 3, "kernelSize": 2, "name": "conv" }).connect(x) },
    { "name": "conv1dTranspose", "module": "nn.ConvTranspose1d(2, 3, 3)", "channelsFirst": true, "inputs": [[5, 2]], "layers": ([x]) => new L.Conv1DTranspose({ "filters": 3, "kernelSize": 3, "name": "up" }).connect(x) },
    { "name": "conv2dTranspose", "module": "nn.ConvTranspose2d(3, 4, (3, 2), stride=2)", "channelsFirst": true, "inputs": [[4, 3, 3]], "layers": ([x]) => new L.Conv2DTranspose({ "filters": 4, "kernelSize": [3, 2], "strides": 2, "name": "up" }).connect(x) },
    { "name": "conv3dTranspose", "module": "nn.ConvTranspose3d(2, 2, 2)", "channelsFirst": true, "inputs": [[2, 3, 2, 2]], "layers": ([x]) => new L.Conv3DTranspose({ "filters": 2, "kernelSize": 2, "name": "up" }).connect(x) },
    { "name": "depthwise1d", "module": "nn.Conv1d(3, 6, 3, groups=3)", "channelsFirst": true, "inputs": [[7, 3]], "layers": ([x]) => new L.DepthwiseConv1D({ "kernelSize": 3, "depthMultiplier": 2, "name": "depthwise" }).connect(x) },
    { "name": "depthwise2d", "module": "nn.Conv2d(3, 6, 3, groups=3)", "channelsFirst": true, "inputs": [[5, 6, 3]], "layers": ([x]) => new L.DepthwiseConv2D({ "kernelSize": 3, "depthMultiplier": 2, "name": "depthwise" }).connect(x) },
    { "name": "batchNorm", "module": "nn.BatchNorm2d(4)", "channelsFirst": true, "inputs": [[3, 3, 4]], "layers": ([x]) => new L.BatchNormalization({ "epsilon": 1e-5, "name": "norm" }).connect(x) },
    { "name": "layerNorm", "module": "nn.LayerNorm(6)", "inputs": [[3, 6]], "layers": ([x]) => new L.LayerNormalization({ "epsilon": 1e-5, "name": "norm" }).connect(x) },
    { "name": "groupNorm", "module": "nn.GroupNorm(2, 6)", "channelsFirst": true, "inputs": [[4, 6]], "layers": ([x]) => new L.GroupNormalization({ "groups": 2, "epsilon": 1e-5, "name": "norm" }).connect(x) },
    { "name": "rmsNorm", "module": "nn.RMSNorm(6, eps=1e-6)", "inputs": [[3, 6]], "layers": ([x]) => new L.RMSNormalization({ "epsilon": 1e-6, "name": "norm" }).connect(x) },
    { "name": "embedding", "module": "nn.Embedding(10, 4)", "inputs": [[5]], "dtype": "int32", "layers": ([x]) => new L.Embedding({ "inputDim": 10, "outputDim": 4, "name": "embedding" }).connect(x) },
    { "name": "attention", "module": "nn.MultiheadAttention(8, 2, batch_first=True)", "call": "module(inputs[0], inputs[0], inputs[0])", "inputs": [[5, 8]], "layers": ([x]) => new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "name": "attention" }).connect(x) },
    { "name": "crossAttention", "module": "nn.MultiheadAttention(8, 2, kdim=5, vdim=6, batch_first=True)", "call": "module(inputs[0], inputs[2], inputs[1])", "inputs": [[3, 8], [4, 6], [4, 5]], "layers": ([query, value, key]) => new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "name": "attention" }).connect(query, value, key) },
    { "name": "rnn", "module": "nn.RNN(4, 3, batch_first=True)", "inputs": [[5, 4]], "layers": ([x]) => new L.SimpleRNN({ "units": 3, "returnSequences": true, "name": "rnn" }).connect(x) },
    { "name": "lstm", "module": "nn.LSTM(4, 3, batch_first=True)", "inputs": [[5, 4]], "layers": ([x]) => new L.LSTM({ "units": 3, "returnSequences": true, "name": "lstm" }).connect(x) },
    { "name": "gru", "module": "nn.GRU(4, 3, batch_first=True)", "inputs": [[5, 4]], "layers": ([x]) => new L.GRU({ "units": 3, "returnSequences": true, "name": "gru" }).connect(x) },
    {
        "name": "bidirectional",
        "module": "nn.LSTM(4, 3, batch_first=True, bidirectional=True)",
        "inputs": [[5, 4]],
        "layers": ([x]) => new L.Bidirectional({ "layer": new L.LSTM({ "units": 3, "returnSequences": true }), "name": "both" }).connect(x)
    },
    { "name": "timeDistributed", "module": "nn.Linear(4, 2)", "inputs": [[5, 4]], "layers": ([x]) => new L.TimeDistributed({ "layer": new L.Dense({ "units": 2 }), "name": "steps" }).connect(x) },
    // Padding as PyTorch's: by number, padding_mode, output_padding, ceil_mode, count_include_pad.
    { "name": "convPadded", "module": "nn.Conv2d(3, 4, 3, stride=2, padding=1)", "channelsFirst": true, "inputs": [[7, 6, 3]], "layers": ([x]) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": 1, "name": "conv" }).connect(x) },
    { "name": "convReflect", "module": "nn.Conv2d(3, 4, 3, padding=(1, 2), padding_mode=\"reflect\")", "channelsFirst": true, "inputs": [[5, 6, 3]], "layers": ([x]) => new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": [1, 2], "paddingMode": "reflect", "name": "conv" }).connect(x) },
    { "name": "convReplicate", "module": "nn.Conv1d(3, 4, 3, padding=2, padding_mode=\"replicate\")", "channelsFirst": true, "inputs": [[6, 3]], "layers": ([x]) => new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": 2, "paddingMode": "replicate", "name": "conv" }).connect(x) },
    { "name": "convCircular", "module": "nn.Conv2d(3, 2, 3, stride=2, padding=1, padding_mode=\"circular\")", "channelsFirst": true, "inputs": [[5, 6, 3]], "layers": ([x]) => new L.Conv2D({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": 1, "paddingMode": "circular", "name": "conv" }).connect(x) },
    { "name": "transposePadded", "module": "nn.ConvTranspose2d(3, 4, 3, stride=2, padding=1, output_padding=1)", "channelsFirst": true, "inputs": [[4, 3, 3]], "layers": ([x]) => new L.Conv2DTranspose({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": 1, "outputPadding": 1, "name": "up" }).connect(x) },
    {
        "name": "maxPoolCeil",
        "module": "nn.Sequential(nn.Conv2d(3, 4, 1), nn.MaxPool2d(3, 2, padding=1, ceil_mode=True))",
        "channelsFirst": true,
        "inputs": [[6, 7, 3]],
        "names": { "conv": "0" },
        "layers": ([x]) => new L.MaxPooling2D({ "poolSize": 3, "strides": 2, "padding": 1, "ceilMode": true }).connect(new L.Conv2D({ "filters": 4, "kernelSize": 1, "name": "conv" }).connect(x))
    },
    {
        "name": "avgPoolCounted",
        "module": "nn.Sequential(nn.Conv2d(3, 4, 1), nn.AvgPool2d(3, 2, padding=1, ceil_mode=True))",
        "channelsFirst": true,
        "inputs": [[6, 7, 3]],
        "names": { "conv": "0" },
        "layers": ([x]) => new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": 1, "ceilMode": true, "countPadding": true }).connect(new L.Conv2D({ "filters": 4, "kernelSize": 1, "name": "conv" }).connect(x))
    },
    {
        "name": "avgPoolInside",
        "module": "nn.Sequential(nn.Conv2d(3, 4, 1), nn.AvgPool2d((3, 2), 2, padding=(1, 0), count_include_pad=False))",
        "channelsFirst": true,
        "inputs": [[7, 6, 3]],
        "names": { "conv": "0" },
        "layers": ([x]) => new L.AveragePooling2D({ "poolSize": [3, 2], "strides": 2, "padding": [1, 0] }).connect(new L.Conv2D({ "filters": 4, "kernelSize": 1, "name": "conv" }).connect(x))
    },
    {
        "name": "pools1d3d",
        "module": "nn.Sequential(nn.Conv3d(2, 3, 1), nn.AvgPool3d((2, 3, 2), (2, 2, 1), padding=(1, 1, 0), ceil_mode=True))",
        "channelsFirst": true,
        "inputs": [[5, 6, 4, 2]],
        "names": { "conv": "0" },
        "layers": ([x]) => new L.AveragePooling3D({ "poolSize": [2, 3, 2], "strides": [2, 2, 1], "padding": [1, 1, 0], "ceilMode": true, "countPadding": true }).connect(new L.Conv3D({ "filters": 3, "kernelSize": 1, "name": "conv" }).connect(x))
    },
    {
        "name": "maxPool1d",
        "module": "nn.Sequential(nn.Conv1d(3, 4, 1), nn.MaxPool1d(2, padding=1, ceil_mode=True))",
        "channelsFirst": true,
        "inputs": [[8, 3]],
        "names": { "conv": "0" },
        "layers": ([x]) => new L.MaxPooling1D({ "poolSize": 2, "padding": 1, "ceilMode": true }).connect(new L.Conv1D({ "filters": 4, "kernelSize": 1, "name": "conv" }).connect(x))
    },
    // Parameters of no module, at their own keys: ConvNeXt's layer scale [channels, 1, 1] on
    // channels first, a vision transformer's class token [1, 1, width] and positions [1, positions, width].
    {
        "name": "layerScale",
        "module": "nn.ParameterDict({\"layer_scale\": nn.Parameter(torch.empty(4, 1, 1))})",
        "call": "module[\"layer_scale\"] * inputs[0]",
        "channelsFirst": true,
        "inputs": [[3, 2, 4]],
        "names": { "layer_scale": "layer_scale" },
        "layers": ([x]) => new L.LayerScale({ "name": "layer_scale" }).connect(x)
    },
    {
        "name": "classToken",
        "module": "nn.ParameterDict({\"cls_token\": nn.Parameter(torch.empty(1, 1, 4)), \"position_embeddings\": nn.Parameter(torch.empty(1, 6, 4))})",
        "call": "torch.cat([module[\"cls_token\"].expand(inputs[0].shape[0], -1, -1), inputs[0]], 1) + module[\"position_embeddings\"][:, :inputs[0].shape[1] + 1]",
        "inputs": [[3, 4]],
        "names": { "cls_token": "cls_token", "position_embeddings": "position_embeddings" },
        "layers": ([x]) => new L.PositionEmbedding({ "name": "position_embeddings" }).connect(new L.ClassToken({ "name": "cls_token" }).connect(x))
    },
    {
        "name": "sequential",
        "module": "nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))",
        "channelsFirst": true,
        "inputs": [[5, 5, 3]],
        "names": { "conv": "0", "norm": "1", "scores": "5" },
        "layers": ([x]) => {
            const features = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "name": "conv" }).connect(x);
            const normalized = new L.BatchNormalization({ "epsilon": 1e-5, "name": "norm" }).connect(features);
            const pooled = new L.GlobalAveragePooling2D().connect(new L.ReLU().connect(normalized));
            return new L.Dense({ "units": 2, "name": "scores" }).connect(pooled);
        }
    }
];

// The inputs of a case, a batch of 2: [values, dtype, shape] for Python, and as tensors.
function inputsOf({ inputs, dtype = "float32" }, seed) {
    return inputs.map((shape, index) => {
        const full = [2, ...shape];
        const count = full.reduce((product, length) => product * length, 1);
        const values = dtype === "int32" ? numbers(count, seed + index).map((value) => Math.floor((value + 1) * 5) % 10) : numbers(count, seed + index);
        return { "python": [values, dtype === "int32" ? "int64" : "float32", full], "tensor": new gw.data.Tensor(dtype === "int32" ? Int32Array.from(values) : Float32Array.from(values), full, { dtype }) };
    });
}

// Each case's outputs in PyTorch, and its safetensors file.
function inPyTorch(cases) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-import-"));
    try {
        writeFileSync(join(folder, "cases.json"), JSON.stringify(cases));
        writeFileSync(join(folder, "run.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "cases.json"), folder], { "encoding": "utf8", "timeout": 300000 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        const outputs = JSON.parse(run.stdout);
        return Object.fromEntries(cases.map(({ name }) => [name, { "output": outputs[name], "file": new Uint8Array(readFileSync(join(folder, `${name}.safetensors`))) }]));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

test("PyTorch's modules, their weights loaded in PyTorch's layout, give their outputs", { skip }, async () => {
    const inputs = new Map(CASES.map((testCase, index) => [testCase.name, inputsOf(testCase, 100 + 10 * index)]));
    const python = CASES.map((testCase, index) => ({
        "name": testCase.name,
        "module": testCase.module,
        "call": testCase.call ?? "module(*inputs)",
        "channelsFirst": testCase.channelsFirst ?? false,
        "inputs": inputs.get(testCase.name).map(({ python: given }) => given),
        "seed": index
    }));
    const results = inPyTorch(python);
    for (const testCase of CASES) {
        const given = testCase.inputs.map((shape) => new L.Input({ shape, "dtype": testCase.dtype ?? "float32" }));
        const output = testCase.layers(given);
        const model = await gw.model.create({ "inputs": given, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        try {
            const layerNames = testCase.names ?? Object.fromEntries(model.summary().layers.filter(({ parameters }) => parameters > 0).map(({ name }) => [name, ""]));
            await model.importWeights(results[testCase.name].file, { "layout": "pytorch", "names": layerNames });
            const tensors = inputs.get(testCase.name).map(({ tensor }) => tensor);
            const predicted = await model.predict(tensors.length === 1 ? tensors[0] : tensors);
            const values = await (Array.isArray(predicted) ? predicted[0] : predicted).data();
            assertClose(Array.from(values), results[testCase.name].output, 1e-4);
            [predicted].flat().forEach((tensor) => tensor.dispose());
        } catch (error) {
            error.message = `${testCase.name}: ${error.message}`;
            throw error;
        } finally {
            inputs.get(testCase.name).forEach(({ tensor }) => tensor.dispose());
            model.dispose();
        }
    }
});
