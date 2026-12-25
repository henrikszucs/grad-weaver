// gw.model.import() of ONNX files written by PyTorch's exporters (the TorchScript one, dynamo=False,
// and the current one, dynamo=True), against ONNX Runtime: convolutional networks as torchvision
// builds them (a ResNet of basic blocks, BatchNorm folded into the convolutions and max pooling
// with ceil_mode; a MobileNet of depthwise convolutions, Hardswish, ReLU6, squeeze and
// excitation, nearest, bilinear and bicubic resizing, average pooling that counts its padding,
// dropout), with a dynamic batch and a fixed one; the transposes the layout pass leaves, and no
// pad op; fine-tuning; importWeights() with layout "source" of a later export of the same module
// and of a `.pt` state dict. Skipped where no Python has torch, onnx and onnxruntime (a plain
// skip: CI installs onnxruntime only for the benchmarks).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { neededNodes } from "../../src/core/runtime/step.js";
import { INTERNALS } from "../../src/model/model.js";
import { findPython } from "../helpers/python.js";

const { "python": PYTHON, problem } = findPython(["torch", "onnx", "onnxruntime", "numpy"], "pytorch");
const skip = problem === null ? false : "no Python with torch, onnx and onnxruntime: pip install onnx onnxruntime onnxscript into .venvs/pytorch/ (tests/bench/README.md)";

const SCRIPT = `import json, sys, warnings
import numpy as np, onnxruntime, torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")
folder = sys.argv[1]
torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(o)
        self.down = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o)) if stride != 1 or i != o else None
    def forward(self, x):
        y = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(y + (x if self.down is None else self.down(x)))

class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, 1, 1, bias=False); self.bn = nn.BatchNorm2d(8); self.pool = nn.MaxPool2d(3, 2, 1, ceil_mode=True)
        self.layer1 = Block(8, 8, 1); self.layer2 = Block(8, 16, 2); self.fc = nn.Linear(16, 5)
    def forward(self, x):
        x = self.layer2(self.layer1(self.pool(torch.relu(self.bn(self.conv(x))))))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))

class MobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1, bias=False), nn.BatchNorm2d(8), nn.Hardswish())
        self.depthwise = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1, groups=8, bias=False), nn.BatchNorm2d(8), nn.ReLU6())
        self.squeeze = nn.Conv2d(8, 4, 1); self.excite = nn.Conv2d(4, 8, 1)
        self.project = nn.Sequential(nn.Conv2d(8, 12, 1, bias=False), nn.BatchNorm2d(12))
        self.pool = nn.AvgPool2d(3, 2, 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(12, 4))
    def forward(self, x):
        x = self.depthwise(self.stem(x))
        x = x * F.hardsigmoid(self.excite(torch.relu(self.squeeze(F.adaptive_avg_pool2d(x, 1)))))
        x = self.project(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.interpolate(x, size=(12, 12), mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(9, 9), mode="bicubic", align_corners=True)
        return self.head(torch.flatten(F.adaptive_avg_pool2d(self.pool(x), 1), 1))

class Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, 1, 1); self.fc = nn.Linear(4 * 8 * 8, 3)
    def forward(self, x):
        return self.fc(torch.flatten(F.max_pool2d(torch.relu(self.conv(x)), 2), 1))

def settle(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5); module.running_var.uniform_(0.5, 1.5)
            module.weight.data.uniform_(0.5, 1.5); module.bias.data.uniform_(-0.2, 0.2)
    return model.eval()

def export(model, name, dynamo, fixed=False):
    path = f"{folder}/{name}.onnx"
    example = torch.randn(1 if fixed else 2, 3, 16, 16)
    if dynamo:
        torch.onnx.export(model, (example,), path, dynamo=True, input_names=["x"], dynamic_shapes={"x": {0: torch.export.Dim("batch")}})
    else:
        torch.onnx.export(model, (example,), path, dynamo=False, input_names=["x"], output_names=["y"], dynamic_axes=None if fixed else {"x": {0: "batch"}})
    return path

def run(path, x):
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: x})[0]

x = np.random.default_rng(1).standard_normal((3, 3, 16, 16)).astype(np.float32)
x.tofile(f"{folder}/x.bin")
results = {}
models = {"resnet": settle(ResNet()), "mobilenet": settle(MobileNet())}
for name, model in models.items():
    for dynamo in (False, True):
        key = f"{name}-{'dynamo' if dynamo else 'script'}"
        results[key] = run(export(model, key, dynamo), x).ravel().tolist()
    export(model, f"{name}-fixed", False, fixed=True)
    results[f"{name}-fixed"] = results[f"{name}-script"]
# A later export of the ResNet (its weights moved), for layout "source".
with torch.no_grad():
    for parameter in models["resnet"].parameters():
        parameter.add_(0.05 * torch.randn_like(parameter))
results["resnet-later"] = run(export(models["resnet"], "resnet-later", True), x).ravel().tolist()
plain = Plain().eval()
export(plain, "plain", False)
with torch.no_grad():
    for parameter in plain.parameters():
        parameter.add_(0.05 * torch.randn_like(parameter))
    results["plain-state"] = plain(torch.from_numpy(x)).ravel().tolist()
torch.save(plain.state_dict(), f"{folder}/plain.pt")
print(json.dumps(results))
`;

// Sequences: a BERT of nn.MultiheadAttention (sequence first inside), positions from arange of
// the sequence's length, LayerNorm, GELU, x[:, 0]; a GPT of einsum, a triu mask, masked_fill and
// scaled_dot_product_attention, causal (their sequence a named dimension, the batch another); and
// recurrent layers, ONNX's LSTM (bidirectional), GRU and RNN over a fixed number of steps.
const TRANSFORMERS = `import json, sys, warnings
import numpy as np, onnxruntime, torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")
folder = sys.argv[1]
torch.manual_seed(0)

class Bert(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(50, 16); self.positions = nn.Embedding(32, 16)
        self.norm1 = nn.LayerNorm(16); self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm2 = nn.LayerNorm(16); self.up = nn.Linear(16, 32); self.down = nn.Linear(32, 16); self.head = nn.Linear(16, 3)
    def forward(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.norm1(self.tokens(ids) + self.positions(positions))
        x = self.norm2(x + self.attention(x, x, x, need_weights=False)[0])
        x = x + self.down(F.gelu(self.up(x)))
        return self.head(x[:, 0])

class Gpt(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(50, 16); self.qkv = nn.Linear(16, 48); self.out = nn.Linear(16, 16); self.head = nn.Linear(16, 50)
    def forward(self, ids):
        b, s = ids.shape
        x = self.tokens(ids)
        q, k, v = self.qkv(x).split(16, dim=-1)
        q, k, v = [t.reshape(b, s, 2, 8).transpose(1, 2) for t in (q, k, v)]
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / 8 ** 0.5
        mask = torch.triu(torch.ones(s, s, dtype=torch.bool, device=ids.device), 1)
        weights = scores.masked_fill(mask, float("-inf")).softmax(-1)
        y = torch.einsum("bhqk,bhkd->bhqd", weights, v).transpose(1, 2).reshape(b, s, 16)
        y = y + F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, 16)
        return self.head(x + self.out(y))

def export(model, name, dynamo):
    path = f"{folder}/{name}.onnx"
    example = torch.randint(0, 50, (2, 8))
    if dynamo:
        torch.onnx.export(model, (example,), path, dynamo=True, input_names=["ids"], dynamic_shapes={"ids": {0: torch.export.Dim("batch"), 1: torch.export.Dim("sequence", max=32)}})
    else:
        torch.onnx.export(model, (example,), path, dynamo=False, input_names=["ids"], output_names=["y"], dynamic_axes={"ids": {0: "batch", 1: "sequence"}})
    return path

ids = np.random.default_rng(2).integers(0, 50, (3, 8))
ids.astype(np.int32).tofile(f"{folder}/ids.bin")
results = {}
for name, model in {"bert": Bert().eval(), "gpt": Gpt().eval()}.items():
    for dynamo in (False, True):
        key = f"{name}-{'dynamo' if dynamo else 'script'}"
        path = export(model, key, dynamo)
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        results[key] = session.run(None, {session.get_inputs()[0].name: ids})[0].ravel().tolist()
# Recurrent layers: a bidirectional LSTM, a GRU (linear_before_reset, as PyTorch writes it), an RNN.
class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 4, batch_first=True, bidirectional=True); self.gru = nn.GRU(8, 5, batch_first=True)
        self.rnn = nn.RNN(5, 3, batch_first=True); self.fc = nn.Linear(3, 2)
    def forward(self, x):
        return self.fc(self.rnn(self.gru(self.lstm(x)[0])[0])[0][:, -1])

steps = np.random.default_rng(3).standard_normal((3, 6, 3)).astype(np.float32)
steps.tofile(f"{folder}/steps.bin")
recurrent = Recurrent().eval()
torch.onnx.export(recurrent, (torch.from_numpy(steps),), f"{folder}/recurrent.onnx", dynamo=False, input_names=["x"], dynamic_axes={"x": {0: "batch"}})
session = onnxruntime.InferenceSession(f"{folder}/recurrent.onnx", providers=["CPUExecutionProvider"])
results["recurrent"] = session.run(None, {"x": steps})[0].ravel().tolist()
print(json.dumps(results))
`;

const close = (actual, expected, what, tolerance = 1e-4) => {
    assert.equal(actual.length, expected.length, `${what}: the number of values`);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) <= tolerance * Math.max(1, Math.abs(expected[index])), `${what}: ${value} for ${expected[index]} at ${index}`));
};

const nodesOf = (model, op) => [...neededNodes(model[INTERNALS]().built.predict.fetches, [])].filter((node) => node.op === op).length;
const transposesOf = (model) => nodesOf(model, "transpose");

const predicted = async (model, x) => {
    const tensor = await model.predict(x);
    const values = [...await tensor.data()];
    tensor.dispose();
    return values;
};

test("files of PyTorch's exporters import, predict as ONNX Runtime does, fine-tune, and take later weights by their sources", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-import-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", SCRIPT, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const x = new gw.data.Tensor(new Float32Array(Uint8Array.from(readFileSync(join(folder, "x.bin"))).buffer), [3, 3, 16, 16]);
        const file = (name) => readFileSync(join(folder, name));
        // The current exporter writes its weights as external data (name.onnx.data) by default.
        const files = file;
        for (const name of ["resnet-script", "resnet-dynamo", "resnet-fixed", "mobilenet-script", "mobilenet-dynamo", "mobilenet-fixed"]) {
            const model = await gw.model.import(file(`${name}.onnx`), { files });
            close(await predicted(model, x), expected[name], name);
            // The layout pass leaves the input's transpose, and the MobileNet's three resizes move
            // their axes last and back (seven, those that meet folded).
            assert.equal(transposesOf(model), name.startsWith("resnet") ? 1 : 8, `${name}: the transposes`);
            // The pools' pads, ceil_mode and count_include_pad are the ops' own: no pad op.
            assert.equal(nodesOf(model, "pad"), 0, `${name}: the pads`);
            await model.dispose();
        }

        // Fine-tuning: the folded convolutions and the classifier train.
        const tuned = await gw.model.import(file("resnet-script.onnx"), { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new gw.data.Tensor(Float32Array.from({ "length": 768 }, (_, at) => Math.sin(at * (index + 1))), [3, 16, 16]),
            "y": new gw.data.Tensor(Float32Array.from({ "length": 5 }, (_, at) => (at === index % 5 ? 1 : 0)), [5])
        }), { "batch": 4 });
        dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
        const losses = [];
        await tuned.fit(dataset, { "epochs": 6, "callbacks": { "onEpochEnd": (epoch, logs) => losses.push(logs.losses.train[0]) } });
        assert.ok(losses.at(-1) < losses[0], `the loss falls: ${losses.join(", ")}`);
        await tuned.dispose();

        // Later weights of the same module, from its next export, by their sources.
        const resnet = await gw.model.import(file("resnet-dynamo.onnx"), { files });
        await resnet.importWeights(file("resnet-later.onnx"), { "layout": "source", files });
        close(await predicted(resnet, x), expected["resnet-later"], "resnet with later weights");
        await resnet.dispose();
        // And of a .pt state dict of the module the file was exported from: the kernels laid out again.
        const plain = await gw.model.import(file("plain.onnx"));
        await plain.importWeights(file("plain.pt"), { "layout": "source" });
        close(await predicted(plain, x), expected["plain-state"], "plain with its state dict");
        await plain.dispose();
        x.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});

test("transformers and recurrent layers of PyTorch's exporters import, predict as ONNX Runtime does, and fine-tune", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-onnx-transformers-"));
    try {
        const ran = spawnSync(PYTHON, ["-c", TRANSFORMERS, folder], { "encoding": "utf-8", "env": { ...process.env, "PYTHONIOENCODING": "utf-8" }, "maxBuffer": 64 * 1024 * 1024 });
        assert.equal(ran.status, 0, ran.stderr);
        const expected = JSON.parse(ran.stdout.trim().split("\n").at(-1));
        const file = (name) => readFileSync(join(folder, name));
        const ids = new gw.data.Tensor(new Int32Array(Uint8Array.from(file("ids.bin")).buffer), [3, 8], { "dtype": "int32" });
        const options = { "shapes": { "ids": [null, 8] }, "files": file };
        for (const name of ["bert-script", "bert-dynamo", "gpt-script", "gpt-dynamo"]) {
            const model = await gw.model.import(file(`${name}.onnx`), options);
            close(await predicted(model, ids), expected[name], name);
            await model.dispose();
        }
        await assert.rejects(gw.model.import(file("bert-script.onnx")), /input "ids" has the dimension "sequence", whose size the option "shapes" gives/);
        // LSTM, GRU and RNN, unrolled over the file's six steps.
        const steps = new gw.data.Tensor(new Float32Array(Uint8Array.from(file("steps.bin")).buffer), [3, 6, 3]);
        const recurrent = await gw.model.import(file("recurrent.onnx"));
        close(await predicted(recurrent, steps), expected.recurrent, "recurrent");
        steps.dispose();
        await recurrent.dispose();
        // Fine-tuning the BERT: its embeddings, attention and head train.
        const tuned = await gw.model.import(file("bert-dynamo.onnx"), { ...options, "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new gw.data.Tensor(Int32Array.from({ "length": 8 }, (_, at) => (index * 7 + at * 3) % 50), [8], { "dtype": "int32" }),
            "y": new gw.data.Tensor(Float32Array.from({ "length": 3 }, (_, at) => (at === index % 3 ? 1 : 0)), [3])
        }), { "batch": 4 });
        dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
        const losses = [];
        await tuned.fit(dataset, { "epochs": 8, "callbacks": { "onEpochEnd": (epoch, logs) => losses.push(logs.losses.train[0]) } });
        assert.ok(losses.at(-1) < losses[0], `the loss falls: ${losses.join(", ")}`);
        await tuned.dispose();
        ids.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
