// Training steps beside PyTorch's, where a layer keeps its state as a torch.nn module does: a
// BatchNormalization with movingVariance "unbiased" beside nn.BatchNorm2d (its running mean and
// variance, gamma and beta after two steps of SGD), and an LSTM and a SimpleRNN with
// recurrentBias beside nn.LSTM and nn.RNN, their weights imported from PyTorch's state dict (each
// bias of the two after two steps, and what the trained models predict). PyTorch is optional:
// where no Python has torch and safetensors the tests are skipped (under GRADWEAVER_STRICT they
// fail: strict.js).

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

const STEPS = 2;
const RATE = 0.1;

// Runs `script` with case.json and a folder to write into; resolves to what it prints, and the
// folder's files by name.
function inPyTorch(script, testCase, files = []) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-training-"));
    try {
        writeFileSync(join(folder, "case.json"), JSON.stringify(testCase));
        writeFileSync(join(folder, "run.py"), script);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), folder], { "encoding": "utf8", "timeout": 120000 });
        if (run.status !== 0) {
            throw new Error(`PyTorch failed:\n${run.stderr}`);
        }
        return { "printed": JSON.parse(run.stdout), "files": Object.fromEntries(files.map((name) => [name, new Uint8Array(readFileSync(join(folder, name)))])) };
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// A model trained `STEPS` times on one batch with SGD and the mean squared error, and its weights.
async function trained(model, x, y, xShape, yShape) {
    const batch = xShape[0];
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(x.slice(index * x.length / batch, (index + 1) * x.length / batch), xShape.slice(1)),
        "y": new gw.data.Tensor(y.slice(index * y.length / batch, (index + 1) * y.length / batch), yShape.slice(1))
    }), { batch, "shuffle": false });
    dataset.add(...Array.from({ "length": batch }, (_, index) => index));
    await model.fit(dataset, { "epochs": STEPS });
    const weights = {};
    for (const [name, tensor] of Object.entries(await model.getWeights())) {
        weights[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return weights;
}

const NORM = `import json, sys
import torch
folder = sys.argv[1]
case = json.load(open(folder + "/case.json"))
norm = torch.nn.BatchNorm2d(3, eps=1e-5, momentum=0.1)
optimizer = torch.optim.SGD(norm.parameters(), lr=case["rate"])
x = torch.tensor(case["x"]).reshape(case["shape"]).permute(0, 3, 1, 2)
y = torch.tensor(case["y"]).reshape(case["shape"]).permute(0, 3, 1, 2)
for step in range(case["steps"]):
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(norm(x), y).backward()
    optimizer.step()
flat = lambda tensor: tensor.detach().to(torch.float64).tolist()
print(json.dumps({"mean": flat(norm.running_mean), "variance": flat(norm.running_var), "gamma": flat(norm.weight), "beta": flat(norm.bias)}))
`;

test("BatchNormalization with movingVariance \"unbiased\" keeps nn.BatchNorm2d's running statistics over training steps", { skip }, async () => {
    const shape = [4, 3, 5, 3];
    const count = shape.reduce((a, b) => a * b, 1);
    const x = numbers(count, 1).map((value, index) => value * (1 + index % 3) + index % 3);
    const y = numbers(count, 2);
    const input = new gw.layers.Input({ "shape": shape.slice(1) });
    const norm = new gw.layers.BatchNormalization({ "epsilon": 1e-5, "momentum": 0.9, "movingVariance": "unbiased", "name": "norm" });
    const model = await gw.model.create({ "inputs": [input], "outputs": [norm.connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": RATE }) });
    const ours = await trained(model, x, y, shape, shape);
    await model.dispose();
    const { "printed": theirs } = inPyTorch(NORM, { x, y, shape, "steps": STEPS, "rate": RATE });
    assertClose(ours["norm/movingMean"], theirs.mean, 1e-5);
    assertClose(ours["norm/movingVariance"], theirs.variance, 1e-5);
    assertClose(ours["norm/gamma"], theirs.gamma, 1e-5);
    assertClose(ours["norm/beta"], theirs.beta, 1e-5);
});

const RECURRENT = `import json, sys
import torch
from safetensors.torch import save_file
folder = sys.argv[1]
case = json.load(open(folder + "/case.json"))
torch.manual_seed(case["seed"])

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = getattr(torch.nn, case["kind"])(case["features"], case["units"], batch_first=True)
        self.head = torch.nn.Linear(case["units"], 1)
    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])

net = Net()
save_file({key: value.contiguous() for key, value in net.state_dict().items()}, folder + "/start.safetensors")
optimizer = torch.optim.SGD(net.parameters(), lr=case["rate"])
x = torch.tensor(case["x"]).reshape(case["shape"])
y = torch.tensor(case["y"]).reshape(-1, 1)
for step in range(case["steps"]):
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(net(x), y).backward()
    optimizer.step()
flat = lambda tensor: tensor.detach().to(torch.float64).flatten().tolist()
with torch.no_grad():
    predicted = flat(net(torch.tensor(case["probe"]).reshape(case["shape"])))
print(json.dumps({"inputBias": flat(net.rnn.bias_ih_l0), "recurrentBias": flat(net.rnn.bias_hh_l0), "head": flat(net.head.bias), "predicted": predicted}))
`;

for (const [kind, className, gates] of [["LSTM", "LSTM", 4], ["RNN", "SimpleRNN", 1]]) {
    test(`${className} with recurrentBias trains its two biases as nn.${kind} does, from PyTorch's state dict`, { skip }, async () => {
        const [batch, steps, features, units] = [3, 5, 3, 4];
        const shape = [batch, steps, features];
        const x = numbers(batch * steps * features, 3);
        const y = numbers(batch, 4);
        const probe = numbers(batch * steps * features, 5);
        const { printed, files } = inPyTorch(RECURRENT, { kind, features, units, x, y, probe, shape, "seed": 7, "steps": STEPS, "rate": RATE }, ["start.safetensors"]);

        const input = new gw.layers.Input({ "shape": [steps, features] });
        const recurrent = new gw.layers[className]({ units, "recurrentBias": true, ...(kind === "LSTM" ? { "unitForgetBias": false } : {}), "name": "rnn" });
        const head = new gw.layers.Dense({ "units": 1, "name": "head" });
        const model = await gw.model.create({ "inputs": [input], "outputs": [head.connect(recurrent.connect(input))], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": RATE }) });
        await model.importWeights(files["start.safetensors"], { "layout": "pytorch" });
        const ours = await trained(model, x, y, shape, [batch, 1]);
        const width = gates * units;
        assertClose(ours["rnn/bias"].slice(0, width), printed.inputBias, 1e-5);
        assertClose(ours["rnn/bias"].slice(width), printed.recurrentBias, 1e-5);
        assertClose(ours["head/bias"], printed.head, 1e-5);
        const tensor = new gw.data.Tensor(probe, shape);
        const predicted = await model.predict(tensor);
        assertClose(Array.from(await predicted.data()), printed.predicted, 1e-5);
        [tensor, predicted].forEach((each) => each.dispose());
        await model.dispose();
    });
}
