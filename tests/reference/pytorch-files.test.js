// What PyTorch itself writes with torch.save(), read here with no Python (src/model/torch-file/): a
// state dict of every dtype GradWeaver reads, with views and a Parameter, compared with PyTorch's
// own values; a training checkpoint, whose state dict is found without a `key`; and an nn.Sequential's
// state dict imported with { layout: "pytorch" } into the same model built here, which then predicts
// what PyTorch does. From bytes and from a stream (whose format its first entry's name tells). And
// a whole module, a TorchScript archive, the format before PyTorch 1.6 and a sharded checkpoint,
// read as their state_dict(); the allowlist copied from PyTorch against the installed PyTorch's.
// Skipped where no Python has torch and safetensors (a failure under GRADWEAVER_STRICT, as on CI:
// strict.js).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { ALLOWED } from "../../src/model/torch-file/allowlist.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { requireOnStrict } from "../helpers/strict.js";

const { "python": PYTHON, problem } = findPython(["torch", "safetensors"], "pytorch");
const skip = problem ?? false;
requireOnStrict("a Python with PyTorch and safetensors is here", problem);

const SCRIPT = `import json, sys, torch
folder = sys.argv[1]
torch.manual_seed(0)
base = torch.randn(4, 6)
sd = {
    "float32": base, "view": base[1:, ::2], "transposed": base.t(), "row": base[2],
    "float64": torch.randn(3, dtype=torch.float64), "float16": torch.randn(3).half(), "bfloat16": torch.randn(3).bfloat16(),
    "int64": torch.tensor([-5, 7, 2**31 - 1]), "int32": torch.tensor([1, -2], dtype=torch.int32), "int16": torch.tensor([3, -4], dtype=torch.int16),
    "int8": torch.tensor([-128, 127], dtype=torch.int8), "uint8": torch.tensor([0, 255], dtype=torch.uint8), "bool": torch.tensor([True, False]),
    "uint16": torch.tensor([65535, 1], dtype=torch.uint16), "uint32": torch.tensor([4000000000, 2], dtype=torch.uint32),
    "fp8_e4m3": torch.tensor([0.5, -448.0]).to(torch.float8_e4m3fn), "fp8_e5m2": torch.tensor([0.25, 57344.0]).to(torch.float8_e5m2),
    "parameter": torch.nn.Parameter(torch.randn(2, 2)),
}
torch.save(sd, folder + "/sd.pt")
values = {key: [list(value.shape), value.detach().double().flatten().tolist() if value.is_floating_point() else value.flatten().tolist()] for key, value in sd.items()}
net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
optimizer = torch.optim.Adam(net.parameters())
net(torch.randn(5, 4)).sum().backward()
optimizer.step()
torch.save(net.state_dict(), folder + "/net.pt")
torch.save({"epoch": 3, "model": net.state_dict(), "optimizer": optimizer.state_dict()}, folder + "/checkpoint.pt")
x = torch.linspace(-1, 1, 8).reshape(2, 4)
print(json.dumps({"values": values, "x": x.flatten().tolist(), "y": net(x).detach().flatten().tolist()}))
`;

test("what torch.save() writes reads as PyTorch holds it, and a module's weights predict as PyTorch does", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pt-"));
    try {
        writeFileSync(join(folder, "save.py"), SCRIPT);
        const run = spawnSync(PYTHON, [join(folder, "save.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const expected = JSON.parse(run.stdout);
        const sd = new Uint8Array(readFileSync(join(folder, "sd.pt")));
        for (const source of [sd, new ReadableStream({ start(controller) { controller.enqueue(sd); controller.close(); } })]) {
            const { tensors } = await gw.data.readTensors(source);
            assert.deepEqual(Object.keys(tensors).sort(), Object.keys(expected.values).sort());
            for (const [key, [shape, values]] of Object.entries(expected.values)) {
                assert.deepEqual(tensors[key].shape, shape, key);
                assert.deepEqual(Array.from(await tensors[key].data()), values.map((value) => (typeof value === "boolean" ? Number(value) : value)), key);
                tensors[key].dispose();
            }
        }

        const checkpoint = await gw.data.readTensors(new Uint8Array(readFileSync(join(folder, "checkpoint.pt"))));
        assert.deepEqual(Object.keys(checkpoint.tensors).sort(), ["0.bias", "0.weight", "2.bias", "2.weight"], "the model's, not Adam's (whose state is by number)");
        Object.values(checkpoint.tensors).forEach((tensor) => tensor.dispose());

        const input = new gw.layers.Input({ "shape": [4] });
        const hidden = new gw.layers.Dense({ "units": 3, "activation": "relu", "name": "first" }).connect(input);
        const output = new gw.layers.Dense({ "units": 2, "name": "second" }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        await model.importWeights(new Uint8Array(readFileSync(join(folder, "net.pt"))), { "layout": "pytorch", "names": { "first": "0", "second": "2" } });
        const x = new gw.data.Tensor(expected.x, [2, 4]);
        const y = await model.predict(x);
        assertClose(Array.from(await y.data()), expected.y, 1e-5);
        [x, y].forEach((tensor) => tensor.dispose());
        await model.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});

const MODULES = `import json, sys, warnings, torch
from safetensors.torch import save_file
warnings.simplefilter("ignore")
folder = sys.argv[1]
torch.manual_seed(1)
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(3, 2)
        self.norm = torch.nn.BatchNorm1d(2)
        self.register_buffer("cache", torch.ones(1), persistent=False)
    def forward(self, x):
        return self.norm(self.fc(x))
net = Net()
sd = net.state_dict()
torch.save(net, folder + "/whole.pt")
# PyTorch 2.16 removed TorchScript's frontend (torch.jit.script and save): its files are read, not written.
scripted = hasattr(torch.jit, "save")
if scripted:
    torch.jit.save(torch.jit.script(net), folder + "/scripted.pt")
torch.save(sd, folder + "/legacy.pt", _use_new_zipfile_serialization=False)
keys = list(sd.keys())
save_file({key: sd[key].contiguous() for key in keys[:2]}, folder + "/model-00001-of-00002.safetensors")
torch.save({key: sd[key] for key in keys[2:]}, folder + "/model-00002-of-00002.bin")
index = {"metadata": {"total_size": 0}, "weight_map": {key: "model-00001-of-00002.safetensors" if i < 2 else "model-00002-of-00002.bin" for i, key in enumerate(keys)}}
json.dump(index, open(folder + "/model.index.json", "w"))
from torch import _weights_only_unpickler as w
print(json.dumps({"sd": {key: value.double().flatten().tolist() for key, value in sd.items()}, "allowed": sorted(w._get_allowed_globals().keys()), "scripted": scripted, "version": torch.__version__}))
`;

test("a whole module, TorchScript, the format before 1.6 and a sharded checkpoint read as PyTorch's state_dict()", { skip }, async (t) => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pt-"));
    try {
        writeFileSync(join(folder, "modules.py"), MODULES);
        const run = spawnSync(PYTHON, [join(folder, "modules.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const { sd, allowed, scripted, version } = JSON.parse(run.stdout);
        assert.deepEqual(allowed.filter((name) => !ALLOWED.has(name)), [], "the installed PyTorch allows no global the copy lacks");
        const file = (name) => new Uint8Array(readFileSync(join(folder, name)));
        // TorchScript keeps which buffers persist in its code, which is never read: its tensor
        // attributes all come, the non-persistent buffer `cache` too.
        const cases = [["whole.pt", {}, ["__main__.Net"], []], ["scripted.pt", {}, ["__torch__.Net"], ["cache"]], ["legacy.pt", {}, [], []], ["model.index.json", { "files": async (name) => file(name) }, [], []]]
            .filter(([name]) => scripted || name !== "scripted.pt");
        if (!scripted) {
            // TorchScript's files stay read from archives made here (tests/unit/model/torch-modules.test.js).
            t.diagnostic(`PyTorch ${version} writes no TorchScript (2.16 removed it): scripted.pt left out`);
        }
        for (const [name, options, skipped, extra] of cases) {
            const read = await gw.data.readTensors(file(name), options);
            assert.deepEqual(Object.keys(read.tensors).sort(), [...Object.keys(sd), ...extra].sort(), name);
            extra.forEach((key) => read.tensors[key].dispose());
            for (const [key, values] of Object.entries(sd)) {
                assert.deepEqual(Array.from(await read.tensors[key].data()), values, `${name}: ${key}`);
                read.tensors[key].dispose();
            }
            skipped.forEach((each) => assert.ok(read.skipped.includes(each), `${name} lists ${each} as skipped: ${read.skipped}`));
        }
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});

const LOAD = `import json, sys, torch
sys.path.insert(0, sys.argv[1])
folder = sys.argv[1]
sd = torch.load(folder + "/tensors.pt", weights_only=True)
from model import load
model = load(folder + "/model.pt")
x = torch.tensor(json.load(open(folder + "/x.json")), dtype=torch.float32)
print(json.dumps({"tensors": {key: [str(value.dtype), list(value.shape), value.double().flatten().tolist() if value.is_floating_point() else value.flatten().tolist()] for key, value in sd.items()}, "y": model(x).detach().double().flatten().tolist()}))
`;

test("PyTorch's safe loader reads what writeTensors() and export({ weights: \"pt\" }) write, bit for bit", { skip }, async () => {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pt-"));
    try {
        const tensors = {
            "f": new gw.data.Tensor([1.5, -2, 0.1], [3]), "d": new gw.data.Tensor([1, -1e300], [2], { "dtype": "float64" }),
            "h": new gw.data.Tensor([0.5, -1], [2], { "dtype": "float16" }), "b": new gw.data.Tensor([1, -3], [2], { "dtype": "bfloat16" }),
            "i": new gw.data.Tensor([-7, 8], [2, 1], { "dtype": "int32" }), "u": new gw.data.Tensor([65535, 1], [2], { "dtype": "uint16" }),
            "e": new gw.data.Tensor([0.5, -448], [2], { "dtype": "fp8_e4m3" }), "k": new gw.data.Tensor([1, 0], [2], { "dtype": "bool" })
        };
        const save = async (write, name) => {
            const chunks = [];
            await write((chunk, file) => {
                if (name(file)) {
                    chunks.push(chunk);
                } else {
                    writeFileSync(join(folder, file), chunk, { "flag": "a" });
                }
            });
            return new Uint8Array(chunks.flatMap((chunk) => [...chunk]));
        };
        writeFileSync(join(folder, "tensors.pt"), await save((callback) => gw.data.writeTensors(callback, tensors, { "format": "pytorch" }), () => true));
        const input = new gw.layers.Input({ "shape": [4] });
        const output = new gw.layers.Dense({ "units": 3, "name": "fc" }).connect(new gw.layers.Dense({ "units": 5, "activation": "tanh", "name": "hidden" }).connect(input));
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
        await save((callback) => model.export(callback, { "format": "pytorch", "weights": "pt" }), () => false);
        const xs = [[0.5, -1, 2, 0], [1, 1, -0.25, 3]];
        writeFileSync(join(folder, "x.json"), JSON.stringify(xs));
        writeFileSync(join(folder, "load.py"), LOAD);
        const run = spawnSync(PYTHON, [join(folder, "load.py"), folder], { "encoding": "utf8", "timeout": 300000 });
        assert.equal(run.status, 0, run.stderr);
        const read = JSON.parse(run.stdout);
        const torchNames = { "float32": "torch.float32", "float64": "torch.float64", "float16": "torch.float16", "bfloat16": "torch.bfloat16", "int32": "torch.int32", "uint16": "torch.uint16", "fp8_e4m3": "torch.float8_e4m3fn", "bool": "torch.bool" };
        for (const [key, tensor] of Object.entries(tensors)) {
            const values = Array.from(await tensor.data());
            assert.deepEqual(read.tensors[key], [torchNames[tensor.dtype], tensor.shape, tensor.dtype === "bool" ? values.map(Boolean) : values], key);
            tensor.dispose();
        }
        const x = new gw.data.Tensor(xs.flat(), [2, 4]);
        const y = await model.predict(x);
        assertClose(read.y, Array.from(await y.data()), 1e-5);
        [x, y].forEach((tensor) => tensor.dispose());
        await model.dispose();
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
});
